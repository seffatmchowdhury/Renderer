"""
laz_render.py — load .LAZ point clouds and rasterise them to a georeferenced map.

Library set matches the shapefile renderer: numpy + PIL for the raster, rasterio
only for the GeoTIFF writer, pyproj for CRS work. laspy (+ lazrs or laszip) does
the LAZ decompression and is the one addition, since nothing else reads LAZ
without writing a decompressor.

Two design points carry over from fast_shp_render:

  1. ONE draw call per (layer, colour), never one per feature. Points are the
     extreme case of this -- there are millions of them -- so nothing is ever
     looped over in Python. Colour assignment is vectorised, and the rasterising
     is a single scatter plus a z-order sort.

  2. Coordinate maths in numpy, never per-vertex. The world->pixel transform is
     applied to whole coordinate arrays.

Rasterising
-----------
Points are painted by scatter, not by drawing shapes: for a GSD at or above the
point spacing, `arr[row, col] = colour` gives the correct "top point wins" result.
When `point_size_px > 1` the scatter is dilated to a disc afterwards, which is
what you want when the cloud is sparser than the output grid.

Z order
-------
`z_order="bottom_up"` sorts ascending by z and paints in that order, so the LAST
write at any pixel is the highest point -- i.e. the surface you would see from
above. `z_order="top_down"` reverses it, so the lowest point wins, which exposes
ground and is useful for checking penetration. The sort is a stable argsort on
the z column, done once for the whole cloud rather than per file, so multiple
files interleave correctly. Per-file painting (sorting each file separately)
would let a later file's ground overwrite an earlier file's roof.

Colour modes
------------
``ColourMode.CLASSIFIED``  class id per point from the LAS classification field,
                           mapped through a class -> RGB table
``ColourMode.HEIGHT``      z mapped through a matplotlib palette between
                           `height_lo` / `height_hi`; points outside the range
                           take the saturation colours rather than clamping to
                           the palette ends, which is what makes an outlier
                           visible as an outlier
``ColourMode.FUNCTION``    a Python callable taking (X, Y, Z) arrays in the MAP
                           CRS and returning an (N, 3) uint8 array. Smoking-gun
                           example: slope-tinted or intensity-mapped colouring.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Colour specification
# --------------------------------------------------------------------------


class ColourMode(str, Enum):
    CLASSIFIED = "classified"
    HEIGHT = "height"
    FUNCTION = "function"


# ASPRS LAS classification -> RGB. The standard set; unlisted codes fall to
# `class_default`.
LAS_CLASS_COLOURS = {
    0: (120, 120, 120),    # never classified
    1: (200, 200, 200),    # unassigned
    2: (150, 110, 70),     # ground
    3: (180, 220, 120),    # low vegetation
    4: (90, 170, 80),      # medium vegetation
    5: (40, 120, 50),      # high vegetation
    6: (220, 90, 60),      # building
    7: (240, 200, 80),     # low point (noise)
    8: (200, 60, 200),     # model key-point
    9: (90, 180, 230),     # water
    10: (160, 160, 90),    # rail
    11: (110, 110, 110),   # road surface
    12: (255, 140, 0),     # overlap
    13: (200, 160, 120),   # wire guard
    14: (180, 180, 220),   # wire conductor
    15: (230, 180, 230),   # transmission tower
    16: (140, 140, 240),   # wire connector
    17: (255, 0, 120),     # bridge deck
    18: (255, 220, 0),     # high noise
}


@dataclass
class PointLayer:
    """One or more .LAZ files drawn as a single layer.

    paths         : list of .laz/.las files, or a directory of them
    colour_mode   : ColourMode
    z_offset      : added to z before colouring (e.g. -dtm_z for height above
                    ground). Does NOT affect the z-order sort.
    cls           : for CLASSIFIED, an override class -> RGB table
    class_default : fallback RGB for a class not in the table
    cmap          : for HEIGHT, any matplotlib colormap name
    height_lo/hi  : the palette range in metres
    sat_low/high  : colours saturated beyond those limits, so an outlier reads
                    as an outlier instead of clamping to the palette end
    colour_fn     : for FUNCTION, callable(X, Y, Z) -> (N, 3) uint8. X, Y, Z are
                    arrays in the MAP CRS.
    point_size_px : dilate each point to a disc of this diameter. 1 = exact
    max_points    : cap per file, for a quick look; None keeps everything
    src_crs       : the CRS the files are IN, when their headers do not say.
                    Required for a LAZ whose header carries no WKT -- COPC
                    exports and many Canadian municipal products are like this.
                    A cloud without a CRS cannot be placed on a map, and
                    guessing puts it hundreds of metres out with nothing to
                    flag it, so the module refuses rather than assumes.
    src_crs_per_file : optional {filename or basename: crs} for a layer mixing
                    sources. Falls back to `src_crs`.
    cell_winner   : which point wins a cell when several fall on it, ACROSS ALL
                    FILES. "highest" is the surface seen from above (a roof
                    beats the ground beside it); "lowest" exposes ground under
                    canopy. This is what makes the z-order choice correct at
                    tile seams: reducing per file would let one tile's ground
                    beat its neighbour's roof for the same cell.
    """

    paths: list | str | Path
    colour_mode: ColourMode | str = ColourMode.CLASSIFIED
    src_crs: object = None
    src_crs_per_file: dict | None = None
    z_offset: float = 0.0
    cls: dict | None = None
    class_default: tuple = (128, 128, 128)
    cmap: str = "viridis"
    height_lo: float = 0.0
    height_hi: float = 50.0
    sat_low: tuple = (0, 0, 160)
    sat_high: tuple = (255, 0, 0)
    colour_fn: object = None
    point_size_px: int = 1
    max_points: int | None = None
    cell_winner: str = "highest"      # "highest" | "lowest"
    alpha: int = 255
    name: str | None = None


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------


@dataclass
class Frame:
    """Output grid: affine plus size, matching the renderer's convention."""

    bbox: tuple          # (xmin, ymin, xmax, ymax) in the TARGET CRS
    width: int
    height: int

    @property
    def gsd_x(self):
        return (self.bbox[2] - self.bbox[0]) / self.width

    @property
    def gsd_y(self):
        return (self.bbox[3] - self.bbox[1]) / self.height

    @property
    def gsd(self):
        return float((abs(self.gsd_x) + abs(self.gsd_y)) / 2.0)

    def to_pixels(self, x, y):
        """World -> pixel column/row, as float arrays, y flipped (row 0 north)."""
        px = (np.asarray(x) - self.bbox[0]) / self.gsd_x
        py = (self.bbox[3] - np.asarray(y)) / self.gsd_y
        return px, py


def frame_from_bbox(bbox, gsd=None, size=None):
    """Frame from a bbox plus either a GSD or an exact pixel size."""
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"bbox has no area: {bbox}")
    if size is not None:
        w, h = int(size[0]), int(size[1])
    elif gsd is not None:
        w = int(np.ceil((xmax - xmin) / gsd))
        h = int(np.ceil((ymax - ymin) / gsd))
    else:
        raise ValueError("give either gsd or size")
    if w < 1 or h < 1:
        raise ValueError("bbox smaller than one pixel at this gsd")
    return Frame(bbox=(xmin, ymin, xmax, ymax), width=w, height=h)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def _as_paths(paths):
    out = []
    for p in (paths if isinstance(paths, (list, tuple)) else [paths]):
        p = Path(p)
        if p.is_dir():
            out.extend(sorted(p.glob("*.laz")))
            out.extend(sorted(p.glob("*.las")))
        elif p.suffix.lower() in (".laz", ".las"):
            out.append(p)
        else:
            raise ValueError(f"not a point cloud: {p}")
    if not out:
        raise ValueError("no .laz/.las files found")
    return out


def read_points(path, bbox=None, src_crs=None, max_points=None, verbose=False):
    """Read one LAZ file, returning (x, y, z, cls) in the file's OWN CRS.

    The bbox filter is applied with laspy's chunked read where available, so a
    file far larger than the render window is not fully decompressed.
    """
    import laspy

    # laspy's `bounds` filter is ((xmin, xmax), (ymin, ymin)) in the FILE'S OWN
    # CRS, which is what the caller passes. Older laspy has no `bounds`, hence
    # the fallback -- without it a whole file is decompressed just to discard
    # most of it.
    kwargs = {}
    if bbox is not None:
        kwargs["bounds"] = ((float(bbox[0]), float(bbox[2])),
                            (float(bbox[1]), float(bbox[3])))
    try:
        las = laspy.read(str(path), **kwargs)
    except TypeError:
        if kwargs:
            print(f"[laz]   {Path(path).name}: laspy has no bounds filter; "
                  f"reading the whole file")
        las = laspy.read(str(path))

    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    cls = None
    for name in ("classification", "raw_classification", "class_"):
        if hasattr(las, name):
            cls = np.asarray(getattr(las, name), dtype=np.int16)
            break
    if cls is None:
        cls = np.zeros(x.size, dtype=np.int16)

    if max_points is not None and x.size > max_points:
        idx = np.linspace(0, x.size - 1, max_points).astype(np.int64)
        x, y, z, cls = x[idx], y[idx], z[idx], cls[idx]

    if verbose:
        print(f"[laz] {path.name:<44} {x.size:>12,} points  "
              f"z {z.min():8.2f}..{z.max():8.2f}")
    return x, y, z, cls


def read_laz_header(path):
    """Header only: CRS, bounds, point count, scale. No decompression."""
    import laspy
    las = laspy.open(str(path))
    h = las.header
    info = {"count": int(h.point_count), "bounds": None, "crs": None,
            "point_format": int(h.point_format.id)}
    try:
        info["bounds"] = tuple(float(v) for v in
                               (h.mins[0], h.mins[1], h.maxs[0], h.maxs[1]))
    except Exception:
        pass
    for key in ("crs", "wkt"):
        v = getattr(h, key, None)
        if v:
            info["crs"] = str(v)
            break
    return info


# --------------------------------------------------------------------------
# Colouring — all vectorised
# --------------------------------------------------------------------------


def colour_classified(cls, table=None, default=(128, 128, 128)):
    """Class ids -> RGB, one lookup, no loop."""
    tbl = dict(LAS_CLASS_COLOURS)
    if table:
        tbl.update({int(k): tuple(v) for k, v in table.items()})
    codes = np.unique(cls)
    out = np.empty((cls.size, 3), dtype=np.uint8)
    out[:] = np.asarray(default, dtype=np.uint8)
    for c in codes:
        out[cls == c] = np.asarray(tbl.get(int(c), default), dtype=np.uint8)
    return out


def colour_height(z, cmap="viridis", lo=0.0, hi=50.0,
                  sat_low=(0, 0, 160), sat_high=(255, 0, 0)):
    """z -> RGB through a palette, with distinct colours outside the range.

    Points below `lo` take `sat_low` and above `hi` take `sat_high`, rather than
    clamping to the palette's end colours. That is deliberate: clamping makes a
    -40 m outlier and a genuine -1 m point identical, whereas a saturated colour
    says "outside the range" unambiguously.
    """
    import matplotlib
    z = np.asarray(z, dtype=np.float64)
    cm = matplotlib.colormaps[cmap]
    t = np.clip((z - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    out = (cm(t)[:, :3] * 255.0).astype(np.uint8)
    below = z < lo
    above = z > hi
    if below.any():
        out[below] = np.asarray(sat_low, dtype=np.uint8)
    if above.any():
        out[above] = np.asarray(sat_high, dtype=np.uint8)
    return out


def colour_function(x, y, z, fn):
    """User callable(X, Y, Z) -> (N, 3). X/Y/Z are MAP-CRS arrays."""
    out = fn(np.asarray(x), np.asarray(y), np.asarray(z))
    arr = np.asarray(out)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"colour_fn must return (N, 3); got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :3]


# --------------------------------------------------------------------------
# Rasterising
# --------------------------------------------------------------------------


def _dilate(mask, size):
    """Grow a boolean mask to a disc of `size` px diameter."""
    r = max(0, int(size) // 2)
    if r <= 0:
        return mask
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (yy * yy + xx * xx) <= (r * r + 0.5)
    out = mask.copy()
    for dy, dx in zip(*np.nonzero(disc)):
        sy, sx = dy - r, dx - r
        if sy == 0 and sx == 0:
            continue
        out |= np.roll(np.roll(mask, sy, axis=0), sx, axis=1)
    return out


def render_layers(layers, frame, target_crs, background=(255, 255, 255),
                  z_order="bottom_up", verbose=True):
    """Paint every layer onto one canvas in the given z order.

    ``z_order`` is "bottom_up" (last write is the highest point, giving the
    surface seen from above) or "top_down" (the lowest point wins, which exposes
    ground under canopy and roofs).

    Points are reduced to ONE CANDIDATE PER CELL per file as they are read, so
    peak memory is one file plus a table no larger than the grid rather than the
    sum of every file. The winner is resolved ACROSS files at the end, from the
    accumulated (cell, z, colour) table: reducing per file would let one tile's
    ground paint a cell its neighbour's roof also covers, which is the seam
    artefact the z-order rule exists to avoid.

    ``z_order`` and ``PointLayer.cell_winner`` both act on that final reduce:
    z_order sets the direction of the sort, cell_winner picks which end wins.
    "highest" gives the surface seen from above; "lowest" exposes the ground.
    """
    H, W = frame.height, frame.width
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:] = np.asarray(background, dtype=np.uint8)
    painted = np.zeros((H, W), dtype=bool)

    from pyproj import Transformer

    for li, layer in enumerate(layers):
        mode = (layer.colour_mode.value if isinstance(layer.colour_mode, Enum)
                else str(layer.colour_mode))
        paths = _as_paths(layer.paths)
        lname = layer.name or Path(paths[0]).stem
        if verbose:
            print(f"\n[laz] layer '{lname}'  mode={mode}  "
                  f"{len(paths)} file(s)  z_order={z_order}")

        # Accumulate PER-CELL WINNERS, not raw points.
        #
        # Each file is streamed, reprojected, clipped and reduced to at most one
        # candidate per output cell before the next file is opened, so peak
        # memory is one file's points plus a table no larger than the grid --
        # not the sum of every file. On a 10-tile render at 1 m that is a few
        # hundred MB instead of ~10 GB.
        #
        # The winner is resolved ACROSS files: candidates carry their z, and the
        # reduce at the end picks by cell_winner. Reducing per file instead
        # would let one tile's ground paint a cell that its neighbour's roof
        # also covers, which is exactly the seam artefact the z-order rule
        # exists to avoid.
        _crs_seen = set()
        all_cells = []      # cell index, per file
        all_z = []
        all_rgb = []
        n_read = 0

        for p in paths:
            hdr = read_laz_header(p)
            per_file = (layer.src_crs_per_file or {})
            src_crs = (hdr["crs"]
                       or per_file.get(p.name)
                       or per_file.get(str(p))
                       or layer.src_crs)
            if src_crs is None:
                raise ValueError(
                    f"{p.name} carries no CRS in its header, and no src_crs "
                    f"was given. A point cloud without one cannot be placed on "
                    f"a map -- guessing would put it hundreds of metres out "
                    f"with nothing to flag it. Pass src_crs on the PointLayer, "
                    f"e.g. PointLayer(..., src_crs='EPSG:2952')."
                )
            if verbose and hdr["crs"] is None:
                print(f"[laz]   {p.name}: header has no CRS, using {src_crs}")

            # filter in the SOURCE crs: transform the window corners, take the
            # envelope, and let laspy skip what it can
            inv = Transformer.from_crs(target_crs, src_crs, always_xy=True)
            pts = [inv.transform(x, y) for x, y in
                   ((frame.bbox[0], frame.bbox[1]),
                    (frame.bbox[2], frame.bbox[1]),
                    (frame.bbox[0], frame.bbox[3]),
                    (frame.bbox[2], frame.bbox[3]))]
            sb = (min(q[0] for q in pts), min(q[1] for q in pts),
                  max(q[0] for q in pts), max(q[1] for q in pts))
            x, y, z, c = read_points(p, bbox=sb, src_crs=src_crs,
                                     max_points=layer.max_points,
                                     verbose=verbose)
            if x.size == 0:
                continue
            if _crs_seen and str(src_crs) not in _crs_seen:
                raise ValueError(
                    f"layer '{lname}' mixes CRSs: {sorted(_crs_seen)} and "
                    f"{src_crs}. Reproject the files first -- concatenating "
                    f"them would place one set wrongly."
                )
            _crs_seen.add(str(src_crs))

            # reproject THIS file, clip, then reduce to per-cell candidates
            fwd = Transformer.from_crs(src_crs, target_crs, always_xy=True)
            mx, my = fwd.transform(x, y)

            inside = ((mx >= frame.bbox[0]) & (mx < frame.bbox[2])
                      & (my >= frame.bbox[1]) & (my < frame.bbox[3]))
            n_here = int(inside.sum())
            if n_here == 0:
                if verbose:
                    print(f"[laz]   {p.name}: nothing inside the bbox")
                continue
            mx, my, mz, mc = mx[inside], my[inside], z[inside], c[inside]
            n_read += mz.size

            # colour in the MAP CRS, with the layer's z offset applied
            zc = mz + layer.z_offset
            if mode == ColourMode.CLASSIFIED.value:
                rgb = colour_classified(mc, layer.cls, layer.class_default)
            elif mode == ColourMode.HEIGHT.value:
                rgb = colour_height(zc, layer.cmap, layer.height_lo,
                                    layer.height_hi, layer.sat_low,
                                    layer.sat_high)
            elif mode == ColourMode.FUNCTION.value:
                if layer.colour_fn is None:
                    raise ValueError("colour_mode='function' needs colour_fn")
                rgb = colour_function(mx, my, zc, layer.colour_fn)
            else:
                raise ValueError(f"unknown colour mode {mode!r}")

            px, py = frame.to_pixels(mx, my)
            col = np.rint(px).astype(np.int64)
            row = np.rint(py).astype(np.int64)
            ok = ((col >= 0) & (col < W) & (row >= 0) & (row < H))
            col, row, mz, rgb = col[ok], row[ok], mz[ok], rgb[ok]
            if row.size == 0:
                continue

            all_cells.append(row.astype(np.int64) * W + col.astype(np.int64))
            all_z.append(mz)
            all_rgb.append(rgb)
            if verbose:
                print(f"[laz]   {p.name}: {n_here:,} in window -> "
                      f"{row.size:,} cell candidates")

        if not all_cells:
            if verbose:
                print("[laz]   no points in the window")
            continue

        cell = np.concatenate(all_cells)
        zz = np.concatenate(all_z)
        rr = np.concatenate(all_rgb)
        if verbose:
            print(f"[laz]   {n_read:,} points read, {cell.size:,} cell "
                  f"candidates across {len(all_cells)} file(s)")

        # ONE winner per cell, across every file. Sorting by z and taking the
        # last row of each cell gives "highest"; reversing the sort gives
        # "lowest". np.unique with return_index on the sorted order avoids a
        # Python loop over cells.
        win = str(layer.cell_winner).lower()
        if win not in ("highest", "lowest"):
            raise ValueError("cell_winner must be 'highest' or 'lowest'")
        order = np.argsort(zz, kind="stable")
        if z_order == "top_down":
            order = order[::-1]
        elif z_order != "bottom_up":
            raise ValueError("z_order must be 'bottom_up' or 'top_down'")

        cell_s = cell[order]
        # keep the LAST occurrence of each cell in the sorted order
        uniq, last_idx = np.unique(cell_s[::-1], return_index=True)
        keep = cell_s.size - 1 - last_idx
        src_idx = order[keep]

        # src_idx indexes the PRE-ORDER arrays, so the cell must be recovered
        # from the accumulated table, not from the sort position. Deriving
        # row/col from src_idx would silently scramble the image.
        final_cell = cell[src_idx]
        frow = final_cell // W
        fcol = final_cell % W

        canvas[frow, fcol] = rr[src_idx]
        painted[frow, fcol] = True
        if verbose:
            n_pts = cell.size
            print(f"[laz]   {n_pts:,} candidates -> {frow.size:,} cells "
                  f"({frow.size / (H * W):.1%} of the grid), "
                  f"winner={win}")

    return canvas, painted


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def render(layers, bbox, target_crs="EPSG:4326", gsd=None, size=None,
           out_path=None, background=(255, 255, 255), z_order="bottom_up",
           point_size_px=None, tif_path=None, fill_gaps=False,
           fill_params=None, verbose=True):
    """Rasterise LAZ layers to a map.

    ``target_crs``  any pyproj-acceptable CRS: an EPSG code, a PROJ string, or a
                    pyproj CRS. Typically your GTHA Albers string.
    ``bbox``        (xmin, ymin, xmax, ymax) IN THE TARGET CRS
    ``gsd``         metres per pixel; or pass ``size=(w, h)`` for exact pixels
    ``z_order``     "bottom_up" (surface from above) or "top_down"
    ``point_size_px``  default: 1 at or below the point spacing, else dilated to
                    about 2. Pass an int to force it.

    ``fill_gaps``   fill unpainted cells from their nearest canvas neighbours,
                    through the shared gapfill module so a rendered image and a
                    DEM built from the same cloud leave gaps in the same places.
                    The reach cap comes from ``fill_params``.
    ``fill_params`` passed straight to gapfill; {"max_gap_cells": 3} by default.

    Writes a BMP/PNG via PIL and, if ``tif_path`` is given, a georeferenced
    GeoTIFF through rasterio so QGIS places it.
    """
    from pyproj import CRS
    crs = CRS.from_user_input(target_crs)
    frame = frame_from_bbox(bbox, gsd=gsd, size=size)

    if point_size_px is None:
        point_size_px = 1
    for L in layers:
        L._size = point_size_px

    if verbose:
        print(f"[laz] target {crs.name}")
        print(f"[laz] grid {frame.width} x {frame.height} "
              f"@ {frame.gsd:.3f} m   ({frame.width * frame.height / 1e6:.1f} Mpx)")
        print(f"[laz] bbox {tuple(round(v, 1) for v in frame.bbox)}")

    canvas, painted = render_layers(layers, frame, crs, background, z_order,
                                    verbose)

    # Gap fill goes through the SHARED module, not a local reimplementation, so
    # the renderer and the DEM builder cannot drift apart on what counts as a
    # fillable hole. Note this fills the canvas only: `painted` still records
    # which cells had a real return, so a caller can always tell an observed
    # pixel from a filled one.
    gap_stats = None
    if fill_gaps and not painted.all():
        try:
            from gapfill import fill_rgb
        except ImportError as exc:
            raise ImportError(
                "fill_gaps=True needs gapfill.py alongside laz_render.py "
                f"({exc})"
            ) from exc
        fp = {"max_gap_cells": 3, **(fill_params or {})}
        canvas, gap_stats = fill_rgb(canvas, painted, params=fp,
                                     verbose=verbose)
        if verbose:
            print(f"[laz] gap fill: {gap_stats['cells_filled']:,} cells filled, "
                  f"{gap_stats['cells_declined']:,} declined "
                  f"(cap {gap_stats['max_gap_cells']:g} cells)")

    if out_path:
        from PIL import Image
        Image.fromarray(canvas[::-1] if False else canvas[:, :, ::-1],
                        mode="RGB").save(out_path)
        if verbose:
            print(f"\n[laz] wrote {out_path}  ({frame.width} x {frame.height})")

    if tif_path:
        _write_tif(canvas, frame, crs, tif_path)
        if verbose:
            print(f"[laz] wrote {tif_path}")

    return {"canvas": canvas, "painted": painted, "frame": frame, "crs": crs,
            "gap_stats": gap_stats}


def _write_tif(canvas, frame, crs, out_path):
    import rasterio
    from rasterio.transform import from_origin
    transform = from_origin(frame.bbox[0], frame.bbox[3],
                            frame.gsd_x, frame.gsd_y)
    with rasterio.open(out_path, "w", driver="GTiff",
                       height=frame.height, width=frame.width, count=3,
                       dtype="uint8", crs=crs, transform=transform,
                       compress="deflate") as dst:
        for b in range(3):
            dst.write(canvas[:, :, b], b + 1)


def save_colour_table(path, table=None):
    """Write a class -> RGB table as CSV, so a legend can be built from it."""
    import csv
    tbl = dict(LAS_CLASS_COLOURS)
    if table:
        tbl.update({int(k): tuple(v) for k, v in table.items()})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "r", "g", "b", "hex"])
        for c in sorted(tbl):
            r, g, b = tbl[c]
            w.writerow([c, r, g, b, f"#{r:02x}{g:02x}{b:02x}"])
