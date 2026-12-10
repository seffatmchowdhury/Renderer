"""
dem_shading — contours to a height grid, and the grid to a shading layer.

Two independent stages, deliberately separated:

1. ``build_dem`` walks a contour shapefile and writes a floating-point height
   grid (GeoTIFF, or .npy for speed). Expensive, done once.
2. ``render_grid`` maps that grid onto the pixel window of a render, at any
   size and any bounds, returning a float multiplier image. Cheap, repeatable —
   the point of the split is that one DEM serves many renders.

Design notes
------------
* Contours are LINES, not scattered points. Feeding raw vertices to an
  interpolator gives banding, because vertex spacing along a contour is far
  finer than the spacing between contours. Both methods below therefore work
  from the line geometry as a whole rather than from its vertices alone.
* The default method resamples each contour to evenly spaced points at roughly
  the grid pitch before fitting. That flattens the anisotropy, which is what
  kills the terracing artefact, at the cost of a little ridge smoothing.
* ``render_grid`` resamples with bilinear interpolation. A shading multiplier
  is inherently low-frequency, so a coarse grid (2000x1500 is plenty) upsampled
  to a 15000x10800 canvas is visually indistinguishable from a full-resolution
  computation, at a tiny fraction of the memory.
* Bounds and size are the SAME convention the renderer uses: bbox is
  ``(xmin, ymin, xmax, ymax)`` and size is ``(width, height)`` in pixels.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Stage 1 — contours to a height grid
# --------------------------------------------------------------------------


def read_contours(path, z_field, layer=None, chunk=200_000, verbose=True):
    """Read contour geometries plus their elevation attribute.

    Returns ``(geoms, z)`` where ``geoms`` are the GeoJSON-shaped dicts the
    renderer already produces and ``z`` is a float array of elevations.
    Reuses ``shprender.core._decode_wkb`` so the geometry path is identical to
    the render path — no second interpretation of the same file.
    """
    import pyogrio

    from shprender.core import _decode_wkb

    info = pyogrio.read_info(str(path), layer=layer)
    fields = list(info.get("fields", []))
    if z_field not in fields:
        raise ValueError(
            f"elevation field {z_field!r} not in {fields}. "
            "Pick the right one and pass it as z_field."
        )

    geoms, zs = [], []
    offset = 0
    t0 = time.perf_counter()
    while True:
        df = pyogrio.read_dataframe(
            str(path), layer=layer, skip_features=offset,
            max_features=chunk, columns=[z_field], use_arrow=True,
        )
        n = len(df)
        if n == 0:
            break
        geoms.extend(_decode_wkb(np.asarray(df.geometry.values)))
        zs.append(np.asarray(df[z_field].to_numpy(), dtype=np.float64))
        offset += n
        if n < chunk:
            break
    z = np.concatenate(zs) if zs else np.empty(0)
    if verbose:
        print(f"[dem] read {len(geoms):,} contours, {offset:,} rows "
              f"in {time.perf_counter() - t0:.1f}s")
        print(f"[dem] elevation range {np.nanmin(z):,.1f} .. {np.nanmax(z):,.1f}")
    return geoms, z


def _line_parts(geom):
    """Every coordinate sequence in a LineString/MultiLineString, as arrays."""
    if not geom:
        return
    t = geom.get("type", "")
    coords = geom.get("coordinates")
    if not coords:
        return
    parts = coords if t.startswith("Multi") else [coords]
    for part in parts:
        if part and len(part) >= 2:
            yield np.asarray(part, dtype=np.float64)[:, :2]


def densify(geoms, pitch, max_points_per_contour=4000, verbose=True):
    """Resample contours to evenly spaced points at ~``pitch`` spacing.

    This is the step that removes the line-spacing anisotropy. Each contour
    contributes points spread along its length at a uniform spacing, rather
    than at its original vertex density, so long straight runs no longer
    dominate the interpolator.

    Returns ``(points, values_index)``: points as an (N, 2) array and, for each
    point, the index of the contour it came from — so elevations can be
    attached by the caller.
    """
    pts_all, idx_all = [], []
    for i, g in enumerate(geoms):
        for part in _line_parts(g):
            d = np.sqrt(((np.diff(part, axis=0)) ** 2).sum(axis=1))
            seg = np.concatenate([[0.0], np.cumsum(d)])
            total = seg[-1]
            if total <= 0:
                continue
            n = int(min(max(2, np.ceil(total / pitch) + 1), max_points_per_contour))
            s = np.linspace(0.0, total, n)
            x = np.interp(s, seg, part[:, 0])
            y = np.interp(s, seg, part[:, 1])
            pts_all.append(np.column_stack([x, y]))
            idx_all.append(np.full(n, i, dtype=np.int64))
    if not pts_all:
        raise ValueError("no usable line geometry found")
    pts = np.vstack(pts_all)
    idx = np.concatenate(idx_all)
    if verbose:
        print(f"[dem] densified to {pts.size // 2:,} points "
              f"at pitch {pitch:g} (from {len(geoms):,} contours)")
    return pts, idx


def build_dem(
    shp_path,
    z_field,
    out_path,
    bbox=None,
    cell=None,
    width=None,
    height=None,
    layer=None,
    method="linear",
    power=2.0,
    radius_cells=3.0,
    max_points=24,
    simplify_pts=None,
    verbose=True,
):
    """Interpolate a contour shapefile to a floating-point height grid.

    Grid extent and resolution are given either as ``bbox`` + ``cell`` (square
    cells, size in CRS units) or ``bbox`` + ``width``/``height`` in cells. With
    no ``bbox`` the contour bounds are used, padded by one cell.

    ``method``
        "linear"  Delaunay linear interpolation over the densified points
                  (default; good for visualisation, no tuning parameters).
        "invdist" inverse-distance weighting with a search radius in cells,
                  smoother and more forgiving of gaps, slower.

    ``simplify_pts`` optionally caps the number of points actually fed to the
    interpolator (random subsample) when the densified set is huge.

    Writes ``out_path`` (``.tif`` via rasterio, ``.npy`` otherwise) and returns
    a dict with the grid array and its georeferencing.
    """
    geoms, z = read_contours(shp_path, z_field, layer=layer, verbose=verbose)
    if bbox is None:
        xs, ys = [], []
        for g in geoms:
            for part in _line_parts(g):
                xs.append(part[:, 0]); ys.append(part[:, 1])
        xmin, xmax = float(np.min(np.concatenate(xs))), float(np.max(np.concatenate(xs)))
        ymin, ymax = float(np.min(np.concatenate(ys))), float(np.max(np.concatenate(ys)))
        bbox = (xmin, ymin, xmax, ymax)

    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    if cell is not None and (width is None or height is None):
        width = int(np.ceil((xmax - xmin) / cell))
        height = int(np.ceil((ymax - ymin) / cell))
    if width is None or height is None:
        raise ValueError("give either cell= or both width= and height=")
    width, height = int(width), int(height)
    dx = (xmax - xmin) / width
    dy = (ymax - ymin) / height
    pitch = float(cell) if cell is not None else float(np.hypot(dx, dy) / 2.0)

    pts, idx = densify(geoms, pitch, verbose=verbose)
    vals = z[idx]
    ok = np.isfinite(vals) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    pts, vals = pts[ok], vals[ok]
    if simplify_pts and pts.shape[0] > simplify_pts:
        rng = np.random.default_rng(0)
        sel = rng.choice(pts.shape[0], size=simplify_pts, replace=False)
        pts, vals = pts[sel], vals[sel]
        if verbose:
            print(f"[dem] subsampled to {simplify_pts:,} points for interpolation")

    t0 = time.perf_counter()
    if method == "linear":
        from scipy.interpolate import LinearNDInterpolator
        grid, _ = _grid_axes(bbox, width, height)
        itp = LinearNDInterpolator(pts, vals)
        Z = itp(grid[0], grid[1])
        # LinearNDInterpolator returns NaN outside the convex hull. For shading
        # that would be holes, so fill from the nearest contour value.
        if np.isnan(Z).any():
            n_nan = int(np.isnan(Z).sum())
            Z = _fill_nearest(Z, grid, pts, vals)
            if verbose:
                print(f"[dem] {n_nan:,} cells outside the hull filled by "
                      "nearest-contour value")
    elif method == "invdist":
        grid, _ = _grid_axes(bbox, width, height)
        Z = _invdist(grid, pts, vals, radius=radius_cells * pitch,
                     power=power, max_points=max_points)
        # IDW returns NaN wherever no input point falls inside the search
        # radius, which on contour data means the flat areas between widely
        # spaced lines. The linear branch already fills those from the nearest
        # contour; without the same treatment a quarter of the grid can come
        # back empty and the shading fails downstream.
        if np.isnan(Z).any():
            n_nan = int(np.isnan(Z).sum())
            Z = _fill_nearest(Z, grid, pts, vals)
            if verbose:
                print(f"[dem] {n_nan:,} cells with no point in radius filled "
                      "by nearest-contour value")
    else:
        raise ValueError(f"method must be 'linear' or 'invdist', got {method!r}")
    Z = Z.astype(np.float32)
    if verbose:
        print(f"[dem] interpolated {width}x{height} in "
              f"{time.perf_counter() - t0:.1f}s")

    meta = {
        "bbox": (xmin, ymin, xmax, ymax),
        "width": width, "height": height,
        "dx": dx, "dy": dy,
        "nodata": -9999.0,
    }
    _write_grid(Z, out_path, meta)

    if verbose:
        print(f"[dem] grid z range {np.nanmin(Z):,.1f} .. {np.nanmax(Z):,.1f}")
        print(f"[dem] wrote {out_path}")
    return {"z": Z, "meta": meta}


def _grid_axes(bbox, width, height):
    """Cell-centre coordinate vectors for the grid, y descending (north first)."""
    xmin, ymin, xmax, ymax = bbox
    x = xmin + (np.arange(width) + 0.5) * (xmax - xmin) / width
    y = ymax - (np.arange(height) + 0.5) * (ymax - ymin) / height
    return np.meshgrid(x, y), (x, y)


def _fill_nearest(Z, grid, pts, vals):
    """Fill NaN cells with the value of the nearest input point (KD-tree)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    ys, xs = np.nonzero(np.isnan(Z))
    q = np.column_stack([grid[0][ys, xs], grid[1][ys, xs]])
    _, j = tree.query(q, k=1)
    out = Z.copy()
    out[ys, xs] = vals[j]
    return out


def _invdist(grid, pts, vals, radius, power, max_points, chunk=400_000,
             verbose=False):
    """Inverse-distance weighting in chunks, so memory stays bounded.

    ``cKDTree.query`` with ``distance_upper_bound`` reports "no neighbour
    within the radius" as index ``n`` (the tree size) together with an infinite
    distance -- a sentinel, not a valid index. Indexing ``vals`` with it raises
    IndexError, so the mask is computed and the indices clamped *before* any
    array lookup. Cells with no neighbour in radius come back NaN, which is the
    honest answer rather than a filled guess.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    n_pts = pts.shape[0]
    gx = np.column_stack([grid[0].ravel(), grid[1].ravel()])
    out = np.empty(gx.shape[0], dtype=np.float64)
    n_cells = gx.shape[0]
    t0 = time.perf_counter()
    for s in range(0, n_cells, chunk):
        q = gx[s:s + chunk]
        d, j = tree.query(q, k=max_points, distance_upper_bound=radius)
        # sentinel handling: mask first, clamp second, index third
        bad = ~np.isfinite(d) | (j >= n_pts)
        j = np.where(bad, 0, j)
        v = vals[j]
        v[bad] = 0.0
        w = 1.0 / np.maximum(d, 1e-9) ** power
        w[bad] = 0.0
        tot = w.sum(axis=1)
        out[s:s + chunk] = np.where(
            tot > 0, (v * w).sum(axis=1) / np.maximum(tot, 1e-12), np.nan)
        if verbose and (s // chunk) % 10 == 0:
            done = min(s + chunk, n_cells)
            el = time.perf_counter() - t0
            print(f"[dem]   idw {done:,}/{n_cells:,} cells "
                  f"({done / max(el, 1e-9):,.0f}/s, {el:.0f}s)", file=sys.stderr)
    return out.reshape(grid[0].shape)


def _write_grid(Z, out_path, meta):
    """Persist the grid as GeoTIFF (if rasterio is present) or .npy + sidecar."""
    out_path = Path(out_path)
    if out_path.suffix.lower() in (".tif", ".tiff"):
        try:
            import rasterio
            from rasterio.transform import Affine
            xmin, ymin, xmax, ymax = meta["bbox"]
            aff = Affine.translation(xmin, ymax) * Affine.scale(
                (xmax - xmin) / meta["width"], -(ymax - ymin) / meta["height"]
            )
            with rasterio.open(out_path, "w", driver="GTiff",
                               height=Z.shape[0], width=Z.shape[1], count=1,
                               dtype="float32", crs=None, transform=aff,
                               nodata=meta["nodata"], compress="deflate") as dst:
                dst.write(Z, 1)
            return
        except ImportError:
            pass
    np.save(out_path.with_suffix(".npy"), Z)
    out_path.with_suffix(".json").write_text(json.dumps(
        {**meta, "bbox": list(meta["bbox"])}, indent=2))


# --------------------------------------------------------------------------
# Stage 2 — grid to a shading image for a given render window
# --------------------------------------------------------------------------


def load_grid(path, verbose=True):
    """Load a grid written by :func:`build_dem`, with its metadata."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(path) as src:
            Z = src.read(1)
            b = src.bounds
            # dx/dy must be present here too: the .npy branch writes them and
            # callers (shading_multiplier) rely on them for gradient spacing.
            nd = src.nodata
            meta = {
                "bbox": (b.left, b.bottom, b.right, b.top),
                "width": src.width,
                "height": src.height,
                "dx": abs(float(src.res[0])),
                "dy": abs(float(src.res[1])),
                "nodata": float(nd) if nd is not None else -9999.0,
            }
    else:
        Z = np.load(path.with_suffix(".npy"))
        meta = json.loads(path.with_suffix(".json").read_text())
        meta["bbox"] = tuple(meta["bbox"])
        # backfill dx/dy if an older sidecar lacks them
        if "dx" not in meta and meta.get("width"):
            meta["dx"] = (meta["bbox"][2] - meta["bbox"][0]) / meta["width"]
        if "dy" not in meta and meta.get("height"):
            meta["dy"] = (meta["bbox"][3] - meta["bbox"][1]) / meta["height"]
    if verbose:
        print(f"[shade] loaded {path.name}: {Z.shape[1]}x{Z.shape[0]} "
              f"bbox={tuple(round(v) for v in meta['bbox'])} "
              f"res={meta['dx']:g}x{meta['dy']:g} m")
    return Z, meta


def sample_grid(Z, meta, bbox, size, method="bilinear", fill_mode="edge",
                verbose=True):
    """Resample a height grid onto a render window.

    ``bbox`` and ``size`` are the renderer's own conventions: ``(xmin, ymin,
    xmax, ymax)`` in CRS units and ``(width, height)`` in pixels.

    Returns a float32 array shaped ``(height, width)``. Cells outside the grid
    are filled per ``fill_mode``: "edge" holds the outermost value (good for
    shading, avoids a hard border), "nan" leaves NaN for the caller to handle,
    or a number.

    The window is usually smaller than the grid or coarser in one axis; bilinear
    handles both, and for a shading multiplier the smoothness is what you want.
    """
    from scipy.ndimage import map_coordinates

    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    width, height = int(size[0]), int(size[1])
    gx, gy = meta["bbox"][0], meta["bbox"][1]
    gw, gh = meta["width"], meta["height"]
    dx = (meta["bbox"][2] - gx) / gw
    dy = (meta["bbox"][3] - gy) / gh

    # output pixel centres -> fractional index into the grid
    px = xmin + (np.arange(width) + 0.5) * (xmax - xmin) / width
    py = ymax - (np.arange(height) + 0.5) * (ymax - ymin) / height
    # grid rows run north to south, same as the output, so row index is direct
    col = (px - gx) / dx - 0.5
    row = (gy + (meta["bbox"][3] - gy) - py) / dy - 0.5

    cc, rr = np.meshgrid(col, row)
    order = 1 if method == "bilinear" else 0
    out = map_coordinates(Z.astype(np.float32), [rr, cc], order=order,
                          mode="nearest").astype(np.float32)

    inside = ((cc >= -0.5) & (cc <= gw - 0.5) &
              (rr >= -0.5) & (rr <= gh - 0.5))
    if fill_mode == "nan":
        out = np.where(inside, out, np.nan)
    elif isinstance(fill_mode, (int, float)):
        out = np.where(inside, out, np.float32(fill_mode))
    if verbose:
        cov = float(inside.mean())
        print(f"[shade] window {width}x{height}: {cov:.1%} covered by the grid")
        if cov < 0.999:
            print("        the DEM does not span the whole render window; "
                  "rebuild with a wider bbox if that matters")
    return out


def _fill_nan_nearest(Z, finite):
    """Replace NaN cells with the value of the nearest finite cell.

    Uses a distance-transform style flood in numpy: repeat 3x3 max/min passes
    outward from the valid region. Avoids a scipy dependency (the caller may be
    running without it) and is fast enough for a shading window.
    """
    out = Z.copy()
    known = finite.copy()
    if not known.any():
        return out
    # iterative dilation of the known region; each pass spreads one cell
    for _ in range(64):
        if known.all():
            break
        prev_known = known.copy()
        ys, xs = np.nonzero(~known)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sy = np.clip(ys + dy, 0, Z.shape[0] - 1)
                sx = np.clip(xs + dx, 0, Z.shape[1] - 1)
                ok = prev_known[sy, sx]
                if ok.any():
                    out[ys[ok], xs[ok]] = out[sy[ok], sx[ok]]
                    known[ys[ok], xs[ok]] = True
        if np.array_equal(known, prev_known):
            break
    return out


def shading_multiplier(
    Z_win,
    lo=0.75,
    hi=1.25,
    mode="elevation",
    invert=False,
    smooth=0.0,
    az=315.0,
    alt=45.0,
    z_factor=1.0,
    dx=1.0,
    dy=1.0,
    verbose=False,
):
    """Turn a sampled height window into a brightness multiplier array.

    ``mode="elevation"``  linear ramp from ``lo`` at the minimum height to
    ``hi`` at the maximum. Flat, low-contrast, does not compete with the
    colour encoding. This is the one to use over a choropleth.
    ``mode="hillshade"``  standard hillshade from the local gradient, scaled
    into ``[lo, hi]``. Dramatic, but it overlays a second spatial pattern on
    top of your data, which on a classified change map can mislead.

    ``invert`` flips the ramp (high ground darker).
    ``smooth`` > 0 applies a Gaussian blur in cell units first — worth 1-2
    cells when the DEM is coarse and the shading would otherwise look faceted.

    Returns float32, same shape as the input, with the multiplier applied to
    RGB as ``rgb * mult``.
    """
    Z = np.asarray(Z_win, dtype=np.float32)
    finite = np.isfinite(Z)
    if not finite.any():
        raise ValueError("no finite heights in the window")

    # Fill NaN holes before anything else. np.gradient propagates NaN across a
    # whole row and column, and the hillshade then returns all-NaN, which casts
    # to a black image with only a RuntimeWarning -- silent, and the failure
    # looks like a rendering problem rather than bad input. Filling with the
    # nearest finite value keeps flat/unknown ground flat, which is the correct
    # shading for it anyway.
    nan_frac = float((~finite).mean())
    if nan_frac > 0:
        Z = _fill_nan_nearest(Z, finite)
        if verbose or nan_frac > 0.05:
            print(f"[shade] {nan_frac:.1%} of the window was NaN; filled from "
                  "the nearest finite cell")

    if smooth and smooth > 0:
        from scipy.ndimage import gaussian_filter
        Z = gaussian_filter(Z, sigma=smooth)

    if mode == "elevation":
        lo_v = float(np.nanpercentile(Z, 2))
        hi_v = float(np.nanpercentile(Z, 98))
        t = np.clip((Z - lo_v) / max(hi_v - lo_v, 1e-6), 0.0, 1.0)
        if invert:
            t = 1.0 - t
        mult = lo + (hi - lo) * t
    elif mode == "hillshade":
        gy, gx = np.gradient(Z, dy, dx)
        slope = np.pi / 2.0 - np.arctan(np.hypot(gx, gy) * z_factor)
        aspect = np.arctan2(-gx, gy)
        az_r = np.radians(360.0 - az + 90.0)
        alt_r = np.radians(alt)
        shade = (np.sin(alt_r) * np.sin(slope) +
                 np.cos(alt_r) * np.cos(slope) * np.cos(az_r - aspect))
        shade = np.clip(shade, 0.0, 1.0)
        if invert:
            shade = 1.0 - shade
        mult = lo + (hi - lo) * shade
    else:
        raise ValueError(f"mode must be 'elevation' or 'hillshade', got {mode!r}")

    mult = np.where(finite, mult, 1.0).astype(np.float32)
    if verbose:
        print(f"[shade] multiplier {mult.min():.3f} .. {mult.max():.3f} "
              f"(mode={mode})")
    return mult


def save_shading(mult, out_path, verbose=True):
    """Write a shading multiplier as 8-bit PNG (value/2 scaled to 0..255).

    Stored as ``round(mult * 127.5)`` so that 1.0 -> 128 and the full range
    0.75..1.25 maps to 96..159. Reading it back with
    :func:`load_shading_png` recovers the multiplier to ~1/128 precision, which
    is ample for shading and makes the file viewable.
    """
    from PIL import Image
    arr = np.clip(np.rint(np.asarray(mult, np.float32) * 127.5), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(out_path)
    if verbose:
        print(f"[shade] wrote {out_path} ({arr.shape[1]}x{arr.shape[0]})")


def load_shading_png(path, verbose=True):
    """Read back a multiplier written by :func:`save_shading`."""
    from PIL import Image
    arr = np.asarray(Image.open(path), dtype=np.float32) / 127.5
    if verbose:
        print(f"[shade] loaded {path}: {arr.shape[1]}x{arr.shape[0]} "
              f"range {arr.min():.3f}..{arr.max():.3f}")
    return arr


# --------------------------------------------------------------------------
# Post-pass for the renderer
# --------------------------------------------------------------------------


def apply_shading(bmp_path, mult, out_path=None, mode="multiply",
                  verbose=True):
    """Apply a shading multiplier to an already-rendered BMP.

    This is the post-pass: the main render runs unchanged, and this multiplies
    its output by the shading layer. Because the DEM is stored once, the same
    shading can be applied to the value map, the density map and the change map
    without rebuilding anything.

    ``mult`` must be shaped ``(height, width)`` matching the BMP. If it is not,
    it is resampled nearest-neighbour and a warning is printed — better to
    sample the grid at exactly the render size via :func:`sample_grid`.
    """
    from PIL import Image

    img = Image.open(bmp_path).convert("RGB")
    W, H = img.size
    rgb = np.asarray(img, dtype=np.float32)
    m = np.asarray(mult, dtype=np.float32)
    if m.shape != (H, W):
        if verbose:
            print(f"[shade] WARNING multiplier is {m.shape[::-1]}, image is "
                  f"{(W, H)}; resampling nearest")
        m = np.asarray(Image.fromarray(m).resize((W, H), Image.NEAREST),
                       dtype=np.float32)
    m = m[..., None]
    if mode == "multiply":
        out = np.clip(rgb * m, 0, 255)
    elif mode == "screen":
        out = np.clip(255.0 - (255.0 - rgb) * (2.0 - m), 0, 255)
    else:
        raise ValueError("mode must be 'multiply' or 'screen'")
    res = Image.fromarray(np.rint(out).astype(np.uint8), mode="RGB")
    out_path = out_path or str(Path(bmp_path).with_name(
        Path(bmp_path).stem + "_shaded.bmp"))
    res.save(out_path)
    if verbose:
        print(f"[shade] wrote {out_path}")
    return out_path
