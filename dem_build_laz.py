"""
dem_build_laz.py — build a DSM (and optionally a DTM) on a target grid from LAZ.

What this makes
---------------
A height raster over a bbox in a chosen CRS and GSD, from a list of LAZ files,
using the SAME reduction, winner rule and gap-fill as ``laz_render``. That
sharing is deliberate: a rendered image and a DEM built from the same cloud must
agree about which point won each cell and which holes were filled, or the two
will disagree in ways that are invisible until something downstream is wrong.

Difference from ``dem_build``
-----------------------------
``dem_build`` warps pre-made DSM/DTM rasters and stencils the DSM to footprints.
This module makes the DSM straight from the point cloud, which is what you want
at 0.25 m where a pre-made 0.5 m raster would have to be interpolated upward.

Surfaces
--------
``surface="dsm"``   the winner point's z per cell (highest by default), i.e. the
                    top surface: roofs, canopy, vehicles
``surface="dtm"``   the LOWEST point per cell, which is the standard poor-man's
                    ground approximation. It is not a classified ground surface
                    -- for that, filter to classification == 2 before calling,
                    which the LAS classification column is read for already
``surface="both"``  returns both arrays from one pass, since the two winners can
                    be taken from the same per-cell candidate table

The two-in-one pass matters at 0.25 m: reading 150 M points twice to get the
highest and the lowest would double the dominant cost (LAZ decompression), and
the candidate table already holds every point that landed on a cell.

Gap filling
-----------
Filled through the shared ``gapfill`` module with the identical reach cap the
renderer uses, so the DSM and the render leave holes in the same places. Cells
beyond the cap stay NaN and ``stats`` reports how many, which is how you see the
cloud's real coverage rather than a surface that looks complete everywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEM_LAZ_DEFAULTS = {
    # --- grid -------------------------------------------------------------
    "gsd": 0.25,
    "align_grid": True,

    # --- which surface ----------------------------------------------------
    "surface": "dsm",            # "dsm" | "dtm" | "both"
    "dsm_winner": "highest",     # per cell, across ALL files
    "dtm_winner": "lowest",
    "ground_class": None,        # e.g. 2 to use only LAS class 2 as DTM input
    "max_points": None,          # cap per file, for a quick look

    # --- values -----------------------------------------------------------
    "z_offset": 0.0,             # added to z after reduction
    "nodata": -9999.0,

    # --- gap fill (same module and cap as the renderer) -------------------
    "fill_gaps": True,
    "max_gap_cells": 3,
    "neighbour_radius": 1,
    "use_average": True,

    "verbose": True,
}

DEFAULTS = DEM_LAZ_DEFAULTS


def merged_params(params=None, **overrides):
    return {**DEM_LAZ_DEFAULTS, **(params or {}), **overrides}


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------


def grid_from_bbox(bbox, gsd, align=True):
    """Target grid for a bbox and GSD, snapped to the bbox's OWN origin.

    Anchoring to the bbox origin rather than to zero keeps an exact span: a
    7000 m tile at 0.25 m is exactly 28000 cells, where rounding to absolute
    multiples of the GSD would silently add a row or column.
    """
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"bbox has no area: {bbox}")
    if gsd <= 0:
        raise ValueError("gsd must be positive")

    span_x, span_y = xmax - xmin, ymax - ymin
    if align:
        # snap the SPAN to a whole number of cells, keeping the bbox origin
        # exactly where it was given
        snap_x = np.ceil(span_x / gsd - 1e-9) * gsd
        snap_y = np.ceil(span_y / gsd - 1e-9) * gsd
        xmax, ymax = xmin + snap_x, ymin + snap_y

    width = int(round((xmax - xmin) / gsd))
    height = int(round((ymax - ymin) / gsd))
    if width < 1 or height < 1:
        raise ValueError("bbox smaller than one cell at this gsd")

    # pad is reported AFTER the cell counts are known: it is the growth in
    # METRES between the span asked for and the span the grid actually covers.
    # Computing it from the snapped span gives 0 even when a cell was added,
    # because snapping to gsd and snapping to a whole cell count are the same
    # operation -- which is what made a 28004-column grid report pad 0.
    pad = (width * gsd - span_x, height * gsd - span_y)
    return {"bbox": (xmin, ymin, xmax, ymax), "width": width, "height": height,
            "dx": gsd, "dy": gsd, "pad": pad}


class Frame:
    """Output grid: affine-free, matching laz_render's Frame contract."""

    __slots__ = ("bbox", "width", "height")

    def __init__(self, meta):
        self.bbox = tuple(meta["bbox"])
        self.width = int(meta["width"])
        self.height = int(meta["height"])

    @property
    def gsd_x(self):
        return (self.bbox[2] - self.bbox[0]) / self.width

    @property
    def gsd_y(self):
        return (self.bbox[3] - self.bbox[1]) / self.height

    def to_pixels(self, x, y):
        px = (np.asarray(x) - self.bbox[0]) / self.gsd_x
        py = (self.bbox[3] - np.asarray(y)) / self.gsd_y
        return px, py


# --------------------------------------------------------------------------
# Reading — one pass over the files, accumulating per-cell candidates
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


def reduce_to_cells(paths, frame, src_crs, target_crs, params=None,
                    verbose=None):
    """Stream the files, returning per-cell candidate tables.

    Returns ``(cell, z, cls)`` where `cell` is a flat row*W+col index and one
    entry exists per point that landed in the window -- NOT yet reduced to one
    per cell, because the DSM and DTM winners come from the same table and each
    needs to see every candidate.

    Memory: the table is one entry per point IN THE WINDOW, which is the honest
    floor for a two-winner pass. If that is too large, ``max_points`` decimates
    per file before the table is built.
    """
    import laspy
    from pyproj import Transformer

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]

    W, H = frame.width, frame.height
    cells, zs, clss = [], [], []
    n_read = 0
    crs_seen = set()

    for path in paths:
        with laspy.open(str(path)) as fh:
            hdr_crs = None
            for key in ("crs", "wkt"):
                v = getattr(fh.header, key, None)
                if v:
                    hdr_crs = str(v)
                    break
        use_crs = hdr_crs or src_crs
        if use_crs is None:
            raise ValueError(
                f"{path.name} carries no CRS and none was given. A cloud "
                f"without one cannot be placed on a grid."
            )
        if crs_seen and str(use_crs) not in crs_seen:
            raise ValueError(
                f"mixing CRSs across files: {sorted(crs_seen)} and {use_crs}"
            )
        crs_seen.add(str(use_crs))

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
        del las

        if p["max_points"] is not None and x.size > int(p["max_points"]):
            idx = np.linspace(0, x.size - 1, int(p["max_points"])).astype(np.int64)
            x, y, z, cls = x[idx], y[idx], z[idx], cls[idx]

        fwd = Transformer.from_crs(use_crs, target_crs, always_xy=True)
        mx, my = fwd.transform(x, y)
        inside = ((mx >= frame.bbox[0]) & (mx < frame.bbox[2])
                  & (my >= frame.bbox[1]) & (my < frame.bbox[3]))
        if not inside.any():
            if verbose:
                print(f"[dem] {path.name}: nothing in the window")
            continue
        mx, my, z, cls = mx[inside], my[inside], z[inside], cls[inside]

        col = np.floor((mx - frame.bbox[0]) / frame.gsd_x).astype(np.int64)
        row = np.floor((frame.bbox[3] - my) / frame.gsd_y).astype(np.int64)
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        cells.append(row[ok] * W + col[ok])
        zs.append(z[ok])
        clss.append(cls[ok])
        n_read += int(ok.sum())
        if verbose:
            print(f"[dem] {path.name}: {int(ok.sum()):,} points in window")

    if not cells:
        raise ValueError("no points landed in the window from any file")
    return (np.concatenate(cells), np.concatenate(zs), np.concatenate(clss),
            n_read)


def reduce_winners(cell, z, cls, n_cells, winner="highest",
                   ground_class=None):
    """One z per cell, taking the highest or lowest candidate.

    Classification filtering happens here rather than at read time so a single
    pass can serve both a DSM (all points) and a DTM (ground class only) without
    decompressing the files twice.
    """
    if ground_class is not None:
        sel = cls == int(ground_class)
        if not sel.any():
            raise ValueError(f"no points with classification == {ground_class}")
        cell, z = cell[sel], z[sel]

    order = np.argsort(z, kind="stable")
    if winner == "lowest":
        order = order[::-1]
    elif winner != "highest":
        raise ValueError("winner must be 'highest' or 'lowest'")

    cell_s = cell[order]
    # keep the LAST occurrence of each cell in the sorted order
    uniq, last_idx = np.unique(cell_s[::-1], return_index=True)
    keep = cell_s.size - 1 - last_idx
    src = order[keep]

    out = np.full(n_cells, np.nan, dtype=np.float32)
    out[cell[src]] = z[src]
    return out.reshape(-1)


# --------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------


def build_dem(laz_paths, bbox, target_crs, gsd=None, src_crs=None,
              out_tif=None, out_dsm=None, out_dtm=None, params=None,
              verbose=None):
    """Build a DSM (and/or DTM) from LAZ on a target grid.

    Returns ``{"dsm", "dtm", "frame", "meta", "stats"}``; whichever surface was
    not requested is None.

    ``out_tif``    write the primary surface as a GeoTIFF
    ``out_dsm`` / ``out_dtm``  write specific surfaces when building both
    """
    import pyproj

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]
    gsd = float(gsd if gsd is not None else p["gsd"])
    crs = pyproj.CRS.from_user_input(target_crs)

    paths = _as_paths(laz_paths)
    meta = grid_from_bbox(bbox, gsd, align=p["align_grid"])
    frame = Frame(meta)
    n_cells = frame.width * frame.height

    print(f"[dem] {len(paths)} file(s), target {crs.name}, gsd {gsd:g} m")
    print(f"[dem] grid {frame.width} x {frame.height} "
          f"({n_cells/1e6:.1f} Mpx)")
    if meta["pad"][0] or meta["pad"][1]:
        print(f"[dem] extent extended to whole cells: +{meta['pad'][0]:g} m x, "
              f"+{meta['pad'][1]:g} m y")

    cell, z, cls, n_read = reduce_to_cells(paths, frame, src_crs, crs,
                                          params=p, verbose=verbose)
    print(f"[dem] {n_read:,} candidate points from "
          f"{len(paths)} file(s), {cell.size:,} entries in the table")

    want = str(p["surface"]).lower()
    if want not in ("dsm", "dtm", "both"):
        raise ValueError("surface must be 'dsm', 'dtm' or 'both'")

    dsm = dtm = None
    if want in ("dsm", "both"):
        w = str(p["dsm_winner"]).lower()
        dsm = reduce_winners(cell, z, cls, n_cells, winner=w,
                             ground_class=None).reshape(frame.height,
                                                        frame.width)
        if p["z_offset"]:
            dsm = dsm + float(p["z_offset"])
        print(f"[dem] DSM ({w}): {int(np.isfinite(dsm).sum()):,} cells "
              f"({np.isfinite(dsm).sum()/n_cells:.2%}), "
              f"z {np.nanmin(dsm):,.2f}..{np.nanmax(dsm):,.2f} m")
    if want in ("dtm", "both"):
        w = str(p["dtm_winner"]).lower()
        dtm = reduce_winners(cell, z, cls, n_cells, winner=w,
                             ground_class=p["ground_class"]).reshape(
                                 frame.height, frame.width)
        if p["z_offset"]:
            dtm = dtm + float(p["z_offset"])
        print(f"[dem] DTM ({w}, class={p['ground_class']}): "
              f"{int(np.isfinite(dtm).sum()):,} cells "
              f"({np.isfinite(dtm).sum()/n_cells:.2%}), "
              f"z {np.nanmin(dtm):,.2f}..{np.nanmax(dtm):,.2f} m")

    # ---- gap fill, through the SHARED module ----------------------------
    stats = {"n_points_in_window": int(n_read), "cells": int(n_cells)}
    if p["fill_gaps"]:
        from gapfill import fill_gaps as _fill
        fp = {"max_gap_cells": p["max_gap_cells"],
              "neighbour_radius": p["neighbour_radius"],
              "use_average": p["use_average"]}
        for name, arr in (("dsm", dsm), ("dtm", dtm)):
            if arr is None:
                continue
            before = np.isfinite(arr).sum()
            filled, gs = _fill(arr, params=fp, verbose=verbose)
            arr[:, :] = filled
            gs["coverage_before"] = float(before) / n_cells
            gs["coverage_after"] = float(np.isfinite(arr).sum()) / n_cells
            stats[name + "_gapfill"] = gs
            if verbose:
                print(f"[dem] {name}: coverage {gs['coverage_before']:.2%} -> "
                      f"{gs['coverage_after']:.2%} after fill")
            if name == "dsm":
                dsm = arr
            else:
                dtm = arr

    stats["dsm_coverage"] = (float(np.isfinite(dsm).sum()) / n_cells
                             if dsm is not None else None)
    stats["dtm_coverage"] = (float(np.isfinite(dtm).sum()) / n_cells
                             if dtm is not None else None)

    # ---- write ----------------------------------------------------------
    if dsm is not None and out_tif:
        write_tif(dsm, frame, crs, out_tif, nodata=p["nodata"])
        if verbose:
            print(f"[dem] wrote {out_tif}")
    if want == "both":
        if dsm is not None and out_dsm:
            write_tif(dsm, frame, crs, out_dsm, nodata=p["nodata"])
            if verbose:
                print(f"[dem] wrote {out_dsm}")
        if dtm is not None and out_dtm:
            write_tif(dtm, frame, crs, out_dtm, nodata=p["nodata"])
            if verbose:
                print(f"[dem] wrote {out_dtm}")

    return {"dsm": dsm, "dtm": dtm, "frame": frame, "meta": meta,
            "stats": stats, "crs": crs}


def write_tif(Z, frame, crs, out_path, nodata=-9999.0):
    """Write a float32 GeoTIFF on the frame's grid, NaN stored as nodata."""
    import rasterio
    from rasterio.transform import from_origin
    transform = from_origin(frame.bbox[0], frame.bbox[3],
                            frame.gsd_x, frame.gsd_y)
    arr = np.where(np.isfinite(Z), Z, nodata).astype(np.float32)
    with rasterio.open(out_path, "w", driver="GTiff",
                       height=frame.height, width=frame.width, count=1,
                       dtype="float32", crs=crs, transform=transform,
                       nodata=nodata, compress="deflate") as dst:
        dst.write(arr, 1)


def load_dem(path, verbose=True):
    """Read back a raster written here, with its grid metadata."""
    import rasterio
    with rasterio.open(path) as src:
        Z = src.read(1).astype(np.float32)
        b = src.bounds
        nd = src.nodata
        if nd is not None:
            Z = np.where(Z == nd, np.nan, Z)
        meta = {"bbox": (b.left, b.bottom, b.right, b.top),
                "width": src.width, "height": src.height,
                "dx": abs(float(src.res[0])), "dy": abs(float(src.res[1])),
                "nodata": float(nd) if nd is not None else np.nan,
                "crs": src.crs}
    if verbose:
        print(f"[dem] loaded {Path(path).name}: {Z.shape[1]}x{Z.shape[0]} "
              f"@ {meta['dx']:g} m, "
              f"{int(np.isfinite(Z).sum()):,} valid cells")
    return Z, meta
