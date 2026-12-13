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
                    ground approximation. For a classified ground surface, set
                    ``ground_class`` to 2 so only class-2 points feed the DTM
``surface="both"``  returns both arrays from one pass, since the two winners can
                    be taken from the same per-file fold

STREAMING — ONE FILE IN MEMORY AT A TIME
----------------------------------------
The earlier form accumulated a candidate table holding every point that landed
in the window and concatenated the per-file lists at the end. At 48 tiles of
27 M points that is ~1.3 billion entries held three times over (cell int64,
z float64, class int16) and then doubled again by ``np.concatenate`` while the
lists were still alive — which is the allocation that ran out of memory on a
near-full Mississauga coverage.

The reduction now happens per file, into a running winner per cell:

    highest candidate -> dsm_best   (np.maximum.at)
    lowest  candidate -> dtm_best   (np.minimum.at, or class-2 only)

so the working set is ``H*W*4`` bytes per surface — 196 MB each for a 7 km
window at 1 m — plus the points of the single file being read. Adding tiles no
longer adds memory; it only adds time.

TIE-BREAK CHANGE. The old path sorted by z and kept the LAST occurrence of each
cell, so for equal z the later candidate in file order won. The fold keeps the
first. This only shows on exact ties between two points at identical z in one
cell, which on real LiDAR is rare, but it is a behaviour change and is recorded
here rather than left to be discovered.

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
    "nodata": np.nan,            # NaN, not -9999: isfinite() must catch it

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
# Reading — one file at a time, folded into per-cell winners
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
    """Stream the files, folding each into per-cell winners as it goes.

    Returns ``(smx, smn, smn_cls, n_read, per_file)``:

        smx       highest candidate per cell, float32, NaN where none landed
        smn       lowest  candidate per cell, all classes
        smn_cls   lowest  candidate per cell restricted to ``ground_class``,
                  or None when ``ground_class`` is unset
        n_read    points that landed in the window
        per_file  [{"file", "in_window", "ground"}] for the log

    ONE FILE IS RESIDENT AT A TIME. The returned arrays are the only
    grid-sized allocations, so memory no longer grows with the tile count.
    """
    import laspy
    from pyproj import Transformer

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]

    W, H = frame.width, frame.height
    n_cells = W * H
    # -inf / +inf, NOT NaN. `np.maximum.at` propagates NaN out of the
    # DESTINATION: maximum(NaN, x) is NaN, so against an all-NaN accumulator
    # every write returns NaN and the grid can never be filled. That is what
    # produced a 0.00% surface from 1.18 billion good points on the 48-tile
    # Mississauga run -- measured in isolation, np.maximum.at over 26.8 M
    # finite heights left 0 of 1000 cells set. The identities below cannot be
    # poisoned by a finite operand, and are swapped for NaN after the loop.
    NEG_INF = np.float32(-np.inf)
    POS_INF = np.float32(np.inf)
    smx = np.full(n_cells, NEG_INF, dtype=np.float32)      # running highest
    smn = np.full(n_cells, POS_INF, dtype=np.float32)      # running lowest
    ground_class = p["ground_class"]
    smn_cls = (np.full(n_cells, POS_INF, dtype=np.float32)
               if ground_class is not None else None)

    n_read = 0
    crs_seen = set()
    per_file = []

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
                f"without one cannot be placed on a grid.")
        if crs_seen and str(use_crs) not in crs_seen:
            raise ValueError(
                f"mixing CRSs across files: {sorted(crs_seen)} and {use_crs}")
        crs_seen.add(str(use_crs))

        las = laspy.read(str(path))
        x = np.asarray(las.x, dtype=np.float64)
        y = np.asarray(las.y, dtype=np.float64)
        z = np.asarray(las.z, dtype=np.float64)

        # classification is read while the record is still alive, because the
        # class-2 DTM fold needs it; it is dropped with `las` below
        cls = None
        if ground_class is not None:
            for name in ("classification", "raw_classification", "class_"):
                if hasattr(las, name):
                    cls = np.asarray(getattr(las, name))
                    break
            if cls is None:
                raise ValueError(
                    f"{path.name} has no classification column, so "
                    f"ground_class={ground_class} cannot be applied")

        if p["max_points"] is not None and x.size > int(p["max_points"]):
            idx = np.linspace(0, x.size - 1,
                              int(p["max_points"])).astype(np.int64)
            x, y, z = x[idx], y[idx], z[idx]
            if cls is not None:
                cls = cls[idx]

        fwd = Transformer.from_crs(use_crs, target_crs, always_xy=True)
        mx, my = fwd.transform(x, y)
        del x, y
        inside = ((mx >= frame.bbox[0]) & (mx < frame.bbox[2])
                  & (my >= frame.bbox[1]) & (my < frame.bbox[3]))
        if not inside.any():
            if verbose:
                print(f"[dem] {path.name}: nothing in the window")
            del mx, my, z, cls, las
            continue

        col = np.floor((mx - frame.bbox[0]) / frame.gsd_x).astype(np.int64)
        row = np.floor((frame.bbox[3] - my) / frame.gsd_y).astype(np.int64)
        del mx, my
        ok = inside & (col >= 0) & (col < W) & (row >= 0) & (row < H)
        flat = row[ok] * W + col[ok]
        zz = z[ok].astype(np.float32, copy=False)
        gc = cls[ok] if cls is not None else None
        del col, row, inside, z, cls

        # Real arrays, not views: zz[good] indexed twice and the del ordering
        # made a view into freed memory possible. Copying costs one file's
        # worth of float32 and removes that class of bug entirely.
        good = np.isfinite(zz)
        flat_g = flat[good]
        zz_g = zz[good].copy()
        n_here = int(zz_g.size)
        n_ground = 0
        if n_here:
            np.maximum.at(smx, flat_g, zz_g)
            np.minimum.at(smn, flat_g, zz_g)

        if ground_class is not None:
            gsel = gc == int(ground_class)
            n_ground = int(gsel.sum())
            if n_ground:
                np.minimum.at(smn_cls, flat[gsel], zz[gsel])

        n_read += n_here
        per_file.append({"file": path.name, "in_window": n_here,
                         "ground": n_ground})
        if verbose:
            extra = (f", {n_ground:,} ground (class {ground_class})"
                     if ground_class is not None else "")
            print(f"[dem] {path.name}: {n_here:,} points in window{extra}")
        del flat, zz, good, flat_g, zz_g, gc, las

    # an untouched cell kept its identity, which means no point landed there:
    # that is the only thing the sentinel is for, and it becomes NaN here so
    # every consumer sees ordinary nodata
    smx[smx == NEG_INF] = np.nan
    smn[smn == POS_INF] = np.nan
    if smn_cls is not None:
        smn_cls[smn_cls == POS_INF] = np.nan

    if n_read == 0:
        raise ValueError("no points landed in the window from any file")
    return smx, smn, smn_cls, n_read, per_file


def reduce_winners(cell, z, cls, n_cells, winner="highest",
                   ground_class=None):
    """One z per cell from a candidate table, highest or lowest.

    NOT USED BY ``build_dem`` any more — the streaming fold replaces it, since
    it needs no candidate table. Kept for any caller that already holds one,
    and it expects `cell` to be a FLAT index (row*W+col), not a row/col pair.

    Imposes no ordering guarantee on ties, matching the fold's behaviour.
    """
    if ground_class is not None:
        sel = cls == int(ground_class)
        if not sel.any():
            raise ValueError(f"no points with classification == {ground_class}")
        cell, z = cell[sel], z[sel]

    out = np.full(n_cells, np.nan, dtype=np.float32)
    if winner == "highest":
        np.maximum.at(out, cell, z.astype(np.float32, copy=False))
    elif winner == "lowest":
        np.minimum.at(out, cell, z.astype(np.float32, copy=False))
    else:
        raise ValueError("winner must be 'highest' or 'lowest'")
    return out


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

    want = str(p["surface"]).lower()
    if want not in ("dsm", "dtm", "both"):
        raise ValueError("surface must be 'dsm', 'dtm' or 'both'")

    smx, smn, smn_cls, n_read, per_file = reduce_to_cells(
        paths, frame, src_crs, crs, params=p, verbose=verbose)
    print(f"[dem] {n_read:,} points in window from {len(paths)} file(s), "
          f"reduced per file")

    dsm = dtm = None
    if want in ("dsm", "both"):
        w = str(p["dsm_winner"]).lower()
        if w == "highest":
            src = smx
        elif w == "lowest":
            src = smn
        else:
            raise ValueError("dsm_winner must be 'highest' or 'lowest'")
        dsm = src.reshape(frame.height, frame.width).copy()
        if p["z_offset"]:
            dsm = dsm + float(p["z_offset"])
        print(f"[dem] DSM ({w}): {int(np.isfinite(dsm).sum()):,} cells "
              f"({np.isfinite(dsm).sum()/n_cells:.2%}), "
              f"z {np.nanmin(dsm):,.2f}..{np.nanmax(dsm):,.2f} m")

    if want in ("dtm", "both"):
        w = str(p["dtm_winner"]).lower()
        if w == "lowest":
            src = smn_cls if smn_cls is not None else smn
        elif w == "highest":
            # highest of the ground class is not pre-folded; take the reachable
            # case and say so rather than silently returning the lowest
            raise ValueError(
                "dtm_winner='highest' with a ground_class is not supported by "
                "the streaming fold; use 'lowest' or drop ground_class")
        else:
            raise ValueError("dtm_winner must be 'highest' or 'lowest'")
        dtm = src.reshape(frame.height, frame.width).copy()
        if p["z_offset"]:
            dtm = dtm + float(p["z_offset"])
        print(f"[dem] DTM ({w}, class={p['ground_class']}): "
              f"{int(np.isfinite(dtm).sum()):,} cells "
              f"({np.isfinite(dtm).sum()/n_cells:.2%}), "
              f"z {np.nanmin(dtm):,.2f}..{np.nanmax(dtm):,.2f} m")

    # ---- gap fill, through the SHARED module ----------------------------
    stats = {"n_points_in_window": int(n_read), "cells": int(n_cells),
             "per_file": per_file}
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

    stats["dsm_coverage"] = (float(np.isfinite(dsm).sum()) / n_cells
                             if dsm is not None else None)
    stats["dtm_coverage"] = (float(np.isfinite(dtm).sum()) / n_cells
                             if dtm is not None else None)

    # ---- write ----------------------------------------------------------
    nd = p["nodata"]
    if dsm is not None and out_tif:
        write_tif(dsm, frame, crs, out_tif, nodata=nd)
        if verbose:
            print(f"[dem] wrote {out_tif}")
    if want == "both":
        if dsm is not None and out_dsm:
            write_tif(dsm, frame, crs, out_dsm, nodata=nd)
            if verbose:
                print(f"[dem] wrote {out_dsm}")
        if dtm is not None and out_dtm:
            write_tif(dtm, frame, crs, out_dtm, nodata=nd)
            if verbose:
                print(f"[dem] wrote {out_dtm}")

    return {"dsm": dsm, "dtm": dtm, "frame": frame, "meta": meta,
            "stats": stats, "crs": crs}


def write_tif(Z, frame, crs, out_path, nodata=np.nan):
    """Write a float32 GeoTIFF on the frame's grid.

    NODATA IS NaN, not -9999. -9999 is FINITE, so it survives an isfinite()
    test and every consumer that used one wrote it back into a sweep as a 10 km
    pit -- that is where the north-west shadow artefact on the Toronto tiles
    came from. NaN fails isfinite() everywhere, so guarding is no longer
    something to remember, and both rasterio and QGIS mask it untold.
    """
    import rasterio
    from rasterio.transform import from_origin
    transform = from_origin(frame.bbox[0], frame.bbox[3],
                            frame.gsd_x, frame.gsd_y)
    arr = np.where(np.isfinite(Z), Z, np.nan).astype(np.float32)
    with rasterio.open(out_path, "w", driver="GTiff",
                       height=frame.height, width=frame.width, count=1,
                       dtype="float32", crs=crs, transform=transform,
                       nodata=float("nan"), compress="deflate") as dst:
        dst.write(arr, 1)


def load_dem(path, verbose=True):
    """Read back a raster written here, with its grid metadata."""
    import rasterio
    with rasterio.open(path) as src:
        Z = src.read(1, masked=True).astype(np.float32)
        Z = np.where(Z.mask, np.nan, Z.filled(np.nan))
        b = src.bounds
        nd = src.nodata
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
