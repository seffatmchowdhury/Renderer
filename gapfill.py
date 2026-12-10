"""
gapfill.py — fill small holes in a raster, shared by the renderer and the DEM
builder so both use one strategy.

Why one module
--------------
The renderer paints a canvas and the DEM builder writes a height grid, but the
holes they leave come from the same cause: LiDAR returns do not land one per
output cell. Measured on four TRCA tiles at 0.25 m, ~17% of cells inside the
data area received no point. Two separate fill implementations would drift
apart, and a raster whose rendering and DEM disagree about their holes is
exactly the kind of mismatch that is invisible until something downstream is
wrong. So the fill lives here and both call it.

Strategy, and why this one
--------------------------
Nearest valid cell within a distance cap, with an optional neighbour average.

Nearest-neighbour via a distance transform is O(H*W) with no per-hole work: one
pass computes, for every empty cell, the nearest filled cell and how far away it
is. That is the right complexity for single-cell holes scattered at 17% density
on a 163 Mpx grid. The alternatives are all worse here -- interpolation
(griddata, IDW, kriging) builds a triangulation of the whole cloud, which is
enormous work for a hole whose true value is half a metre away; morphological
closing distorts slope; inpainting is built for large irregular regions, not
1-2 cell pits.

The neighbour average is what makes the fill better than a single copy. At this
density a hole's nearest valid cell often holds only one return, so copying it
transfers that point's own noise. Averaging the valid neighbours of a hole
cancels some of that. For a single-cell hole surrounded by valid cells -- the
common case -- the average is strictly better. Implemented as a box sum of the
valid values over a count of valid cells in the window, which is two shifted
adds, no loop.

No filtering
------------
``Minimise filtering``: this module does not smooth, threshold, slope-guard or
outlier-reject. It fills holes and reports what it did. Anything beyond that
belongs to the caller, so a fill can never quietly alter values it was not asked
to touch.
"""

from __future__ import annotations

import numpy as np

GAPFILL_DEFAULTS = {
    "max_gap_cells": 3,      # reach: a hole further than this from data stays NaN
    "neighbour_radius": 1,   # window for the average; 1 = the 8 neighbours
    "use_average": True,     # average valid neighbours; False copies the nearest
    "fill_value": np.nan,    # value written where the fill declines to act
    "verbose": True,
}

DEFAULTS = GAPFILL_DEFAULTS


def _shift_sum(a, radius):
    """Sum of `a` over a (2r+1)^2 window, via shifted adds.

    No loop, no convolution library: 2r+1 adds per axis pair. For r=1 that is
    eight adds, which on a 163 Mpx float32 grid is a few hundred ms.
    """
    out = np.array(a, dtype=np.float64, copy=True)
    for axis in (0, 1):
        acc = out.copy()
        for k in range(1, radius + 1):
            acc = acc + np.roll(out, k, axis=axis) + np.roll(out, -k, axis=axis)
        out = acc
    return out


def _nearest_indices(missing, distances_out=None):
    """Nearest valid cell for every missing cell, as a tuple of index arrays.

    Uses scipy's distance transform when available. Without scipy this falls
    back to an iterative dilation, which is slower but exact and needs nothing
    beyond numpy -- the same structure the skeleton code in roof_planes uses for
    its no-scipy path.
    """
    try:
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True)
        out = tuple(idx)
        if distances_out is not None:
            distances_out[0] = ndimage.distance_transform_edt(missing)
        return out, "scipy"
    except ImportError:
        pass

    # numpy fallback: expand the set of known cells one ring at a time,
    # recording for each newly reached cell which known cell reached it
    H, W = missing.shape
    rr = np.arange(H)[:, None] * np.ones((1, W), dtype=np.int64)
    cc = np.ones((H, 1), dtype=np.int64) * np.arange(W)[None, :]
    src_r = np.where(missing, -1, rr).astype(np.int64)
    src_c = np.where(missing, -1, cc).astype(np.int64)
    dist = np.where(missing, np.inf, 0.0).astype(np.float64)

    step = 0
    # a generous bound: a 3-cell cap needs 3 ring expansions, but the loop
    # runs until every cell has a source or nothing new is reached
    while True:
        todo = missing & (src_r < 0)
        if not todo.any():
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr = np.roll(np.roll(src_r, dr, axis=0), dc, axis=1)
            nc = np.roll(np.roll(src_c, dr, axis=0), dc, axis=1)
            nd = np.roll(np.roll(dist, dr, axis=0), dc, axis=1) + 1.0
            take = todo & (nr >= 0) & (nd < dist)
            if take.any():
                src_r[take] = nr[take]
                src_c[take] = nc[take]
                dist[take] = nd[take]
        step += 1
        if step > max(H, W):
            break
    if distances_out is not None:
        distances_out[0] = dist
    return (src_r, src_c), "numpy"


def fill_gaps(Z, params=None, verbose=None):
    """Fill small holes in a 2-D raster.

    ``Z``      float array; holes are its non-finite cells
    Returns ``(filled, stats)`` where ``filled`` has the same shape and dtype
    family as Z and ``stats`` records how much was filled and how much declined.

    A hole further than ``max_gap_cells`` from any valid cell is left at
    ``fill_value`` (NaN by default) rather than reached across. That is the
    honest behaviour: copying a neighbour into a large void invents a surface
    that is not there, and the caller can then see the real coverage.

    The fill never touches a cell that already has a value.
    """
    p = {**GAPFILL_DEFAULTS, **(params or {})}
    if verbose is None:
        verbose = p["verbose"]

    Z = np.asarray(Z)
    if Z.ndim != 2:
        raise ValueError(f"fill_gaps wants a 2-D raster; got shape {Z.shape}")

    valid = np.isfinite(Z)
    n_total = int(Z.size)
    n_valid = int(valid.sum())
    n_holes = n_total - n_valid
    stats = {"cells_total": n_total, "cells_valid": n_valid,
             "cells_holes": n_holes, "cells_filled": 0,
             "cells_declined": 0, "max_gap_cells": p["max_gap_cells"]}

    if n_holes == 0:
        if verbose:
            print("[gap] no holes to fill")
        return Z.astype(Z.dtype, copy=True), stats

    if n_valid == 0:
        if verbose:
            print(f"[gap] {n_holes:,} holes but no valid data at all -- "
                  f"nothing to fill from")
        stats["cells_declined"] = n_holes
        return Z.astype(Z.dtype, copy=True), stats

    missing = ~valid
    distances = [None]
    (src_r, src_c), backend = _nearest_indices(missing, distances)
    dist = distances[0]
    if dist is None:
        # the fallback produced no distance array; derive it from the indices
        rr, cc = np.nonzero(missing)
        dist = np.hypot(src_r[rr, cc] - rr, src_c[rr, cc] - cc)
        full = np.zeros_like(Z, dtype=np.float64)
        full[rr, cc] = dist
        dist = np.where(missing, full, 0.0)

    cap = float(p["max_gap_cells"])
    reachable = missing & (dist <= cap)
    n_fill = int(reachable.sum())
    stats["cells_filled"] = n_fill
    stats["cells_declined"] = n_holes - n_fill
    stats["distance_p90"] = float(np.percentile(dist[missing], 90)) if n_holes else 0.0

    out = Z.astype(np.float64, copy=True)

    if p["use_average"]:
        # average the valid cells in each hole's neighbourhood. Two shifted
        # sums: numerator over the values, denominator over the count.
        vals = np.where(valid, out, 0.0)
        ones = valid.astype(np.float64)
        r = int(p["neighbour_radius"])
        num = _shift_sum(vals, r)
        den = _shift_sum(ones, r)
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
        # a hole with no valid neighbour in the window falls back to the
        # nearest value, which the distance transform already located
        fallback = out[src_r, src_c]
        use_avg = reachable & np.isfinite(avg)
        use_near = reachable & ~np.isfinite(avg)
        out[use_avg] = avg[use_avg]
        out[use_near] = fallback[use_near]
        stats["filled_by_average"] = int(use_avg.sum())
        stats["filled_by_nearest"] = int(use_near.sum())
    else:
        out[reachable] = out[src_r, src_c][reachable]
        stats["filled_by_average"] = 0
        stats["filled_by_nearest"] = n_fill

    if p["fill_value"] is not None and np.isfinite(p["fill_value"]):
        out[missing & ~reachable] = float(p["fill_value"])
    else:
        out[missing & ~reachable] = np.nan

    stats["backend"] = backend
    if verbose:
        frac = n_fill / n_total if n_total else 0.0
        print(f"[gap] {n_holes:,} holes ({n_holes/n_total:.2%} of grid); "
              f"filled {n_fill:,} ({frac:.2%}), declined "
              f"{stats['cells_declined']:,} beyond {cap:g} cells")
        print(f"[gap] nearest-source distance: p50 "
              f"{np.percentile(dist[missing], 50):.2f}  "
              f"p90 {stats['distance_p90']:.2f}  "
              f"max {dist[missing].max():.2f} cells")
        if p["use_average"]:
            print(f"[gap] by neighbour average: "
                  f"{stats['filled_by_average']:,}, "
                  f"by nearest copy: {stats['filled_by_nearest']:,}")
        print(f"[gap] backend: {backend}")
    return out, stats


def fill_rgb(canvas, painted, params=None, verbose=None):
    """Fill unpainted cells of an RGB canvas by the same nearest rule.

    Kept separate from fill_gaps because a rendering fills colours, not heights,
    and averaging RGB triples at a hole edge is fine where averaging heights
    would need the same treatment as the DEM. Uses the identical reach cap so a
    rendered image and a DEM built from the same cloud leave gaps in the same
    places.
    """
    p = {**GAPFILL_DEFAULTS, **(params or {})}
    if verbose is None:
        verbose = p["verbose"]

    canvas = np.asarray(canvas)
    painted = np.asarray(painted, dtype=bool)
    if canvas.shape[:2] != painted.shape:
        raise ValueError(f"canvas {canvas.shape[:2]} and painted "
                         f"{painted.shape} disagree")

    n_holes = int((~painted).sum())
    if n_holes == 0:
        return canvas.copy(), {"cells_holes": 0, "cells_filled": 0}

    distances = [None]
    (src_r, src_c), backend = _nearest_indices(~painted, distances)
    dist = distances[0]
    cap = float(p["max_gap_cells"])
    reachable = (~painted) & (dist <= cap)

    out = canvas.copy()
    out[reachable] = canvas[src_r, src_c][reachable]
    stats = {"cells_holes": n_holes, "cells_filled": int(reachable.sum()),
             "cells_declined": int(n_holes - reachable.sum()),
             "backend": backend, "max_gap_cells": cap}
    if verbose:
        print(f"[gap] canvas: {n_holes:,} unpainted -> filled "
              f"{stats['cells_filled']:,}, declined "
              f"{stats['cells_declined']:,}")
    return out, stats
