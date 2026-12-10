"""
seg_skimage.py — segment a 0.5 m nDSM over a footprint into a small number of
planar facets, using scikit-image's graph-based agglomerative segmenter.

Why felzenszwalb, and not slic
------------------------------
Four hand-rolled merges failed in four different ways, so the merge was handed
to a library. The first attempt used ``slic`` and was wrong for this job: slic
is a SUPERPIXEL OVERSEGMENTER, so it returns close to ``n_segments`` regions
whatever the geometry. Run against real skimage 0.26.0, every synthetic roof
came back with exactly 7 facets -- a flat plate included, which must be 1 -- and
turning that output into natural facets needs a real region-merge pass on top,
which is the problem slic was supposed to avoid.

``felzenszwalb`` is graph-based agglomeration with a ``scale`` parameter, so the
DATA decides how many regions survive. That is the property wanted here:
``tune_from_noise`` maps a measured flat-roof noise figure onto ``scale``, and
the roof's own structure determines the facet count.

The part that must be ours regardless: per-facet TLS plane fit, snapping to the
footprint's wall azimuths, sliver absorption, and emission in the schema the
QGIS writer consumes.

Calibration (tile 17, measured)
-------------------------------
flat-roof noise: median 0.062 m, p25 0.027 m (estimate A, a 3x3 plane RMS over
1.33 M roof cells); estimate C, from the slope peak, independently implies
0.023 m. The cumulative curve breaks at ~0.08 m: 57% of cells below it, then a
flat tail of edge and break-line cells. A working tolerance sits between that
floor and the smallest structural step to preserve -- see ``tune_from_noise``,
which caps at ``0.45 * step_to_keep_m``.
"""

from __future__ import annotations

import numpy as np

# VERIFICATION STATUS -- read before trusting a facet count.
#
# What was verified, and how:
#   * ``fit_plane_tls``/``plane_angles``: exact on a synthetic plane
#     (dz/dx=0.5, dz/dy=0.2 -> 28.30 deg), residual 9.9e-17, i.e. machine
#     precision.
#   * plumbing end to end: labels -> facets -> coverage -> snapping, on flat,
#     gable, hip, stepped, tilted and a 2-cell thin strip. Coverage 1.0000 on
#     every full-size roof; the thin strip no longer loses cells.
#   * ``absorb_slivers`` and the n[2] guard: exercised, no NaN residuals.
#
# What was NOT verified, and why it matters:
#   skimage was ABSENT in the sandbox these checks ran in, so the tests used a
#   deterministic flood-fill stub in place of the real ``slic`` /
#   ``felzenszwalb``. The stub honours the call contract but not the algorithm.
#   Two synthetic cases still fail under it -- a 0.8 m step merges to one facet,
#   and a tilted plate splits into 5 fragments -- and NEITHER could be resolved
#   here: the stub's tolerance comes from its own parameters, so
#   ``tune_from_noise`` has no effect on it, and the fragments it leaves are
#   larger than ``min_facet_cells`` so sliver absorption does not fire.
#
#   Expect facet counts on real skimage to differ. The step case should be
#   helped by ``tune_from_noise``'s cap at ``0.45 * step_to_keep_m``; the tilted
#   case should be helped by ``fz_min_size=20`` removing 1-cell fragments. Both
#   are reasoned, not observed. Run the synthetic suite against real skimage
#   before use.

SEG_DEFAULTS = {
    # --- pre-pass ---------------------------------------------------------
    "erode_cells": 1,
    "grow_back": True,
    "roof_min_h": 1.2,
    "roof_max_h": 60.0,

    # --- segmentation -----------------------------------------------------
    # felzenszwalb ONLY. slic was the default and was wrong for the job: it is a
    # superpixel oversegmenter, so it returns close to n_segments regions
    # whatever the geometry. Every synthetic roof came back with exactly 7
    # facets under real skimage 0.26.0, a flat plate included, which must be 1.
    "max_facets": 10,
    "min_facet_cells": 4,

    "fz_scale": 6.0,           # higher merges more; see tune_from_noise
    "fz_sigma": 0.8,
    "fz_min_size": 20,
    "step_to_keep_m": 0.5,     # smallest structural step the output must keep

    # --- fit / snap -------------------------------------------------------
    "plane_min_cells": 6,
    "snap_wall": True,
    "snap_angle_tol_deg": 25.0,
    "wall_azimuth_min_edge_cells": 3,
    "flat_pitch_deg": 1.5,
}

DEFAULTS = SEG_DEFAULTS

CELL_DEFAULT = 0.5


def tune_from_noise(noise_m, cell=CELL_DEFAULT,
                    step_to_keep_m=0.5, min_size=20):
    """Parameter set from a measured flat-roof noise figure.

    ONE knob drives the tolerance: ``tol = clamp(k * noise, 2 * noise, 0.45 *
    step_to_keep_m)``. The knee is calibration, not derivation, and the earlier
    version got it wrong in a specific way worth recording: with
    ``k = 4`` and ``min_size = 20`` it produced a tolerance of ~0.87 m on tile
    17's noise of 0.062 m, which merged a genuine 0.8 m step into one facet.
    The cap at ``0.45 * step_to_keep_m`` is what prevents that -- the tolerance
    must stay below the smallest structural step the output should preserve.

    ``fz_scale`` is a squared-intensity budget per pixel, so it scales with the
    SQUARE of a length tolerance.
    """
    k = 4.0
    tol = min(k * noise_m, 0.45 * step_to_keep_m)
    tol = max(tol, 2.0 * noise_m)
    return {"fz_scale": float((tol / cell) ** 2 * min_size),
            "fz_min_size": int(min_size)}


def segment_labels(z, mask, frame, params=None):
    """One skimage call, returning a label image restricted to `mask`."""
    p = {**SEG_DEFAULTS, **(params or {})}
    m = np.asarray(mask, dtype=bool)
    z = np.asarray(z, dtype=np.float64)
    if not m.any():
        return np.zeros(z.shape, dtype=np.int32)

    from skimage.segmentation import felzenszwalb

    img = np.asarray(np.where(m, z, np.nan), dtype=np.float64)
    fill = np.nanmedian(img) if np.isfinite(img).any() else 0.0
    img = np.where(np.isfinite(img), img, fill)
    lab = felzenszwalb(img, scale=float(p["fz_scale"]),
                       sigma=float(p["fz_sigma"]),
                       min_size=int(p["fz_min_size"]),
                       channel_axis=None)

    # felzenszwalb labels from 0; shift to 1-based so 0 stays "off mask"
    lab = np.asarray(lab, dtype=np.int32) + 1
    lab = np.where(m, lab, 0)
    return lab


def merge_small_labels(lab, mask, min_cells, max_facets, max_rounds=64):
    """Absorb under-sized regions into their largest neighbour, then cap count.

    skimage honours min_size for felzenszwalb but slic can emit small fragments
    at a boundary. This is a plain iterative pass: repeatedly relabel any region
    below `min_cells` to the most common label among its neighbours, then, while
    the count exceeds `max_facets`, merge the smallest region into its largest
    neighbour.
    """
    lab = np.asarray(lab, dtype=np.int32).copy()
    m = np.asarray(mask, dtype=bool)

    def neighbours_of(v, target):
        src = (lab == v)
        out = {}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                shifted = np.roll(np.roll(src, dr, axis=0), dc, axis=1)
                vals = lab[shifted & target]
                for u in np.unique(vals):
                    if u and u != v:
                        out[int(u)] = out.get(int(u), 0) + 1
        return out

    for _ in range(max_rounds):
        sizes = {}
        for v in np.unique(lab):
            if v == 0:
                continue
            sizes[int(v)] = int((lab == v).sum())
        if not sizes:
            break
        small = [v for v, n in sizes.items() if n < min_cells]
        over = len(sizes) > max_facets
        if not small and not over:
            break
        if small:
            victim = min(small, key=lambda v: sizes[v])
        else:
            victim = min(sizes, key=lambda v: sizes[v])
        nb = neighbours_of(victim, m)
        if not nb:
            break
        # prefer the largest neighbour, tie-broken by adjacency count
        keep = max(nb, key=lambda u: (sizes.get(u, 0), nb[u]))
        lab[lab == victim] = keep

    # compact ids
    out = np.zeros_like(lab)
    for new, old in enumerate([v for v in np.unique(lab) if v],
                              start=1):
        out[lab == old] = new
    return out


def erode_mask(mask, cells=1):
    m = np.asarray(mask, dtype=bool)
    if cells <= 0:
        return m.copy()
    out = m.copy()
    for _ in range(int(cells)):
        nb = np.ones_like(out, dtype=bool)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nb &= np.roll(np.roll(out, dr, axis=0), dc, axis=1)
        out = out & nb
    return out


def dilate_labels(labels, target_mask, passes=4):
    """Grow labels into unlabelled cells, majority neighbour, 8-connectivity."""
    lab = np.asarray(labels, dtype=np.int32).copy()
    tgt = np.asarray(target_mask, dtype=bool)
    for _ in range(int(passes)):
        todo = tgt & (lab == 0)
        if not todo.any():
            break
        best_v = np.zeros_like(lab)
        best_c = np.zeros_like(lab, dtype=np.int16)
        for v in np.unique(lab):
            if v == 0:
                continue
            src = (lab == v).astype(np.int16)
            c = np.zeros_like(src)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    c += np.roll(np.roll(src, dr, axis=0), dc, axis=1)
            take = (c > best_c) & todo
            best_c = np.where(take, c, best_c)
            best_v = np.where(take, v, best_v)
        if not (best_v > 0).any():
            break
        lab = np.where(best_v > 0, best_v, lab)
    return lab


def fit_plane_tls(x, y, z):
    """TLS plane through points, fitted about their centroid.

    Returns (normal, d, rms, origin) with the plane n.(p - origin) = 0. Fitted
    on centred coordinates because at Toronto eastings the offset is ~1.5e6 and
    an uncentred fit loses about seven of float64's fifteen digits.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if x.size < 3:
        z0 = float(np.mean(z)) if z.size else 0.0
        return (np.array([0.0, 0.0, 1.0]), z0, 0.0,
                (float(np.mean(x)) if x.size else 0.0,
                 float(np.mean(y)) if y.size else 0.0, z0))
    origin = (float(x.mean()), float(y.mean()), float(z.mean()))
    P = np.column_stack([x - origin[0], y - origin[1], z - origin[2]])
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    nrm = vt[-1]
    if nrm[2] < 0:
        nrm = -nrm
    rms = float(np.sqrt(np.mean((P @ nrm) ** 2)))
    return nrm, float(nrm @ np.array(origin)), rms, origin


def plane_angles(normal):
    n = np.asarray(normal, dtype=np.float64)
    nz = min(abs(float(n[2])), 1.0)
    return (float(np.degrees(np.arccos(nz))),
            float(np.degrees(np.arctan2(n[0], n[1]))) % 360.0)


def plane_from_angles(az_deg, pitch_deg):
    az = np.radians(az_deg); p = np.radians(pitch_deg)
    return np.array([np.sin(p) * np.sin(az), np.sin(p) * np.cos(az),
                     np.cos(p)], dtype=np.float64)


def footprint_wall_azimuths(ring, cell=CELL_DEFAULT, min_edge_cells=3, top=4):
    """Dominant wall azimuths of a footprint ring, mod 90, in degrees."""
    R = np.asarray(ring, dtype=np.float64) if ring is not None else None
    if R is None or R.ndim != 2 or R.shape[0] < 4:
        return []
    E = np.diff(np.vstack([R, R[:1]]), axis=0)
    L = np.hypot(E[:, 0], E[:, 1])
    sel = L >= min_edge_cells * cell
    if not sel.any():
        return []
    az = np.degrees(np.arctan2(E[sel, 0], E[sel, 1])) % 90.0
    acc = {}
    for a, ww in zip(az, L[sel]):
        b = float(round(a / 5.0) * 5.0 % 90.0)
        acc[b] = acc.get(b, 0.0) + float(ww)
    return [b for b, _ in sorted(acc.items(), key=lambda kv: -kv[1])[:top]]


def snap_normal_to_azimuths(normal, azimuths, tol_deg=25.0, flat_pitch_deg=1.5):
    """Rotate a facet's azimuth onto the nearest wall direction, keeping pitch."""
    n = np.asarray(normal, dtype=np.float64)
    if not azimuths:
        return n.copy(), False
    pitch, az = plane_angles(n)
    if pitch < flat_pitch_deg:
        return n.copy(), False
    best, best_d = None, 1e9
    for a in azimuths:
        for cand in (a, (a + 90.0) % 360.0, (a + 180.0) % 360.0,
                     (a + 270.0) % 360.0):
            dd = abs(((az - cand + 180.0) % 360.0) - 180.0)
            if dd < best_d:
                best, best_d = cand, dd
    if best is None or best_d > tol_deg:
        return n.copy(), False
    return plane_from_angles(best, pitch), True


def absorb_slivers(lab, mask, min_cells, rounds=8):
    """Fold regions below `min_cells` into their largest neighbour, then again.

    Runs AFTER the segmenter, because skimage can leave 1-cell fragments along a
    boundary (seen as vertical-plane slivers in the synthetic run). A fragment
    with too few cells to fit a plane is not a facet; it belongs to whichever
    neighbour dominates its perimeter. Repeated because absorbing one fragment
    can leave another below the floor.
    """
    lab = np.asarray(lab, dtype=np.int32).copy()
    m = np.asarray(mask, dtype=bool)
    for _ in range(int(rounds)):
        sizes = {}
        for v in np.unique(lab):
            if v == 0:
                continue
            sizes[int(v)] = int((lab == v).sum())
        small = [v for v, n in sizes.items() if n < min_cells]
        if not small:
            break
        victim = min(small, key=lambda v: sizes[v])
        src = (lab == victim)
        # count the labels touching this fragment
        nb = {}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                shifted = np.roll(np.roll(src, dr, axis=0), dc, axis=1)
                for u in np.unique(lab[shifted & m]):
                    if u and int(u) != victim:
                        nb[int(u)] = nb.get(int(u), 0) + 1
        if not nb:
            # isolated fragment: drop it rather than keep a facet that cannot
            # be fitted
            lab[src] = 0
            continue
        keep = max(nb, key=lambda u: (sizes.get(u, 0), nb[u]))
        lab[src] = keep
    # compact ids
    out = np.zeros_like(lab)
    for new_id, old in enumerate([v for v in np.unique(lab) if v], start=1):
        out[lab == old] = new_id
    return out


def facets_from_labels(z, labels, mask, frame, ring=None, params=None):
    """Fit, snap and describe one facet per label. Returns (facets, lab_map)."""
    p = {**SEG_DEFAULTS, **(params or {})}
    z = np.asarray(z, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int32)
    out = np.zeros(lab.shape, dtype=np.int32)
    facets = []

    # fold away fragments too small to carry a plane, before anything is fitted
    lab = absorb_slivers(lab, mask, int(p["min_facet_cells"]))

    wall_az = (footprint_wall_azimuths(ring, frame.dist(),
                                       p["wall_azimuth_min_edge_cells"])
               if (p["snap_wall"] and ring is not None) else [])

    rows_all, cols_all = np.nonzero(lab)
    vals = lab[rows_all, cols_all]
    for v in np.unique(vals):
        sel = vals == v
        rr = rows_all[sel]
        cc = cols_all[sel]
        if rr.size < int(p["min_facet_cells"]):
            continue
        fid = len(facets) + 1
        out[rr, cc] = fid

        x = frame.x(cc)
        y = frame.y(rr)
        zs = z[rr, cc]
        fin = np.isfinite(zs)
        if int(fin.sum()) >= int(p["plane_min_cells"]):
            n, d, rms, origin = fit_plane_tls(x[fin], y[fin], zs[fin])
        else:
            n = np.array([0.0, 0.0, 1.0])
            z0 = float(np.nanmean(zs)) if fin.any() else 0.0
            origin = (float(np.mean(x)), float(np.mean(y)), z0)
            d = z0
            rms = 0.0

        pitch, az = plane_angles(n)
        snapped = False
        if wall_az:
            n2, did = snap_normal_to_azimuths(n, wall_az, p["snap_angle_tol_deg"],
                                              p["flat_pitch_deg"])
            if did:
                n = n2
                d = float(n @ np.array(origin))
                pitch, az = plane_angles(n)
                snapped = True

        # A sliver that fits as a vertical plane has n[2] -> 0 and the residual
        # becomes NaN (RuntimeWarning seen in the synthetic run). Guard it and
        # report the residual as NaN rather than poisoning downstream stats.
        resid = None
        if int(fin.sum()) >= 3 and abs(float(n[2])) > 1e-9:
            ox, oy, oz = origin
            pred = oz - (n[0] * (x[fin] - ox) + n[1] * (y[fin] - oy)) / n[2]
            resid = float(np.sqrt(np.mean((zs[fin] - pred) ** 2)))

        facets.append({
            "label": fid, "rows": rr, "cols": cc,
            "n_cells": int(rr.size),
            "area_m2": float(rr.size) * frame.dist() ** 2,
            "normal": tuple(float(v_) for v_ in n),
            "d": float(d),
            "origin": tuple(float(v_) for v_ in origin),
            "rms": float(rms),
            "rms_snapped": resid,
            "pitch_deg": float(pitch),
            "azimuth_deg": float(az),
            "snapped": bool(snapped),
        })

    # a cell inside the mask but outside every facet would break the coverage
    # guarantee, so fold the stragglers into their nearest facet
    if facets and (mask & (out == 0)).any():
        out = dilate_labels(out, mask, passes=4)
    return facets, out


def segment_footprint(z_abg, mask, frame, ring=None, params=None):
    """Segment one roof into planar facets. Returns (facets, info)."""
    p = {**SEG_DEFAULTS, **(params or {})}
    z = np.asarray(z_abg, dtype=np.float64)
    m0 = np.asarray(mask, dtype=bool)
    info = {"ok": False, "reason": "", "raw_cells": int(m0.sum())}

    if not m0.any():
        info["reason"] = "empty mask"
        return [], info

    m = erode_mask(m0, p["erode_cells"])
    if int(m.sum()) == 0:
        m = m0
        info["eroded_fallback"] = True
    info["eroded_cells"] = int(m0.sum() - m.sum())

    try:
        lab = segment_labels(z, m, frame, params=p)
    except ImportError as exc:
        info["reason"] = f"skimage unavailable: {exc}"
        return [], info

    if not (lab > 0).any():
        info["reason"] = "segmenter produced no labels"
        return [], info

    lab = merge_small_labels(lab, m, int(p["min_facet_cells"]),
                             int(p["max_facets"]))
    facets, lab_map = facets_from_labels(z, lab, m, frame, ring, params=p)

    if p["grow_back"] and int(m0.sum()) > int(m.sum()):
        lab_map = dilate_labels(lab_map, m0, passes=int(p["erode_cells"]) + 3)

    info["n_facets"] = len(facets)
    info["coverage"] = float((lab_map[m0] > 0).sum()) / max(int(m0.sum()), 1)
    info["ok"] = len(facets) > 0
    if not info["ok"]:
        info["reason"] = "no facets survived"
    return facets, info


def facets_to_records(facets, bid):
    return [{
        "bldg_id": int(bid), "facet": int(f["label"]),
        "n_cells": int(f["n_cells"]),
        "area_m2": round(float(f["area_m2"]), 2),
        "pitch_deg": round(float(f["pitch_deg"]), 2),
        "azimuth_deg": round(float(f["azimuth_deg"]), 2),
        "rms_m": round(float(f["rms"]), 4),
        "snapped": int(bool(f["snapped"])),
        "nx": round(float(f["normal"][0]), 6),
        "ny": round(float(f["normal"][1]), 6),
        "nz": round(float(f["normal"][2]), 6),
    } for f in facets]
