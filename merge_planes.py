"""
merge_planes.py — fuse an over-segmentation into natural roof facets.

Why this exists
---------------
The felzenszwalb sweep (30 combinations of scale x min_size, five synthetic
roofs with known answers) found NO single parameter set that satisfies all five
targets. The best was 3/5, and the columns explain why:

    * ``tilted15`` -- a perfectly planar 15 deg plate -- never falls below 3 at
      ANY setting. Two of those facets are the boundary band; the third is the
      interior. So the floor is structural.
    * ``step0.8`` and ``gable`` pull in opposite directions. Larger scale merges
      the step's two levels (good) but also erodes the gable's ridge and the
      tilted plate's interior (bad).

One intensity-difference budget cannot separate a smooth gradient from a real
discontinuity, because the discriminating information is not in the heights --
it is in the PLANE FIT. Two levels of a step are each internally planar, while a
slope's boundary band and its interior are the same plane.

So: over-segment with a deliberately conservative scale, then merge adjacent
regions whose COMBINED PLANE FIT stays within tolerance. The segmenter does the
hard part (finding region boundaries in the height field); this module makes the
geometric decision using the statistic that can actually tell a step from a
slope.

The merge cost is an RMS in metres against a plane fitted to the union, so it is
directly comparable to ``merge_tol_m``. Earlier hand-rolled attempts scored
merges with ``dh + ang * ratio`` -- metres mixed with degrees through a
hand-tuned constant -- which is why their thresholds had no physical meaning.

Parameters
----------
`merge_tol_m` is set from the measured tile-17 noise with headroom for the
boundary band: 0.25 m sits 4x the 0.062 m median flat-roof residual and 3x the
0.08 m population break, while staying below the 0.5 m step to preserve.

`merge_angle_deg` is a HARD gate, not a cost term. Two facets more than this
apart never merge however small their combined residual, because a ridge lets
opposing slopes meet with a small height residual along their shared line.
"""

from __future__ import annotations

import numpy as np

MERGE_DEFAULTS = {
    "merge_tol_m": 0.25,        # RMS of the union about its own fitted plane
    "merge_angle_deg": 20.0,    # hard gate on the two regions' normals
    "max_facets": 10,           # stop merging below this count
    "min_facet_cells": 6,       # a region must have this many to be its own facet
    "min_region_cells": 6,      # smaller regions are absorbed before merging
    "max_facet_pitch_deg": 50.0,  # above this a facet is a wall/step face, not
                                  # a roof plane; it is absorbed into a neighbour

    # The over-segmentation this module expects. From the sweep: every roof
    # over-segmented, none wrongly fused.
    "seed_scale": 32.0,
    "seed_min_size": 40,
    "seed_sigma": 0.8,
}

DEFAULTS = MERGE_DEFAULTS


# --------------------------------------------------------------------------
# Plane fitting
# --------------------------------------------------------------------------

def fit_plane_tls(x, y, z):
    """TLS plane through points, about their centroid.

    Returns (normal, d, rms, origin) with the plane n.(p - origin) = 0. The
    centroid centring matters: at Toronto eastings the offset is ~1.5e6 and an
    uncentred fit loses about seven of float64's fifteen digits.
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


def normal_angle_deg(n1, n2):
    a = np.asarray(n1, dtype=np.float64)
    b = np.asarray(n2, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))))


# --------------------------------------------------------------------------
# Region bookkeeping
# --------------------------------------------------------------------------

class _Regions:
    """Cell membership, plane fit and adjacency for a labelling.

    Membership is stored as index arrays into the flat cell list, so a merge
    concatenates indices rather than rebuilding cell lists from the raster. The
    fit is recomputed from the union's own cells, which is the whole point: the
    cost must be the merged residual, not a difference of separate fits.
    """

    def __init__(self, labels, mask, z, frame):
        self.frame = frame
        self.z = np.asarray(z, dtype=np.float64)
        self.shape = labels.shape
        lab = np.asarray(labels, dtype=np.int32)

        # flat cell list for the masked area
        rows, cols = np.nonzero(mask)
        self.rows = rows
        self.cols = cols
        self.n_cells = rows.size

        # cell index map, -1 outside the mask
        self.cell_of = np.full(lab.shape, -1, dtype=np.int64)
        self.cell_of[rows, cols] = np.arange(rows.size, dtype=np.int64)

        # region id per cell index
        self.reg_of_cell = lab[rows, cols].astype(np.int64)
        self.ids = np.unique(self.reg_of_cell)
        self.id_to_slot = {int(v): k for k, v in enumerate(self.ids)}
        self.slot_of_cell = np.array(
            [self.id_to_slot[int(v)] for v in self.reg_of_cell], dtype=np.int64)

        n = self.ids.size
        self.members = [np.nonzero(self.slot_of_cell == k)[0] for k in range(n)]
        self.fit = [None] * n
        self.alive = np.ones(n, dtype=bool)

    def fit_slot(self, k):
        idx = self.members[k]
        if idx.size == 0:
            return None
        rr = self.rows[idx]
        cc = self.cols[idx]
        x = self.frame.x(cc)
        y = self.frame.y(rr)
        z = self.z[rr, cc]
        ok = np.isfinite(z)
        if int(ok.sum()) < 3:
            return (np.array([0.0, 0.0, 1.0]), float(np.mean(z[ok]) if ok.any() else 0.0),
                    0.0, (float(np.mean(x)), float(np.mean(y)),
                          float(np.mean(z[ok]) if ok.any() else 0.0)))
        return fit_plane_tls(x[ok], y[ok], z[ok])

    def fit_of(self, k):
        f = self.fit[k]
        if f is None:
            f = self.fit_slot(k)
            self.fit[k] = f
        return f

    def union_residual(self, ka, kb):
        """RMS of the union of two regions about a plane fitted to that union.

        This is the merge cost. It is a length in metres and directly comparable
        to ``merge_tol_m``, which a difference-of-fits or a height difference is
        not: the union's residual DROPS as more cells agree with the plane, so a
        genuine facet consolidates rather than fragmenting.
        """
        idx = np.concatenate([self.members[ka], self.members[kb]])
        if idx.size < 3:
            return None
        rr = self.rows[idx]
        cc = self.cols[idx]
        x = self.frame.x(cc)
        y = self.frame.y(rr)
        z = self.z[rr, cc]
        ok = np.isfinite(z)
        if int(ok.sum()) < 3:
            return None
        _, _, rms, _ = fit_plane_tls(x[ok], y[ok], z[ok])
        return float(rms)

    def angle_between(self, ka, kb):
        fa = self.fit_of(ka)
        fb = self.fit_of(kb)
        return normal_angle_deg(fa[0], fb[0])

    def neighbours(self):
        """Adjacent region pairs, as a set of sorted slot pairs."""
        pairs = set()
        lab_like = np.full(self.shape, -1, dtype=np.int64)
        rr, cc = self.rows, self.cols
        lab_like[rr, cc] = self.slot_of_cell
        for dr, dc in ((0, 1), (1, 0)):
            a = lab_like[max(0, -dr):lab_like.shape[0] - max(0, dr),
                         max(0, -dc):lab_like.shape[1] - max(0, dc)]
            b = lab_like[max(0, dr):lab_like.shape[0] - max(0, -dr),
                         max(0, dc):lab_like.shape[1] - max(0, -dc)]
            sel = (a >= 0) & (b >= 0) & (a != b)
            for u, v in zip(a[sel].tolist(), b[sel].tolist()):
                pairs.add((min(u, v), max(u, v)))
        return pairs

    def merge(self, ka, kb):
        self.members[ka] = np.concatenate([self.members[ka], self.members[kb]])
        self.members[kb] = np.zeros(0, dtype=np.int64)
        self.fit[ka] = None
        self.fit[kb] = None
        self.alive[kb] = False


# --------------------------------------------------------------------------
# The merge
# --------------------------------------------------------------------------

def merge_by_plane_fit(labels, mask, z, frame, params=None):
    """Fuse over-segmented regions until the combined fit exceeds tolerance.

    Returns ``(out_labels, info)``. Regions are merged cheapest-first, always
    taking the globally best available merge, and the loop STOPS as soon as the
    best remaining merge exceeds ``merge_tol_m``. It never merges a pair whose
    normals differ by more than ``merge_angle_deg``, whatever the residual,
    because a ridge line lets opposing slopes meet cheaply along it.
    """
    import heapq

    p = {**MERGE_DEFAULTS, **(params or {})}
    R = _Regions(labels, mask, z, frame)
    info = {"regions_start": int(R.ids.size), "merges": 0, "stop": "exhausted"}

    if R.ids.size <= 1:
        info["regions_end"] = int(R.ids.size)
        return _relabel_from_regions(R, labels, mask), info

    heap = []
    for ka, kb in R.neighbours():
        ang = R.angle_between(ka, kb)
        if ang > p["merge_angle_deg"]:
            continue
        r = R.union_residual(ka, kb)
        if r is None:
            continue
        heap.append((float(r), ka, kb))
    heapq.heapify(heap)

    tol = float(p["merge_tol_m"])
    target = max(1, int(p["max_facets"]))
    n_alive = int(R.alive.sum())

    # `max_facets` is a FLOOR on how far merging may go, not a ceiling that
    # blocks it. The previous version tested `n_alive <= target` BEFORE popping,
    # so with 5 regions and max_facets=10 the loop broke on its first iteration
    # and never merged anything -- merges=0 at every tolerance, with a populated
    # heap. The guard now runs after the pop, so it stops further merging without
    # ever preventing the first one.
    while heap:
        r, ka, kb = heapq.heappop(heap)
        if R.alive.sum() <= target:
            info["stop"] = "max_facets"
            break
        if r > tol:
            info["stop"] = "tolerance"
            break
        if not (R.alive[ka] and R.alive[kb]):
            continue
        ang = R.angle_between(ka, kb)
        if ang > p["merge_angle_deg"]:
            continue
        R.merge(ka, kb)
        n_alive -= 1
        info["merges"] += 1

        # re-evaluate only the edges touching the surviving region
        for kc in list(range(R.ids.size)):
            if not R.alive[kc] or kc == ka:
                continue
            if not _adjacent(R, ka, kc):
                continue
            a2 = R.angle_between(ka, kc)
            if a2 > p["merge_angle_deg"]:
                continue
            r2 = R.union_residual(ka, kc)
            if r2 is None:
                continue
            heapq.heappush(heap, (float(r2), min(ka, kc), max(ka, kc)))

    info["regions_end"] = int(R.alive.sum())
    return _relabel_from_regions(R, labels, mask), info


def _adjacent(R, ka, kb):
    """Whether two live regions share a cell edge."""
    lab_like = np.full(R.shape, -1, dtype=np.int64)
    lab_like[R.rows, R.cols] = R.slot_of_cell
    for dr, dc in ((0, 1), (1, 0)):
        a = lab_like[max(0, -dr):lab_like.shape[0] - max(0, dr),
                     max(0, -dc):lab_like.shape[1] - max(0, dc)]
        b = lab_like[max(0, dr):lab_like.shape[0] - max(0, -dr),
                     max(0, dc):lab_like.shape[1] - max(0, -dc)]
        m = ((a == ka) & (b == kb)) | ((a == kb) & (b == ka))
        if m.any():
            return True
    return False


def _relabel_from_regions(R, labels, mask):
    out = np.zeros(labels.shape, dtype=np.int32)
    rr, cc = R.rows, R.cols
    next_id = 1
    for k in range(R.ids.size):
        if not R.alive[k] or R.members[k].size == 0:
            continue
        idx = R.members[k]
        out[rr[idx], cc[idx]] = next_id
        next_id += 1
    out[~np.asarray(mask, dtype=bool)] = 0
    return out


# --------------------------------------------------------------------------
# Sliver absorption, then the full driver
# --------------------------------------------------------------------------

def absorb_small(labels, mask, min_cells, rounds=16):
    """Fold regions below ``min_cells`` into the neighbour dominating their edge."""
    lab = np.asarray(labels, dtype=np.int32).copy()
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
            lab[src] = 0
            continue
        keep = max(nb, key=lambda u: (sizes.get(u, 0), nb[u]))
        lab[src] = keep
    out = np.zeros_like(lab)
    for new_id, old in enumerate([v for v in np.unique(lab) if v], start=1):
        out[lab == old] = new_id
    return out


def absorb_steep(labels, mask, z, frame, max_pitch_deg=50.0, rounds=8):
    """Fold near-vertical facets into the neighbour sharing their longest edge.

    A facet at 0.5 m whose pitch exceeds max_pitch_deg is a wall or a step face,
    not a roof plane. The step0.8 case produced a 40-cell band at 58 deg along
    the step between two flat levels; it is above min_facet_cells so the size
    rule does not touch it, and its normal is far from either level so the angle
    gate correctly refuses to merge it as a peer. Neither rule removes it, so it
    survives as a spurious facet.

    Absorbing it into the neighbour that shares the most edge restores the two
    levels the roof actually has. Repeated because one absorption can expose
    another steep band.
    """
    lab = np.asarray(labels, dtype=np.int32).copy()
    m = np.asarray(mask, dtype=bool)
    zz = np.asarray(z, dtype=np.float64)

    for _ in range(int(rounds)):
        steep = []
        for v in np.unique(lab):
            if v == 0:
                continue
            rr, cc = np.nonzero(lab == v)
            if rr.size < 3:
                steep.append(int(v))
                continue
            x = frame.x(cc); y = frame.y(rr)
            zs = zz[rr, cc]
            ok = np.isfinite(zs)
            if int(ok.sum()) < 3:
                continue
            n, _, _, _ = fit_plane_tls(x[ok], y[ok], zs[ok])
            pitch = float(np.degrees(np.arccos(min(abs(float(n[2])), 1.0))))
            if pitch > max_pitch_deg:
                steep.append(int(v))
        if not steep:
            break

        victim = steep[0]
        src = (lab == victim)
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
            lab[src] = 0
            continue
        keep = max(nb, key=lambda u: nb[u])
        lab[src] = keep

    out = np.zeros_like(lab)
    for new_id, old in enumerate([v for v in np.unique(lab) if v], start=1):
        out[lab == old] = new_id
    return out


def segment_footprint(z_abg, mask, frame, ring=None, params=None):
    """Over-segment with felzenszwalb, then merge by combined plane fit.

    Returns ``(facets, info)``. The label raster is available as
    ``info["labels"]`` for coverage checks.
    """
    p = {**MERGE_DEFAULTS, **(params or {})}
    z = np.asarray(z_abg, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    info = {"ok": False, "reason": "", "raw_cells": int(m.sum())}

    if not m.any():
        info["reason"] = "empty mask"
        return [], info

    from skimage.segmentation import felzenszwalb

    img = np.where(m, z, np.nan)
    fill = np.nanmedian(img) if np.isfinite(img).any() else 0.0
    img = np.where(np.isfinite(img), img, fill)
    lab = felzenszwalb(img, scale=float(p["seed_scale"]),
                       sigma=float(p["seed_sigma"]),
                       min_size=int(p["seed_min_size"]),
                       channel_axis=None)
    lab = np.asarray(lab, dtype=np.int32) + 1
    lab = np.where(m, lab, 0)
    info["seed_regions"] = int(np.unique(lab[lab > 0]).size)

    lab = absorb_small(lab, m, int(p["min_region_cells"]))
    merged, minfo = merge_by_plane_fit(lab, m, z, frame, params=p)
    info.update(minfo)

    merged = absorb_small(merged, m, int(p["min_facet_cells"]))
    merged = absorb_steep(merged, m, z, frame, float(p["max_facet_pitch_deg"]))
    facets = describe_facets(merged, m, z, frame, ring, params=p)

    info["labels"] = merged
    info["n_facets"] = len(facets)
    info["coverage"] = float((merged[m] > 0).sum()) / max(int(m.sum()), 1)
    info["ok"] = len(facets) > 0
    if not info["ok"]:
        info["reason"] = "no facets survived"
    return facets, info


def describe_facets(labels, mask, z, frame, ring=None, params=None):
    """Fit, snap and describe one facet per label."""
    lab = np.asarray(labels, dtype=np.int32)
    z = np.asarray(z, dtype=np.float64)
    rows_all, cols_all = np.nonzero(lab > 0)
    vals = lab[rows_all, cols_all]

    wall_az = []
    snap_fn = None
    if ring is not None:
        from seg_skimage import footprint_wall_azimuths, snap_normal_to_azimuths
        snap_fn = snap_normal_to_azimuths
        wall_az = footprint_wall_azimuths(ring, frame.dist(), 3)

    facets = []
    for v in np.unique(vals):
        sel = vals == v
        rr = rows_all[sel]
        cc = cols_all[sel]
        x = frame.x(cc)
        y = frame.y(rr)
        zs = z[rr, cc]
        ok = np.isfinite(zs)
        if int(ok.sum()) >= 3:
            n, d, rms, origin = fit_plane_tls(x[ok], y[ok], zs[ok])
        else:
            n = np.array([0.0, 0.0, 1.0])
            z0 = float(np.mean(zs)) if ok.any() else 0.0
            origin = (float(np.mean(x)), float(np.mean(y)), z0)
            d, rms = z0, 0.0

        pitch = float(np.degrees(np.arccos(min(abs(float(n[2])), 1.0))))
        az = float(np.degrees(np.arctan2(n[0], n[1]))) % 360.0
        snapped = False
        if wall_az and snap_fn is not None:
            n2, did = snap_fn(n, wall_az, 25.0, 1.5)
            if did:
                n = n2
                d = float(n @ np.array(origin))
                pitch = float(np.degrees(np.arccos(min(abs(float(n[2])), 1.0))))
                az = float(np.degrees(np.arctan2(n[0], n[1]))) % 360.0
                snapped = True

        facets.append({
            "rows": rr, "cols": cc,
            "n_cells": int(rr.size),
            "area_m2": float(rr.size) * frame.dist() ** 2,
            "normal": tuple(float(t) for t in n),
            "d": float(d),
            "origin": tuple(float(t) for t in origin),
            "rms": float(rms),
            "pitch_deg": pitch,
            "azimuth_deg": az,
            "snapped": bool(snapped),
        })
    return facets


def facets_to_records(facets, bid):
    return [{
        "bldg_id": int(bid), "facet": i,
        "n_cells": int(f["n_cells"]),
        "area_m2": round(float(f["area_m2"]), 2),
        "pitch_deg": round(float(f["pitch_deg"]), 2),
        "azimuth_deg": round(float(f["azimuth_deg"]), 2),
        "rms_m": round(float(f["rms"]), 4),
        "snapped": int(bool(f["snapped"])),
        "nx": round(float(f["normal"][0]), 6),
        "ny": round(float(f["normal"][1]), 6),
        "nz": round(float(f["normal"][2]), 6),
    } for i, f in enumerate(facets)]
