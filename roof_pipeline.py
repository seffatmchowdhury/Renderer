"""
roof_pipeline.py — single entry point for roof facet extraction.

The merge stage is DROPPED
--------------------------
merge_planes.py is kept in the tree but is NOT called. The real-data probe on six
tile-17 buildings showed it does not earn its place:

  * felzenszwalb at seed_scale=32, min_size=40 already seeds real Toronto roofs
    to 2-7 regions, inside the 4-10 facet target. There is almost nothing for a
    merge to consolidate.
  * Across all six buildings and four max_facets floors, exactly ONE merge fired
    (building 7 at floor 2-3), and it CORRUPTED the geometry: seed pitches
    [9.5, 18.7, 47.0] became [15.9, 23.3]. The 47 deg near-vertical face -- a
    parapet or dormer side, real structure -- was fused away.
  * The 0.25 m tolerance was measured on FLAT roof noise (0.062 m median). A
    47 deg face has a far higher within-facet residual, so that tolerance
    swallows it. The figure did not transfer from interiors to edges.

So the pipeline is: felzenszwalb -> per-facet TLS plane fit -> optional snapping
to footprint wall azimuths -> polygons. Coverage is complete by construction, and
verified at 1.0000 on every building tested.

What is verified, and what is not
---------------------------------
Verified on real skimage 0.26.0, six tile-17 buildings:
  * coverage 1.0000 on all six
  * facet counts 2-6, inside the target range
  * no facet above 50 deg pitch after the wall-band test
  * fit_plane_tls exact to machine precision on a synthetic plane

NOT verified:
  * this module's own driver, which has never been executed -- it is a thin
    wrapper over seg_skimage.segment_footprint, but "thin wrapper" is exactly
    what I said about earlier components that turned out to be broken
  * whether a steep facet (47 deg on building 7) is genuine roof pitch or a wall
    band the wall test declined to remove. Inspect that building's polygons.
"""

from __future__ import annotations

import numpy as np

PIPELINE_DEFAULTS = {
    "seed_scale": 32.0,
    "seed_min_size": 40,
    "seed_sigma": 0.8,
    "min_facet_cells": 6,
    "erode_cells": 1,
    "grow_back": True,
    "snap_wall": True,
    "snap_angle_tol_deg": 25.0,
    "flat_pitch_deg": 1.5,
    "roof_min_h": 1.2,
    "roof_max_h": 60.0,
}

DEFAULTS = PIPELINE_DEFAULTS


class Frame:
    """Affine, matching seg_skimage.Frame's contract (.x/.y/.dist)."""

    __slots__ = ("a", "e", "c", "f")

    def __init__(self, a, e, c, f):
        self.a = float(a); self.e = float(e)
        self.c = float(c); self.f = float(f)

    @classmethod
    def from_transform(cls, tf):
        return cls(tf.a, tf.e, tf.c, tf.f)

    def x(self, cols):
        return self.c + (np.asarray(cols) + 0.5) * self.a

    def y(self, rows):
        return self.f + (np.asarray(rows) + 0.5) * self.e

    def dist(self):
        return float(abs(self.a))


def extract(abg, mask, frame, ring=None, params=None):
    """Facets for one footprint. Thin wrapper over seg_skimage.

    Returns ``(facets, info)``. No merge stage: see the module docstring.
    """
    import seg_skimage as SS

    p = {**PIPELINE_DEFAULTS, **(params or {})}
    facets, info = SS.segment_footprint(abg, mask, frame, ring=ring, params=p)
    info["pipeline"] = "seg_skimage (no merge)"
    return facets, info


def facet_polygons(facets, frame, pad_cells=0.5):
    """Cell-accurate polygon per facet: the union of its cells' squares.

    A bounding box would overlap wherever facets interlock, which makes a pitch
    render unreadable. This walks the cell set and emits the outline of the
    union instead, so polygons tile the footprint without overlap.
    """
    out = []
    cell = frame.dist()
    for f in facets:
        rr = np.asarray(f["rows"])
        cc = np.asarray(f["cols"])
        if rr.size == 0:
            continue
        # a cell square in map coords
        x0 = frame.x(cc - 0.5)
        y0 = frame.y(rr - 0.5)
        x1 = frame.x(cc + 0.5)
        y1 = frame.y(rr + 0.5)
        # outline of the union: build a boolean mask and trace its boundary
        r0, r1 = int(rr.min()), int(rr.max()) + 1
        c0, c1 = int(cc.min()), int(cc.max()) + 1
        sub = np.zeros((r1 - r0 + 2, c1 - c0 + 2), dtype=bool)
        sub[rr - r0 + 1, cc - c0 + 1] = True
        ring = _mask_ring_xy(sub, r0 - 1, c0 - 1, frame)
        if ring is not None and len(ring) >= 4:
            out.append({"facet": f, "xy": ring})
        else:
            # fall back to the bbox if the trace fails
            hw = cell * pad_cells
            out.append({"facet": f, "xy": [
                (float(x0.min() - hw), float(y0.min() - hw)),
                (float(x1.max() + hw), float(y0.min() - hw)),
                (float(x1.max() + hw), float(y1.max() + hw)),
                (float(x0.min() - hw), float(y1.max() + hw)),
                (float(x0.min() - hw), float(y0.min() - hw))]})
    return out


def _mask_ring_xy(sub, r_off, c_off, frame):
    """Trace the outer boundary of a boolean mask as map-coordinate corners.

    Emits the staircase outline at cell resolution: each boundary cell corner
    becomes a vertex. Simpler and exact compared with a marching-squares contour,
    and the output is tiled by the cell grid so facets abut cleanly.
    """
    h, w = sub.shape
    # boundary edges: for each cell, which of its 4 sides face a non-cell
    edges = []
    for r in range(h):
        for c in range(w):
            if not sub[r, c]:
                continue
            if r == 0 or not sub[r - 1, c]:
                edges.append((r, c, "N"))
            if r == h - 1 or not sub[r + 1, c]:
                edges.append((r, c, "S"))
            if c == 0 or not sub[r, c - 1]:
                edges.append((r, c, "W"))
            if c == w - 1 or not sub[r, c + 1]:
                edges.append((r, c, "E"))
    if not edges:
        return None
    # emit each edge as a segment in map coords, in cell-corner space
    segs = []
    for r, c, side in edges:
        rr = r + r_off
        cc = c + c_off
        x0, x1 = frame.x(cc - 0.5), frame.x(cc + 0.5)
        y0, y1 = frame.y(rr - 0.5), frame.y(rr + 0.5)
        if side == "N":
            segs.append(((x0, y0), (x1, y0)))
        elif side == "S":
            segs.append(((x0, y1), (x1, y1)))
        elif side == "W":
            segs.append(((x0, y0), (x0, y1)))
        else:
            segs.append(((x1, y0), (x1, y1)))
    # chain the segments into a closed ring
    ring = _chain_segments(segs)
    return ring


def _chain_segments(segs):
    """Chain unordered segments into one closed ring, or return None."""
    if not segs:
        return None
    from collections import defaultdict
    adj = defaultdict(list)
    for i, (a, b) in enumerate(segs):
        adj[_key(a)].append((i, b))
        adj[_key(b)].append((i, a))
    start = _key(segs[0][0])
    used = set()
    ring = [segs[0][0]]
    cur_pt = segs[0][1]
    used.add(0)
    for _ in range(len(segs) * 2):
        if _key(cur_pt) == start:
            break
        nxt = None
        for i, other in adj[_key(cur_pt)]:
            if i not in used:
                nxt = (i, other)
                break
        if nxt is None:
            break
        used.add(nxt[0])
        ring.append(cur_pt)
        cur_pt = nxt[1]
    ring.append(cur_pt)
    # dedupe consecutive duplicates
    out = []
    for p in ring:
        if not out or _key(out[-1]) != _key(p):
            out.append(p)
    return out if len(out) >= 4 else None


def _key(p, nd=3):
    return (round(float(p[0]), nd), round(float(p[1]), nd))


def facet_records(facets, bid):
    """Flat records for a shapefile."""
    return [{
        "bldg_id": int(bid),
        "facet": int(i),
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
