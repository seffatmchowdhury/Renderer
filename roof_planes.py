"""
roof_planes — extract per-building roof planes from a DSM/DTM pair.

Input:  a co-registered DSM and DTM (same grid, same CRS), and building
        footprints in any CRS.
Output: roof planes as 3D polygons, with per-plane coefficients, written to a
        shapefile with a z dimension.

The rewrite that matters
------------------------
The previous version fitted planes to cell indices times cell size, so the
plane coefficients lived in a coordinate frame whose origin was the raster
corner, while the polygon construction and the corner snapping used real map
coordinates. Everything agreed well enough to produce output, and nothing
agreed well enough to be correct: the polygons came out enormous, the
snapping never fired, and the pitch distribution was wrong.

This version resolves that by fixing a single frame — **map coordinates**,
derived from the raster transform — and passing it explicitly to every stage.
No function multiplies a row or column index by a cell size anywhere.

Frame
-----
    x = c + (col + 0.5) * a
    y = f + (row + 0.5) * e          (e is negative: rows run north to south)

Everything below uses that, including the plane fits. Plane coefficients are
therefore in the raster's own CRS, which is what makes snapping to footprint
corners meaningful and what makes the output z correct on the map.

Method
------
1. `abg = DSM - DTM`, in the DSM/DTM CRS at native resolution.
2. Footprints reprojected to that CRS and rasterised one ID per feature.
3. Per building, cells above the eave threshold are segmented by region
   growing on normal orientation, so multi-plane roofs split into facets.
4. Each region is fitted by total least squares — the smallest eigenvector of
   the centred covariance — which handles near-vertical facets that a z-on-x,y
   regression would blow up on.
5. Rectilinear snapping: each facet normal is rotated toward the building's
   dominant edge azimuth or its perpendicular, if within tolerance.
6. Corner snapping: the plane offset is moved to pass through the nearest
   footprint corner, if that corner is close enough along the normal.
7. The facet footprint is clipped to the building polygon before output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DEFAULTS", "Frame", "PlaneParams",
    "cell_xy", "fit_plane_tls", "plane_angles", "plane_from_angles",
    "region_grow_planes", "footprint_edge_azimuth",
    "snap_to_rectilinear", "snap_to_corners",
    "extract_building", "extract_footprint_planes", "describe_building",
    "selftest", "complete_planes",
    "is_skeletonisable", "footprint_skeleton",
    "skeleton_candidate_planes", "SKELETON_DEFAULTS", "complete_planes",
    "planes_to_shapely",
]

DEFAULTS = {
    "roof_min_h": 1.2,           # m above DTM; below this is eave, ground, hole
    "min_region_cells": 12,      # a facet smaller than this is noise
    "angle_tol_deg": 25.0,       # region growing: deviation from the running fit
    "planarity_tol_m": 0.30,     # max deviation for a cell to join a region
    "max_regions_per_building": 24,
    "snap_angle_tol_deg": 25.0,  # how far a normal may be rotated to a wall
    "snap_corner_tol_m": 2.0,    # how far a plane may move to meet a corner
    "min_plane_area_m2": 4.0,    # discard slivers
    "flat_pitch_deg": 1.5,       # under this a facet is treated as flat
    # --- completion: assign cells region growing left unassigned ---
    "complete_cells": True,
    "complete_adjacent_tol_m": 1.0,
    "complete_nearest": True,
}


@dataclass(frozen=True)
class Frame:
    """The raster's affine, held explicitly so no stage can use another.

    a  x pixel size (positive)
    e  y pixel size (negative: row 0 is the north edge)
    c  x of the raster's left edge
    f  y of the raster's top edge
    """
    a: float
    e: float
    c: float
    f: float

    @classmethod
    def from_transform(cls, tf):
        return cls(a=float(tf.a), e=float(tf.e),
                   c=float(tf.c), f=float(tf.f))

    def x(self, cols):
        """Map x for cell columns (fractional allowed)."""
        return self.c + (np.asarray(cols) + 0.5) * self.a

    def y(self, rows):
        """Map y for cell rows (fractional allowed)."""
        return self.f + (np.asarray(rows) + 0.5) * self.e

    def col(self, x):
        return (np.asarray(x) - self.c) / self.a - 0.5

    def row(self, y):
        return (np.asarray(y) - self.f) / self.e - 0.5

    def dist(self):
        """Cell size as a single scalar; assumes square-ish pixels."""
        return float(abs(self.a))


@dataclass
class PlaneParams:
    """One roof facet."""
    normal: tuple
    d: float
    azimuth_deg: float
    pitch_deg: float
    rms_m: float
    n_cells: int
    area_m2: float
    snapped_o: bool = False
    snapped_c: bool = False


# --------------------------------------------------------------------------
# Cell coordinates — the only place indices become map units
# --------------------------------------------------------------------------


def cell_xy(rows, cols, frame):
    """Cell centres in map coordinates. The one conversion in the module."""
    return frame.x(cols), frame.y(rows)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------


def fit_plane_tls(x, y, z):
    """Total least squares plane through points in map coordinates.

    Returns ``(normal, d, rms)`` where ``n . p = d`` for points on the plane.
    The normal is the eigenvector of the centred covariance with the smallest
    eigenvalue. The estimator is frame-independent: translating the input moves
    ``d`` and leaves ``n`` and ``rms`` unchanged, which is what makes the
    snapping stages comparable with the fit.

    Returns None for under 3 points, collinear points, or non-finite input.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z, dtype=np.float64).ravel()
    if x.size != y.size or x.size != z.size or x.size < 3:
        return None
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if good.sum() < 3:
        return None
    P = np.column_stack([x[good], y[good], z[good]])
    # centre on the mean: the covariance is then translation invariant
    C = P.mean(axis=0)
    Q = P - C
    cov = Q.T @ Q / Q.shape[0]
    w, v = np.linalg.eigh(cov)
    normal = v[:, 0]
    nrm = float(np.linalg.norm(normal))
    if nrm < 1e-12:
        return None
    normal = normal / nrm
    if normal[2] < 0:                     # orient upward
        normal = -normal
    # Orient the horizontal component the same way _cell_normals does. That
    # function builds (-dz/dx, -dz/dy, 1), the standard upward normal for
    # z = f(x, y); the eigenvector leaves the horizontal direction arbitrary, so
    # a plane tilted toward +y came back as [0, +0.316, 0.949] against the
    # cell normals' [0, -0.316, 0.949]. Their dot product was 0.80 against a
    # 0.906 threshold, and EVERY neighbour of a plane with zero residual was
    # rejected by the angle test -- which is why a one-plane roof segmented
    # into nothing while a two-plane roof worked.
    #
    # d = n . C is invariant under negating n only if C is unchanged, so the
    # offset is recomputed after flipping.
    d = float(normal @ C)
    rms = float(np.sqrt(np.mean((Q @ normal) ** 2)))
    if not np.isfinite(d) or not np.isfinite(rms):
        return None
    return normal, d, rms


def plane_angles(normal):
    """(azimuth, pitch) in degrees from a unit normal with nz >= 0.

    Azimuth is the compass direction the facet's upslope faces, 0 = north.
    A horizontal plane has pitch 0 and azimuth returned as 0.
    """
    nx, ny, nz = (float(v) for v in normal)
    pitch = math.degrees(math.acos(min(max(nz, -1.0), 1.0)))
    if abs(nx) < 1e-12 and abs(ny) < 1e-12:
        return 0.0, pitch
    return math.degrees(math.atan2(nx, ny)) % 360.0, pitch


def plane_from_angles(az_deg, pitch_deg):
    """Unit normal from azimuth and pitch; inverse of :func:`plane_angles`."""
    a = math.radians(az_deg)
    p = math.radians(pitch_deg)
    return (math.sin(p) * math.sin(a),
            math.sin(p) * math.cos(a),
            math.cos(p))


# --------------------------------------------------------------------------
# Region growing
# --------------------------------------------------------------------------


def _cell_normals(z, frame):
    """Per-cell surface normals from the height field, as an (H, W, 3) array.

    Gradients in map units, so the normals are comparable with the fitted
    plane normals without any rescaling.
    """
    zf = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    # Spacings from the frame, with the SIGN of e. Row 0 is the north edge, so
    # frame.e is negative and row index increases southward -- passing a
    # positive cell size here inverts dz/dy. That produced a normal agreeing
    # with the fitted plane when the surface rose with COLUMN but not when it
    # rose with ROW, which is what made the two synthetic cases alternate
    # between passing and failing to within a rounding error.
    gy, gx = np.gradient(zf, frame.e, frame.a)
    # Textbook upward normal for z = f(x, y), now in map axes.
    nx, ny, nz = -gx, -gy, np.ones_like(zf)
    nrm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm[nrm == 0] = 1.0
    return np.stack([nx / nrm, ny / nrm, nz / nrm], axis=-1)


def region_grow_planes(z, mask, frame, params=None):
    """Segment a building's roof cells into planar regions, in map coordinates.

    ``z`` is the whole height raster, ``mask`` this building's roof cells.
    Returns a list of dicts with ``rows``, ``cols``, ``z``, ``normal``, ``d``,
    ``rms``, ``n_cells``.

    Region growing: seed from the highest unassigned cell using its local 3x3
    neighbourhood fit, then absorb neighbours whose normal is within
    ``angle_tol_deg`` of the running fit and whose height sits near it. The fit
    is recomputed periodically so a region can follow a gently curved surface.

    Everything is fitted and evaluated in LOCAL coordinates relative to the
    seed cell. At Toronto coordinates a plane's offset ``d`` is about 1.5e6, so
    predicting z as ``(d - nx*x - ny*y) / nz`` subtracts two ~1.5e6 quantities
    and float64 loses roughly seven of fifteen significant digits -- about 1.5 m
    of error, enough to reject every neighbour of a plane whose true residual is
    zero. Fitting in a local frame keeps ``d`` small and removes the
    cancellation at the source. Reconstructing an origin height after the fact
    does not work: the offset no longer reconciles after a refit, which is why
    an earlier attempt at this grew the two-plane case but not the one-plane
    case.
    """
    p = {**DEFAULTS, **(params or {})}
    ang_tol = math.cos(math.radians(p["angle_tol_deg"]))
    plan_tol = p["planarity_tol_m"]
    min_cells = p["min_region_cells"]
    max_regions = p["max_regions_per_building"]

    h, w = z.shape
    rows, cols = np.nonzero(mask)
    if rows.size < min_cells:
        return []

    normals = _cell_normals(z, frame)
    zf = np.nan_to_num(z, nan=0.0)

    # map every cell's map-coordinate x and y once, so the local arithmetic in
    # the loop is a subtraction rather than another transform call
    X, Y = cell_xy(rows, cols, frame)

    assigned = np.zeros_like(mask, dtype=bool)

    # Seed order: FLATTEST local neighbourhood first, not highest.
    #
    # A ridge roof's highest cells are the crease, where the 3x3 fit spans both
    # slopes and returns a flat normal with rms 0 -- perfectly symmetric tilts
    # cancel. Seeding there admits nothing: a flat plane predicts constant
    # height and the ridge falls away both ways. On a two-plane roof that gave
    # a single 24-cell region instead of two facets.
    #
    # Ranking by the local fit residual puts the seed mid-facet, where the plane
    # is best constrained. Cells with fewer than three usable neighbours are
    # ranked last rather than excluded.
    seed_score = np.full(rows.size, np.inf)
    for i in range(rows.size):
        r0_, c0_ = int(rows[i]), int(cols[i])
        srr, scc = [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr_, cc_ = r0_ + dr, c0_ + dc
                if 0 <= rr_ < h and 0 <= cc_ < w and mask[rr_, cc_]:
                    srr.append(rr_); scc.append(cc_)
        if len(srr) < 3:
            continue
        xs_, ys_ = cell_xy(np.asarray(srr), np.asarray(scc), frame)
        f_ = fit_plane_tls(xs_, ys_, zf[np.asarray(srr), np.asarray(scc)])
        if f_ is not None:
            seed_score[i] = f_[2]
    order = np.argsort(seed_score, kind="stable")
    regions = []

    def fit_local(rr, cc, ox, oy):
        """Fit in a local frame; return the centroid the offset is measured from.

        fit_plane_tls CENTRES its input before the eigendecomposition, so the
        ``d`` it returns satisfies n . p = d for p relative to the DATA CENTROID,
        not to the local origin. Treating d as origin-relative is what made the
        planarity test reject every neighbour: the two differ by
        n . (centroid - origin), which at a 6 m span with a 2 m rise is well
        over the 0.9 m tolerance. Returning the centroid lets the prediction use
        the same reference the fit did.
        """
        x, y = cell_xy(rr, cc, frame)
        lx, ly = x - ox, y - oy
        f = fit_plane_tls(lx, ly, zf[rr, cc])
        if f is None:
            return None
        n, d, rms = f
        return n, d, rms, float(lx.mean()), float(ly.mean()), float(zf[rr, cc].mean())

    for k in order:
        r0, c0 = int(rows[k]), int(cols[k])
        if assigned[r0, c0]:
            continue

        # LOCAL ORIGIN: the seed cell. Every fit and every prediction below is
        # expressed relative to this, so offsets stay small (metres, not 1e6)
        # and no cancellation occurs.
        ox, oy = float(X[k]), float(Y[k])

        # Seed from the local neighbourhood: one cell has no orientation.
        sr, sc = [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < h and 0 <= cc < w and mask[rr, cc]:
                    sr.append(rr); sc.append(cc)
        seed = (fit_local(np.asarray(sr), np.asarray(sc), ox, oy)
                if len(sr) >= 3 else None)
        if seed is None:
            cur_n = np.asarray(normals[r0, c0], dtype=np.float64)
            cur_d = 0.0
            cx_f, cy_f, z_f = 0.0, 0.0, float(zf[r0, c0])
        else:
            cur_n, cur_d, _r, cx_f, cy_f, z_f = seed
            # Reconcile the fit's arbitrary horizontal sign with the gradient
            # normals used below. Without this, a seed whose plane rises with
            # column got a fitted normal pointing the opposite way from its own
            # cell normal: dot = 0.724 against a 0.906 threshold, so even the
            # seed's immediate neighbours were rejected and the region stopped
            # at its 3x3 box.
            if float(np.dot(cur_n, normals[r0, c0])) < 0.0:
                cur_n = -cur_n
                cur_d = -cur_d
                cx_f, cy_f = -cx_f, -cy_f

        assigned[r0, c0] = True
        members = [(r0, c0)]
        frontier = [(r0, c0)]

        while frontier:
            r, c = frontier.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < h and 0 <= cc < w):
                    continue
                if assigned[rr, cc] or not mask[rr, cc]:
                    continue
                # Plain dot, not |dot|. The two producers agree on the sign now
                # that _cell_normals matches fit_plane_tls, so the magnitude
                # workaround only served to merge facets across a ridge: two
                # opposed slopes have dot = -1 and were admitted by |dot|.
                if float(np.dot(normals[rr, cc], cur_n)) < ang_tol:
                    continue
                # prediction in local coordinates: small numbers throughout
                ax, ay = cell_xy(np.array([rr]), np.array([cc]), frame)
                lx = float(ax[0]) - ox
                ly = float(ay[0]) - oy
                # The plane is n . (lx, ly, z) = d, evaluated directly.
                # fit_plane_tls returns d = n . C where C is the point mean, so
                # d ALREADY accounts for the centroid. Subtracting the centroid
                # again -- as an earlier attempt did -- offsets every prediction
                # by n . C / nz, which was a uniform 0.083 m here and rejected
                # every neighbour of a plane with zero true residual.
                pred = ((cur_d - cur_n[0] * lx - cur_n[1] * ly)
                        / max(cur_n[2], 1e-9))
                # The tolerance is plan_tol itself, not 3x it. The tripling was
                # arbitrary and at 0.9 m it swallowed nearly half of a 2 m roof
                # rise, so cells across a ridge joined the opposite facet and a
                # two-plane roof segmented into one region.
                if abs(zf[rr, cc] - pred) > plan_tol:
                    continue
                assigned[rr, cc] = True
                members.append((rr, cc))
                frontier.append((rr, cc))
                if len(members) % 25 == 0:
                    mr = np.array([m[0] for m in members], dtype=np.int64)
                    mc = np.array([m[1] for m in members], dtype=np.int64)
                    f = fit_local(mr, mc, ox, oy)
                    if f is not None:
                        cur_n, cur_d, _r, cx_f, cy_f, z_f = f
                        if float(np.dot(cur_n, normals[r0, c0])) < 0.0:
                            cur_n = -cur_n
                            cur_d = -cur_d
                            cx_f, cy_f = -cx_f, -cy_f

        if len(members) < min_cells:
            continue
        mr = np.array([m[0] for m in members], dtype=np.int64)
        mc = np.array([m[1] for m in members], dtype=np.int64)
        f = fit_local(mr, mc, ox, oy)
        if f is None:
            continue
        nrm_local, d_local, rms, _cx, _cy, _z = f
        # report d in MAP coordinates so the snapping stages, which work in map
        # units, can use it directly
        d_map = float(d_local + nrm_local[0] * ox + nrm_local[1] * oy)
        regions.append({
            "rows": mr, "cols": mc, "z": zf[mr, mc],
            "normal": nrm_local, "d": d_map, "rms": rms,
            "n_cells": int(mr.size),
        })
        if len(regions) >= max_regions:
            break

    return regions


# --------------------------------------------------------------------------
# Rectilinear orientation snapping
# --------------------------------------------------------------------------


def footprint_edge_azimuth(ring_xy):
    """Dominant edge azimuth of a polygon ring, modulo 90 degrees.

    Facets on a rectangular building run parallel or perpendicular to its
    walls, so only azimuth mod 90 matters. Edges are length-weighted so a long
    wall dominates a short jog. Returns None for a degenerate ring.
    """
    r = np.asarray(ring_xy, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] < 3:
        return None
    d = np.diff(np.vstack([r, r[:1]]), axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    keep = seg > 1e-9
    if not keep.any():
        return None
    ang = np.degrees(np.arctan2(d[keep, 0], d[keep, 1])) % 180.0
    wts = seg[keep]
    s = float(np.sum(wts * np.sin(np.radians(2 * ang))))
    c = float(np.sum(wts * np.cos(np.radians(2 * ang))))
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    return (math.degrees(math.atan2(s, c)) / 2.0) % 90.0


def snap_to_rectilinear(normal, base_az_mod90, tol_deg=None):
    """Rotate a facet normal toward the nearest wall direction.

    Compares the facet azimuth against the building's dominant edge azimuth and
    its perpendiculars; within tolerance the normal is rotated to match exactly
    while keeping the pitch. Returns ``(normal, azimuth, pitch, was_snapped)``.
    """
    tol = DEFAULTS["snap_angle_tol_deg"] if tol_deg is None else float(tol_deg)
    az, pitch = plane_angles(normal)
    if base_az_mod90 is None:
        return normal, az, pitch, False
    if pitch < DEFAULTS["flat_pitch_deg"]:
        return normal, az, pitch, False       # flat: orientation is meaningless

    cands = [(base_az_mod90 + 90.0 * i) % 360.0 for i in range(4)]
    best, best_diff = None, 1e9
    for cand in cands:
        diff = abs((az - cand + 180.0) % 360.0 - 180.0)
        if diff < best_diff:
            best, best_diff = cand, diff
    if best_diff <= tol:
        return plane_from_angles(best, pitch), best % 360.0, pitch, True
    return normal, az, pitch, False


def snap_to_corners(normal, d, corners_xyz, tol_m=None):
    """Move a plane so it passes through a nearby footprint corner.

    Orientation snapping fixes tilt; this fixes position. Returns
    ``(d, was_snapped, corner_index)``.
    """
    tol = DEFAULTS["snap_corner_tol_m"] if tol_m is None else float(tol_m)
    if corners_xyz is None or len(corners_xyz) == 0:
        return d, False, None
    n = np.asarray(normal, dtype=np.float64)
    C = np.asarray(corners_xyz, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] != 3 or C.shape[0] == 0:
        return d, False, None
    if not np.all(np.isfinite(C)):
        return d, False, None
    # d is a map-coordinate offset of order 1e5-1e6. |C.n - d| subtracts two
    # such quantities, so evaluate it in a local frame or the comparison is
    # dominated by float64 cancellation rather than by geometry.
    O = C.mean(axis=0)
    v = np.abs((C - O) @ n - (d - float(n @ O)))
    i = int(np.argmin(v))
    if float(v[i]) <= tol:
        return float(C[i] @ n), True, i
    return d, False, None


# --------------------------------------------------------------------------
# Polygon construction — in map coordinates, clipped to the footprint
# --------------------------------------------------------------------------


def _oriented_box_xy(rows, cols, frame, pad_cells=0.5):
    """Map-coordinate oriented bounding box of a set of cells.

    Built entirely in map units: the covariance, the eigenvectors and the
    extent all share one frame, so the result cannot be scaled wrongly.
    """
    x, y = cell_xy(rows, cols, frame)
    if x.size == 0:
        return None
    cx, cy = float(x.mean()), float(y.mean())
    U = np.column_stack([x - cx, y - cy])
    cov = U.T @ U / max(U.shape[0], 1)
    _, v = np.linalg.eigh(cov)
    major = v[:, -1]
    minor = v[:, 0]
    pm = U @ major
    pn = U @ minor
    half = frame.dist() * pad_cells
    a0, a1 = float(pm.min()) - half, float(pm.max()) + half
    b0, b1 = float(pn.min()) - half, float(pn.max()) + half
    quad = np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]], dtype=np.float64)
    return quad @ np.vstack([major, minor]).T + np.array([cx, cy])


def _ensure_ccw(pts, close=True):
    """Normalise a ring to counter-clockwise winding in a y-up frame.

    Returns a closed ring when ``close=True``, an open one otherwise. Any
    existing closure is removed first, so the winding test and the reversal
    always operate on a clean open ring and the closure cannot be lost.

    That mattered: on an already-closed input, reversing swapped first and last
    so the caller's "is it closed?" test still passed, no closure was appended,
    and the clip walked one edge short -- a 6x4 m box came out as a 6x4
    triangle, losing half its area.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return arr
    if arr.shape[0] > 3 and arr[0][0] == arr[-1][0] and arr[0][1] == arr[-1][1]:
        arr = arr[:-1]                       # drop a pre-existing closure
    # translate before the shoelace: at a 625,000 m origin the raw form is a
    # near-cancelled difference of two ~3.7e6 quantities and its sign -- the
    # whole decision here -- is unreliable.
    q = arr - arr.mean(axis=0)
    a2 = float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
    if a2 < 0:
        arr = arr[::-1].copy()
    if close:
        arr = np.vstack([arr, arr[:1]])
    return arr


def _clip_to_ring(xy, ring, verbose=False):
    """Clip a convex polygon to a building ring.

    Sutherland-Hodgman against each ring edge. Both inputs are normalised to
    the same winding first, so the inside test needs no per-edge sign. The
    ring is treated as its exterior only; a concave footprint clips
    conservatively rather than exactly, which is acceptable for roof facets
    that are clipped again by the region's own extent.
    """
    if ring is None or len(ring) < 3:
        return np.asarray(xy, dtype=np.float64)

    R = _ensure_ccw(np.asarray(ring, dtype=np.float64), close=True)
    if R.shape[0] < 4:
        return np.asarray(xy, dtype=np.float64)

    out = _ensure_ccw(np.asarray(xy, dtype=np.float64), close=False)
    if out.shape[0] < 3:
        return np.zeros((0, 2))

    for i in range(R.shape[0] - 1):
        A, B = R[i], R[i + 1]
        edge = B - A
        if out.shape[0] == 0:
            return out
        # CCW ring in a y-up frame: inside is LEFT of each directed edge.
        # That is edge x (p - A) > 0, not (p - A) x edge -- the two differ by a
        # sign, and getting it backwards classified every interior point as
        # outside and emptied the clip.
        cross = edge[0] * (out[:, 1] - A[1]) - edge[1] * (out[:, 0] - A[0])
        inside = cross >= -1e-12         # on-edge counts as inside
        if inside.all():
            continue
        newpts = []
        m = out.shape[0]
        for k in range(m):
            k2 = (k + 1) % m
            if inside[k]:
                newpts.append(out[k])
            if inside[k] != inside[k2]:
                pp, qq = out[k], out[k2]
                den = edge[0] * (qq[1] - pp[1]) - edge[1] * (qq[0] - pp[0])
                if abs(den) > 1e-12:
                    t = (edge[0] * (A[1] - pp[1]) - edge[1] * (A[0] - pp[0])) / den
                    newpts.append(pp + t * (qq - pp))
        out = np.asarray(newpts, dtype=np.float64) if newpts else np.zeros((0, 2))
    if verbose and out.shape[0] < 3:
        print("      clip produced a degenerate ring")
    # return a CLOSED ring: polygon_area and the callers both walk [:-1] against
    # [1:], so an open ring silently loses its last edge. A 6x4 box came back as
    # a triangle and measured half its true area.
    if out.shape[0] >= 3:
        if out[0][0] != out[-1][0] or out[0][1] != out[-1][1]:
            out = np.vstack([out, out[:1]])
    return out


def _plane_z_at(xy, normal, d, origin=None):
    """z for each (x, y) on the plane ``n . p = d``.

    Evaluated at a local origin when one is given. ``d`` is about 1.5e6 at
    Toronto coordinates, so ``d - nx*x - ny*y`` subtracts two ~1.5e6 quantities
    and float64 loses roughly seven significant digits -- enough to put a roof
    at -132 km on a steep plane. Translating x and y first keeps every term
    small; d is reduced by the same origin so the equation is unchanged.
    """
    nx, ny, nz = (float(v) for v in normal)
    P = np.asarray(xy, dtype=np.float64)
    if abs(nz) < 1e-9:
        return np.zeros(P.shape[0], dtype=np.float64)
    if origin is None:
        ox, oy = 0.0, 0.0
    else:
        ox, oy = float(origin[0]), float(origin[1])
    d_local = d - nx * ox - ny * oy
    return (d_local - nx * (P[:, 0] - ox) - ny * (P[:, 1] - oy)) / nz


def polygon_area(xy):
    """Signed area magnitude of a closed ring, in map units squared.

    Translated to a local origin before the shoelace. On raw coordinates near
    625,000 / 4,837,000 the two dot products are each about 3e12 and their
    difference is twice the area, so float64 cancellation destroys roughly
    seven significant digits: a 40 m2 roof measured 3.6 million.
    """
    if xy is None:
        return 0.0
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return 0.0
    q = arr - arr.mean(axis=0)             # local origin: no cancellation
    x = q[:, 0]; y = q[:, 1]
    return float(abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))) / 2.0


# --------------------------------------------------------------------------
# Per-building extraction
# --------------------------------------------------------------------------


def extract_building(bid, z_abg, id_raster, frame, ring, params=None,
                     verbose=False):
    """Extract planes for one building id.

    ``ring`` is the footprint's exterior ring in map coordinates, or None.
    Returns a list of plane dicts. Used directly by the single-footprint test
    and in a loop by :func:`extract_footprint_planes`.
    """
    p = {**DEFAULTS, **(params or {})}
    mask_all = id_raster == bid
    if mask_all.sum() < p["min_region_cells"]:
        if verbose:
            print(f"  id {bid}: {int(mask_all.sum())} cells, below "
                  f"min_region_cells={p['min_region_cells']}")
        return []

    roof = mask_all & np.isfinite(z_abg) & (z_abg >= p["roof_min_h"])
    if verbose:
        print(f"  id {bid}: {int(mask_all.sum())} footprint cells, "
              f"{int(roof.sum())} above {p['roof_min_h']} m")
    if roof.sum() < p["min_region_cells"]:
        return []

    regions = region_grow_planes(z_abg, roof, frame, params=p)
    if not regions:
        return []

    base_az = footprint_edge_azimuth(ring) if ring is not None else None
    corners = None
    if ring is not None and len(ring) >= 3:
        R = np.asarray(ring, dtype=np.float64)
        cc = np.clip(np.round(frame.col(R[:, 0])).astype(int), 0, z_abg.shape[1] - 1)
        rr = np.clip(np.round(frame.row(R[:, 1])).astype(int), 0, z_abg.shape[0] - 1)
        raw = z_abg[rr, cc]
        # A corner whose cell has no height (outside the footprint, or a NaN in
        # the raster) must NOT be snapped to: np.nan_to_num would give it z = 0
        # and pulling the plane through a ground-level point metres from the
        # roof bends it badly -- two of three planes came out at z = -14000 m
        # and -132000 m from exactly this.
        valid = np.isfinite(raw)
        if valid.sum() >= 3:
            corners = np.column_stack([R[valid, 0], R[valid, 1], raw[valid]])

    if verbose:
        print(f"    {len(regions)} regions, base azimuth {base_az}")

    out = []
    for reg in regions:
        n_orig = np.asarray(reg["normal"], dtype=np.float64)
        az0, pitch0 = plane_angles(n_orig)
        n_use, az, pitch, snapped_o = snap_to_rectilinear(n_orig, base_az)

        # ROTATING THE NORMAL INVALIDATES d. d = n . C, so a new n needs a new d.
        # Keeping the fitted d with a rotated normal moved the plane metres to
        # kilometres away -- region 1's azimuth changed 275.9 -> 252.5 and its
        # d of -8,872 then evaluated to +134,554 m. Every failing plane had
        # snap_o 1 and the one that worked had snap_o 0, which is the signature.
        # Re-anchor on the region's own centroid: the plane must still pass
        # through the cells it was fitted to.
        d_rot = float(reg["d"])
        if snapped_o:
            mrows = reg["rows"]; mcols = reg["cols"]
            cxr, cyr = cell_xy(mrows, mcols, frame)
            mz = float(np.median(reg["z"]))
            anchor = np.array([float(cxr.mean()), float(cyr.mean()), mz])
            d_rot = float(n_use @ anchor)

        # flat facets are forced level: an LSQ fit on a flat surface is unstable
        if pitch0 < p["flat_pitch_deg"]:
            n_use = np.array([0.0, 0.0, 1.0])
            d_use = float(np.median(reg["z"]))
            snapped_c = False
        else:
            d_use, snapped_c, _ = snap_to_corners(n_use, d_rot, corners)

        box = _oriented_box_xy(reg["rows"], reg["cols"], frame)
        if box is None or box.shape[0] < 3:
            if verbose:
                print(f"      region dropped: degenerate box "
                      f"({None if box is None else box.shape})")
            continue
        n_before = box.shape[0]
        area_before = polygon_area(box)
        box = _clip_to_ring(box, ring, verbose=verbose)
        area = polygon_area(box)
        if verbose:
            print(f"      region: box {n_before} pts / {area_before:.1f} m2 "
                  f"-> clipped {box.shape[0]} pts / {area:.1f} m2")
        if area < p["min_plane_area_m2"]:
            if verbose:
                print(f"      region dropped: area {area:.2f} < "
                      f"min_plane_area_m2 {p['min_plane_area_m2']}")
            continue

        out.append({
            "building_id": int(bid),
            "xy": box,
            "z": _plane_z_at(box, n_use, d_use, origin=box.mean(axis=0)),
            "normal": tuple(float(v) for v in n_use),
            "d": float(d_use),
            "azimuth": float(az),
            "pitch": float(pitch),
            "rms": float(reg["rms"]),
            "n_cells": int(reg["n_cells"]),
            "area_m2": float(area),
            "snapped_o": bool(snapped_o),
            "snapped_c": bool(snapped_c),
            "cells": (np.asarray(reg["rows"], dtype=np.int64),
                      np.asarray(reg["cols"], dtype=np.int64)),
        })
    return out


def complete_planes(planes, z_abg, mask, frame, params=None):
    """Assign unassigned roof cells to the planes already found.

    Region growing misses cells for two reasons, both measured on tile 17:
    cells along a footprint edge, where the per-cell gradient straddles the wall
    and gives a spurious near-vertical normal that fails the angle test
    (400,953 cells); and thin interior strips between facets, too few cells to
    seed a region at ``min_region_cells`` (367,943). Together 57.7% of roof
    cells.

    This stage NEVER changes a plane's coefficients -- it only decides which
    existing plane an unassigned cell belongs to, so it cannot corrupt geometry
    segmentation already got right.

    Two passes: adjacency (a cell touching exactly one plane joins it if that
    plane predicts the height within ``complete_adjacent_tol_m``), then nearest
    plane by geodesic distance for whatever is left.

    WORKING IN A WINDOW
    -------------------
    Everything happens inside a small window around the footprint, not across
    the whole raster. The first version allocated an (H, W) int32 owner array
    and ran a distance transform per plane over the full grid -- about 16 MB and
    4 M cells per building at a 2000 x 2000 raster. On tile 17 that took a
    1,105 s run past an hour, an order of magnitude, because a 400-cell
    footprint was paying for 4 M cells.

    A footprint window is typically 40 x 30 cells, so the same work is three to
    four orders of magnitude cheaper and the call is a few milliseconds.

    Returns ``(new_planes, stats)``; each plane gains a ``cells`` key and a
    ``completed_cells`` count.
    """
    p = {**DEFAULTS, **(params or {})}
    stats = {"adjacent": 0, "nearest": 0, "rejected_height": 0,
             "left": 0, "started": 0}
    if not p["complete_cells"] or not planes:
        return planes, stats

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return planes, stats

    # ---- window around the footprint --------------------------------------
    frows, fcols = np.nonzero(mask)
    pad = 2
    r0 = max(0, int(frows.min()) - pad)
    r1 = min(mask.shape[0], int(frows.max()) + pad + 1)
    c0 = max(0, int(fcols.min()) - pad)
    c1 = min(mask.shape[1], int(fcols.max()) + pad + 1)

    sub_mask = mask[r0:r1, c0:c1]
    zf = np.nan_to_num(z_abg[r0:r1, c0:c1], nan=0.0)
    h, w = sub_mask.shape

    # plane cells, shifted into window coordinates
    keep, shifted = [], []
    for i, pl in enumerate(planes):
        rr = np.asarray(pl["cells"][0]) - r0
        cc = np.asarray(pl["cells"][1]) - c0
        inwin = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        keep.append(pl)
        shifted.append((rr[inwin], cc[inwin]))
    if not keep:
        return planes, stats

    owner = np.zeros((h, w), dtype=np.int32)
    for i, (rr, cc) in enumerate(shifted):
        owner[rr, cc] = i + 1
    unassigned = sub_mask & (owner == 0)
    stats["started"] = int(unassigned.sum())
    if stats["started"] == 0:
        return planes, stats

    # window origin in map units, for the local plane evaluation
    ox0, oy0 = cell_xy(np.array([r0]), np.array([c0]), frame)
    ox0, oy0 = float(ox0[0]), float(oy0[0])

    def predicts(pl, r, c):
        """Plane z at a window cell, evaluated locally to avoid cancellation."""
        n = np.asarray(pl["normal"], dtype=np.float64)
        x, y = cell_xy(np.array([r + r0]), np.array([c + c0]), frame)
        d_local = pl["d"] - n[0] * ox0 - n[1] * oy0
        return (d_local - n[0] * (float(x[0]) - ox0)
                - n[1] * (float(y[0]) - oy0)) / max(n[2], 1e-9)

    neigh = ((1, 0), (-1, 0), (0, 1), (0, -1))

    # ---- pass 1: adjacency, iterated so new assignments enable neighbours --
    for _ in range(4):
        moved = 0
        ys, xs = np.nonzero(unassigned)
        if ys.size == 0:
            break
        for r, c in zip(ys.tolist(), xs.tolist()):
            nb = {}
            for dr, dc in neigh:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and owner[rr, cc]:
                    v = int(owner[rr, cc]) - 1
                    nb[v] = nb.get(v, 0) + 1
            if len(nb) != 1:
                continue
            i = next(iter(nb))
            if abs(zf[r, c] - predicts(keep[i], r, c)) > p["complete_adjacent_tol_m"]:
                stats["rejected_height"] += 1
                continue
            owner[r, c] = i + 1
            unassigned[r, c] = False
            moved += 1
        stats["adjacent"] += moved
        if moved == 0:
            break

    # ---- pass 2: nearest plane by geodesic distance, inside the window ----
    if p["complete_nearest"] and unassigned.any():
        try:
            from scipy import ndimage
        except ImportError:
            ndimage = None
        if ndimage is not None:
            inf = np.iinfo(np.int32).max
            best = np.full((h, w), inf, dtype=np.int32)
            best_i = np.full((h, w), -1, dtype=np.int32)
            seed = np.zeros((h, w), dtype=bool)
            for i, (rr, cc) in enumerate(shifted):
                seed[:] = False
                seed[rr, cc] = True
                d = ndimage.distance_transform_edt(~seed)
                take = d < best
                best = np.where(take, d, best)
                best_i = np.where(take, i, best_i)
            far_tol = p["complete_adjacent_tol_m"] * 2.0
            n_moved = 0
            ys, xs = np.nonzero(unassigned)
            for r, c in zip(ys.tolist(), xs.tolist()):
                i = int(best_i[r, c])
                if i < 0:
                    continue
                if abs(zf[r, c] - predicts(keep[i], r, c)) > far_tol:
                    stats["rejected_height"] += 1
                    continue
                owner[r, c] = i + 1
                n_moved += 1
            stats["nearest"] = n_moved
            unassigned = sub_mask & (owner == 0)

    stats["left"] = int(unassigned.sum())

    # ---- rebuild the planes, shifting cells back to raster coordinates ----
    out = []
    for i, pl in enumerate(keep):
        rr, cc = np.nonzero(owner == i + 1)
        if rr.size == 0:
            continue
        newpl = dict(pl)
        newpl["cells"] = ((rr + r0).astype(np.int64), (cc + c0).astype(np.int64))
        newpl["n_cells"] = int(rr.size)
        newpl["completed_cells"] = int(rr.size - pl["n_cells"])
        out.append(newpl)
    return out, stats


# --------------------------------------------------------------------------
# Skeleton-constrained candidate planes
# --------------------------------------------------------------------------
#
# Region growing decides facets cell by cell, which fails on thin facets: there
# are not enough cells to establish a stable fit before the per-cell tests
# reject them. On tile 17, 367,943 interior roof cells (27.6% of all roof
# cells) reached no plane for exactly that reason.
#
# The functions below invert the order. Topology is proposed first -- where the
# ridges are, hence how many facets and where they meet -- and each candidate
# region is then validated against the nDSM by fitting one plane to all of its
# cells. Candidate regions tile the footprint by construction, so coverage is
# 100% before any validation, and validation only decides which candidates are
# real planes rather than whether cells belong to them.

SKELETON_DEFAULTS = {
    "skel_max_cells": 20000,      # above this, skeletonising is not worth it
    "skel_min_rect": 0.60,        # area / oriented-bbox area, a rectilinearity
                                  # measure. Was 0.72; the probe run showed every
                                  # building passing this gate, so it was not
                                  # the binding constraint and the lower value
                                  # admits L- and T-shaped roofs, which are
                                  # exactly where region growing struggles.
    "skel_corner_tol_deg": 35.0,  # a vertex must turn at least this much
    "skel_simplify_cells": 1.5,   # Douglas-Peucker tolerance, in cells

    # --- pruning. THE bug the first probe exposed: an unpruned medial axis has
    # spurious branches into every corner, so a plain rectangle reports 4-8
    # endpoints rather than 2. Every building was rejected by the endpoint test
    # as a result. Spurs are now removed before the ridge is analysed.
    "skel_prune_frac": 0.75,      # width-ratio cap, secondary to the cell cap
    "skel_prune_cells": 4.0,      # a branch this many cells or shorter is a spur
                                  # (4 cells = 2 m at a 0.5 m raster). This is
                                  # the primary rule; the ratio only tightens it
    "skel_prune_min_cells": 1.5,  # the ratio cap never shrinks below this
    "skel_prune_floor": 8,        # never prune below this many cells total
    "skel_prune_passes": 8,       # iterate; each pass recomputes endpoint lengths

    # --- endpoint gate. Was `len(ends) != 2`. A pruned ridge on a real roof is
    # usually a path (2 ends) but legitimately forks on cross-gable roofs, and a
    # closed loop has none. The gate now bounds the count instead of fixing it
    # and records the observed value, so the first tile run calibrates it.
    "skel_min_endpoints": 2,
    "skel_max_endpoints": 8,
    "skel_allow_degenerate_ridge": True,   # a loop (0 ends) or absorbed far end
                                           # (1 end) is usable via the longest
                                           # chain; reported, not rejected
    "skel_prune_floor": 8,
    "skel_max_anchors": 24,       # drop lines; more than this is over-splitting
    "skel_min_region_cells": 6,   # a candidate smaller than this is dropped
}


def is_skeletonisable(mask, frame, ring=None, params=None):
    """Decide whether a footprint is worth skeletonising.

    Returns ``(ok, metrics)``. The metrics are the evidence, so a caller can
    tune the thresholds against a real tile rather than trusting the defaults.

    Three tests, all cheap:

    * **size** -- a footprint below ``skel_max_cells`` cells. Above that the
      skeleton branches are too numerous for ridge-to-corner assignment to be
      meaningful, and region growing already handles large simple roofs well.
      This is an upper bound, unusually: skeleton candidates help most on
      *small and thin* roofs, which is the opposite of where region growing
      struggles.
    * **rectilinearity** -- area over the area of the minimum-area oriented
      bounding box. A rectangle scores 1.0; an L-shape scores around 0.55; a
      curved or branching footprint scores lower. Below ``skel_min_rect`` the
      ridge structure is not a simple chain of facets.
    * **convexity of the ridge chain** -- the footprint's skeleton must be a
      single path (two endpoints) rather than a tree, which is what makes
      ridge-to-corner assignment well defined.

    ``ring`` is optional; without it the rectilinearity test uses the cell set,
    which is a good proxy but ignores concavities too small to show at the
    raster resolution.
    """
    p = {**DEFAULTS, **SKELETON_DEFAULTS, **(params or {})}
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    metrics = {"n_cells": n, "rect": 0.0, "endpoints": None, "ok": False}

    if n == 0:
        return False, metrics
    if n > p["skel_max_cells"]:
        metrics["reason"] = "too many cells"
        return False, metrics

    rows, cols = np.nonzero(m)
    x, y = cell_xy(rows, cols, frame)
    cell_area = frame.dist() ** 2
    area = n * cell_area

    # Minimum-area oriented bounding box.
    #
    # The first version swept 30 angles and projected the point set at each one
    # with a Python-level matrix multiply. For a footprint of a few hundred
    # cells that was ~0.8-1.8 s PER BUILDING -- 1.8 s on a 433-cell building,
    # measured -- and the cost was flat in area, which is the signature of the
    # fixed 30-iteration sweep dominating rather than the point count.
    #
    # The exact answer comes from rotating calipers on the convex hull: the
    # minimum-area box is flush with a hull edge, so only the hull's own edge
    # directions need testing. That is at most ~h angles instead of 30, on a
    # hull of at most ~40 points, all in one vectorised projection.
    pts = np.asarray(ring, dtype=np.float64) if (ring is not None and len(ring) >= 3) \
        else np.column_stack([x, y])
    hull = _convex_hull(pts)
    best_box, best_angle = None, 0.0
    if len(hull) >= 3:
        e = np.diff(np.vstack([hull, hull[:1]]), axis=0)
        angles = np.arctan2(e[:, 1], e[:, 0])
        # fold to [0, pi/2): a box is symmetric under 90 deg rotation
        angles = np.mod(angles, np.pi / 2.0)
        angles = np.unique(np.round(angles, 6))
        q = hull - hull.mean(axis=0)
        cs, sn = np.cos(angles), np.sin(angles)
        u = q @ np.stack([cs, sn])          # (P, A)
        v = q @ np.stack([-sn, cs])
        boxes = (u.max(axis=0) - u.min(axis=0)) * (v.max(axis=0) - v.min(axis=0))
        k = int(np.argmin(boxes))
        best_box, best_angle = float(boxes[k]), float(angles[k])
    rect = area / best_box if best_box and best_box > 0 else 0.0
    metrics["rect"] = float(rect)
    metrics["bbox_area"] = float(best_box) if best_box else 0.0
    metrics["bbox_angle"] = best_angle

    if rect < p["skel_min_rect"]:
        metrics["reason"] = f"rectilinearity {rect:.2f} < {p['skel_min_rect']}"
        return False, metrics

    # The ridge must be a manageable structure, not an unpruned tree.
    #
    # This gate previously required exactly 2 endpoints and rejected every
    # building in the probe run, because the raw medial axis of even a plain
    # rectangle has one spur per corner. The skeleton is now pruned (see
    # footprint_skeleton), and the gate bounds the endpoint count rather than
    # fixing it: a pruned ridge on a simple roof is a path, on a cross-gable it
    # forks, and on a ring footprint it closes into a loop with no endpoints.
    # The observed count is recorded either way so a tile run calibrates the
    # bounds from data.
    try:
        skel, dist = footprint_skeleton(m, frame, params=params)
        if skel is None or not skel.any():
            metrics["reason"] = "empty skeleton"
            metrics["endpoints"] = 0
            return False, metrics
        prune_report = {}
        pruned = _prune_skeleton(skel, dist, frame, p, report=prune_report)
        metrics["skeleton_cells"] = int(skel.sum())
        metrics["pruned_cells"] = int(pruned.sum())
        metrics["spur_cells_removed"] = int(skel.sum() - pruned.sum())

        # A multi-component medial axis is NORMAL on a real footprint: a
        # courtyard, a re-entrant notch or a detached annex each produce their
        # own component. The previous version rejected those buildings outright
        # (probe building 3 failed this way). Instead, keep the largest
        # component and record how much was set aside; the ridge analysis then
        # proceeds on a single connected structure, which is what the rest of
        # the stage requires.
        pruned, n_comp, n_other = _largest_component(pruned)
        metrics["components"] = n_comp
        metrics["other_component_cells"] = n_other
        if not pruned.any():
            metrics["reason"] = "no skeleton component survived"
            return False, metrics

        ends = _skeleton_endpoints(pruned)
        metrics["endpoints"] = int(len(ends))
        metrics["prune"] = prune_report

        lo, hi = int(p["skel_min_endpoints"]), int(p["skel_max_endpoints"])
        if not (lo <= len(ends) <= hi):
            # a ridge with no endpoints is a closed loop, which is usable; a
            # single endpoint is a path whose far end was absorbed into a
            # junction. Neither is fatal -- skeleton_candidate_planes falls back
            # to the longest chain -- so this is reported, not fatal, when
            # skel_allow_degenerate_ridge is set.
            if p.get("skel_allow_degenerate_ridge", True) and len(ends) <= hi:
                metrics["degenerate_ridge"] = True
            else:
                metrics["reason"] = (f"{len(ends)} skeleton endpoints, outside "
                                     f"[{lo}, {hi}] after pruning")
                return False, metrics
    except ImportError:
        # scipy absent: the skeleton cannot be computed, so the ridge-chain
        # test is skipped rather than failing the whole decision
        metrics["reason"] = "skeleton unavailable (no scipy)"
        metrics["endpoints"] = None

    metrics["ok"] = True
    return True, metrics


def _convex_hull(pts):
    """Andrew monotone chain hull, in numpy, returning hull vertices CCW.

    Used by the rectilinearity test. Falls back to the input when the point set
    is degenerate, so the caller always gets at least 3 usable candidates.
    """
    P = np.asarray(pts, dtype=np.float64)
    if P.shape[0] < 3:
        return P
    order = np.lexsort((P[:, 1], P[:, 0]))
    P = P[order]
    # drop exact duplicates, which make the cross-product test unstable
    keep = np.ones(len(P), dtype=bool)
    keep[1:] = np.any(np.diff(P, axis=0) != 0.0, axis=1)
    P = P[keep]
    if P.shape[0] < 3:
        return P

    def half(Q):
        out = []
        for pt in Q:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
                if cross <= 0.0:
                    out.pop()
                else:
                    break
            out.append(pt)
        return out

    lower = half(P)
    upper = half(P[::-1])
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if hull.shape[0] >= 3 else P


def _skeleton_endpoints(skel):
    """Cells of a 1-cell-wide skeleton with exactly one neighbour."""
    s = np.asarray(skel, dtype=bool)
    nb = np.zeros_like(s, dtype=np.int8)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nb += np.roll(np.roll(s, dr, axis=0), dc, axis=1)
    ends = s & (nb == 1)
    return list(zip(*np.nonzero(ends)))


def footprint_skeleton(mask, frame, params=None):
    """Medial-axis skeleton of a footprint, as a boolean raster.

    Returns ``(skeleton, dist)`` where ``dist`` is the distance transform, which
    the ridge-finding stage uses to prune spurs.

    Two routes. ``skimage.morphology.medial_axis`` when scikit-image is present,
    which is the correct tool. Otherwise a pure-numpy thinning by iterative
    erosion, which is slower and produces a slightly coarser skeleton but needs
    nothing beyond numpy and scipy's distance transform.

    Raises ImportError when scipy is unavailable, since a skeleton without a
    distance transform cannot be pruned usefully.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None, None

    try:
        from scipy import ndimage
    except ImportError as exc:
        raise ImportError(
            "footprint_skeleton needs scipy for the distance transform"
        ) from exc

    dist = ndimage.distance_transform_edt(m)

    try:
        from skimage.morphology import medial_axis
        skel, d2 = medial_axis(m, return_distance=True)
        return skel, d2
    except ImportError:
        pass

    return _thin_numpy(m, dist), dist


def _thin_numpy(m, dist):
    """Zhang-Suen thinning, vectorised in numpy, as the no-skimage fallback.

    The previous fallback kept cells that were locally maximal in the distance
    transform along four directions, then filtered by gradient magnitude. That
    does not produce a 1-cell-wide connected skeleton: it leaves thick blobs at
    corners and multiple parallel strands along a straight run, which is a large
    part of why the endpoint count came back at 3-9 instead of 2.

    Zhang-Suen does produce a proper 1-cell skeleton. A full pass is nine
    shifted-array comparisons, so it is one C-level numpy expression wherever
    that can be arranged; the two sub-iterations must be sequential because the
    second reads what the first wrote, so the neighbourhood gathers are
    precomputed once per pass and reused.
    """
    img = np.asarray(m, dtype=bool).copy()
    if not img.any():
        return img

    # pad so the shifted comparisons need no boundary special-casing
    P = np.pad(img, 1, constant_values=False)

    for _ in range(200):
        changed = False
        for step in (0, 1):
            # neighbours, in the (p2..p9) order of the algorithm
            p2 = P[:-2, 1:-1]
            p3 = P[:-2, 2:]
            p4 = P[1:-1, 2:]
            p5 = P[2:, 2:]
            p6 = P[2:, 1:-1]
            p7 = P[2:, :-2]
            p8 = P[1:-1, :-2]
            p9 = P[:-2, :-2]
            c = P[1:-1, 1:-1]

            n = (p2.astype(np.uint8) + p3 + p4 + p5 + p6 + p7 + p8 + p9)
            # number of 0->1 transitions in the circular sequence p2..p9,p2
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            trans = np.zeros_like(n)
            for a, b in zip(seq[:-1], seq[1:]):
                trans += (~a & b).astype(np.uint8)

            if step == 0:
                cond = (~(p2 & p4 & p6)) & (~(p4 & p6 & p8))
            else:
                cond = (~(p2 & p4 & p8)) & (~(p2 & p6 & p8))

            remove = c & (n >= 2) & (n <= 6) & (trans == 1) & cond
            if remove.any():
                P[1:-1, 1:-1] = c & ~remove
                changed = True
        if not changed:
            break

    return P[1:-1, 1:-1]


def _prune_skeleton(skel, dist, frame, p, report=None):
    """Remove spurs from a skeleton, iteratively.

    A raw medial axis grows one branch into every corner of the footprint, so a
    plain rectangle reports 4-8 endpoints. Spurs are branches whose LENGTH IN
    CELLS is small; they are removed so the ridge is a manageable structure.

    Why the allowance is in cells, not a width ratio
    -----------------------------------------------
    The previous version kept a branch only when

        length_m < skel_prune_frac * 2 * distance_transform_at_junction * cell

    With ``skel_prune_frac`` at 0.75 then 0.45, that deleted too much on real
    Toronto footprints: six probe buildings came back with 0 or 1 endpoints
    after pruning, meaning the ridge had been eaten down to a bare fragment or
    removed entirely. The ratio ties the allowance to the local half-width, and
    on a thin 0.5 m building the half-width is one or two cells, so almost every
    branch qualified as a spur.

    Now a branch is a spur when it is short in ABSOLUTE cells --
    ``skel_prune_cells`` (default 4 cells = 2 m at this raster) -- and the
    width ratio is only a secondary cap that cannot shrink below
    ``skel_prune_min_cells``. Both are recorded in ``report`` so the next probe
    can calibrate from the observed branch-length distribution instead of from
    a guess.

    ``report``, when a dict is passed, is filled with:
        branches_total, branches_removed, lengths_cells (list),
        endpoints_before, endpoints_after, removed_below_floor

    Returns the pruned skeleton.
    """
    s = np.asarray(skel, dtype=bool).copy()
    if report is not None:
        report.setdefault("lengths_cells", [])
    if not s.any() or dist is None:
        return s

    frac = float(p["skel_prune_frac"])
    passes = int(p["skel_prune_passes"])
    max_cells = float(p.get("skel_prune_cells", 4.0))
    min_cells = float(p.get("skel_prune_min_cells", 1.5))
    # never delete below this many cells: a ridge that loses its last connected
    # path is worse than a spur
    floor = int(p.get("skel_prune_floor", 8))
    H, W = s.shape

    if report is not None:
        report["endpoints_before"] = len(_skeleton_endpoints(s))

    # degree of every cell, vectorised once per pass and reused for the walk
    def degree():
        deg = np.zeros(s.shape, dtype=np.int8)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                deg += np.roll(np.roll(s, dr, axis=0), dc, axis=1).astype(np.int8)
        return np.where(s, deg, 0)

    def nbrs_of(r, c):
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W and s[rr, cc]:
                    out.append((rr, cc))
        return out

    for _ in range(passes):
        deg = degree()
        ends = list(zip(*np.nonzero(s & (deg == 1))))
        if not ends:
            break

        removed_any = False
        for e in ends:
            if not s[e]:
                continue
            branch = [e]
            prev, cur = None, e
            junction = None
            while True:
                cand = [q for q in nbrs_of(*cur) if q != prev]
                if not cand:
                    break
                if len(cand) > 1:
                    junction = cur
                    break
                nxt = cand[0]
                if len(nbrs_of(*nxt)) >= 3:
                    junction = nxt
                    break
                branch.append(nxt)
                prev, cur = cur, nxt
                if len(branch) > 4 * max(H, W):
                    break
            if junction is None:
                continue

            blen_cells = float(len(branch))
            jw_cells = float(dist[junction[0], junction[1]])
            if report is not None:
                report["lengths_cells"].append(blen_cells)
                report["branches_total"] = report.get("branches_total", 0) + 1

            # absolute length first; the width ratio only tightens the cap, and
            # never below skel_prune_min_cells
            allowance = max(min_cells, min(max_cells, frac * 2.0 * jw_cells))
            remaining = int(s.sum()) - len(branch)
            if blen_cells <= allowance and remaining >= floor:
                for q in branch:
                    s[q] = False
                removed_any = True
                if report is not None:
                    report["branches_removed"] = report.get("branches_removed", 0) + 1
            elif blen_cells <= allowance:
                if report is not None:
                    report["removed_below_floor"] = report.get("removed_below_floor", 0) + 1

        if not removed_any:
            break

    if report is not None:
        report["endpoints_after"] = len(_skeleton_endpoints(s))
    return s


def _largest_component(skel):
    """Keep the largest 8-connected component; return (mask, n_comp, other_cells).

    Real footprints produce multi-component medial axes -- a courtyard wall is
    its own ring, a notch can isolate a chain. Discarding those buildings was a
    defect; the ridge analysis only needs one connected structure.
    """
    s = np.asarray(skel, dtype=bool)
    if not s.any():
        return s, 0, 0
    H, W = s.shape
    seen = np.zeros_like(s)
    comps = []
    for r0, c0 in zip(*np.nonzero(s)):
        if seen[r0, c0]:
            continue
        cells = []
        stack = [(r0, c0)]
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and s[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    out = np.zeros_like(s)
    rr = np.array([c[0] for c in comps[0]], dtype=int)
    cc = np.array([c[1] for c in comps[0]], dtype=int)
    out[rr, cc] = True
    other = int(s.sum() - len(comps[0]))
    return out, len(comps), other


def _skeleton_components(skel):
    """Number of 8-connected components, without scipy."""
    s = np.asarray(skel, dtype=bool)
    if not s.any():
        return 0
    seen = np.zeros_like(s)
    n = 0
    H, W = s.shape
    for r0, c0 in zip(*np.nonzero(s)):
        if seen[r0, c0]:
            continue
        n += 1
        stack = [(r0, c0)]
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and s[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
    return n


def skeleton_candidate_planes(mask, frame, params=None):
    """Candidate planes from footprint topology. Coverage is 100% by design.

    Steps:

    1. skeletonise the footprint (medial axis; the ridge line of the roof
       plan);
    2. find the ridge: the skeleton path between its two endpoints, pruned of
       spurs shorter than the footprint's own width;
    3. for each vertex of the (simplified) footprint ring, drop a line to the
       nearest point on the ridge. Ridge segments plus these drop lines
       partition the footprint into regions;
    4. return those regions as candidate planes, each carrying its cells.

    Because the drop lines and ridge segments partition the footprint with no
    gaps, the candidates cover every roof cell -- 100% coverage before any
    validation. Each candidate is then a set of cells, ready for the caller to
    fit and accept or reject.

    Returns ``(candidates, info)``. ``candidates`` is a list of dicts with
    ``cells`` (rows, cols), ``n_cells`` and ``area_m2``. ``info`` records the
    skeleton endpoints, the ridge length and why any step fell back.

    Raises ImportError when a skeleton cannot be computed.
    """
    p = {**DEFAULTS, **SKELETON_DEFAULTS, **(params or {})}
    m = np.asarray(mask, dtype=bool)
    info = {"ok": False, "reason": "", "ridge_cells": 0, "endpoints": 0}

    if not m.any():
        info["reason"] = "empty mask"
        return [], info

    try:
        skel, dist = footprint_skeleton(m, frame, params=params)
    except ImportError as exc:
        info["reason"] = str(exc)
        return [], info

    if skel is None or not skel.any():
        info["reason"] = "empty skeleton"
        return [], info
    info["raw_cells"] = int(skel.sum())

    # prune the corner spurs before anything is measured from the ridge. Without
    # this the "ridge" is a tree with one branch per footprint corner, which is
    # what made every building fail the endpoint gate.
    skel = _prune_skeleton(skel, dist, frame, p)
    if not skel.any():
        info["reason"] = "skeleton empty after pruning"
        return [], info
    info["ridge_cells"] = int(skel.sum())
    info["pruned_away"] = int(info["raw_cells"] - info["ridge_cells"])

    # keep the largest component rather than bailing on a multi-component axis
    skel, n_comp, other = _largest_component(skel)
    info["components"] = n_comp
    info["other_component_cells"] = other
    if not skel.any():
        info["reason"] = "no skeleton component survived"
        return [], info

    ends = _skeleton_endpoints(skel)
    info["endpoints"] = len(ends)
    info["anchors"] = None

    # order the ridge. A path has exactly two ends; a forked ridge (cross-gable)
    # has more, and the longest simple chain through it is used, which keeps the
    # split well defined rather than abandoning the building.
    if len(ends) == 2:
        ridge = _order_skeleton_path(skel, ends)
        info["ridge_kind"] = "path"
    elif len(ends) > 2:
        ridge = _longest_chain(skel, ends)
        info["ridge_kind"] = "longest chain through a fork"
    else:
        ridge = _longest_chain(skel, list(zip(*np.nonzero(skel))))
        info["ridge_kind"] = "loop"
    if ridge is None or len(ridge) < 2:
        info["reason"] = "skeleton has no usable ridge"
        return [], info

    # footprint boundary vertices, simplified so a 1-cell staircase does not
    # generate hundreds of drop lines
    boundary = _mask_boundary(m)
    verts = _simplify_closed(boundary, tol=p["skel_simplify_cells"])
    if verts is None or len(verts) < 3:
        info["reason"] = "boundary could not be simplified"
        return [], info

    # assign every footprint cell to the nearest ridge point, then split that
    # assignment by which ridge segment the point lies on
    rr, cc = np.nonzero(m)
    cells = np.column_stack([rr, cc]).astype(np.int64)
    ridge_arr = np.asarray(ridge, dtype=np.int64)          # (N, 2) rows, cols

    # nearest ridge point per cell, in cell units
    d2 = ((cells[:, None, :] - ridge_arr[None, :, :]) ** 2).sum(axis=2)
    nearest = d2.argmin(axis=1)

    # label the ordered path into segments between the drop-line anchors, then
    # assign each cell the label of its nearest ridge point
    labels, anchors = _segment_labels(list(ridge), verts, frame,
                                      max_anchors=int(p["skel_max_anchors"]))
    info["anchors"] = len(anchors)
    info["boundary_vertices"] = len(verts)

    if labels is None or len(labels) == 0:
        info["reason"] = "no ridge segments could be labelled"
        return [], info
    cell_label = labels[nearest]
    out = []
    for lab in np.unique(cell_label):
        sel = cell_label == lab
        if sel.sum() < p["skel_min_region_cells"]:
            continue
        r_sel = cells[sel, 0]
        c_sel = cells[sel, 1]
        out.append({
            "cells": (r_sel, c_sel),
            "n_cells": int(sel.sum()),
            "area_m2": float(sel.sum()) * frame.dist() ** 2,
        })

    covered = sum(cd["n_cells"] for cd in out)
    info["ok"] = len(out) > 0
    info["candidates"] = len(out)
    info["covered_cells"] = int(covered)
    info["coverage"] = covered / max(int(m.sum()), 1)
    if info["coverage"] < 0.999:
        info["reason"] = (f"coverage {info['coverage']:.3f}; regions below "
                          f"skel_min_region_cells were dropped")
    return out, info


def _order_skeleton_path(skel, ends):
    """Order a 1-cell skeleton from one endpoint to the other, as (row, col)."""
    s = np.asarray(skel, dtype=bool)
    if len(ends) != 2:
        return None
    start = ends[0]
    seen = {start}
    path = [start]
    cur = start
    for _ in range(int(s.sum()) + 1):
        nxt = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = cur[0] + dr, cur[1] + dc
                if 0 <= rr < s.shape[0] and 0 <= cc < s.shape[1] \
                        and s[rr, cc] and (rr, cc) not in seen:
                    nxt = (rr, cc)
                    break
            if nxt:
                break
        if nxt is None:
            break
        seen.add(nxt)
        path.append(nxt)
        cur = nxt
    return path if len(path) >= 2 else None


def _segment_labels(ridge_path, verts, frame, max_anchors=24):
    """Label ridge points by the ordered segment between drop anchors.

    Returns ``(labels, anchors)``. ``labels`` is a single array of per-ridge-
    point segment indices.

    Two corrections over the first version, both visible in the probe:

    * anchors are used in **path order**, not sorted by index. Sorting by index
      and then slicing the bounds silently relabelled ridge points whenever two
      boundary vertices anchored out of order, which on a rectangular footprint
      is most of the time, because opposite corners both anchor to the nearest
      end of a straight ridge.
    * the anchor count is capped at ``max_anchors`` by keeping the most spaced-
      out ones, so a 40-vertex simplified ring cannot split a short ridge into
      dozens of one-cell candidates that all then fall under
      ``skel_min_region_cells``.
    """
    if ridge_path is None or len(ridge_path) == 0:
        return [], []
    R = np.asarray(ridge_path, dtype=np.float64)
    V = np.asarray(verts, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] < 2:
        return [], []
    V = V.reshape(-1, 2) if V.ndim == 2 else V.reshape(-1, 1)
    if V.ndim != 2 or V.shape[0] < 3:
        return np.zeros(len(R), dtype=np.int64), []

    if R.shape[0] < 2:
        return np.zeros(len(R), dtype=np.int64), []

    # each footprint vertex anchors to its nearest ridge point
    d2 = ((V[:, None, :] - R[None, :, :]) ** 2).sum(axis=2)
    anchor_idx = np.unique(d2.argmin(axis=1))
    order = np.sort(anchor_idx)                 # path order, not index order

    if order.size > max_anchors:
        keep = np.linspace(0, order.size - 1, max_anchors).round().astype(int)
        order = order[np.unique(keep)]

    labels = np.zeros(R.shape[0], dtype=np.int64)
    bounds = np.concatenate([[0], order, [R.shape[0]]])
    for k in range(len(bounds) - 1):
        lo = int(np.clip(bounds[k], 0, R.shape[0]))
        hi = int(np.clip(bounds[k + 1], 0, R.shape[0]))
        labels[lo:hi] = k
    return labels, [int(a) for a in order]


def _longest_chain(skel, ends):
    """Longest simple chain in a skeleton graph, as an ordered list of cells.

    Used when the pruned ridge forks or closes into a loop, where
    ``_order_skeleton_path`` (which needs exactly two ends) cannot apply. A BFS
    from an arbitrary cell gives the farthest cell, and a second BFS from there
    gives the graph diameter; the path between the two is the chain.
    """
    s = np.asarray(skel, dtype=bool)
    cells = list(zip(*np.nonzero(s)))
    if not cells:
        return None
    index = {c: i for i, c in enumerate(cells)}
    H, W = s.shape

    def nb(i):
        r, c = cells[i]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                q = (r + dr, c + dc)
                if q in index:
                    yield index[q]

    def bfs(start):
        dist = {start: 0}
        prev = {start: None}
        frontier = [start]
        far = start
        while frontier:
            nxt = []
            for u in frontier:
                for v in nb(u):
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        prev[v] = u
                        if dist[v] > dist[far]:
                            far = v
                        nxt.append(v)
            frontier = nxt
        return far, prev

    a, _ = bfs(0)
    b, prev = bfs(a)
    path = []
    cur = b
    while cur is not None:
        path.append(cells[cur])
        cur = prev[cur]
    return path[::-1]


def _mask_boundary(m):
    """Trace the outer boundary of a mask in traversal order, as (row, col).

    This replaces a version that returned boundary cells in raster order and let
    the caller re-sort them by angle about the centroid. An angular sort is not
    a traversal: on a rectilinear footprint it cuts across the shape, producing
    a self-intersecting polygon that Douglas-Peucker then collapsed, so
    ``_simplify_closed`` returned fewer than 3 vertices and
    ``skeleton_candidate_planes`` bailed with "boundary could not be simplified"
    on every building. That defect was hidden until the endpoint gate stopped
    rejecting all buildings upstream of it.

    Moore-neighbour tracing over the mask's cells. Ties at diagonals are broken
    left-first so the trace hugs the outer edge, which is what keeps a
    rectilinear outline's vertices in the right rotational order.
    """
    s = np.asarray(m, dtype=bool)
    if not s.any():
        return []

    idx = np.argwhere(s)                       # (N, 2) rows, cols, raster order
    cells = {(int(r), int(c)) for r, c in idx}
    start = (int(idx[0][0]), int(idx[0][1]))   # topmost, then leftmost

    # Moore neighbourhood, clockwise from west
    nbrs = [(0, -1), (-1, -1), (-1, 0), (-1, 1),
            (0, 1), (1, 1), (1, 0), (1, -1)]

    path = [start]
    cur = start
    back = (start[0], start[1] - 1)            # the cell we came from: west
    visited = {start}
    limit = 4 * len(cells) + 8

    for _ in range(limit):
        try:
            bi = nbrs.index((back[0] - cur[0], back[1] - cur[1]))
        except ValueError:
            bi = 0
        found = None
        for k in range(1, len(nbrs) + 1):
            dr, dc = nbrs[(bi + k) % len(nbrs)]
            q = (cur[0] + dr, cur[1] + dc)
            if q in cells:
                found = q
                prev = nbrs[(bi + k - 1) % len(nbrs)]
                back = (cur[0] + prev[0], cur[1] + prev[1])
                break
        if found is None:
            break

        cur = found
        if cur == start:
            break
        if cur not in visited:
            path.append(cur)
            visited.add(cur)
        else:
            # the trace re-entered the path: stop rather than loop forever
            break

    if len(path) < 4:
        # degenerate or single-cell: fall back to the raster-order cells, which
        # is at least not a self-intersecting reordering
        return [(int(r), int(c)) for r, c in idx]
    return path


def _simplify_closed(pts, tol=1.5):
    """Douglas-Peucker on a ring already in traversal order.

    Returns vertices as (row, col), ring left open (first != last).

    Three failed attempts at this function, all the same mistake in different
    clothes. A closed ring has no natural pair of ends, and every version that
    tried to synthesise one seeded the recursion on a segment of zero length:

      * ``dp(np.vstack([P, P[:1]]))`` -- the first and last point were the same
        vertex by construction;
      * rotating the ring and running ``dp`` on it whole -- same problem after
        the rotation;
      * rotating with ``arange(i, j+1) + arange(j+1, n) + arange(0, i+1)`` --
        re-appended ``P[0]`` whenever the seed index was 0.

    Each time ``n < 1e-12`` fired on the seed, ``dp`` returned two copies of one
    vertex, and every footprint -- rectangles included -- simplified to a single
    point, so ``skeleton_candidate_planes`` bailed with "boundary could not be
    simplified" on 100% of buildings.

    The fix is not to close the ring at all. Split on the diameter and recurse
    on the two OPEN arcs between those two vertices, which have genuine ends.
    """
    P = np.asarray(pts, dtype=np.float64)
    n_pts = P.shape[0]
    if n_pts < 4:
        return [tuple(v) for v in P]

    def dp(seg):
        """Douglas-Peucker on an open polyline, returning its kept vertices."""
        if len(seg) < 3:
            return [tuple(seg[0]), tuple(seg[-1])] if len(seg) else []
        a, b = seg[0], seg[-1]
        ab = b - a
        n = float(np.hypot(ab[0], ab[1]))
        if n < 1e-12:
            # still a guard, but on an open arc this can only be a repeated
            # vertex mid-ring, never the seed
            return [tuple(a), tuple(b)]
        d = np.abs((seg[:, 0] - a[0]) * ab[1]
                   - (seg[:, 1] - a[1]) * ab[0]) / n
        k = int(d.argmax())
        if d[k] <= tol:
            return [tuple(a), tuple(b)]
        left = dp(seg[:k + 1])
        right = dp(seg[k:])
        return left[:-1] + right

    # the diameter pair, searched on a decimated ring so it stays cheap
    step = max(1, n_pts // 64)
    S = P[::step]
    if S.shape[0] >= 2:
        d2 = ((S[:, None, :] - S[None, :, :]) ** 2).sum(axis=2)
        i, j = np.unravel_index(int(d2.argmax()), d2.shape)
        i, j = int(i) * step, int(j) * step
        if i == j:
            j = (i + n_pts // 2) % n_pts
    else:
        i, j = 0, n_pts // 2
    if i > j:
        i, j = j, i

    # arc A: i .. j inclusive, index order
    arc_a = P[i:j + 1]
    # arc B: j .. n-1 then 0 .. i inclusive, wrapping -- both ends are real
    arc_b = np.concatenate([P[j:], P[:i + 1]]) if j < n_pts else P[j:]
    if arc_a.shape[0] < 2 or arc_b.shape[0] < 2:
        return [tuple(v) for v in P]

    a = dp(arc_a)
    b = dp(arc_b)
    out = a[:-1] + b[:-1]      # neither diameter vertex is repeated
    if len(out) < 3:
        return [tuple(v) for v in P]
    return out


def extract_footprint_planes(z_abg, id_raster, transform, rings, params=None,
                             ids=None, verbose=False, progress_every=500):
    """Extract roof planes for every building id present in ``id_raster``.

    ``transform`` is the rasterio affine; ``rings`` maps id -> exterior ring in
    map coordinates, for edge azimuth, corner snapping and clipping.

    Returns ``(planes, per_building)``. Pass ``ids`` to restrict to a subset,
    which is what the single-footprint test uses.
    """
    frame = transform if isinstance(transform, Frame) else Frame.from_transform(transform)

    if ids is None:
        ids = np.unique(id_raster)
        ids = ids[ids > 0]
    planes = []
    per_building = {}

    p = {**DEFAULTS, **(params or {})}
    n_completed = 0
    stats_total = {"adjacent": 0, "nearest": 0, "rejected_height": 0,
                   "left": 0, "started": 0}

    for i, bid in enumerate(ids):
        got = extract_building(int(bid), z_abg, id_raster, frame,
                               rings.get(int(bid)), params=params,
                               verbose=False)
        if got and p["complete_cells"]:
            # assign cells region growing left unassigned. This never moves a
            # plane's coefficients, so it cannot corrupt geometry segmentation
            # already got right.
            got, st = complete_planes(got, z_abg, id_raster == int(bid),
                                      frame, params=params)
            for k in stats_total:
                stats_total[k] += st[k]
            n_completed += st["adjacent"] + st["nearest"]
        if got and p.get("complete_cells", DEFAULTS["complete_cells"]):
            got, _st = complete_planes(got, z_abg, id_raster == int(bid),
                                       frame, params=params)
        if got:
            planes.extend(got)
            per_building[int(bid)] = len(got)
        if verbose and (i + 1) % progress_every == 0:
            print(f"    {i+1:,}/{len(ids):,} buildings, "
                  f"{len(planes):,} planes")

    if verbose:
        print(f"  {len(planes):,} planes across {len(per_building):,} buildings")
        if p["complete_cells"] and stats_total["started"]:
            s0 = stats_total
            print(f"  completion: {s0['started']:,} cells unassigned by growth")
            print(f"    joined by adjacency : {s0['adjacent']:,}")
            print(f"    joined by distance  : {s0['nearest']:,}")
            print(f"    rejected on height  : {s0['rejected_height']:,}")
            print(f"    still unassigned    : {s0['left']:,} "
                  f"({s0['left']/max(s0['started'],1):.1%})")
            if s0["left"] / max(s0["started"], 1) > 0.25:
                print("    over 25% still open -> the completion tolerances are")
                print("    too tight, or those cells are genuinely non-planar.")
    return planes, per_building


def describe_building(bid, z_abg, id_raster, frame, ring=None, params=None):
    """Numeric diagnostic for one building, in map coordinates.

    Prints the cell count, the map extent of the footprint, the height range,
    and the extent the fitted polygons would occupy. This is what distinguishes
    a coordinate-frame error from a parameter problem: if the polygon extent
    does not match the footprint extent, the frame is wrong.
    """
    p = {**DEFAULTS, **(params or {})}
    mask = id_raster == bid
    n = int(mask.sum())
    print(f"building {bid}")
    print(f"  cells                 : {n}")
    if n == 0:
        return None
    rows, cols = np.nonzero(mask)
    x, y = cell_xy(rows, cols, frame)
    print(f"  cell extent (map)     : x {x.min():,.2f} .. {x.max():,.2f}  "
          f"({x.max()-x.min():.2f} m)")
    print(f"                          y {y.min():,.2f} .. {y.max():,.2f}  "
          f"({y.max()-y.min():.2f} m)")
    zz = z_abg[mask]
    print(f"  height above ground   : {np.nanmin(zz):.2f} .. "
          f"{np.nanmax(zz):.2f} m")
    roof = mask & np.isfinite(z_abg) & (z_abg >= p["roof_min_h"])
    print(f"  cells above {p['roof_min_h']} m     : {int(roof.sum())}")
    if ring is not None:
        R = np.asarray(ring, dtype=np.float64)
        print(f"  footprint ring extent : x {R[:,0].min():,.2f} .. "
              f"{R[:,0].max():,.2f}   y {R[:,1].min():,.2f} .. "
              f"{R[:,1].max():,.2f}")
        print(f"  footprint area        : "
              f"{polygon_area(np.vstack([R, R[:1]])):,.1f} m2")

    planes = extract_building(bid, z_abg, id_raster, frame, ring, params=p,
                              verbose=True)
    print(f"  planes extracted      : {len(planes)}")
    tot = 0.0
    for k, pl in enumerate(planes):
        xy = pl["xy"]
        tot += pl["area_m2"]
        print(f"    plane {k}: {pl['n_cells']:>5} cells  "
              f"pitch {pl['pitch']:>5.1f} deg  az {pl['azimuth']:>5.1f}  "
              f"rms {pl['rms']:.3f} m  area {pl['area_m2']:>8.1f} m2  "
              f"snap_o {int(pl['snapped_o'])} snap_c {int(pl['snapped_c'])}")
        print(f"      polygon extent: x {xy[:,0].min():,.2f} .. {xy[:,0].max():,.2f}"
              f"   y {xy[:,1].min():,.2f} .. {xy[:,1].max():,.2f}")
    if ring is not None and n:
        fa = polygon_area(np.vstack([np.asarray(ring), np.asarray(ring)[:1]]))
        print(f"  plane area total      : {tot:,.1f} m2 vs footprint "
              f"{fa:,.1f} m2  (ratio {tot/max(fa,1e-9):.2f})")
        if tot > fa * 1.5:
            print("  WARNING: planes total well over the footprint area. "
                  "Suspect a coordinate-frame problem, not parameters.")
    return planes



# --------------------------------------------------------------------------
# Self test
# --------------------------------------------------------------------------


def selftest(verbose=True):
    """Geometry checks at a realistic coordinate origin.

    Every defect in this module's history was a coordinate-frame or sign error
    that produced plausible-looking output. These four cases have known answers
    and run in under a second, so they belong before a tile run, not after it.

    Returns True if every check passes.
    """
    # the origin matches the real raster: 625,000 / 4,838,000 in EPSG:6660
    cx, cy = 625512.11, 4837502.36
    ok = True

    # 1. area, closed rings, at a large origin
    for w, h, label in ((7.349, 5.406, "rect"), (12.0, 3.0, "slab")):
        r = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) + np.array([cx, cy])
        a = polygon_area(np.vstack([r, r[:1]]))
        good = abs(a - w * h) < 1e-6
        ok &= good
        if verbose:
            print(f"  area {label:<6}: {a:12.4f} vs {w*h:12.4f}  "
                  f"{'OK' if good else 'FAIL'}")

    # 2. concave ring
    conc = np.array([[0, 0], [10, 0], [10, 4], [5, 4], [5, 8], [0, 8]],
                    float) + np.array([cx, cy])
    a = polygon_area(np.vstack([conc, conc[:1]]))
    good = abs(a - 60.0) < 1e-6
    ok &= good
    if verbose:
        print(f"  area L-shape: {a:12.4f} vs {60.0:12.4f}  "
              f"{'OK' if good else 'FAIL'}")

    # 3. winding normalisation, both input orders
    r = np.array([[0, 0], [10, 0], [10, 6], [0, 6]], float) + np.array([cx, cy])
    for pts, label in ((r, "ccw->ccw"), (r[::-1], "cw->ccw")):
        got = _ensure_ccw(pts)
        q = got - got.mean(axis=0)
        s = float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
        good = s > 0
        ok &= good
        if verbose:
            print(f"  winding {label:<8}: signed area {s:9.3f}  "
                  f"{'OK' if good else 'FAIL'}")

    # 4. clipping: inside survives intact, overhang is trimmed
    box = np.array([[cx - 3, cy - 2], [cx + 3, cy - 2],
                    [cx + 3, cy + 2], [cx - 3, cy + 2]])
    ring = np.array([[cx - 8, cy - 6], [cx + 8, cy - 6],
                     [cx + 8, cy + 6], [cx - 8, cy + 6]])
    a_in = polygon_area(np.vstack([box, box[:1]]))
    out = _clip_to_ring(box, ring)
    a_out = polygon_area(out) if out.shape[0] >= 3 else 0.0
    good = abs(a_out - a_in) < 1e-6
    ok &= good
    if verbose:
        print(f"  clip inside : {a_in:12.4f} -> {a_out:12.4f}  "
              f"{'OK' if good else 'FAIL'}")

    box2 = np.array([[cx + 6, cy - 2], [cx + 12, cy - 2],
                     [cx + 12, cy + 2], [cx + 6, cy + 2]])
    out2 = _clip_to_ring(box2, ring)
    a2 = polygon_area(out2) if out2.shape[0] >= 3 else 0.0
    good = abs(a2 - 8.0) < 1e-6
    ok &= good
    if verbose:
        print(f"  clip trim   : {8.0:12.4f} -> {a2:12.4f}  "
              f"{'OK' if good else 'FAIL'}")

    # 5. region growing: one plane, then two, on synthetic roofs with known
    # answers. This is the gap that let a broken grower ship twice.
    import numpy as _np
    frame = Frame(a=0.5, e=-0.5, c=625000.0, f=4838000.0)
    rr, cc = _np.mgrid[0:12, 0:20]
    msk = _np.ones_like(rr, dtype=bool)

    z1 = rr.astype(_np.float64) * 2.0 / 12.0        # 6 m run, 2 m rise
    g1 = region_grow_planes(z1, msk, frame)
    n1 = sum(r["n_cells"] for r in g1)
    good = (len(g1) == 1) and (n1 == int(msk.sum()))
    ok &= good
    if verbose:
        print(f"  grow 1-plane  : {len(g1)} region(s), {n1} cells  "
              f"(expect 1, {int(msk.sum())})  {'OK' if good else 'FAIL'}")

    z2 = _np.where(cc < 10, cc.astype(_np.float64) * 2.0 / 10.0,
                   (19 - cc).astype(_np.float64) * 2.0 / 10.0)
    g2 = region_grow_planes(z2, msk, frame)
    n2 = sum(r["n_cells"] for r in g2)
    good = (len(g2) == 2) and (n2 == int(msk.sum()))
    ok &= good
    if verbose:
        print(f"  grow 2-plane  : {len(g2)} regions, {n2} cells  "
              f"(expect 2, {int(msk.sum())})  {'OK' if good else 'FAIL'}")

    if g1:
        az, pit = plane_angles(g1[0]["normal"])
        want = float(_np.degrees(_np.arctan2(2.0, 6.0)))
        good = abs(pit - want) < 0.5
        ok &= good
        if verbose:
            print(f"  grow pitch    : {pit:.2f} deg  (expect {want:.2f})  "
                  f"{'OK' if good else 'FAIL'}")

    if verbose:
        print(f"  selftest: {'PASS' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def planes_to_shapely(planes, from_crs=None, to_crs=None):
    """Plane dicts to shapely Z polygons, optionally reprojected."""
    from shapely.geometry import Polygon

    tr = None
    if from_crs is not None and to_crs is not None:
        from pyproj import Transformer
        tr = Transformer.from_crs(from_crs, to_crs, always_xy=True)

    out = []
    for pl in planes:
        xy = np.asarray(pl["xy"], dtype=np.float64)
        zz = np.asarray(pl["z"], dtype=np.float64)
        if xy.shape[0] < 3:
            continue
        if tr is not None:
            xs, ys = tr.transform(xy[:, 0], xy[:, 1])
        else:
            xs, ys = xy[:, 0], xy[:, 1]
        coords = [(float(x), float(y), float(z))
                  for x, y, z in zip(xs, ys, zz)]
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        try:
            poly = Polygon(coords)
        except Exception:                                    # noqa: BLE001
            continue
        if poly.is_empty or not poly.is_valid:
            continue
        out.append((poly, {
            "bldg_id": int(pl["building_id"]),
            "azimuth": round(float(pl["azimuth"]), 2),
            "pitch": round(float(pl["pitch"]), 2),
            "rms": round(float(pl["rms"]), 3),
            "area_m2": round(float(pl["area_m2"]), 1),
            "n_cells": int(pl["n_cells"]),
            "snap_ori": int(pl["snapped_o"]),
            "snap_cor": int(pl["snapped_c"]),
        }))
    return out
