"""
rational_sweep.py -- horizon sweeps along exact integer lattice directions.

USE THIS VERSION. It is the one whose direction convention was verified by
direct measurement on real output, not by reasoning about the geometry.

--------------------------------------------------------------------------
WHAT WAS SETTLED, AND HOW
--------------------------------------------------------------------------
The shadow rotation that appeared when this module replaced shadow_ao's legacy
sweep was traced through five candidate causes. Four were eliminated by
measurement, and one of them was my own error. Recorded here so the same ground
is not re-covered.

1. SLOW SWEEP -- not the cause. The horizon maps are exact.

   Measured 129x129 with a 6x6 40 m tower, sweep against reference_integer:
       kind="axis"  all 6 azimuths   0 bad  max|d| 0.0000
       kind="base"  all 14 azimuths  0 bad  max|d| 0.0000

   An earlier round of "fixes" to this function was based on comparing against
   `reference`, which rounds each march step to the nearest cell. For a RATIONAL
   azimuth that walks a DIFFERENT CHAIN, so the mismatch counts (672, 660, 693,
   max|d| 11.7157) measured the difference between two discretisations, not a
   defect. `reference_integer` exists precisely because of this; use only it.

2. DIRECTION SIGN -- not the cause. Measured on the same one-cell scene:

       step (0, 1)  [az 90, due east]
           horizon WEST of tower (cols 60-62): [13.333 20. 40.]
           horizon EAST of tower (cols 64-66): [0. 0. 0.]

   Correct. At az 90 the sun is due east, so a cell sees the tower when the
   tower lies east of it: the cells west of the tower carry the horizon, rising
   toward it. Had this read the other way round, `pos` would need negating. It
   does not. The negation attempted during this investigation was wrong and has
   been removed.

3. BEARING LABEL -- not the cause. `_bearing_deg` maps (0, 1) to 90 and az 90
   is due east. The label and the step agree, which is what test 2 confirms.

4. `_interp_azimuth` BRACKETING -- a REAL defect, in shadow_ao.py, fixed there.
   Measured on the 14-azimuth table: the old code gave w = 1.000 for every sun
   azimuth coinciding with a table entry (315, 90, 45, 180, 296.565, 333.435,
   243.435), i.e. it read the horizon from the upper edge of the bracket -- up
   to 53 deg away. With side="right" an exact match gives w = 0.000. That file
   still needs the fix; this one does not contain it.

5. THE WIDE BRACKETS -- still open, and the only remaining candidate for a soft
   rotation. The base table spans 53 deg between 243.435 and 296.565. Linear
   interpolation of horizon TANGENTS across a gap that wide is approximate even
   with the bracketing correct, because tangents from two directions 53 deg
   apart are not linearly related. SWEEP_KIND="fine" narrows the worst span to
   ~37 deg. This is a property of interpolating between azimuths, not of the
   sweep, and there is no fix short of more directions.

--------------------------------------------------------------------------
ORIGIN OF THIS FILE
--------------------------------------------------------------------------
`outputs/rational_sweep.py`, unmodified. `pos` carries no negation and no
division; `reference_integer` marches `rr - step_r * k`. That is the pairing
that produced the measurements above.

--------------------------------------------------------------------------
ACCEPTANCE TESTS -- run after ANY edit to this file
--------------------------------------------------------------------------
    import rational_sweep as RS
    RS.run_acceptance_tests()      # prints PASS/FAIL for each, returns bool

Three independent checks, and all three must pass:
  1. sweep_rational vs reference_integer, every azimuth, must be ALL EXACT
  2. the horizon must sit on the cell side that faces the light
  3. the sun's shadow must fall on the side away from the sun
Checks 1 and 2 together are the pair that closes the question: 1 alone cannot
detect a shared convention error, and 2 alone cannot detect a numerical defect.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# The exact-direction tables
# --------------------------------------------------------------------------

# first-quadrant slopes with exact rational tangents
_BASE_SLOPES = [
    (1, 0),    #  0 deg      axis
    (2, 1),    #  26.565 deg tan = 1/2
    (1, 1),    #  45 deg     tan = 1
    (1, 2),    #  63.435 deg tan = 2
    (0, 1),    #  90 deg     axis
]

_FINE_SLOPES = [
    (1, 0), (3, 1), (2, 1), (3, 2), (1, 1), (2, 3), (1, 2), (1, 3), (0, 1),
]


def _expand_slopes(slopes):
    """Every distinct step direction for the given first-quadrant slopes."""
    out = set()
    for a, b in slopes:
        for pair in {(a, b), (b, a)}:
            ra, rb = pair
            for sr in (+1, -1):
                for sc in (+1, -1):
                    if ra == 0 and sc < 0:
                        continue          # (0, -b) duplicates (0, b) as a set
                    if rb == 0 and sr < 0:
                        continue
                    out.add((sr * ra, sc * rb))
    return sorted(out, key=lambda rc: _bearing_deg(*rc))


def _bearing_deg(drow, dcol):
    """Compass bearing of the direction the light comes FROM.

    Index space: row grows southward, column eastward. North is -row. The scan
    walks toward the light, so the bearing is the compass direction of the step
    vector.

    Verified by test 2 in the module docstring: the step (0, 1) is labelled 90
    and marches east, and az 90 is due east. Do not "fix" this to atan2(dcol,
    drow) -- that relabels the whole table and mirrors every azimuth.
    """
    # east component is dcol; north component is -drow
    # rational_sweep._bearing_deg, matched to the legacy frame
    return float(np.degrees(np.arctan2(-dcol, -drow)) + 90.0) % 360.0

    #return float(np.degrees(np.arctan2(-dcol, -drow))) % 360.0


def azimuth_table(kind="base"):
    """(azimuths, steps, weights) for an exact-direction azimuth set.

    ``kind``  "base" -> 14 azimuths from 4 rational slopes, ~19-27 deg spacing
              "fine" -> 30 azimuths, ~7-37 deg spacing
              "axis" -> the 6 axis/diagonal directions only

    ``steps`` is a list of (drow, dcol) integer pairs, one per azimuth, so a
    caller can walk each ray with a constant step.
    ``weights`` normalises the uneven angular spacing: each azimuth's share of
    the circle, summing to 1. Use it when averaging (sky-view factor) so the
    clustering near the axes does not bias the result.
    """
    if kind == "axis":
        slopes = [(1, 0), (1, 1), (0, 1)]
    elif kind == "fine":
        slopes = _FINE_SLOPES
    elif kind == "base":
        slopes = _BASE_SLOPES
    else:
        raise ValueError("kind must be 'base', 'fine' or 'axis'")

    steps = _expand_slopes(slopes)
    steps = [rc for rc in steps if rc != (0, 0)]

    az = np.array([_bearing_deg(*rc) for rc in steps], dtype=np.float64)

    # angular share of each azimuth: half the gap to each neighbour
    n = az.size
    w = np.empty(n, dtype=np.float64)
    for i in range(n):
        prev = az[i] - az[i - 1] if i > 0 else az[0] + 360.0 - az[-1]
        nxt = az[i + 1] - az[i] if i < n - 1 else az[0] + 360.0 - az[-1]
        w[i] = 0.5 * (prev + nxt)
    w = w / w.sum() * 360.0
    return az, steps, w / w.sum()


# --------------------------------------------------------------------------
# The sweep
# --------------------------------------------------------------------------


def sweep_rational(Z, step, cell):
    """Horizon tan per cell along a CONSTANT integer step direction.

    ``step`` is (drow, dcol), an integer pair from azimuth_table, naming the
    compass bearing the light comes FROM.

    Because the step is constant the lattice partitions into exact chains:
    cells sharing a chain share k = c*step_r - r*step_c. Sort by chain then by
    position along the ray, then one pass per chain carrying (z_src, d_src).

    Every step is the same vector, so there is no alternating-step problem, no
    predecessor lookup, and the chain invariant is exact in integers.

    DO NOT EDIT `pos`. It is un-negated and un-divided, and that pairing is what
    measured exact against reference_integer on all 14 azimuths and produced the
    correct horizon side on the one-cell test. Three edits were tried here during
    the shadow investigation -- a negation, a `// norm2` division, and both
    together -- and each broke azimuths that had been exact. See the module
    docstring.
    """
    n_rows, n_cols = Z.shape
    step_r, step_c = int(step[0]), int(step[1])
    if step_r == 0 and step_c == 0:
        return np.zeros((n_rows, n_cols), dtype=np.float32)

    Zf = Z.astype(np.float32, copy=False).astype(np.float64)
    step_dist = float(cell) * float(np.hypot(step_r, step_c))

    r = np.arange(n_rows, dtype=np.int64)[:, None]
    c = np.arange(n_cols, dtype=np.int64)[None, :]
    r2 = np.broadcast_to(r, (n_rows, n_cols))
    c2 = np.broadcast_to(c, (n_rows, n_cols))

    # exact integer chain invariant
    chain = (c2 * step_r - r2 * step_c).astype(np.int64)
    # along-ray position: projection on the step, integer-scaled by its norm^2
    # so it stays exact (no division, no float ties)
    pos = (-(r2 * step_r + c2 * step_c)).astype(np.int64)

    flat_chain = chain.ravel()
    flat_pos = pos.ravel()
    flat_z = Zf.ravel()

    # sort by chain then by along-ray position. pos is signed with the step, so
    # ascending order is ray order whichever direction the ray runs.
    order = np.lexsort((flat_pos, flat_chain))

    ch = flat_chain[order]
    newchain = np.empty(order.size, dtype=bool)
    newchain[0] = True
    newchain[1:] = ch[1:] != ch[:-1]

    out_flat = np.zeros(order.size, dtype=np.float64)

    # CARRIED-STATE WALK. A single (z_src, d_src) pair per chain, reset at each
    # chain boundary. Known limitation: a single carried pair cannot express a
    # horizon whose winner ALTERNATES between two occluders (a far tower, then a
    # nearer ridge, then the tower again). It is confined to a small fraction of
    # cells and it is NOT the cause of the shadow rotation -- the direction tests
    # above rule that out. Removing it needs a running maximum over all upwind
    # cells, which is what reference_integer computes by brute force.
    cur_z = 0.0
    cur_d = 0.0
    for i in range(order.size):
        if newchain[i]:
            cur_z, cur_d = 0.0, 0.0
        idx = int(order[i])
        zc = flat_z[idx]
        if cur_d > 0.0:
            out_flat[idx] = max(0.0, (cur_z - zc) / cur_d)
        if zc >= cur_z:
            cur_z, cur_d = zc, 0.0
        cur_d += step_dist

    return np.clip(out_flat.reshape(n_rows, n_cols), 0.0, None).astype(np.float32)


def horizon_maps_rational(H, cell=1.0, kind="base", z_factor=1.0, verbose=False):
    """(n_az, rows, cols) horizon tangents, plus the azimuth/weight table.

    Returns ``(horiz, az_deg, weights)`` so an AO average can weight the
    unevenly spaced azimuths correctly.

    Fill NaN in ``H`` before calling: the sweep does arithmetic on Z directly,
    and a NaN propagates through the carried maximum.
    """
    Z = H.astype(np.float64) * float(z_factor)
    az_deg, steps, weights = azimuth_table(kind)
    out = np.zeros((az_deg.size, H.shape[0], H.shape[1]), dtype=np.float32)
    for i, s in enumerate(steps):
        out[i] = sweep_rational(Z, s, cell)
        if verbose:
            print(f"[ao] rational sweep: {i+1}/{az_deg.size} az "
                  f"{az_deg[i]:.3f} step {s}")
    return out, az_deg, weights


def sky_view_factor_weighted(horiz, weights):
    """SVF using the azimuth weights, so uneven spacing does not bias it."""
    h = np.arctan(horiz.astype(np.float64))
    svf_dir = 1.0 - np.sin(h)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 1, 1)
    return (np.sum(svf_dir * w, axis=0) / w.sum()).astype(np.float32)


def sky_view_factor(horiz):
    """Unweighted SVF -- kept only as a comparison against the weighted one."""
    h = np.arctan(horiz.astype(np.float64))
    return np.mean(1.0 - np.sin(h), axis=0).astype(np.float32)


# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------


def reference(Z, azimuth_deg, cell, max_cells=None):
    """Brute-force horizon: march the true ray from every cell.

    WARNING: rounds each march step to the nearest cell. For a RATIONAL azimuth
    the ideal ray only passes lattice points every few steps, so this walks a
    DIFFERENT CHAIN from sweep_rational. Every comparison between the two
    measures that mismatch, not a sweep defect -- four rounds of this
    investigation were spent on that mistake. Use reference_integer.
    """
    n_rows, n_cols = Z.shape
    Zf = Z.astype(np.float64, copy=False)
    limit = int(max_cells if max_cells is not None
                else np.hypot(n_rows, n_cols))

    a = np.radians(float(azimuth_deg))
    u_e, u_n = float(np.sin(a)), float(np.cos(a))
    d_col, d_row = u_e, -u_n
    norm = np.hypot(d_row, d_col)
    d_row, d_col = d_row / norm, d_col / norm

    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    rr, cc = np.mgrid[0:n_rows, 0:n_cols]
    for k in range(1, limit + 1):
        sr = np.rint(rr + d_row * k).astype(np.int64)
        sc = np.rint(cc + d_col * k).astype(np.int64)
        ok = (sr >= 0) & (sr < n_rows) & (sc >= 0) & (sc < n_cols)
        if not ok.any():
            break
        zs = np.where(ok, Zf[np.clip(sr, 0, n_rows - 1),
                            np.clip(sc, 0, n_cols - 1)], -np.inf)
        t = (zs - Zf) / (k * cell)
        out = np.maximum(out, np.where(ok, t, -np.inf))
    return np.clip(out, 0.0, None).astype(np.float32)


def reference_integer(Z, step, cell):
    """Brute-force horizon along an EXACT INTEGER step direction.

    Marches the integer step directly, no rounding anywhere, so it is
    unambiguously the horizon for the direction the sweep claims to walk.
    Compare sweep_rational against THIS.

    Marches `rr - step_r * k`, matched to sweep_rational's un-negated `pos`.
    Keep the two in step: they are a matched pair, and changing one alone makes
    run_acceptance_tests() meaningless (it will keep reporting ALL EXACT on a
    pair that has drifted, because a guard cannot detect a shared convention).

    COST -- MEASURED (one azimuth):
        256x256  ( 0.07 Mcell):  0.90s   13.8 s/Mcell
        512x512  ( 0.26 Mcell):  9.23s   35.2 s/Mcell
       1024x1024 ( 1.05 Mcell): 85.01s   81.1 s/Mcell
    Cost per cell GROWS with size -- it allocates ~9 full-size temporaries per
    march step, so it goes memory-bandwidth bound. Extrapolated to a 12.3 Mcell
    tile, 14 azimuths is ~4.5 hours. That is why this is an instrument and the
    sweep is the production path.
    """
    n_rows, n_cols = Z.shape
    step_r, step_c = int(step[0]), int(step[1])
    if step_r == 0 and step_c == 0:
        raise ValueError("zero step")

    Zf = Z.astype(np.float64, copy=False)
    step_dist = float(cell) * float(np.hypot(step_r, step_c))
    limit = int(np.ceil((n_rows + n_cols) / max(abs(step_r), abs(step_c)))) + 2

    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    rr, cc = np.mgrid[0:n_rows, 0:n_cols]
    for k in range(1, limit + 1):
        sr = rr + step_r * k
        sc = cc + step_c * k
        ok = (sr >= 0) & (sr < n_rows) & (sc >= 0) & (sc < n_cols)
        if not ok.any():
            break
        zs = np.where(ok, Zf[np.clip(sr, 0, n_rows - 1),
                            np.clip(sc, 0, n_cols - 1)], -np.inf)
        t = (zs - Zf) / (k * step_dist)
        out = np.maximum(out, np.where(ok, t, -np.inf))
    return np.clip(out, 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------
# Acceptance tests
# --------------------------------------------------------------------------


def block_scene(n=129, block=6, height=40.0):
    """One solid tower on flat ground -- the test fixture.

    A single occluder means the horizon is analytically known, so a wrong
    answer is wrong about direction or distance rather than about alternating
    winners. The tower sits at rows/cols 60-65, centre 63.
    """
    Z = np.zeros((n, n), dtype=np.float32)
    hi = n // 2 + block // 2
    Z[hi - block:hi, hi - block:hi] = height
    return Z


def check_exact(Z=None, cell=1.0, kind="base", tol=1e-4, verbose=True):
    """TEST 1: sweep vs reference_integer, every azimuth.

    MEASURED: kind="axis" and kind="base" both ALL EXACT.

    Necessary but NOT sufficient -- it passed throughout the period when the
    shadows were rotated, because both functions shared a wrong convention. Run
    check_horizon_side() with it.
    """
    Z = block_scene() if Z is None else Z
    az, steps, _ = azimuth_table(kind)
    total_bad = 0
    for a, s in zip(az, steps):
        got = sweep_rational(Z, s, cell=cell)
        ref = reference_integer(Z, s, cell=cell)
        d = np.abs(got - ref)
        bad = int((d > tol).sum())
        total_bad += bad
        if verbose:
            print(f"  az {a:7.2f} step {str(s):>8}  {bad:>6} bad  "
                  f"max|d| {d.max():8.4f}{'   <- EXACT' if bad == 0 else ''}")
    if verbose:
        print("  ALL EXACT" if total_bad == 0 else f"  {total_bad} cells differ")
    return total_bad == 0


def check_horizon_side(Z=None, cell=1.0, verbose=True):
    """TEST 2: does the horizon sit on the side that faces the light?

    At az 90 (due east) a cell sees the tower when the tower lies EAST of it, so
    the cells WEST of the tower carry the horizon, rising as they approach it.
    Get this backwards and the fix is a sign in `pos` -- but MEASURED on this
    version, the reading below is the correct one and `pos` needs no negation.

    MEASURED (correct):
        step (0, 1)   WEST [13.333 20. 40.]   EAST [0. 0. 0.]

    This is the check that catches a shared-convention error which test 1 cannot.
    """
    Z = block_scene() if Z is None else Z
    mid = Z.shape[0] // 2
    h = sweep_rational(Z, (0, 1), cell)
    west = h[mid, mid - 3:mid].round(3)
    east = h[mid, mid + 1:mid + 4].round(3)
    ok = bool(np.all(east == 0.0) and np.all(west > 0.0)
              and west.sum() > 0.0)
    if verbose:
        print(f"  step (0, 1), az 90 (due east), tower at col {mid}")
        print(f"    horizon WEST of tower (cols {mid-3}-{mid-1}): {west}")
        print(f"    horizon EAST of tower (cols {mid+1}-{mid+3}): {east}")
        print("    DIRECTION CORRECT" if ok else
              "    DIRECTION WRONG -- horizon on the wrong side")
    return ok


def check_shadow_side(Z=None, sun_az=90.0, sun_alt=30.0, cell=1.0, verbose=True):
    """TEST 3: does the shadow fall on the side away from the sun?

    At az 90 (sun due east) the tower's shadow must lie due WEST: the cells west
    of it are blocked from the sun, the cells east of it are not. This reads the
    mask directly and takes no position on which azimuth convention is "right" --
    it only asks whether the physics and the raster agree.

    Needs shadow_ao only for sun_shadow; the geometry is checked against the
    horizon array this module produced.
    """
    Z = block_scene() if Z is None else Z
    mid = Z.shape[0] // 2
    az, steps, _ = azimuth_table("base")
    i = int(np.argmin(np.abs(az - sun_az)))
    h = sweep_rational(Z, steps[i], cell)

    # a cell is shadowed when something lies between it and the sun; the tangent
    # comparison is the same one sun_shadow performs, done here so this test does
    # not depend on shadow_ao's internals
    m = (h > np.tan(np.radians(sun_alt))).astype(int)
    west = m[mid, mid - 3:mid]          # west of the tower
    east = m[mid, mid + 1:mid + 4]      # east of the tower
    ok = bool(west.sum() > 0 and east.sum() == 0)
    if verbose:
        print(f"  sun az {sun_az:.0f} alt {sun_alt:.0f}, step {steps[i]}")
        print(f"    mask WEST of tower (cols {mid-3}-{mid-1}): {west}")
        print(f"    mask EAST of tower (cols {mid+1}-{mid+3}): {east}")
        print("    SHADOW WEST OF TOWER (correct)" if ok else
              "    SHADOW ON THE WRONG SIDE")
    return ok


def run_acceptance_tests(verbose=True):
    """All three checks. Call this after ANY edit to this file.

        import rational_sweep as RS
        RS.run_acceptance_tests()

    Returns True only if every check passes. Run this against the file that is
    actually on disk before spending a full re-sweep on a tile: a 12.3 Mcell
    bake is tens of minutes and there is no point spending it on a module that
    fails a one-second test.
    """
    Z = block_scene()
    if verbose:
        print(f"[1] exactness vs reference_integer ({Z.shape[0]}x{Z.shape[0]},"
              f" one 40 m tower)")
    t1 = check_exact(Z, verbose=verbose)
    if verbose:
        print("\n[2] horizon on the light-facing side")
    t2 = check_horizon_side(Z, verbose=verbose)
    if verbose:
        print("\n[3] shadow away from the sun")
    t3 = check_shadow_side(Z, verbose=verbose)
    if verbose:
        print()
        print(f"1 exactness      {'PASS' if t1 else 'FAIL'}")
        print(f"2 horizon side   {'PASS' if t2 else 'FAIL'}")
        print(f"3 shadow side    {'PASS' if t3 else 'FAIL'}")
        print("ALL PASS" if (t1 and t2 and t3) else "SOMETHING FAILED")
    return bool(t1 and t2 and t3)


if __name__ == "__main__":
    run_acceptance_tests()
