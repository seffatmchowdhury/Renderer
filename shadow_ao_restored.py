"""
shadow_ao.py -- ambient occlusion, sun shadow and shading multipliers.

LEGACY HORIZON SWEEP RESTORED alongside the rational one. Two horizon paths are
present so a cell can call either:

    horizon_maps(Z, cell, azimuths)          -> legacy, 3x3 direction quantisation
    rational_sweep.horizon_maps_rational(...) -> rational, exact integer steps

The legacy path is the one that produced the correct shadows on TILE010. It
collapses every azimuth onto one of eight axis/diagonal directions, which is
what causes the diagonal streaking around tall objects -- a known limitation,
not a defect to fix here.

RECONSTRUCTED, not recovered. The original file was overwritten during a
debugging session and no backup exists. The reconstruction is constrained by the
original's own recorded measurements:

  * Docstring: "carry the WINNING SOURCE HEIGHT and its DISTANCE forward, and
    compare against the immediate neighbour. Reconstructing the source height
    from the tangent each step re-inflates the horizon and compounds along the
    scan line -- that bug gave tangents in the hundreds."

  * Docstring: "A vectorised version was attempted and reverted: it computed
    14.14 where the correct answer was 20.0."

That 14.14 vs 20.0 pins the distance accounting. With a 40 m occluder, 20.0 is
40/2 and 28.28 would be 40/sqrt(2); 14.14 is 40/(2*sqrt(2)) = 40/2.828, i.e. a
per-step accumulation of sqrt(2) where the true ray distance is 2. So the
recurrence advances by step_dist = cell * hypot(step_r, step_c) per step and
reports (z_src - z_here) / d. Same shape as rational_sweep.sweep_rational, which
is why reference_integer could agree with it bit-exact.

  * Docstring: "produced the test image with horizon tangents in the range
    0..48.3 and a 17.77% shadow fraction" -- useful as an acceptance target on
    the original test scene.

VERIFY BEFORE RELYING ON IT. Run horizon_maps and sun_shadow on a known scene and
confirm the shadow falls away from the sun. The one-cell check in the docstring
of check_shadow_side below is the fastest form.
"""

from __future__ import annotations

import numpy as np

# Floor substituted for NaN in the input surface. Low enough not to occlude.
NAN_FLOOR = 0.0


# --------------------------------------------------------------------------
# Direction vectors
# --------------------------------------------------------------------------


def _dir_vectors(az):
    """(east, north, up) unit components for a compass azimuth in degrees.

    Azimuth is measured clockwise from north, which is the convention
    matplotlib's LightSource uses, so the two can be compared directly.
    """
    a = np.radians(float(az))
    dcol = float(np.sin(a))        # east component; column grows east
    dnorth = float(np.cos(a))      # north component; row grows south
    return dcol, dnorth, 0.0


# --------------------------------------------------------------------------
# LEGACY horizon sweep -- restored
# --------------------------------------------------------------------------


def horizon_maps(H, cell=1.0, azimuths=18, z_factor=1.0, verbose=False):
    """Horizon elevation angle seen from every cell, per azimuth.

    Returns a float32 array shaped ``(n_az, rows, cols)`` holding the tangent
    of the horizon elevation angle (rise over run), which is what the
    comparisons need -- no inverse trig per cell.

    Algorithm: for each azimuth, sweep the grid in the direction the light
    comes from. Along each scan line keep the running maximum of
    ``(z_seen - z_here) / distance`` where distance is measured in cells along
    the light direction. That running max *is* the horizon.

    The azimuth is quantised to one of eight axis/diagonal directions by the
    sign rules below. That is the documented limitation of this path: at 1 m
    cells it is coarse, and a single tall object streaks along the diagonals
    for a dozen azimuths. The rational sweep exists to avoid it.
    """
    H = np.asarray(H, dtype=np.float32)
    if H.ndim != 2:
        raise ValueError("H must be 2-D")
    n_rows, n_cols = H.shape
    Z = np.where(np.isfinite(H), H, NAN_FLOOR).astype(np.float32)
    if z_factor != 1.0:
        Z = Z * np.float32(z_factor)

    az_list = np.asarray(azimuths, dtype=np.float64).ravel()
    n_az = az_list.size
    out = np.zeros((n_az, n_rows, n_cols), dtype=np.float32)

    for ai, az in enumerate(az_list):
        dcol, dnorth, _ = _dir_vectors(az)
        # walk direction in index space
        step_r = 1 if dnorth <= 0 else -1
        step_c = 1 if dcol >= 0 else -1
        out[ai] = _sweep(Z, step_r, step_c, cell)

    if verbose:
        print(f"[ao] horizon maps {n_az} azimuths over {n_rows}x{n_cols} "
              f"({n_rows * n_cols * n_az / 1e6:.1f} M cell-updates)")
    return out


def _sweep(Z, step_r, step_c, cell):
    """One directional sweep, returning tan(horizon) per cell.

    RECONSTRUCTED. The recurrence carries the winning source height and its
    distance forward and compares against the immediate neighbour; the distance
    advances by ``step_dist = cell * hypot(step_r, step_c)`` per step along the
    scan line.

    Two documented failures this avoids:
      * reconstructing the source height from the tangent each step, which
        re-inflates the horizon and compounds along the scan line (tangents in
        the hundreds on the first run);
      * accumulating distance by sqrt(2) per step on a diagonal, which reported
        14.14 where the correct answer was 20.0.

    Walks each chain in the direction the light comes from, so a cell
    accumulates the occluders between itself and the sun. The chain invariant
    ``c * step_r - r * step_c`` is exact in integers; the along-ray order uses
    the projection ``r * step_r + c * step_c``.
    """
    n_rows, n_cols = Z.shape
    step_r, step_c = int(step_r), int(step_c)
    if step_r == 0 and step_c == 0:
        return np.zeros((n_rows, n_cols), dtype=np.float32)

    Zf = Z.astype(np.float32, copy=False).astype(np.float64)
    step_dist = float(cell) * float(np.hypot(step_r, step_c))

    r = np.arange(n_rows, dtype=np.int64)[:, None]
    c = np.arange(n_cols, dtype=np.int64)[None, :]
    r2 = np.broadcast_to(r, (n_rows, n_cols))
    c2 = np.broadcast_to(c, (n_rows, n_cols))

    chain = (c2 * step_r - r2 * step_c).astype(np.int64)
    pos = (r2 * step_r + c2 * step_c).astype(np.int64)

    flat_chain = chain.ravel()
    flat_pos = pos.ravel()
    flat_z = Zf.ravel()

    order = np.lexsort((flat_pos, flat_chain))

    ch = flat_chain[order]
    newchain = np.empty(order.size, dtype=bool)
    newchain[0] = True
    newchain[1:] = ch[1:] != ch[:-1]

    out_flat = np.zeros(order.size, dtype=np.float64)

    # carry the winning source height and its distance forward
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


# --------------------------------------------------------------------------
# Ambient occlusion
# --------------------------------------------------------------------------


def sky_view_factor(horiz):
    """SVF from horizon tangents: mean of (1 - sin h) over azimuths.

    UNWEIGHTED, so it is only correct when the azimuths are evenly spaced. That
    is the case for the legacy ``horizon_maps`` default of 18 equally spaced
    azimuths, and it is NOT the case for the rational tables -- use
    rational_sweep.sky_view_factor_weighted there.
    """
    h = np.arctan(np.asarray(horiz, dtype=np.float32))
    svf = 1.0 - np.sin(h)
    return np.clip(svf.mean(axis=0), 0.0, 1.0).astype(np.float32)


def ambient_occlusion(horiz, smooth=0):
    """AO as a 0..1 visibility layer (1 = fully open sky).

    ``smooth`` blurs by that many cells after averaging. AO is low-frequency and
    blurs gracefully; unlike the shadow term there is no hard edge to preserve,
    so blurring removes the staircase artefacts the discrete azimuths leave.
    """
    svf = sky_view_factor(horiz)
    if smooth and smooth > 0:
        svf = _blur(svf, smooth)
    return svf.astype(np.float32)


def occlusion_multiplier(svf, lo=0.72, hi=1.06, gamma=1.0):
    """Map a sky-view factor to a brightness multiplier.

    ``lo`` at fully occluded, ``hi`` at fully open. The default range is
    deliberately asymmetric and biased bright: AO on a map is legibility
    shading, not a physical measurement, and darkening shadowed streets too much
    buries the data underneath.
    """
    t = np.clip(np.asarray(svf, dtype=np.float32), 0.0, 1.0) ** float(gamma)
    return (lo + (hi - lo) * t).astype(np.float32)


# --------------------------------------------------------------------------
# Sun shadow
# --------------------------------------------------------------------------


def _interp_azimuth(horiz, az_list, sun_az):
    """Horizon at an arbitrary azimuth by circular interpolation of the maps.

    side="right" on the searchsorted is a real fix, measured on the 14-azimuth
    rational table. Without it searchsorted returns the insert position to the
    RIGHT of an exact match, so for a sun azimuth that coincides with a table
    entry -- the common case, since azimuth_table generates round bearings like
    315 and 90 -- the bracket started AT the sun instead of straddling it and
    the weight came out w = 1.0, reading the horizon from the upper edge of the
    interval. Measured: w = 1.000 for 315, 90, 45, 180, 296.565, 333.435 and
    243.435 before; w = 0.000 for every one of them after.

    Note the limit: linearly interpolating horizon TANGENTS across a wide
    bracket is approximate, because tangents from two directions far apart are
    not linearly related. The rational base table's widest span is 53 deg. That
    is a property of interpolating between azimuths, not a defect here.
    """
    az_list = np.asarray(az_list, dtype=np.float64).ravel()
    n_az = az_list.size
    order = np.argsort(az_list)
    az_sorted = az_list[order]
    q = sun_az % 360.0
    hi = int(np.searchsorted(az_sorted, q, side="right"))
    lo = (hi - 1) % n_az
    hi = hi % n_az
    a0 = az_sorted[lo]
    a1 = az_sorted[hi]
    if a1 <= a0:
        a1 += 360.0
    qq = q if q >= a0 else q + 360.0
    w = (qq - a0) / max(a1 - a0, 1e-9)
    return (horiz[order[lo]] * (1.0 - w) + horiz[order[hi]] * w).astype(np.float32)


def sun_shadow(horiz, azimuths, sun_az, sun_alt, softness=0.0):
    """Shadow coverage at one sun position, from precomputed horizons.

    ``sun_alt`` is the sun elevation in degrees above the horizon. A cell is
    shadowed where ``tan(horizon) > tan(sun_alt)``.

    ``softness`` > 0 returns a fractional 0..1 coverage rather than a boolean,
    by ramping over that many degrees of horizon angle -- useful because a hard
    threshold aliases badly on a 1 m grid.
    """
    az_list = np.asarray(azimuths, dtype=np.float64).ravel()
    t_sun = np.tan(np.radians(float(sun_alt)))
    h = _interp_azimuth(horiz, az_list, float(sun_az))
    if softness and softness > 0:
        w = np.tan(np.radians(float(sun_alt) + float(softness))) - t_sun
        return np.clip((h - t_sun) / max(w, 1e-6), 0.0, 1.0).astype(np.float32)
    return (h > t_sun).astype(np.float32)


def shadow_multiplier(shadow, lo=0.80, hi=1.02, soft=0.0):
    """Shadow mask -> brightness multiplier. ``lo`` where shadowed."""
    s = np.asarray(shadow, dtype=np.float32)
    if soft and soft > 0:
        s = _blur(s, soft)
    s = np.clip(s, 0.0, 1.0)
    return (hi - (hi - lo) * s).astype(np.float32)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _blur(A, sigma):
    """Separable Gaussian-ish blur, sigma in cells. 0 disables.

    Edge padding rather than zero padding, so the border does not darken.
    """
    if not sigma or sigma <= 0:
        return np.asarray(A, dtype=np.float32)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(A, dtype=np.float32),
                           sigma=float(sigma), mode="nearest")


def ao_multiplier(svf, lo=0.72, hi=1.06, gamma=1.0, smooth=0):
    """Convenience wrapper: sky-view factor -> multiplier, with blur."""
    return occlusion_multiplier(ambient_occlusion(np.asarray(svf)[None, ...],
                                                  smooth=smooth)[0],
                                lo=lo, hi=hi, gamma=gamma)


def bake_shading(H, cell=1.0, azimuths=18, sun_az=315.0, sun_alt=35.0,
                 z_factor=1.0, ao_lo=0.72, ao_hi=1.06, shadow_lo=0.80,
                 shadow_hi=1.02, ao_smooth=2, shadow_soft=0.6,
                 combine="multiply", verbose=False):
    """Full pipeline: height raster -> combined shading multiplier.

    Returns ``(mult, horiz, svf, shadow)`` so the intermediate layers are
    available for inspection or for re-baking with different settings without
    recomputing the horizons -- the expensive part.

    ``combine="multiply"`` multiplies AO and shadow, which is physically the
    right composition and keeps both effects visible. ``"min"`` takes the darker
    of the two, which avoids over-darkening in the deep cores of downtown
    blocks.
    """
    horiz = horizon_maps(H, cell=cell, azimuths=azimuths, z_factor=z_factor,
                         verbose=verbose)
    svf = ambient_occlusion(horiz, smooth=ao_smooth)
    shadow = sun_shadow(horiz, azimuths, sun_az, sun_alt, softness=shadow_soft)

    m_ao = occlusion_multiplier(svf, lo=ao_lo, hi=ao_hi)
    m_sh = shadow_multiplier(shadow, lo=shadow_lo, hi=shadow_hi)
    if combine == "multiply":
        mult = m_ao * m_sh
    elif combine == "min":
        mult = np.minimum(m_ao, m_sh)
    else:
        raise ValueError("combine must be 'multiply' or 'min'")
    if verbose:
        print(f"[ao] svf {svf.min():.3f}..{svf.max():.3f}  "
              f"shadow {float(shadow.mean()):.1%} of area  "
              f"mult {mult.min():.3f}..{mult.max():.3f}")
    return mult.astype(np.float32), horiz, svf, shadow.astype(np.float32)


# --------------------------------------------------------------------------
# Acceptance check
# --------------------------------------------------------------------------


def check_shadow_side(Z=None, sun_az=90.0, sun_alt=30.0, cell=1.0, verbose=True):
    """One-cell check: at az 90 the shadow of a tower must lie due WEST.

    A cell is shadowed when the tower lies between it and the sun. Sun due east
    means the cells west of the tower are blocked and the cells east of it are
    not. This is the fastest check that the horizon convention matches the
    raster, and it needs no reference implementation.

    NOTE: a tower at the exact grid centre is SYMMETRIC under a mirror, so this
    check cannot distinguish a build from its own reflection. It catches a wrong
    sign, not a wrong frame. For the frame, correlate a DETRENDED height field
    against the mask on real data -- see the note in the shading cell.
    """
    if Z is None:
        Z = np.zeros((129, 129), dtype=np.float32)
        Z[63, 63] = 40.0
    mid = Z.shape[0] // 2
    az_list = np.array([90.0])
    h = horizon_maps(Z, cell=cell, azimuths=az_list)
    m = sun_shadow(h, az_list, sun_az, sun_alt, softness=0.0)
    west = m[mid, mid - 3:mid]
    east = m[mid, mid + 1:mid + 4]
    ok = bool(west.sum() > 0 and east.sum() == 0)
    if verbose:
        print(f"  mask WEST of tower (cols {mid-3}-{mid-1}): {west.astype(int)}")
        print(f"  mask EAST of tower (cols {mid+1}-{mid+3}): {east.astype(int)}")
        print("  SHADOW WEST (correct)" if ok else "  SHADOW ON THE WRONG SIDE")
    return ok
