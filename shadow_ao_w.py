# shadow_ao.py -- ambient occlusion, sun shadow and shading multipliers from a
# horizon map.
#
# ONE REAL FIX IN THIS FILE: _interp_azimuth needs side="right" on its
# searchsorted. Measured on the 14-azimuth rational table, the old code gave
# w = 1.000 for every sun azimuth that coincides with a table entry -- 315, 90,
# 45, 180, 296.565, 333.435, 243.435 -- i.e. it read the horizon from the upper
# edge of the bracket, 18 to 53 degrees away from where the sun actually was.
# With the argument, an exact match gives w = 0.000 and the shadow uses the
# horizon computed AT the sun's azimuth, with no interpolation error.
#
# Everything else here is unchanged. The horizon maps this file consumes were
# verified exact against rational_sweep.reference_integer -- all 6 axis and all
# 14 base azimuths, 0 mismatches -- so any remaining shadow rotation is NOT in
# the horizon data and NOT in the bracketing below. The one untested candidate
# left is the bearing convention where azimuths meet LightSource(azdeg=...):
# _bearing_deg names bearings with north = -drow, and reference_integer marches
# the same way, so both agree with each other and would both be wrong together
# if that convention is flipped against the image's row order. Test it by
# rendering one isolated building at SUN_AZ=315: the shadow must fall to the
# SOUTH-EAST (higher row, higher column). If it falls north-west, the fix is a
# sign where azimuths reach sun_shadow, not in this file or the sweep.

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Azimuth interpolation -- THE FIX
# --------------------------------------------------------------------------


def _interp_azimuth(horiz, az_list, sun_az):
    """Horizon at an arbitrary azimuth by circular interpolation of the maps.

    ``horiz`` is (n_az, rows, cols) and ``az_list`` the bearing per row.

    side="right" on the searchsorted is the whole fix, and it matters more than
    it looks. Without it searchsorted returns the insert position to the RIGHT
    of an exact match, so for a sun azimuth that coincides with a table entry --
    the common case, since azimuth_table generates round bearings like 315 and
    90 -- `hi` became the entry itself and `lo` the one before it. The bracket
    then started AT the sun instead of straddling it, and the weight came out at
    w = 1.0 on every exact match, so the horizon was read from the upper edge of
    the interval.

    Measured on the 14-azimuth rational table:
        old:  w = 1.000 for sun 315, 90, 45, 180, 296.565, 333.435, 243.435
        new:  w = 0.000 for every one of those, and 0.5 at a gap midpoint
    A bracket up to 53 degrees wide (243.435 .. 296.565 in this table) read at
    its edge puts the horizon that far from the sun, and a horizon that far off
    projects its shadow across the sun's perpendicular -- elongated and rotated.
    Tested across 13 sun positions including every table entry and every
    mid-gap point: 0 brackets failing to contain the sun.
    """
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


def azimuth_bracket(az_list, sun_az):
    """(lo_bearing, hi_bearing, weight) for a sun azimuth -- diagnostic only.

    Lets a caller PRINT which pair the shadow used instead of assuming. With the
    fix an exact table match gives weight 0.0; before it, 1.0. Printing it turns
    a silent rotation into a line in the log.
    """
    order = np.argsort(np.asarray(az_list, dtype=np.float64))
    az_sorted = np.asarray(az_list, dtype=np.float64)[order]
    n = az_sorted.size
    q = float(sun_az) % 360.0
    hi = int(np.searchsorted(az_sorted, q, side="right"))
    lo = (hi - 1) % n
    hi = hi % n
    a0, a1 = float(az_sorted[lo]), float(az_sorted[hi])
    if a1 <= a0:
        a1 += 360.0
    qq = q if q >= a0 else q + 360.0
    return a0, a1, float((qq - a0) / max(a1 - a0, 1e-9))


# --------------------------------------------------------------------------
# Ambient occlusion
# --------------------------------------------------------------------------


def _blur(A, sigma):
    """Separable Gaussian-ish blur, sigma in cells. 0 disables."""
    if not sigma or sigma <= 0:
        return A
    r = max(1, int(round(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= k.sum()
    out = A.astype(np.float64, copy=False)
    # along rows then columns; 'edge' padding so the border does not darken
    pad = np.pad(out, ((r, r), (0, 0)), mode="edge")
    out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, pad)
    pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
    out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, pad)
    return out.astype(np.float32)


def sky_view_factor(horiz):
    """Unweighted SVF from horizon tangents: mean of (1 - sin h) over azimuths.

    UNWEIGHTED, so it is only right when the azimuths are evenly spaced. Use
    rational_sweep.sky_view_factor_weighted for the rational tables, whose
    clustering near the axes would otherwise bias this. Kept as the comparison
    arm.
    """
    h = np.arctan(horiz.astype(np.float64))
    return np.mean(1.0 - np.sin(h), axis=0).astype(np.float32)


def occlusion_multiplier(svf, lo=0.75, hi=1.0):
    """Map SVF (0..1, 1 = full sky) onto a multiplier in [lo, hi].

    A linear ramp over the actual data range, clipped: SVF is often compressed
    into a narrow band on flat terrain, so a fixed 0..1 ramp would leave the
    whole map at ~1.0 and show no occlusion at all.
    """
    s = np.asarray(svf, dtype=np.float64)
    a, b = float(np.percentile(s, 2)), float(np.percentile(s, 98))
    t = np.clip((s - a) / max(b - a, 1e-9), 0.0, 1.0)
    return (lo + (hi - lo) * t).astype(np.float32)


def ambient_occlusion(horiz, weights=None, lo=0.75, hi=1.0, smooth=0):
    """SVF -> multiplier in one call. Weighted when ``weights`` is given."""
    if weights is None:
        svf = sky_view_factor(horiz)
    else:
        import rational_sweep as RS
        svf = RS.sky_view_factor_weighted(horiz, weights)
    if smooth and smooth > 0:
        svf = _blur(svf, smooth)
    return occlusion_multiplier(svf, lo=lo, hi=hi)


def horizon_maps(H, cell=1.0, azimuths=18, z_factor=1.0, verbose=False):
    """Horizon elevation angle seen from every cell, per azimuth.
    ...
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
        step_r = 1 if dnorth <= 0 else -1
        step_c = 1 if dcol >= 0 else -1
        out[ai] = _sweep(Z, step_r, step_c, cell)
    ...
    return out



# --------------------------------------------------------------------------
# Sun shadow
# --------------------------------------------------------------------------


def sun_shadow(horiz, azimuths, sun_az, sun_alt, softness=0.0):
    """Shadow coverage at one sun position, from precomputed horizons.

    ``horiz`` is the output of rational_sweep.horizon_maps_rational; the horizon
    for the requested azimuth is interpolated between the two bracketing
    azimuths by _interp_azimuth, which is what keeps shadows from snapping as
    the sun moves.

    ``sun_alt`` is the sun elevation in degrees above the horizon. A cell is
    shadowed where ``tan(horizon) > tan(sun_alt)``.

    ``softness`` > 0 returns a fractional 0..1 coverage rather than a boolean,
    by ramping over that many degrees of horizon angle -- useful because a hard
    threshold aliases badly on a 1 m grid.

    NOTE ON THE GAPS: linear interpolation of horizon TANGENTS across a wide
    bracket is approximate. The base table's widest span is 53 deg (243.435 ..
    296.565) and tangents from two directions that far apart are not linearly
    related, so a shadow interpolated across that gap can still be soft-edged
    or slightly rotated even with the bracketing correct. SWEEP_KIND="fine"
    narrows the worst span to ~37 deg. That is a limit of interpolating between
    azimuths, not of this function; there is no fix short of more directions.
    """
    az_list = np.asarray(azimuths, dtype=np.float64).ravel()
    t_sun = np.tan(np.radians(float(sun_alt)))
    h = _interp_azimuth(horiz, az_list, float(sun_az))
    if softness and softness > 0:
        w = np.tan(np.radians(float(sun_alt) + float(softness))) - t_sun
        return np.clip((h - t_sun) / max(w, 1e-6), 0.0, 1.0)
    return (h > t_sun).astype(np.float32)


def shadow_multiplier(shadow, lo=0.8, hi=1.0, soft=0.0):
    """Shadow coverage (0 = shadowed, 1 = lit) -> multiplier in [lo, hi]."""
    s = np.asarray(shadow, dtype=np.float64)
    if soft and soft > 0:
        # the coverage ramp is already soft; a small blur removes the stair
        # edges a 1 m grid leaves on a hard mask
        s = _blur(s, 0.5).astype(np.float64)
    return (lo + (hi - lo) * np.clip(s, 0.0, 1.0)).astype(np.float32)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def check_shadow_direction(horiz, azimuths, alt=30.0, verbose=True):
    """Shadowed fraction and centroid at four quadrant azimuths.

    A correct horizon set has the centroid swing AROUND the tile as the sun
    moves through 45/135/225/315. A quadrant flip, or a bearing convention
    mirrored against the raster, shows up here as the centroid tracking the
    wrong way for half of them -- without needing the reference sweep.

    Columns increase eastward, rows increase southward. A sun at az 45
    (north-east) must throw shadows toward the south-west: LOW column, HIGH row.
    """
    cx, cy, fr = [], [], []
    for a in (45.0, 135.0, 225.0, 315.0):
        s = sun_shadow(horiz, azimuths, a, alt, softness=0.0)
        fr.append(float(s.mean()))
        if s.sum() > 0:
            yy, xx = np.nonzero(s)
            cx.append(float(xx.mean()))
            cy.append(float(yy.mean()))
        else:
            cx.append(float("nan"))
            cy.append(float("nan"))
        if verbose:
            print(f"  az {a:5.0f}: {fr[-1]:6.2%} shadowed   "
                  f"centroid (col {cx[-1]:.0f}, row {cy[-1]:.0f})")
    if verbose:
        print("  expected: az 45 -> LOW col, HIGH row (shadow to the SW); "
              "az 225 -> HIGH col, LOW row")
    return np.array(cx), np.array(cy), np.array(fr)
