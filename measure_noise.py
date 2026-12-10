# Measure nDSM noise over the tile, to calibrate the merge tolerance for
# mesh simplification.
#
# DSM and DTM are the same LiDAR vintage, so the residual over a flat roof is
# sensor and interpolation noise, not a vintage mismatch. What we need is the
# distribution of that noise, so `merge_tol_m` can be set above it and below
# the smallest real roof step.
#
# Two independent estimates, deliberately, so they can disagree usefully:
#
#   A. LOCAL FLATNESS.  For every roof cell, the RMS residual of a plane fitted
#      to its 3x3 neighbourhood. Finest scale, no segmentation involved.
#
#   (A per-facet estimate from the region grower was tried and removed: it ran
#    region_grow_planes over every building, ~20 minutes, for a figure A gives
#    directly in 2 seconds.)
#
#   C. SLOPE DISTRIBUTION.  Fine histogram of per-cell slope over roof cells.
#      Noiseless flat data would give a spike at 0 deg; the width of that peak
#      is a second, independent noise estimate.
#
# Prints a report and writes it beside the NPZ.
#
# Runs as a single notebook cell; edit CONFIG only.

import sys, time, importlib, inspect
from pathlib import Path
import numpy as np

LIB = Path(r"C:\GIS")
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import pyogrio, rasterio
from pyproj import Transformer
from rasterio.features import rasterize
import roof_planes as RP
importlib.reload(RP)

# ------------------------------------------------------------------ CONFIG
STEM = "1km176250483702023LGTA2023"
DSM_TIF = Path(rf"D:\DATA\CA\DSM_TORONTO\tile017\{STEM}_DSM.tif")
DTM_TIF = Path(rf"D:\DATA\CA\DTM_TORONTO\tile017\{STEM}_DTM.tif")
BF_SHP  = Path(r"D:\DATA\CA\SHP\ON\TORONTO\TORONTO_ON_CA_BF_2023.shp")
SRC_CRS = "EPSG:3857"

OUT_NPZ    = Path(r"D:\DATA\CA\DEV\NDSM_NOISE_TILE017.npz")
OUT_REPORT = Path(r"D:\DATA\CA\DEV\NDSM_NOISE_TILE017.txt")

ROOF_MIN_H  = 1.2        # m above DTM; below this is not roof
ROOF_MAX_H  = 60.0       # above this is not this building
MIN_CELLS   = 40         # a building needs this many roof cells to contribute
N_HIST      = 400        # slope histogram bins over 0..90 deg

FLAT_SLOPE_MAX_DEG   = 3.0    # what counts as the flat peak in C

SAMPLE_BUILDINGS = None  # None = every building; a number for a quick trial
# --------------------------------------------------------------------------

for p in (DSM_TIF, DTM_TIF, BF_SHP):
    if not p.exists():
        raise SystemExit(f"missing: {p}")

_src = inspect.getsource(RP)
for need in ("region_grow_planes", "cell_xy", "fit_plane_tls", "DEFAULTS"):
    if need not in _src:
        raise SystemExit(f"stale module: {need} absent from {RP.__file__}")

print("module:", RP.__file__)
import scipy; print("scipy", scipy.__version__)
try:
    import skimage; print("skimage", skimage.__version__)
except ImportError:
    print("skimage absent -> numpy thinning fallback in the skeleton path")

# ---- rasters -------------------------------------------------------------
with rasterio.open(DSM_TIF) as src:
    dsm = src.read(1).astype(np.float32); tf = src.transform
    crs = src.crs; H, W = src.height, src.width; b = src.bounds; nd = src.nodata
with rasterio.open(DTM_TIF) as src:
    dtm = src.read(1).astype(np.float32)

nodata_seen = 0
if nd is not None:
    bad = (dsm <= nd + 1) | (dtm <= nd + 1)
    nodata_seen = int(bad.sum())
    dsm = np.where(bad, np.nan, dsm).astype(np.float32)
    dtm = np.where(bad, np.nan, dtm).astype(np.float32)

abg = (dsm - dtm).astype(np.float32)
frame = RP.Frame.from_transform(tf)
cell = frame.dist()
valid = np.isfinite(abg)

print(f"\ntile {STEM}   grid {W} x {H} @ {cell:g} m")
print(f"  valid abg cells : {int(valid.sum()):,} of {W*H:,} ({valid.sum()/(W*H):.1%})")
print(f"  nodata cells    : {nodata_seen:,}")
print(f"  abg range       : {np.nanmin(abg):.2f} .. {np.nanmax(abg):.2f} m")
print(f"  abg percentiles : p1 {np.nanpercentile(abg,1):.2f}  "
      f"p50 {np.nanpercentile(abg,50):.2f}  p99 {np.nanpercentile(abg,99):.2f} m")

# ---- footprints ----------------------------------------------------------
to_src = Transformer.from_crs(crs, SRC_CRS, always_xy=True)
pts = [to_src.transform(x, y) for x, y in
       ((b.left, b.bottom), (b.right, b.bottom),
        (b.left, b.top), (b.right, b.top))]
df = pyogrio.read_dataframe(
    str(BF_SHP),
    bbox=(min(p[0] for p in pts), min(p[1] for p in pts),
          max(p[0] for p in pts), max(p[1] for p in pts)),
    columns=[], use_arrow=True)
fwd = Transformer.from_crs(SRC_CRS, crs, always_xy=True)

def to_target(g):
    gj = g.__geo_interface__; t = gj["type"]; c = gj["coordinates"]
    ring = lambda r: [list(fwd.transform(x, y)) for x, y in r]
    if t == "Polygon":
        return {"type": "Polygon", "coordinates": [ring(r) for r in c]}
    if t == "MultiPolygon":
        return {"type": "MultiPolygon",
                "coordinates": [[ring(r) for r in poly] for poly in c]}
    return None

shapes = []
for g in df.geometry.values:
    tg = to_target(g)
    if tg is not None:
        shapes.append((tg, len(shapes) + 1))
id_raster = rasterize(shapes, out_shape=(H, W), transform=tf,
                      fill=0, all_touched=False, dtype="int32")
present = np.unique(id_raster); present = present[present > 0]
if SAMPLE_BUILDINGS:
    present = present[:SAMPLE_BUILDINGS]
print(f"  {len(present):,} footprint ids in tile")

# ---- roof mask -----------------------------------------------------------
roof_mask = np.zeros((H, W), dtype=bool)
per_building = {}
for bid in present:
    m = ((id_raster == bid) & valid
         & (abg >= ROOF_MIN_H) & (abg <= ROOF_MAX_H))
    if int(m.sum()) >= MIN_CELLS:
        roof_mask |= m
        per_building[int(bid)] = m
print(f"  roof cells usable for noise measurement: {int(roof_mask.sum()):,} "
      f"across {len(per_building):,} buildings")

# ---- A. local flatness: 3x3 plane RMS per cell ---------------------------
print("\n=== A. local flatness (RMS of a plane fitted to each cell's 3x3) ===")
t0 = time.perf_counter()

def local_plane_rms(z):
    """RMS residual of the TLS plane over each cell's 3x3 neighbourhood.

    Closed form from the neighbourhood moments, so it is one pass of shifted
    sums with no per-cell solve. Coordinates are centred on the neighbourhood
    mean before forming the normal equations, which is what keeps the fit
    well conditioned at Toronto's million-metre eastings.
    """
    pad = np.pad(z, 1, constant_values=np.nan)
    Zh = np.nan_to_num(pad, nan=0.0)
    M = (~np.isnan(pad)).astype(np.float64)

    rr = (np.arange(pad.shape[0])[:, None] * np.ones((1, pad.shape[1])))
    cc = (np.ones((pad.shape[0], 1)) * np.arange(pad.shape[1])[None, :])
    Rm = np.where(np.isnan(pad), 0.0, rr)
    Cm = np.where(np.isnan(pad), 0.0, cc)

    def win(A):
        s = np.zeros_like(z, dtype=np.float64)
        for dr in range(3):
            for dc in range(3):
                s += A[dr:dr + z.shape[0], dc:dc + z.shape[1]]
        return s

    N   = win(M)
    R   = win(Rm);      C   = win(Cm)
    Zs  = win(Zh)
    RR  = win(Rm * Rm); CCc = win(Cm * Cm); RC = win(Rm * Cm)
    RZ  = win(Rm * Zh); CZ  = win(Cm * Zh); ZZ = win(Zh * Zh)

    res = np.full(z.shape, np.nan, dtype=np.float64)
    ok = N >= 6
    if not ok.any():
        return res

    n_ = N[ok]
    r_ = R[ok] / n_; c_ = C[ok] / n_; z_ = Zs[ok] / n_
    Srr = RR[ok]  - n_ * r_ * r_
    Scc = CCc[ok] - n_ * c_ * c_
    Src = RC[ok]  - n_ * r_ * c_
    Srz = RZ[ok]  - n_ * r_ * z_
    Scz = CZ[ok]  - n_ * c_ * z_
    Szz = ZZ[ok]  - n_ * z_ * z_

    det = Srr * Scc - Src * Src
    good = np.abs(det) > 1e-9
    a = np.zeros_like(Srr); bb = np.zeros_like(Srr)
    a[good] = (Srz[good] * Scc[good] - Scz[good] * Src[good]) / det[good]
    bb[good] = (Scz[good] * Srr[good] - Srz[good] * Src[good]) / det[good]

    rss = Szz - a * Srz - bb * Scz
    dof = np.maximum(n_ - 3.0, 1.0)
    res[ok] = np.sqrt(np.maximum(rss, 0.0) / dof)
    return res

rms_local = local_plane_rms(abg)
vals_A = rms_local[roof_mask & np.isfinite(rms_local)]
print(f"  {vals_A.size:,} roof cells in {time.perf_counter()-t0:.1f}s")
med_A = np.nan
if vals_A.size:
    med_A = float(np.median(vals_A))
    print("  RMS m: " + "  ".join(
        f"p{q} {np.percentile(vals_A,q):.3f}" for q in (5, 10, 25, 50, 60, 70, 75, 90, 95, 99)))
    print(f"  median {med_A:.3f} m   mean {vals_A.mean():.3f} m")
    print("\n  cumulative share below a threshold (locates the population break):")
    for thr in (0.02, 0.05, 0.08, 0.12, 0.20, 0.40, 0.80):
        print(f"    <= {thr:>5.2f} m: {(vals_A <= thr).mean():6.1%}  "
              f"({int((vals_A <= thr).sum()):>9,} cells)")

# ---- C. slope distribution ----------------------------------------------
print("\n=== C. slope distribution over roof cells ===")
peak = 0
flat_sel = np.zeros(1, dtype=bool)
med_slope_deg = np.nan
hist = np.zeros(1, dtype=np.int64); edges = np.zeros(2)
gy, gx = np.gradient(abg.astype(np.float64), cell, cell)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
sl = slope[roof_mask & np.isfinite(slope)]
if sl.size:
    hist, edges = np.histogram(sl, bins=N_HIST, range=(0.0, 90.0))
    peak = int(hist.argmax())
    binw = 90.0 / N_HIST
    print(f"  mode at {edges[peak]:.2f} deg   bin width {binw:.3f} deg   "
          f"peak count {int(hist.max()):,}")
    flat_sel = sl <= FLAT_SLOPE_MAX_DEG
    print(f"  cells below {FLAT_SLOPE_MAX_DEG} deg: {int(flat_sel.sum()):,} "
          f"({flat_sel.mean():.1%})")
    half = hist.max() / 2.0
    above = np.nonzero(hist >= half)[0]
    if above.size:
        print(f"  peak half-width: {edges[above[0]]:.3f} .. "
              f"{edges[above[-1] + 1]:.3f} deg")
    if flat_sel.any():
        med_slope_deg = float(np.median(sl[flat_sel]))
        # a plane through cells spaced d apart has slope noise ~ rms/(d*sqrt2)
        implied = np.radians(med_slope_deg) * cell * np.sqrt(2.0)
        print(f"  median slope within the flat peak {med_slope_deg:.3f} deg "
              f"-> implied per-cell noise ~{implied:.3f} m")
    print(f"  slope p50 {np.median(sl):.2f}  p90 {np.percentile(sl,90):.2f}  "
          f"p99 {np.percentile(sl,99):.2f} deg")

# ---- flat-roof sanity: a genuinely flat roof should be tight --------------
print("\n=== roof cells by slope band (how much of the tile is actually flat) ===")
if sl.size:
    bands = [(0, 1), (1, 3), (3, 10), (10, 30), (30, 45), (45, 90)]
    for lo, hi in bands:
        sel = (sl >= lo) & (sl < hi)
        print(f"  {lo:>2}-{hi:<2} deg: {int(sel.sum()):>9,} ({sel.mean():6.1%})")

# ---- implied merge tolerance --------------------------------------------
print("\n=== implied merge tolerance ===")
for label, val in [
    ("A median", float(np.median(vals_A)) if vals_A.size else np.nan),
    ("A p75", float(np.percentile(vals_A, 75)) if vals_A.size else np.nan),
    ("A p90", float(np.percentile(vals_A, 90)) if vals_A.size else np.nan),
    ("A p99", float(np.percentile(vals_A, 99)) if vals_A.size else np.nan),
]:
    if np.isfinite(val):
        print(f"  {label}: {val:.3f} m  ->  merge_tol {3*val:.2f} m (3x), "
              f"{5*val:.2f} m (5x)")
print("\n  guideline: merge_tol_m must sit ABOVE the flat-roof noise and BELOW")
print("  the smallest roof step worth keeping. At 1-2 m final render resolution")
print("  a 0.5 m step is still visible, so keep merge_tol_m below 0.5.")

np.savez_compressed(
    OUT_NPZ,
    rms_local=vals_A.astype(np.float32) if vals_A.size else np.zeros(0, np.float32),
    slope=sl.astype(np.float32) if sl.size else np.zeros(0, np.float32),
    slope_hist=hist.astype(np.int64), slope_edges=edges.astype(np.float64),
    roof_cells=int(roof_mask.sum()), cell_size=float(cell),
)

lines = [
    f"tile {STEM}",
    f"grid {W} x {H} @ {cell:g} m",
    f"valid cells {int(valid.sum())}   roof cells {int(roof_mask.sum())}",
]
lines.append(
    (f"A local flatness: median {med_A:.4f} m  "
     f"p90 {float(np.percentile(vals_A,90)):.4f}  "
     f"p99 {float(np.percentile(vals_A,99)):.4f}  n={vals_A.size}")
    if vals_A.size else "A local flatness: no cells")
lines.append(
    (f"C slope: mode {float(edges[peak]):.3f} deg  "
     f"flat fraction {float(flat_sel.mean()):.4f}")
    if sl.size else "C slope: no cells")
OUT_REPORT.write_text("\n".join(lines) + "\n")

print(f"\nwrote {OUT_NPZ}")
print(f"wrote {OUT_REPORT}")
