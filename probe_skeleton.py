# Probe the skeleton stage on single tile buildings and dump calibration data.
#
# For each building: times each stage, reports candidacy and pruning evidence,
# and saves the raw + pruned skeleton masks, distance transform, boundary trace
# and candidate cell sets so the prune allowance and the rectilinearity gate can
# be set from the observed distributions rather than from a guess.
#
# Writes an NPZ per building plus one summary NPZ. Runs in minutes, not hours.

import sys, time, importlib, inspect, json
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
DUMP_DIR = Path(r"D:\DATA\CA\DEV\SKEL_PROBE")
SRC_CRS = "EPSG:3857"

PROBE_IDS = [2, 3, 4, 5, 6, 7]   # from the previous probe run; None = sample N
N_SAMPLE  = 8
ROOF_MIN_H = 1.2

SKEL = dict(RP.SKELETON_DEFAULTS)   # edit here to try different thresholds
# --------------------------------------------------------------------------

DUMP_DIR.mkdir(parents=True, exist_ok=True)

_src = inspect.getsource(RP)
missing = [n for n in ("is_skeletonisable", "footprint_skeleton",
                       "skeleton_candidate_planes", "SKELETON_DEFAULTS")
           if n not in _src]
if missing:
    raise SystemExit(f"stale module, missing {missing}. Save the current "
                     f"roof_planes.py over C:\\GIS and restart.")
import scipy; print("scipy", scipy.__version__)
try:
    import skimage; print("skimage", skimage.__version__)
except ImportError:
    print("skimage absent -> numpy thinning fallback")
print("params:", json.dumps(SKEL, indent=None))

# ---- rasters -------------------------------------------------------------
with rasterio.open(DSM_TIF) as src:
    dsm = src.read(1).astype(np.float32); tf = src.transform
    crs = src.crs; H, W = src.height, src.width; b = src.bounds; nd = src.nodata
with rasterio.open(DTM_TIF) as src:
    dtm = src.read(1).astype(np.float32)
if nd is not None:
    dsm = np.where(dsm <= nd + 1, np.nan, dsm)
    dtm = np.where(dtm <= nd + 1, np.nan, dtm)
abg = (dsm - dtm).astype(np.float32)
frame = RP.Frame.from_transform(tf)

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

shapes, rings = [], {}
for g in df.geometry.values:
    tg = to_target(g)
    if tg is None: continue
    rid = len(shapes) + 1
    shapes.append((tg, rid))
    rings[rid] = np.asarray(
        tg["coordinates"][0] if tg["type"] == "Polygon"
        else tg["coordinates"][0][0], dtype=np.float64)

id_raster = rasterize(shapes, out_shape=(H, W), transform=tf,
                      fill=0, all_touched=False, dtype="int32")

if PROBE_IDS is None:
    PRESENT = np.unique(id_raster); PRESENT = PRESENT[PRESENT > 0]
    PROBE_IDS = [int(v) for v in PRESENT[:N_SAMPLE]]
print(f"\nprobes: {PROBE_IDS}")

# ---- per-building probe --------------------------------------------------
summary = []
print(f"\n{'id':>6} {'cells':>6} {'bbox':>9} {'candid':>7} {'skel':>6} "
      f"{'cands':>6} {'cov':>6}  endpoints/comps  reason")
for bid in PROBE_IDS:
    m = (id_raster == bid) & np.isfinite(abg) & (abg >= ROOF_MIN_H)
    if not m.any():
        print(f"{bid:>6}   no roof cells"); continue

    rows, cols = np.nonzero(m)
    bh = int(rows.max() - rows.min() + 1); bw = int(cols.max() - cols.min() + 1)
    rec = {"bldg_id": int(bid), "cells": int(m.sum()), "bh": bh, "bw": bw}

    # -- candidacy, with the prune report captured -------------------------
    t0 = time.perf_counter()
    prune_rep = {}
    try:
        skel_raw, dist = RP.footprint_skeleton(m, frame, params=SKEL)
        t_skel = time.perf_counter() - t0
        skel_pruned = RP._prune_skeleton(skel_raw, dist, frame,
                                         {**RP.DEFAULTS, **SKEL},
                                         report=prune_rep)
        t_prune = time.perf_counter() - t0 - t_skel
    except Exception as exc:
        print(f"{bid:>6} FAILED in skeleton: {type(exc).__name__}: {exc}")
        continue

    t1 = time.perf_counter()
    ok, met = RP.is_skeletonisable(m, frame, ring=rings.get(bid), params=SKEL)
    t_cand = time.perf_counter() - t1

    ends_raw = RP._skeleton_endpoints(skel_raw)
    ends_pr = RP._skeleton_endpoints(skel_pruned)
    ncomp_raw = RP._skeleton_components(skel_raw)
    ncomp_pr = RP._skeleton_components(skel_pruned)

    rec.update(t_skeleton=t_skel, t_prune=t_prune, t_candidacy=t_cand,
               ok=bool(ok), rect=met.get("rect"), endpoints_after=len(ends_pr),
               comps_after=ncomp_pr, reason=met.get("reason", ""),
               prune=prune_rep)

    # -- candidates --------------------------------------------------------
    t2 = time.perf_counter()
    try:
        cands, info = RP.skeleton_candidate_planes(m, frame, params=SKEL)
        t_cands = time.perf_counter() - t2
        err = ""
    except Exception as exc:
        cands, info, err = [], {}, f"{type(exc).__name__}: {exc}"
        t_cands = time.perf_counter() - t2

    rec.update(t_candidates=t_cands, n_candidates=len(cands),
               coverage=info.get("coverage", 0.0), info_reason=info.get("reason", ""))
    if err:
        rec["raised"] = err

    print(f"{bid:>6} {int(m.sum()):>6} {bh:>4}x{bw:<4} {t_cand:>6.2f}s "
          f"{t_skel:>5.2f}s {len(cands):>6} {info.get('coverage',0):>6.3f}  "
          f"raw {len(ends_raw)}/{ncomp_raw} -> pr {len(ends_pr)}/{ncomp_pr}  "
          f"{err or met.get('reason') or info.get('reason','')}")

    # -- dump everything needed to calibrate -------------------------------
    d = {"mask": m, "dist": dist.astype(np.float32),
         "skel_raw": skel_raw, "skel_pruned": skel_pruned,
         "bh": bh, "bw": bw, "cells": int(m.sum())}
    if cands:
        d["cand_labels"] = np.zeros(m.shape, dtype=np.int32)
        for k, cd in enumerate(cands):
            rr, cc = cd["cells"]
            d["cand_labels"][rr, cc] = k + 1
        d["cand_sizes"] = np.array([c["n_cells"] for c in cands], dtype=np.int32)
    if prune_rep.get("lengths_cells"):
        d["branch_lengths"] = np.asarray(prune_rep["lengths_cells"], dtype=np.float32)
    np.savez_compressed(DUMP_DIR / f"skel_bldg_{bid}.npz", **d)
    summary.append(rec)

# ---- summary -------------------------------------------------------------
if summary:
    np.savez_compressed(
        DUMP_DIR / "skel_probe_summary.npz",
        ids=np.array([r["bldg_id"] for r in summary], dtype=np.int32),
        cells=np.array([r["cells"] for r in summary], dtype=np.int32),
        ok=np.array([r.get("ok", False) for r in summary], dtype=np.int8),
        rect=np.array([r.get("rect") or np.nan for r in summary], dtype=np.float32),
        ends=np.array([r.get("endpoints_after", -1) for r in summary], dtype=np.int32),
        comps=np.array([r.get("comps_after", -1) for r in summary], dtype=np.int32),
        n_cand=np.array([r.get("n_candidates", 0) for r in summary], dtype=np.int32),
        cov=np.array([r.get("coverage", 0.0) for r in summary], dtype=np.float32),
        t_cand=np.array([r.get("t_candidacy", 0.0) for r in summary], dtype=np.float32),
        t_skel=np.array([r.get("t_skeleton", 0.0) for r in summary], dtype=np.float32),
    )

    # the branch-length distribution: this is what sets skel_prune_cells
    all_len = [np.asarray(r["prune"].get("lengths_cells", []), dtype=np.float32)
               for r in summary if r.get("prune")]
    all_len = [a for a in all_len if a.size]
    if all_len:
        L = np.concatenate(all_len)
        print(f"\n=== branch lengths (cells), {L.size} branches ===")
        for q in (10, 25, 50, 75, 90):
            print(f"  p{q:<3} {np.percentile(L, q):6.1f}")
        for thr in (2, 3, 4, 6, 8, 12):
            print(f"  <= {thr:<3} cells: {int((L <= thr).sum()):>5} "
                  f"({(L <= thr).mean():.1%})  <- would be pruned")
    rects = np.array([r.get("rect") for r in summary
                      if r.get("rect") is not None], dtype=np.float32)
    if rects.size:
        print(f"\n=== rectilinearity ({rects.size} buildings) ===")
        for q in (10, 25, 50, 75, 90):
            print(f"  p{q:<3} {np.percentile(rects, q):6.3f}")
        for thr in (0.4, 0.5, 0.6, 0.7):
            print(f"  above {thr}: {int((rects > thr).sum()):>4} "
                  f"({(rects > thr).mean():.1%})")
    tc = np.array([r.get("t_candidacy", 0.0) for r in summary])
    print(f"\ntimings: candidacy {tc.mean():.2f}s mean, "
          f"{tc.max():.2f}s max; skeleton {np.mean([r.get('t_skeleton',0) for r in summary]):.2f}s mean")

print(f"\ndumps written to {DUMP_DIR}")
