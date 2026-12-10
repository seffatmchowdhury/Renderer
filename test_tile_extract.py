# Extract roof facets for a few hundred footprints on the working tile, export
# a shapefile, and render pitch + azimuth.
#
# Pipeline: felzenszwalb -> TLS plane fit -> wall snapping -> polygons. The merge
# stage is NOT called; see roof_pipeline's docstring for why it was dropped.
#
# Outputs:
#   ROOF_FACETS_TILE017.shp   one polygon per facet, with pitch/azimuth/normal
#   ROOF_PITCH_AZ_TILE017.png two panels, coloured by pitch and by azimuth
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, hsv_to_rgb

import roof_pipeline as PIPE
import seg_skimage as SS
importlib.reload(SS)
importlib.reload(PIPE)

# ------------------------------------------------------------------ CONFIG
STEM     = "1km176250483702023LGTA2023"
DSM_TIF  = Path(rf"D:\DATA\CA\DSM_TORONTO\tile017\{STEM}_DSM.tif")
DTM_TIF  = Path(rf"D:\DATA\CA\DTM_TORONTO\tile017\{STEM}_DTM.tif")
BF_SHP   = Path(r"D:\DATA\CA\SHP\ON\TORONTO\TORONTO_ON_CA_BF_2023.shp")
SRC_CRS  = "EPSG:3857"

OUT_SHP  = Path(r"D:\DATA\CA\DEV\ROOF_FACETS_TILE017.shp")
OUT_PNG  = Path(r"D:\DATA\CA\DEV\ROOF_PITCH_AZ_TILE017.png")
OUT_NPZ  = Path(r"D:\DATA\CA\DEV\ROOF_FACETS_TILE017.npz")

N_BUILDINGS = 300          # how many footprints to process
ROOF_MIN_H  = 1.2
ROOF_MAX_H  = 60.0
MIN_CELLS   = 20           # skip footprints too small to hold a plane

PARAMS = {
    "seed_scale": 32.0,
    "seed_min_size": 40,
    "seed_sigma": 0.8,
    "min_facet_cells": 6,
    "erode_cells": 1,
    "grow_back": True,
    "snap_wall": True,
    "max_facet_pitch_deg": 50.0,
}

PITCH_VMAX = 45.0          # deg; above this saturates (near-vertical faces)
# ------------------------------------------------------------------

for p in (DSM_TIF, DTM_TIF, BF_SHP):
    if not p.exists():
        raise SystemExit(f"missing: {p}")

for need in ("facet_polygons", "extract", "facet_records"):
    if need not in inspect.getsource(PIPE):
        raise SystemExit(f"stale roof_pipeline.py: {need} absent")
import skimage
print(f"skimage {skimage.__version__} (REAL)")

# ---- rasters -------------------------------------------------------------
with rasterio.open(DSM_TIF) as s:
    dsm = s.read(1).astype(np.float32); tf = s.transform
    crs = s.crs; H, W = s.height, s.width; b = s.bounds; nd = s.nodata
with rasterio.open(DTM_TIF) as s:
    dtm = s.read(1).astype(np.float32)
if nd is not None:
    bad = (dsm <= nd + 1) | (dtm <= nd + 1)
    dsm = np.where(bad, np.nan, dsm); dtm = np.where(bad, np.nan, dtm)
abg = (dsm - dtm).astype(np.float32)
frame = PIPE.Frame.from_transform(tf)
cell = frame.dist()
print(f"tile {STEM}  {W}x{H} @ {cell:g} m   crs {crs}")

# ---- footprints ----------------------------------------------------------
to_src = Transformer.from_crs(crs, SRC_CRS, always_xy=True)
corners = [to_src.transform(x, y) for x, y in
           ((b.left, b.bottom), (b.right, b.bottom),
            (b.left, b.top), (b.right, b.top))]
df = pyogrio.read_dataframe(
    str(BF_SHP),
    bbox=(min(p[0] for p in corners), min(p[1] for p in corners),
          max(p[0] for p in corners), max(p[1] for p in corners)),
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
present = np.unique(id_raster); present = present[present > 0]
print(f"{len(present):,} footprint ids in tile")

# ---- extract -------------------------------------------------------------
print(f"\n=== extracting up to {N_BUILDINGS} footprints ===")
recs, polys, per_bldg = [], [], []
t_all = time.perf_counter()
n_done = n_skip = n_err = 0

for bid in present:
    if n_done >= N_BUILDINGS:
        break
    m = ((id_raster == bid) & np.isfinite(abg)
         & (abg >= ROOF_MIN_H) & (abg <= ROOF_MAX_H))
    if int(m.sum()) < MIN_CELLS:
        n_skip += 1
        continue
    try:
        facets, info = PIPE.extract(abg, m, frame, ring=rings.get(int(bid)),
                                    params=PARAMS)
    except Exception as exc:
        n_err += 1
        if n_err <= 3:
            print(f"  {bid}: {type(exc).__name__}: {exc}")
        continue
    if not facets:
        n_skip += 1
        continue

    n_done += 1
    recs.extend(PIPE.facet_records(facets, int(bid)))
    for item in PIPE.facet_polygons(facets, frame):
        polys.append({"bldg_id": int(bid), "facet": item["facet"], "xy": item["xy"]})
    per_bldg.append({"bldg_id": int(bid), "facets": len(facets),
                     "cells": int(m.sum()),
                     "coverage": info.get("coverage", 0.0)})
    if n_done % 50 == 0:
        print(f"    {n_done}/{N_BUILDINGS}  facets={len(recs):,}  "
              f"{time.perf_counter()-t_all:.0f}s")

print(f"  done {n_done} buildings, {n_skip} skipped, {n_err} errored in "
      f"{time.perf_counter()-t_all:.0f}s")
print(f"  facets: {len(recs):,}   polygons: {len(polys):,}")

if not recs:
    raise SystemExit("no facets extracted -- check PARAMS and the roof mask")

# ---- summary ------------------------------------------------------------
pit = np.array([r["pitch_deg"] for r in recs])
azi = np.array([r["azimuth_deg"] for r in recs])
npc = np.array([b["facets"] for b in per_bldg])
cov = np.array([b["coverage"] for b in per_bldg])
print("\n=== summary ===")
print(f"  facets per building : min {npc.min()}  median {int(np.median(npc))}  "
      f"max {npc.max()}")
print(f"  coverage            : min {cov.min():.4f}  mean {cov.mean():.4f}")
print(f"  pitch deg           : p10 {np.percentile(pit,10):.1f}  "
      f"median {np.median(pit):.1f}  p90 {np.percentile(pit,90):.1f}  "
      f"max {pit.max():.1f}")
print(f"  flat (<1.5 deg)     : {int((pit < 1.5).sum()):,} "
      f"({(pit < 1.5).mean():.1%})")
print(f"  above {PARAMS['max_facet_pitch_deg']:.0f} deg: "
      f"{int((pit > PARAMS['max_facet_pitch_deg']).sum()):,} "
      f"({(pit > PARAMS['max_facet_pitch_deg']).mean():.1%})  <- wall bands?")
print(f"  snapped to a wall   : {sum(r['snapped'] for r in recs):,} "
      f"({np.mean([r['snapped'] for r in recs]):.1%})")

# ---- shapefile ----------------------------------------------------------
from shapely.geometry import Polygon
geoms, props = [], []
for p in polys:
    xy = p["xy"]
    if len(xy) < 4:
        continue
    try:
        g = Polygon(xy)
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            continue
    except Exception:
        continue
    f = p["facet"]
    geoms.append(g)
    props.append({
        "bldg_id": p["bldg_id"],
        "n_cells": int(f["n_cells"]),
        "area_m2": round(float(f["area_m2"]), 2),
        "pitch_deg": round(float(f["pitch_deg"]), 2),
        "azimuth_deg": round(float(f["azimuth_deg"]), 2),
        "rms_m": round(float(f["rms"]), 4),
        "snapped": int(bool(f["snapped"])),
    })

import geopandas as gpd
gdf = gpd.GeoDataFrame(props, geometry=geoms, crs=crs)
for suf in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
    q = OUT_SHP.with_suffix(suf)
    if q.exists():
        q.unlink()
gdf.to_file(str(OUT_SHP), driver="ESRI Shapefile", encoding="utf-8")
print(f"\nwrote {OUT_SHP}  ({len(gdf):,} facet polygons)")
print(f"  fields: {[c for c in gdf.columns if c != 'geometry']}")

# ---- render: pitch and azimuth -----------------------------------------
print("\n=== rendering ===")
fig, axes = plt.subplots(1, 2, figsize=(22, 11))

# panel 1: pitch, sequential
norm = Normalize(vmin=0.0, vmax=PITCH_VMAX)
cmap = matplotlib.colormaps["viridis"]
for g, f in zip(geoms, props):
    x, y = g.exterior.xy
    axes[0].fill(x, y, color=cmap(norm(f["pitch_deg"])), linewidth=0.15,
                 edgecolor="0.25")
axes[0].set_title(f"Roof facet pitch (deg, clipped at {PITCH_VMAX:.0f})")
axes[0].set_aspect("equal")
axes[0].set_xticks([]); axes[0].set_yticks([])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=axes[0], shrink=0.7, label="pitch (deg)")

# panel 2: azimuth as HSV hue, saturation fixed, so direction reads at a glance
for g, f in zip(geoms, props):
    x, y = g.exterior.xy
    h = (float(f["azimuth_deg"]) % 360.0) / 360.0
    v = 0.55 + 0.45 * min(float(f["pitch_deg"]) / PITCH_VMAX, 1.0)
    rgb = hsv_to_rgb((h, 0.85, v))
    axes[1].fill(x, y, color=rgb, linewidth=0.15, edgecolor="0.25")
axes[1].set_title("Roof facet azimuth (hue = downslope direction)")
axes[1].set_aspect("equal")
axes[1].set_xticks([]); axes[1].set_yticks([])

hues = np.linspace(0, 1, 256)
grad = hsv_to_rgb(np.stack([hues, np.full(256, 0.85), np.full(256, 1.0)], axis=1))
bar = np.tile(grad[None, :, :], (24, 1, 1))
axb = fig.add_axes([0.62, 0.06, 0.28, 0.025])
axb.imshow(bar, aspect="auto", extent=[0, 360, 0, 1])
axb.set_yticks([])
axb.set_xticks([0, 90, 180, 270, 360])
axb.set_xticklabels(["0 (N)", "90 (E)", "180 (S)", "270 (W)", "360"])
axb.set_xlabel("azimuth of downslope", fontsize=9)

fig.suptitle(f"Roof facets, tile 017 -- {len(gdf):,} facets over "
             f"{len(per_bldg):,} buildings", fontsize=13)
fig.tight_layout(rect=[0, 0.05, 1, 0.96])
fig.savefig(str(OUT_PNG), dpi=150)
plt.close(fig)
print(f"wrote {OUT_PNG}")

np.savez_compressed(
    OUT_NPZ,
    bldg_id=np.array([r["bldg_id"] for r in recs], dtype=np.int32),
    pitch=np.array([r["pitch_deg"] for r in recs], dtype=np.float32),
    azimuth=np.array([r["azimuth_deg"] for r in recs], dtype=np.float32),
    area_m2=np.array([r["area_m2"] for r in recs], dtype=np.float32),
    rms=np.array([r["rms_m"] for r in recs], dtype=np.float32),
    per_bldg_facets=np.array([b["facets"] for b in per_bldg], dtype=np.int32),
    per_bldg_coverage=np.array([b["coverage"] for b in per_bldg], dtype=np.float32),
)
print(f"wrote {OUT_NPZ}")
