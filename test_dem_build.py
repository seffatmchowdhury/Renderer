import sys, json, time
from pathlib import Path
import numpy as np

LIB = Path(r"C:\GIS")
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import importlib

from pyproj import CRS
import dem_build as DB
import dem_shading as DS
import shadow_ao as SA
importlib.reload(DB); importlib.reload(DS); importlib.reload(SA)

# ================================================================== CONFIG
TILE_IDX = Path(r"D:\DATA\CA\DEV\tiles_index.json")
TILE     = 17

DSM_DIR     = Path(r"D:\DATA\CA\DSM_TORONTO")
DTM_DIR     = Path(r"D:\DATA\CA\DTM_TORONTO")
FOOTPRINTS  = Path(r"D:\DATA\CA\SHP\ON\TORONTO\TORONTO_ON_CA_BF_2023.shp")

OUT_TIF = Path(r"D:\DATA\CA\DEV\TILE017_BUILT_2M.tif")
OUT_NPZ = Path(r"D:\DATA\CA\DEV\TILE017_BUILT_2M.npz")

GSD = 2.0
AEA = ("+proj=aea +lat_1=43 +lat_2=45 +lat_0=44 +lon_0=-79 "
       "+datum=NAD83 +units=m +no_defs")

PARAMS = {
    "resampling": "auto",          # AVERAGE at this gsd (4x coarser than 0.5 m)
    "auto_average_ratio": 1.05,
    "merge": "last",
    "align_grid": True,
    "stencil": "footprints",       # DSM on footprints, DTM elsewhere
    "footprint_layer": None,
    "footprint_where": None,
    "footprint_bbox_pad": 0.0,
    "rasterize_all_touched": False,
    "dilate_footprint_cells": 0,
    "min_roof_cells": 0,
    "min_height_m": 0.0,
    "clip_below_m": -0.5,
    "clip_above_m": 400.0,
    "verbose": True,
    "print_every_tile": True,
}

_src = Path(r"C:\GIS\dem_build.py").read_text()
for need in ("build_built_dem", "rasterize_footprints", "merged_params"):
    if need not in _src:
        raise SystemExit(f"stale dem_build.py: {need} absent")

doc = json.loads(TILE_IDX.read_text())
tiles = {t["index"]: t for t in doc["tiles"]}
if TILE not in tiles:
    raise SystemExit(f"tile {TILE} not in {TILE_IDX.name} (0..{max(tiles)})")
BBOX = tuple(float(v) for v in tiles[TILE]["bbox"])

target = CRS.from_proj4(AEA)
print(f"tile {TILE} bbox (Albers): {tuple(round(v, 1) for v in BBOX)}")
print(f"target CRS: {target.name}")

dsm_paths = sorted(DSM_DIR.glob("*.tif"))
dtm_files = sorted(DTM_DIR.glob("*.tif"))
if not dsm_paths or not dtm_files:
    raise SystemExit(f"no rasters in {DSM_DIR} or {DTM_DIR}")
print(f"\nsources: {len(dsm_paths)} DSM, {len(dtm_files)} DTM")

# ---- build --------------------------------------------------------------
print(f"\n=== building footprint-stencilled DEM at {GSD:g} m ===")
t0 = time.perf_counter()
res = DB.build_built_dem(
    dsm_paths=dsm_paths,
    dtm_paths=dtm_files,
    target_crs=target,
    bbox=BBOX,
    gsd=GSD,
    out_path=OUT_TIF,
    params={**PARAMS, "footprints": str(FOOTPRINTS)},
)
el = time.perf_counter() - t0
z, meta, st = res["z"], res["meta"], res["stats"]


# ======================================================================
# THE SURFACE IS ABSOLUTE ELEVATION: DSM on footprints, DTM elsewhere.
# So z runs 70-200 m in this city, not 0-50 m. Height above ground is
# z - z_dtm, and that is what the bands below are computed from.
# ======================================================================
z_dtm = res["z_dtm"]
mask = res["mask"]

print(f"\n=== summary ({el:.0f}s) ===")
print(f"  grid      : {meta['width']} x {meta['height']} @ {meta['dx']:g} m")
print(f"  z (absolute elevation) : {st['z_min']:,.2f} .. {st['z_max']:,.2f} m"
      f"   median {st['z_median']:,.2f}")
print(f"  coverage  : {st['coverage']:.1%} of the grid "
      f"({st['cells_valid']:,} cells)")
print(f"  tiles used: {st['n_dsm_tiles_used']} DSM, "
      f"{st['n_dtm_tiles_used']} DTM")
print(f"  clipped   : {st['n_clipped']:,} cells outside the abg range")

# ---- stencil verification: the two branches must meet the mask -------------
if mask is not None:
    n_in = int(mask.sum())
    print(f"\n  footprint cells: {n_in:,} ({mask.mean():.2%} of grid)")
    if st.get("roof_abg_median") is not None:
        print(f"  roof height above ground: median "
              f"{st['roof_abg_median']:,.2f} m   (median elevation "
              f"{st['roof_z_median']:,.2f} m)")

    out = (~mask) & np.isfinite(z) & np.isfinite(z_dtm)
    if out.any():
        d_out = np.abs(z[out] - z_dtm[out])
        ok = float(d_out.max()) < 1e-3
        print(f"  outside footprint: max |z - z_dtm| = {float(d_out.max()):.4f} m"
              f"   {'OK (DTM written)' if ok else 'CHECK e_check'}")

    ins = mask & np.isfinite(z) & np.isfinite(z_dtm)
    if ins.any():
        d_in = z[ins] - z_dtm[ins]
        print(f"  inside  footprint: z - z_dtm = {d_in.min():.2f} .. "
              f"{d_in.max():.2f} m   median {np.median(d_in):.2f}")
        flat = int((np.abs(d_in) < 1e-3).sum())
        print(f"  footprint cells with no height above DTM: {flat:,} "
              f"({flat/ins.sum():.1%})  <- clipped, or no DSM there")

# ---- height-above-ground bands, from z - z_dtm, not from z ----------------
if mask is not None:
    sel = mask & np.isfinite(z) & np.isfinite(z_dtm)
    abg_roof = (z[sel] - z_dtm[sel])
    if abg_roof.size:
        edges = [0, 2, 4, 6, 10, 15, 20, 30, 50, 1e9]
        hist, _ = np.histogram(abg_roof, bins=edges)
        print("\n  roof height-above-ground bands (m):")
        for lo, hi, n in zip(edges[:-1], edges[1:], hist):
            lbl = f"{lo:g}-{hi:g}" if hi < 1e8 else f"{lo:g}+"
            print(f"    {lbl:>10} : {n:>9,} ({n/abg_roof.size:6.1%})")

# ---- demo of the other stencil modes, on the same inputs ------------------
print("\n=== stencil modes, for comparison ===")
for mode in ("footprints", "mask"):
    r2 = DB.build_built_dem(dsm_paths, dtm_files, target, BBOX, gsd=GSD,
                            out_path=None,
                            params={**PARAMS, "footprints": str(FOOTPRINTS),
                                    "stencil": mode, "verbose": False})
    v2 = r2["z"][np.isfinite(r2["z"])]
    print(f"  stencil={mode:<11} z {v2.min():8.2f} .. {v2.max():8.2f} m   "
          f"valid {v2.size:,}")

# ---- hand-off to dem_shading ---------------------------------------------
print("\n=== dem_shading hand-off ===")
Z2, meta2 = DS.load_grid(str(OUT_TIF), verbose=True)
print(f"  shape matches : {Z2.shape == z.shape}")
print(f"  meta keys     : {sorted(meta2)}")
nd = meta2.get("nodata", -9999.0)
print(f"  nodata cells  : {int((Z2 == nd).sum()) if np.isfinite(nd) else 0:,}")

mult, horiz, svf, shadow = SA.bake_shading(
    Z2, cell=meta2["dx"], azimuths=18, sun_az=315.0, sun_alt=35.0,
    z_factor=1.0, ao_smooth=2, shadow_soft=0.6, verbose=True,
)
print(f"  bake_shading -> mult {mult.min():.3f}..{mult.max():.3f}")

np.savez_compressed(
    OUT_NPZ, z=res["z"], z_dsm=res["z_dsm"], z_dtm=z_dtm,
    mask=mask if mask is not None else np.zeros(0, bool),
    bbox=np.asarray(meta["bbox"]),
    width=meta["width"], height=meta["height"], dx=meta["dx"], dy=meta["dy"],
    mult=mult.astype(np.float32), svf=svf.astype(np.float32),
    shadow=shadow.astype(np.float32),
)
print(f"\nwrote {OUT_TIF}\nwrote {OUT_NPZ}")
