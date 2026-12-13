"""
dem_build.py — build a built-up DEM (DSM over footprints, DTM elsewhere).

What this makes
---------------
A single height raster over a bbox in a chosen CRS, from lists of source DSM and
DTM tiles, in which the BUILDING FOOTPRINT LAYER ACTS AS A STENCIL:

    inside a footprint  ->  DTM + (DSM - DTM)  = the DSM surface (roofs)
    outside footprints  ->  DTM                 = the ground surface

That is the point of the stencil. Outside a footprint the DSM still carries
trees, parked cars, hedges and LiDAR noise, so taking the DSM everywhere would
put texture on ground that should be smooth. Taking the DTM there keeps the
terrain and drops the off-building noise. The result is a seamless absolute
elevation surface: building tops on the buildings, ground between them.

Because the two branches are "the DSM" and "the DTM", the whole thing is
equivalently "DSM masked to the footprints, DTM elsewhere" -- but computing it as
DTM + abg inside the mask keeps the DSM's own roof heights rather than
re-deriving them.

Elevations are ABSOLUTE, not height-above-ground: expect 70-200 m in this city.
The ``abg`` difference is still what ``clip_below_m`` / ``clip_above_m`` /
``min_height_m`` gate, so those thresholds read in metres of building height
while the written values read in metres of elevation. Use the returned ``z_dtm``
to convert if you need height above ground later.

Modes
-----
``stencil="footprints"``  DSM on footprints, DTM elsewhere  (default)
``stencil="off"``         DSM everywhere -- the DTM + abg surface with no mask,
                          useful for seeing the off-building DSM texture the
                          stencil removes
``stencil="mask"``        abg (height above ground) on footprints, NaN outside,
                          so the footprints are the only valid cells
``stencil="ground"``      DSM only where it sits close to the DTM (terrain),
                          DTM elsewhere -- a clean terrain surface

Multiple footprint layers
-------------------------
``footprints`` accepts ONE path, a LIST of paths, or a list of specs that carry
their own layer name and attribute filter::

    "footprints": r"D:\\SHP\\TORONTO_BF.shp"                 # one layer

    "footprints": [r"D:\\SHP\\TORONTO_BF.shp",
                   r"D:\\SHP\\DURHAM_BF.shp"]                # two layers

    "footprints": [r"D:\\SHP\\TORONTO_BF.shp",
                   ("D:\\SHP\\DURHAM_fgb.gpkg", "buildings"),
                   {"path": r"D:\\SHP\\MISSISSAUGA.shp",
                    "where": "HEIGHT > 2"}]                  # per-layer filter

**The layers do not need a common CRS.** Each is read in its own projection,
transformed into the target CRS with one vectorised transformer per layer, and
OR-ed into a single mask. Layers that overlap do not double-count, and a polygon
split across two source files -- a common seam between adjacent jurisdictions --
still yields contiguous footprints.

``min_roof_cells`` and ``dilate_footprint_cells`` run ONCE on the union, not per
layer: per layer, a roof split across the seam would be dropped as two small
fragments, and a roof that only just met the minimum would be dilated twice
where the two masks meet.

Output contract (matches ``dem_shading``)
----------------------------------------
Writes with ``dem_shading._write_grid``'s conventions and returns metadata with
``bbox / width / height / dx / dy / nodata``, so ``dem_shading.load_grid`` reads
it back unchanged. ``shadow_ao`` takes a plain array plus a cell size, so ``z``
feeds ``bake_shading(z, cell=...)`` directly. The GeoTIFF carries a real CRS,
which the original writer leaves as None.

Resampling
----------
Every source tile is warped onto the target grid with ``rasterio.warp.reproject``
using BILINEAR or AVERAGE. AVERAGE is the honest choice when the target GSD is
coarser than the source (it pools cells rather than sampling them); BILINEAR is
right when it is finer or comparable. ``resampling="auto"`` picks between them.

The DSM and DTM are warped SEPARATELY and combined on the target grid, never
subtracted in source space: tile edges have blending and the two rasters' nodata
masks do not coincide, so a difference computed first and then warped smears the
black edge values across the output.

Every tunable lives in ``DEM_DEFAULTS`` and is overridable through ``params``, so
a batch driver can change behaviour without editing this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Tunables — everything a batch driver might want to change
# --------------------------------------------------------------------------

DEM_DEFAULTS = {
    # --- target grid ------------------------------------------------------
    "gsd": 2.0,                  # target ground sample distance, metres
    "align_grid": True,          # snap the origin to a multiple of the gsd so
                                 # adjacent tiles share a cell lattice

    # --- resampling -------------------------------------------------------
    "resampling": "auto",        # "auto" | "bilinear" | "average" | "nearest"
    "auto_average_ratio": 1.05,  # target/source res above this -> AVERAGE
    "merge": "last",             # "last" | "first" where source tiles overlap

    # --- footprint stencil ------------------------------------------------
    "stencil": "footprints",     # "footprints" | "off" | "mask" | "ground"

    # ONE layer, a LIST of layers, or a list of specs. Each spec may be:
    #   "path.shp"                     -- layer name and where from the params
    #   ("path.gpkg", "layer_name")    -- explicit layer
    #   {"path": ..., "layer": ..., "where": ...}   -- full control
    # Layers in different CRS are each reprojected into the target grid and
    # unioned, so no common CRS needs arranging before the build.
    "footprints": None,

    "footprint_layer": None,     # DEFAULT layer name for specs that omit one
    "footprint_bbox_pad": 0.0,   # metres to grow the footprint query bbox
    "rasterize_all_touched": False,  # False marks a cell built only if its
                                     # centre is inside the footprint; True
                                     # includes any boundary-touching cell
    "dilate_footprint_cells": 0, # grow the UNION mask by N cells, to take in
                                 # eaves and the DSM edge blur at the wall
    "footprint_where": None,     # DEFAULT SQL filter for specs that omit one,
                                 # e.g. "HEIGHT > 2"
    "min_roof_cells": 0,         # drop rasterised footprints smaller than this
                                 # FROM THE UNION; 0 keeps every polygon

    # --- output values ----------------------------------------------------
    "ground_value": 0.0,         # value written where the DTM has no data
                                 # under stencil="footprints"; outside
                                 # footprints the DTM elevation is written
    "dst_nodata": np.nan,        # nodata written into the raster header
    "clip_below_m": -0.5,        # DSM-DTM below this inside a footprint is a
                                 # mismatch artefact, not a building; None keeps
                                 # every value
    "clip_above_m": 400.0,       # above this is a DSM spike; None keeps it
    "ground_tol_m": 2.0,         # stencil="ground": how far the DSM may sit
                                 # above the DTM and still count as terrain.
                                 # Anything higher off-ground outside a
                                 # footprint is a car, hedge or tree and takes
                                 # the DTM instead. 2 m clears street furniture
                                 # and vegetation without eating real terrain.
    "min_height_m": 0.0,         # roof cells with abg below this fall back to
                                 # the DTM surface (a clipped fragment, not a
                                 # building)

    # --- verbosity --------------------------------------------------------
    "verbose": True,
    "print_every_tile": True,    # per-source-tile progress lines
}

DEFAULTS = DEM_DEFAULTS


def merged_params(params=None, **overrides):
    """DEM_DEFAULTS + params + keyword overrides, in that precedence order."""
    p = {**DEM_DEFAULTS, **(params or {}), **overrides}
    return p


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------

def grid_from_bbox(bbox, gsd, align=True):
    """Target grid geometry for a bbox and a GSD.

    ``bbox`` is (xmin, ymin, xmax, ymax) in the TARGET CRS, the convention
    ``dem_shading`` uses.

    ``align`` snaps the extent to a multiple of the GSD measured FROM THE BBOX'S
    OWN ORIGIN, not from zero. The earlier version rounded to a multiple of the
    GSD in absolute coordinates, which silently changed the extent whenever the
    bbox origin was not itself such a multiple: tile 17's x bounds are -33989 and
    -26989, so floor/ceil pushed them to -33990 and -26988 and a 7000.0 m span
    became 7002 m, i.e. 3501 columns instead of 3500. The y bounds happened to be
    even, so only x was affected -- on a bbox odd in both axes it would have been
    3501x3501.

    Anchoring to the bbox origin keeps an exact span (so a 7000 m tile is exactly
    3500 cells at 2 m) while still putting every tile built from the same bbox
    table on a common lattice, which is what the alignment was for. A span that
    is not an exact multiple of the GSD grows outward by less than one cell, and
    the growth is reported in ``meta["pad"]``.
    """
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"bbox has no area: {bbox}")
    if gsd <= 0:
        raise ValueError("gsd must be positive")

    pad_x = pad_y = 0.0
    if align:
        # snap relative to this bbox's own origin: (xmin - xmin) is 0 by
        # construction, so xmin never moves and the span is what the caller gave
        x0, y0 = xmin, ymin
        span_x, span_y = xmax - x0, ymax - y0
        snapped_x = np.ceil(span_x / gsd - 1e-9) * gsd
        snapped_y = np.ceil(span_y / gsd - 1e-9) * gsd
        pad_x = float(snapped_x - span_x)
        pad_y = float(snapped_y - span_y)
        xmax = x0 + snapped_x
        ymax = y0 + snapped_y

    width = int(round((xmax - xmin) / gsd))
    height = int(round((ymax - ymin) / gsd))
    if width < 1 or height < 1:
        raise ValueError("bbox smaller than one cell at this gsd")
    return {"bbox": (xmin, ymin, xmax, ymax),
            "width": width, "height": height,
            "dx": gsd, "dy": gsd,
            "pad": (pad_x, pad_y)}


def transform_for(meta):
    from rasterio.transform import Affine
    xmin, ymin, xmax, ymax = meta["bbox"]
    return Affine.translation(xmin, ymax) * Affine.scale(
        (xmax - xmin) / meta["width"], -(ymax - ymin) / meta["height"])


# --------------------------------------------------------------------------
# Source discovery and warping
# --------------------------------------------------------------------------

def _as_paths(sources):
    """Files, directories of tiles, or a single VRT, into a flat file list."""
    out = []
    for p in sources:
        p = Path(p)
        if p.is_dir():
            out.extend(sorted(p.glob("*.tif")))
            out.extend(sorted(p.glob("*.tiff")))
        elif p.suffix.lower() in (".vrt", ".tif", ".tiff", ".img", ".asc",
                                  ".nc"):
            out.append(p)
        else:
            raise ValueError(f"not a raster I recognise: {p}")
    if not out:
        raise ValueError("no source rasters found")
    return out


def _pick_resampling(mode, src_res, gsd, ratio=1.05):
    if mode != "auto":
        return mode
    if src_res is None:
        return "bilinear"
    return "average" if gsd > src_res * ratio else "bilinear"


def warp_to_grid(src_paths, meta, params=None, verbose=None):
    """Warp rasters onto the target grid. Returns (array, n_tiles_used)."""
    import rasterio
    from rasterio.warp import reproject, Resampling

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]
    how_ok = {"bilinear", "average", "nearest", "cubic", "mode", "max", "min"}
    if p["resampling"] not in how_ok and p["resampling"] != "auto":
        raise ValueError(f"unknown resampling {p['resampling']!r}; "
                         f"use 'auto' or one of {sorted(how_ok)}")

    H, W = int(meta["height"]), int(meta["width"])
    dst_transform = transform_for(meta)
    dst = np.full((H, W), np.nan, dtype=np.float64)
    touched = 0
    per_tile = []

    for path in src_paths:
        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"{path.name} has no CRS; cannot place it on "
                                 f"a target grid")
            src_res = abs(float(src.res[0])) if src.res else None
            how = _pick_resampling(p["resampling"], src_res, meta["dx"],
                                   p["auto_average_ratio"])
            buf = np.full((H, W), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1), destination=buf,
                src_transform=src.transform, src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=dst_transform, dst_crs=meta.get("crs"),
                dst_nodata=np.nan,
                resampling=getattr(Resampling, how),
                init_dest_nodata=True,
            )
        good = np.isfinite(buf)
        if not good.any():
            if verbose and p["print_every_tile"]:
                print(f"[dem]   {path.name:<44} no overlap, skipped")
            continue
        touched += 1
        if p["merge"] == "first":
            take = good & ~np.isfinite(dst)
        else:
            take = good
        dst[take] = buf[take]
        per_tile.append({"file": path.name, "resampling": how,
                         "cells": int(good.sum()),
                         "z_min": float(np.nanmin(buf)),
                         "z_max": float(np.nanmax(buf))})
        if verbose and p["print_every_tile"]:
            print(f"[dem]   {path.name:<44} {how:<9} "
                  f"{int(good.sum()):>10,} cells  "
                  f"z {np.nanmin(buf):8.2f}..{np.nanmax(buf):8.2f} m")

    if touched == 0:
        raise ValueError("no source raster overlapped the target bbox -- check "
                         "the CRS of both the sources and the bbox")
    return dst, touched, per_tile


# --------------------------------------------------------------------------
# Footprint stencil
# --------------------------------------------------------------------------

def _as_layer_list(footprints):
    """Normalise the ``footprints`` param to a list of layer specs.

    Accepts a single path, a list of paths, or a list whose entries are paths,
    ``(path, layer)`` pairs, or ``{"path", "layer", "where"}`` dicts. The
    per-spec ``layer`` and ``where`` fall back to the ``footprint_layer`` and
    ``footprint_where`` params, so a list of bare paths still honours the
    global filter.

    Returns a list of ``{"path", "layer", "where"}`` dicts.
    """
    if footprints is None:
        return []
    if isinstance(footprints, (str, Path)):
        return [{"path": footprints, "layer": None, "where": None}]

    out = []
    for spec in footprints:
        if isinstance(spec, (str, Path)):
            out.append({"path": spec, "layer": None, "where": None})
        elif isinstance(spec, dict):
            if "path" not in spec:
                raise ValueError(f"footprint spec has no 'path': {spec!r}")
            out.append({"path": spec["path"], "layer": spec.get("layer"),
                        "where": spec.get("where")})
        elif isinstance(spec, (tuple, list)) and len(spec) == 2:
            out.append({"path": spec[0], "layer": spec[1], "where": None})
        else:
            raise ValueError(
                f"cannot interpret footprint spec {spec!r}; pass a path, a "
                f"(path, layer) pair, or a dict with 'path'/'layer'/'where'")
    return out


def rasterize_footprints(footprints, meta, params=None, verbose=None):
    """Rasterise ONE OR MORE footprint layers onto the target grid, 1 inside a
    polygon.

    Each layer is read in its own CRS, reprojected into the target CRS with one
    vectorised transformer per layer, and OR-ed into a single mask. Layers with
    different projections therefore combine with no common CRS arranged
    beforehand.

    The mask is the UNION of the layers: a cell is built if any layer covers it.
    Overlapping layers do not double-count, and a polygon split across two
    source shapefiles -- a common seam between adjacent jurisdictions -- still
    yields a contiguous footprint.

    ``min_roof_cells`` and ``dilate_footprint_cells`` are applied ONCE to the
    union rather than per layer. Per layer, a seam-split roof would be dropped as
    two undersized fragments and a roof that only just met the minimum would be
    dilated twice where the masks meet.
    """
    import pyogrio
    import pyproj
    from rasterio.features import rasterize
    from pyproj import Transformer

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]

    layers = _as_layer_list(footprints)
    if not layers:
        raise ValueError('stencil needs params["footprints"] set to a layer or '
                         'a list of layers')

    xmin, ymin, xmax, ymax = meta["bbox"]
    pad = float(p["footprint_bbox_pad"])
    xmin -= pad; ymin -= pad; xmax += pad; ymax += pad

    dst_crs = pyproj.CRS.from_user_input(meta["crs"])
    out_shape = (meta["height"], meta["width"])
    transform = transform_for(meta)

    mask = np.zeros(out_shape, dtype=bool)
    seen_any = False
    per_layer = []

    for i, spec in enumerate(layers, start=1):
        path = Path(spec["path"])
        if not path.exists():
            raise ValueError(f"footprint layer {path} does not exist")
        layer_name = spec["layer"] if spec["layer"] is not None \
            else p["footprint_layer"]
        where = spec["where"] if spec["where"] is not None \
            else p["footprint_where"]

        info = pyogrio.read_info(str(path), layer=layer_name)
        src_crs = pyproj.CRS.from_user_input(info["crs"]) if info["crs"] else None
        if src_crs is None:
            raise ValueError(
                f"{path} has no CRS, so it cannot be placed on the grid. "
                f"Assign one (ogr2ogr -a_srs EPSG:xxxx) or drop it from the "
                f"footprint list.")

        # the query bbox must be expressed in THIS layer's CRS
        if src_crs != dst_crs:
            inv = Transformer.from_crs(dst_crs, src_crs, always_xy=True)
            pts = [inv.transform(x, y) for x, y in
                   ((xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax))]
            qbbox = (min(q[0] for q in pts), min(q[1] for q in pts),
                     max(q[0] for q in pts), max(q[1] for q in pts))
        else:
            qbbox = (xmin, ymin, xmax, ymax)

        read = {"bbox": qbbox, "columns": [], "use_arrow": True}
        if where:
            read["where"] = where
        if layer_name:
            read["layer"] = layer_name
        gdf = pyogrio.read_dataframe(str(path), **read)

        n_in = len(gdf)
        if n_in == 0:
            if verbose:
                print(f"[dem] footprints {i}/{len(layers)}: {path.name} -- "
                      f"0 polygons intersect the grid, skipped")
            per_layer.append({"file": path.name, "crs": src_crs.name,
                              "polys": 0, "cells": 0, "cells_new": 0,
                              "status": "outside bbox"})
            continue

        # One transformer for THIS layer, built once. The original version
        # called Transformer.from_crs inside the per-polygon helper, so it was
        # rebuilt 52,073 times on tile 17.
        fwd = None if src_crs == dst_crs else \
            Transformer.from_crs(src_crs, dst_crs, always_xy=True)

        # A ring is transformed as ONE vectorised call per ring, not one call
        # per vertex: 52,073 polygons at ~15-40 vertices each is 1.5-2 million
        # individual pyproj calls, which was the whole reason the footprint
        # stage appeared to hang. pyproj accepts arrays.
        def ring_to_target(r):
            arr = np.asarray(r, dtype=np.float64)
            if arr.size == 0:
                return []
            if fwd is None:
                return arr.tolist()
            xs, ys = fwd.transform(arr[:, 0], arr[:, 1])
            return np.column_stack([xs, ys]).tolist()

        def to_target(geom):
            if geom is None:
                return None
            gj = geom.__geo_interface__
            t, c = gj["type"], gj["coordinates"]
            if t == "Polygon":
                return {"type": "Polygon",
                        "coordinates": [ring_to_target(r) for r in c]}
            if t == "MultiPolygon":
                return {"type": "MultiPolygon",
                        "coordinates": [[ring_to_target(r) for r in poly]
                                        for poly in c]}
            return None

        shapes = []
        for g in gdf.geometry.values:
            tg = to_target(g)
            if tg is not None:
                shapes.append((tg, 1))
        if not shapes:
            if verbose:
                print(f"[dem] footprints {i}/{len(layers)}: {path.name} -- "
                      f"no geometry landed in the target CRS, skipped")
            per_layer.append({"file": path.name, "crs": src_crs.name,
                              "polys": n_in, "cells": 0, "cells_new": 0,
                              "status": "no usable geometry"})
            continue

        layer_mask = rasterize(
            shapes, out_shape=out_shape, transform=transform, fill=0,
            dtype="uint8", all_touched=bool(p["rasterize_all_touched"]),
        ).astype(bool)

        n_this = int(layer_mask.sum())
        n_new = int((layer_mask & ~mask).sum())
        mask |= layer_mask
        seen_any = True

        per_layer.append({"file": path.name, "crs": src_crs.name,
                          "polys": n_in, "cells": n_this, "cells_new": n_new,
                          "status": "ok"})
        if verbose:
            print(f"[dem] footprints {i}/{len(layers)}: {path.name}  "
                  f"({src_crs.name})  {n_in:,} polys -> {n_this:,} cells "
                  f"({n_new:,} new)")

    if not seen_any:
        raise ValueError(
            "no footprint geometry from any layer landed in the target CRS -- "
            "check each layer's CRS and the tile bbox")

    if p["min_roof_cells"]:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n:
            sizes = np.bincount(lab.ravel())
            keep = sizes >= int(p["min_roof_cells"])
            keep[0] = False
            mask = keep[lab]

    n_dil = int(p["dilate_footprint_cells"])
    if n_dil > 0:
        for _ in range(n_dil):
            grown = mask.copy()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    grown |= np.roll(np.roll(mask, dr, axis=0), dc, axis=1)
            mask = grown

    if verbose:
        print(f"[dem] footprint mask: {int(mask.sum()):,} cells "
              f"({mask.mean():.2%} of grid) from {len(layers)} layer(s)"
              + (f", dilated by {n_dil}" if n_dil else ""))

    rasterize_footprints.last_report = per_layer
    return mask


# --------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------

def build_built_dem(dsm_paths, dtm_paths, target_crs, bbox, gsd=None,
                    out_path=None, params=None, verbose=None):
    """Build a built-up DEM on a target grid, footprint-stencilled.

    Returns ``{"z", "meta", "z_dsm", "z_dtm", "mask", "stats", "meta_full"}``.

    ``z``       the output surface, ABSOLUTE elevations: the DSM on footprint
                cells, the DTM everywhere else (default
                ``stencil="footprints"``). ``ground_value`` is only written
                where the DTM itself has no data under a footprint.
    ``z_dsm``   the warped DSM as it landed on the grid, before the stencil
    ``z_dtm``   the warped DTM, absolute elevations
    ``mask``    the rasterised footprint mask actually used
    ``meta``    the dem_shading-compatible subset; ``meta_full`` adds ``crs``,
                the parameter set and the per-tile report
    """
    import pyproj

    p = merged_params(params)
    if verbose is None:
        verbose = p["verbose"]
    if gsd is None:
        gsd = p["gsd"]
    gsd = float(gsd)

    crs = pyproj.CRS.from_user_input(target_crs)
    dsm_list = _as_paths(dsm_paths)
    dtm_list = _as_paths(dtm_paths)

    meta = grid_from_bbox(bbox, gsd, align=p["align_grid"])
    meta["crs"] = crs
    meta["nodata"] = float(p["dst_nodata"]) if np.isfinite(p["dst_nodata"]) \
        else -9999.0

    if verbose:
        print(f"[dem] {len(dsm_list)} DSM source(s), {len(dtm_list)} DTM "
              f"source(s)")
        print(f"[dem] target {crs.name}  gsd {gsd:g} m  stencil="
              f"{p['stencil']!r}")
        pad = meta.get("pad", (0.0, 0.0))
        print(f"[dem] grid {meta['width']} x {meta['height']} "
              f"({meta['width']*meta['height']/1e6:.1f} Mpx)  "
              f"bbox {tuple(round(v, 1) for v in meta['bbox'])}")
        if pad[0] or pad[1]:
            print(f"[dem] extent extended to a whole number of cells: "
                  f"+{pad[0]:g} m in x, +{pad[1]:g} m in y")

    if verbose:
        print("[dem] warping DSM")
    z_dsm, n_dsm, rep_dsm = warp_to_grid(dsm_list, meta, params=p, verbose=verbose)
    if verbose:
        print("[dem] warping DTM")
    z_dtm, n_dtm, rep_dtm = warp_to_grid(dtm_list, meta, params=p, verbose=verbose)

    # combine on the common grid: both nodata masks coincide here
    abg = np.where(np.isfinite(z_dsm) & np.isfinite(z_dtm),
                   z_dsm - z_dtm, np.nan)

    # inside-footprint validity clip: a DSM/DTM mismatch on a footprint edge can
    # give a nonsense negative or huge roof height
    n_clip = 0
    if p["clip_below_m"] is not None:
        bad = np.isfinite(abg) & (abg < float(p["clip_below_m"]))
        n_clip += int(bad.sum())
        abg = np.where(bad, np.nan, abg)
    if p["clip_above_m"] is not None:
        bad = np.isfinite(abg) & (abg > float(p["clip_above_m"]))
        n_clip += int(bad.sum())
        abg = np.where(bad, np.nan, abg)
    if verbose and n_clip:
        print(f"[dem] clipped {n_clip:,} cells outside the height range")

    # ---- stencil ---------------------------------------------------------
    mask = None
    ground_stats = None
    if p["stencil"] != "off":
        mask = rasterize_footprints(p["footprints"], meta, params=p,
                                    verbose=verbose)

    n_inside = int(mask.sum()) if mask is not None else 0
    if p["stencil"] == "footprints":
        # Inside a footprint: the DSM surface, i.e. DTM + (DSM - DTM), which is
        # an absolute elevation like the DTM's. Outside: the DTM itself.
        #
        # An earlier version wrote 0 outside, which discarded the terrain. The
        # concern behind it was that absolute DTM elevations (70-200 m here)
        # would flatten the shading gradients, and that was simply wrong:
        # dem_shading and shadow_ao take gradients WITHIN the surface, and a
        # DTM varying by a few metres shades fine whatever its datum. What the
        # stencil is actually for is keeping DSM texture off the ground --
        # trees, cars, hedges -- and taking the DTM there achieves that while
        # leaving the terrain in place.
        z = np.where(np.isfinite(z_dtm), z_dtm, np.nan).astype(np.float64)

        # Inside a footprint, take the DSM DIRECTLY wherever it exists.
        #
        # Measured on the Mississauga 2025 tile: of 8,684,415 footprint cells,
        # only 1,334,129 had a finite DTM under them, because the DTM is
        # INTERPOLATED terrain under a building and the gap fill declines some
        # of it. The earlier condition required `np.isfinite(z_dtm)` as well as
        # a finite abg, so 7.35 million roof cells -- present and correct in the
        # DSM -- were discarded, and QGIS then reported nodata over 85% of every
        # footprint.
        #
        # `z_dsm` and `z_dtm + abg` are the same number wherever both are
        # valid, because abg is DEFINED as z_dsm - z_dtm. So taking z_dsm here
        # is a strict extension, not a different method: it recovers exactly the
        # cells where the interpolated ground is missing and the measured roof
        # is not. Requiring a DTM under a footprint was requiring a value that
        # was never observed.
        takes_dsm = mask & np.isfinite(z_dsm)
        z[takes_dsm] = z_dsm[takes_dsm]
        if p["min_height_m"] > 0:
            # a roof cell whose abg is below the floor is a clipped fragment;
            # fall back to the ground surface there rather than to the fragment
            low = mask & np.isfinite(abg) & (abg < float(p["min_height_m"]))
            z[low] = z_dtm[low]
    elif p["stencil"] == "mask":
        # footprints only, as abg above ground, everything else invalid
        z = np.where(mask & np.isfinite(abg), abg, np.nan)
    elif p["stencil"] == "ground":
        # A clean TERRAIN surface from the DSM's own vintage, with off-ground
        # clutter removed.
        #
        # stencil="off" gives the raw DSM everywhere, which is NOT terrain: it
        # carries cars, hedges, trees and street furniture, because those are in
        # the DSM and nothing removes them outside a footprint. That is why a
        # surface built that way reads as noisy, and why falling back to a
        # contour-interpolated DEM for the hillshade was necessary.
        #
        # This mode keeps the DSM only where it sits close to the DTM -- genuine
        # ground -- and takes the DTM everywhere else. Inside footprints it is
        # DTM, so roofs stay out of a terrain layer. Cells where the DSM has no
        # value fall to the DTM, which is the safe default.
        #
        # The result shares both provenance and datum with the built surface, so
        # the terrain and built terms of the shading composite come from one
        # LiDAR vintage instead of two.
        tol = float(p["ground_tol_m"])
        if tol <= 0:
            raise ValueError("stencil='ground' needs ground_tol_m > 0; "
                             f"got {tol}")

        z = np.where(np.isfinite(z_dtm), z_dtm, np.nan).astype(np.float64)

        # ground candidates: outside a footprint, DTM present, and either no DSM
        # at all or a DSM within tol of the DTM
        no_dsm = np.isfinite(z_dtm) & (~mask) & ~np.isfinite(abg)
        close = np.isfinite(z_dtm) & (~mask) & np.isfinite(abg) \
            & (np.abs(abg) <= tol)
        takes_dsm = no_dsm | close
        z[takes_dsm] = z_dtm[takes_dsm] + np.where(
            np.isfinite(abg[takes_dsm]), abg[takes_dsm], 0.0)

        n_clutter = int((np.isfinite(z_dtm) & (~mask) & np.isfinite(abg)
                         & (np.abs(abg) > tol)).sum())
        ground_stats = {
            "ground_cells_kept": int(takes_dsm.sum()),
            "ground_cells_clutter_removed": n_clutter,
            "ground_tol_m": tol,
        }

    else:
        # stencil off: DTM + abg everywhere, which is just the DSM
        z = np.where(np.isfinite(z_dtm), z_dtm, np.nan).astype(np.float64)
        both = np.isfinite(abg)
        z[both] = z_dtm[both] + abg[both]

    finite = np.isfinite(z)
    inside_finite = int((mask & finite).sum()) if mask is not None else 0
    if not finite.any():
        raise ValueError("no valid cells -- check that the DSM, DTM and "
                         "footprints all overlap the target bbox")

    v = z[finite]
    stats = {
        "stencil": p["stencil"],
        "cells_total": int(z.size),
        "cells_valid": int(finite.sum()),
        "cells_footprint": n_inside,
        "cells_roof_valid": inside_finite,
        "footprint_cover": (n_inside / z.size) if mask is not None else None,
        "coverage": float(finite.mean()),
        "z_min": float(v.min()), "z_max": float(v.max()),
        "z_mean": float(v.mean()), "z_median": float(np.median(v)),
        "roof_z_median": (float(np.median(z[mask & finite]))
                          if inside_finite else None),
        "roof_abg_median": (float(np.median(abg[mask & np.isfinite(abg)]))
                            if (mask is not None
                                and (mask & np.isfinite(abg)).any()) else None),
        "n_dsm_tiles_used": int(n_dsm), "n_dtm_tiles_used": int(n_dtm),
        "n_clipped": int(n_clip),
        "gsd": gsd, "crs": crs.to_string(),
    }
    if ground_stats is not None:
        stats.update(ground_stats)

    # per-layer footprint report, so a batch log records which layers
    # contributed and how much of the mask each one added
    layers_p = _as_layer_list(p["footprints"])
    if mask is not None:
        stats["n_footprint_layers"] = len(layers_p)
        stats["footprint_layers"] = getattr(rasterize_footprints,
                                            "last_report", None)

    # NODATA IS NaN, not -9999. -9999 is FINITE, so it survives an isfinite()
    # test, and every consumer that used one was writing it back into a sweep
    # as a 10 km pit -- that is where the north-west shadow artefact on the
    # Toronto tiles came from. NaN fails isfinite() everywhere, so a guard is
    # no longer something to remember. The tif's nodata tag is set to NaN too,
    # so QGIS and rasterio both mask it without being told.
    meta_out = {"bbox": meta["bbox"], "width": meta["width"],
                "height": meta["height"], "dx": meta["dx"], "dy": meta["dy"],
                "nodata": float("nan")}
    meta_full = {**meta_out, "crs": crs.to_string(), "params": dict(p),
                 "stats": stats, "tiles_dsm": rep_dsm, "tiles_dtm": rep_dtm}

    z_out = z.astype(np.float32)
    if out_path is not None:
        write_grid(z_out, out_path, meta_out, crs=crs)
        if verbose:
            print(f"[dem] wrote {out_path}")

    if verbose:
        print(f"[dem] z {stats['z_min']:,.2f} .. {stats['z_max']:,.2f} m  "
              f"median {stats['z_median']:,.2f}")
        if stats["footprint_cover"] is not None:
            if inside_finite:
                print(f"[dem] footprint cells {n_inside:,} "
                      f"({stats['footprint_cover']:.2%}), roof median "
                      f"{stats['roof_z_median']:,.2f} m elevation, "
                      f"{stats['roof_abg_median']:,.2f} m above ground")
            else:
                print(f"[dem] footprint cells {n_inside:,}, none with a valid "
                      f"DSM-DTM")

    return {"z": z_out, "meta": meta_out, "meta_full": meta_full,
            "z_dsm": z_dsm.astype(np.float32),
            "z_dtm": z_dtm.astype(np.float32),
            "mask": mask, "stats": stats}


# --------------------------------------------------------------------------
# Writing / reading — dem_shading-compatible
# --------------------------------------------------------------------------

def write_grid(Z, out_path, meta, crs=None):
    """Write as GeoTIFF, or .npy + JSON sidecar.

    Mirrors ``dem_shading._write_grid`` so ``dem_shading.load_grid`` reads it
    unchanged. The GeoTIFF sets a CRS, which the original leaves as None; that is
    the one deliberate difference and it is what makes the file open correctly in
    QGIS.
    """
    out_path = Path(out_path)
    if out_path.suffix.lower() in (".tif", ".tiff"):
        try:
            import rasterio
            with rasterio.open(out_path, "w", driver="GTiff",
                               height=Z.shape[0], width=Z.shape[1], count=1,
                               dtype="float32", crs=crs,
                               transform=transform_for(meta),
                               nodata=meta["nodata"],
                               compress="deflate") as dst:
                dst.write(np.where(np.isfinite(Z), Z, meta["nodata"])
                          .astype(np.float32), 1)
            return
        except ImportError:
            pass
    np.save(out_path.with_suffix(".npy"), Z)
    sidecar = {**meta, "bbox": list(meta["bbox"])}
    if crs is not None:
        sidecar["crs"] = crs.to_string() if hasattr(crs, "to_string") else crs
    out_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))


def load_built_dem(path, verbose=True):
    """Load a raster written here, or by dem_shading, with its metadata."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(path) as src:
            Z = src.read(1)
            b = src.bounds
            nd = src.nodata
            meta = {"bbox": (b.left, b.bottom, b.right, b.top),
                    "width": src.width, "height": src.height,
                    "dx": abs(float(src.res[0])), "dy": abs(float(src.res[1])),
                    "nodata": float(nd) if nd is not None else -9999.0}
    else:
        Z = np.load(path.with_suffix(".npy"))
        meta = json.loads(path.with_suffix(".json").read_text())
        meta["bbox"] = tuple(meta["bbox"])
    if np.isfinite(meta["nodata"]):
        Z = np.where(Z == meta["nodata"], np.nan, Z)
    if verbose:
        print(f"[dem] loaded {path.name}: {Z.shape[1]}x{Z.shape[0]} "
              f"bbox={tuple(round(v) for v in meta['bbox'])} "
              f"res={meta['dx']:g}x{meta['dy']:g} m")
    return Z, meta
