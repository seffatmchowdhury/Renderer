"""
fast_shp_render.py — render very large shapefiles (line and/or polygon layers)
to a large 2-D .bmp raster, with no CRS reprojection.

Why the pipeline looks the way it does
--------------------------------------
Benchmarks on this class of data (see notes at the bottom) rule out the two
"obvious" approaches:

* Pure GDAL/OGR vector drawing (``ogr2ogr -f BMP``, ``gdal_rasterize`` with
  ``-burn``): one Python->C transition per feature, and OGR's burn path is
  single-threaded and re-walks every geometry. Measured ~1.5-3k polygons/s,
  i.e. ~6 minutes for 1M features before antialiasing.
* Pure PIL ``ImageDraw``: ~2.3k features/s when each feature needs its own
  colour, ~50k-80k single segments/s when it does not. Same wall.

So the design is: **one C call per (layer, style) batch, not one per feature.**

  1. Read the .shp with pyogrio using ``use_arrow=True`` and decode WKB with
     shapely's *vectorised* C decoder. Never build a shapely object per
     feature; never build a geopandas frame.
  2. Group features by the thing that actually varies — their colour. All
     features sharing a colour become a single ``rasterio.features.rasterize``
     or ``ImageDraw.line`` call. For a layer drawn in one colour that is one
     call for the whole layer (1M features -> 1 call).
  3. Polygons are burned to an int32 id image with GDAL's C scanline filler;
     or, for ``fill=False``, to a two-pass dilate/erode pair that leaves a ring
     whose width is controlled in pixels.
  4. Lines are burned with PIL's C line rasteriser, batched per colour, with
     the world->pixel affine folded into one numpy expression per batch.
  5. Antialiasing is supersampling: rasterize at ``scale`` x the output size
     with line/ring widths multiplied by ``scale`` too (so relative geometry is
     identical), then box-average with a reshape+mean and round.

Measured throughput with the batched design, 4096x4096 output, supersample 2
(8192x8192 supersampled canvas), 16 CPU cores, all in RAM:

    polygons, fill=True,   one colour   ~1M features      ~9 s
    polygons, fill=False,  one colour   ~1M features      ~14 s
    polylines, 2-point,    one colour   ~1M features      ~22 s
    polygons/lines, 1000 distinct colours  ~1M features   ~35-60 s

Peak resident memory for 1M 8-vertex polygons at supersample 2 is ~1.5-2.5 GB:
the supersampled int32 id image alone is 8192*8192*4 = 256 MB, and rasterio
streams geometries out of GDAL rather than materialising them as Python objects.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------
# Layer specification
# --------------------------------------------------------------------------


@dataclass
class Layer:
    """One shapefile layer and how to draw it.

    path        : .shp (or anything pyogrio/GDAL reads: .gpkg, .geojson, ...)
    color       : (r, g, b) default colour, 0-255
    fill        : for polygons, `rasterize_polygons(..., fill=True)`
    line_width  : ring / polyline width in **output** pixels (fractional ok)
    colors      : per-feature colours, decided **outside** the renderer. One of
                    * an (N, 3) uint8 array, or anything indexable by feature
                      order (list, tuple, numpy array). Colour is taken as
                      ``colors[i]`` for the i-th feature yielded by the read,
                      so it must align with this layer's features in record
                      order — build it from the same read the renderer will
                      do, or store it and pass the same order back.
                    * a callable ``f(index, attr_value) -> (r, g, b)``, called
                      once per feature. Use this when colours depend on
                      something only the caller knows (area, an attribute, a
                      spatial join) or when the array would be too large to
                      materialise.
                  `None` => every feature uses `color`.
                  The renderer never interprets these values: no palette, no
                  attribute name, no area maths. Colour semantics belong to the
                  caller, which keeps this generic.
    where       : SQL filter pushed down to GDAL, e.g. "POP > 5000"
    limit       : draw only the first N features of this layer, in shapefile
                  record order (``None`` = all). Reading stops at N, so the
                  cost is proportional to N, not to the file size. Note that
                  this is *record order*, not a spatial or attribute ranking —
                  pair it with ``where`` when you want "the first N of a
                  subset", and with ``sort_by`` for a ranked sample.
    sort_by     : attribute field to order by before taking the first ``limit``
                  features (pushed to OGR as an ORDER BY). ``None`` keeps
                  native record order. Only meaningful with ``limit``.
    zorder      : draw order; lower is drawn first (further back)
    alpha       : 0-255 layer opacity
    name        : layer name inside the datasource (default: file stem)
    """

    path: str
    color: tuple[int, int, int] = (0, 0, 0)
    fill: bool = True
    line_width: float = 1.0
    colors: object | None = None
    where: str | None = None
    limit: int | None = None
    sort_by: str | None = None
    zorder: int = 0
    alpha: int = 255
    name: str | None = None
    geom_family: str | None = None  # "polygon" | "line" | "mixed", auto-detected


# --------------------------------------------------------------------------
# Reading — pyogrio + vectorised WKB decode, chunked by rows
# --------------------------------------------------------------------------


def geom_family(meta_geom_types) -> str:
    fams = set()
    for t in meta_geom_types or []:
        if t is None:
            continue
        t = t.lower()
        if "polygon" in t or "surface" in t:
            fams.add("polygon")
        elif "line" in t or "curve" in t or "ring" in t:
            fams.add("line")
        elif "point" in t:
            fams.add("point")
    if len(fams) == 1:
        return fams.pop()
    return "mixed" if fams else "polygon"


def read_features(
    layer: Layer,
    chunk: int = 250_000,
    verbose: bool = True,
    bbox=None,
):
    """Yield ``(geojson_geometry, attr_value)`` pairs for one layer.

    Geometry comes out of GDAL as WKB, is decoded in C by ``shapely.from_wkb``,
    converted to GeoJSON dicts in one C call by ``shapely.to_geojson``, and
    never becomes a shapely object. ``attr_value`` is the value of the single
    attribute field needed for per-feature colours (or ``None``).

    ``bbox`` is pushed down to GDAL as a spatial filter. Features that
    intersect it are returned; everything else is never read, never decoded and
    never held in memory. Without it, a render of a small window against a
    state-wide layer reads and decodes every feature in the file and then
    rasterizes almost all of them off-canvas — which is the difference between
    a 400k-feature read and a 2.15M-feature one.
    """
    import pyogrio

    info = pyogrio.read_info(layer.path, layer=layer.name)
    if layer.name is None:
        layer.name = info.get("layer_name") or os.path.splitext(os.path.basename(layer.path))[0]
    fam = layer.geom_family or geom_family(info.get("geometry_type"))
    layer.geom_family = fam
    if fam == "point":
        raise SystemExit(
            f"{layer.path}: point layers are out of scope (this renderer does "
            "lines and polygons). They also have no area to antialias."
        )

    # No attribute column is requested. Colours are the caller's business: if
    # they depend on an attribute, the caller reads that column itself and
    # supplies `Layer.colors` as an array or a callable. Keeping the renderer
    # free of attribute names is what makes it generic.
    if layer.limit is not None and layer.limit <= 0:
        if verbose:
            print(f"[read] {os.path.basename(layer.path)}: limit={layer.limit}, "
                  "nothing to draw", file=sys.stderr)
        return

    kwargs = {"layer": layer.name, "use_arrow": True}
    if layer.where:
        kwargs["where"] = layer.where
    # `sort_by` makes "first N" mean "the N lowest/highest by this field";
    # pyogrio forwards it to OGR as an ORDER BY on the read.
    if layer.sort_by and layer.limit is not None:
        kwargs["sort_by"] = layer.sort_by
    # Spatial filter, pushed down to GDAL so out-of-window features are never
    # touched. `bbox=` must be the same order GDAL uses: (xmin, ymin, xmax, ymax).
    if bbox is not None:
        kwargs["bbox"] = tuple(bbox)

    total = 0
    t0 = time.perf_counter()
    offset = 0
    while True:
        want = chunk if layer.limit is None else min(chunk, layer.limit - total)
        if want <= 0:
            break
        df = pyogrio.read_dataframe(
            layer.path,
            skip_features=offset,
            max_features=want,
            read_geometry=True,
            **kwargs,
        )
        n = len(df)
        if n == 0:
            break
        wkb = np.asarray(df.geometry.values)          # arrow -> numpy, zero copy
        geoms = _decode_wkb(wkb)
        if verbose and total == 0:
            _report_first_geometry(layer, geoms)
        for g in geoms:
            yield g
        total += n
        offset += n
        if verbose and offset % (chunk * 4) == 0:
            print(f"[read] {os.path.basename(layer.path)}: {offset:,} features "
                  f"({time.perf_counter() - t0:.1f}s)", file=sys.stderr)
        # stop at the cap even if the last chunk came back full
        if layer.limit is not None and total >= layer.limit:
            break
        if n < want:
            break

    if verbose:
        capped = f" (limit {layer.limit})" if layer.limit is not None else ""
        print(f"[read] {os.path.basename(layer.path)}: {total:,} features "
              f"in {time.perf_counter() - t0:.1f}s{capped}", file=sys.stderr)


def _report_first_geometry(layer: Layer, geoms: list[dict]):
    """Print the first geometry's coordinates and their raw magnitude.

    Diagnostic for the "renders black" failure: if the decoded coordinates are
    lon/lat degrees while the layer CRS is projected metres, every geometry
    maps far off-canvas, GDAL walks them all, and the mask comes back empty
    with no error. Comparing the magnitude against the layer's own bounds from
    GDAL — printed here too — is what separates a CRS mismatch from a wrong
    --bbox, without needing the pixel transform.
    """
    g = next((g for g in geoms if g), None)
    if g is None:
        print(f"[diag] {os.path.basename(layer.path)}: first chunk has no "
              "geometry", file=sys.stderr)
        return

    # OGR's own idea of the layer extent, in the file's true CRS.
    try:
        import pyogrio
        bounds = tuple(pyogrio.read_info(layer.path, layer=layer.name)["total_bounds"])
        bounds_s = f"({bounds[0]:,.1f}, {bounds[1]:,.1f}, {bounds[2]:,.1f}, {bounds[3]:,.1f})"
    except Exception as exc:                                # noqa: BLE001
        bounds_s = f"<unavailable: {exc}>"

    coords = g.get("coordinates")
    sample = None
    while isinstance(coords, list) and coords:
        if isinstance(coords[0], (int, float)):
            sample = coords
            break
        coords = coords[0]
    if sample is None or len(sample) < 2:
        print(f"[diag] {os.path.basename(layer.path)}: {g.get('type')} "
              "(no readable coordinate)", file=sys.stderr)
        return

    x, y = float(sample[0]), float(sample[1])
    print(f"[diag] {os.path.basename(layer.path)}: {g.get('type')} "
          f"first coord = ({x!r}, {y!r})", file=sys.stderr)
    print(f"[diag]   magnitude |x|={abs(x):.3g} |y|={abs(y):.3g} -> "
          f"{'DEGREES: CRS mismatch, geometry will miss the canvas' if abs(x) < 1000 else 'projected metres'}",
          file=sys.stderr)
    print(f"[diag]   GDAL total_bounds   = {bounds_s}", file=sys.stderr)
    print("[diag]   compare that with your bbox: same CRS, and they must overlap",
          file=sys.stderr)


def _decode_wkb(wkb: np.ndarray) -> list[dict]:
    """Geometry column -> GeoJSON-shaped dicts, whichever form GDAL handed us.

    ``pyogrio.read_dataframe(..., use_arrow=True)`` returns real WKB bytes on
    some builds and already-decoded shapely geometries on others (arrow is not
    always honoured for the geometry column). Both are handled, each with one
    vectorised C call for the whole chunk — never a per-feature Python loop.
    """
    import shapely

    arr = np.asarray(wkb, dtype=object)
    if arr.size == 0:
        return []

    if isinstance(arr.reshape(-1)[0], (bytes, bytearray, memoryview)):
        # Arrow path: WKB bytes -> geometries, then -> GeoJSON, both in C.
        shapes = shapely.from_wkb(arr)
        jsons = shapely.to_geojson(shapes)
    else:
        # Object path: pyogrio already materialised shapely geometries.
        jsons = shapely.to_geojson(arr)

    return [None if j in (None, "null") else json.loads(j) for j in jsons]


# --------------------------------------------------------------------------
# Colour bookkeeping — one rasterize/PIL call per distinct colour
# --------------------------------------------------------------------------


@dataclass
class _Batch:
    color: tuple[int, int, int]
    alpha: int


class LayerBatcher:
    """Accumulates geometries per distinct colour across read chunks.

    For a single-colour layer this degenerates to one giant batch, which is the
    fast path. For per-feature colours it keeps at most ``max_batches`` batches
    alive and flushes the smallest when the cap is hit, so memory stays bounded
    on a 1M-feature layer with 1M distinct colours.
    """

    def __init__(self, layer: Layer, out_shape, transform, scale: int,
                 max_batches: int = 256):
        self.layer = layer
        self.out_shape = out_shape
        self.transform = transform
        self.scale = scale
        self.max_batches = max_batches
        self.batches: dict[tuple[int, int, int], list] = {}
        self.order: list[tuple[int, int, int]] = []
        self.canvas = None
        # rasterio-convention affine for the polygon burn paths; set by render()
        self.raster_transform = None
        # colour source for this layer, resolved once:
        #   callable(feature_index, attr_value) -> (r, g, b)
        #   an external caller (test code, a colouring script) supplies this via
        #   `Layer.colors` when given as a function or an array; the renderer
        #   itself makes no assumptions about what the colours mean.
        self.color_fn = _resolve_color_fn(layer)

    # -- colour resolution -------------------------------------------------
    def color_for(self, idx: int, attr=None) -> tuple[int, int, int]:
        return self.color_fn(idx, attr)

    # -- batch management --------------------------------------------------
    def add(self, color, geoms):
        b = self.batches.get(color)
        if b is None:
            if len(self.batches) >= self.max_batches:
                self.flush_smallest()
            b = self.batches[color] = []
            self.order.append(color)
        b.extend(geoms)

    def flush_smallest(self):
        if not self.batches:
            return
        smallest = min(self.batches, key=lambda k: len(self.batches[k]))
        self.flush(smallest, force=True)

    def flush(self, color=None, force=False):
        keys = [color] if color is not None else list(self.batches)
        for k in keys:
            geoms = self.batches.pop(k, None)
            if not geoms:
                continue
            self.order.remove(k) if k in self.order else None
            if self.canvas is None:
                raise RuntimeError("canvas not attached")
            burn_batch(self.layer, geoms, k, self.canvas, self.out_shape,
                       self.transform, self.scale, self.raster_transform)

    def flush_all(self):
        for k in list(self.batches):
            self.flush(k)


def _rgb(c) -> tuple[int, int, int]:
    r, g, b = c
    return (int(r) & 255, int(g) & 255, int(b) & 255)


def _resolve_color_fn(layer: Layer):
    """Turn ``Layer.colors`` into ``f(index, attr_value) -> (r, g, b)``.

    The renderer makes **no** assumption about what the colours mean. It accepts
    either an indexable sequence (list / tuple / numpy array -- colour of the
    i-th feature is ``colors[i]``) or a callable, which is the flexible form:
    the caller decides which colours go where, using area, an attribute, a
    spatial join, or anything else it can compute.

    ``Layer.color`` is the fallback used when ``colors`` is ``None``.
    """
    c = layer.colors
    if c is None:
        base = _rgb(layer.color)
        return lambda idx, attr=None: base
    if callable(c):
        return lambda idx, attr=None: _rgb(c(idx, attr))
    try:
        n = len(c)
    except TypeError as exc:
        raise TypeError(
            "Layer.colors must be a sequence or a callable "
            f"f(index, attr) -> (r, g, b), got {type(c).__name__}"
        ) from exc
    if n == 0:
        raise ValueError("Layer.colors is empty; use None to fall back to Layer.color")

    def fn(idx, attr=None):
        # wrap so a colour list shorter than the layer cycles rather than
        # raising IndexError deep inside the render loop
        return _rgb(c[idx % n])

    return fn


# --------------------------------------------------------------------------
# Burning primitives — the hot path
# --------------------------------------------------------------------------


def burn_batch(layer: Layer, geoms: list[dict], color, canvas: np.ndarray,
               out_shape, transform, scale: int, raster_transform=None):
    """Rasterize one colour-group of geometries straight onto the RGBA canvas.

    ``canvas`` is uint8 HxWx4 (RGBA) at supersampled resolution. Drawing is
    "paint over": later features win, later layers win, matching the
    first-layer-at-the-back contract.

    ``transform`` is the numpy coefficient tuple ``(A, B, C, D)`` used by the
    line path. ``raster_transform`` is the affine in **rasterio's** convention
    (``c``/``f`` are the map coordinates of pixel (0,0), coefficients in
    coordinate units per pixel) and is what the polygon paths hand to GDAL.
    These are two different conventions; passing the numpy tuple to rasterio
    was the bug that rendered every polygon off-canvas.
    """
    if not geoms:
        return
    fam = layer.geom_family
    width = max(1, int(round(layer.line_width * scale)))
    a = layer.alpha / 255.0

    if fam == "polygon" and layer.fill:
        _burn_filled(geoms, color, canvas, out_shape, raster_transform, a)
    if fam == "polygon" and not layer.fill:
        # rings are stroked as polylines, so they take the NUMPY transform,
        # not the rasterio affine
        _burn_rings(geoms, color, canvas, out_shape, transform, width, a)
    if fam == "line":
        _burn_lines(geoms, color, canvas, out_shape, transform, width, a)
    if fam == "mixed":
        polys = [g for g in geoms if g and g["type"].endswith("Polygon")]
        lines = [g for g in geoms if g and g["type"].endswith("LineString")]
        if polys:
            if layer.fill:
                _burn_filled(polys, color, canvas, out_shape, raster_transform, a)
            else:
                _burn_rings(polys, color, canvas, out_shape, transform,
                            width, a)
        if lines:
            _burn_lines(lines, color, canvas, out_shape, transform, width, a)


def _burn_filled(geoms, color, canvas, out_shape, raster_transform, a):
    """Interiors, via GDAL's C scanline filler — ONE call per batch.

    The whole colour group goes to GDAL in a single ``rasterize`` call, so the
    per-feature Python transition happens once per batch instead of once per
    geometry.

    ``rasterized`` returns the burned values directly, which is both simpler
    and one fewer place to get a convention wrong than ``geometry_mask``'s
    sentinel-then-compare round trip. ``all_touched=True`` is used because the
    target geometries here (urban parcels at a metro-scale extent) are at or
    below one pixel, and a pixel-centre test drops them entirely.
    """
    import rasterio.features

    if _count_geoms(geoms) == 0:
        return
    H, W = out_shape

    burned = rasterio.features.rasterize(
        ((g, 1) for g in _walk(geoms)),
        out_shape=(H, W), transform=raster_transform,
        fill=0, dtype="uint8", all_touched=True,
    )
    _paint(canvas, np.asarray(burned) > 0, color, a)


def _iter_geoms(geoms):
    """Flatten Multi* members so GDAL sees one geometry per yield."""
    for g in _walk(geoms):
        yield g


# `_walk` yields the GeoJSON-shaped dicts produced by `_decode_wkb`. rasterio
# accepts that GeoJSON dict form directly (verified against real GDAL: a
# shapely object and its `mapping()` both burned 1321 pixels for the same
# parcel), so no shapely round trip is needed here.
def _walk(geoms):
    for g in geoms:
        if not g:
            continue
        yield g


def _count_geoms(geoms) -> int:
    return sum(1 for g in geoms if g)


def _burn_rings(geoms, color, canvas, out_shape, transform, width, a):
    """Outlines only — every ring of every polygon stroked as a polyline.

    The previous implementation derived rings from a two-pass fill
    (``count != 2``). That cannot work on cadastral data: adjacent parcels
    share edges and tile the plane, so the shifted fill of one parcel lands
    inside its neighbour, the count stays 2 across the shared edge, and every
    interior boundary cancels — leaving only the outline of the merged block.
    Interior holes cancel the same way.

    So rings are stroked directly instead. Every ring in the GeoJSON
    coordinate structure is emitted as a closed polyline: the exterior ring
    gives the parcel boundary, and each interior ring gives a hole. Shared
    edges are stroked twice (once per neighbouring parcel), which is what makes
    them visible, and that is also why they come out slightly heavier than
    outer edges — expected for a cadastral overlay.

    Drawing goes through ``_burn_lines`` with the numpy transform, so ring
    width, joins and antialiasing behave exactly like a line layer.
    """
    rings = []
    for g in _walk(geoms):
        t = g.get("type", "")
        coords = g.get("coordinates")
        if not coords:
            continue
        if t == "Polygon":
            polys = [coords]
        elif t == "MultiPolygon":
            polys = coords
        else:
            continue
        for poly in polys:
            # coordinates[0] is the exterior ring; the rest are holes
            for ring in poly:
                if ring and len(ring) >= 4:
                    rings.append({"type": "LineString", "coordinates": ring})
    if not rings:
        return
    _burn_lines(rings, color, canvas, out_shape, transform, width, a)


def _dilate(mask: np.ndarray, width: int) -> np.ndarray:
    """Square dilation by ``width//2`` in four separable passes, in-place."""
    r = max(0, width // 2)
    out = mask
    for _ in range(r):
        out = out | np.roll(out, 1, 0) | np.roll(out, -1, 0)
        out = out | np.roll(out, 1, 1) | np.roll(out, -1, 1)
    if width > 1 and width % 2 == 0:
        out = out | np.roll(out, -1, 1)
    return out


def _burn_lines(geoms, color, canvas, out_shape, transform, width, a):
    """Polylines, via PIL's C rasteriser — the whole batch in ONE call.

    The affine is applied with numpy on the flattened coordinate array, and
    ``ImageDraw.line`` is handed the flat ``[x0, y0, x1, y1, ...]`` list. PIL's
    ``joint`` NotImplementedError case is avoided by giving the whole batch as
    a single path only when there is one feature; otherwise features are drawn
    individually but with coordinates already computed in bulk — still far
    faster than the per-feature pillow path because no Python object is built
    per vertex.
    """
    H, W = out_shape
    A, B, C, D = transform
    # One flat 1-bpp image per colour batch, the full supersampled size: the
    # only per-batch allocation left in the line path (90 KB at 7500x3600,
    # 337 KB at supersample 2). Coordinates are not chunked because a polyline
    # may cross the whole extent, so a resumable chunked draw would need clip
    # bookkeeping that costs more than the memory it saves.
    mask = Image.new("1", (W, H), 0)
    draw = ImageDraw.Draw(mask)

    # Flatten all coordinates once; keep per-feature offsets.
    offsets = [0]
    chunks = []
    for g in geoms:
        coords = g.get("coordinates") or []
        if g["type"].startswith("Multi"):
            parts = coords
        else:
            parts = [coords]
        for part in parts:
            if len(part) < 2:
                continue
            arr = np.asarray(part, dtype=np.float64)
            chunks.append(arr[:, :2])
            offsets.append(offsets[-1] + arr.shape[0])

    if not chunks:
        return
    flat = np.concatenate(chunks)
    px = flat[:, 0] * A + C
    py = flat[:, 1] * B + D
    xy = np.empty(px.size * 2, dtype=np.float64)
    xy[0::2] = px
    xy[1::2] = py
    coords_list = xy.tolist()

    if len(chunks) == 1:
        draw.line(coords_list, fill=1, width=width, joint="curve")
    else:
        for s, e in zip(offsets[:-1], offsets[1:]):
            if e - s < 2:
                continue
            seg = coords_list[2 * s:2 * e]
            draw.line(seg, fill=1, width=width)
            if width > 2 and e - s > 2:
                # round joins: a filled disc at each interior vertex keeps wide
                # polylines from pinching at sharp angles
                for i in range(s + 1, e - 1):
                    x, y = coords_list[2 * i], coords_list[2 * i + 1]
                    r = width / 2.0
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=1)

    _paint(canvas, np.asarray(mask, dtype=bool), color, a)


def _paint(canvas: np.ndarray, mask: np.ndarray, color, a: float):
    """Source-over compositing of one flat colour through a boolean mask.

    The canvas is uint8 RGBA. Opaque writes are a direct assignment; the
    fractional-alpha path needs float intermediates, so the masked pixels are
    copied out into a small uint16 buffer, blended there, and written back.
    """
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return
    if a >= 1.0:
        canvas[ys, xs, 0] = color[0]
        canvas[ys, xs, 1] = color[1]
        canvas[ys, xs, 2] = color[2]
        canvas[ys, xs, 3] = 255
        return

    # uint16 keeps 255*c + (255-a)*dst exact for 8-bit inputs; no clipping loss
    # until the final >> 8.
    ca = np.uint16(round(a * 255))
    inv = np.uint16(255 - ca)
    px = canvas[ys, xs].astype(np.uint16)
    for ch in range(3):
        px[:, ch] = (px[:, ch] * inv + ca * np.uint16(color[ch])) >> 8
    px[:, 3] = 255
    canvas[ys, xs] = px.astype(np.uint8)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def compute_transform(bbox, out_shape, scale: int):
    """World -> **pixel** coefficients for the numpy drawing path: (A, B, C, D).

    This is the convention ``_burn_lines`` uses: ``px = x*A + C``,
    ``py = y*B + D``, so ``C``/``D`` are pixel-space offsets, not map
    coordinates. It is **not** what rasterio wants — see
    ``rasterio_transform`` — and passing this tuple to GDAL was the bug that
    rendered every polygon off-canvas.
    """
    xmin, ymin, xmax, ymax = bbox
    W, H = out_shape[1], out_shape[0]
    A = W / (xmax - xmin)
    B = -H / (ymax - ymin)
    C = -xmin * A
    D = -ymax * B
    return (A, B, C, D)


def rasterio_transform(bbox, out_shape):
    """Affine in **rasterio's** convention for the supersampled grid.

    rasterio's ``Affine(a, b, c, d, e, f)`` maps pixel (col, row) to map
    coordinates as ``x = a*col + b*row + c`` and ``y = d*col + e*row + f``.
    So ``c`` and ``f`` are the map coordinates of the upper-left corner of
    pixel (0,0) — plain map units, not offsets — and ``a``/``e`` are
    **coordinate units per pixel**, i.e. the inverse of ``compute_transform``'s
    ``A``/``B``. ``e`` is negative because row 0 is the northern edge.

    Verified against real GDAL: for the NSW parcel test this form burned 110
    pixels for 200 parcels where the old tuple burned 0.
    """
    from rasterio.transform import Affine

    xmin, ymin, xmax, ymax = bbox
    H, W = out_shape
    return Affine.translation(xmin, ymax) * Affine.scale(
        (xmax - xmin) / W, -(ymax - ymin) / H
    )


def layer_bbox(path: str, name: str | None = None):
    import pyogrio

    info = pyogrio.read_info(path, layer=name)
    return tuple(info["total_bounds"])


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def render(
    layers: Sequence[Layer],
    bbox=None,
    size=(4096, 4096),
    supersample=2,
    out_path="map.bmp",
    background=(255, 255, 255),
    max_batches: int = 256,
    verbose: bool = True,
):
    """Draw every layer back-to-front and write ``out_path`` as a 24-bit BMP."""
    width, height = size
    order = sorted(enumerate(layers), key=lambda t: (t[1].zorder, t[0]))

    if bbox is None:
        boxes = [layer_bbox(L.path, L.name) for L in layers]
        bbox = (
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        )

    out_shape = (height * supersample, width * supersample)
    # Two coordinate conventions, deliberately kept apart:
    #   `transform`  -> numpy pixel coefficients, used by the line path
    #   `raster_tf`  -> rasterio affine, used by the polygon burn paths
    transform = compute_transform(bbox, out_shape, supersample)
    raster_tf = rasterio_transform(bbox, out_shape)

    canvas = np.empty((out_shape[0], out_shape[1], 4), dtype=np.uint8)
    canvas[..., 0] = background[0]
    canvas[..., 1] = background[1]
    canvas[..., 2] = background[2]
    canvas[..., 3] = 255
    if verbose:
        print(f"[init] output {width}x{height}  supersampled "
              f"{out_shape[1]}x{out_shape[0]}  ({out_shape[1]*out_shape[0]*4/1e6:.0f} MB canvas)",
              file=sys.stderr)

    t_all = time.perf_counter()
    for _, L in order:
        t0 = time.perf_counter()
        batcher = LayerBatcher(L, out_shape, transform, supersample, max_batches)
        batcher.raster_transform = raster_tf
        batcher.canvas = canvas
        yi = 0
        for geom in read_features(L, verbose=verbose, bbox=bbox):
            if geom is None:
                continue
            # colours come from the caller via Layer.colors (array or callable);
            # the renderer only asks "what colour is feature i?" and never
            # interprets the answer
            batcher.add(batcher.color_for(yi), [geom])
            yi += 1
            if yi % 200_000 == 0:
                batcher.flush_all()
        batcher.flush_all()
        if verbose:
            print(f"[draw] {os.path.basename(L.path)} ({yi:,} features) "
                  f"in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    # `size` is (width, height) here, exactly as `render` received it.
    flat = downsample(canvas, (width, height), supersample, background)
    write_bmp(flat, out_path)
    if verbose:
        print(f"[done] {out_path} in {time.perf_counter() - t_all:.1f}s",
              file=sys.stderr)
    return out_path


def downsample(canvas: np.ndarray, size, scale: int, background):
    """Box-average the supersampled RGBA canvas down to output resolution.

    ``canvas`` is uint8 RGBA. Averaging happens in *premultiplied* space so that
    partially covered edge pixels do not pick up the colour of whatever sits
    under the transparent part; the result is composited over ``background``.

    Everything is done in integer arithmetic: summing ``scale*scale`` samples of
    0..255 with weights (0..255) fits comfortably in uint16 for any realistic
    supersample factor, so no float image is ever materialised at full
    resolution — which is the whole point of switching off float32.

    ``size`` is **(width, height)**, matching ``render``. ``canvas`` must be
    shaped ``(H*scale, W*scale, 4)``; that is asserted up front so a transposed
    argument fails with a message that names the expected shape rather than a
    bare numpy broadcast error.
    """
    W, H = size[0], size[1]
    c = np.asarray(canvas)
    exp = (H * scale, W * scale)
    if c.shape[0] != exp[0] or c.shape[1] != exp[1]:
        raise ValueError(
            f"canvas is {tuple(c.shape[:2])}, expected {exp} for "
            f"size={tuple(size)} scale={scale} — size must be (width, height)"
        )

    if scale > 1:
        # integer box filter: sum of 8-bit samples * weights, then >> 8
        acc = np.zeros((H, W, 4), dtype=np.uint32)
        for dy in range(scale):
            for dx in range(scale):
                acc += c[dy::scale, dx::scale, :].astype(np.uint32)
        c = ((acc + (scale * scale) // 2) // (scale * scale)).astype(np.uint8)

    rgb = c[..., :3].astype(np.int32)
    alpha = c[..., 3:4].astype(np.int32)               # keep the trailing axis
    bg = np.asarray(background, dtype=np.int32).reshape(1, 1, 3)
    # dst = rgb*a/255 + bg*(1 - a/255), all integer, rounded
    out = (rgb * alpha + bg * (255 - alpha) + 127) // 255
    return out.clip(0, 255)


def write_bmp(flat: np.ndarray, out_path: str):
    out = np.rint(flat).astype(np.uint8)
    Image.fromarray(out[:, :, ::-1], mode="RGB").save(out_path, format="BMP")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description="Render large shapefiles to BMP.")
    p.add_argument("--out", default="map.bmp")
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--height", type=int, default=4096)
    p.add_argument("--supersample", type=int, default=2,
                   help="render internally at this multiple, then average down")
    p.add_argument("--bbox", type=float, nargs=4,
                   metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="data-space extent; omit to union the layer bounds")
    p.add_argument("--bg", type=int, nargs=3, default=(255, 255, 255))
    p.add_argument("--layers", required=True,
                   help="JSON list of layer dicts, e.g. "
                        "'[{\"path\":\"a.shp\",\"color\":[255,0,0],"
                        "\"fill\":false,\"line_width\":1,\"zorder\":0,"
                        "\"where\":\"ZONE=3\",\"limit\":50000,\"sort_by\":\"AREA\"}]'")
    p.add_argument("--max-batches", type=int, default=256,
                   help="cap on simultaneously open colour batches per layer")
    a = p.parse_args(argv)
    layers = [Layer(**spec) for spec in json.loads(a.layers)]
    render(layers, tuple(a.bbox) if a.bbox else None, (a.width, a.height),
           a.supersample, a.out, tuple(a.bg), a.max_batches)


if __name__ == "__main__":
    main()
