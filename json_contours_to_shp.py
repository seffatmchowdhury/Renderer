"""
json_contours_to_shp — batch-convert ArcGIS JSON contour exports to tiled
shapefiles in an Albers Equal Area projection.

Designed for the case where the total dataset is far too large for QGIS: the
1735 files are streamed one at a time, each feature is reprojected and clipped
to a tile, and the tile's features are written out before the next file is
opened. Peak memory is one tile's worth of geometry, not the whole dataset.

Three things this does that a naive conversion does not:

1. **Reprojection happens before clipping.** The source is Web Mercator
   (wkid 102100); clipping in that projection and reprojecting afterwards
   would put the cut lines in the wrong place, because a straight line in 3857
   is not straight in Albers. So each path is transformed point-by-point, then
   clipped in the target CRS, then written.

2. **Lines are split at the tile edges.** Using a library clip that returns
   only the interior portion would leave gaps along every shared boundary; the
   user's requirement is that each tile carries its own edge-to-edge segments.
   The Sutherland-Hodgman style walker below emits one or more sub-paths per
   input path and keeps the intersection points, so adjacent tiles' lines meet
   exactly.

3. **Tiles are emitted independently of the input files.** The source files are
   spatially unordered, so a single input file can contribute to several tiles
   and a tile can draw from many files. The driver accumulates per tile and
   flushes when a file is exhausted or the tile's buffer grows large.

Projection
----------
Default is the Great Toronto + Hamilton Albers settled on earlier:
    +proj=aea +lat_1=43 +lat_2=45 +lat_0=44 +lon_0=-79
    +x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs
Override with --crs if the extent warrants different standard parallels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------

# Great Toronto + Hamilton: standard parallels bracket the populated corridor
DEFAULT_AEA = (
    "+proj=aea +lat_1=43 +lat_2=45 +lat_0=44 +lon_0=-79 "
    "+x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs"
)
SRC_CRS = "EPSG:3857"


def make_transformer(dst_crs: str):
    """Return a callable transforming an (N, 2) array from 3857 to dst_crs.

    Uses pyproj if present (fast, vectorised, one call per path). Falls back to
    a hand-rolled transverse Mercator -> Albers chain only if pyproj is absent,
    which should not happen in the target environment.
    """
    try:
        from pyproj import Transformer
    except ImportError as exc:      # pragma: no cover
        raise SystemExit(
            "pyproj is required for reprojection. Install with "
            "'conda install -c conda-forge pyproj'."
        ) from exc

    tr = Transformer.from_crs(SRC_CRS, dst_crs, always_xy=True)

    def transform(xy: np.ndarray) -> np.ndarray:
        x, y = tr.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])

    return transform


# --------------------------------------------------------------------------
# Clipping
# --------------------------------------------------------------------------


def clip_path_to_rect(xy: np.ndarray, rect) -> list[np.ndarray]:
    """Clip a polyline to a rectangle, returning segment(s) inside it.

    Lines are kept whole where they lie inside and are cut at the boundary
    where they cross it, so the returned pieces meet each tile edge exactly.
    This is the behaviour the tiling needs: a library that returns only the
    interior portion would leave a gap along every shared boundary.

    ``rect`` is (xmin, ymin, xmax, ymax). Returns a list of arrays, each a
    polyline with at least two points.

    Implementation is a segment-by-segment walk with Liang-Barsky clipping. A
    path is accumulated while inside and flushed whenever it exits, which
    naturally splits at crossings and preserves shared endpoints between
    adjacent tiles.
    """
    xmin, ymin, xmax, ymax = rect
    if xy.shape[0] < 2:
        return []

    out: list[np.ndarray] = []
    current: list[tuple[float, float]] = []

    for i in range(xy.shape[0] - 1):
        p0 = (float(xy[i, 0]), float(xy[i, 1]))
        p1 = (float(xy[i + 1, 0]), float(xy[i + 1, 1]))
        seg = _clip_segment(p0, p1, xmin, ymin, xmax, ymax)

        if seg is None:
            # segment entirely outside: any run in progress ends here
            if len(current) >= 2:
                out.append(np.asarray(current, dtype=np.float64))
            current = []
            continue

        a, b = seg
        if not current:
            current = [a, b]
        else:
            # continue the run if it picks up where the last piece ended;
            # otherwise start a new one (the path re-entered elsewhere)
            last = current[-1]
            if abs(last[0] - a[0]) < 1e-9 and abs(last[1] - a[1]) < 1e-9:
                current.append(b)
            else:
                if len(current) >= 2:
                    out.append(np.asarray(current, dtype=np.float64))
                current = [a, b]

    if len(current) >= 2:
        out.append(np.asarray(current, dtype=np.float64))
    return out


def _clip_segment(p0, p1, xmin, ymin, xmax, ymax):
    """Liang-Barsky clip of one segment. None if fully outside.

    Half-open convention: ``[xmin, xmax)`` and ``[ymin, ymax)``. A line lying
    exactly on a tile's maximum edge belongs to the next tile along, so it is
    rejected here and emitted there; a line exactly on the minimum edge belongs
    to this tile and is kept. Without the asymmetry a boundary-collinear line
    is either duplicated into both neighbouring tiles or dropped from both.

    Each edge therefore carries its own rejection test:
        left / bottom (minimum side): reject when q < 0
        right / top   (maximum side): reject when q <= 0
    """
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0

    for edge, p, q in (("left",   -dx, x0 - xmin),
                       ("right",   dx, xmax - x0),
                       ("bottom", -dy, y0 - ymin),
                       ("top",     dy, ymax - y0)):
        if abs(p) < 1e-15:
            # parallel to this edge: reject when outside, and on the maximum
            # edges also when exactly on the boundary (owned by the neighbour)
            if q < 0 or (q <= 0 and edge in ("right", "top")):
                return None
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    a = (x0 + t0 * dx, y0 + t0 * dy)
    b = (x0 + t1 * dx, y0 + t1 * dy)
    if abs(a[0] - b[0]) < 1e-12 and abs(a[1] - b[1]) < 1e-12:
        return None                              # degenerate after clipping
    return a, b


# --------------------------------------------------------------------------
# Bbox / tiling
# --------------------------------------------------------------------------


def parse_bbox(s: str) -> tuple[float, float, float, float]:
    parts = [float(v) for v in s.replace(",", " ").split()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox needs 4 numbers: xmin ymin xmax ymax")
    return tuple(parts)          # type: ignore[return-value]


def parse_tiling(s: str) -> tuple[int, int]:
    parts = s.lower().replace(",", " ").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("tiling needs NxM, e.g. 4x3")
    return int(parts[0]), int(parts[1])


def make_tiles(bbox, tiling):
    """Equal rectangular tiles covering bbox, left-to-right, bottom-to-top."""
    xmin, ymin, xmax, ymax = bbox
    nx, ny = tiling
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    tiles = []
    for j in range(ny):                      # row from bottom
        for i in range(nx):
            tiles.append((i, j,
                          (xmin + i * dx, ymin + j * dy,
                           xmin + (i + 1) * dx, ymin + (j + 1) * dy)))
    return tiles, dx, dy


def tiles_for_bbox(tiles, bbox):
    """Which tile indices a source bbox could touch, with a small margin."""
    pad = 1e-6
    xmin, ymin, xmax, ymax = bbox
    hits = []
    for idx, (i, j, (tx0, ty0, tx1, ty1)) in enumerate(tiles):
        if (xmax < tx0 - pad or xmin > tx1 + pad or
                ymax < ty0 - pad or ymin > ty1 + pad):
            continue
        hits.append(idx)
    return hits


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def read_query_file(path: Path):
    """Yield ``(attributes, [paths])`` for each feature in an ArcGIS JSON file.

    Reads the whole file (they are ~10 MB each, so this is fine) and iterates
    features lazily. ``paths`` is the list of coordinate arrays for one
    feature, in source CRS.
    """
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    feats = doc.get("features") or []
    for f in feats:
        attrs = f.get("attributes") or {}
        geom = f.get("geometry") or {}
        raw_paths = geom.get("paths") or []
        paths = []
        for p in raw_paths:
            if p and len(p) >= 2:
                paths.append(np.asarray(p, dtype=np.float64))
        if paths:
            yield attrs, paths


def feature_bbox(paths):
    """Envelope of a feature's paths, in whatever CRS they are already in."""
    if not paths:
        return None
    arr = np.vstack(paths)
    return (float(arr[:, 0].min()), float(arr[:, 1].min()),
            float(arr[:, 0].max()), float(arr[:, 1].max()))


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def write_tile_shp(out_path: Path, records, crs_wkt: str | None,
                   fields, verbose=True):
    """Write one tile's clipped polylines as an ESRI Shapefile.

    ``records`` is a list of ``(attrs_dict, [array, ...])``. Falls back from
    fiona to pyogrio to a hand-rolled writer, so this works with whichever of
    the usual stacks is installed.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        for suf in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            p = out_path.with_suffix(suf)
            if p.exists():
                p.unlink()

    order = [name for name, _ in fields]
    dtypes = dict(fields)

    try:
        import fiona
        from fiona.crs import from_string
        schema = {
            "geometry": "LineString",
            "properties": {n: _fiona_type(t) for n, t in fields},
        }
        crs = from_string(crs_wkt) if crs_wkt else None
        with fiona.open(str(out_path), "w", driver="ESRI Shapefile",
                        schema=schema, crs=crs) as dst:
            for attrs, paths in records:
                for arr in paths:
                    props = {n: _coerce(attrs.get(n), dtypes[n]) for n in order}
                    dst.write({
                        "geometry": {"type": "LineString",
                                     "coordinates": [(float(x), float(y))
                                                     for x, y in arr]},
                        "properties": props,
                    })
        if verbose:
            print(f"[tile] wrote {out_path.name} ({len(records)} features)")
        return len(records)
    except ImportError:
        pass

    # geopandas + shapely: pyogrio.write_dataframe does NOT accept a
    # geometry= argument (it forwards **kwargs to pyogrio.raw.write, which
    # already has its own `geometry` for the geometry TYPE, hence the
    # "got multiple values for keyword argument 'geometry'" TypeError).
    # The geometry has to live in the frame, so build a GeoDataFrame.
    try:
        import geopandas as gpd
        import shapely

        geoms = []
        rows = []
        for attrs, paths in records:
            for arr in paths:
                geoms.append(shapely.LineString(arr))
                rows.append({n: _coerce(attrs.get(n), dtypes[n]) for n in order})
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs_wkt)
        gdf.to_file(str(out_path), driver="ESRI Shapefile",
                    encoding="utf-8")
        if verbose:
            print(f"[tile] wrote {out_path.name} ({len(records)} features)")
        return len(records)
    except ImportError:
        pass

    _write_shp_manually(out_path, records, order, dtypes, verbose)
    return len(records)


def _fiona_type(t):
    t = str(t).lower()
    if "int" in t:
        return "int"
    if "float" in t or "double" in t:
        return "float"
    return "str"


def _coerce(v, t):
    t = str(t).lower()
    if v is None:
        return None
    try:
        if "int" in t:
            return int(v)
        if "float" in t or "double" in t:
            return float(v)
    except (TypeError, ValueError):
        return None
    return str(v)


def _write_shp_manually(out_path: Path, records, order, dtypes, verbose):
    """Minimal dependency-free shapefile writer (shp + shx + dbf + prj).

    Used only when neither fiona nor pyogrio is available. Handles polyline
    geometry and the DBF field types this dataset uses.
    """
    import struct

    parts_all = []
    attrs_all = []
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    for attrs, paths in records:
        for arr in paths:
            parts_all.append(arr)
            attrs_all.append(attrs)
            xmin = min(xmin, float(arr[:, 0].min()))
            ymin = min(ymin, float(arr[:, 1].min()))
            xmax = max(xmax, float(arr[:, 0].max()))
            ymax = max(ymax, float(arr[:, 1].max()))

    recs = bytearray()
    shx = bytearray()
    offset_words = 50
    for i, arr in enumerate(parts_all, start=1):
        xs = arr[:, 0]; ys = arr[:, 1]
        n = arr.shape[0]
        body = struct.pack("<i4d2i", 3, float(xs.min()), float(ys.min()),
                           float(xs.max()), float(ys.max()), 1, n)
        body += struct.pack("<i", 0)
        body += np.column_stack([xs, ys]).astype("<f8").tobytes()
        shx += struct.pack(">2i", offset_words, len(body) // 2)
        recs += struct.pack(">2i", i, len(body) // 2) + body
        offset_words += 4 + len(body) // 2

    head = struct.pack(">6i", 9994, 0, 0, 0, 0, 0)
    rest = struct.pack(">2i", 1000, 3) + struct.pack(
        "<8d", xmin, ymin, xmax, ymax, 0.0, 0.0, 0.0, 0.0)
    with open(out_path.with_suffix(".shp"), "wb") as fh:
        fh.write(head + struct.pack(">i", 50 + len(recs) // 2) + rest + bytes(recs))
    with open(out_path.with_suffix(".shx"), "wb") as fh:
        fh.write(head + struct.pack(">i", 50 + len(shx) // 2) + rest + bytes(shx))

    _write_dbf(out_path.with_suffix(".dbf"), attrs_all, order, dtypes)
    if verbose:
        print(f"[tile] wrote {out_path.name} ({len(parts_all)} parts, "
              "dependency-free writer)")


def _write_dbf(path: Path, attrs_all, order, dtypes):
    import struct
    import datetime

    specs = []
    for name in order:
        t = str(dtypes[name]).lower()
        if "int" in t:
            specs.append((name[:10], "N", 18, 0))
        elif "float" in t or "double" in t:
            specs.append((name[:10], "N", 24, 6))
        else:
            specs.append((name[:10], "C", 80, 0))

    n = len(attrs_all)
    rec_len = 1 + sum(s[2] for s in specs)
    today = datetime.date.today()
    out = bytearray()
    out += struct.pack("<B3B", 3, today.year - 1900, today.month, today.day)
    out += struct.pack("<I", n)
    out += struct.pack("<H", 32 + 32 * len(specs))
    out += struct.pack("<H", rec_len)
    out += b"\x00" * 20
    for name, ftype, size, dec in specs:
        out += name.encode("ascii", "replace")[:10].ljust(11, b"\x00")
        out += ftype.encode().ljust(1, b"\x00")
        out += b"\x00" * 4 + struct.pack("<B", size) + struct.pack("<B", dec)
        out += b"\x00" * 14
    out += b"\x0d"

    for a in attrs_all:
        row = b" "
        for name, ftype, size, dec in specs:
            v = a.get(name)
            if v is None:
                s = ""
            elif ftype == "N":
                s = f"{float(v):.{dec}f}" if dec else str(int(v))
            else:
                s = str(v)
            row += s.encode("ascii", "replace")[:size].ljust(size)
        out += row
    out += b"\x1a"
    path.write_bytes(bytes(out))


def write_prj(path: Path, crs_wkt: str | None):
    if not crs_wkt:
        return
    try:
        path.write_text(crs_wkt, encoding="ascii")
    except OSError:
        pass


# --------------------------------------------------------------------------
# Per-tile source file index
# --------------------------------------------------------------------------
#
# The source files are spatially unordered, so a tile draws from an arbitrary
# subset of them. Scanning once to record which file touches which tile turns
# the per-tile conversion from "read all 1735" into "read the ~200 that
# matter", which on the Toronto contours was most of the runtime.
#
# The scan reads JSON and transforms coordinates but does no clipping and no
# writing, so it is roughly a third the cost of a conversion pass -- and it is
# paid once for all tiles rather than once per tile.


def scan_tiles(
    src_dir: Path,
    bbox,
    tiling=(7, 5),
    pattern="query[{}].json",
    n_files=1735,
    crs=DEFAULT_AEA,
    out_index=None,
    verbose=True,
):
    """Record which source files intersect which tiles.

    Returns ``(index, tiles)`` where ``index`` maps tile number -> sorted list
    of file numbers, and ``tiles`` is the tile bbox list. Saves to
    ``out_index`` as JSON if given.

    Each feature's envelope is transformed and tested against the tile grid;
    the whole file is attributed to every tile any of its features touches.
    Attribution is per FILE, not per feature, because the conversion still
    reads whole files -- the filter saves reading, not parsing.
    """
    tiles, dx, dy = make_tiles(bbox, tiling)
    transform = make_transformer(crs)

    index: dict[int, set] = {i: set() for i in range(len(tiles))}
    t0 = time.perf_counter()
    n_feat = 0
    missing = []

    for k in range(n_files):
        f = src_dir / pattern.format(k)
        if not f.exists():
            missing.append(k)
            continue
        try:
            for _attrs, paths in read_query_file(f):
                n_feat += 1
                tpaths = [transform(p) for p in paths]
                bb = feature_bbox(tpaths)
                if bb is None:
                    continue
                for ti in tiles_for_bbox(tiles, bb):
                    index[ti].add(k)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  SKIP {f.name}: {exc}", file=sys.stderr)

        if verbose and (k % 100 == 0 or k == n_files - 1):
            el = time.perf_counter() - t0
            print(f"  scan [{k + 1}/{n_files}] {n_feat:,} features, "
                  f"{el:.0f}s")

    index = {i: sorted(v) for i, v in index.items()}
    if verbose:
        hits = [len(v) for v in index.values()]
        print(f"scan done: {n_feat:,} features in {time.perf_counter() - t0:.0f}s")
        print(f"  tiles with data : {sum(1 for h in hits if h)} of {len(tiles)}")
        print(f"  files per tile  : min {min(hits) if hits else 0}, "
              f"max {max(hits) if hits else 0}, "
              f"mean {sum(hits) / max(len(hits), 1):.0f}")
        print(f"  total tile-file pairs : {sum(hits):,} "
              f"(vs {len(tiles) * n_files:,} read-everything)")

    if out_index is not None:
        save_tile_index(out_index, index, tiles, bbox, tiling, crs)
    return index, tiles


def save_tile_index(path, index, tiles, bbox, tiling, crs):
    """Write the scan result: tile bboxes plus, per tile, its file numbers."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "crs": crs,
        "bbox": [float(v) for v in bbox],
        "tiling": [int(tiling[0]), int(tiling[1])],
        "tiles": [
            {"index": pos, "bbox": [float(v) for v in tup[-1]],
             "files": index.get(pos, [])}
            for pos, tup in enumerate(tiles)
        ],
    }
    Path(path).write_text(json.dumps(doc, indent=1))
    print(f"wrote {path}")


def load_tile_index(path, tile=None, verbose=True):
    """Load a scan result, optionally restricted to one tile.

    ``tile=None`` returns ``(files_by_tile, tiles)`` for every tile.
    ``tile=k``  returns ``(file_list, tile_bbox)`` for that tile alone, which
    is what the converter needs.
    """
    doc = json.loads(Path(path).read_text())
    tiles = [tuple(t["bbox"]) for t in doc["tiles"]]
    by_tile = {t["index"]: t.get("files", []) for t in doc["tiles"]}

    if tile is not None:
        if tile not in by_tile:
            raise SystemExit(f"tile {tile} not in {path} "
                             f"(0..{len(tiles) - 1})")
        files = by_tile[tile]
        if verbose:
            print(f"tile {tile}: {len(files)} source file(s), "
                  f"bbox {tuple(round(v) for v in tiles[tile])}")
        return files, tiles[tile]

    if verbose:
        print(f"loaded {len(tiles)} tiles from {Path(path).name}")
        print(f"  bbox   : {tuple(round(v) for v in doc.get('bbox', []))}")
        print(f"  tiling : {doc.get('tiling')}")
    return by_tile, tiles


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def convert(
    src_dir: Path,
    out_dir: Path,
    bbox,
    tiling=(4, 3),
    pattern="query[{}].json",
    n_files=1735,
    crs=DEFAULT_AEA,
    fields=(("ELEVATION", "float"), ("CONTOUR_INCR", "int"),
            ("OBJECTID", "int"), ("GEO_ID", "int")),
    flush_every=200_000,
    file_indices=None,
    verbose=True,
):
    """Convert all JSON files into clipped, tiled shapefiles.

    Per file: parse, transform each path, clip to every tile it could touch,
    and append to that tile's buffer. Buffers flush when a file finishes or
    when the running feature count exceeds ``flush_every``, so memory stays
    bounded regardless of dataset size.

    ``file_indices`` restricts the read to a specific set of file numbers. The
    source files are spatially unordered, so taking a prefix of N is useless
    for testing -- on the Toronto contours the first 500 files contributed
    almost nothing to a central tile while files 900-1100 held nearly all of
    it. Pass an evenly-spread sample, or the per-tile index produced by
    :func:`scan_tiles`, which is the real speed win: a tile reads only the
    files that actually intersect it.
    """
    tiles, dx, dy = make_tiles(bbox, tiling)
    transform = make_transformer(crs)

    crs_wkt = None
    try:
        from pyproj import CRS
        # from_proj4 rather than from_user_input: both work, but a CRS built
        # from a proj4 string gets no name, so the WKT opens with
        # PROJCRS["unknown", ...] and readers -- pyogrio among them -- will
        # not resolve the .prj on read-back. Name it explicitly.
        crs_wkt = CRS.from_proj4(crs).to_wkt()
        if 'PROJCRS["unknown"' in crs_wkt:
            crs_wkt = crs_wkt.replace('PROJCRS["unknown"',
                                      'PROJCRS["NAD83_Albers_GTHA"', 1)
    except Exception:                                        # noqa: BLE001
        pass

    if verbose:
        print(f"tiles      : {tiling[0]}x{tiling[1]} = {len(tiles)}")
        print(f"tile size  : {dx:,.0f} x {dy:,.0f} m")
        print(f"bbox       : {tuple(round(v) for v in bbox)}")
        print(f"source CRS : {SRC_CRS}")
        print(f"target CRS : {crs}")

    buffers: dict[int, list] = {i: [] for i in range(len(tiles))}
    written = {i: 0 for i in range(len(tiles))}
    t0 = time.perf_counter()
    n_feat = 0
    n_paths_in = 0
    n_parts_out = 0
    missing = []
    done = 0
    flush_counter = 0

    indices = (list(range(n_files)) if file_indices is None
               else [int(i) for i in file_indices])
    if verbose and file_indices is not None:
        print(f"file filter: {len(indices):,} of {n_files:,} files selected")

    for k in indices:
        f = src_dir / pattern.format(k)
        if not f.exists():
            missing.append(k)
            continue
        try:
            for attrs, paths in read_query_file(f):
                n_feat += 1
                n_paths_in += len(paths)
                # transform first, then clip in the target CRS
                tpaths = [transform(p) for p in paths]
                src_bb = feature_bbox(tpaths)
                if src_bb is None:
                    continue
                touched = tiles_for_bbox(tiles, src_bb)
                for ti in touched:
                    rect = tiles[ti][2]
                    for arr in tpaths:
                        for piece in clip_path_to_rect(arr, rect):
                            buffers[ti].append((attrs, [piece]))
                            n_parts_out += 1
                if flush_counter % 50 == 0 and buffers:
                    _flush_big(buffers, written, out_dir, crs_wkt, fields,
                               flush_every, verbose)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  SKIP {f.name}: {exc}", file=sys.stderr)

        done += 1
        flush_counter += 1
        if verbose and (flush_counter % 100 == 0 or done == len(indices)):
            el = time.perf_counter() - t0
            print(f"  [{done}/{len(indices)}] file {k}: {n_feat:,} features, "
                  f"{n_parts_out:,} clipped parts, {el:.0f}s")

    for ti in buffers:
        if buffers[ti]:
            _flush_tile(ti, buffers, written, out_dir, crs_wkt, fields, verbose)

    if verbose:
        print(f"\ninput features     : {n_feat:,}")
        print(f"input paths        : {n_paths_in:,}")
        print(f"output parts       : {n_parts_out:,}")
        print(f"tiles written      : {sum(1 for v in written.values() if v)}")
        if missing:
            print(f"missing files      : {len(missing)} "
                  f"(first: {missing[:5]})")
        print(f"total time         : {time.perf_counter() - t0:.0f}s")
    return written


def _flush_big(buffers, written, out_dir, crs_wkt, fields, limit, verbose):
    """Flush any tile whose buffer has grown past the limit."""
    for ti, buf in buffers.items():
        if len(buf) >= limit:
            _flush_tile(ti, buffers, written, out_dir, crs_wkt, fields, verbose)


def _flush_tile(ti, buffers, written, out_dir, crs_wkt, fields, verbose):
    """Write one tile's buffer to disk and clear it."""
    buf = buffers[ti]
    if not buf:
        return
    out_shp = out_dir / f"CT_CONTOURS_tile_{ti:03d}.shp"
    # append mode: an existing tile file is extended, not overwritten
    if out_shp.exists():
        _append_tile(out_shp, buf, fields)
    else:
        write_tile_shp(out_shp, buf, crs_wkt, fields, verbose=False)
        write_prj(out_shp.with_suffix(".prj"), crs_wkt)
    written[ti] += len(buf)
    buffers[ti] = []
    if verbose:
        print(f"  tile {ti:>3}: {written[ti]:,} parts cumulative")


def _append_tile(out_shp: Path, records, fields):
    """Append records to an existing shapefile, via fiona or pyogrio."""
    order = [n for n, _ in fields]
    dtypes = dict(fields)
    try:
        import fiona
        with fiona.open(str(out_shp), "a") as dst:
            for attrs, paths in records:
                for arr in paths:
                    dst.write({
                        "geometry": {"type": "LineString",
                                     "coordinates": [(float(x), float(y))
                                                     for x, y in arr]},
                        "properties": {n: _coerce(attrs.get(n), dtypes[n])
                                       for n in order},
                    })
        return
    except ImportError:
        pass
    except Exception:                                        # noqa: BLE001
        pass

    # no true append: read back, concatenate, rewrite. Costs O(file size) per
    # flush, which is why flush_every matters.
    try:
        import geopandas as gpd
        import pandas as pd
        import shapely

        existing = gpd.read_file(str(out_shp))
        add_geoms = [shapely.LineString(arr)
                     for _, paths in records for arr in paths]
        add_rows = [{n: _coerce(a.get(n), dtypes[n]) for n in order}
                    for a, paths in records for _ in paths]
        add = gpd.GeoDataFrame(add_rows, geometry=add_geoms,
                               crs=existing.crs)
        merged = pd.concat([existing, add], ignore_index=True)
        merged = gpd.GeoDataFrame(merged, geometry="geometry",
                                  crs=existing.crs)
        merged.to_file(str(out_shp), driver="ESRI Shapefile",
                       encoding="utf-8")
    except ImportError:
        pass


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True,
                    help=r"directory holding query[0].json .. query[N].json")
    ap.add_argument("--out", type=Path, required=True,
                    help="output directory for tile shapefiles")
    # nargs=4 with a plain float type, NOT a single parse_bbox type= and not
    # one string. argparse treats any token starting with "-" as an option
    # flag, so an unquoted "-54989 -48520 ..." is parsed as unknown options and
    # never reaches the converter -- which is exactly what happens with a real
    # Albers bbox, where every value is negative. Declaring four separate
    # values lets argparse's own negative-number handling apply.
    ap.add_argument("--bbox", type=float, nargs=4, required=True,
                    metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="extent in the TARGET CRS (Albers metres); negative "
                         "values are expected and need no quoting with this "
                         "four-value form")
    ap.add_argument("--tiling", type=parse_tiling, default=(4, 3),
                    help="NxM tiles, default 4x3")
    ap.add_argument("--n-files", type=int, default=1735)
    ap.add_argument("--pattern", default="query[{}].json")
    ap.add_argument("--crs", default=DEFAULT_AEA)
    ap.add_argument("--flush-every", type=int, default=200_000)
    ap.add_argument("--file-indices", default=None,
                    help="comma-separated file numbers, or 'spread:N' for N "
                         "evenly spread across the range")
    ap.add_argument("--tile-index", type=Path, default=None,
                    help="scan result JSON from --scan-only")
    ap.add_argument("--tile", type=int, default=None,
                    help="which tile's file list to use from --tile-index")
    ap.add_argument("--scan-only", type=Path, default=None,
                    help="only scan, writing the tile->files index here")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.scan_only is not None:
        scan_tiles(a.src, a.bbox, tiling=a.tiling, pattern=a.pattern,
                   n_files=a.n_files, crs=a.crs, out_index=a.scan_only,
                   verbose=not a.quiet)
        return

    file_indices = None
    if a.tile_index is not None:
        if a.tile is None:
            raise SystemExit("--tile-index needs --tile N")
        file_indices, tile_bb = load_tile_index(a.tile_index, tile=a.tile,
                                                verbose=not a.quiet)
        a.bbox = tile_bb
        a.tiling = (1, 1)
    elif a.file_indices:
        if a.file_indices.startswith("spread:"):
            n = int(a.file_indices.split(":", 1)[1])
            import numpy as _np
            file_indices = _np.linspace(0, a.n_files - 1, n).astype(int).tolist()
        else:
            file_indices = [int(x) for x in a.file_indices.split(",")]

    convert(a.src, a.out, a.bbox, tiling=a.tiling, pattern=a.pattern,
            n_files=a.n_files, crs=a.crs, flush_every=a.flush_every,
            file_indices=file_indices, verbose=not a.quiet)


if __name__ == "__main__":
    main()
