"""Verify merge_planes against the five synthetic roofs with known answers.

Each case carries its OWN ``max_facets``. That matters: the parameter is the
FEWEST facets to leave, not a ceiling. The previous version of this test used one
global default of 10, so a 5-region input already satisfied the floor and the
merge loop broke on its first pop with merges=0 -- which made felzenszwalb's
output look like the merge's.
"""
import sys, numpy as np
sys.path.insert(0, "scratch")

# Use REAL skimage. An earlier version installed a stub that over-segmented into
# 1-cell regions, whose TLS fit is degenerate -- every pair was then rejected by
# the angle gate and the merge never had a valid candidate, so the test was
# inconclusive rather than wrong. Refuse to run on a stub.
try:
    import skimage
    print(f"skimage {skimage.__version__} (REAL)")
except ImportError as exc:
    raise SystemExit(
        "skimage is not importable, and this test must not fall back to a "
        f"stub ({exc}). Install it in the same env as rasterio/pyogrio:\n"
        "  conda install -c conda-forge scikit-image"
    )

import merge_planes as MP


class F:
    def __init__(self, cell=0.5):
        self.a = cell; self.e = -cell; self.c = 0.0; self.f = 0.0
    def x(self, cols): return self.c + (np.asarray(cols) + 0.5) * self.a
    def y(self, rows): return self.f + (np.asarray(rows) + 0.5) * self.e
    def dist(self): return float(abs(self.a))


frame = F(0.5)
H = W = 40
rr, cc = np.mgrid[0:H, 0:W]


def mk(fn, r0=10, r1=30, c0=10, c1=30):
    z = np.asarray(fn(rr, cc), float) * np.ones((H, W))
    m = np.zeros((H, W), bool); m[r0:r1, c0:c1] = True
    return z, m


# name, height function, acceptable facet count, max_facets floor for this roof
CASES = [
    ("flat",     lambda r, c: 10.0, 1, 1, 1),
    ("gable",    lambda r, c: 10.0 + 0.5 * np.abs(c - 19.5) * 0.5, 2, 4, 4),
    ("hip",      lambda r, c: 20.0 - 0.35 * np.minimum.reduce(
        [r - 10, 30 - r, c - 10, 30 - c]), 3, 6, 6),
    ("step0.8",  lambda r, c: np.where(c < 20, 10.0, 10.8), 2, 2, 2),
    ("tilted15", lambda r, c: 10.0 + np.tan(np.radians(15.0)) * (c * 0.5), 1, 2, 2),
]

TOLS = (0.05, 0.10, 0.15, 0.25, 0.40, 0.60)


def run(name, fn, lo, hi, floor, tol):
    z, m = mk(fn)
    fc, info = MP.segment_footprint(
        z, m, frame, params={"merge_tol_m": tol, "max_facets": floor})
    return len(fc), info


print("\n=== merge stage, tolerance sweep (per-case max_facets) ===")
hdr = f"{'tol':>6} |" + "".join(f"{n:>10}" for n, *_ in CASES) + "   ok"
print(hdr)
print("-" * len(hdr))
for tol in TOLS:
    counts = {}
    for name, fn, lo, hi, floor in CASES:
        counts[name], _ = run(name, fn, lo, hi, floor, tol)
    n_ok = sum(lo <= counts[n] <= hi for n, _, lo, hi, _ in CASES)
    row = "".join(f"{counts[n]:>10}" for n, *_ in CASES)
    print(f"{tol:>6} |{row}   {n_ok}/5"
          + ("  <== ALL SATISFIED" if n_ok == 5 else ""))

# pick the tolerance with the most targets met
best = (0, TOLS[0])
for tol in TOLS:
    n_ok = 0
    for name, fn, lo, hi, floor in CASES:
        c, _ = run(name, fn, lo, hi, floor, tol)
        n_ok += lo <= c <= hi
    if n_ok > best[0]:
        best = (n_ok, tol)

print(f"\n=== detail at tol={best[1]} ({best[0]}/5) ===")
for name, fn, lo, hi, floor in CASES:
    n, info = run(name, fn, lo, hi, floor, best[1])
    good = lo <= n <= hi
    print(f"  {name:<10} facets={n:<3} expect {lo}-{hi}  "
          f"seed={info.get('seed_regions')} merges={info.get('merges')} "
          f"stop={info.get('stop')} max_facets={floor}  "
          f"{'OK' if good else 'FAIL'}")
    z, m = mk(fn)
    fc, _ = MP.segment_footprint(
        z, m, frame, params={"merge_tol_m": best[1], "max_facets": floor})
    if fc:
        sizes = [f["n_cells"] for f in fc]
        print(f"      sizes min={min(sizes)} median={int(np.median(sizes))} "
              f"max={max(sizes)}")
        print(f"      pitches={sorted(round(f['pitch_deg'], 1) for f in fc)}")

print("\n=== guard semantics ===")
print("  max_facets is the FEWEST facets to leave. A region count at or below")
print("  it stops the merge, so a test case expecting 2 facets must set it to 2.")
print("  Values above the expected count make the merge inert on that roof.")
