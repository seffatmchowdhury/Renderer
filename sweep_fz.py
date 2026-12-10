# Parameter sweep for fz_scale on the synthetic roofs.
#
# The four roofs have known facet counts, so this replaces guessing fz_scale with
# a measurement. It prints the count at each scale and reports whether ANY single
# scale satisfies all four targets.
#
# Runs as a single notebook cell; edit CONFIG only.

import sys, importlib
from pathlib import Path
import numpy as np

LIB = Path(r"C:\GIS")
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import skimage
print(f"skimage {skimage.__version__}")

import seg_skimage as SS
importlib.reload(SS)
_src = Path(r"C:\GIS\seg_skimage.py").read_text()
if '"method"' in _src:
    raise SystemExit("stale seg_skimage.py: still has a method key. Save the "
                     "rebuilt copy over C:\\GIS and restart.")

# ------------------------------------------------------------------ CONFIG
SCALES   = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
MIN_SIZES = [10, 20, 40]
TARGETS  = {          # name -> (fn, lo, hi) acceptable facet counts
    "flat":      (lambda r, c: 10.0, 1, 1),
    "gable":     (lambda r, c: 10.0 + 0.5 * np.abs(c - 19.5) * 0.5, 2, 4),
    "hip":       (lambda r, c: 20.0 - 0.35 * np.minimum.reduce(
                     [r - 10, 30 - r, c - 10, 30 - c]), 3, 6),
    "step0.8":   (lambda r, c: np.where(c < 20, 10.0, 10.8), 2, 2),
    "tilted15":  (lambda r, c: 10.0 + np.tan(np.radians(15.0)) * (c * 0.5), 1, 2),
}
H = W = 40
# ------------------------------------------------------------------

class F:
    def __init__(self, cell=0.5):
        self.a = cell; self.e = -cell; self.c = 0.0; self.f = 0.0
    def x(self, cols): return self.c + (np.asarray(cols) + 0.5) * self.a
    def y(self, rows): return self.f + (np.asarray(rows) + 0.5) * self.e
    def dist(self): return float(abs(self.a))

frame = F(0.5)
rr, cc = np.mgrid[0:H, 0:W]

def mk(fn, r0=10, r1=30, c0=10, c1=30):
    z = np.asarray(fn(rr, cc), float) * np.ones((H, W))
    m = np.zeros((H, W), bool); m[r0:r1, c0:c1] = True
    return z, m

# Pre-build so the sweep is not dominated by array construction
CASES = {name: mk(fn) for name, (fn, _, _) in TARGETS.items()}

# ---- sweep ---------------------------------------------------------------
best = []
for msz in MIN_SIZES:
    print(f"\n=== fz_min_size = {msz} ===")
    hdr = "  scale |" + "".join(f"{n:>10}" for n in TARGETS) + "   verdict"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for sc in SCALES:
        counts = {}
        for name, (z, m) in CASES.items():
            P = {"fz_scale": float(sc), "fz_min_size": int(msz),
                 "min_facet_cells": 4, "max_facets": 64}
            fc, info = SS.segment_footprint(z, m, frame, params=P)
            counts[name] = len(fc)
        ok = all(TARGETS[n][1] <= counts[n] <= TARGETS[n][2] for n in TARGETS)
        n_ok = sum(TARGETS[n][1] <= counts[n] <= TARGETS[n][2] for n in TARGETS)
        row = "".join(f"{counts[n]:>10}" for n in TARGETS)
        print(f"  {sc:>5} |{row}   {n_ok}/{len(TARGETS)}"
              + ("  <== ALL SATISFIED" if ok else ""))
        if ok:
            best.append((msz, sc))

# ---- which are closest ---------------------------------------------------
print("\n=== closest scales by number of targets satisfied ===")
scored = []
for msz in MIN_SIZES:
    for sc in SCALES:
        n_ok = 0
        det = {}
        for name, (z, m) in CASES.items():
            P = {"fz_scale": float(sc), "fz_min_size": int(msz),
                 "min_facet_cells": 4, "max_facets": 64}
            fc, info = SS.segment_footprint(z, m, frame, params=P)
            det[name] = len(fc)
            n_ok += TARGETS[name][1] <= len(fc) <= TARGETS[name][2]
        scored.append((n_ok, msz, sc, det))
scored.sort(key=lambda t: (-t[0], t[2]))
for n_ok, msz, sc, det in scored[:8]:
    print(f"  {n_ok}/{len(TARGETS)}  fz_min_size={msz:<3} fz_scale={sc:<5} {det}")

if best:
    print(f"\nEXACT PARAMETERS FOUND: min_size/scale = {best}")
else:
    print("\nNo single (min_size, scale) satisfies all five targets.")
    print("Read the closest row above: if one target is always off, that")
    print("target's geometry needs a different treatment, not a different scale.")
