"""Synthetic roof checks for the skimage segmenter (with a numpy stub)."""
import sys, numpy as np
sys.path.insert(0, "scratch")

# --- stub skimage.segmentation if absent, so the plumbing is testable here ---
try:
    import skimage.segmentation  # noqa
    print("skimage present:", __import__("skimage").__version__)
except ImportError:
    print("skimage absent -> installing a deterministic stub to test the plumbing")
    import types
    sk = types.ModuleType("skimage"); seg = types.ModuleType("skimage.segmentation")

    def felzenszwalb(img, scale=1.0, sigma=0.0, min_size=20, channel_axis=None):
        """Stub: 4-connected flood fill merging cells within a height tolerance
        derived from `scale`, mirroring the real function's contract."""
        img = np.asarray(img, float)
        h, w = img.shape
        lab = np.zeros((h, w), np.int32)
        tol = 0.5 * np.sqrt(max(scale, 1e-9))     # metres, monotone in scale
        nxt = 0
        for r0 in range(h):
            for c0 in range(w):
                if lab[r0, c0]:
                    continue
                nxt += 1
                stack = [(r0, c0)]
                lab[r0, c0] = nxt
                while stack:
                    r, c = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < h and 0 <= cc < w and not lab[rr, cc]:
                            if abs(img[rr, cc] - img[r0, c0]) <= tol:
                                lab[rr, cc] = nxt
                                stack.append((rr, cc))
        return lab

    def slic(img, n_segments=10, compactness=1.0, sigma=0.0, start_label=1,
             channel_axis=-1, enforce_connectivity=True):
        img = np.asarray(img, float)
        return felzenszwalb(img[..., 0], scale=max(n_segments, 1) * compactness,
                            min_size=1)

    seg.felzenszwalb = felzenszwalb
    seg.slic = slic
    sk.segmentation = seg
    sys.modules["skimage"] = sk
    sys.modules["skimage.segmentation"] = seg

import seg_skimage as SS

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

def rep(name, fc, inf, expect, cov_ok=True):
    n = len(fc)
    good = n == expect if isinstance(expect, int) else expect[0] <= n <= expect[1]
    cov = inf.get("coverage", 0.0)
    cg = abs(cov - 1.0) < 0.01 if cov_ok else True
    print(f"  {name:<24} facets={n:<4} expect={expect}  coverage={cov:.4f}  "
          f"{'OK' if (good and cg) else 'FAIL'}")
    return good and cg

print("\n=== synthetic roofs (skimage path) ===")
allok = True

# normal field still exact after the restructure
z, m = mk(lambda r, c: 10.0 + 0.5 * (c * 0.5))
# fit_plane_tls returns (normal, d, rms, origin); check it on an exact plane
xs = np.array([0.0, 10.0, 0.0, 10.0, 5.0])
ys = np.array([0.0, 0.0, 10.0, 10.0, 5.0])
zs = 10.0 + 0.5 * xs + 0.2 * ys
n_, d_, rms_, org_ = SS.fit_plane_tls(xs, ys, zs)
p, az = SS.plane_angles(n_)
exp = float(np.degrees(np.arctan(np.hypot(0.5, 0.2))))
okr = abs(p - exp) < 0.01 and rms_ < 1e-9
print(f"  fit_plane_tls + angles       pitch={p:.2f} expect={exp:.2f} "
      f"rms={rms_:.2e} {'OK' if okr else 'FAIL'}")
allok &= okr

for name, fn, expect in [
    ("flat plate", lambda r, c: 10.0, 1),
    ("gable", lambda r, c: 10.0 + 0.5 * np.abs(c - 19.5) * 0.5, (2, 5)),
    ("hip", lambda r, c: 20.0 - 0.35 * np.minimum.reduce(
        [r - 10, 30 - r, c - 10, 30 - c]), (2, 6)),
    ("step 0.8 m", lambda r, c: np.where(c < 20, 10.0, 10.8), (2, 6)),
    ("tilted", lambda r, c: 10.0 + 0.25 * c + 0.10 * r, (1, 3)),
]:
    z, m = mk(fn)
    fc, inf = SS.segment_footprint(z, m, frame)
    allok &= rep(name, fc, inf, expect)
    if fc and name in ("tilted",):
        print(f"        pitch={fc[0]['pitch_deg']:.2f} az={fc[0]['azimuth_deg']:.1f} "
              f"rms={fc[0]['rms']:.4f}")

# thin strip must not vanish
thin = np.zeros((H, W), bool); thin[19:21, 8:32] = True
z = np.full((H, W), 10.0)
fc, inf = SS.segment_footprint(z, thin, frame)
good = len(fc) >= 1 and inf.get("coverage", 0) > 0.95
allok &= good
print(f"  {'thin strip':<24} facets={len(fc)} coverage={inf.get('coverage'):.4f} "
      f"{'OK' if good else 'FAIL'}")

# snapping
z, m = mk(lambda r, c: 10.0 + 0.5 * c)
ring = np.array([[5.05, -5.05], [15.05, -5.05], [15.05, -15.05], [5.05, -15.05]])
fc, inf = SS.segment_footprint(z, m, frame, ring=ring)
print(f"  {'snapped':<24} snapped={fc[0]['snapped'] if fc else None} "
      f"az={fc[0]['azimuth_deg']:.1f} pitch={fc[0]['pitch_deg']:.2f}" if fc else "")

print()
print("ALL OK" if allok else "SOME FAILED")
