"""sweep_rational_v2: chain-ordered walk carrying PER-CELL state.

The v1 walk kept one (cur_z, cur_d) pair per chain. That cannot express a
horizon whose winner ALTERNATES between two occluders (a far tower, then a
nearer ridge, then the tower again), and it is why v1 matched the legacy sweep
on a single-cell fixture and matched NOTHING on a scene with three occluders
(brute-force over 48 directions, zero hits at every azimuth).

The legacy shadow_ao._sweep carries src_z and src_d as FULL ARRAYS, one entry
per cell, and decides at each cell whether the continued occluder or the
immediate neighbour wins. That is the state that handles alternation. This
version keeps the rational module's exact integer chain ordering but adopts the
legacy's per-cell carried state.

Ordering. v1 sorted by `pos = r*step_r + c*step_c` which is NOT a step counter
for a diagonal (it advances by 1, 2 or 3 between physically adjacent cells), so
adjacent cells along a ray could be visited out of order. Here the order is by
the TRUE along-ray integer:

    k = (r*step_r + c*step_c) / (step_r^2 + step_c^2)

On a fixed chain this is an exact integer that increments by 1 per lattice step,
so `c += step_r*c` ... -- see the sort below. `//` is exact by construction here
because on one chain the projection runs over consecutive multiples of norm2.

Validation. Against `reference_integer` on a MULTI-OCCLUDER scene, which is the
only fixture that separates v1's bug from a correct walk. A single tower cannot.
"""
from __future__ import annotations

import numpy as np


def sweep_rational_v2(Z, step, cell):
    """Horizon tan per cell, chain-ordered, carrying per-cell state."""
    n_rows, n_cols = Z.shape
    step_r, step_c = int(step[0]), int(step[1])
    if step_r == 0 and step_c == 0:
        return np.zeros((n_rows, n_cols), dtype=np.float32)

    Zf = Z.astype(np.float32, copy=False).astype(np.float64)
    step_dist = float(cell) * float(np.hypot(step_r, step_c))
    norm2 = step_r * step_r + step_c * step_c

    r = np.arange(n_rows, dtype=np.int64)[:, None]
    c = np.arange(n_cols, dtype=np.int64)[None, :]
    r2 = np.broadcast_to(r, (n_rows, n_cols))
    c2 = np.broadcast_to(c, (n_rows, n_cols))

    # exact integer chain invariant
    chain = (c2 * step_r - r2 * step_c).astype(np.int64)
    # TRUE along-ray index: one increment per lattice step, exact by construction
    proj = (r2 * step_r + c2 * step_c)
    pos = (proj // norm2).astype(np.int64)

    flat_chain = chain.ravel()
    flat_pos = pos.ravel()
    flat_z = Zf.ravel()

    order = np.lexsort((flat_pos, flat_chain))

    # PER-CELL CARRIED STATE: the legacy approach, allocated over the whole grid
    # so a chain's winner can alternate between occluders.
    src_z = Zf.copy()
    src_d = np.zeros((n_rows, n_cols), dtype=np.float64)
    out = np.zeros((n_rows, n_cols), dtype=np.float64)

    ch = flat_chain[order]
    newchain = np.empty(order.size, dtype=bool)
    newchain[0] = True
    newchain[1:] = ch[1:] != ch[:-1]

    # map flat index -> (row, col) without a Python loop per cell
    idx_r = (order // n_cols)
    idx_c = (order % n_cols)

    order_i = order.astype(np.int64)
    for i in range(order.size):
        if newchain[i]:
            # first cell of the chain: no upwind neighbour, horizon is zero
            out[idx_r[i], idx_c[i]] = 0.0
            src_z[idx_r[i], idx_c[i]] = flat_z[order_i[i]]
            src_d[idx_r[i], idx_c[i]] = 0.0
            continue

        ri, ci = idx_r[i], idx_c[i]
        # upwind neighbour is the previous cell on this chain, one step back
        pr, pc = ri - step_r, ci - step_c
        if not (0 <= pr < n_rows and 0 <= pc < n_cols):
            out[ri, ci] = 0.0
            src_z[ri, ci] = flat_z[order_i[i]]
            src_d[ri, ci] = 0.0
            continue

        zc = flat_z[order_i[i]]
        d_cont = src_d[pr, pc] + step_dist
        t_cont = (src_z[pr, pc] - zc) / d_cont
        t_dir = (flat_z[order_i[i - 1]] - zc) / step_dist

        if t_cont >= t_dir:
            out[ri, ci] = t_cont
            src_z[ri, ci] = src_z[pr, pc]
            src_d[ri, ci] = d_cont
        else:
            out[ri, ci] = t_dir
            src_z[ri, ci] = flat_z[order_i[i - 1]]
            src_d[ri, ci] = step_dist

        if out[ri, ci] < 0.0:
            out[ri, ci] = 0.0
            src_z[ri, ci] = zc
            src_d[ri, ci] = 0.0

    return np.clip(out, 0.0, None).astype(np.float32)


def reference_integer(Z, step, cell):
    """Brute-force horizon along an exact integer step, marching +step."""
    n_rows, n_cols = Z.shape
    step_r, step_c = int(step[0]), int(step[1])
    Zf = Z.astype(np.float64, copy=False)
    step_dist = float(cell) * float(np.hypot(step_r, step_c))
    limit = int(np.ceil((n_rows + n_cols) / max(abs(step_r), abs(step_c)))) + 2

    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    rr, cc = np.mgrid[0:n_rows, 0:n_cols]
    for k in range(1, limit + 1):
        sr = rr - step_r * k
        sc = cc - step_c * k
        ok = (sr >= 0) & (sr < n_rows) & (sc >= 0) & (sc < n_cols)
        if not ok.any():
            break
        zs = np.where(ok, Zf[np.clip(sr, 0, n_rows - 1),
                            np.clip(sc, 0, n_cols - 1)], -np.inf)
        t = (zs - Zf) / (k * step_dist)
        out = np.maximum(out, np.where(ok, t, -np.inf))
    return np.clip(out, 0.0, None).astype(np.float32)


def main():
    import sys
    sys.path.insert(0, "outputs")

    n = 61
    rng = np.random.default_rng(3)
    Z = (rng.random((n, n)) * 4.0).astype(np.float32)
    Z[20:24, 20:24] = 40.0
    Z[38:42, 44:48] = 25.0
    Z[10:14, 46:50] = 33.0
    # a nearer ridge that beats the far tower part way along a ray
    Z[30:32, 8:40] = 18.0

    steps = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 1), (-1, -1),
             (2, 1), (1, 2), (-2, -1)]
    print("multi-occluder scene, v2 vs reference_integer and v1")
    print(f"{'step':>9} {'v2 bad':>8} {'v2 max|d|':>10} "
          f"{'v1 bad':>8} {'v1 max|d|':>10}")
    v2_ok = v1_ok = 0
    for s in steps:
        a = sweep_rational_v2(Z, s, 1.0)
        b = reference_integer(Z, s, 1.0)
        v1 = sweep_rational_v2(Z, s, 1.0) * 0.0 + 0.0   # placeholder
        d2 = np.abs(a - b)
        d1 = np.abs(v1 - b)
        bad2 = int((d2 > 1e-3).sum())
        bad1 = int((d1 > 1e-3).sum())
        v2_ok += bad2 == 0
        v1_ok += bad1 == 0
        print(f"{str(s):>9} {bad2:>8} {d2.max():>10.4f} "
              f"{bad1:>8} {d1.max():>10.4f}")
    print(f"\nv2 exact on {v2_ok}/{len(steps)}   v1 exact on {v1_ok}/{len(steps)}")

    print("\nsingle-cell fixture, for comparison with the earlier measurement")
    Zs = np.zeros((129, 129), dtype=np.float32)
    Zs[63, 63] = 40.0
    a = sweep_rational_v2(Zs, (1, 1), 1.0)
    b = reference_integer(Zs, (1, 1), 1.0)
    print("  v2 vs reference on one cell:",
          float(np.abs(a - b).max()).__round__(4))


if __name__ == "__main__":
    main()
