"""Walks for target types (c) and (d): cut after m steps and closed with the operator's own value.

(c) target = g(exit) if the walk stops within m steps, else u_hat(x_m).
(d) the same, plus a randomly truncated, reweighted continuation (Rhee and Glynn 2015): after step m the walk
    goes on step by step, each further step taken with probability p, and with N the last step taken and
    Y_n = g(exit) if the walk stopped by step n, else u_hat(x_n),
        Z = Y_m + sum_{n=m+1}^{min(N, tau)} (Y_n - Y_{n-1}) / p^(n-m),
    which has mean E[Y_inf] (the uncapped walk with shell eps) for any bounded u_hat.
Each target is stored as a linear combination of known boundary values and values of u_hat at recorded points:
target = sum_j coef_j * (g(angle_j) if is_exit_j else u_hat(r_j, th_j)).
"""
import numpy as np


def closure_walks(points, eps, m, p_cont, rng):
    """points (n,2). Returns dict of flat arrays (wid, coef, is_exit, r, th) and the steps of each walk."""
    n = points.shape[0]
    p = points.astype(float).copy()
    alive = np.arange(n)
    steps = np.zeros(n, dtype=np.int64)
    recs = {"wid": [], "coef": [], "is_exit": [], "r": [], "th": []}

    def add(w, c, ex, pts):
        recs["wid"].append(w); recs["coef"].append(c); recs["is_exit"].append(np.full(w.size, ex))
        recs["r"].append(np.hypot(pts[:, 0], pts[:, 1])); recs["th"].append(np.arctan2(pts[:, 1], pts[:, 0]))

    d = 1 - np.hypot(p[:, 0], p[:, 1])
    st = d <= eps
    add(alive[st], np.ones(st.sum()), True, p[alive[st]])
    alive = alive[~st]
    for j in range(m):
        if alive.size == 0:
            break
        rad = 1 - np.hypot(p[alive, 0], p[alive, 1])
        ph = rng.uniform(0, 2 * np.pi, alive.size)
        p[alive] += rad[:, None] * np.stack([np.cos(ph), np.sin(ph)], 1)
        steps[alive] += 1
        d = 1 - np.hypot(p[alive, 0], p[alive, 1])
        st = d <= eps
        add(alive[st], np.ones(st.sum()), True, p[alive[st]])
        alive = alive[~st]
    # walks alive after m steps: Y_m = u_hat(x_m)
    add(alive, np.ones(alive.size), False, p[alive])
    if p_cont <= 0 or alive.size == 0:
        return _cat(recs), steps
    # continuation: Z = Y_m + sum_n (Y_n - Y_{n-1}) / p^(n-m)
    weight = np.ones(alive.size)                      # 1 / p^(n-m) for the next n
    while alive.size:
        go = rng.uniform(size=alive.size) < p_cont
        alive, weight = alive[go], weight[go] / p_cont
        if alive.size == 0:
            break
        # -Y_{n-1}/p^(n-m): u_hat at the current point
        add(alive, -weight, False, p[alive])
        rad = 1 - np.hypot(p[alive, 0], p[alive, 1])
        ph = rng.uniform(0, 2 * np.pi, alive.size)
        p[alive] += rad[:, None] * np.stack([np.cos(ph), np.sin(ph)], 1)
        steps[alive] += 1
        d = 1 - np.hypot(p[alive, 0], p[alive, 1])
        st = d <= eps
        add(alive[st], weight[st], True, p[alive[st]])          # +g(exit)/p^(n-m)
        add(alive[~st], weight[~st], False, p[alive[~st]])      # +u_hat(x_n)/p^(n-m)
        alive, weight = alive[~st], weight[~st]
    return _cat(recs), steps


def _cat(recs):
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in recs.items()}
