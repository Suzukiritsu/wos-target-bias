"""Monte Carlo walk on spheres in the unit disk (the measurement side of the probe).

walk(points, rule, rng) runs one walk from each start point and returns the angle of the boundary point the walk
returns (nearest boundary point of the stopping position), the number of steps, and a flag for walks cut by the
cap. Boundary data enter only through the returned angle, so one set of walks serves every Fourier mode.
"""
import numpy as np

from rules import Rule


def walk(points, rule: Rule, rng, record_depth=False):
    p = np.array(points, dtype=float, copy=True)          # (n, 2)
    n = p.shape[0]
    steps = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    cut = np.zeros(n, dtype=bool)
    depth = np.full(n, np.nan)
    d = 1.0 - np.hypot(p[:, 0], p[:, 1])
    stop = d <= rule.eps
    done |= stop
    depth[stop] = d[stop]
    j = 0
    alive = np.flatnonzero(~done)
    while alive.size:
        if rule.cap is not None and j >= rule.cap:
            cut[alive] = True
            steps[alive] += 1          # the code samples one more step before it abandons the walk
            break
        s = rule.radius_factor(j)
        rad = s * (1.0 - np.hypot(p[alive, 0], p[alive, 1]))
        phi = rng.uniform(0.0, 2.0 * np.pi, alive.size)
        p[alive, 0] += rad * np.cos(phi)
        p[alive, 1] += rad * np.sin(phi)
        steps[alive] += 1
        d = 1.0 - np.hypot(p[alive, 0], p[alive, 1])
        st = d <= rule.eps
        depth[alive[st]] = d[st]
        alive = alive[~st]
        j += 1
    theta = np.arctan2(p[:, 1], p[:, 0])
    if record_depth:
        return theta, steps, cut, depth
    return theta, steps, cut


def walk_two(points, eps, rng):
    """Plain walk on spheres (maximal spheres, no cap) that stops at distance <= eps from the unit circle and also
    records the angle at its first visit to distance <= 2*eps (the two-shell correction). Returns
    (theta at the eps stop, theta at the first 2*eps visit, steps). The 2*eps visit comes at or before the stop, so
    it costs no extra steps."""
    p = np.array(points, dtype=float, copy=True)
    n = p.shape[0]
    steps = np.zeros(n, dtype=np.int64)
    th2 = np.full(n, np.nan)
    d = 1.0 - np.hypot(p[:, 0], p[:, 1])
    first2 = d <= 2 * eps
    th2[first2] = np.arctan2(p[first2, 1], p[first2, 0])
    alive = np.flatnonzero(d > eps)
    while alive.size:
        rad = 1.0 - np.hypot(p[alive, 0], p[alive, 1])
        phi = rng.uniform(0.0, 2.0 * np.pi, alive.size)
        p[alive, 0] += rad * np.cos(phi)
        p[alive, 1] += rad * np.sin(phi)
        steps[alive] += 1
        d = 1.0 - np.hypot(p[alive, 0], p[alive, 1])
        new2 = np.isnan(th2[alive]) & (d <= 2 * eps)
        idx = alive[new2]
        th2[idx] = np.arctan2(p[idx, 1], p[idx, 0])
        alive = alive[d > eps]
    th1 = np.arctan2(p[:, 1], p[:, 0])
    return th1, th2, steps
