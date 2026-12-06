"""Training and test data at a fixed budget of walk steps.

An instance is a coefficient vector (a_0..a_K, b_1..b_K) ~ U(-1, 1). Its targets are one walk from each of the
NR x NTH grid points; the target of a point is g(exit angle), NaN for a dropped cut walk, 0 for a zero-scored one.
Instances are added until the total number of steps reaches the budget. Walks do not depend on g, so they are
simulated in bulk and g is applied afterwards.
"""
import numpy as np

from config import K, NR, NTH, R, TH
from wos_disk import walk, walk_two


def coeffs(rng, n):
    a = rng.uniform(-1, 1, size=(n, K + 1))
    b = rng.uniform(-1, 1, size=(n, K + 1))
    b[:, 0] = 0.0
    return a, b


def g_at(a, b, theta):
    """g of instance n at angles theta[n, ...]."""
    k = np.arange(K + 1)
    ang = theta[..., None] * k
    return (a[:, None, None, :] * np.cos(ang)).sum(-1) + (b[:, None, None, :] * np.sin(ang)).sum(-1)


def grid_points():
    rr, tt = np.meshgrid(R, TH, indexing="ij")              # (NR, NTH)
    return np.stack([rr * np.cos(tt), rr * np.sin(tt)], -1)  # (NR, NTH, 2)


def make_targets(rule, budget, rng, chunk_inst=200):
    """Return a (n,K+1), b (n,K+1), targets (n,NR,NTH) with NaN for dropped walks, steps used."""
    pts = grid_points().reshape(-1, 2)
    A, Bc, Y = [], [], []
    used = 0
    while used < budget:
        th, st, cut = walk(np.tile(pts, (chunk_inst, 1)), rule, rng)
        th = th.reshape(chunk_inst, NR, NTH); st = st.reshape(chunk_inst, -1); cut = cut.reshape(chunk_inst, NR, NTH)
        csum = used + np.cumsum(st.sum(1))
        n_take = int(np.searchsorted(csum, budget) + 1) if csum[-1] >= budget else chunk_inst
        n_take = min(n_take, chunk_inst)
        a, b = coeffs(rng, n_take)
        y = g_at(a, b, th[:n_take])
        if rule.cap is not None:
            y = np.where(cut[:n_take], np.nan if rule.cut == "drop" else 0.0, y)
        A.append(a); Bc.append(b); Y.append(y)
        used = csum[n_take - 1]
    return np.concatenate(A), np.concatenate(Bc), np.concatenate(Y), int(used)


def exact_on_grid(a, b):
    k = np.arange(K + 1)
    rk = R[:, None] ** k                                     # (NR, K+1)
    c = np.cos(TH[:, None] * k); s = np.sin(TH[:, None] * k) # (NTH, K+1)
    return np.einsum("nk,ik,jk->nij", a, rk, c) + np.einsum("nk,ik,jk->nij", b, rk, s)


def rel_l2(pred, u):
    w = R[None, :, None]
    return np.sqrt((w * (pred - u) ** 2).sum((1, 2)) / (w * u ** 2).sum((1, 2)))


def make_targets_two(eps, budget, rng, chunk_inst=200):
    """Two-shell corrected targets 2 g(theta_eps) - g(theta_2eps): one walk per grid point, steps counted as for the
    plain eps shell (the 2 eps visit is on the way)."""
    pts = grid_points().reshape(-1, 2)
    A, Bc, Y = [], [], []
    used = 0
    while used < budget:
        th1, th2, st = walk_two(np.tile(pts, (chunk_inst, 1)), eps, rng)
        th1 = th1.reshape(chunk_inst, NR, NTH); th2 = th2.reshape(chunk_inst, NR, NTH); st = st.reshape(chunk_inst, -1)
        csum = used + np.cumsum(st.sum(1))
        n_take = int(np.searchsorted(csum, budget) + 1) if csum[-1] >= budget else chunk_inst
        n_take = min(n_take, chunk_inst)
        a, b = coeffs(rng, n_take)
        y = 2 * g_at(a, b, th1[:n_take]) - g_at(a, b, th2[:n_take])
        A.append(a); Bc.append(b); Y.append(y)
        used = csum[n_take - 1]
    return np.concatenate(A), np.concatenate(Bc), np.concatenate(Y), int(used)
