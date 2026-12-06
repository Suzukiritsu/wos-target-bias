"""Predicted bias floor of each rule: the relative L2 error (area-weighted, mean over test instances) of the
mean-target operator a_0 T_0 + sum_k T_k(r)(a_k cos + b_k sin) against the exact solution, from predictions.json.
Also the floor split by mode. Run: python src/bias_floor.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from config import K, R, TH
from data import coeffs, exact_on_grid, rel_l2
P = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results", "predictions.json")))
rng = np.random.default_rng(12345)
a, b = coeffs(rng, 256)
u = exact_on_grid(a, b)
k = np.arange(K + 1)
out = {}
for name, p in P["rules"].items():
    T = np.array(p["mean_output"])                     # (K+1, NR)
    c, s = np.cos(TH[:, None] * k), np.sin(TH[:, None] * k)
    v = np.einsum("nk,ki,jk->nij", a, T, c) + np.einsum("nk,ki,jk->nij", b, T, s)
    e = rel_l2(v, u)
    out[name] = float(e.mean())
    print(f"{name:14s} bias floor (mean rel L2) = {e.mean():.2e}   median {np.median(e):.2e}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "bias_floor.json"), "w"), indent=1)

# WoS-NO's own 2D data (paper section 4.1 with the code's scaling): g = b0 + (b1 cos + b2 sin + b3 cos2 + b4 sin2)/4,
# b ~ U(-1, 1), in the unit disk without source term. Mean squared error of the mean target (area-weighted over
# the grid), to set against the paper's reported MSE of 8.2e-4.
rng = np.random.default_rng(54321)
n = 4096
aw = np.zeros((n, K + 1)); bw = np.zeros((n, K + 1))
bb = rng.uniform(-1, 1, size=(n, 5))
aw[:, 0] = bb[:, 0]; aw[:, 1] = bb[:, 1] / 4; bw[:, 1] = bb[:, 2] / 4; aw[:, 2] = bb[:, 3] / 4; bw[:, 2] = bb[:, 4] / 4
uw = exact_on_grid(aw, bw)
wts = R[None, :, None] / R.sum() / len(TH)
print("WoS-NO's own data (degree 2, unit disk, no source):")
for name in ["a_wosno", "a_wosno_zero", "b_fine"]:
    T = np.array(P["rules"][name]["mean_output"])
    c, s = np.cos(TH[:, None] * k), np.sin(TH[:, None] * k)
    v = np.einsum("nk,ki,jk->nij", aw, T, c) + np.einsum("nk,ki,jk->nij", bw, T, s)
    mse = (wts * (v - uw) ** 2).sum((1, 2))
    out["wosno_data_mse_" + name] = float(mse.mean())
    print(f"  {name:14s} MSE of the mean target = {mse.mean():.2e} (paper's reported test MSE 8.2e-4); "
          f"rel L2 = {rel_l2(v, uw).mean():.2e}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "bias_floor.json"), "w"), indent=1)
