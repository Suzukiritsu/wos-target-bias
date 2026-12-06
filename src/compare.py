"""Compare the exact predictions (results/predictions.json) with the Monte Carlo measurements
(results/measured_<rule>.json): z-scores per rule, mode and radius. Run: python src/compare.py"""
import json, os, sys
import numpy as np
here = os.path.join(os.path.dirname(__file__), "..", "results")
P = json.load(open(os.path.join(here, "predictions.json")))
R = np.array(P["radii"])
worst = 0
for name, p in P["rules"].items():
    f = os.path.join(here, f"measured_{name}.json")
    if not os.path.exists(f):
        continue
    m = json.load(open(f))
    pred = np.array(p["mean_output"])            # [k][i]
    mean = np.array(m["mean"]).T; se = np.array(m["se"]).T
    ok = se > 0                                   # k = 0 with no cut has zero spread (output is a_0 exactly)
    z = np.where(ok, (mean - pred) / np.where(ok, se, 1), 0.0)
    zc = (np.array(m["p_cut"]) - np.array(p["p_cut"])) / np.sqrt(np.maximum(np.array(p["p_cut"]) * (1 - np.array(p["p_cut"])), 1e-30) / m["N"])
    worst = max(worst, np.abs(z).max())
    print(f"{name:14s} max|z| over {z.size} (k, r) cells = {np.abs(z).max():.2f}; mean z = {z.mean():+.2f}; "
          f"p_cut max|z| = {np.abs(zc).max() if p['rule']['cap'] else 0:.2f}; mean steps/walk = {np.mean(m['steps']):.2f}")
    for i in [0, 7, 11, 15]:
        print("    r=%.3f  pred/r^k:" % R[i], " ".join("%.5f" % (pred[k, i] / R[i] ** k) for k in range(9)))
        print("            meas/r^k:", " ".join("%.5f" % (mean[k, i] / R[i] ** k) for k in range(9)), " p_cut=%.4f" % m["p_cut"][i])
for name, p in P.get("two_shell", {}).items():
    f = os.path.join(here, f"measured_{name}.json")
    if not os.path.exists(f):
        continue
    m = json.load(open(f))
    pred = np.array(p["mean_output"]); mean = np.array(m["mean"]).T; se = np.array(m["se"]).T
    ok = se > 0
    z = np.where(ok, (mean - pred) / np.where(ok, se, 1), 0.0)
    worst = max(worst, np.abs(z).max())
    print(f"{name:14s} (two-shell) max|z| over {z.size} cells = {np.abs(z).max():.2f}; mean z = {z.mean():+.2f}; "
          f"mean steps/walk = {np.mean(m['steps']):.2f}")
    for i in [7, 11, 15]:
        print("    r=%.3f  pred/r^k:" % R[i], " ".join("%.5f" % (pred[k, i] / R[i] ** k) for k in range(9)))
print("worst |z| =", round(worst, 2))
