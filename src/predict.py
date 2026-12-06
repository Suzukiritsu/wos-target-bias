"""Exact (deterministic) prediction of the mean one-walk target for every rule, mode k and grid radius.
Writes results/predictions.json. Run: python src/predict.py   (about 2 minutes on one core)"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import K, R, RULES, C2D
from exact_bias import ExactDisk, interp_grid

PATH = os.path.join(os.path.dirname(__file__), "..", "results", "predictions.json")
only = sys.argv[1:]                       # optional: rule names to (re)compute; the others are kept from the file
out = json.load(open(PATH)) if (only and os.path.exists(PATH)) else {"K": K, "radii": R.tolist(), "c2d": C2D, "rules": {}}
out["c2d"] = C2D
for name, rule in RULES.items():
    if only and name not in only:
        continue
    t0 = time.time()
    m = ExactDisk(rule, K, n_grid=3000)
    F = m.run()
    vals = interp_grid(m, F, R)                       # F_k(r_i): E[cos(k theta_out); not cut]
    surv = vals[0].copy()                              # P(not cut)
    mean_out = vals / surv[None, :] if (rule.cap is not None and rule.cut == "drop") else vals
    out["rules"][name] = {
        "rule": rule.__dict__,
        "mean_output": mean_out.tolist(),            # [k][i]: mean target for data cos(k theta) at (r_i, 0)
        "p_cut": (1 - surv).tolist() if rule.cap is not None else [0.0] * len(R),
        "first_order": [[(1 + C2D * k * rule.eps) * r ** k for r in R] for k in range(K + 1)],
        "seconds": round(time.time() - t0, 1),
    }
    print(name, "done in %.0fs" % (time.time() - t0), flush=True)
# two-shell corrected targets: mean = 2 T(eps) - T(2 eps)
from config import TWO_SHELL
out.setdefault("two_shell", {})
for name, (r1, r2, eps) in TWO_SHELL.items():
    if r1 in out["rules"] and r2 in out["rules"]:
        T1 = np.array(out["rules"][r1]["mean_output"]); T2 = np.array(out["rules"][r2]["mean_output"])
        out["two_shell"][name] = {"eps": eps, "from": [r1, r2], "mean_output": (2 * T1 - T2).tolist()}
os.makedirs(os.path.dirname(PATH), exist_ok=True)
with open(PATH, "w") as f:
    json.dump(out, f, indent=1)
