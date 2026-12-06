"""Summarise the training runs: for each learner, target type and budget, the mean and spread over seeds of the test
error against the exact solution, next to the predicted bias floor (the error of the mean-target operator), and,
from the saved predictions, the distance of the trained operator to that mean-target operator.
Writes results/train_summary.json and prints a Markdown table. Run: python src/analyze_train.py"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import K, R, TH, NR, NTH
from data import coeffs, exact_on_grid, rel_l2

HERE = os.path.join(os.path.dirname(__file__), "..", "results")
P = json.load(open(os.path.join(HERE, "predictions.json")))
FLOOR_RULE = {"a_wosno": "a_wosno", "a_wosno_zero": "a_wosno_zero", "b_fine": "b_fine", "shell_1e-2": "shell_1e-2",
              "shell_2e-2": "shell_2e-2", "c4": "shell_1e-3", "c25": "shell_1e-3", "d25": "shell_1e-3",
              "two_1e-2": "two_1e-2", "two_2e-2": "two_2e-2"}
ta, tb = coeffs(np.random.default_rng(12345), 256)
u = exact_on_grid(ta, tb)
k = np.arange(K + 1)
cth, sth = np.cos(TH[:, None] * k), np.sin(TH[:, None] * k)


def mean_target(rule):
    T = np.array(P["two_shell"][rule]["mean_output"]) if rule in P.get("two_shell", {}) else np.array(P["rules"][rule]["mean_output"])
    return np.einsum("nk,ki,jk->nij", ta, T, cth) + np.einsum("nk,ki,jk->nij", tb, T, sth)


MT = {r: mean_target(r) for r in set(FLOOR_RULE.values()) if r in P["rules"] or r in P.get("two_shell", {})}
rows = {}
for d in ["train", "train_long"]:
    for f in glob.glob(os.path.join(HERE, d, "*.json")):
        s = json.load(open(f))
        key = (s["learner"] + ("_long" if d == "train_long" else ""), s["arm"], s["budget"])
        npz = f[:-5] + ".npz"
        to_mean = np.nan
        fr = FLOOR_RULE.get(s["arm"])
        if s["learner"] == "exact" and fr in MT:
            from learners import features
            w = np.array(s["weights"])
            pred = np.einsum("njk,ki->nij", features(ta, tb), w)
            to_mean = float(rel_l2(pred, MT[fr]).mean())
        elif os.path.exists(npz) and fr in MT:
            pred = np.load(npz)["pred"].astype(float)
            to_mean = float(rel_l2(pred, MT[fr]).mean()) if fr in MT else np.nan
        rows.setdefault(key, []).append((s["test_rel_l2_mean"], to_mean, s["seed"], s.get("test_rel_l2_mean_bestval", np.nan)))
out = []
for (L, arm, B), v in sorted(rows.items()):
    e = np.array([x[0] for x in v]); m = np.array([x[1] for x in v]); eb = np.array([x[3] for x in v], float)
    fr = FLOOR_RULE.get(arm)
    floor = float(rel_l2(MT[fr], u).mean()) if fr in MT else np.nan
    out.append({"learner": L, "arm": arm, "budget": B, "n_seeds": len(v), "err_mean": float(e.mean()),
                "err_sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0, "floor": floor,
                "to_mean_target": float(np.nanmean(m)) if np.isfinite(m).any() else None,
                "err_bestval_mean": float(np.nanmean(eb)) if np.isfinite(eb).any() else None})
json.dump(out, open(os.path.join(HERE, "train_summary.json"), "w"), indent=1)
print("| learner | target type | budget | seeds | test error (mean ± sd) | predicted floor | distance to mean-target operator |")
print("|---|---|---|---|---|---|---|")
for o in out:
    tm = "" if o["to_mean_target"] is None else f"{100*o['to_mean_target']:.2f}%"
    print(f"| {o['learner']} | {o['arm']} | {o['budget']:.0e} | {o['n_seeds']} | {100*o['err_mean']:.2f}% ± {100*o['err_sd']:.2f} | "
          f"{100*o['floor']:.3f}% | {tm} |")
