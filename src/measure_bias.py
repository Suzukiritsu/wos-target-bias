"""Monte Carlo measurement of the mean one-walk target (the check of predict.py).
For each rule and grid radius r_i, run N walks from (r_i, 0) and record, for every mode k, the mean of cos(k theta)
over the walks the rule keeps (cut walks dropped, or counted as 0), with its standard error, plus the mean number
of steps per walk. Writes results/measured_<rule>.json. Run: python src/measure_bias.py RULE [N] [SEED]"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import K, R, RULES, TWO_SHELL
from wos_disk import walk, walk_two

name = sys.argv[1]
N = int(float(sys.argv[2])) if len(sys.argv) > 2 else 4_000_000
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261203
two = name in TWO_SHELL
rule = None if two else RULES[name]
rng = np.random.default_rng([seed, (list(RULES) + list(TWO_SHELL)).index(name)])
chunk = 250_000
res = {"rule": ({"two_shell": True, "eps": TWO_SHELL[name][2]} if two else rule.__dict__), "N": N, "seed": seed, "radii": R.tolist(), "mean": [], "se": [], "steps": [], "p_cut": []}
t0 = time.time()
for r0 in R:
    s1 = np.zeros(K + 1); s2 = np.zeros(K + 1); nkeep = 0; nsteps = 0; ncut = 0; ntot = 0
    for c in range(0, N, chunk):
        n = min(chunk, N - c)
        if two:
            th, th2, st = walk_two(np.tile([r0, 0.0], (n, 1)), TWO_SHELL[name][2], rng)
            cut = np.zeros(n, dtype=bool)
            kk = np.arange(K + 1)[:, None]
            v = 2 * np.cos(kk * th[None, :]) - np.cos(kk * th2[None, :])
        else:
            th, st, cut = walk(np.tile([r0, 0.0], (n, 1)), rule, rng)
            v = np.cos(np.arange(K + 1)[:, None] * th[None, :])        # (K+1, n)
        if (not two) and rule.cap is not None and rule.cut == "drop":
            v = v[:, ~cut]
        elif (not two) and rule.cap is not None:
            v[:, cut] = 0.0
        s1 += v.sum(1); s2 += (v ** 2).sum(1); nkeep += v.shape[1]
        nsteps += st.sum(); ncut += cut.sum(); ntot += n
    mean = s1 / nkeep
    var = s2 / nkeep - mean ** 2
    res["mean"].append(mean.tolist()); res["se"].append(np.sqrt(var / nkeep).tolist())
    res["steps"].append(nsteps / ntot); res["p_cut"].append(ncut / ntot)
    print(name, "r=%.4f done %.0fs" % (r0, time.time() - t0), flush=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), "..", "results", f"measured_{name}.json"), "w") as f:
    json.dump(res, f, indent=1)
