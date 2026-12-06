"""3D check of the constant c = 1/2: walk on spheres in the unit ball, shell eps, output g at the nearest boundary
point. For a homogeneous harmonic polynomial u of degree l, the first-order prediction is
E[output] = (1 + l * eps / 2) u(x). Writes results/check_3d.json. Run: python src/check_3d.py"""
import json, os, sys
import numpy as np

HARM = {1: lambda p: p[:, 2],
        2: lambda p: p[:, 0] ** 2 - p[:, 1] ** 2,
        3: lambda p: p[:, 2] * (2 * p[:, 2] ** 2 - 3 * p[:, 0] ** 2 - 3 * p[:, 1] ** 2)}


def walk3(x0, eps, n, rng):
    p = np.tile(np.asarray(x0, float), (n, 1))
    alive = np.arange(n)
    while alive.size:
        d = 1 - np.linalg.norm(p[alive], axis=1)
        st = d < eps
        alive = alive[~st]
        if alive.size == 0:
            break
        v = rng.normal(size=(alive.size, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        p[alive] += (1 - np.linalg.norm(p[alive], axis=1))[:, None] * v
    return p / np.linalg.norm(p, axis=1, keepdims=True)


if __name__ == "__main__":
    rng = np.random.default_rng(20261203)
    x0 = np.array([[0.3, 0.2, 0.6]])
    out = {"x0": x0[0].tolist(), "rows": []}
    for eps in [0.02, 0.04]:
        acc = {l: [] for l in HARM}
        for rep in range(8):
            q = walk3(x0[0], eps, 1_000_000, rng)
            for l, f in HARM.items():
                acc[l].append(f(q).mean())
        for l, f in HARM.items():
            u = float(f(x0)[0]); v = np.array(acc[l])
            row = {"eps": eps, "l": l, "u": u, "ratio": float(v.mean() / u),
                   "ratio_se": float(v.std(ddof=1) / np.sqrt(len(v)) / abs(u)), "first_order": 1 + l * eps / 2}
            out["rows"].append(row)
            print(row, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "check_3d.json"), "w"), indent=1)
