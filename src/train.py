"""Train one operator on one target type at one walk-step budget, and score it against the exact solution.

python src/train.py --learner {exact,fno} --arm ARM --budget B --seed S [--steps 2000]
ARM: a rule name from config.RULES (fixed targets), or c4 / c25 (cut after m steps, closed with the operator's own
value), or d25 (c25 plus the Rhee-Glynn continuation, p = 0.9). Writes results/train/<learner>_<arm>_<B>_s<S>.npz
with the test predictions, and a one-line JSON summary next to it.
"""
import argparse, copy, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import K, NR, NTH, R, TH, RULES, TWO_SHELL
from data import coeffs, g_at, grid_points, make_targets, make_targets_two, exact_on_grid, rel_l2
from learners import ExactLearner, features, fno_inputs, fno_model
from closure import closure_walks
from scipy.interpolate import CubicSpline

TEST_SEED = 12345
N_TEST = 256
EPS_CLOSURE = 1e-3
KNOTS = np.concatenate([[0.0], R, [1.0]])              # radii used to interpolate an operator off the grid
NPTS = NR * NTH


def spline_basis(r):
    """Natural cubic spline weights over KNOTS for each radius in r: (len(r), NR+2)."""
    return CubicSpline(KNOTS, np.eye(KNOTS.size), bc_type="natural")(r)


def closure_data(arm, budget, rng, chunk=100):
    m = int(arm[1:])
    p_cont = 0.9 if arm.startswith("d") else 0.0
    pts = grid_points().reshape(-1, 2)
    A, B, recs, used, n0 = [], [], [], 0, 0
    while used < budget:
        rec, st = closure_walks(np.tile(pts, (chunk, 1)), EPS_CLOSURE, m, p_cont, rng)
        per_inst = st.reshape(chunk, NPTS).sum(1)
        csum = used + np.cumsum(per_inst)
        n_take = int(np.searchsorted(csum, budget) + 1) if csum[-1] >= budget else chunk
        n_take = min(n_take, chunk)
        keep = rec["wid"] < n_take * NPTS
        rec = {k: v[keep] for k, v in rec.items()}
        rec["wid"] = rec["wid"] + n0 * NPTS
        a, b = coeffs(rng, n_take)
        A.append(a); B.append(b); recs.append(rec)
        used = int(csum[n_take - 1]); n0 += n_take
    rec = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    order = np.argsort(rec["wid"], kind="stable")
    rec = {k: v[order] for k, v in rec.items()}
    a, b = np.concatenate(A), np.concatenate(B)
    inst = rec["wid"] // NPTS
    rec["start"] = np.searchsorted(inst, np.arange(a.shape[0] + 1))
    ex = rec["is_exit"].astype(bool)
    rec["gval"] = np.zeros(rec["wid"].size)
    rec["gval"][ex] = g_at(a[inst[ex]], b[inst[ex]], rec["th"][ex][:, None, None])[:, 0, 0] if ex.any() else 0
    rec["r"] = np.clip(rec["r"], 0, 1).astype(np.float32); rec["th"] = rec["th"].astype(np.float32)
    rec["coef"] = rec["coef"].astype(np.float32)
    return a, b, rec, used


def assemble(rec, lo, hi, values, n_inst):
    """targets (n_inst, NR*NTH) for instances lo..hi-1 from closure values of the non-exit records."""
    s, e = rec["start"][lo], rec["start"][hi]
    v = np.where(rec["is_exit"][s:e], rec["gval"][s:e], values)
    y = np.zeros(n_inst * NPTS)
    np.add.at(y, rec["wid"][s:e] - lo * NPTS, rec["coef"][s:e] * v)
    return y.reshape(n_inst, NR, NTH)


def exact_closure_values(w, a, b, rec, lo, hi):
    """Exact learner's value at the records' points: sum_k W_k(r) feat_k(theta) with W through the knots."""
    s, e = rec["start"][lo], rec["start"][hi]
    Wk = np.concatenate([np.eye(K + 1)[:, :1], w, np.ones((K + 1, 1))], 1)       # (K+1, NR+2): W_k(0)=delta_k0
    spl = CubicSpline(KNOTS, Wk.T, bc_type="natural")                            # W_k(r) for all k at once
    out = np.empty(e - s)
    k = np.arange(K + 1)
    for c0 in range(s, e, 1_000_000):
        c1 = min(e, c0 + 1_000_000)
        Wr = spl(rec["r"][c0:c1].astype(float))                                  # (nrec, K+1)
        inst = rec["wid"][c0:c1] // NPTS
        th = rec["th"][c0:c1].astype(float)[:, None]
        f = a[inst] * np.cos(th * k) + b[inst] * np.sin(th * k)
        out[c0 - s:c1 - s] = (Wr * f).sum(1)
    return out


def grid_closure_values(pred, a, b, rec, lo, hi):
    """Operator values at the records' points from its grid prediction pred (n, NR, NTH): Fourier interpolation
    in theta, natural cubic spline in r through r = 0 (the predicted mean of the innermost ring) and r = 1 (g)."""
    s, e = rec["start"][lo], rec["start"][hi]
    n = pred.shape[0]
    C = np.fft.rfft(pred, axis=2) / NTH                                          # (n, NR, 33)
    C0 = np.zeros((n, 1, C.shape[2]), complex); C0[:, 0, 0] = C[:, 0, 0]
    k = np.arange(K + 1)
    Cg = np.zeros((n, 1, C.shape[2]), complex)
    Cg[:, 0, :K + 1] = (a - 1j * b) / 2; Cg[:, 0, 0] = a[:, 0]
    Call = np.concatenate([C0, C, Cg], 1)                                        # (n, NR+2, 33)
    inst = rec["wid"][s:e] // NPTS - lo
    th = rec["th"][s:e]
    kk = np.arange(C.shape[2])
    mult = np.where(kk == 0, 1.0, 2.0); mult[-1] = 1.0 if NTH % 2 == 0 else 2.0
    out = np.empty(e - s)
    for c0 in range(0, e - s, 200000):
        c1 = min(e - s, c0 + 200000)
        basis = spline_basis(rec["r"][s + c0:s + c1].astype(float))
        Cr = np.einsum("pj,pjq->pq", basis, Call[inst[c0:c1]])
        out[c0:c1] = (mult * (Cr * np.exp(1j * th[c0:c1, None] * kk)).real).sum(1)
    return out


def fit_exact(arm, a, b, y=None, rec=None, rounds=200, tol=1e-12):
    L = ExactLearner()
    if rec is None:
        return L.fit(a, b, y), 0
    L.w = np.zeros((K + 1, NR))
    for it in range(rounds):
        vals = exact_closure_values(L.w, a, b, rec, 0, a.shape[0])
        y = assemble(rec, 0, a.shape[0], vals, a.shape[0])
        w_old = L.w.copy()
        L.fit(a, b, y)
        if np.max(np.abs(L.w - w_old)) < tol:
            break
    return L, it + 1


def train_fno(a, b, y, rec, seed, steps, batch=16, lr=2e-3):
    import torch
    torch.set_num_threads(1)
    n = a.shape[0]
    rng = np.random.default_rng(seed + 999)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    model = fno_model(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = torch.tensor(fno_inputs(a, b))

    def targets(idx, pred_np):
        if rec is None:
            return y[idx]
        out = np.empty((idx.size, NR, NTH))
        for t, i in enumerate(idx):
            vals = grid_closure_values(pred_np[t:t + 1], a[i:i + 1], b[i:i + 1], rec, i, i + 1)
            out[t] = assemble(rec, i, i + 1, vals, 1)[0]
        return out

    def loss_on(idx, pred):
        tgt = torch.tensor(targets(idx, pred.detach().numpy()[:, 0]), dtype=torch.float32)
        mask = ~torch.isnan(tgt)
        d = (pred[:, 0] - torch.nan_to_num(tgt)) * mask
        return (d ** 2).sum() / mask.sum().clamp(min=1)

    best, best_state, hist = np.inf, None, []
    for step in range(steps):
        idx = tr[rng.integers(0, tr.size, batch)]
        opt.zero_grad()
        loss = loss_on(idx, model(X[idx]))
        loss.backward(); opt.step(); sched.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                vl = float(np.mean([loss_on(val[j:j + 64], model(X[val[j:j + 64]])).item() for j in range(0, val.size, 64)]))
            hist.append([step + 1, float(loss.item()), vl])
            if vl < best:
                best = vl; best_state = copy.deepcopy(model.state_dict())
    final_state = copy.deepcopy(model.state_dict())
    return model, hist, final_state, best_state


def _small(x):
    """float16 storage when it can hold the values; float32 otherwise (a diverged run overflows float16)."""
    return x.astype(np.float16) if np.all(np.isfinite(x)) and np.abs(x).max() < 6.0e4 else x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--budget", type=float, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "train"))
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng([args.seed, int(args.budget), sum(map(ord, args.arm))])
    rec, y = None, None
    if args.arm in RULES:
        a, b, y, used = make_targets(RULES[args.arm], int(args.budget), rng)
    elif args.arm in TWO_SHELL:
        a, b, y, used = make_targets_two(TWO_SHELL[args.arm][2], int(args.budget), rng)
    else:
        a, b, rec, used = closure_data(args.arm, int(args.budget), rng)
    t_data = time.time() - t0
    ta, tb = coeffs(np.random.default_rng(TEST_SEED), N_TEST)
    u = exact_on_grid(ta, tb)
    info = {}
    if args.learner == "exact":
        L, rounds = fit_exact(args.arm, a, b, y, rec)
        pred = L.predict(ta, tb)
        info = {"weights": L.w.tolist(), "rounds": rounds}
    else:
        import torch
        model, hist, final_state, best_state = train_fno(a, b, y, rec, args.seed, args.steps)

        def predict_with(state):
            model.load_state_dict(state)
            with torch.no_grad():
                return np.concatenate([model(torch.tensor(fno_inputs(ta[j:j + 64], tb[j:j + 64]))).numpy()[:, 0]
                                       for j in range(0, N_TEST, 64)])
        # primary result: the final model (a validation loss on noisy targets cannot rank checkpoints reliably);
        # the checkpoint with the lowest validation loss is kept as a secondary result
        pred_best = predict_with(best_state)
        pred = predict_with(final_state)
        err_best = rel_l2(pred_best, u)
        info = {"history": hist, "test_rel_l2_mean_bestval": float(err_best.mean()),
                "bestval_step": int(min(hist, key=lambda x: x[2])[0])}
    err = rel_l2(pred, u)
    if args.arm in RULES:
        rule_info = RULES[args.arm].__dict__
    elif args.arm in TWO_SHELL:
        rule_info = {"two_shell": True, "eps": TWO_SHELL[args.arm][2], "arm": args.arm}
    else:
        rule_info = {"eps": EPS_CLOSURE, "arm": args.arm}
    summ = {"learner": args.learner, "arm": args.arm, "rule": rule_info, "budget": int(args.budget), "seed": args.seed,
            "steps_used": used, "n_instances": int(a.shape[0]), "test_rel_l2_mean": float(err.mean()),
            "test_rel_l2_median": float(np.median(err)), "seconds_data": round(t_data, 1),
            "seconds_total": round(time.time() - t0, 1), **info}
    os.makedirs(args.out, exist_ok=True)
    stem = f"{args.learner}_{args.arm}_{int(args.budget):.0e}_s{args.seed}".replace("+", "")
    if args.learner == "fno":
        np.savez_compressed(os.path.join(args.out, stem + ".npz"), pred=_small(pred), pred_bestval=_small(pred_best))
    else:
        np.savez_compressed(os.path.join(args.out, stem + ".npz"), pred=pred.astype(np.float32))
    with open(os.path.join(args.out, stem + ".json"), "w") as f:
        json.dump(summ, f)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("weights", "history", "rule")}))


if __name__ == "__main__":
    main()
