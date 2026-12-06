#!/usr/bin/env python3
"""Independent checker for the claims C1-C5 of PROBLEM.md.

Written from PROBLEM.md alone (not from the probe's code). Python 3 with numpy, scipy and mpmath.

Run (one core, lowest priority):
    OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python verify.py           # full run, a few minutes
    OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python verify.py --quick   # smaller Monte Carlo, for testing only

What each check does
  C1  The constant c of PROBLEM.md section 2, from its definition, by a deterministic method that does not use
      the series formula: the mean final depth G(x) of the half-plane chain started at log-height x is the
      solution of a linear integral equation, solved by a Nystrom method (piecewise Chebyshev in x,
      Gauss-Legendre in the uniform variable of the step), and c = lim G(x). The same solver run with the 3D
      step law must return G = 1/2 everywhere, which validates it. The series formula quoted in PROBLEM.md is
      then evaluated separately (Mellin inversion along a vertical line) and compared. m(t): closed form,
      checked against direct quadrature; m(1) = 1 - 2/pi; monotonicity (proof by a likelihood-ratio argument,
      plus a numerical scan); the limit 1/3; the 3D uniform law (exact argument, Nystrom, simulation); and
      1/3 < c_2D < 1 - 2/pi. Monte Carlo of both chains as a rough sanity check.
  C2  The first-order formula as restated in PROBLEM.md: |T_k(r) - r^k (1 + c_2D k eps)| <= (k eps)^2 for the plain
      shells (s = 1, no cap), k >= 1 and every grid radius r >= 0.5, from results/predictions.json; targeted long
      simulations at r ~ 0.5 check the predictions there and the same bound on the simulated means. Information
      only: the relative form T_k/r^k - 1 - c k eps, and the effective constant of wosno_nocap (shrunk steps).
  C3  An own vectorised walk-on-spheres simulator of the rule definition of PROBLEM.md section 2, own seeds,
      8 radii per rule (smallest and largest included), all k = 0..8, compared with results/predictions.json
      (4 standard errors) and results/measured_<rule>.json (4 combined standard errors).
  C4  WoS-NO's 2D rule (a_wosno, a_wosno_zero): cut probabilities and the inflation of modes k = 1, 2, from the
      same simulation, against the predictions; plus any README quotes entered in README_QUOTES below (the
      checker was not allowed to read the README, so the list ships empty).
  C5  PROBLEM.md section 6: every test_rel_l2_mean / _median in results/train*/<learner>_<arm>_<budget>_s<seed>.json
      recomputed against the exact solution on the test set drawn from seed 12345, from the saved weights (exact
      learner) or from the .npz predictions (FNO; float16 allowed, its rounding effect is part of the tolerance);
      where an exact-learner .npz also exists, the weights must reproduce it; the budget-1e8 exact-learner weights
      (mean over seeds) are compared with the predicted mean targets T_k(r_i) of the arm's rule, with the noise
      level taken from the spread across seeds; the bias floors in results/bias_floor.json are recomputed.
  C6  PROBLEM.md section 7, the two-shell correction Z = 2 g(theta1) - g(theta2): (a) the stored two-shell means
      equal 2 T(eps) - T(2 eps) of the plain-shell predictions; an own simulation of the two-shell walk (8 radii,
      k = 0..8) against the stored means and results/measured_two_*.json, the same walks also checking the plain
      eps and 2 eps predictions (including the new rule shell_4e-2); (b) the quoted bias floors recomputed from the
      means, and the stated reason for the two_2e-2 overshoot; (c) the two-shell training runs, as in C5.
  Memory: walks are simulated in batches of 2^19, so the process stays near 100-200 MB.
"""
import glob
import json
import math
import os
import resource
import sys
import time

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import kolmogorov, loggamma

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
QUICK = "--quick" in sys.argv

# PROBLEM.md section 2, rule table: name -> (eps, s, n_s, N (None = no cap), cut)
RULES = {
    "a_wosno": (1e-3, 0.99, 11, 26, "drop"),
    "a_wosno_zero": (1e-3, 0.99, 11, 26, "zero"),
    "wosno_nocap": (1e-3, 0.99, 11, None, "drop"),
    "shell_1e-3": (1e-3, 1.0, 0, None, "drop"),
    "b_fine": (1e-5, 1.0, 0, None, "drop"),
    "shell_1e-2": (1e-2, 1.0, 0, None, "drop"),
    "shell_2e-2": (2e-2, 1.0, 0, None, "drop"),
}
PLAIN_SHELLS = ("b_fine", "shell_1e-3", "shell_1e-2", "shell_2e-2")   # s = 1, n_s = 0, no cap
ARM_RULE = {"c4": "shell_1e-3", "c25": "shell_1e-3", "d25": "shell_1e-3"}   # PROBLEM.md section 6
NR, KMAX = 16, 8
RADII = (np.arange(NR) + 0.5) / NR
SAMPLE_I = [0, 2, 5, 8, 10, 12, 14, 15]          # radius indices simulated in C3 (includes smallest and largest)
NWALK = (1 << 18) if QUICK else (1 << 22)        # walks per (rule, radius)
NSE = 4.0                                        # pass threshold in standard errors (PROBLEM.md C3)
CHUNK = 1 << 19                                  # walks per vectorised batch (keeps the process near 100 MB)
ZERO_SE_TOL = 1e-9                               # where the exact SE is 0 (T_0 = 1 under drop): numerical slack
CLAIM_C2D, CLAIM_C2D_TOL = 0.33993283, 1e-8      # PROBLEM.md C1

# C4: numbers quoted in the README, to be entered by someone who has read it, as strings so that the number of
# decimals fixes the rounding tolerance. Each entry: (rule, quantity, radius index i, "value"), where quantity is
# "p_cut", "infl_k" (= T_k(r_i)/r_i^k) or "mean_k" (= T_k(r_i)), k in 0..8. Example: ("a_wosno", "infl_1", 15, "1.0060").
README_QUOTES = [
    # entered by the main agent from README.md (results 2 and 3), 3 Dec 2026
    ("a_wosno", "p_cut", 15, "0.017"), ("a_wosno", "p_cut", 5, "0.028"),          # "1.7-2.8% of walks are cut"
    ("a_wosno", "infl_1", 15, "1.005"), ("a_wosno", "infl_1", 6, "1.013"),        # mode 1: 0.5-1.3% (r >= 0.4)
    ("a_wosno", "infl_2", 15, "1.008"), ("a_wosno", "infl_2", 6, "1.020"),        # mode 2: 0.8-2.0% (r >= 0.4)
    ("wosno_nocap", "infl_1", 15, "1.0004"), ("wosno_nocap", "infl_2", 15, "1.0008"),  # the shell alone: 0.04%, 0.08%
    ("shell_2e-2", "mean_8", 4, "-0.0040"),                                       # result 2: mode 8 at radius 0.28
]

SUMMARY = []
SKIPPED = []


def verdict(claim, ok, text):
    SUMMARY.append((claim, ok))
    print("%s: %s  %s" % (claim, "PASS" if ok else "FAIL", text))
    sys.stdout.flush()


def header(text):
    print("\n" + "=" * 100 + "\n" + text + "\n" + "=" * 100)
    sys.stdout.flush()


def try_load(path):
    """Read a JSON file that may be in the middle of being written; None if absent or unreadable."""
    if not os.path.exists(path):
        return None
    for _ in range(6):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            time.sleep(20)
    return None


def rule_matches(d, rule):
    """Does a rule dict from a result file ({eps, shrink, n_shrink, cap, cut}) equal a rule of PROBLEM.md?"""
    eps, s, ns, N, cutmode = rule
    if not isinstance(d, dict):
        return False
    try:
        ok = (abs(float(d.get("eps", -1)) - eps) < 1e-15 and abs(float(d.get("shrink", -1)) - s) < 1e-15 and
              int(d.get("n_shrink", -1)) == ns and d.get("cap") == N)
    except (TypeError, ValueError):
        return False
    if N is not None:
        return ok and d.get("cut") == cutmode
    return ok and d.get("cut") in (None, "drop", "-", "\u2013", "none")   # no cap: nothing is ever cut


def wait_for_inputs(max_minutes=40):
    """results/predictions.json and results/measured_<rule>.json are being regenerated: wait (checking every three
    minutes, up to max_minutes) until every rule of PROBLEM.md is present with its current parameters."""
    t0 = time.time()
    while True:
        pred = try_load(os.path.join(RES, "predictions.json"))
        pred_ok = {n: bool(pred) and n in pred.get("rules", {}) and rule_matches(pred["rules"][n].get("rule"), r)
                   for n, r in RULES.items()}
        meas = {n: try_load(os.path.join(RES, "measured_%s.json" % n)) for n in RULES}
        meas_ok = {n: m is not None and rule_matches(m.get("rule"), RULES[n]) for n, m in meas.items()}
        if all(pred_ok.values()) and all(meas_ok.values()):
            return pred, pred_ok, {n: meas[n] for n in RULES}
        waited = (time.time() - t0) / 60
        missing_p = [n for n in RULES if not pred_ok[n]]
        missing_m = [n for n in RULES if not meas_ok[n]]
        if waited > max_minutes:
            print("  gave up waiting after %.0f min; predictions missing or stale for %s; measurements for %s"
                  % (waited, missing_p, missing_m))
            return pred, pred_ok, {n: (meas[n] if meas_ok[n] else None) for n in RULES}
        print("  [%s] waiting for regenerated results: predictions not current for %s; measured files not current"
              " for %s" % (time.strftime("%H:%M"), missing_p, missing_m))
        sys.stdout.flush()
        time.sleep(180)


# ----------------------------------------------------------------------------------------------------------
# C1: the constant
# ----------------------------------------------------------------------------------------------------------
# Half-plane chain in log scale: x = log(h/eps), x_{n+1} = x_n + log U, stop at the first x < 0; the final
# depth is delta/eps = exp(x_final). U = Q(w) with w uniform on (0,1):
#   2D: U = 1 + sin(phi), phi uniform on [0, 2 pi)  has the same law as  U = 1 - cos(pi w)  (arcsine law on [0,2]);
#   3D: U = 1 + cos(theta) with cos(theta) uniform on [-1,1], i.e. U = 2 w.
# G(x) = E_x[delta/eps] solves G(x) = b(x) + int_{w: x + log Q(w) >= 0} G(x + log Q(w)) dw,
# b(x) = int_{w: Q(w) < e^{-x}} e^x Q(w) dw, and c = lim_{x -> inf} G(x).

def chain_kernel(dim):
    if dim == 2:
        Q = lambda w: 2.0 * np.sin(0.5 * np.pi * w) ** 2
        logQ = lambda w: math.log(2.0) + 2.0 * np.log(np.sin(0.5 * np.pi * w))
        Qinv = lambda u: (2.0 / np.pi) * np.arcsin(np.sqrt(np.minimum(u, 2.0) / 2.0))
    else:
        Q = lambda w: 2.0 * w
        logQ = lambda w: np.log(2.0 * w)
        Qinv = lambda u: np.minimum(u, 2.0) / 2.0
    return Q, logQ, Qinv


def cheb_lobatto(n):
    t = -np.cos(np.pi * np.arange(n + 1) / n)
    bw = np.ones(n + 1)
    bw[0] = bw[-1] = 0.5
    bw *= (-1.0) ** np.arange(n + 1)
    return t, bw


def lagrange_rows(t_nodes, bw, t):
    d = t[:, None] - t_nodes[None, :]
    hit = d == 0.0
    d[hit] = 1.0
    tmp = bw[None, :] / d
    L = tmp / tmp.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    if rows.any():
        L[rows] = hit[rows].astype(float)
    return L


def solve_chain(dim, X=60.0, width=1.0, n=12, m=20):
    """Nystrom solution of the integral equation for G on [0, X]; G(z) := G(X) for z > X."""
    Q, logQ, Qinv = chain_kernel(dim)
    P = int(round(X / width))
    edges = np.linspace(0.0, X, P + 1)
    tl, bw = cheb_lobatto(n)
    nodes = np.concatenate([edges[p] + (tl[:-1] + 1) * 0.5 * (edges[p + 1] - edges[p]) for p in range(P)] + [[X]])
    Nn = len(nodes)
    gx, gw = leggauss(m)
    K = np.zeros((Nn, Nn))
    b = np.zeros(Nn)
    ln2 = math.log(2.0)
    for i, x in enumerate(nodes):
        wstar = float(Qinv(np.exp(-x)))
        ww = 0.5 * wstar * (gx + 1)
        b[i] = 0.5 * wstar * np.sum(gw * np.exp(x) * Q(ww))
        ztop = x + ln2
        for p in range(P):
            a0, a1 = edges[p], edges[p + 1]
            if a0 >= ztop:
                break
            hi = min(a1, ztop)
            wl = float(Qinv(np.exp(a0 - x))) if a0 > 0 else wstar
            wh = float(Qinv(np.exp(hi - x))) if hi < ztop else 1.0
            if wh <= wl:
                continue
            ww = wl + 0.5 * (wh - wl) * (gx + 1)
            z = x + logQ(ww)
            t = np.clip(2.0 * (z - a0) / (a1 - a0) - 1.0, -1.0, 1.0)
            K[i, p * n:p * n + n + 1] += 0.5 * (wh - wl) * (gw[:, None] * lagrange_rows(tl, bw, t)).sum(axis=0)
        if ztop > X:
            K[i, Nn - 1] += 1.0 - float(Qinv(np.exp(X - x)))
    K *= -1.0
    K[np.diag_indices(Nn)] += 1.0                  # K := I - K in place (keeps memory down)
    G = np.linalg.solve(K, b)
    del K
    return nodes, G


def chain_interpolant(dim=2, X=60.0, width=1.0, n=12, m=20):
    """G as a function of t = h0/eps >= 1 (piecewise Chebyshev interpolation of the Nystrom solution)."""
    nodes, G = solve_chain(dim, X, width, n, m)
    tl, bw = cheb_lobatto(n)
    P = int(round(X / width))

    def G_of_t(t):
        x = min(max(math.log(t), 0.0), X)
        p = min(int(x / width), P - 1)
        tt = np.array([2.0 * (x - p * width) / width - 1.0])
        return float(lagrange_rows(tl, bw, tt)[0] @ G[p * n:p * n + n + 1])
    return G_of_t


def series_formula_value(sigma, Omega=4.0e4, m=32):
    """The quoted formula c = exp(-S)/|E log U|, S = sum_n E[min(P_n,1)]/n, evaluated by Mellin inversion:
    min(p,1) = (1/2 pi i) int_(sigma) p^s ds/(s(1-s)) (0<sigma<1), E[P_n^s] = M(s)^n, M(s) = E[U^s]
    = Gamma(2s+1)/(2^s Gamma(s+1)^2) for the arcsine law on [0,2]; sum_n M^n/n = -log(1-M), |M| < 1 on the line."""
    T = 2 * np.pi / math.log(2.0)
    edges = np.concatenate([[0.0, 0.25, 0.5, 1.0, 2.0, 4.0], np.arange(T, Omega + T, T)])
    gx, gw = leggauss(m)
    a, bb = edges[:-1], edges[1:]
    w = (0.5 * (bb - a))[:, None] * (gx[None, :] + 1) + a[:, None]
    wt = (0.5 * (bb - a))[:, None] * gw[None, :]
    s = sigma + 1j * w
    logM = loggamma(2 * s + 1) - s * math.log(2.0) - 2 * loggamma(s + 1)
    S = np.sum(wt * np.real(-np.log1p(-np.exp(logM)) / (s * (1 - s)))) / np.pi
    return math.exp(-S) / math.log(2.0), S


def m_closed(t):
    """m(t) = E[delta/eps | height t*eps before the last step] = t E[U | U < 1/t], arcsine law:
    with 1 - cos(th) = 1/t:  m = (th - sin th) / (th (1 - cos th))  (mpmath)."""
    t = mp.mpf(t)
    th = 2 * mp.asin(mp.sqrt(1 / (2 * t)))
    return (th - mp.sin(th)) / (th * (1 - mp.cos(th)))


def m_direct(t):
    """m(t) straight from the definition U = 1 + sin(phi): the event U < a = 1/t is phi in (pi+beta, 2pi-beta),
    beta = asin(1 - a); m = t * int (1+sin phi) dphi / (pi - 2 beta)."""
    t = mp.mpf(t)
    a = 1 / t
    beta = mp.asin(1 - a)
    num = mp.quad(lambda ph: 1 + mp.sin(ph), [mp.pi + beta, 3 * mp.pi / 2, 2 * mp.pi - beta])
    return t * num / (mp.pi - 2 * beta)


def m_numpy(t):
    t = np.asarray(t, float)
    th = 2 * np.arcsin(np.sqrt(1.0 / (2 * t)))
    small = th < 1e-3
    num = np.where(small, th ** 3 / 6 - th ** 5 / 120 + th ** 7 / 5040, th - np.sin(th))
    den = th * 2 * np.sin(0.5 * th) ** 2
    return num / den


def simulate_chain(dim, x0, nwalk, rng, chunk=CHUNK):
    """Monte Carlo of the chain from log-height x0; returns final depth delta/eps and the height/eps before
    the last step."""
    fin_all = np.empty(nwalk, np.float32)
    pre_all = np.empty(nwalk, np.float32)
    done = 0
    while done < nwalk:
        mm = min(chunk, nwalk - done)
        x = np.full(mm, float(x0))
        fin = fin_all[done:done + mm]
        pre = pre_all[done:done + mm]
        idx = np.arange(mm)
        while idx.size:
            u = rng.random(idx.size)
            if dim == 2:
                U = 2.0 * np.sin(np.pi * u + np.pi / 4) ** 2      # = 1 + sin(2 pi u), computed without cancellation
            else:
                U = 2.0 * u                                        # = 1 + cos(theta), cos(theta) uniform on [-1,1]
            with np.errstate(divide="ignore"):
                xn = x + np.log(U)
            ex = xn < 0
            if ex.any():
                fin[idx[ex]] = np.exp(xn[ex])
                pre[idx[ex]] = np.exp(x[ex])
            x, idx = xn[~ex], idx[~ex]
        done += mm
    return fin_all, pre_all


def check_c1():
    header("C1  The constant c (half-plane chain), m(t), the 3D law")
    mp.mp.dps = 50
    ok_all = True

    # (a) Nystrom from the definition; 3D first as validation (exact answer G = 1/2 for every start height).
    t0 = time.time()
    nodes3, G3 = solve_chain(3, X=40.0, width=1.0, n=12, m=20)
    err3 = float(np.max(np.abs(G3 - 0.5)))
    print("  Validation, 3D kernel: max_x |G(x) - 1/2| over %d nodes on [0, 40] = %.2e" % (len(G3), err3))
    ok = err3 < 1e-10
    ok_all &= ok
    configs = [(40.0, 1.0, 10, 16), (60.0, 1.0, 12, 20), (40.0, 0.5, 14, 24), (60.0, 1.0, 16, 24)]
    cvals = []
    for (X, width, n, mq) in configs:
        nodes, G = solve_chain(2, X, width, n, mq)
        half = nodes >= X / 2
        c_est = float(np.mean(G[half]))
        flat = float(np.max(np.abs(G[half] - c_est)))
        cvals.append(c_est)
        sel = [int(np.argmin(np.abs(nodes - v))) for v in (0.0, 1.0, 2.0, 5.0, 10.0, 15.0)]
        print("  2D Nystrom X=%-3g panel=%-3g degree=%-2d gauss=%-2d: c = %.13f (plateau spread on [X/2,X] %.1e);"
              " G(t=e^x) at x=0,1,2,5,10,15: %s" % (X, width, n, mq, c_est, flat,
                                                   ", ".join("%.10f" % G[s] for s in sel)))
    c2d = float(np.median(cvals))
    acc = float(np.max(np.abs(np.array(cvals) - c2d)))
    print("  c_2D (definition, Nystrom) = %.12f; spread over the 4 discretisations %.1e (time %.1fs)"
          % (c2d, acc, time.time() - t0))
    ok = abs(c2d - CLAIM_C2D) <= CLAIM_C2D_TOL and acc < 1e-9
    ok_all &= ok
    verdict("C1a", ok, "c_2D = %.12f (own method, accuracy about %.0e); claimed %.8f +- %.0e; |diff| = %.2e"
            % (c2d, max(acc, 1e-12), CLAIM_C2D, CLAIM_C2D_TOL, abs(c2d - CLAIM_C2D)))

    # (b) the series formula quoted in PROBLEM.md, evaluated on its own and compared with (a)
    vals = [series_formula_value(sg) for sg in (0.25, 0.5, 0.75)]
    # 1 + sin(phi) = 2 sin^2(phi/2 + pi/4): written this way the log is evaluated without cancellation near 3pi/2
    Elog = mp.quad(lambda ph: mp.log(2) + 2 * mp.log(abs(mp.sin(ph / 2 + mp.pi / 4))),
                   [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi]) / (2 * mp.pi)
    print("  E log U = %s  (-log 2 = %s)" % (mp.nstr(Elog, 25), mp.nstr(-mp.log(2), 25)))
    for sg, (cf, S) in zip((0.25, 0.5, 0.75), vals):
        print("  series formula via Mellin inversion on Re s = %.2f: sum_n E[min(P_n,1)]/n = %.13f, c = %.13f"
              % (sg, S, cf))
    cf = float(np.median([v[0] for v in vals]))
    ok = abs(cf - c2d) < 1e-9 and abs(Elog + mp.log(2)) < mp.mpf(10) ** -20
    ok_all &= ok
    verdict("C1b", ok, "quoted series formula gives %.12f; definition gives %.12f; |diff| = %.1e"
            % (cf, c2d, abs(cf - c2d)))

    # (c) m(t): closed form against direct quadrature, m(1) = 1 - 2/pi, decreasing, limit 1/3
    print("  m(t) closed form (th - sin th)/(th(1 - cos th)), 1 - cos th = 1/t, against direct quadrature in phi:")
    maxdev = mp.mpf(0)
    for t in ("1", "1.0001", "1.5", "3", "10", "1e3", "1e6"):
        a, bq = m_closed(t), m_direct(t)
        maxdev = max(maxdev, abs(a - bq))
        print("    t = %-7s m = %s   direct = %s" % (t, mp.nstr(a, 22), mp.nstr(bq, 22)))
    m1 = m_closed(1)
    exact = 1 - 2 / mp.pi
    print("  m(1): at t = 1 the event is phi in (pi, 2pi), int_pi^2pi (1 + sin phi) dphi = pi - 2, P = 1/2,")
    print("        so m(1) = (pi - 2)/(2 pi) / (1/2) = 1 - 2/pi exactly; numerically |m(1) - (1 - 2/pi)| = %s"
          % mp.nstr(abs(m1 - exact), 3))
    ok = maxdev < mp.mpf(10) ** -30 and abs(m1 - exact) < mp.mpf(10) ** -45
    ok_all &= ok
    verdict("C1c", ok, "m(t) closed form matches the definition (max dev %s); m(1) = 1 - 2/pi = %s"
            % (mp.nstr(maxdev, 3), mp.nstr(exact, 15)))
    # monotonicity
    print("  m decreasing, proof: given U < a, X = U/a has density on (0,1) proportional to f(ax) with")
    print("    f(u) = 1/(pi sqrt(u(2-u))), i.e. to x^(-1/2) (2 - a x)^(-1/2). For a1 < a2 the ratio of the two densities is")
    print("    proportional to sqrt((2 - a1 x)/(2 - a2 x)), strictly increasing in x, so X_{a2} dominates X_{a1} in")
    print("    likelihood ratio, hence stochastically, and E X_{a2} > E X_{a1}. m(t) = E X_{1/t}, so m is strictly")
    print("    decreasing in t. Numerical confirmation on 4000 log-spaced t in [1, 1e14] (mpmath, 50 digits):")
    ts = [mp.power(10, mp.mpf(14) * j / 3999) for j in range(4000)]
    mv = [m_closed(t) for t in ts]
    dif = [mv[j + 1] - mv[j] for j in range(3999)]
    ok_mono = all(d < 0 for d in dif)
    print("    all 3999 consecutive differences negative: %s (largest %s)" % (ok_mono, mp.nstr(max(dif), 3)))
    th = 2 * mp.asin(mp.sqrt(1 / (2 * mp.mpf("1e14"))))
    lim_dev = m_closed("1e14") - mp.mpf(1) / 3
    print("  limit: th -> 0 gives (th^3/6)/(th^3/2) = 1/3; m(1e14) - 1/3 = %s (expansion th^2/90 = %s)"
          % (mp.nstr(lim_dev, 6), mp.nstr(th ** 2 / 90, 6)))
    ok = ok_mono and lim_dev > 0 and abs(lim_dev - th ** 2 / 90) < 1e-3 * th ** 2
    ok_all &= ok
    verdict("C1d", ok, "m strictly decreasing (proof above + scan), m(t) -> 1/3 from above")

    # (d) bounds
    lo, hi = 1.0 / 3.0, float(exact)
    ok = lo < c2d < hi
    ok_all &= ok
    verdict("C1e", ok, "1/3 = %.6f < c_2D = %.6f < 1 - 2/pi = %.6f. (c = E m(T) with T >= 1 the height before the last"
            " step, so this follows from C1d.)" % (lo, c2d, hi))

    # (e) 3D: exact argument, Nystrom (above), simulation
    rng = np.random.default_rng(np.random.SeedSequence([8128, 3]))
    n3 = (1 << 18) if QUICK else (1 << 19)
    fin3, pre3 = simulate_chain(3, 25.0, n3, rng)
    mean3, se3 = float(fin3.mean(dtype=np.float64)), float(fin3.std(dtype=np.float64, ddof=1)) / math.sqrt(len(fin3))
    srt = np.sort(fin3).astype(np.float64)                       # Kolmogorov-Smirnov against U(0,1), by hand
    ii = np.arange(1, len(srt) + 1) / len(srt)
    ks_d = float(max(np.max(ii - srt), np.max(srt - (ii - 1.0 / len(srt)))))
    del srt, ii
    ks_p = float(kolmogorov(math.sqrt(len(fin3)) * ks_d))
    print("  3D exact: U = 2v, v uniform; given U < 1/t, U is uniform on [0, 1/t), so t U is uniform on [0,1) for every t.")
    print("  3D simulation from log-height 25, %d walks: mean delta/eps = %.5f +- %.5f; KS vs U(0,1): D = %.2e, p = %.3f"
          % (len(fin3), mean3, se3, ks_d, ks_p))
    okb = True
    for lo_t, hi_t in ((1, 1.25), (1.25, 1.6), (1.6, 2.5), (2.5, 1e300)):
        sel = (pre3 >= lo_t) & (pre3 < hi_t)
        mm_, ss_ = fin3[sel].mean(dtype=np.float64), fin3[sel].std(dtype=np.float64, ddof=1) / math.sqrt(sel.sum())
        okb &= abs(mm_ - 0.5) <= NSE * ss_
        print("    height before last step in [%g, %g): n = %d, mean = %.5f +- %.5f" % (lo_t, hi_t, sel.sum(), mm_, ss_))
    ok = err3 < 1e-10 and abs(mean3 - 0.5) <= NSE * se3 and ks_p > 1e-3 and okb
    del fin3, pre3
    ok_all &= ok
    verdict("C1f", ok, "c_3D = 1/2: exact argument; Nystrom G = 1/2 to %.0e at every start height; simulation agrees" % err3)

    # (f) 2D simulation as a rough check of c_2D and of m(t)
    rng = np.random.default_rng(np.random.SeedSequence([8128, 2]))
    n2 = (1 << 19) if QUICK else (1 << 20)
    fin2, pre2 = simulate_chain(2, 30.0, n2, rng)
    mean2, se2 = float(fin2.mean(dtype=np.float64)), float(fin2.std(dtype=np.float64, ddof=1)) / math.sqrt(len(fin2))
    print("  2D simulation from log-height 30, %d walks: mean delta/eps = %.5f +- %.5f (Nystrom %.5f)"
          % (len(fin2), mean2, se2, c2d))
    okb = abs(mean2 - c2d) <= NSE * se2
    for lo_t, hi_t in ((1, 1.1), (1.1, 1.3), (1.3, 1.7), (1.7, 3), (3, 10), (10, 1e300)):
        sel = (pre2 >= lo_t) & (pre2 < hi_t)
        mm_ = fin2[sel].mean(dtype=np.float64)
        ss_ = fin2[sel].std(dtype=np.float64, ddof=1) / math.sqrt(sel.sum())
        pred = m_numpy(pre2[sel]).mean()
        okb &= abs(mm_ - pred) <= NSE * ss_
        print("    height before last step in [%g, %g): n = %d, mean delta/eps = %.5f +- %.5f, mean m(T) = %.5f"
              % (lo_t, hi_t, sel.sum(), mm_, ss_, pred))
    ok_all &= okb
    verdict("C1g", okb, "2D simulation agrees with c_2D and with m(t) within %g SE" % NSE)
    return c2d, chain_interpolant(2)


# ----------------------------------------------------------------------------------------------------------
# C2: first-order formula against predictions.json
# ----------------------------------------------------------------------------------------------------------
C2_MC = [("shell_2e-2", 8), ("shell_2e-2", 9), ("shell_2e-2", 10), ("shell_1e-2", 8)]   # targeted simulations
C2_MC_NWALK = (1 << 22) if QUICK else (1 << 25)


def check_c2(pred, c2d, G_of_t):
    header("C2  First-order formula: |T_k(r) - r^k (1 + c_2D k eps)| <= (k eps)^2, plain shells, k >= 1, r >= 0.5")
    print("  A = T_k(r) - r^k (1 + c_2D k eps) with c_2D = %.10f from C1 and T_k from results/predictions.json;" % c2d)
    print("  PASS if |A| <= (k eps)^2 at every grid radius r_i >= 0.5 and k = 1..8 for b_fine, shell_1e-3, shell_1e-2,")
    print("  shell_2e-2 (no numerical slack). Information columns: the relative form D = T_k/r^k - 1 - c_2D k eps,")
    print("  and D' = D with c replaced by G((1-r)/eps), the half-plane mean final depth from the actual starting depth")
    print("  (from C1), which removes the effect of starting a few shell widths from the boundary.")
    ok_abs = True
    Dtab, Atab = {}, {}
    sel = RADII >= 0.5
    r = RADII[sel]
    for name in PLAIN_SHELLS:
        eps = RULES[name][0]
        mo = np.array(pred["rules"][name]["mean_output"], float)   # [k][i]
        print("  %s (eps = %g)\n      k  k*eps   max|A|/(k eps)^2  at r   | info: min D        max D     max|D|/(k eps)^2"
              "  at r   max|D'|/(k eps)^2" % (name, eps))
        Gstart = np.array([G_of_t((1 - rr) / eps) for rr in r])
        for k in range(1, KMAX + 1):
            D = mo[k][sel] / r ** k - 1 - c2d * k * eps
            D2 = mo[k][sel] / r ** k - 1 - Gstart * k * eps
            A = mo[k] - RADII ** k * (1 + c2d * k * eps)
            Dtab[(name, k)] = D
            Atab[(name, k)] = A
            ratio_a = np.abs(A[sel]) / (k * eps) ** 2
            oka = bool(np.all(ratio_a <= 1.0))
            ok_abs &= oka
            ja = int(np.argmax(ratio_a))
            jd = int(np.argmax(np.abs(D)))
            print("      %d  %.0e   %8.4f        %.3f  |       %+.3e   %+.3e   %8.4f       %.3f    %8.4f %s"
                  % (k, k * eps, ratio_a[ja], r[ja], D.min(), D.max(), abs(D[jd]) / (k * eps) ** 2, r[jd],
                     np.max(np.abs(D2)) / (k * eps) ** 2, "" if oka else "<-- |A| exceeds (k eps)^2"))
        print("      starting depth (1-r)/eps over r >= 0.5: %.3g .. %.3g;  G at the smallest: %.6f (c = %.6f)"
              % ((1 - r[-1]) / eps, (1 - r[0]) / eps, Gstart[-1], c2d))
    print("  Information: the relative form |D| exceeds (k eps)^2 where r^k is small (largest |D|/(k eps)^2 above, at")
    print("  r = 0.531 for k >= 5), and near r = 1 the starting depth matters (D' column). D(eps=2e-2)/D(eps=1e-2):")
    for k in range(1, KMAX + 1):
        q = Dtab[("shell_2e-2", k)] / Dtab[("shell_1e-2", k)]
        print("    k = %d: ratio over r >= 0.5 in [%.2f, %.2f];  at r = %.5f: %.2f" % (k, q.min(), q.max(),
                                                                                    RADII[-1], q[-1]))
    print("  Smoothness in r of the predicted A (information only): interior radii i = 3..12 where the second difference")
    print("  of A over the grid exceeds 5 times the median. T_k need not be smooth at r = 1/2 (between i = 7 and 8),")
    print("  where the first sphere passes through the centre, at which the distance to the boundary is not smooth.")
    for name in ("shell_1e-2", "shell_2e-2"):
        for k in range(1, KMAX + 1):
            A = Atab[(name, k)]
            d2 = np.abs(A[2:] - 2 * A[1:-1] + A[:-2])
            med = np.median(d2)
            bad = [i + 1 for i in range(len(d2)) if d2[i] > 5 * med and 3 <= i + 1 <= 12]
            if bad:
                print("    %s k=%d: i = %s (|second difference| %s, median %.1e)"
                      % (name, k, bad, ", ".join("%.1e" % d2[i - 1] for i in bad), med))
    verdict("C2", ok_abs, "|T_k - r^k (1 + c_2D k eps)| <= (k eps)^2 for every plain shell, k = 1..8 and grid radius"
            " r >= 0.5 (largest ratios in the table)" if ok_abs else "the bound fails somewhere (table)")

    # Targeted simulations at r ~ 0.5, where the relative form is far from 1 + c k eps: are the predictions right
    # there, and do the simulated means satisfy the same bound?
    print("  Targeted simulations (%d walks each): own A/(k eps)^2 +- SE, predicted A/(k eps)^2 in brackets, and own -"
          " predicted T_k in own SE:" % C2_MC_NWALK)
    ok_mc = True
    for ci, (name, i) in enumerate(C2_MC):
        eps = RULES[name][0]
        sm = mc_rule(RADII[i], RULES[name], C2_MC_NWALK, np.random.SeedSequence([20261202, 99, ci]))
        rr = RADII[i]
        cells, okc = [], True
        for k in range(1, KMAX + 1):
            Pk = pred["rules"][name]["mean_output"][k][i]
            Am = (sm["mean"][k] - rr ** k * (1 + c2d * k * eps)) / (k * eps) ** 2
            As = sm["se"][k] / (k * eps) ** 2
            Ap = (Pk - rr ** k * (1 + c2d * k * eps)) / (k * eps) ** 2
            z = (sm["mean"][k] - Pk) / sm["se"][k]
            okc &= abs(z) <= NSE and abs(Am) <= 1.0 + NSE * As
            cells.append("k=%d %+.3f+-%.3f (%+.3f) z=%+.1f" % (k, Am, As, Ap, z))
        ok_mc &= okc
        print("    %s r=%.5f: %s" % (name, rr, "; ".join(cells[:4])))
        print("    %s          %s %s" % (" " * len(name), "; ".join(cells[4:]), "" if okc else "<-- outside"))
    verdict("C2-mc", ok_mc, "at these radii the simulated means agree with the predictions within %g SE and satisfy"
            " |A| <= (k eps)^2 within %g SE" % (NSE, NSE) if ok_mc else "targeted simulations disagree (lines above)")

    # Information: shrunk steps change the constant (wosno_nocap).
    name = "wosno_nocap"
    eps = RULES[name][0]
    mo = np.array(pred["rules"][name]["mean_output"], float)
    print("  Information, wosno_nocap (eps = 1e-3, s = 0.99 for 11 steps, no cap): effective constant")
    print("  c_eff(r) = (T_k(r)/r^k - 1)/(k eps) at r >= 0.5, against c_2D = %.6f:" % c2d)
    for k in (1, 2, 4, 8):
        ce = (mo[k][sel] / r ** k - 1) / (k * eps)
        print("    k=%d: c_eff over r = %.3f..%.3f: %s" % (k, r[0], r[-1], " ".join("%.4f" % v for v in ce)))
    print("    (the half-plane chain with every step shrunk by 0.99 has mean final depth about 0.41 eps; wosno_nocap")
    print("     mixes walks that reach the shell during the 11 shrunk steps with walks that reach it later; this agrees")
    print("     with the claim's 'about 0.4')")
    print("  The general-domain form of C2 is not checked here (PROBLEM.md: a derivation, checked only on the disk).")
    return ok_abs


# ----------------------------------------------------------------------------------------------------------
# C3, C4: own walk-on-spheres simulator
# ----------------------------------------------------------------------------------------------------------

def walk_batch(r0, eps, s, ns, N, nwalk, rng):
    """PROBLEM.md section 2: from x_0 = (r0, 0), for j = 0,1,2,...: d_j = 1 - |x_j|; if d_j <= eps stop (tau = j);
    if N is finite and j = N the walk is cut; else x_{j+1} = x_j + rho_j (cos phi_j, sin phi_j), phi_j uniform,
    rho_j = s d_j if j < n_s else d_j. Returns arg(x_tau) (nan if cut), cut flags, and steps per walk (tau if the walk
    stops, N + 1 if it is cut, the budget convention of PROBLEM.md section 2)."""
    x = np.full(nwalk, float(r0))
    y = np.zeros(nwalk)
    idx = np.arange(nwalk)
    ang = np.full(nwalk, np.nan)
    cut = np.zeros(nwalk, bool)
    steps = np.zeros(nwalk, np.int64)
    j = 0
    while idx.size:
        d = 1.0 - np.hypot(x, y)
        stop = d <= eps
        if stop.any():
            ang[idx[stop]] = np.arctan2(y[stop], x[stop])
            steps[idx[stop]] = j
            keep = ~stop
            x, y, d, idx = x[keep], y[keep], d[keep], idx[keep]
            if not idx.size:
                break
        if N is not None and j == N:
            cut[idx] = True
            steps[idx] = N + 1      # PROBLEM.md section 2: a cut walk costs N + 1 steps in step budgets
            break
        if j > 200000:
            raise RuntimeError("walk did not terminate")
        phi = rng.random(idx.size) * (2.0 * np.pi)
        rho = s * d if j < ns else d
        x = x + rho * np.cos(phi)
        y = y + rho * np.sin(phi)
        j += 1
    return ang, cut, steps


def mc_rule(r0, rule, nwalk, seed, chunk=CHUNK):
    eps, s, ns, N, cutmode = rule
    rng = np.random.default_rng(seed)
    S1, S2 = np.zeros(KMAX + 1), np.zeros(KMAX + 1)
    n_used = n_cut = n_all = 0
    st1 = st2 = 0.0
    done = 0
    while done < nwalk:
        mm = min(chunk, nwalk - done)
        ang, cut, steps = walk_batch(r0, eps, s, ns, N, mm, rng)
        ok = ~cut
        a_ok = ang[ok]
        for k in range(KMAX + 1):
            c = np.cos(k * a_ok)
            S1[k] += c.sum()
            S2[k] += (c * c).sum()
        n_used += int(ok.sum()) if cutmode == "drop" else mm      # cut walks output 0 under cut = zero
        n_cut += int(cut.sum())
        n_all += mm
        st1 += float(steps.sum())
        st2 += float((steps.astype(float) ** 2).sum())
        done += mm
    mean = S1 / n_used
    var = np.maximum(S2 / n_used - mean ** 2, 0.0) * n_used / (n_used - 1)
    se = np.sqrt(var / n_used)
    pc = n_cut / n_all
    smean = st1 / n_all
    ssd = math.sqrt(max(st2 / n_all - smean ** 2, 0.0) * n_all / (n_all - 1))
    return dict(mean=mean, se=se, p_cut=pc, p_cut_se=math.sqrt(max(pc * (1 - pc), 0.0) / n_all), steps=smean,
                steps_sd=ssd, n=n_all, n_used=n_used)


def check_rule_files(pred, meas):
    ok = True
    if pred is not None:
        if not np.allclose(pred["radii"], RADII, rtol=0, atol=1e-12):
            print("  predictions.json radii differ from r_i = (i + 1/2)/16")
            ok = False
    for name, rule in RULES.items():
        for src, d in (("predictions", pred["rules"].get(name, {}).get("rule") if pred else None),
                       ("measured", meas[name]["rule"] if meas.get(name) else None)):
            if d is None:
                print("  %s file for rule '%s' missing" % (src, name))
                ok = False
                continue
            same = rule_matches(d, rule)
            if not same:
                print("  rule '%s' in %s file %s differs from PROBLEM.md %s" % (name, src, d, rule))
                ok = False
    return ok


def check_c3_c4(pred, meas):
    header("C3  Own Monte Carlo of every rule vs results/predictions.json and results/measured_<rule>.json")
    print("  %d walks per (rule, radius); radii r_i for i in %s; pass if within %g SE (own SE vs predictions;"
          " combined SE vs measured)." % (NWALK, SAMPLE_I, NSE))
    print("  Measured steps carry no SE in the file: its SE is taken as (own SD of steps)/sqrt(N_measured).")
    ok_files = check_rule_files(pred, meas)
    verdict("C3-files", ok_files, "rule parameters and radii in the result files match PROBLEM.md")
    sims = {}
    t0 = time.time()
    for ri, (name, rule) in enumerate(RULES.items()):
        for i in SAMPLE_I:
            seed = np.random.SeedSequence([20261202, 97, ri, i])
            sims[(name, i)] = mc_rule(RADII[i], rule, NWALK, seed)
    print("  simulation time %.0fs" % (time.time() - t0))

    ok_pred_all, ok_meas_all = True, True
    worst_pred, worst_meas = (0.0, None), (0.0, None)
    for name, rule in RULES.items():
        P = pred["rules"][name] if pred else None
        M = meas.get(name)
        print("\n  rule %s %s" % (name, rule))
        print("    i   r        k=0..8: own - predicted, in own SE  |  own - measured, in combined SE"
              "                 | p_cut own (pred, meas)          | steps own (meas)")
        for i in SAMPLE_I:
            sm = sims[(name, i)]
            zp, zm = [], []
            for k in range(KMAX + 1):
                own, se = sm["mean"][k], sm["se"][k]
                if P is not None:
                    pv = P["mean_output"][k][i]
                    if se == 0.0:     # T_0 = 1 exactly under cut = drop; allow 1e-9 of numerical error
                        z = 0.0 if abs(own - pv) < ZERO_SE_TOL else float("inf")
                    else:
                        z = (own - pv) / se
                    zp.append(z)
                    if abs(z) > abs(worst_pred[0]):
                        worst_pred = (z, (name, i, k, own, pv, se))
                if M is not None:
                    mv, ms = M["mean"][i][k], M["se"][i][k]
                    cse = math.hypot(se, ms)
                    if cse == 0.0:
                        z = 0.0 if abs(own - mv) < ZERO_SE_TOL else float("inf")
                    else:
                        z = (own - mv) / cse
                    zm.append(z)
                    if abs(z) > abs(worst_meas[0]):
                        worst_meas = (z, (name, i, k, own, mv, cse))
            # cut probability and steps
            pc, pcs = sm["p_cut"], sm["p_cut_se"]
            zpc_p = zpc_m = 0.0
            if P is not None:
                pp = P["p_cut"][i]
                sp = math.sqrt(max(pp * (1 - pp), 0.0) / sm["n"])
                zpc_p = 0.0 if (sp == 0.0 and pc == pp) else ((pc - pp) / sp if sp > 0 else float("inf"))
            if M is not None:
                pm = M["p_cut"][i]
                nm = meas[name].get("N", 4000000)
                sp = math.hypot(pcs, math.sqrt(max(pm * (1 - pm), 0.0) / nm))
                zpc_m = 0.0 if (sp == 0.0 and pc == pm) else ((pc - pm) / sp if sp > 0 else float("inf"))
                zst = (sm["steps"] - M["steps"][i]) / math.hypot(sm["steps_sd"] / math.sqrt(sm["n"]),
                                                                 sm["steps_sd"] / math.sqrt(nm))
            else:
                zst = 0.0
            okp = all(abs(z) <= NSE for z in zp) and abs(zpc_p) <= NSE
            okm = all(abs(z) <= NSE for z in zm) and abs(zpc_m) <= NSE and abs(zst) <= NSE
            ok_pred_all &= okp
            ok_meas_all &= okm
            print("    %2d  %.5f  %s | %s | %.5f (%.5f, %.5f) z=%+.1f,%+.1f | %.4f (%.4f) z=%+.1f %s"
                  % (i, RADII[i], " ".join("%+.1f" % z for z in zp), " ".join("%+.1f" % z for z in zm),
                     pc, P["p_cut"][i] if P else float("nan"), M["p_cut"][i] if M else float("nan"),
                     zpc_p, zpc_m, sm["steps"], M["steps"][i] if M else float("nan"), zst,
                     "" if (okp and okm) else "<-- outside %g SE" % NSE))
    print("\n  largest |z| vs predictions: %+.2f at %s" % worst_pred)
    print("  largest |z| vs measured:    %+.2f at %s" % worst_meas)
    verdict("C3-pred", ok_pred_all, "own simulation agrees with every sampled prediction (T_k, p_cut) within %g SE"
            % NSE if ok_pred_all else "some predictions are outside %g SE of the simulation" % NSE)
    verdict("C3-meas", ok_meas_all, "own simulation agrees with the probe's measurements (T_k, p_cut, steps) within"
            " %g combined SE" % NSE if ok_meas_all else "some measurements are outside %g combined SE" % NSE)

    # Information: deviation of the simulated uncapped means from the first-order formula
    print("\n  Information: own simulation, uncapped rules, r >= 0.5, (T_k/r^k - 1 - c k eps) in units of its SE:")
    return sims


def check_c4(pred, sims, c2d):
    header("C4  WoS-NO's 2D rule: cut probabilities and inflation of modes k = 1, 2")
    ok_all = True
    for name in ("a_wosno", "a_wosno_zero"):
        P = pred["rules"][name]
        print("  %s %s" % (name, RULES[name]))
        print("    r          p_cut own +- se      pred      | T_1/r own +- se       pred      |"
              " T_2/r^2 own +- se       pred")
        for i in SAMPLE_I:
            sm = sims[(name, i)]
            r = RADII[i]
            row_ok = True
            cells = []
            pc, pcs, pp = sm["p_cut"], sm["p_cut_se"], P["p_cut"][i]
            row_ok &= abs(pc - pp) <= NSE * math.sqrt(pp * (1 - pp) / sm["n"])
            cells.append("%.5f +- %.5f  %.5f" % (pc, pcs, pp))
            for k in (1, 2):
                own, se, pv = sm["mean"][k] / r ** k, sm["se"][k] / r ** k, P["mean_output"][k][i] / r ** k
                row_ok &= abs(own - pv) <= NSE * se
                cells.append("%.5f +- %.5f  %.5f" % (own, se, pv))
            ok_all &= row_ok
            print("    %.5f   %s %s" % (r, " | ".join(cells), "" if row_ok else "<-- outside %g SE" % NSE))
    verdict("C4-pred", ok_all, "predicted cut probabilities and k = 1, 2 inflation of a_wosno, a_wosno_zero match the"
            " simulation within %g SE" % NSE)
    if README_QUOTES:
        okq = True
        for (name, qty, i, sval) in README_QUOTES:
            val = float(sval)
            dec = len(sval.split(".")[1]) if "." in sval else 0
            tol = 0.5 * 10 ** (-dec)
            r = RADII[i]
            P = pred["rules"][name]
            if qty == "p_cut":
                pv = P["p_cut"][i]
                ov, os_ = (sims[(name, i)]["p_cut"], sims[(name, i)]["p_cut_se"]) if (name, i) in sims else (None, None)
            else:
                kind, k = qty.split("_")
                k = int(k)
                scale = r ** k if kind == "infl" else 1.0
                pv = P["mean_output"][k][i] / scale
                if (name, i) in sims:
                    ov, os_ = sims[(name, i)]["mean"][k] / scale, sims[(name, i)]["se"][k] / scale
                else:
                    ov, os_ = None, None
            ok1 = abs(val - pv) <= tol + 1e-12
            ok2 = True if ov is None else abs(val - ov) <= NSE * os_ + tol
            okq &= ok1 and ok2
            print("  README %s %s r=%.5f: quoted %s, predicted %.6f%s %s" % (
                name, qty, r, sval, pv, "" if ov is None else ", simulated %.6f +- %.6f" % (ov, os_),
                "ok" if (ok1 and ok2) else "<-- MISMATCH"))
        verdict("C4-readme", okq, "README quotes match predictions (to their rounding) and the simulation")
    else:
        print("  C4 README quotes: NOT CHECKED here (the checker may not read README.md; README_QUOTES is empty).")
        print("  Compare the README's numbers with the table above, or enter them in README_QUOTES and re-run.")


# ----------------------------------------------------------------------------------------------------------
# C5: operator learning (PROBLEM.md sections 4 and 6)
# ----------------------------------------------------------------------------------------------------------
C5_REL_TOL = 1e-4        # recomputed test error must match the file to 1e-4 relative (plus rounding, see below)
C5_PRED_TOL = 2e-5       # exact learner: stored weights must reproduce a stored .npz to this (absolute)
C5_ZMAX, C5_ZRMS = 4.5, 1.5   # weights vs T_k: max |z| and RMS z over the 9 x 16 weights of an arm
C5_DESIGN_BUDGETS = (10 ** 6, 10 ** 7, 10 ** 8)
C5_DESIGN_SEEDS = (0, 1, 2)
# PROBLEM.md section 7: two-shell arms -> (eps, plain rule with shell eps, plain rule with shell 2 eps)
TWO_SHELL = {"two_1e-2": (1e-2, "shell_1e-2", "shell_2e-2"), "two_2e-2": (2e-2, "shell_2e-2", "shell_4e-2")}
SHELL_4E2 = (4e-2, 1.0, 0, None, "drop")
C6B_CLAIMS = [("two_1e-2", "0.109"), ("shell_1e-2", "1.138"), ("two_2e-2", "5.35"), ("shell_2e-2", "2.29")]  # in %
TRAIN = {}               # cache of the training files, read once


def c5_test_set():
    """PROBLEM.md section 6: the 256 test instances."""
    rng = np.random.default_rng(12345)
    a = rng.uniform(-1, 1, size=(256, 9))
    b = rng.uniform(-1, 1, size=(256, 9))
    b[:, 0] = 0
    return a, b


def c5_features(a, b):
    """F[n, k, j] = a_0 (k = 0) or a_k cos k th_j + b_k sin k th_j, on the 64 grid angles."""
    th = 2 * np.pi * np.arange(64) / 64
    k = np.arange(KMAX + 1)
    C, S = np.cos(np.outer(k, th)), np.sin(np.outer(k, th))
    return a[:, :, None] * C[None] + b[:, :, None] * S[None]          # (256, 9, 64)


def c5_rel_l2(v, u):
    w = RADII[None, :, None]
    return np.sqrt((w * (v - u) ** 2).sum(axis=(1, 2)) / (w * u ** 2).sum(axis=(1, 2)))


def test_problem():
    if "u" not in TRAIN:
        a, b = c5_test_set()
        F = c5_features(a, b)
        rk = RADII[:, None] ** np.arange(KMAX + 1)[None, :]               # (16, 9)
        u = np.einsum("ik,nkj->nij", rk, F)                               # exact solution, (256, 16, 64)
        TRAIN.update(F=F, rk=rk, u=u, wsum=(RADII[None, :, None] * u ** 2).sum(axis=(1, 2)))
    return TRAIN["F"], TRAIN["rk"], TRAIN["u"], TRAIN["wsum"]


def arm_means(pred, pred_ok, arm):
    """Predicted mean targets [k][i] that an arm's exact learner should converge to, with a label."""
    if pred is None:
        return None, None
    if arm in TWO_SHELL:
        ts = pred.get("two_shell", {}).get(arm)
        if ts is None or abs(float(ts.get("eps", -1)) - TWO_SHELL[arm][0]) > 1e-15:
            return None, None
        return np.array(ts["mean_output"], float), "two_shell"
    rule = ARM_RULE.get(arm, arm)
    if rule in RULES and pred_ok.get(rule):
        return np.array(pred["rules"][rule]["mean_output"], float), rule
    return None, None


def load_training():
    """Read every results/train*/ JSON once: recompute its test errors, check its weights against its .npz."""
    if "runs" in TRAIN:
        return TRAIN["runs"], TRAIN["bad"]
    F, rk, u, wsum = test_problem()
    files = sorted(glob.glob(os.path.join(RES, "train", "*.json")) + glob.glob(os.path.join(RES, "train_long", "*.json")))
    runs, bad = [], []
    for f in files:
        d = try_load(f)
        npz = f[:-5] + ".npz"
        sub = os.path.basename(os.path.dirname(f))
        rel_f = os.path.relpath(f, RES)
        if d is None or "test_rel_l2_mean" not in d:
            bad.append((rel_f, d.get("arm") if isinstance(d, dict) else None, "unreadable or no test_rel_l2_mean"))
            continue
        arm = d.get("arm")
        v_npz, dtype = None, None
        if os.path.exists(npz):
            with np.load(npz) as z:
                dtype = z["pred"].dtype
                v_npz = z["pred"].astype(np.float64)
            if v_npz.shape != (256, NR, 64):
                bad.append((rel_f, arm, "pred has shape %s" % (v_npz.shape,)))
                continue
        W = np.array(d["weights"], float) if d.get("weights") is not None else None
        if W is not None:                     # exact learner: predictions from the saved weights (section 6)
            v = np.einsum("ki,nkj->nij", W, F)
            src = "weights"
        elif v_npz is not None:               # FNO: stored (rounded) predictions
            v = v_npz
            src = "npz %s" % dtype
        else:
            bad.append((rel_f, arm, "no weights and no .npz"))
            continue
        e = c5_rel_l2(v, u)
        rec_mean, rec_med = float(e.mean()), float(np.median(e))
        tol_m = tol_md = C5_REL_TOL * d["test_rel_l2_mean"]
        if W is None and dtype != np.float64:
            # Rounding to the stored precision adds a nearly uniform error rho (|rho| <= half a unit in the last
            # place) at every grid value: e^2 grows on average by q2 = sum w ulp^2/12 / sum w u^2, and the cross term
            # 2 sum w (v-u) rho / sum w u^2 has standard deviation sqrt(sum w^2 (v-u)^2 ulp^2/12) / sum w u^2.
            ulp = np.spacing(np.abs(v_npz).astype(dtype)).astype(np.float64)
            wr = RADII[None, :, None]
            q2 = (wr * ulp ** 2 / 12).sum(axis=(1, 2)) / wsum
            e_corr = np.sqrt(np.maximum(e ** 2 - q2, 0.0))
            cross = np.sqrt((wr ** 2 * (v - u) ** 2 * ulp ** 2 / 12).sum(axis=(1, 2))) / wsum / np.maximum(e, 1e-300)
            tol_m += float(np.mean(e - e_corr)) + 4 * float(np.sqrt(np.sum(cross ** 2))) / len(e)
            tol_md += float(np.median(e - e_corr)) + 4 * float(np.median(cross))
        dm = abs(rec_mean - d["test_rel_l2_mean"])
        dmed = abs(rec_med - d.get("test_rel_l2_median", rec_med))
        rel = max(dm, dmed) / d["test_rel_l2_mean"]
        if not (dm <= tol_m and dmed <= tol_md):
            bad.append((rel_f, arm, "test error %.6g (median %.6g) recomputed as %.6g (%.6g) from %s, tolerance %.1e"
                        " (median %.1e)" % (d["test_rel_l2_mean"], d.get("test_rel_l2_median", float("nan")),
                                            rec_mean, rec_med, src, tol_m, tol_md)))
        wdev = float(np.max(np.abs(v - v_npz))) if (W is not None and v_npz is not None) else None
        rkey = d.get("rule")
        if isinstance(rkey, dict) and "n_shrink" in rkey:
            exp_rule = RULES.get(TWO_SHELL[arm][1] if arm in TWO_SHELL else ARM_RULE.get(arm, arm))
            rule_state = "full-ok" if (exp_rule is not None and rule_matches(rkey, exp_rule)) else "full-bad"
        else:
            rule_state = "partial"
        runs.append(dict(file=rel_f, sub=sub, learner=d.get("learner"), arm=arm,
                         budget=int(round(float(d.get("budget")))), seed=int(d.get("seed")),
                         n_inst=d.get("n_instances"), rule=rkey, rule_state=rule_state, mean=d["test_rel_l2_mean"],
                         rec_mean=rec_mean, rec_med=rec_med, rel=rel, wdev=wdev, src=src, W=W))
    TRAIN.update(runs=runs, bad=bad)
    return runs, bad


def report_training(label, runs, bad, pred, pred_ok, design=None):
    """Verdicts for one group of training runs: recomputed errors, rule keys, weights vs stored .npz, and the
    exact learner's budget-1e8 weights against the predicted mean targets of the arm."""
    F, rk, u, wsum = test_problem()
    print("  %s: %d result files of this group read. Exact learner: predictions rebuilt from the saved weights; other"
          " learners: the .npz predictions, with tolerance %.0e relative plus the expected effect of rounding them to"
          " their stored precision (uniform error of up to half a unit in the last place) and 4 standard deviations of"
          " its random part." % (label, len(runs) + len([x for x in bad if "recomputed" not in x[2]]), C5_REL_TOL))
    for bf in bad:
        print("    problem: %s (arm %s): %s" % bf)
    n_ok = sum(1 for x in runs if x["rule_state"] == "full-ok")
    bad_rule = [x["file"] for x in runs if x["rule_state"] == "full-bad"]
    print("  'rule' key: %d files carry a full rule equal to PROBLEM.md's rule for their arm, %d carry a full rule that"
          " differs%s, %d carry none or a partial one" % (n_ok, len(bad_rule),
                                                         (" (%s)" % ", ".join(bad_rule)) if bad_rule else "",
                                                         sum(1 for x in runs if x["rule_state"] == "partial")))
    if not runs and not bad:
        print("%s: SKIPPED (no training results for this group yet)" % label)
        SKIPPED.append((label, "no training results yet"))
    else:
        groups = {}
        for rr in runs:
            groups.setdefault((rr["sub"], rr["learner"], rr["arm"], rr["budget"]), []).append(rr)
        print("  Recomputed test_rel_l2_mean per (folder, learner, arm, budget): mean over seeds +- SD, seeds present,"
              " source of the predictions, max relative difference from the files:")
        for key in sorted(groups, key=lambda t: (t[0], str(t[1]), str(t[2]), t[3])):
            g = groups[key]
            vals = np.array([x["rec_mean"] for x in g])
            print("    %-10s %-6s %-14s %.0e: %.5f +- %.5f  seeds %s  %-13s max rel diff %.1e"
                  % (key[0], key[1], key[2], key[3], vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0,
                     sorted(x["seed"] for x in g), g[0]["src"], max(x["rel"] for x in g)))
        worst = max(runs, key=lambda x: x["rel"]) if runs else None
        verdict("%s-errors" % label, not bad, "every stored test_rel_l2_mean and _median recomputed (largest relative"
                " difference %.1e, in %s)%s" % (worst["rel"] if worst else 0.0, worst["file"] if worst else "-",
                                                "" if not bad else "; %d problem files" % len(bad)))
        if bad_rule:
            verdict("%s-rulekey" % label, False, "%d result files record a rule that differs from PROBLEM.md's rule"
                    " for their arm" % len(bad_rule))
    # missing runs relative to the design
    if design:
        have = {(x["sub"], x["learner"], x["arm"], x["budget"], x["seed"]) for x in runs}
        miss = ["%s/%s_%s_1e%02d_s%d" % (sb, ln, arm, round(math.log10(bb)), sd) for (sb, ln, arm) in design
                for bb in C5_DESIGN_BUDGETS for sd in C5_DESIGN_SEEDS if (sb, ln, arm, bb, sd) not in have]
        print("  design %s: %d of %d runs present; not present yet (skipped): %s"
              % ([("%s/%s %s" % t) for t in design], len(design) * 9 - len(miss), len(design) * 9,
                 ", ".join(miss) if miss else "none"))
    else:
        for (sub, learner) in sorted({(x["sub"], x["learner"]) for x in runs}, key=str):
            arms = sorted({x["arm"] for x in runs if x["sub"] == sub and x["learner"] == learner})
            have = {(x["arm"], x["budget"], x["seed"]) for x in runs if x["sub"] == sub and x["learner"] == learner}
            miss = ["%s %.0e s%d" % (arm, bb, sd) for arm in arms for bb in C5_DESIGN_BUDGETS for sd in C5_DESIGN_SEEDS
                    if (arm, bb, sd) not in have]
            print("  %s/%s: arms %s; not present yet (skipped): %s"
                  % (sub, learner, arms, ", ".join(miss) if miss else "none"))
    ex = [x for x in runs if x["learner"] == "exact" and x["W"] is not None]
    wd = [x for x in ex if x["wdev"] is not None]
    if wd:
        worst_w = max(wd, key=lambda x: x["wdev"])
        verdict("%s-wfile" % label, worst_w["wdev"] <= C5_PRED_TOL, "exact learner: stored weights reproduce the"
                " stored test predictions (largest |diff| %.1e in %s; tolerance %.0e)"
                % (worst_w["wdev"], worst_w["file"], C5_PRED_TOL))
    if not ex:
        return
    print("  Exact learner, budget 1e8: weights (mean over seeds) vs the predicted mean targets of the arm. Noise per")
    print("  radius from the spread across seeds at budgets 1e7 and 1e8, pooled over k = 0..8, scaled by n_instances")
    print("  (LS noise variance ~ 1/n). z = (mean weight - prediction)/SE; z_exact the same against r^k. Stated")
    print("  tolerance: max|z| <= %.1f and RMS z <= %.1f over the 144 weights of an arm." % (C5_ZMAX, C5_ZRMS))
    ok_all, n_cmp = True, 0
    for arm in sorted({x["arm"] for x in ex}):
        T, tlabel = arm_means(pred, pred_ok, arm)
        top = [x for x in ex if x["arm"] == arm and x["budget"] == 10 ** 8]
        if T is None:
            print("    %-14s: no current prediction for this arm, SKIPPED" % arm)
            SKIPPED.append(("%s-w %s" % (label, arm), "no current prediction"))
            continue
        if not top:
            print("    %-14s: no budget-1e8 run yet, SKIPPED" % arm)
            SKIPPED.append(("%s-w %s" % (label, arm), "no budget-1e8 run yet"))
            continue
        n_top = float(np.mean([x["n_inst"] for x in top]))
        num = np.zeros(NR)
        df = 0
        for bb in (10 ** 7, 10 ** 8):
            gr = [x for x in ex if x["arm"] == arm and x["budget"] == bb]
            if len(gr) < 2:
                continue
            Ws = np.array([x["W"] for x in gr])                               # (seeds, 9, 16)
            scale = float(np.mean([x["n_inst"] for x in gr])) / n_top
            num += ((Ws - Ws.mean(axis=0)) ** 2).sum(axis=(0, 1)) * scale
            df += (len(gr) - 1) * (KMAX + 1)
        if df == 0:
            print("    %-14s: fewer than two seeds at 1e7 and 1e8, noise unknown, SKIPPED" % arm)
            SKIPPED.append(("%s-w %s" % (label, arm), "noise unknown"))
            continue
        se = np.sqrt(num / df) / math.sqrt(len(top))                          # per radius
        Wm = np.mean([x["W"] for x in top], axis=0)                           # (9, 16)
        z = (Wm - T) / se[None, :]
        zx = (Wm - rk.T) / se[None, :]
        kk, ii = np.unravel_index(int(np.argmax(np.abs(z))), z.shape)
        ok = float(np.max(np.abs(z))) <= C5_ZMAX and float(np.sqrt(np.mean(z ** 2))) <= C5_ZRMS
        ok_all &= ok
        n_cmp += 1
        print("    %-14s means %-11s seeds %d, df %3d, SE %.1e..%.1e: RMS z %.2f, max|z| %.2f at k=%d r=%.4f;"
              " vs exact r^k: RMS z %.1f, max|z| %.1f %s%s"
              % (arm, tlabel, len(top), df, se.min(), se.max(), np.sqrt(np.mean(z ** 2)), abs(z[kk, ii]), kk,
                 RADII[ii], np.sqrt(np.mean(zx ** 2)), np.max(np.abs(zx)), "" if ok else "<-- outside tolerance",
                 "" if top[0]["rule"] else "  [file has no 'rule' key]"))
    if n_cmp:
        verdict("%s-weights" % label, ok_all, "exact-learner weights at budget 1e8 agree with the predicted mean"
                " targets within the stated tolerance" if ok_all else "some arm's weights disagree with its predicted"
                " mean targets (see lines above)")


def check_c5(pred, pred_ok):
    header("C5  Operator learning: recomputed test errors, exact-learner weights, bias floors")
    runs, bad = load_training()
    if not runs and not bad:
        print("C5: SKIPPED (no training results yet)")
        SKIPPED.append(("C5", "no training results yet"))
        return
    others = [x for x in runs if x["arm"] not in TWO_SHELL]
    report_training("C5", others, [x for x in bad if x[1] not in TWO_SHELL], pred, pred_ok)

    # bias floors (PROBLEM.md section 4) recomputed from the predictions, compared with results/bias_floor.json
    if pred is not None:
        F, rk, u, wsum = test_problem()
        bf_path = os.path.join(RES, "bias_floor.json")
        bf = try_load(bf_path)
        print("  Bias floors (relative L2 error of the mean-target operator on the test set), own computation from"
              " predictions.json:")
        floors = {}
        for name in [n for n in RULES if pred_ok.get(n)]:
            T = np.array(pred["rules"][name]["mean_output"], float)          # [k][i]
            floors[name] = float(c5_rel_l2(np.einsum("ki,nkj->nij", T, F), u).mean())
        okb = True
        for name in floors:
            have = bf.get(name) if isinstance(bf, dict) else None
            match = have is not None and abs(have - floors[name]) <= 1e-6 * max(floors[name], 1e-12) + 1e-12
            if have is not None:
                okb &= match
            print("    %-14s %.6e   file: %s %s" % (name, floors[name], "%.6e" % have if have is not None else "-",
                                                    "" if (have is None or match) else "<-- differs"))
        if bf is None:
            SKIPPED.append(("C5-floor", "no results/bias_floor.json"))
        elif os.path.getmtime(bf_path) < os.path.getmtime(os.path.join(RES, "predictions.json")):
            # predictions.json is rewritten when rules are added; the floors of unchanged rules must still agree
            print("    (results/bias_floor.json is older than predictions.json; compared for the rules it lists)")
            verdict("C5-floor", okb, "bias floors listed in results/bias_floor.json match the recomputation (rel. 1e-6)")
        else:
            verdict("C5-floor", okb, "bias floors in results/bias_floor.json match the recomputation (rel. 1e-6)")


# ----------------------------------------------------------------------------------------------------------
# C6: the two-shell correction (PROBLEM.md section 7)
# ----------------------------------------------------------------------------------------------------------

def two_shell_batch(r0, eps, nwalk, rng):
    """Plain walk (s = 1, no cap) with shell eps from (r0, 0); theta1 = arg x_tau at the first n with d_n <= eps,
    theta2 = arg x_n at the first n >= 0 with d_n <= 2 eps (at or before the stop). Steps = tau."""
    x = np.full(nwalk, float(r0))
    y = np.zeros(nwalk)
    idx = np.arange(nwalk)
    th1 = np.full(nwalk, np.nan)
    th2 = np.full(nwalk, np.nan)
    steps = np.zeros(nwalk, np.int64)
    j = 0
    while idx.size:
        d = 1.0 - np.hypot(x, y)
        first2 = (d <= 2 * eps) & np.isnan(th2[idx])
        if first2.any():
            th2[idx[first2]] = np.arctan2(y[first2], x[first2])
        stop = d <= eps
        if stop.any():
            th1[idx[stop]] = np.arctan2(y[stop], x[stop])
            steps[idx[stop]] = j
            keep = ~stop
            x, y, d, idx = x[keep], y[keep], d[keep], idx[keep]
            if not idx.size:
                break
        if j > 200000:
            raise RuntimeError("walk did not terminate")
        phi = rng.random(idx.size) * (2.0 * np.pi)
        x = x + d * np.cos(phi)
        y = y + d * np.sin(phi)
        j += 1
    return th1, th2, steps


def mc_two_shell(r0, eps, nwalk, seed, chunk=CHUNK):
    """Means and standard errors of Z_k = 2 cos k th1 - cos k th2, of cos k th1 (plain eps) and of cos k th2
    (plain 2 eps), k = 0..8, and of the number of steps."""
    rng = np.random.default_rng(seed)
    S = {q: (np.zeros(KMAX + 1), np.zeros(KMAX + 1)) for q in ("Z", "P1", "P2")}
    st1 = st2 = 0.0
    n = 0
    while n < nwalk:
        mm = min(chunk, nwalk - n)
        th1, th2, steps = two_shell_batch(r0, eps, mm, rng)
        for k in range(KMAX + 1):
            c1, c2 = np.cos(k * th1), np.cos(k * th2)
            for q, val in (("Z", 2 * c1 - c2), ("P1", c1), ("P2", c2)):
                S[q][0][k] += val.sum()
                S[q][1][k] += (val * val).sum()
        st1 += float(steps.sum())
        st2 += float((steps.astype(float) ** 2).sum())
        n += mm
    out = {}
    for q, (s1, s2) in S.items():
        m = s1 / n
        out[q] = (m, np.sqrt(np.maximum(s2 / n - m ** 2, 0.0) * n / (n - 1) / n))
    sm = st1 / n
    out["steps"] = (sm, math.sqrt(max(st2 / n - sm ** 2, 0.0) * n / (n - 1)))
    out["n"] = n
    return out


def zscore(own, se, ref):
    if se == 0.0:
        return 0.0 if abs(own - ref) < ZERO_SE_TOL else float("inf")
    return (own - ref) / se


def check_c6(pred, pred_ok):
    header("C6  The two-shell correction (PROBLEM.md section 7)")
    F, rk, u, wsum = test_problem()
    ts = pred.get("two_shell", {}) if pred else {}
    # (a) stored means against 2 T(eps) - T(2 eps) of the plain-shell predictions, and the new rule shell_4e-2
    ok_cons = True
    s4 = pred["rules"].get("shell_4e-2", {}).get("rule") if pred else None
    ok_s4 = rule_matches(s4, SHELL_4E2)
    print("  predictions.json rule shell_4e-2: %s %s" % (s4, "matches plain 4e-2" if ok_s4 else "<-- differs/missing"))
    ok_cons &= ok_s4
    for arm, (eps, r1, r2) in TWO_SHELL.items():
        e = ts.get(arm)
        if e is None or r1 not in pred["rules"] or r2 not in pred["rules"]:
            print("  two_shell[%s] or its plain rules missing" % arm)
            ok_cons = False
            continue
        M = np.array(e["mean_output"], float)
        comb = 2 * np.array(pred["rules"][r1]["mean_output"], float) - np.array(pred["rules"][r2]["mean_output"], float)
        dev = float(np.max(np.abs(M - comb)))
        okf = abs(float(e.get("eps", -1)) - eps) < 1e-15 and list(e.get("from", [])) == [r1, r2]
        ok_cons &= dev <= 1e-12 and okf
        print("  two_shell[%s]: eps %s, from %s; max |stored - (2 T[%s] - T[%s])| = %.1e %s"
              % (arm, e.get("eps"), e.get("from"), r1, r2, dev, "" if (dev <= 1e-12 and okf) else "<-- mismatch"))
    verdict("C6a-cons", ok_cons, "stored two-shell means equal 2 T(eps) - T(2 eps) of the plain-shell predictions"
            " (shell_4e-2 present with the plain 4e-2 rule)" if ok_cons else "consistency check failed (lines above)")

    # (a) own simulation of the two-shell walk
    print("  Own simulation of the two-shell walk, %d walks per (arm, radius), radii i = %s, k = 0..8. Columns: Z = own -"
          " predicted two-shell mean in own SE | Z own - measured in combined SE | cos k th1 own - predicted plain eps |"
          " cos k th2 own - predicted plain 2 eps | steps own (measured) z" % (NWALK, SAMPLE_I))
    ok_pred = ok_meas = ok_plain = True
    worst = (0.0, None)
    t0 = time.time()
    for ai, (arm, (eps, r1, r2)) in enumerate(TWO_SHELL.items()):
        e = ts.get(arm)
        M = try_load(os.path.join(RES, "measured_%s.json" % arm))
        mrule = M.get("rule") if M else None
        okm_rule = isinstance(mrule, dict) and mrule.get("two_shell") is True and \
            abs(float(mrule.get("eps", -1)) - eps) < 1e-15
        if not okm_rule:
            print("  measured_%s.json missing or its rule %s is not {two_shell: true, eps: %g}" % (arm, mrule, eps))
            ok_meas = False
        print("  %s (eps = %g; plain rules %s, %s):" % (arm, eps, r1, r2))
        for i in SAMPLE_I:
            sm = mc_two_shell(RADII[i], eps, NWALK, np.random.SeedSequence([20261203, 61, ai, i]))
            zp, zm, z1, z2 = [], [], [], []
            for k in range(KMAX + 1):
                own, se = sm["Z"][0][k], sm["Z"][1][k]
                if e is not None:
                    zp.append(zscore(own, se, e["mean_output"][k][i]))
                if M is not None:
                    zm.append(zscore(own, math.hypot(se, M["se"][i][k]), M["mean"][i][k]))
                z1.append(zscore(sm["P1"][0][k], sm["P1"][1][k], pred["rules"][r1]["mean_output"][k][i]))
                if r2 in pred["rules"]:
                    z2.append(zscore(sm["P2"][0][k], sm["P2"][1][k], pred["rules"][r2]["mean_output"][k][i]))
            for zz, tag in ((zp, "pred"), (zm, "meas")):
                for k, z in enumerate(zz):
                    if abs(z) > abs(worst[0]):
                        worst = (z, (arm, i, k, tag))
            if M is not None:
                nm = M.get("N", 4000000)
                zst = (sm["steps"][0] - M["steps"][i]) / math.hypot(sm["steps"][1] / math.sqrt(sm["n"]),
                                                                    sm["steps"][1] / math.sqrt(nm))
                pc_ok = float(M["p_cut"][i]) == 0.0
            else:
                zst, pc_ok = 0.0, False
            okp = bool(zp) and all(abs(z) <= NSE for z in zp)
            okm = bool(zm) and all(abs(z) <= NSE for z in zm) and abs(zst) <= NSE and pc_ok
            okl = all(abs(z) <= NSE for z in z1 + z2)
            ok_pred &= okp
            ok_meas &= okm
            ok_plain &= okl
            print("    %2d %.5f %s | %s | %s | %s | %.3f (%.3f) z=%+.1f %s"
                  % (i, RADII[i], " ".join("%+.1f" % z for z in zp), " ".join("%+.1f" % z for z in zm),
                     " ".join("%+.1f" % z for z in z1), " ".join("%+.1f" % z for z in z2), sm["steps"][0],
                     M["steps"][i] if M else float("nan"), zst, "" if (okp and okm and okl) else "<-- outside"))
    print("  simulation time %.0fs; largest |z| of the two-shell means: %+.2f at %s" % ((time.time() - t0,) + worst))
    verdict("C6a-pred", ok_pred, "own simulation of the two-shell walk agrees with every sampled stored two-shell mean"
            " within %g SE" % NSE if ok_pred else "some stored two-shell means are outside %g SE" % NSE)
    verdict("C6a-meas", ok_meas, "own simulation agrees with results/measured_two_1e-2.json and _two_2e-2.json (means,"
            " steps, no cuts) within %g combined SE" % NSE if ok_meas else "measured two-shell files disagree or missing")
    verdict("C6a-plain", ok_plain, "the same walks reproduce the plain-shell predictions for eps and 2 eps, including"
            " the new rule shell_4e-2, within %g SE" % NSE if ok_plain else "plain-shell predictions disagree (above)")

    # (b) the predicted floors, recomputed from the means
    print("  C6b: bias floors (relative L2 of the mean-target operator on the test set, PROBLEM.md section 4), own code:")
    floors = {}
    for arm in TWO_SHELL:
        if arm in ts:
            T = np.array(ts[arm]["mean_output"], float)
            floors[arm] = float(c5_rel_l2(np.einsum("ki,nkj->nij", T, F), u).mean())
    for name in ("shell_1e-2", "shell_2e-2"):
        T = np.array(pred["rules"][name]["mean_output"], float)
        floors[name] = float(c5_rel_l2(np.einsum("ki,nkj->nij", T, F), u).mean())
    ok_fl = True
    for name, sval in C6B_CLAIMS:
        dec = len(sval.split(".")[1])
        have = 100 * floors.get(name, float("nan"))
        okc = abs(have - float(sval)) <= 0.5 * 10 ** (-dec) + 1e-12
        ok_fl &= okc
        print("    %-11s own %.5f%%   claimed %s%% %s" % (name, have, sval, "" if okc else "<-- differs"))
    # the claim's explanation for two_2e-2: the outermost radius starts inside the 2 eps shell
    i15 = NR - 1
    d15 = 1 - RADII[i15]
    T4 = np.array(pred["rules"]["shell_4e-2"]["mean_output"], float)[:, i15]
    Tz = np.array(ts["two_2e-2"]["mean_output"], float)
    T2 = np.array(pred["rules"]["shell_2e-2"]["mean_output"], float)
    v = np.einsum("ki,nkj->nij", Tz, F)
    v_ex = v.copy()
    v_ex[:, i15, :] = u[:, i15, :]                 # the same operator with the outermost radius made exact
    floor_wo = float(c5_rel_l2(v_ex, u).mean())
    expl_ok = d15 <= 2 * 2e-2 and bool(np.all(np.abs(T4 - 1.0) <= ZERO_SE_TOL)) and \
        bool(np.all(np.abs(Tz[:, i15] - (2 * T2[:, i15] - 1)) <= 1e-12))
    ok_fl &= expl_ok
    print("    two_2e-2 at r = %.5f: start distance %.5f <= 2 eps = 0.04: %s; predicted plain-0.04 means there all equal"
          " 1 (theta2 = start angle): %s; floor with that radius made exact: %.3f%% (against %.3f%%)"
          % (RADII[i15], d15, d15 <= 0.04, bool(np.all(np.abs(T4 - 1.0) <= ZERO_SE_TOL)), 100 * floor_wo,
             100 * floors["two_2e-2"]))
    verdict("C6b", ok_fl, "the four quoted floors are reproduced to their stated digits, and the two_2e-2 overshoot is"
            " located at the outermost radius as stated" if ok_fl else "a quoted floor or the explanation differs")


def check_c6c(pred, pred_ok):
    header("C6c  Training runs of the two-shell arms (handled as in C5)")
    runs, bad = load_training()
    twos = [x for x in runs if x["arm"] in TWO_SHELL]
    design = [("train", ln, arm) for ln in ("exact", "fno") for arm in TWO_SHELL]
    report_training("C6c", twos, [x for x in bad if x[1] in TWO_SHELL], pred, pred_ok, design=design)


def main():
    t_start = time.time()
    print("verify.py: independent check of PROBLEM.md, %s mode, numpy %s, scipy-stats, mpmath %s"
          % ("QUICK" if QUICK else "full", np.__version__, mp.__version__))
    c2d, G_of_t = check_c1()
    pred, pred_ok, meas = wait_for_inputs()
    if not all(pred_ok.values()):
        verdict("C2/C3", False, "results/predictions.json missing or not current for %s"
                % [n for n in RULES if not pred_ok[n]])
    else:
        check_c2(pred, c2d, G_of_t)
        sims = check_c3_c4(pred, meas)
        for name in PLAIN_SHELLS:
            eps = RULES[name][0]
            line = []
            for i in SAMPLE_I:
                if RADII[i] < 0.5:
                    continue
                sm = sims[(name, i)]
                r = RADII[i]
                line.append("r=%.3f: " % r + " ".join(
                    "%+.1f" % ((sm["mean"][k] / r ** k - 1 - c2d * k * eps) / (sm["se"][k] / r ** k))
                    for k in range(1, KMAX + 1)))
            print("    %s: %s" % (name, " | ".join(line)))
        check_c4(pred, sims, c2d)
    check_c5(pred, pred_ok)
    if pred is not None and "two_shell" in pred and "shell_4e-2" in pred.get("rules", {}):
        check_c6(pred, pred_ok)
    else:
        verdict("C6a", False, "predictions.json has no two_shell entries or no rule shell_4e-2")
    check_c6c(pred, pred_ok)
    header("SUMMARY")
    for claim, ok in SUMMARY:
        print("  %-12s %s" % (claim, "PASS" if ok else "FAIL"))
    for line in SKIPPED:
        print("  %-12s SKIPPED (%s)" % line)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10     # bytes on macOS, KiB on Linux
    print("  total time %.0fs, peak memory %.0f MB" % (time.time() - t_start, peak_mb))
    print("ALL PASS" if all(ok for _, ok in SUMMARY) else "FAIL")


if __name__ == "__main__":
    main()
