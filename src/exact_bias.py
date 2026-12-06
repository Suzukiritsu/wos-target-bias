"""Deterministic prediction of the mean of walk-on-spheres targets in the unit disk.

For boundary data g = cos(k theta) the solution is u = r^k cos(k theta). By rotation symmetry the mean of the walk's
output from the point (r, theta0) is cos(k theta0) * F_k(r), where

    F_k(r) = E_r[ e^{i k (theta_tau - theta_0)} ; walk stopped in the shell within the cap ].

The walk's distance to the centre is a one-dimensional Markov chain, and the angle it turns through in one step is a
function of that step's direction, so F_k satisfies a one-dimensional recursion over the steps:

    F^{(j, m)}(r) = 1                                                     if 1 - r <= eps     (stopped)
                  = 0                                                     if m = 0           (cut)
                  = (1/2pi) int_0^{2pi} (w/|w|)^k F^{(j+1, m-1)}(|w|) dphi,   w = r + s_j (1 - r) e^{i phi},

with j the number of steps taken, m the number of steps left and s_j the sphere factor of the rule. We tabulate F on
a grid in t = -log(1 - r), integrate over phi with Gauss-Legendre panels split where |w| crosses the shell, and
interpolate with cubic splines. With cut = 'drop' the mean output is F_k / F_0; with cut = 'zero' it is F_k.
No random numbers are used anywhere in this file.
"""
import numpy as np
from scipy.interpolate import CubicSpline

from rules import Rule


def _gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _panels(a, b, npan, nq, cluster=None):
    """Composite Gauss-Legendre nodes/weights on [a, b] (arrays of shape (..., npan*nq)).
    a, b are arrays (one interval per grid point). If cluster is given, panel edges are graded towards b."""
    x, w = _gl(nq)
    edges = np.linspace(0.0, 1.0, npan + 1)
    if cluster is not None:
        edges = 1.0 - (1.0 - edges) ** cluster   # finer near the end b
    lo, hi = edges[:-1], edges[1:]
    # nodes in [0,1]
    u = (lo[:, None] + (hi - lo)[:, None] * (x[None, :] + 1) / 2).ravel()
    wu = ((hi - lo)[:, None] / 2 * w[None, :]).ravel()
    A = a[:, None]; B = b[:, None]
    return A + (B - A) * u[None, :], (B - A) * wu[None, :]


class ExactDisk:
    def __init__(self, rule: Rule, kmax: int, n_grid: int = 3000, npan: int = 48, nq: int = 12):
        self.rule, self.kmax = rule, kmax
        self.eps = rule.eps
        tmax = -np.log(rule.eps)
        # grid of continuing points: t in [0, tmax) <=> r in [0, 1 - eps)
        self.t = np.linspace(0.0, tmax, n_grid, endpoint=False)
        self.r = 1.0 - np.exp(-self.t)
        self.npan, self.nq = npan, nq
        self.ks = np.arange(kmax + 1)

    def _step_tables(self, s):
        """Quadrature for one step with sphere factor s from every grid point.
        Returns, per grid point: stopped-arc integrals S[k] and continuing nodes (|w|, arg w, weights)."""
        r = self.r
        rho = s * (1.0 - r)
        eps = self.eps
        # stop when |w| >= 1 - eps  <=>  cos(phi) >= C
        with np.errstate(divide="ignore", invalid="ignore"):
            C = ((1 - eps) ** 2 - r ** 2 - rho ** 2) / (2 * r * rho)
        C = np.where(r == 0, np.where(rho >= 1 - eps, -np.inf, np.inf), C)
        phistar = np.where(C <= -1, np.pi, np.where(C >= 1, 0.0, np.arccos(np.clip(C, -1, 1))))
        # stopped arc phi in [0, phistar] (times 2 by symmetry): integrand cos(k arg w)
        ph, wt = _panels(np.zeros_like(r), phistar, 16, self.nq)
        w = r[:, None] + rho[:, None] * np.exp(1j * ph)
        ang = np.angle(w)
        S = np.einsum("gq,kgq->kg", wt, np.cos(self.ks[:, None, None] * ang[None])) / np.pi
        # continuing arc phi in [phistar, pi], graded towards pi (where w can pass near 0 when r ~ 1/2)
        ph2, wt2 = _panels(phistar, np.full_like(r, np.pi), self.npan, self.nq, cluster=2.0)
        w2 = r[:, None] + rho[:, None] * np.exp(1j * ph2)
        return S, np.abs(w2), np.angle(w2), wt2 / np.pi

    def run(self, m_max=None, tol=1e-13):
        """Return F[k, grid] after the rule's cap (or until convergence if no cap), and the survival F_0."""
        rule = self.rule
        cap = rule.cap
        m_max = cap if cap is not None else (m_max or 400)
        # tables for the two sphere factors
        tabs = {}
        for s in {rule.shrink, 1.0}:
            tabs[s] = self._step_tables(s)
        # F^{(j, m)}: iterate backwards in j from the last step. With a cap N: F^{(N, 0)} = 0 on the grid.
        # We compute G_j(r) = F^{(j, N - j)}(r) for j = N, N-1, ..., 0.
        if cap is None:
            # no cap: stationary rule after n_shrink steps; iterate the maximal-sphere map to convergence,
            # then apply the shrink steps.
            Fk = np.zeros((self.kmax + 1, self.r.size))
            for it in range(m_max):
                Fn = self._apply(tabs[1.0], Fk)
                if np.max(np.abs(Fn - Fk)) < tol:
                    Fk = Fn
                    break
                Fk = Fn
            self.iterations = it + 1
            for j in reversed(range(rule.n_shrink)):
                Fk = self._apply(tabs[rule.shrink], Fk)
            return Fk
        Fk = np.zeros((self.kmax + 1, self.r.size))
        for j in reversed(range(cap)):
            s = rule.radius_factor(j)
            Fk = self._apply(tabs[s], Fk)
        return Fk

    def _apply(self, tab, Fk):
        S, absw, angw, wt = tab
        out = S.copy()
        tw = -np.log1p(-np.minimum(absw, 1 - self.eps))   # t of the continuing node (< tmax by construction)
        for k in range(self.kmax + 1):
            spl = CubicSpline(self.t, Fk[k], bc_type="natural", extrapolate=True)
            vals = spl(tw)
            out[k] += np.einsum("gq,gq->g", wt, np.cos(k * angw) * vals)
        return out

    def mean_output(self, F):
        """Mean walk output for data cos(k theta), divided by cos(k theta0): F_k (zero) or F_k / F_0 (drop)."""
        if self.rule.cap is not None and self.rule.cut == "drop":
            return F / F[0][None, :]
        return F


def interp_grid(model: ExactDisk, F, r_query):
    """Evaluate a tabulated F[k, grid] at radii r_query (< 1 - eps); points in the shell return 1."""
    rq = np.asarray(r_query, float)
    t = -np.log1p(-np.minimum(rq, 1 - model.eps))
    out = np.empty((F.shape[0],) + rq.shape)
    for k in range(F.shape[0]):
        out[k] = CubicSpline(model.t, F[k], bc_type="natural")(t)
    out[:, rq >= 1 - model.eps] = 1.0
    return out
