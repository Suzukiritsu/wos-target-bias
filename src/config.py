"""Fixed settings of the probe (chosen before any operator was trained)."""
import numpy as np

from rules import Rule, WOSNO_2D, WOSNO_2D_ZERO, plain

# boundary data: g(theta) = a_0 + sum_{k=1}^K (a_k cos k theta + b_k sin k theta), all coefficients iid U(-1, 1)
K = 8
# polar grid: radii at cell centres, angles equally spaced; 16 x 64 = 1024 points per instance
NR, NTH = 16, 64
R = (np.arange(NR) + 0.5) / NR
TH = 2 * np.pi * np.arange(NTH) / NTH
# area weights for the relative L2 error over the disk (midpoint rule in r, uniform in theta)
W_AREA = np.repeat(R[:, None], NTH, axis=1) / (R.sum() * NTH)

RULES = {
    "a_wosno": WOSNO_2D,                                   # arm (a): WoS-NO's 2D rule, cut walks dropped
    "a_wosno_zero": WOSNO_2D_ZERO,                         # the same rule, cut walks scored 0 (zombie_Laplace)
    "b_fine": plain(1e-5),                                 # arm (b): shell 1e-5, no cap (nearly unbiased)
    "shell_1e-2": plain(1e-2),                             # coarse shells: where the shell bias becomes visible
    "shell_2e-2": plain(2e-2),
    "wosno_nocap": Rule(eps=1e-3, shrink=0.99, n_shrink=11, cap=None, name="WoS-NO 2D without the cap"),
    "shell_1e-3": plain(1e-3),                             # the shell of (c) and (d): their fixed point's mean
    "shell_4e-2": plain(4e-2),                             # needed for the two-shell correction at eps = 0.02
}

# Two-shell correction (README result 5): extrapolation to zero shell width as in Hwang (2004), applied along each walk.
# target = 2 g(angle at the eps stop) - g(angle at the first visit within 2 eps), same walk, same steps.
# Its mean is 2 T(eps) - T(2 eps), predicted from the plain-shell rules named here.
TWO_SHELL = {"two_1e-2": ("shell_1e-2", "shell_2e-2", 1e-2), "two_2e-2": ("shell_2e-2", "shell_4e-2", 2e-2)}

C2D = 0.33993283        # limiting mean stopping depth / eps in 2D (src/constant_c.py; the checker's independent value 0.339932831857)


def exact_solution(a, b, r, th):
    """u(r, th) for coefficient arrays a (n, K+1), b (n, K+1) (b[:, 0] ignored); r, th broadcastable grids."""
    k = np.arange(a.shape[1])
    rk = r[..., None] ** k                                   # (..., K+1)
    ck, sk = np.cos(th[..., None] * k), np.sin(th[..., None] * k)
    return np.einsum("nk,...k->n...", a, rk * ck) + np.einsum("nk,...k->n...", b[:, :], rk * sk) * 1.0
