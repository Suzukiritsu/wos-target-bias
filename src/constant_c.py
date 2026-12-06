"""The limiting mean stopping depth c = lim_{eps->0} E[delta]/eps of walk on spheres near a flat boundary.

Near a flat boundary the walk's height above it is a multiplicative chain h' = h U, with U = 1 + sin(phi) in 2D
(arcsine law on [0, 2]) and U uniform on [0, 2] in 3D. With P_n = U_1 ... U_n and M(a) = E[U^a],
renewal theory (Spitzer's formula for the first descending ladder epoch and height) gives

    c = exp( - sum_{n>=1} E[min(P_n, 1)] / n ) / |E log U|
      = exp( (1/pi) int_0^inf log|1 - M(1/2 + i t)| dt / (1/4 + t^2) ) / |E log U|.

2D: M(a) = Gamma(2a+1) / (2^a Gamma(a+1)^2), |E log U| = log 2.  3D: M(a) = 2^a/(a+1), |E log U| = 1 - log 2,
and c = 1/2 exactly (the stopping depth is uniform on [0, eps)). Run: python constant_c.py
"""
import mpmath as mp


def M2(a):
    return mp.gamma(2 * a + 1) / (2 ** a * mp.gamma(a + 1) ** 2)


def M3(a):
    return 2 ** a / (a + 1)


def c_constant(M, elogu, first_term, dps=30):
    """first_term = E[min(U,1)] in closed form; the rest of the series is integrated on Re a = 1/2."""
    mp.mp.dps = dps

    def g(t):
        a = mp.mpf(1) / 2 + 1j * t
        m = M(a)
        return (-mp.log(1 - m) - m).real / (mp.mpf(1) / 4 + t ** 2)

    rest = mp.quad(g, [0, 0.5, 2, 6, 20, 60, 200, 600, 2000, mp.inf]) / mp.pi
    return mp.exp(-(first_term + rest)) / abs(elogu)


if __name__ == "__main__":
    c2 = c_constant(M2, -mp.log(2), 1 - 1 / mp.pi)          # E[min(1+sin phi, 1)] = 1 - 1/pi
    c3 = c_constant(M3, mp.log(2) - 1, mp.mpf(3) / 4)       # E[min(U,1)], U ~ U[0,2]: 1/4 + 1/2 = 3/4
    print("c (2D) =", mp.nstr(c2, 12), "  bounds 1/3 =", mp.nstr(mp.mpf(1) / 3, 6), " 1-2/pi =", mp.nstr(1 - 2 / mp.pi, 6))
    print("c (3D) =", mp.nstr(c3, 12), "  (exact value 1/2)")
