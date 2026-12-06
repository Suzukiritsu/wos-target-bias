"""The two learners: the exact learner (one weight per angular mode and radius) and a small FNO."""
import numpy as np

from config import K, NR, NTH, R, TH


def features(a, b):
    """phi[n, j, k]: a_0 for k = 0, a_k cos k th_j + b_k sin k th_j for k >= 1."""
    k = np.arange(K + 1)
    return a[:, None, :] * np.cos(TH[None, :, None] * k) + b[:, None, :] * np.sin(TH[None, :, None] * k)


class ExactLearner:
    """For each radius r_i, least squares of the targets on the K+1 mode features (NaN targets skipped)."""

    def fit(self, a, b, y):
        phi = features(a, b)                                  # (n, NTH, K+1)
        self.w = np.zeros((K + 1, NR))
        for i in range(NR):
            yi = y[:, i, :]
            ok = ~np.isnan(yi)
            X = phi[ok]                                       # (m, K+1)
            self.w[:, i] = np.linalg.lstsq(X, yi[ok], rcond=None)[0]
        return self

    def predict(self, a, b):
        return np.einsum("njk,ki->nij", features(a, b), self.w)


def fno_model(seed, hidden=40, modes=(8, 18), layers=4):
    """FNO on the (r, theta) grid. neuralop keeps modes[-1]//2 + 1 = 10 angular modes (k = 0..9 > K = 8)."""
    import torch
    from neuralop.models import FNO
    torch.manual_seed(seed)
    return FNO(n_modes=modes, in_channels=4, out_channels=1, hidden_channels=hidden, n_layers=layers,
               domain_padding=[0.25, 0.0])


def fno_inputs(a, b):
    """(n, 4, NR, NTH): g(theta_j) broadcast over r, r_i, cos theta_j, sin theta_j."""
    k = np.arange(K + 1)
    g = (a[:, None, :] * np.cos(TH[None, :, None] * k)).sum(-1) + (b[:, None, :] * np.sin(TH[None, :, None] * k)).sum(-1)
    n = a.shape[0]
    x = np.empty((n, 4, NR, NTH), dtype=np.float32)
    x[:, 0] = g[:, None, :]
    x[:, 1] = R[None, :, None]
    x[:, 2] = np.cos(TH)[None, None, :]
    x[:, 3] = np.sin(TH)[None, None, :]
    return x
