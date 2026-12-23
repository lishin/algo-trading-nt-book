"""Quantitative signal primitives: Kalman hedge filter, OU half-life, Avellaneda-Stoikov."""

from __future__ import annotations

import math

import numpy as np


# start snippet kalman-hedge
class KalmanHedgeFilter:
    """Online 2-state Kalman filter tracking y_t = alpha_t + beta_t * x_t + eps_t."""

    def __init__(self, delta: float = 1e-4, obs_var: float = 1e-3) -> None:
        self.theta = np.zeros(2, dtype=float)  # [alpha, beta]
        self.cov = np.eye(2, dtype=float) * 1.0
        self.q = (delta / (1.0 - delta)) * np.eye(2, dtype=float)
        self.r = obs_var

    def update(self, x: float, y: float) -> tuple[float, float, float, float]:
        """Ingest one (x_t, y_t) pair and return (alpha, beta, spread_err, z_score)."""
        h = np.array([1.0, x], dtype=float)
        p_pred = self.cov + self.q
        y_hat = float(h @ self.theta)
        err = y - y_hat
        s_var = float(h @ p_pred @ h + self.r)
        k_gain = (p_pred @ h) / s_var
        self.theta = self.theta + k_gain * err
        self.cov = p_pred - np.outer(k_gain, h) @ p_pred
        z = err / math.sqrt(max(s_var, 1e-12))
        return float(self.theta[0]), float(self.theta[1]), float(err), float(z)
# end snippet kalman-hedge


def estimate_ou_halflife(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life via AR(1) OLS."""
    s = np.asarray(spread, dtype=float)
    if len(s) < 5:
        return float("inf")
    s_lag = s[:-1]
    ds = np.diff(s)
    x = np.column_stack([np.ones_like(s_lag), s_lag])
    coef, *_ = np.linalg.lstsq(x, ds, rcond=None)
    phi = float(coef[1])
    if phi >= 0.0:
        return float("inf")
    return float(-math.log(2.0) / phi)


# start snippet avellaneda-stoikov
def avellaneda_stoikov_quotes(
    mid: float,
    inventory: float,
    sigma: float,
    gamma: float,
    kappa: float,
    tau: float,
) -> tuple[float, float, float]:
    """Compute Avellaneda-Stoikov (2008) reservation price and optimal bid/ask.

    Returns ``(reservation_price, bid_price, ask_price)``.
    """
    r_px = mid - inventory * gamma * (sigma**2) * tau
    total_spread = gamma * (sigma**2) * tau + (2.0 / gamma) * math.log(1.0 + gamma / kappa)
    half = 0.5 * total_spread
    return r_px, r_px - half, r_px + half
# end snippet avellaneda-stoikov
