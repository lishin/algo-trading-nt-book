"""Chapter 27 portfolio construction & risk: HRP, Risk Parity, Kelly, VaR/CVaR, Beta-Delta."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


# start snippet portfolio-optimizers
def ledoit_wolf_shrinkage(returns: np.ndarray, shrink: float = 0.2) -> np.ndarray:
    """Linear shrinkage of sample covariance toward its diagonal variance target."""
    sample = np.cov(returns, rowvar=False)
    target = np.diag(np.diag(sample))
    return (1.0 - shrink) * sample + shrink * target


def fractional_kelly_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    fraction: float = 0.25,
    max_gross_leverage: float = 2.0,
) -> np.ndarray:
    """Compute fractional Kelly weights w = c * Sigma^{-1} * mu capped at max leverage."""
    raw = fraction * np.linalg.solve(cov + 1e-8 * np.eye(len(mu)), mu)
    gross = float(np.sum(np.abs(raw)))
    if gross > max_gross_leverage and gross > 0.0:
        raw *= max_gross_leverage / gross
    return raw


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """Long-only Equal Risk Contribution (Risk Parity) portfolio weights summing to 1."""
    n = cov.shape[0]
    w0 = np.ones(n) / n

    def _obj(w: np.ndarray) -> float:
        port_var = float(w @ cov @ w)
        if port_var <= 0.0:
            return 1e9
        rc = w * (cov @ w) / port_var
        target = 1.0 / n
        return float(np.sum((rc - target) ** 2))

    res = minimize(
        _obj,
        w0,
        method="SLSQP",
        bounds=[(1e-6, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    return res.x / np.sum(res.x)


def hierarchical_risk_parity(cov: np.ndarray) -> np.ndarray:
    """Lopez de Prado (2016) Hierarchical Risk Parity (HRP) allocation."""
    vols = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vols, vols)
    corr = np.clip(corr, -1.0, 1.0)
    dist = np.sqrt(0.5 * (1.0 - corr))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = leaves_list(link).tolist()

    weights = np.ones(cov.shape[0], dtype=float)
    clusters: list[list[int]] = [order]
    while clusters:
        nxt: list[list[int]] = []
        for c in clusters:
            if len(c) <= 1:
                continue
            mid = len(c) // 2
            left, right = c[:mid], c[mid:]
            v_left = _cluster_var(cov, left)
            v_right = _cluster_var(cov, right)
            alpha = 1.0 - v_left / (v_left + v_right)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            nxt.extend([left, right])
        clusters = nxt
    return weights / np.sum(weights)


def _cluster_var(cov: np.ndarray, indices: list[int]) -> float:
    sub = cov[np.ix_(indices, indices)]
    inv_diag = 1.0 / np.maximum(np.diag(sub), 1e-12)
    w = inv_diag / np.sum(inv_diag)
    return float(w @ sub @ w)
# end snippet portfolio-optimizers


# start snippet risk-metrics
def historical_var_cvar(returns: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Compute left-tail historical VaR and CVaR (Expected Shortfall) at level alpha."""
    r = np.asarray(returns, dtype=float)
    var = float(np.quantile(r, alpha))
    tail = r[r <= var]
    cvar = float(np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


def beta_weighted_portfolio_delta(
    positions: list[tuple[float, float, float]],
    benchmark_price: float,
) -> float:
    """Aggregate multi-asset delta into benchmark-equivalent shares.

    Each tuple is ``(position_delta_shares, spot_price, beta_to_benchmark)``.
    """
    return sum(delta * (spot / benchmark_price) * beta for delta, spot, beta in positions)
# end snippet risk-metrics
