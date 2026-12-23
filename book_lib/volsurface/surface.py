"""Implied volatility solvers, SVI, SABR, Heston COS pricing, RV estimators, and variance swaps."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, minimize

from book_lib.greeks.analytical import bsm_greeks
from book_lib.pricing.models import bsm_price


# start snippet iv-solver
def implied_vol(
    market_price: float,
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    is_call: bool = True,
    tol: float = 1e-9,
) -> float:
    """Robust hybrid Newton-Raphson + Brent implied volatility solver."""
    sigma = 0.25
    for _ in range(12):
        g = bsm_greeks(s, k, t, r, q, sigma, is_call)
        diff = g.price - market_price
        if abs(diff) < tol:
            return sigma
        if g.vega < 1e-8:
            break
        nxt = sigma - diff / g.vega
        if nxt <= 1e-5 or nxt > 5.0:
            break
        sigma = nxt

    def _f(vol: float) -> float:
        return bsm_price(s, k, t, r, q, vol, is_call) - market_price

    return float(brentq(_f, 1e-5, 5.0, xtol=tol))
# end snippet iv-solver


# start snippet svi-sabr
def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Gatheral's raw SVI total implied variance w(k) = sigma_imp^2 * T."""
    dk = k - m
    return a + b * (rho * dk + np.sqrt(dk * dk + sigma * sigma))


def svi_durrleman_g(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Durrleman butterfly no-arbitrage density condition g(k) >= 0 for raw SVI."""
    dk = k - m
    rad = np.sqrt(dk * dk + sigma * sigma)
    w = a + b * (rho * dk + rad)
    wp = b * (rho + dk / rad)
    wpp = b * (sigma * sigma) / (rad**3)
    return (1.0 - (k * wp) / (2.0 * w)) ** 2 - 0.25 * (wp * wp) * (1.0 / w + 0.25) + 0.5 * wpp


def calibrate_svi(k: np.ndarray, w_obs: np.ndarray) -> tuple[float, float, float, float, float]:
    """Fit raw SVI parameters (a, b, rho, m, sigma) via constrained least squares."""
    x0 = np.array([float(np.min(w_obs)), 0.1, -0.4, 0.0, 0.15])
    bounds = [(-0.5, 2.0), (1e-4, 5.0), (-0.999, 0.999), (-2.0, 2.0), (1e-3, 2.0)]

    def _loss(params: np.ndarray) -> float:
        a, b, rho, m, sig = params
        pred = svi_total_variance(k, a, b, rho, m, sig)
        g = svi_durrleman_g(k, a, b, rho, m, sig)
        arb_pen = 1e4 * float(np.sum(np.minimum(g, 0.0) ** 2))
        return float(np.mean((pred - w_obs) ** 2)) + arb_pen

    res = minimize(
        _loss,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-10},
    )
    return tuple(float(v) for v in res.x)


def sabr_implied_vol(
    f: float,
    k: float,
    t: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """Hagan et al. (2002) closed-form SABR Black-76 implied volatility."""
    if abs(f - k) < 1e-12:
        f_pow = f ** (1.0 - beta)
        t1 = ((1.0 - beta) ** 2 / 24.0) * (alpha**2) / (f_pow**2)
        t2 = 0.25 * rho * beta * nu * alpha / f_pow
        t3 = ((2.0 - 3.0 * rho * rho) / 24.0) * (nu**2)
        return (alpha / f_pow) * (1.0 + (t1 + t2 + t3) * t)

    fk = f * k
    fk_pow = fk ** (0.5 * (1.0 - beta))
    log_fk = math.log(f / k)
    z = (nu / alpha) * fk_pow * log_fk
    x_z = math.log((math.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho))
    denom = fk_pow * (
        1.0
        + ((1.0 - beta) ** 2 / 24.0) * (log_fk**2)
        + ((1.0 - beta) ** 4 / 1920.0) * (log_fk**4)
    )
    corr = 1.0 + (
        ((1.0 - beta) ** 2 / 24.0) * (alpha**2) / (fk_pow**2)
        + 0.25 * rho * beta * nu * alpha / fk_pow
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu**2)
    ) * t
    return (alpha / denom) * (z / x_z) * corr
# end snippet svi-sabr


# start snippet heston-cos
def heston_cos_price(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    is_call: bool = True,
    n_terms: int = 128,
) -> float:
    """Fang & Oosterlee (2008) Fourier-Cosine (COS) European option pricer under Heston."""
    x = math.log(s / k)
    c1 = (r - q) * t + (1.0 - math.exp(-kappa * t)) * (theta - v0) / (2.0 * kappa) - 0.5 * theta * t
    c2 = (
        (1.0 / (8.0 * kappa**3))
        * (
            sigma_v * t * kappa * math.exp(-kappa * t) * (v0 - theta) * (8.0 * kappa * rho - 4.0 * sigma_v)
            + kappa * rho * sigma_v * (1.0 - math.exp(-kappa * t)) * (16.0 * theta - 8.0 * v0)
            + 2.0 * theta * kappa * t * (-4.0 * kappa * rho * sigma_v + sigma_v**2 + 4.0 * kappa**2)
            + sigma_v**2 * ((theta - 2.0 * v0) * math.exp(-2.0 * kappa * t) + theta * (6.0 * math.exp(-kappa * t) - 7.0) + 2.0 * v0)
            + 8.0 * kappa**2 * (v0 - theta) * (1.0 - math.exp(-kappa * t))
        )
    )
    half_width = 12.0 * math.sqrt(max(abs(c2), 1e-4))
    a = c1 - half_width
    b = c1 + half_width

    idx = np.arange(n_terms, dtype=float)
    u = idx * math.pi / (b - a)

    # Heston characteristic function (Albrecher et al. stable Little Trap form)
    iu = 1j * u
    d = np.sqrt((kappa - rho * sigma_v * iu) ** 2 + (u * u + iu) * (sigma_v**2))
    g = (kappa - rho * sigma_v * iu - d) / (kappa - rho * sigma_v * iu + d)
    exp_dt = np.exp(-d * t)
    c_fn = (r - q) * iu * t + (kappa * theta / (sigma_v**2)) * (
        (kappa - rho * sigma_v * iu - d) * t - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
    )
    d_fn = ((kappa - rho * sigma_v * iu - d) / (sigma_v**2)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    cf = np.exp(c_fn + d_fn * v0 + iu * (x - a))

    def _chi(c_lo: float, d_hi: float) -> np.ndarray:
        arg_d = u * (d_hi - a)
        arg_c = u * (c_lo - a)
        return (
            np.cos(arg_d) * math.exp(d_hi)
            - np.cos(arg_c) * math.exp(c_lo)
            + u * np.sin(arg_d) * math.exp(d_hi)
            - u * np.sin(arg_c) * math.exp(c_lo)
        ) / (1.0 + u * u)

    def _psi(c_lo: float, d_hi: float) -> np.ndarray:
        out = np.empty_like(u)
        out[0] = d_hi - c_lo
        out[1:] = (np.sin(u[1:] * (d_hi - a)) - np.sin(u[1:] * (c_lo - a))) / u[1:]
        return out

    if is_call:
        vk = (2.0 / (b - a)) * k * (_chi(0.0, b) - _psi(0.0, b))
    else:
        vk = (2.0 / (b - a)) * k * (_psi(a, 0.0) - _chi(a, 0.0))

    weights = np.ones(n_terms, dtype=float)
    weights[0] = 0.5
    return float(math.exp(-r * t) * np.sum(weights * np.real(cf) * vk))
# end snippet heston-cos


# start snippet realized-vol-varswap
def parkinson_vol(high: np.ndarray, low: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Parkinson (1980) high-low range realized volatility estimator."""
    hl = np.log(np.asarray(high, dtype=float) / np.asarray(low, dtype=float))
    var = float(np.mean(hl * hl)) / (4.0 * math.log(2.0))
    return math.sqrt(max(var, 0.0) * periods_per_year)


def garman_klass_vol(
    op: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    cl: np.ndarray,
    periods_per_year: float = 252.0,
) -> float:
    """Garman & Klass (1980) OHLC realized volatility estimator."""
    hl = np.log(np.asarray(high, dtype=float) / np.asarray(low, dtype=float))
    co = np.log(np.asarray(cl, dtype=float) / np.asarray(op, dtype=float))
    var = float(np.mean(0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co))
    return math.sqrt(max(var, 0.0) * periods_per_year)


def variance_swap_fair_vol(
    strikes: np.ndarray,
    otm_prices: np.ndarray,
    f: float,
    t: float,
    r: float,
) -> float:
    """Carr-Madan (1998) static replication of fair variance swap volatility K_var."""
    k = np.asarray(strikes, dtype=float)
    q = np.asarray(otm_prices, dtype=float)
    dk = np.empty_like(k)
    dk[0] = k[1] - k[0]
    dk[-1] = k[-1] - k[-2]
    dk[1:-1] = 0.5 * (k[2:] - k[:-2])
    k0 = float(k[k <= f][-1]) if np.any(k <= f) else float(k[0])
    integral = float(np.sum((dk / (k * k)) * math.exp(r * t) * q))
    fair_var = (2.0 / t) * integral - (1.0 / t) * ((f / k0 - 1.0) ** 2)
    return math.sqrt(max(fair_var, 0.0))
# end snippet realized-vol-varswap
