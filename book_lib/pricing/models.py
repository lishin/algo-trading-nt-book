"""Option pricing models: BSM, Black-76, American CRR/BAW/LSM, and inverse crypto options."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# start snippet bsm-black76
def bsm_price(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Black-Scholes-Merton European option price with continuous dividend yield q."""
    if t <= 0.0 or sigma <= 0.0:
        intrinsic = max(s - k, 0.0) if is_call else max(k - s, 0.0)
        return intrinsic
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    if is_call:
        return s * df_q * float(norm.cdf(d1)) - k * df_r * float(norm.cdf(d2))
    return k * df_r * float(norm.cdf(-d2)) - s * df_q * float(norm.cdf(-d1))


def black76_price(
    f: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    is_call: bool = True,
) -> float:
    """Black-76 option price on a futures/forward contract F (equivalent to BSM with q=r)."""
    return bsm_price(f, k, t, r=r, q=r, sigma=sigma, is_call=is_call)


def inverse_option_price_btc(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    is_call: bool = True,
) -> tuple[float, float]:
    """Deribit-style BTC-settled inverse option price (in BTC) and coin-margined delta.

    Because the payoff max(S - K, 0) / S is settled in BTC, holding the option
    already embeds V_BTC units of BTC exposure; the net BTC delta to hedge with
    linear/inverse perpetuals is Delta_BS - V_BTC.
    """
    usd_val = bsm_price(s, k, t, r=r, q=r, sigma=sigma, is_call=is_call)
    btc_val = usd_val / s
    if t <= 0.0 or sigma <= 0.0:
        bs_delta = (1.0 if s > k else 0.0) if is_call else (-1.0 if s < k else 0.0)
    else:
        d1 = (math.log(s / k) + 0.5 * sigma * sigma * t) / (sigma * math.sqrt(t))
        bs_delta = math.exp(-r * t) * (float(norm.cdf(d1)) if is_call else float(norm.cdf(d1) - 1.0))
    return btc_val, bs_delta - btc_val
# end snippet bsm-black76


# start snippet american-pricing
def crr_american_price(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = False,
    steps: int = 200,
) -> float:
    """Cox-Ross-Rubinstein binomial tree for American option pricing."""
    if t <= 0.0:
        return max(s - k, 0.0) if is_call else max(k - s, 0.0)
    dt = t / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)

    j = np.arange(steps + 1)
    st = s * (u ** (steps - j)) * (d**j)
    v = np.maximum(st - k, 0.0) if is_call else np.maximum(k - st, 0.0)

    for step in range(steps - 1, -1, -1):
        v = disc * (p * v[:-1] + (1.0 - p) * v[1:])
        st = st[:-1] / u
        exercise = np.maximum(st - k, 0.0) if is_call else np.maximum(k - st, 0.0)
        v = np.maximum(v, exercise)
    return float(v[0])


def baw_american_price(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = False,
) -> float:
    """Barone-Adesi & Whaley (1987) quadratic approximation for American options."""
    euro = bsm_price(s, k, t, r, q, sigma, is_call)
    if t <= 0.0 or sigma <= 0.0:
        return euro
    b = r - q
    if is_call and b >= r:
        return euro  # Non-dividend-paying American call is never exercised early

    sig2 = sigma * sigma
    m = 2.0 * r / sig2
    n = 2.0 * b / sig2
    k_t = 1.0 - math.exp(-r * t)
    sqrt_t = math.sqrt(t)

    if is_call:
        q2 = 0.5 * (-(n - 1.0) + math.sqrt((n - 1.0) ** 2 + 4.0 * m / k_t))

        def _obj_call(sx: float) -> float:
            d1 = (math.log(sx / k) + (b + 0.5 * sig2) * t) / (sigma * sqrt_t)
            lhs = sx - k
            rhs = bsm_price(sx, k, t, r, q, sigma, True) + (
                1.0 - math.exp((b - r) * t) * float(norm.cdf(d1))
            ) * (sx / q2)
            return lhs - rhs

        s_star = brentq(_obj_call, k, k * 10.0)
        if s >= s_star:
            return s - k
        d1_star = (math.log(s_star / k) + (b + 0.5 * sig2) * t) / (sigma * sqrt_t)
        a2 = (s_star / q2) * (1.0 - math.exp((b - r) * t) * float(norm.cdf(d1_star)))
        return euro + a2 * ((s / s_star) ** q2)

    q1 = 0.5 * (-(n - 1.0) - math.sqrt((n - 1.0) ** 2 + 4.0 * m / k_t))

    def _obj_put(sx: float) -> float:
        d1 = (math.log(sx / k) + (b + 0.5 * sig2) * t) / (sigma * sqrt_t)
        lhs = k - sx
        rhs = bsm_price(sx, k, t, r, q, sigma, False) - (
            1.0 - math.exp((b - r) * t) * float(norm.cdf(-d1))
        ) * (sx / q1)
        return lhs - rhs

    s_star = brentq(_obj_put, 1e-6 * k, k)
    if s <= s_star:
        return k - s
    d1_star = (math.log(s_star / k) + (b + 0.5 * sig2) * t) / (sigma * sqrt_t)
    a1 = -(s_star / q1) * (1.0 - math.exp((b - r) * t) * float(norm.cdf(-d1_star)))
    return euro + a1 * ((s / s_star) ** q1)


def lsm_american_put(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
    *,
    n_paths: int = 8_000,
    n_steps: int = 40,
    seed: int = 42,
) -> float:
    """Longstaff-Schwartz Least-Squares Monte Carlo for an American put (antithetic)."""
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    dt = t / n_steps
    disc = math.exp(-r * dt)
    z = rng.standard_normal((half, n_steps))
    z_full = np.vstack([z, -z])
    drift = (r - q - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    paths = s * np.exp(np.cumsum(drift + vol * z_full, axis=1))
    paths = np.column_stack([np.full(2 * half, s), paths])

    cashflows = np.maximum(k - paths[:, -1], 0.0)
    for step in range(n_steps - 1, 0, -1):
        cashflows *= disc
        st = paths[:, step]
        intrinsic = np.maximum(k - st, 0.0)
        itm = intrinsic > 0.0
        if np.sum(itm) >= 4:
            x = st[itm] / k
            basis = np.column_stack([np.ones_like(x), x, x * x])
            coef, *_ = np.linalg.lstsq(basis, cashflows[itm], rcond=None)
            cont = basis @ coef
            exercise = intrinsic[itm] > cont
            idx = np.where(itm)[0][exercise]
            cashflows[idx] = intrinsic[idx]
    return float(np.mean(cashflows * disc))
# end snippet american-pricing
