"""Analytical first- and second-order BSM Greeks, Taylor P&L attribution, and hedging bands."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm

from book_lib.pricing.models import bsm_price


@dataclass(frozen=True)
class OptionGreeksSnapshot:
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    vanna: float
    volga: float
    charm: float
    speed: float
    color: float


# start snippet bsm-greeks
def bsm_greeks(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool = True,
) -> OptionGreeksSnapshot:
    """Closed-form first- and second-order BSM Greeks (theta per year, vega per 1.0 vol)."""
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    pdf_d1 = float(norm.pdf(d1))
    cdf_d1 = float(norm.cdf(d1))
    cdf_d2 = float(norm.cdf(d2))

    price = bsm_price(s, k, t, r, q, sigma, is_call)
    delta = df_q * cdf_d1 if is_call else df_q * (cdf_d1 - 1.0)
    gamma = df_q * pdf_d1 / (s * sigma * sqrt_t)
    vega = s * df_q * pdf_d1 * sqrt_t

    common_theta = -(s * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
    if is_call:
        theta = common_theta - r * k * df_r * cdf_d2 + q * s * df_q * cdf_d1
        rho = k * t * df_r * cdf_d2
    else:
        theta = common_theta + r * k * df_r * float(norm.cdf(-d2)) - q * s * df_q * float(
            norm.cdf(-d1),
        )
        rho = -k * t * df_r * float(norm.cdf(-d2))

    # Second- and third-order sensitivities
    vanna = -df_q * pdf_d1 * d2 / sigma
    volga = vega * d1 * d2 / sigma
    charm_term = df_q * pdf_d1 * (2.0 * (r - q) * t - d2 * sigma * sqrt_t) / (2.0 * t * sigma * sqrt_t)
    charm = (q * df_q * cdf_d1 - charm_term) if is_call else (-q * df_q * float(norm.cdf(-d1)) - charm_term)
    speed = -(gamma / s) * (d1 / (sigma * sqrt_t) + 1.0)
    color = (
        -df_q
        * pdf_d1
        / (2.0 * s * t * sigma * sqrt_t)
        * (2.0 * q * t + 1.0 + (2.0 * (r - q) * t - d2 * sigma * sqrt_t) * d1 / (sigma * sqrt_t))
    )

    return OptionGreeksSnapshot(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
        rho=rho,
        vanna=vanna,
        volga=volga,
        charm=charm,
        speed=speed,
        color=color,
    )


def taylor_pnl_attribution(
    g: OptionGreeksSnapshot,
    ds: float,
    dsigma: float,
    dt: float,
) -> dict[str, float]:
    """Second-order Taylor P&L decomposition dV ~= Delta*dS + 0.5*Gamma*dS^2 + ..."""
    pnl_delta = g.delta * ds
    pnl_gamma = 0.5 * g.gamma * ds * ds
    pnl_vega = g.vega * dsigma
    pnl_theta = g.theta * dt
    pnl_vanna = g.vanna * ds * dsigma
    pnl_volga = 0.5 * g.volga * dsigma * dsigma
    total = pnl_delta + pnl_gamma + pnl_vega + pnl_theta + pnl_vanna + pnl_volga
    return {
        "delta": pnl_delta,
        "gamma": pnl_gamma,
        "vega": pnl_vega,
        "theta": pnl_theta,
        "vanna": pnl_vanna,
        "volga": pnl_volga,
        "total_taylor": total,
    }
# end snippet bsm-greeks


# start snippet hedging-bands
def leland_adjusted_vol(sigma: float, cost_rate: float, dt: float, is_short: bool = True) -> float:
    """Leland (1985) transaction-cost adjusted volatility for discrete delta hedging."""
    adj = math.sqrt(2.0 / math.pi) * cost_rate / (sigma * math.sqrt(dt))
    mult = (1.0 + adj) if is_short else max(1.0 - adj, 1e-6)
    return sigma * math.sqrt(mult)


def whalley_wilmott_band(
    s: float,
    gamma: float,
    cost_rate: float,
    risk_aversion: float,
    r: float,
    t_rem: float,
) -> float:
    """Whalley & Wilmott (1997) asymptotic optimal delta-hedging no-trade half-width."""
    num = 3.0 * math.exp(-r * t_rem) * cost_rate * s * (gamma**2)
    return (num / (2.0 * max(risk_aversion, 1e-9))) ** (1.0 / 3.0)
# end snippet hedging-bands
