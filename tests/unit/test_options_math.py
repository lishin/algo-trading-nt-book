"""Comprehensive unit tests for Part V options mathematics (pricing, Greeks, vol surfaces)."""

from __future__ import annotations

import math

import numpy as np

from book_lib.greeks.analytical import (
    bsm_greeks,
    leland_adjusted_vol,
    taylor_pnl_attribution,
    whalley_wilmott_band,
)
from book_lib.pricing.models import (
    baw_american_price,
    black76_price,
    bsm_price,
    crr_american_price,
    inverse_option_price_btc,
    lsm_american_put,
)
from book_lib.volsurface.surface import (
    calibrate_svi,
    garman_klass_vol,
    heston_cos_price,
    implied_vol,
    parkinson_vol,
    sabr_implied_vol,
    svi_durrleman_g,
    svi_total_variance,
    variance_swap_fair_vol,
)


def test_bsm_put_call_parity_and_black76() -> None:
    s, k, t, r, q, sig = 100.0, 105.0, 0.5, 0.04, 0.015, 0.25
    c = bsm_price(s, k, t, r, q, sig, True)
    p = bsm_price(s, k, t, r, q, sig, False)
    lhs = c - p
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert abs(lhs - rhs) < 1e-10

    f = s * math.exp((r - q) * t)
    assert abs(black76_price(f, k, t, r, sig, True) - c) < 1e-10


def test_american_pricing_crr_baw_lsm_agree() -> None:
    s, k, t, r, q, sig = 100.0, 105.0, 0.5, 0.05, 0.0, 0.25
    euro_put = bsm_price(s, k, t, r, q, sig, False)
    crr = crr_american_price(s, k, t, r, q, sig, False, steps=400)
    baw = baw_american_price(s, k, t, r, q, sig, False)
    lsm = lsm_american_put(s, k, t, r, q, sig, n_paths=12_000, n_steps=50, seed=42)
    assert crr > euro_put  # Early exercise premium > 0
    assert abs(crr - baw) < 0.08
    assert abs(crr - lsm) < 0.20


def test_first_and_second_order_greeks_match_finite_difference() -> None:
    s, k, t, r, q, sig = 100.0, 98.0, 0.75, 0.04, 0.01, 0.22
    g = bsm_greeks(s, k, t, r, q, sig, True)
    eps_s, eps_v, eps_t = 1e-3, 1e-4, 1e-5

    fd_delta = (bsm_price(s + eps_s, k, t, r, q, sig) - bsm_price(s - eps_s, k, t, r, q, sig)) / (2 * eps_s)
    fd_gamma = (
        bsm_price(s + eps_s, k, t, r, q, sig)
        - 2 * g.price
        + bsm_price(s - eps_s, k, t, r, q, sig)
    ) / (eps_s**2)
    fd_vega = (bsm_price(s, k, t, r, q, sig + eps_v) - bsm_price(s, k, t, r, q, sig - eps_v)) / (2 * eps_v)
    fd_theta = (bsm_price(s, k, t - eps_t, r, q, sig) - bsm_price(s, k, t + eps_t, r, q, sig)) / (2 * eps_t)
    fd_vanna = (
        bsm_greeks(s, k, t, r, q, sig + eps_v).delta - bsm_greeks(s, k, t, r, q, sig - eps_v).delta
    ) / (2 * eps_v)
    fd_volga = (
        bsm_greeks(s, k, t, r, q, sig + eps_v).vega - bsm_greeks(s, k, t, r, q, sig - eps_v).vega
    ) / (2 * eps_v)

    assert abs(g.delta - fd_delta) < 1e-6
    assert abs(g.gamma - fd_gamma) < 1e-5
    assert abs(g.vega - fd_vega) < 1e-5
    assert abs(g.theta - fd_theta) < 1e-4
    assert abs(g.vanna - fd_vanna) < 1e-5
    assert abs(g.volga - fd_volga) < 1e-4

    # Taylor P&L attribution accuracy for a small move
    ds, dv, dt = 1.0, 0.01, 1.0 / 365.0
    exact_pnl = bsm_price(s + ds, k, t - dt, r, q, sig + dv) - g.price
    approx_pnl = taylor_pnl_attribution(g, ds, dv, dt)["total_taylor"]
    assert abs(exact_pnl - approx_pnl) < 0.01


def test_iv_roundtrip_svi_sabr_heston_and_varswap() -> None:
    s, k, t, r, q, sig = 100.0, 110.0, 0.5, 0.03, 0.01, 0.32
    px = bsm_price(s, k, t, r, q, sig, True)
    iv = implied_vol(px, s, k, t, r, q, True)
    assert abs(iv - sig) < 1e-7

    # SVI calibration & butterfly no-arbitrage g(k) >= 0
    ks = np.linspace(-0.4, 0.4, 17)
    w_true = svi_total_variance(ks, 0.04, 0.12, -0.5, 0.02, 0.15)
    params = calibrate_svi(ks, w_true)
    w_fit = svi_total_variance(ks, *params)
    assert np.max(np.abs(w_fit - w_true)) < 1e-3
    assert np.all(svi_durrleman_g(ks, *params) >= -1e-4)

    # SABR produces negative skew when rho < 0
    v_low = sabr_implied_vol(100.0, 85.0, 0.5, 0.25, 1.0, -0.6, 0.5)
    v_atm = sabr_implied_vol(100.0, 100.0, 0.5, 0.25, 1.0, -0.6, 0.5)
    v_hi = sabr_implied_vol(100.0, 115.0, 0.5, 0.25, 1.0, -0.6, 0.5)
    assert v_low > v_atm > v_hi

    # Heston COS converges to BSM when vol-of-vol -> 0 and v0 == theta == sig^2
    h_px = heston_cos_price(100.0, 100.0, 0.5, 0.03, 0.0, 0.04, 2.0, 0.04, 1e-3, -0.5, True)
    bs_px = bsm_price(100.0, 100.0, 0.5, 0.03, 0.0, 0.20, True)
    assert abs(h_px - bs_px) < 1e-3

    # Carr-Madan variance swap strike equals flat BSM vol
    strikes = np.linspace(50.0, 180.0, 131)
    f = 100.0 * math.exp(r * t)
    otm = np.array(
        [bsm_price(100.0, ki, t, r, 0.0, 0.25, is_call=(ki >= f)) for ki in strikes],
    )
    k_var = variance_swap_fair_vol(strikes, otm, f, t, r)
    assert abs(k_var - 0.25) < 0.01


def test_inverse_option_hedging_bands_and_rv() -> None:
    btc_px, net_delta = inverse_option_price_btc(100_000.0, 100_000.0, 0.25, 0.0, 0.60, True)
    assert 0.05 < btc_px < 0.20
    assert abs(net_delta - (0.55 - btc_px)) < 0.1

    assert leland_adjusted_vol(0.20, 0.001, 1.0 / 252.0, is_short=True) > 0.20
    assert whalley_wilmott_band(100.0, 0.03, 0.001, 0.01, 0.04, 0.25) > 0.0

    hi = np.array([102.0, 104.0, 103.0, 105.0])
    lo = np.array([98.0, 100.0, 99.0, 101.0])
    op = np.array([100.0, 101.0, 101.0, 102.0])
    cl = np.array([101.0, 102.0, 100.0, 103.0])
    assert parkinson_vol(hi, lo) > 0.0
    assert garman_klass_vol(op, hi, lo, cl) > 0.0
