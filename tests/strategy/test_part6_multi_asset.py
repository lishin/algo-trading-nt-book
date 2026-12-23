"""Unit and strategy tests for Part VI (portfolio risk optimizers + cross-venue arb)."""

from __future__ import annotations

import numpy as np

from book_lib.risk.portfolio import (
    beta_weighted_portfolio_delta,
    fractional_kelly_weights,
    hierarchical_risk_parity,
    historical_var_cvar,
    ledoit_wolf_shrinkage,
    risk_parity_weights,
)
from strategies.multi_asset.cross_venue_combos import run_cross_venue_arb_backtest
from tests.golden_helper import assert_golden


def test_portfolio_optimizers_and_risk_metrics() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, [0.01, 0.02, 0.03, 0.015], size=(300, 4))
    cov = ledoit_wolf_shrinkage(rets, shrink=0.2)
    assert cov.shape == (4, 4)

    w_rp = risk_parity_weights(cov)
    w_hrp = hierarchical_risk_parity(cov)
    assert abs(np.sum(w_rp) - 1.0) < 1e-6 and np.all(w_rp > 0.0)
    assert abs(np.sum(w_hrp) - 1.0) < 1e-6 and np.all(w_hrp > 0.0)
    # Lower-volatility asset 0 gets strictly larger allocation than high-vol asset 2
    assert w_rp[0] > w_rp[2]
    assert w_hrp[0] > w_hrp[2]

    w_kelly = fractional_kelly_weights(rets.mean(axis=0), cov, fraction=0.25, max_gross_leverage=1.5)
    assert np.sum(np.abs(w_kelly)) <= 1.5 + 1e-6

    var95, cvar95 = historical_var_cvar(rets[:, 0], alpha=0.05)
    assert cvar95 <= var95 < 0.0

    bwd = beta_weighted_portfolio_delta([(100.0, 200.0, 1.2), (-50.0, 600.0, 1.0)], benchmark_price=600.0)
    assert abs(bwd - (100.0 * (200.0 / 600.0) * 1.2 - 50.0)) < 1e-9


def test_ch26_cross_venue_binance_hyperliquid_arb() -> None:
    res = run_cross_venue_arb_backtest()
    assert res["fills"] > 10
    assert res["combined_usdt"] > 100_000.0  # Captures oscillating cross-venue basis
    assert_golden("ch26_cross_venue_arb", res)
