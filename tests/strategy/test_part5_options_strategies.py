"""Deterministic tests for Part V options strategies with golden snapshots."""

from __future__ import annotations

from strategies.options.iron_condor_delta_hedge import (
    run_delta_hedged_strangle_backtest,
    simulate_deribit_inverse_short_straddle_pnl,
)
from tests.golden_helper import assert_golden


def test_ch24_delta_hedged_strangle() -> None:
    res = run_delta_hedged_strangle_backtest()
    assert res["fills"] > 4
    assert res["hedge_rebalances"] > 0
    assert_golden("ch24_delta_hedged_strangle", res)


def test_ch25_deribit_inverse_short_straddle() -> None:
    res = simulate_deribit_inverse_short_straddle_pnl()
    assert res["entry_premium_usd"] > 5_000.0
    assert res["net_pnl_usd"] > 0.0  # Realized vol < 65% IV -> positive VRP
    assert_golden("ch25_deribit_inverse_straddle", res)
