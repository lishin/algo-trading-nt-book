"""Unit and deterministic strategy tests for Part IV (Chapters 15–18)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from book_lib.data.binance_vision import klines_zip_to_bars, write_bars_to_catalog
from book_lib.data.instruments import btcusdt_binance_spot
from book_lib.signals.kalman_ou import (
    KalmanHedgeFilter,
    avellaneda_stoikov_quotes,
    estimate_ou_halflife,
)
from strategies.crypto.funding_basis_breakout import run_crypto_breakout_backtest
from strategies.equities.kalman_pairs import run_kalman_pairs_backtest
from strategies.futures.ewmac_vol_target import run_futures_ewmac_backtest
from strategies.hyperliquid.avellaneda_stoikov_mm import run_hyperliquid_as_backtest
from tests.golden_helper import assert_golden

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_kalman_ou_and_avellaneda_stoikov_math() -> None:
    kf = KalmanHedgeFilter()
    for i in range(60):
        x = 100.0 + i * 0.5
        y = 5.0 + 0.4 * x
        _a, beta, _e, _z = kf.update(x, y)
    assert abs(beta - 0.4) < 0.08

    # Mean-reverting OU series has finite positive half-life
    rng = np.random.default_rng(1)
    s = np.zeros(300)
    for t in range(1, 300):
        s[t] = 0.85 * s[t - 1] + rng.normal(0.0, 0.5)
    hl = estimate_ou_halflife(s)
    assert 1.0 < hl < 15.0

    # Long inventory shifts reservation price below mid; short inventory shifts it above
    r_long, b_long, a_long = avellaneda_stoikov_quotes(100.0, 2.0, 1.0, 0.1, 1.5, 1.0)
    r_short, _b_s, _a_s = avellaneda_stoikov_quotes(100.0, -2.0, 1.0, 0.1, 1.5, 1.0)
    assert r_long < 100.0 < r_short
    assert b_long < r_long < a_long


def test_ch15_equities_kalman_pairs() -> None:
    res = run_kalman_pairs_backtest()
    assert res["fills"] > 0
    assert_golden("ch15_kalman_pairs", res)


def test_ch16_futures_ewmac() -> None:
    res = run_futures_ewmac_backtest()
    assert res["fills"] > 0
    assert_golden("ch16_futures_ewmac", res)


def test_ch17_crypto_breakout_offline(tmp_path: Path) -> None:
    inst = btcusdt_binance_spot()
    bars = klines_zip_to_bars(FIXTURES / "btcusdt_1h_sample.zip", inst, "1h")
    cat = tmp_path / "catalog"
    write_bars_to_catalog(cat, inst, bars)
    res = run_crypto_breakout_backtest(cat, entry_lookback=5, exit_lookback=3)
    assert res["bars"] == 20
    assert_golden("ch17_crypto_breakout_offline", res)


def test_ch18_hyperliquid_avellaneda_stoikov() -> None:
    res = run_hyperliquid_as_backtest()
    assert res["fills"] > 0
    assert_golden("ch18_hyperliquid_as_mm", res)
