"""Deterministic strategy tests for Part II (Chapters 7–10) with golden snapshots."""

from __future__ import annotations

from pathlib import Path

from book_lib.data.binance_vision import klines_zip_to_bars, write_bars_to_catalog
from book_lib.data.instruments import btcusdt_binance_spot
from examples.ch07.backtest_node_ema import run_high_level_node, run_low_level_engine
from examples.ch08.l2_margin_simulation import run_l2_margin_comparison
from examples.ch09.performance_tearsheet import run_analytics_demo
from tests.golden_helper import assert_golden

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_ch07_node_matches_engine_offline(tmp_path: Path) -> None:
    inst = btcusdt_binance_spot()
    bars = klines_zip_to_bars(FIXTURES / "btcusdt_1h_sample.zip", inst, "1h")
    cat_dir = tmp_path / "catalog"
    write_bars_to_catalog(cat_dir, inst, bars)

    hi = run_high_level_node(cat_dir, fast_period=3, slow_period=6)
    lo = run_low_level_engine(cat_dir, fast_period=3, slow_period=6)
    assert hi == lo
    assert_golden("ch07_node_engine_parity", hi)


def test_ch08_l2_margin_simulation() -> None:
    res = run_l2_margin_comparison()
    assert res["l2_default_fill"]["fills"] > 0
    assert res["l2_partial_fill_rebate"]["final_usdt"] > res["l2_default_fill"]["final_usdt"]
    assert_golden("ch08_l2_margin", res)


def test_ch09_analytics_demo_offline(tmp_path: Path) -> None:
    inst = btcusdt_binance_spot()
    bars = klines_zip_to_bars(FIXTURES / "btcusdt_1h_sample.zip", inst, "1h")
    cat_dir = tmp_path / "catalog"
    write_bars_to_catalog(cat_dir, inst, bars)

    res = run_analytics_demo(cat_dir, fast_period=3, slow_period=6)
    assert "gain_to_pain" in res
    assert "max_drawdown" in res
    assert_golden("ch09_analytics_offline", res)
