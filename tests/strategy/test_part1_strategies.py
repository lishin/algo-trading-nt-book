"""Deterministic strategy tests for Part I (Chapters 3, 5, and 6) with golden snapshots."""

from __future__ import annotations

from pathlib import Path

from book_lib.data.binance_vision import klines_zip_to_bars, write_bars_to_catalog
from book_lib.data.instruments import btcusdt_binance_spot
from examples.ch03.actor_strategy_msgbus import run_actor_strategy_demo
from examples.ch05.catalog_and_backtest import run_catalog_backtest
from examples.ch06.orders_and_execution import run_execution_scenarios
from tests.golden_helper import assert_golden

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_ch03_actor_strategy_msgbus() -> None:
    res = run_actor_strategy_demo()
    assert res["published"] == res["received"]
    assert res["heartbeats"] >= 4
    assert_golden("ch03_actor_strategy", res)


def test_ch05_catalog_backtest_offline(tmp_path: Path) -> None:
    inst = btcusdt_binance_spot()
    bars = klines_zip_to_bars(FIXTURES / "btcusdt_1h_sample.zip", inst, "1h")
    cat_dir = tmp_path / "catalog"
    write_bars_to_catalog(cat_dir, inst, bars)
    res = run_catalog_backtest(cat_dir, fast_period=3, slow_period=6)
    assert res["bars"] == 20
    assert res["gaps"] == 0
    assert_golden("ch05_catalog_offline", res)


def test_ch06_execution_scenarios() -> None:
    res = run_execution_scenarios()
    assert set(res.keys()) == {"bracket_base", "twap_trailing", "trailing_slippage_latency"}
    assert_golden("ch06_execution_scenarios", res)
