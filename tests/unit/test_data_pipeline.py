"""Offline unit tests for book_lib.data (Binance Vision loader + catalog)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from nautilus_trader.model import AggressorSide, NautilusDataType

from book_lib.data.binance_vision import (
    aggtrades_zip_to_ticks,
    binance_ts_to_ns,
    build_monthly_url,
    check_bars_quality,
    iter_months,
    klines_zip_to_bars,
    verify_sha256,
    write_bars_to_catalog,
)
from book_lib.data.instruments import btcusdt_binance_spot

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
HOUR_NS = 3_600_000_000_000


def test_binance_ts_to_ns_handles_ms_us_ns() -> None:
    # 2024-01-01T00:00:00Z in ms, us, ns
    assert binance_ts_to_ns(1_704_067_200_000) == 1_704_067_200_000_000_000
    assert binance_ts_to_ns(1_735_689_600_000_000) == 1_735_689_600_000_000_000
    assert binance_ts_to_ns(1_735_689_600_000_000_000) == 1_735_689_600_000_000_000


def test_iter_months_and_url_builder() -> None:
    assert iter_months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    url = build_monthly_url("spot", "klines", "BTCUSDT", "2025-01", "1h")
    assert url.endswith("/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2025-01.zip")


def test_verify_sha256(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"nautilus-v2")
    digest = hashlib.sha256(b"nautilus-v2").hexdigest()
    assert verify_sha256(p, f"{digest}  sample.bin\n")
    assert not verify_sha256(p, "0" * 64 + "  sample.bin\n")


def test_klines_zip_to_bars_ms_and_us_and_catalog_roundtrip(tmp_path: Path) -> None:
    inst = btcusdt_binance_spot()
    bars_ms = klines_zip_to_bars(FIXTURES / "btcusdt_1h_sample.zip", inst, "1h")
    bars_us = klines_zip_to_bars(FIXTURES / "btcusdt_1h_2025_us_sample.zip", inst, "1h")

    assert len(bars_ms) == 20
    assert len(bars_us) == 10
    assert bars_ms[0].ts_event > 1_704_067_200_000_000_000
    assert bars_us[0].ts_event > 1_735_689_600_000_000_000

    rep = check_bars_quality(bars_ms, expected_step_ns=HOUR_NS)
    assert rep.count == 20
    assert rep.duplicate_timestamps == 0
    assert rep.non_monotonic == 0
    assert rep.gap_count == 0
    assert rep.ohlc_violations == 0

    cat = write_bars_to_catalog(tmp_path / "catalog", inst, bars_ms)
    loaded = cat.query(NautilusDataType.Bar, identifiers=[str(bars_ms[0].bar_type)])
    assert len(loaded) == 20
    assert loaded[0].close == bars_ms[0].close


def test_aggtrades_zip_to_ticks() -> None:
    inst = btcusdt_binance_spot()
    ticks = aggtrades_zip_to_ticks(FIXTURES / "btcusdt_aggtrades_sample.zip", inst)
    assert len(ticks) == 15
    assert ticks[0].aggressor_side == AggressorSide.SELL
    assert ticks[1].aggressor_side == AggressorSide.BUY
