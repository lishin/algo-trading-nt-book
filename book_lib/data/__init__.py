"""Free-data ingestion utilities for the companion repository."""

from book_lib.data.binance_vision import (
    DataQualityReport,
    aggtrades_zip_to_ticks,
    binance_ts_to_ns,
    check_bars_quality,
    download_with_checksum,
    klines_zip_to_bars,
    write_bars_to_catalog,
)
from book_lib.data.instruments import (
    btcusdt_binance_perp,
    btcusdt_binance_spot,
    ethusdt_binance_spot,
)

__all__ = [
    "DataQualityReport",
    "aggtrades_zip_to_ticks",
    "binance_ts_to_ns",
    "btcusdt_binance_perp",
    "btcusdt_binance_spot",
    "check_bars_quality",
    "download_with_checksum",
    "ethusdt_binance_spot",
    "klines_zip_to_bars",
    "write_bars_to_catalog",
]
