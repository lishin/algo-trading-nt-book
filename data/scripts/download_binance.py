#!/usr/bin/env python3
"""Download free Binance Vision historical data and write it to ParquetDataCatalog.

Example:
    uv run python data/scripts/download_binance.py \
        --symbol BTCUSDT --market spot --kind klines --interval 1h \
        --start 2023-01 --end 2025-12
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nautilus_trader.persistence import ParquetDataCatalog

from book_lib.data.binance_vision import (
    aggtrades_zip_to_ticks,
    build_monthly_url,
    download_with_checksum,
    iter_months,
    klines_zip_to_bars,
    write_bars_to_catalog,
)
from book_lib.data.instruments import SPOT_INSTRUMENTS, UM_INSTRUMENTS

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="e.g. BTCUSDT, ETHUSDT")
    parser.add_argument("--market", choices=["spot", "um"], default="spot")
    parser.add_argument("--kind", choices=["klines", "aggTrades"], default="klines")
    parser.add_argument("--interval", default="1h", help="kline interval (1m, 5m, 1h, ...)")
    parser.add_argument("--start", required=True, help="Start month YYYY-MM")
    parser.add_argument("--end", required=True, help="End month YYYY-MM")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--catalog-dir", type=Path, default=REPO_ROOT / "data" / "catalog")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    registry = SPOT_INSTRUMENTS if args.market == "spot" else UM_INSTRUMENTS
    if args.symbol not in registry:
        raise SystemExit(f"Unknown symbol {args.symbol} for market {args.market}")
    instrument = registry[args.symbol]()

    months = iter_months(args.start, args.end)
    all_bars = []
    all_ticks = []

    for ym in months:
        url = build_monthly_url(
            args.market,
            args.kind,
            args.symbol,
            ym,
            args.interval if args.kind == "klines" else None,
        )
        dest = args.raw_dir / "binance" / args.market / args.kind / args.symbol / Path(url).name
        zip_path = download_with_checksum(url, dest, verify=not args.no_verify)
        if args.kind == "klines":
            bars = klines_zip_to_bars(zip_path, instrument, args.interval)
            all_bars.extend(bars)
            print(f"{ym}: {len(bars):,} bars ({zip_path.stat().st_size / 1024:.1f} KiB)")
        else:
            ticks = aggtrades_zip_to_ticks(zip_path, instrument)
            all_ticks.extend(ticks)
            print(f"{ym}: {len(ticks):,} ticks ({zip_path.stat().st_size / 1024:.1f} KiB)")

    if args.kind == "klines":
        all_bars.sort(key=lambda b: b.ts_event)
        write_bars_to_catalog(args.catalog_dir, instrument, all_bars)
        print(f"Wrote {len(all_bars):,} bars for {instrument.id} to {args.catalog_dir}")
    else:
        all_ticks.sort(key=lambda t: t.ts_event)
        args.catalog_dir.mkdir(parents=True, exist_ok=True)
        catalog = ParquetDataCatalog(str(args.catalog_dir))
        catalog.write_instruments([instrument])
        catalog.write_trade_ticks(all_ticks, skip_disjoint_check=True)
        print(f"Wrote {len(all_ticks):,} ticks for {instrument.id} to {args.catalog_dir}")


if __name__ == "__main__":
    main()
