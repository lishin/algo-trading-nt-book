"""Free historical data loader for Binance Vision (https://data.binance.vision).

Downloads monthly or daily ZIP archives with SHA-256 checksum verification,
caches them under ``data/raw/``, converts klines or aggTrades into NautilusTrader
v2 ``Bar`` / ``TradeTick`` objects, and persists them to a ``ParquetDataCatalog``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from nautilus_trader.model import AggressorSide, Bar, BarType, TradeId, TradeTick
from nautilus_trader.persistence import ParquetDataCatalog

BASE_URL = "https://data.binance.vision/data"

INTERVAL_TO_BAR_SPEC: dict[str, str] = {
    "1m": "1-MINUTE-LAST-EXTERNAL",
    "5m": "5-MINUTE-LAST-EXTERNAL",
    "15m": "15-MINUTE-LAST-EXTERNAL",
    "1h": "1-HOUR-LAST-EXTERNAL",
    "4h": "4-HOUR-LAST-EXTERNAL",
    "1d": "1-DAY-LAST-EXTERNAL",
}


# start snippet timestamp-normalizer
def binance_ts_to_ns(raw_ts: int) -> int:
    """Convert a Binance integer timestamp (ms or us) to UNIX nanoseconds.

    Starting in January 2025, Binance Vision spot dumps switched from
    milliseconds (13 digits, ~1.7e12) to microseconds (16 digits, ~1.7e15).
    """
    if raw_ts >= 10**17:
        return raw_ts  # already nanoseconds
    if raw_ts >= 10**14:
        return raw_ts * 1_000  # microseconds -> nanoseconds
    return raw_ts * 1_000_000  # milliseconds -> nanoseconds
# end snippet timestamp-normalizer


def iter_months(start_ym: str, end_ym: str) -> list[str]:
    """Return inclusive list of YYYY-MM strings from start_ym to end_ym."""
    sy, sm = (int(x) for x in start_ym.split("-"))
    ey, em = (int(x) for x in end_ym.split("-"))
    cur = date(sy, sm, 1)
    end = date(ey, em, 1)
    out: list[str] = []
    while cur <= end:
        out.append(f"{cur.year:04d}-{cur.month:02d}")
        cur = date(cur.year + (1 if cur.month == 12 else 0), (cur.month % 12) + 1, 1)
    return out


def build_monthly_url(
    market: str,
    kind: str,
    symbol: str,
    ym: str,
    interval: str | None = None,
) -> str:
    """Build the data.binance.vision URL for a monthly archive."""
    prefix = "spot" if market == "spot" else "futures/um"
    if kind == "klines":
        if not interval:
            raise ValueError("interval is required for klines")
        fname = f"{symbol}-{interval}-{ym}.zip"
        return f"{BASE_URL}/{prefix}/monthly/klines/{symbol}/{interval}/{fname}"
    if kind == "aggTrades":
        fname = f"{symbol}-aggTrades-{ym}.zip"
        return f"{BASE_URL}/{prefix}/monthly/aggTrades/{symbol}/{fname}"
    raise ValueError(f"Unsupported kind: {kind}")


def verify_sha256(file_path: Path, checksum_text: str) -> bool:
    """Verify a file against a Binance Vision .CHECKSUM payload."""
    expected = checksum_text.strip().split()[0].lower()
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest().lower()
    return digest == expected


def download_with_checksum(
    url: str,
    dest_path: Path,
    *,
    verify: bool = True,
    timeout: float = 30.0,
) -> Path:
    """Download ``url`` to ``dest_path`` with local caching and SHA-256 check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "algo-trading-nt-book"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dest_path.write_bytes(resp.read())

    if verify:
        checksum_path = dest_path.with_suffix(dest_path.suffix + ".CHECKSUM")
        if not checksum_path.exists():
            try:
                req = urllib.request.Request(
                    url + ".CHECKSUM",
                    headers={"User-Agent": "algo-trading-nt-book"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    checksum_path.write_bytes(resp.read())
            except urllib.error.HTTPError:
                return dest_path
        if not verify_sha256(dest_path, checksum_path.read_text()):
            dest_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 checksum mismatch for {dest_path.name}")

    return dest_path


def _iter_csv_rows_from_zip(zip_path: Path) -> Iterable[list[str]]:
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV file inside {zip_path}")
        with zf.open(csv_names[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for row in reader:
                if not row:
                    continue
                # Binance futures CSVs include a header row; spot CSVs do not.
                if not row[0].isdigit():
                    continue
                yield row


# start snippet parse-klines
def klines_zip_to_bars(
    zip_path: Path,
    instrument,
    interval: str,
) -> list[Bar]:
    """Convert a Binance Vision klines ZIP archive into NautilusTrader v2 Bars.

    Uses the kline close timestamp as ``ts_event`` so bars are never emitted
    before they have actually closed (preventing look-ahead bias).
    """
    bar_spec = INTERVAL_TO_BAR_SPEC[interval]
    bar_type = BarType.from_str(f"{instrument.id}-{bar_spec}")
    bars: list[Bar] = []
    for row in _iter_csv_rows_from_zip(zip_path):
        # Columns: open_time, open, high, low, close, volume, close_time, ...
        ts_close_ns = binance_ts_to_ns(int(row[6]))
        bars.append(
            Bar(
                bar_type=bar_type,
                open=instrument.make_price(float(row[1])),
                high=instrument.make_price(float(row[2])),
                low=instrument.make_price(float(row[3])),
                close=instrument.make_price(float(row[4])),
                volume=instrument.make_qty(float(row[5])),
                ts_event=ts_close_ns,
                ts_init=ts_close_ns,
            ),
        )
    bars.sort(key=lambda b: b.ts_event)
    return bars
# end snippet parse-klines


def aggtrades_zip_to_ticks(
    zip_path: Path,
    instrument,
) -> list[TradeTick]:
    """Convert a Binance Vision aggTrades ZIP archive into NautilusTrader TradeTicks."""
    ticks: list[TradeTick] = []
    for row in _iter_csv_rows_from_zip(zip_path):
        # Columns: agg_trade_id, price, qty, first_id, last_id, transact_time, is_buyer_maker
        ts_ns = binance_ts_to_ns(int(row[5]))
        is_buyer_maker = row[6].strip().lower() == "true"
        aggressor = AggressorSide.SELL if is_buyer_maker else AggressorSide.BUY
        ticks.append(
            TradeTick(
                instrument_id=instrument.id,
                price=instrument.make_price(float(row[1])),
                size=instrument.make_qty(float(row[2])),
                aggressor_side=aggressor,
                trade_id=TradeId(row[0]),
                ts_event=ts_ns,
                ts_init=ts_ns,
            ),
        )
    ticks.sort(key=lambda t: t.ts_event)
    return ticks


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of basic integrity checks on a sequence of NautilusTrader Bars."""

    count: int
    first_ts_ns: int
    last_ts_ns: int
    duplicate_timestamps: int
    non_monotonic: int
    gap_count: int
    max_gap_multiple: float
    zero_volume_bars: int
    ohlc_violations: int


# start snippet quality-check
def check_bars_quality(bars: list[Bar], expected_step_ns: int) -> DataQualityReport:
    """Inspect a bar series for gaps, duplicates, ordering errors, and bad OHLC."""
    if not bars:
        return DataQualityReport(0, 0, 0, 0, 0, 0, 0.0, 0, 0)

    duplicates = 0
    non_monotonic = 0
    gaps = 0
    max_mult = 1.0
    zero_vol = 0
    ohlc_bad = 0

    prev_ts: int | None = None
    for b in bars:
        if float(b.volume) == 0.0:
            zero_vol += 1
        hi, lo = float(b.high), float(b.low)
        op, cl = float(b.open), float(b.close)
        if hi < max(op, cl, lo) or lo > min(op, cl, hi):
            ohlc_bad += 1
        if prev_ts is not None:
            dt = b.ts_event - prev_ts
            if dt == 0:
                duplicates += 1
            elif dt < 0:
                non_monotonic += 1
            else:
                mult = dt / expected_step_ns
                if mult > 1.5:
                    gaps += 1
                max_mult = max(max_mult, mult)
        prev_ts = b.ts_event

    return DataQualityReport(
        count=len(bars),
        first_ts_ns=bars[0].ts_event,
        last_ts_ns=bars[-1].ts_event,
        duplicate_timestamps=duplicates,
        non_monotonic=non_monotonic,
        gap_count=gaps,
        max_gap_multiple=round(max_mult, 2),
        zero_volume_bars=zero_vol,
        ohlc_violations=ohlc_bad,
    )
# end snippet quality-check


# start snippet catalog-write
def write_bars_to_catalog(
    catalog_path: Path,
    instrument,
    bars: list[Bar],
) -> ParquetDataCatalog:
    """Persist an instrument and its bars to a NautilusTrader ParquetDataCatalog."""
    catalog_path.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(catalog_path))
    catalog.write_instruments([instrument])
    if bars:
        catalog.write_bars(bars, skip_disjoint_check=True)
    return catalog
# end snippet catalog-write
