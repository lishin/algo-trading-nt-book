#!/usr/bin/env python3
"""Chapter 9 example: PortfolioAnalyzer, custom PortfolioStatistic, and tearsheet."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BarType,
    Currency,
    Money,
    NautilusDataType,
    OmsType,
    TraderId,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog

from book_lib.analytics.metrics import (
    GainToPainRatio,
    compute_drawdown_series,
    summarize_equity_curve,
)
from book_lib.data.binance_vision import klines_zip_to_bars, write_bars_to_catalog
from book_lib.data.instruments import btcusdt_binance_spot
from examples.ch05.catalog_and_backtest import CatalogEMAConfig, CatalogEMAStrategy

REPO_ROOT = Path(__file__).resolve().parents[2]


# start snippet analyzer-tearsheet
def run_analytics_demo(
    catalog_dir: Path,
    *,
    fast_period: int = 20,
    slow_period: int = 60,
    plot_path: Path | None = None,
) -> dict[str, object]:
    """Run a backtest, register a custom PortfolioStatistic, and render a tearsheet."""
    catalog = ParquetDataCatalog(str(catalog_dir))
    inst = catalog.instruments(instrument_ids=["BTCUSDT.BINANCE"])[0]
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    bars = catalog.query(NautilusDataType.Bar, identifiers=[str(bar_type)])

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("PERF-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    # Register our custom GainToPainRatio statistic directly on Portfolio (v2 API)
    engine.portfolio.register_statistic(GainToPainRatio())

    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal("0.001"),
            taker_rate=Decimal("0.001"),
        ),
    )
    engine.add_instrument(inst)
    engine.add_data(bars)
    engine.add_strategy(
        CatalogEMAStrategy(
            CatalogEMAConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                trade_size=Decimal("0.50"),
                fast_period=fast_period,
                slow_period=slow_period,
            ),
        ),
    )
    engine.run()

    result = engine.get_result()
    ret_stats = result.stats_returns
    pnl_stats = result.stats_pnls.get("USDT", {})
    gen_stats = result.stats_general

    # Build true mark-to-market (MTM) daily equity for a multi-currency CASH account:
    # NAV(t) = USDT_balance(t) + BTC_balance(t) * close_price(t)
    acct = engine.generate_account_report(Venue("BINANCE"))
    acct.index = pd.to_datetime(acct.index, utc=True)
    usdt = acct[acct["currency"] == "USDT"]["total"].astype(float)
    btc = acct[acct["currency"] == "BTC"]["total"].astype(float)
    usdt_d = usdt[~usdt.index.duplicated(keep="last")].sort_index().resample("1D").last().ffill()
    btc_d = btc[~btc.index.duplicated(keep="last")].sort_index().resample("1D").last().ffill()

    close_s = pd.Series(
        [float(b.close) for b in bars],
        index=pd.to_datetime([b.ts_event for b in bars], unit="ns", utc=True),
    ).resample("1D").last().ffill()

    aligned = pd.DataFrame({"usdt": usdt_d, "btc": btc_d, "close": close_s}).ffill().fillna(0.0)
    daily_eq = (aligned["usdt"] + aligned["btc"] * aligned["close"]).dropna()
    daily_eq = daily_eq[daily_eq > 0.0]
    eq_summary = summarize_equity_curve(daily_eq, periods_per_year=365.0)

    if plot_path is not None and len(daily_eq) >= 2:
        _save_bw_tearsheet(daily_eq, plot_path)

    out = {
        "nautilus_sharpe": round(float(ret_stats.get("Sharpe Ratio (252 days)", 0.0)), 4),
        "nautilus_sortino": round(float(ret_stats.get("Sortino Ratio (252 days)", 0.0)), 4),
        "gain_to_pain": round(float(ret_stats.get("Gain To Pain Ratio", 0.0)), 4),
        "win_rate": round(float(gen_stats.get("Win Rate", 0.0)), 4),
        "profit_factor": round(float(ret_stats.get("Profit Factor", 0.0)), 4),
        "pnl_total": round(float(pnl_stats.get("PnL (total)", 0.0)), 2),
        **eq_summary,
    }
    engine.dispose()
    return out
# end snippet analyzer-tearsheet


def _save_bw_tearsheet(daily_eq: pd.Series, plot_path: Path) -> None:
    """Render a high-contrast grayscale tearsheet suitable for KDP B&W printing."""
    dd = compute_drawdown_series(daily_eq) * 100.0
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(6.2, 4.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    ax1.plot(daily_eq.index, daily_eq.values, color="black", linewidth=1.2)
    ax1.set_ylabel("Equity (USDT)")
    ax1.set_title("BTCUSDT.BINANCE 1h EMA(20/60) — Equity & Drawdown")
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#888888", alpha=0.6)

    ax2.fill_between(dd.index, dd.values, 0.0, color="#666666", alpha=0.45)
    ax2.plot(dd.index, dd.values, color="black", linewidth=0.9)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date (UTC)")
    ax2.grid(True, linestyle="--", linewidth=0.5, color="#888888", alpha=0.6)

    import matplotlib.dates as mdates

    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    cat = REPO_ROOT / "data" / "catalog"
    if not cat.exists() or not any(cat.rglob("*.parquet")):
        cat = REPO_ROOT / "data" / "catalog_sample"
        inst = btcusdt_binance_spot()
        z = REPO_ROOT / "tests" / "fixtures" / "btcusdt_1h_sample.zip"
        write_bars_to_catalog(cat, inst, klines_zip_to_bars(z, inst, "1h"))
        print(run_analytics_demo(cat, fast_period=3, slow_period=6))
    else:
        print(run_analytics_demo(cat))
