#!/usr/bin/env python3
"""Chapter 5 example: Query ParquetDataCatalog, run quality checks, and backtest."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    Currency,
    InstrumentId,
    Money,
    NautilusDataType,
    OmsType,
    OrderSide,
    TraderId,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog
from nautilus_trader.trading import Strategy

from book_lib.data.binance_vision import (
    check_bars_quality,
    klines_zip_to_bars,
    write_bars_to_catalog,
)
from book_lib.data.instruments import btcusdt_binance_spot

REPO_ROOT = Path(__file__).resolve().parents[2]
HOUR_NS = 3_600_000_000_000


class CatalogEMAConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        trade_size: Decimal,
        fast_period: int = 20,
        slow_period: int = 60,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.trade_size = trade_size
        self.fast_period = fast_period
        self.slow_period = slow_period


class CatalogEMAStrategy(Strategy):
    def __init__(self, config: CatalogEMAConfig) -> None:
        super().__init__(config)
        self.fast = ExponentialMovingAverage(config.fast_period)
        self.slow = ExponentialMovingAverage(config.slow_period)

    def on_start(self) -> None:
        self.register_indicator_for_bars(self.config.bar_type, self.fast)
        self.register_indicator_for_bars(self.config.bar_type, self.slow)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, _bar: Bar) -> None:
        if not self.indicators_initialized():
            return
        inst = self.cache.instrument(self.config.instrument_id)
        qty = inst.make_qty(self.config.trade_size)
        if self.fast.value > self.slow.value and self.portfolio.is_net_flat(inst.id):
            self.submit_order(self.order_factory.market(inst.id, OrderSide.BUY, qty))
        elif self.fast.value < self.slow.value and self.portfolio.is_net_long(inst.id):
            self.close_all_positions(inst.id)

    def on_stop(self) -> None:
        self.close_all_positions(self.config.instrument_id)


# start snippet catalog-backtest
def run_catalog_backtest(
    catalog_dir: Path,
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
    fast_period: int = 20,
    slow_period: int = 60,
) -> dict[str, object]:
    """Load BTCUSDT 1h bars from ParquetDataCatalog, validate, and backtest."""
    catalog = ParquetDataCatalog(str(catalog_dir))
    instruments = catalog.instruments(instrument_ids=["BTCUSDT.BINANCE"])
    instrument = instruments[0]
    bar_type = BarType.from_str(f"{instrument.id}-1-HOUR-LAST-EXTERNAL")
    bars = catalog.query(
        NautilusDataType.Bar,
        identifiers=[str(bar_type)],
        start=start_ns,
        end=end_ns,
    )
    quality = check_bars_quality(bars, expected_step_ns=HOUR_NS)

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("DATA-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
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
    engine.add_instrument(instrument)
    engine.add_data(bars)
    engine.add_strategy(
        CatalogEMAStrategy(
            CatalogEMAConfig(
                instrument_id=instrument.id,
                bar_type=bar_type,
                trade_size=Decimal("0.50"),
                fast_period=fast_period,
                slow_period=slow_period,
            ),
        ),
    )
    engine.run()

    fills = engine.generate_order_fills_report()
    positions = engine.generate_positions_report()
    acct = engine.generate_account_report(Venue("BINANCE"))
    final_usdt = float(acct[acct["currency"] == "USDT"]["total"].iloc[-1])

    engine.dispose()
    return {
        "bars": quality.count,
        "gaps": quality.gap_count,
        "duplicates": quality.duplicate_timestamps,
        "ohlc_violations": quality.ohlc_violations,
        "fills": len(fills),
        "positions": len(positions),
        "final_usdt": round(final_usdt, 2),
    }
# end snippet catalog-backtest


if __name__ == "__main__":
    default_catalog = REPO_ROOT / "data" / "catalog"
    if not default_catalog.exists() or not any(default_catalog.rglob("*.parquet")):
        # Offline fallback: populate a temporary catalog from the committed fixture.
        tmp_cat = REPO_ROOT / "data" / "catalog_sample"
        inst = btcusdt_binance_spot()
        sample_zip = REPO_ROOT / "tests" / "fixtures" / "btcusdt_1h_sample.zip"
        write_bars_to_catalog(tmp_cat, inst, klines_zip_to_bars(sample_zip, inst, "1h"))
        print(run_catalog_backtest(tmp_cat, fast_period=3, slow_period=6))
    else:
        print(run_catalog_backtest(default_catalog))
