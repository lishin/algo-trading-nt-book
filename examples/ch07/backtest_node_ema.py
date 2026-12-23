#!/usr/bin/env python3
"""Chapter 7 example: Low-level BacktestEngine vs. high-level BacktestNode parity."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from nautilus_trader.backtest import BacktestEngine, BacktestNode
from nautilus_trader.common import LogLevel
from nautilus_trader.config import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestRunConfig,
    BacktestVenueConfig,
    DataCatalogConfig,
    LoggerConfig,
)
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BarType,
    BookType,
    Currency,
    Money,
    NautilusDataType,
    OmsType,
    TraderId,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog

from book_lib.data.binance_vision import klines_zip_to_bars, write_bars_to_catalog
from book_lib.data.instruments import btcusdt_binance_spot
from examples.ch05.catalog_and_backtest import CatalogEMAConfig, CatalogEMAStrategy

REPO_ROOT = Path(__file__).resolve().parents[2]


# start snippet high-level-node
def run_high_level_node(
    catalog_dir: Path,
    *,
    fast_period: int = 20,
    slow_period: int = 60,
    trade_size: Decimal = Decimal("0.50"),
) -> dict[str, object]:
    """Run an EMA cross strategy via declarative BacktestNode + ParquetDataCatalog."""
    inst = btcusdt_binance_spot()
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")

    run_config = BacktestRunConfig(
        venues=[
            BacktestVenueConfig(
                name="BINANCE",
                oms_type=OmsType.NETTING,
                account_type=AccountType.CASH,
                book_type=BookType.L1_MBP,
                base_currency=None,
                starting_balances=["100_000.00 USDT"],
                fee_model=MakerTakerFeeModel(
                    maker_rate=Decimal("0.001"),
                    taker_rate=Decimal("0.001"),
                ),
            ),
        ],
        data=[
            BacktestDataConfig(
                data_type=NautilusDataType.Bar,
                catalog=DataCatalogConfig(path=str(catalog_dir)),
                instrument_id=inst.id,
                bar_types=[str(bar_type)],
            ),
        ],
        engine=BacktestEngineConfig(
            trader_id=TraderId("NODE-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
        dispose_on_completion=False,
    )

    node = BacktestNode(configs=[run_config])
    node.build()
    node.add_strategy(
        run_config.id,
        CatalogEMAStrategy(
            CatalogEMAConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                trade_size=trade_size,
                fast_period=fast_period,
                slow_period=slow_period,
            ),
        ),
    )
    results = node.run()
    acct = node.generate_account_report(run_config.id, Venue("BINANCE"))
    final_usdt = float(acct[acct["currency"] == "USDT"]["total"].iloc[-1])
    summary = {
        "total_orders": results[0].total_orders,
        "total_positions": results[0].total_positions,
        "final_usdt": round(final_usdt, 2),
    }
    node.dispose()
    return summary
# end snippet high-level-node


def run_low_level_engine(
    catalog_dir: Path,
    *,
    fast_period: int = 20,
    slow_period: int = 60,
    trade_size: Decimal = Decimal("0.50"),
) -> dict[str, object]:
    """Equivalent low-level BacktestEngine run for parity verification."""
    catalog = ParquetDataCatalog(str(catalog_dir))
    inst = catalog.instruments(instrument_ids=["BTCUSDT.BINANCE"])[0]
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    bars = catalog.query(NautilusDataType.Bar, identifiers=[str(bar_type)])

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("ENGINE-001"),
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
    engine.add_instrument(inst)
    engine.add_data(bars)
    engine.add_strategy(
        CatalogEMAStrategy(
            CatalogEMAConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                trade_size=trade_size,
                fast_period=fast_period,
                slow_period=slow_period,
            ),
        ),
    )
    engine.run()
    acct = engine.generate_account_report(Venue("BINANCE"))
    final_usdt = float(acct[acct["currency"] == "USDT"]["total"].iloc[-1])
    summary = {
        "total_orders": len(engine.generate_orders_report()),
        "total_positions": len(engine.generate_positions_report()),
        "final_usdt": round(final_usdt, 2),
    }
    engine.dispose()
    return summary


if __name__ == "__main__":
    cat = REPO_ROOT / "data" / "catalog"
    if not cat.exists() or not any(cat.rglob("*.parquet")):
        cat = REPO_ROOT / "data" / "catalog_sample"
        inst = btcusdt_binance_spot()
        z = REPO_ROOT / "tests" / "fixtures" / "btcusdt_1h_sample.zip"
        write_bars_to_catalog(cat, inst, klines_zip_to_bars(z, inst, "1h"))
        hi = run_high_level_node(cat, fast_period=3, slow_period=6)
        lo = run_low_level_engine(cat, fast_period=3, slow_period=6)
    else:
        hi = run_high_level_node(cat)
        lo = run_low_level_engine(cat)
    print("BacktestNode:  ", hi)
    print("BacktestEngine:", lo)
    assert hi == lo, "Low-level and high-level results diverged!"
