"""Chapter 17: Crypto volatility-breakout strategy on Binance Vision catalog data."""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from pathlib import Path

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import MakerTakerFeeModel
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


# start snippet donchian-vol-breakout
class DonchianBreakoutConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        entry_lookback: int = 48,
        exit_lookback: int = 24,
        trade_size: Decimal = Decimal("0.50"),
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.entry_lookback = entry_lookback
        self.exit_lookback = exit_lookback
        self.trade_size = trade_size


class DonchianBreakoutStrategy(Strategy):
    """Long-only Donchian channel breakout (turtle-style) for crypto spot."""

    def __init__(self, config: DonchianBreakoutConfig) -> None:
        super().__init__(config)
        self.highs: deque[float] = deque(maxlen=config.entry_lookback)
        self.lows: deque[float] = deque(maxlen=config.exit_lookback)

    def on_start(self) -> None:
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        close_px = float(bar.close)
        if len(self.highs) == self.config.entry_lookback:
            inst = self.cache.instrument(self.config.instrument_id)
            qty = inst.make_qty(self.config.trade_size)
            if close_px > max(self.highs) and self.portfolio.is_net_flat(inst.id):
                self.submit_order(self.order_factory.market(inst.id, OrderSide.BUY, qty))
            elif close_px < min(self.lows) and self.portfolio.is_net_long(inst.id):
                self.close_all_positions(inst.id)

        self.highs.append(float(bar.high))
        self.lows.append(float(bar.low))

    def on_stop(self) -> None:
        self.close_all_positions(self.config.instrument_id)
# end snippet donchian-vol-breakout


def run_crypto_breakout_backtest(
    catalog_dir: Path,
    *,
    symbol_id: str = "BTCUSDT.BINANCE",
    entry_lookback: int = 48,
    exit_lookback: int = 24,
) -> dict[str, object]:
    """Run Donchian breakout on a ParquetDataCatalog Binance spot series."""
    catalog = ParquetDataCatalog(str(catalog_dir))
    inst = catalog.instruments(instrument_ids=[symbol_id])[0]
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    bars = catalog.query(NautilusDataType.Bar, identifiers=[str(bar_type)])

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("CRYPTO-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(Decimal("0.001"), Decimal("0.001")),
    )
    engine.add_instrument(inst)
    engine.add_data(bars)
    engine.add_strategy(
        DonchianBreakoutStrategy(
            DonchianBreakoutConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                entry_lookback=entry_lookback,
                exit_lookback=exit_lookback,
            ),
        ),
    )
    engine.run()
    acct = engine.generate_account_report(Venue("BINANCE"))
    final_usdt = float(acct[acct["currency"] == "USDT"]["total"].iloc[-1])
    out = {
        "bars": len(bars),
        "fills": len(engine.generate_order_fills_report()),
        "positions": len(engine.generate_positions_report()),
        "final_usdt": round(final_usdt, 2),
    }
    engine.dispose()
    return out
