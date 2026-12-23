#!/usr/bin/env python3
"""Chapter 2 smoke test: verify NautilusTrader 2.x installation offline."""

from __future__ import annotations

import platform
import sys
from decimal import Decimal

import nautilus_trader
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
    OmsType,
    OrderSide,
    TraderId,
    Venue,
)
from nautilus_trader.testkit.providers import TestInstrumentProvider
from nautilus_trader.trading import Strategy


# start snippet smoke-strategy
class SmokeEMAConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        trade_size: Decimal,
        fast_period: int = 5,
        slow_period: int = 12,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.trade_size = trade_size
        self.fast_period = fast_period
        self.slow_period = slow_period


class SmokeEMAStrategy(Strategy):
    def __init__(self, config: SmokeEMAConfig) -> None:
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
# end snippet smoke-strategy


def _synthetic_bars(instrument, bar_type: BarType, n: int = 80) -> list[Bar]:
    """Generate a deterministic sinusoidal price series (zero network dependency)."""
    import math

    base_ns = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
    step_ns = 3_600_000_000_000  # 1 hour
    bars: list[Bar] = []
    for i in range(n):
        mid = 42_000.0 + 1_200.0 * math.sin(i / 6.0) + 15.0 * i
        ts = base_ns + (i + 1) * step_ns
        bars.append(
            Bar(
                bar_type=bar_type,
                open=instrument.make_price(mid - 10.0),
                high=instrument.make_price(mid + 40.0),
                low=instrument.make_price(mid - 40.0),
                close=instrument.make_price(mid + 10.0),
                volume=instrument.make_qty(5.0),
                ts_event=ts,
                ts_init=ts,
            ),
        )
    return bars


# start snippet smoke-run
def run_smoke_test() -> dict[str, object]:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("SMOKE-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    venue = Venue("BINANCE")
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[
            Money(100_000.0, Currency.from_str("USDT")),
            Money(0.0, Currency.from_str("BTC")),
        ],
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal("0.001"),
            taker_rate=Decimal("0.001"),
        ),
    )
    inst = TestInstrumentProvider.btcusdt_binance()
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    engine.add_instrument(inst)
    engine.add_data(_synthetic_bars(inst, bar_type))
    engine.add_strategy(
        SmokeEMAStrategy(
            SmokeEMAConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                trade_size=Decimal("0.25"),
            ),
        ),
    )
    engine.run()

    fills = engine.generate_order_fills_report()
    positions = engine.generate_positions_report()
    result = {
        "nautilus_version": nautilus_trader.__version__,
        "fills": len(fills),
        "positions": len(positions),
    }
    engine.dispose()
    return result
# end snippet smoke-run


if __name__ == "__main__":
    print(f"Python:         {sys.version.split()[0]} ({platform.machine()})")
    res = run_smoke_test()
    print(f"NautilusTrader: {res['nautilus_version']}")
    print(f"Fills:          {res['fills']}, Positions: {res['positions']}")
