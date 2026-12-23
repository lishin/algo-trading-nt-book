#!/usr/bin/env python3
"""Chapter 3 example: DataActor -> MessageBus Signal -> Strategy + Clock timer."""

from __future__ import annotations

import math
from datetime import timedelta
from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import DataActor, DataActorConfig, LogLevel, Signal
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


# start snippet signal-actor
class MomentumActorConfig(DataActorConfig):
    def __init__(
        self,
        *,
        bar_type: BarType,
        signal_name: str = "ema_spread_bps",
        fast_period: int = 5,
        slow_period: int = 15,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.bar_type = bar_type
        self.signal_name = signal_name
        self.fast_period = fast_period
        self.slow_period = slow_period


class MomentumSignalActor(DataActor):
    """Computes an EMA spread in basis points and publishes it as a Signal."""

    def __init__(self, config: MomentumActorConfig) -> None:
        super().__init__(config)
        self.fast = ExponentialMovingAverage(config.fast_period)
        self.slow = ExponentialMovingAverage(config.slow_period)
        self.published_count = 0

    def on_start(self) -> None:
        self.register_indicator_for_bars(self.config.bar_type, self.fast)
        self.register_indicator_for_bars(self.config.bar_type, self.slow)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.indicators_initialized() or self.slow.value == 0.0:
            return
        spread_bps = 10_000.0 * (self.fast.value - self.slow.value) / self.slow.value
        self.publish_signal(
            name=self.config.signal_name,
            value=round(spread_bps, 4),
            ts_event=bar.ts_event,
        )
        self.published_count += 1
# end snippet signal-actor


# start snippet signal-strategy
class SignalConsumerConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        signal_name: str = "ema_spread_bps",
        threshold_bps: float = 25.0,
        trade_size: Decimal = Decimal("0.20"),
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.signal_name = signal_name
        self.threshold_bps = threshold_bps
        self.trade_size = trade_size


class SignalConsumerStrategy(Strategy):
    """Subscribes to the actor's Signal and logs periodic heartbeat snapshots."""

    def __init__(self, config: SignalConsumerConfig) -> None:
        super().__init__(config)
        self.signals_received = 0
        self.heartbeats = 0

    def on_start(self) -> None:
        self.subscribe_signal(self.config.signal_name)
        self.clock.set_timer(
            name="portfolio_heartbeat",
            interval=timedelta(hours=24),
            callback=self._on_heartbeat,
        )

    def _on_heartbeat(self, _event) -> None:
        # Demonstrate querying Cache and Portfolio from a scheduled timer.
        _ = self.cache.positions_open(instrument_id=self.config.instrument_id)
        self.heartbeats += 1

    def on_signal(self, signal: Signal) -> None:
        if signal.name != self.config.signal_name:
            return
        self.signals_received += 1
        spread_bps = float(signal.value)
        inst = self.cache.instrument(self.config.instrument_id)
        qty = inst.make_qty(self.config.trade_size)

        if spread_bps > self.config.threshold_bps and self.portfolio.is_net_flat(inst.id):
            self.submit_order(self.order_factory.market(inst.id, OrderSide.BUY, qty))
        elif spread_bps < -self.config.threshold_bps and self.portfolio.is_net_long(inst.id):
            self.close_all_positions(inst.id)

    def on_stop(self) -> None:
        self.clock.cancel_timer("portfolio_heartbeat")
        self.close_all_positions(self.config.instrument_id)
# end snippet signal-strategy


def run_actor_strategy_demo() -> dict[str, int]:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("ARCH-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    venue = Venue("BINANCE")
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal("0.001"),
            taker_rate=Decimal("0.001"),
        ),
    )
    inst = TestInstrumentProvider.btcusdt_binance()
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    engine.add_instrument(inst)

    base_ns = 1_704_067_200_000_000_000
    step_ns = 3_600_000_000_000
    bars = [
        Bar(
            bar_type=bar_type,
            open=inst.make_price(42_000.0 + 1_800.0 * math.sin(i / 8.0)),
            high=inst.make_price(42_060.0 + 1_800.0 * math.sin(i / 8.0)),
            low=inst.make_price(41_940.0 + 1_800.0 * math.sin(i / 8.0)),
            close=inst.make_price(42_010.0 + 1_800.0 * math.sin(i / 8.0)),
            volume=inst.make_qty(10.0),
            ts_event=base_ns + (i + 1) * step_ns,
            ts_init=base_ns + (i + 1) * step_ns,
        )
        for i in range(120)
    ]
    engine.add_data(bars)

    actor = MomentumSignalActor(MomentumActorConfig(bar_type=bar_type))
    strategy = SignalConsumerStrategy(SignalConsumerConfig(instrument_id=inst.id))
    engine.add_actor(actor)
    engine.add_strategy(strategy)
    engine.run()

    result = {
        "published": actor.published_count,
        "received": strategy.signals_received,
        "heartbeats": strategy.heartbeats,
        "fills": len(engine.generate_order_fills_report()),
    }
    engine.dispose()
    return result


if __name__ == "__main__":
    print(run_actor_strategy_demo())
