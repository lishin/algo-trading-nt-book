#!/usr/bin/env python3
"""Chapter 6 example: Bracket orders, trailing stops, TWAP, and fill/fee comparisons."""

from __future__ import annotations

import math
from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import (
    BacktestEngineConfig,
    ExecutionAlgorithmConfig,
    LoggerConfig,
    StrategyConfig,
)
from nautilus_trader.execution import (
    DefaultFillModel,
    MakerTakerFeeModel,
    OneTickSlippageFillModel,
    StaticLatencyModel,
)
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    Currency,
    ExecAlgorithmId,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    OrderType,
    TimeInForce,
    TraderId,
    TrailingOffsetType,
    TriggerType,
    Venue,
)
from nautilus_trader.testkit.providers import TestInstrumentProvider
from nautilus_trader.trading import Strategy


def _make_bars(inst, bar_type: BarType, n: int = 160) -> list[Bar]:
    base_ns = 1_704_067_200_000_000_000
    step_ns = 60_000_000_000  # 1 minute
    bars: list[Bar] = []
    for i in range(n):
        mid = 2_500.0 + 90.0 * math.sin(i / 10.0) + 0.4 * i
        ts = base_ns + (i + 1) * step_ns
        bars.append(
            Bar(
                bar_type=bar_type,
                open=inst.make_price(mid - 1.5),
                high=inst.make_price(mid + 6.0),
                low=inst.make_price(mid - 6.0),
                close=inst.make_price(mid + 1.5),
                volume=inst.make_qty(15.0),
                ts_event=ts,
                ts_init=ts,
            ),
        )
    return bars


# start snippet bracket-strategy
class BracketConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        trade_size: Decimal = Decimal("1.0"),
        sl_offset: float = 18.0,
        tp_offset: float = 36.0,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.trade_size = trade_size
        self.sl_offset = sl_offset
        self.tp_offset = tp_offset


class BracketBreakoutStrategy(Strategy):
    """Submits a MARKET entry attached to OCO stop-loss and take-profit legs."""

    def __init__(self, config: BracketConfig) -> None:
        super().__init__(config)
        self.fast = ExponentialMovingAverage(5)
        self.slow = ExponentialMovingAverage(15)
        self.brackets_submitted = 0

    def on_start(self) -> None:
        self.register_indicator_for_bars(self.config.bar_type, self.fast)
        self.register_indicator_for_bars(self.config.bar_type, self.slow)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.indicators_initialized():
            return
        inst = self.cache.instrument(self.config.instrument_id)
        if self.fast.value > self.slow.value and self.portfolio.is_net_flat(inst.id):
            if self.cache.orders_open(instrument_id=inst.id):
                return
            ref = float(bar.close)
            order_list = self.order_factory.bracket(
                instrument_id=inst.id,
                order_side=OrderSide.BUY,
                quantity=inst.make_qty(self.config.trade_size),
                entry_order_type=OrderType.MARKET,
                sl_trigger_price=inst.make_price(ref - self.config.sl_offset),
                tp_price=inst.make_price(ref + self.config.tp_offset),
                time_in_force=TimeInForce.GTC,
            )
            self.submit_order_list(order_list)
            self.brackets_submitted += 1

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
# end snippet bracket-strategy


# start snippet trailing-twap-strategy
class TwapTrailingConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        trade_size: Decimal = Decimal("1.0"),
        use_twap: bool = False,
        trail_offset: Decimal = Decimal("15.0"),
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.trade_size = trade_size
        self.use_twap = use_twap
        self.trail_offset = trail_offset


class TwapTrailingStrategy(Strategy):
    """Enters via market (or TWAP slices) and exits via a trailing stop or EMA cross."""

    def __init__(self, config: TwapTrailingConfig) -> None:
        super().__init__(config)
        self.fast = ExponentialMovingAverage(5)
        self.slow = ExponentialMovingAverage(15)
        self.twap_id = ExecAlgorithmId("TWAP")
        self.twap_params = {"horizon_secs": "20.0", "interval_secs": "5.0"}

    def on_start(self) -> None:
        self.register_indicator_for_bars(self.config.bar_type, self.fast)
        self.register_indicator_for_bars(self.config.bar_type, self.slow)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.indicators_initialized():
            return
        inst = self.cache.instrument(self.config.instrument_id)
        if self.fast.value > self.slow.value and self.portfolio.is_net_flat(inst.id):
            if self.cache.orders_open(instrument_id=inst.id):
                return
            entry = self.order_factory.market(
                instrument_id=inst.id,
                order_side=OrderSide.BUY,
                quantity=inst.make_qty(self.config.trade_size),
                exec_algorithm_id=self.twap_id if self.config.use_twap else None,
                exec_algorithm_params=self.twap_params if self.config.use_twap else None,
            )
            self.submit_order(entry)
        elif self.fast.value < self.slow.value and self.portfolio.is_net_long(inst.id):
            self.cancel_all_orders(inst.id)
            self.close_all_positions(inst.id)

    def on_order_filled(self, event) -> None:
        if event.order_side != OrderSide.BUY:
            return
        inst = self.cache.instrument(self.config.instrument_id)
        if self.cache.orders_open(instrument_id=inst.id):
            return
        trail = self.order_factory.trailing_stop_market(
            instrument_id=inst.id,
            order_side=OrderSide.SELL,
            quantity=event.last_qty,
            trailing_offset=self.config.trail_offset,
            trailing_offset_type=TrailingOffsetType.PRICE,
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self.submit_order(trail)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
# end snippet trailing-twap-strategy


# start snippet execution-comparison
def run_execution_scenarios() -> dict[str, dict[str, object]]:
    """Compare bracket, TWAP+trailing, and fill/fee/latency models deterministically."""
    inst = TestInstrumentProvider.ethusdt_binance()
    bar_type = BarType.from_str(f"{inst.id}-1-MINUTE-LAST-EXTERNAL")
    bars = _make_bars(inst, bar_type)

    scenarios = [
        (
            "bracket_base",
            "bracket",
            DefaultFillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=42),
            MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0005")),
            None,
        ),
        (
            "twap_trailing",
            "twap",
            DefaultFillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=42),
            MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0005")),
            None,
        ),
        (
            "trailing_slippage_latency",
            "trailing",
            OneTickSlippageFillModel(
                prob_fill_on_limit=0.8,
                prob_slippage=1.0,
                random_seed=42,
            ),
            MakerTakerFeeModel(Decimal("0.0010"), Decimal("0.0010")),
            StaticLatencyModel(
                base_latency_nanos=50_000_000,
                insert_latency_nanos=10_000_000,
                update_latency_nanos=10_000_000,
                cancel_latency_nanos=10_000_000,
            ),
        ),
    ]

    out: dict[str, dict[str, object]] = {}
    for name, mode, fill_model, fee_model, latency_model in scenarios:
        engine = BacktestEngine(
            config=BacktestEngineConfig(
                trader_id=TraderId("EXEC-001"),
                logging=LoggerConfig(stdout_level=LogLevel.ERROR),
            ),
        )
        engine.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            base_currency=None,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            fill_model=fill_model,
            fee_model=fee_model,
            latency_model=latency_model,
        )
        engine.add_instrument(inst)
        engine.add_data(bars)

        if mode == "bracket":
            engine.add_strategy(
                BracketBreakoutStrategy(
                    BracketConfig(instrument_id=inst.id, bar_type=bar_type),
                ),
            )
        else:
            if mode == "twap":
                engine.add_native_exec_algorithm(
                    "TwapAlgorithm",
                    ExecutionAlgorithmConfig(exec_algorithm_id=ExecAlgorithmId("TWAP")),
                )
            engine.add_strategy(
                TwapTrailingStrategy(
                    TwapTrailingConfig(
                        instrument_id=inst.id,
                        bar_type=bar_type,
                        use_twap=(mode == "twap"),
                    ),
                ),
            )

        engine.run()
        acct = engine.generate_account_report(Venue("BINANCE"))
        final_usdt = float(acct[acct["currency"] == "USDT"]["total"].iloc[-1])
        out[name] = {
            "fills": len(engine.generate_order_fills_report()),
            "positions": len(engine.generate_positions_report()),
            "final_usdt": round(final_usdt, 2),
        }
        engine.dispose()
    return out
# end snippet execution-comparison


if __name__ == "__main__":
    for k, v in run_execution_scenarios().items():
        print(f"{k:28s} -> {v}")
