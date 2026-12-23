#!/usr/bin/env python3
"""Chapter 8 example: L2 order-book simulation, partial fills, and margin accounts."""

from __future__ import annotations

import math
from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import (
    DefaultFillModel,
    LimitOrderPartialFillModel,
    MakerTakerFeeModel,
)
from nautilus_trader.model import (
    AccountType,
    BookAction,
    BookOrder,
    BookType,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderBookDelta,
    OrderBookDeltas,
    OrderSide,
    RecordFlag,
    TimeInForce,
    TraderId,
    Venue,
)
from nautilus_trader.trading import Strategy

from book_lib.data.instruments import btcusdt_binance_perp


# start snippet l2-book-generator
def build_l2_deltas(instrument, n_steps: int = 80) -> list[OrderBookDeltas]:
    """Synthesize a deterministic 3-level L2 order book stream for BTCUSDT-PERP."""
    base_ns = 1_704_067_200_000_000_000
    step_ns = 1_000_000_000  # 1 second
    batches: list[OrderBookDeltas] = []
    seq = 1
    for i in range(n_steps):
        ts = base_ns + (i + 1) * step_ns
        mid = 50_000.0 + 120.0 * math.sin(i / 6.0)
        batch: list[OrderBookDelta] = [OrderBookDelta.clear(instrument.id, seq, ts, ts)]
        seq += 1
        for lvl in range(3):
            bid_px = instrument.make_price(mid - 0.5 - lvl * 1.0)
            ask_px = instrument.make_price(mid + 0.5 + lvl * 1.0)
            sz = instrument.make_qty(0.4 + 0.3 * lvl)
            batch.append(
                OrderBookDelta(
                    instrument.id,
                    BookAction.ADD,
                    BookOrder(OrderSide.BUY, bid_px, sz, lvl + 1),
                    0,
                    seq,
                    ts,
                    ts,
                ),
            )
            seq += 1
            flags = RecordFlag.F_LAST.value if lvl == 2 else 0
            batch.append(
                OrderBookDelta(
                    instrument.id,
                    BookAction.ADD,
                    BookOrder(OrderSide.SELL, ask_px, sz, lvl + 101),
                    flags,
                    seq,
                    ts,
                    ts,
                ),
            )
            seq += 1
        batches.append(OrderBookDeltas(instrument.id, batch))
    return batches
# end snippet l2-book-generator


# start snippet l2-quoting-strategy
class PassiveMakerConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        order_qty: Decimal = Decimal("0.500"),
        max_inventory: Decimal = Decimal("1.500"),
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.order_qty = order_qty
        self.max_inventory = max_inventory


class PassiveMakerStrategy(Strategy):
    """Submits passive post-only limit bids/asks against a live L2 order book."""

    def __init__(self, config: PassiveMakerConfig) -> None:
        super().__init__(config)
        self.delta_batches = 0

    def on_start(self) -> None:
        self.subscribe_book_deltas(
            self.config.instrument_id,
            book_type=BookType.L2_MBP,
            managed=True,
        )

    def on_book_deltas(self, _deltas) -> None:
        self.delta_batches += 1
        if self.delta_batches % 10 != 1:
            return
        book = self.cache.order_book(self.config.instrument_id)
        if book is None or book.best_bid_price() is None or book.best_ask_price() is None:
            return

        inst = self.cache.instrument(self.config.instrument_id)
        self.cancel_all_orders(inst.id)

        net_pos = self.portfolio.net_position(inst.id)
        qty = inst.make_qty(self.config.order_qty)
        if net_pos < self.config.max_inventory:
            bid = self.order_factory.limit(
                inst.id,
                OrderSide.BUY,
                qty,
                book.best_bid_price(),
                time_in_force=TimeInForce.GTC,
                post_only=True,
            )
            self.submit_order(bid)
        if net_pos > -self.config.max_inventory:
            ask = self.order_factory.limit(
                inst.id,
                OrderSide.SELL,
                qty,
                book.best_ask_price(),
                time_in_force=TimeInForce.GTC,
                post_only=True,
            )
            self.submit_order(ask)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
# end snippet l2-quoting-strategy


def run_l2_margin_comparison() -> dict[str, dict[str, object]]:
    """Compare full vs. partial limit fills on an L2_MBP leveraged margin venue."""
    inst = btcusdt_binance_perp()
    deltas = build_l2_deltas(inst)

    configs = [
        (
            "l2_default_fill",
            DefaultFillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=42),
            MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0005")),
        ),
        (
            "l2_partial_fill_rebate",
            LimitOrderPartialFillModel(
                prob_fill_on_limit=0.6,
                prob_slippage=0.0,
                random_seed=42,
            ),
            MakerTakerFeeModel(Decimal("-0.0001"), Decimal("0.0005")),
        ),
    ]

    results: dict[str, dict[str, object]] = {}
    for name, fill_model, fee_model in configs:
        engine = BacktestEngine(
            config=BacktestEngineConfig(
                trader_id=TraderId("L2-001"),
                logging=LoggerConfig(stdout_level=LogLevel.ERROR),
            ),
        )
        engine.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            book_type=BookType.L2_MBP,
            base_currency=Currency.from_str("USDT"),
            starting_balances=[Money(50_000.0, Currency.from_str("USDT"))],
            default_leverage=Decimal(10),
            fill_model=fill_model,
            fee_model=fee_model,
        )
        engine.add_instrument(inst)
        engine.add_data(deltas)
        engine.add_strategy(PassiveMakerStrategy(PassiveMakerConfig(instrument_id=inst.id)))
        engine.run()

        acct = engine.generate_account_report(Venue("BINANCE"))
        final_usdt = float(acct["total"].iloc[-1])
        results[name] = {
            "fills": len(engine.generate_order_fills_report()),
            "positions": len(engine.generate_positions_report()),
            "final_usdt": round(final_usdt, 2),
        }
        engine.dispose()
    return results


if __name__ == "__main__":
    for k, v in run_l2_margin_comparison().items():
        print(f"{k:24s} -> {v}")
