"""Chapter 15: Equities pairs trading with online Kalman hedge ratio (IB)."""

from __future__ import annotations

import math

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import PerContractFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    Currency,
    Equity,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    Price,
    Quantity,
    Symbol,
    TraderId,
    Venue,
)
from nautilus_trader.trading import Strategy

from book_lib.signals.kalman_ou import KalmanHedgeFilter


# start snippet kalman-pairs-strategy
class KalmanPairsConfig(StrategyConfig):
    def __init__(
        self,
        *,
        leg_y_id: InstrumentId,
        leg_x_id: InstrumentId,
        bar_type_y: BarType,
        bar_type_x: BarType,
        base_shares: int = 100,
        entry_z: float = 1.5,
        exit_z: float = 0.25,
        warmup: int = 20,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.leg_y_id = leg_y_id
        self.leg_x_id = leg_x_id
        self.bar_type_y = bar_type_y
        self.bar_type_x = bar_type_x
        self.base_shares = base_shares
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.warmup = warmup


class KalmanPairsStrategy(Strategy):
    """Market-neutral equity pairs strategy using an online Kalman hedge ratio."""

    def __init__(self, config: KalmanPairsConfig) -> None:
        super().__init__(config)
        self.kf = KalmanHedgeFilter(delta=1e-6, obs_var=1.0)
        self.last_x: float | None = None
        self.last_y: float | None = None
        self.obs = 0
        self.spread_state = 0  # +1 long spread (long Y, short beta*X), -1 short spread

    def on_start(self) -> None:
        self.subscribe_bars(self.config.bar_type_y)
        self.subscribe_bars(self.config.bar_type_x)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type_x:
            self.last_x = float(bar.close)
            return
        self.last_y = float(bar.close)
        if self.last_x is None:
            return

        _alpha, beta, _err, z = self.kf.update(self.last_x, self.last_y)
        self.obs += 1
        if self.obs < self.config.warmup or beta <= 0.1:
            return

        y_qty = Quantity.from_int(self.config.base_shares)
        x_qty = Quantity.from_int(max(1, round(self.config.base_shares * beta)))

        if self.spread_state == 0:
            if z < -self.config.entry_z:
                self._enter(OrderSide.BUY, y_qty, OrderSide.SELL, x_qty)
                self.spread_state = 1
            elif z > self.config.entry_z:
                self._enter(OrderSide.SELL, y_qty, OrderSide.BUY, x_qty)
                self.spread_state = -1
        elif (self.spread_state == 1 and z > -self.config.exit_z) or (
            self.spread_state == -1 and z < self.config.exit_z
        ):
            self.close_all_positions(self.config.leg_y_id)
            self.close_all_positions(self.config.leg_x_id)
            self.spread_state = 0

    def _enter(self, side_y: OrderSide, qty_y: Quantity, side_x: OrderSide, qty_x: Quantity) -> None:
        self.submit_order(self.order_factory.market(self.config.leg_y_id, side_y, qty_y))
        self.submit_order(self.order_factory.market(self.config.leg_x_id, side_x, qty_x))

    def on_stop(self) -> None:
        self.close_all_positions(self.config.leg_y_id)
        self.close_all_positions(self.config.leg_x_id)
# end snippet kalman-pairs-strategy


def run_kalman_pairs_backtest() -> dict[str, object]:
    """Deterministic backtest on a synthetic cointegrated equity pair (XNAS)."""
    venue = Venue("XNAS")
    usd = Currency.from_str("USD")
    leg_y = Equity(
        InstrumentId(Symbol("KO"), venue),
        Symbol("KO"),
        usd,
        2,
        Price.from_str("0.01"),
        0,
        0,
        lot_size=Quantity.from_int(1),
    )
    leg_x = Equity(
        InstrumentId(Symbol("PEP"), venue),
        Symbol("PEP"),
        usd,
        2,
        Price.from_str("0.01"),
        0,
        0,
        lot_size=Quantity.from_int(1),
    )
    bt_y = BarType.from_str(f"{leg_y.id}-1-DAY-LAST-EXTERNAL")
    bt_x = BarType.from_str(f"{leg_x.id}-1-DAY-LAST-EXTERNAL")

    base_ns = 1_704_067_200_000_000_000
    day_ns = 86_400_000_000_000
    bars: list[Bar] = []
    for i in range(180):
        ts = base_ns + (i + 1) * day_ns
        px_x = 165.0 + 0.08 * i + 3.0 * math.sin(i / 14.0)
        spread = 2.8 * math.sin(i / 4.5)
        px_y = 2.0 + 0.38 * px_x + spread
        bars.append(
            Bar(
                bt_x,
                leg_x.make_price(px_x),
                leg_x.make_price(px_x + 0.5),
                leg_x.make_price(px_x - 0.5),
                leg_x.make_price(px_x),
                Quantity.from_int(10_000),
                ts,
                ts,
            ),
        )
        bars.append(
            Bar(
                bt_y,
                leg_y.make_price(px_y),
                leg_y.make_price(px_y + 0.3),
                leg_y.make_price(px_y - 0.3),
                leg_y.make_price(px_y),
                Quantity.from_int(10_000),
                ts + 1,
                ts + 1,
            ),
        )

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("EQ-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=usd,
        starting_balances=[Money(100_000.0, usd)],
        fee_model=PerContractFeeModel(Money(0.005, usd)),
    )
    engine.add_instrument(leg_x)
    engine.add_instrument(leg_y)
    engine.add_data(bars)
    engine.add_strategy(
        KalmanPairsStrategy(
            KalmanPairsConfig(
                leg_y_id=leg_y.id,
                leg_x_id=leg_x.id,
                bar_type_y=bt_y,
                bar_type_x=bt_x,
            ),
        ),
    )
    engine.run()
    acct = engine.generate_account_report(venue)
    out = {
        "fills": len(engine.generate_order_fills_report()),
        "positions": len(engine.generate_positions_report()),
        "final_usd": round(float(acct["total"].iloc[-1]), 2),
    }
    engine.dispose()
    return out
