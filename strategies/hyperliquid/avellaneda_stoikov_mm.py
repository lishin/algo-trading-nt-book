"""Chapter 18: Hyperliquid Avellaneda-Stoikov L2 market-making strategy."""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    TimeInForce,
    TraderId,
    Venue,
)
from nautilus_trader.trading import Strategy

from book_lib.data.instruments import btcusdt_binance_perp
from book_lib.signals.kalman_ou import avellaneda_stoikov_quotes
from examples.ch08.l2_margin_simulation import build_l2_deltas


# start snippet as-mm-strategy
class AvellanedaStoikovConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        quote_size: Decimal = Decimal("0.200"),
        max_inventory: Decimal = Decimal("1.000"),
        gamma: float = 0.05,
        kappa: float = 1.5,
        sigma: float = 12.0,
        tau: float = 1.0,
        requote_every: int = 8,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.quote_size = quote_size
        self.max_inventory = max_inventory
        self.gamma = gamma
        self.kappa = kappa
        self.sigma = sigma
        self.tau = tau
        self.requote_every = requote_every


class AvellanedaStoikovMM(Strategy):
    """Inventory-aware Avellaneda-Stoikov market maker for Hyperliquid L2 books."""

    def __init__(self, config: AvellanedaStoikovConfig) -> None:
        super().__init__(config)
        self.steps = 0

    def on_start(self) -> None:
        self.subscribe_book_deltas(
            self.config.instrument_id,
            book_type=BookType.L2_MBP,
            managed=True,
        )

    def on_book_deltas(self, _deltas) -> None:
        self.steps += 1
        if self.steps % self.config.requote_every != 1:
            return
        book = self.cache.order_book(self.config.instrument_id)
        if book is None or book.best_bid_price() is None or book.best_ask_price() is None:
            return

        inst = self.cache.instrument(self.config.instrument_id)
        mid = 0.5 * (float(book.best_bid_price()) + float(book.best_ask_price()))
        inv = float(self.portfolio.net_position(inst.id))
        _res_px, bid_raw, ask_raw = avellaneda_stoikov_quotes(
            mid=mid,
            inventory=inv,
            sigma=self.config.sigma,
            gamma=self.config.gamma,
            kappa=self.config.kappa,
            tau=self.config.tau,
        )
        # Clamp passive quotes so they never cross the opposite side of the book
        bid_px = inst.next_bid_price(min(bid_raw, float(book.best_bid_price())))
        ask_px = inst.next_ask_price(max(ask_raw, float(book.best_ask_price())))

        self.cancel_all_orders(inst.id)
        qty = inst.make_qty(self.config.quote_size)
        if Decimal(str(inv)) < self.config.max_inventory:
            self.submit_order(
                self.order_factory.limit(
                    inst.id,
                    OrderSide.BUY,
                    qty,
                    bid_px,
                    time_in_force=TimeInForce.GTC,
                    post_only=True,
                ),
            )
        if Decimal(str(inv)) > -self.config.max_inventory:
            self.submit_order(
                self.order_factory.limit(
                    inst.id,
                    OrderSide.SELL,
                    qty,
                    ask_px,
                    time_in_force=TimeInForce.GTC,
                    post_only=True,
                ),
            )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
# end snippet as-mm-strategy


def run_hyperliquid_as_backtest() -> dict[str, object]:
    """Deterministic L2 backtest of Avellaneda-Stoikov MM with Hyperliquid-like fees."""
    inst = btcusdt_binance_perp()
    deltas = build_l2_deltas(inst, n_steps=100)
    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("HL-MM-001"),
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
        fee_model=MakerTakerFeeModel(Decimal("-0.00005"), Decimal("0.00035")),
    )
    engine.add_instrument(inst)
    engine.add_data(deltas)
    engine.add_strategy(AvellanedaStoikovMM(AvellanedaStoikovConfig(instrument_id=inst.id)))
    engine.run()
    acct = engine.generate_account_report(Venue("BINANCE"))
    out = {
        "fills": len(engine.generate_order_fills_report()),
        "positions": len(engine.generate_positions_report()),
        "final_usdt": round(float(acct["total"].iloc[-1]), 2),
    }
    engine.dispose()
    return out
