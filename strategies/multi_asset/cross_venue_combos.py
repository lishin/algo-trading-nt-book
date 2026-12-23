"""Chapter 26: Multi-venue cross-exchange spread/funding arbitrage (Binance <-> Hyperliquid)."""

from __future__ import annotations

import math
from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    CryptoPerpetual,
    Currency,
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


# start snippet cross-venue-arb
class CrossVenueBasisConfig(StrategyConfig):
    def __init__(
        self,
        *,
        binance_id: InstrumentId,
        hyperliquid_id: InstrumentId,
        binance_bar_type: BarType,
        hyperliquid_bar_type: BarType,
        entry_bps: float = 18.0,
        exit_bps: float = 4.0,
        trade_size: Decimal = Decimal("0.250"),
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.binance_id = binance_id
        self.hyperliquid_id = hyperliquid_id
        self.binance_bar_type = binance_bar_type
        self.hyperliquid_bar_type = hyperliquid_bar_type
        self.entry_bps = entry_bps
        self.exit_bps = exit_bps
        self.trade_size = trade_size


class CrossVenueBasisStrategy(Strategy):
    """Trades temporary basis/funding dislocations between Binance and Hyperliquid perps."""

    def __init__(self, config: CrossVenueBasisConfig) -> None:
        super().__init__(config)
        self.px_bn: float | None = None
        self.px_hl: float | None = None
        self.state = 0  # +1: long BN / short HL; -1: short BN / long HL

    def on_start(self) -> None:
        self.subscribe_bars(self.config.binance_bar_type)
        self.subscribe_bars(self.config.hyperliquid_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.binance_bar_type:
            self.px_bn = float(bar.close)
        else:
            self.px_hl = float(bar.close)
        if self.px_bn is None or self.px_hl is None:
            return

        spread_bps = 10_000.0 * (self.px_hl - self.px_bn) / self.px_bn
        qty = Quantity.from_str(f"{self.config.trade_size:.3f}")

        if self.state == 0:
            if spread_bps > self.config.entry_bps:
                self.submit_order(self.order_factory.market(self.config.binance_id, OrderSide.BUY, qty))
                self.submit_order(self.order_factory.market(self.config.hyperliquid_id, OrderSide.SELL, qty))
                self.state = 1
            elif spread_bps < -self.config.entry_bps:
                self.submit_order(self.order_factory.market(self.config.binance_id, OrderSide.SELL, qty))
                self.submit_order(self.order_factory.market(self.config.hyperliquid_id, OrderSide.BUY, qty))
                self.state = -1
        elif (self.state == 1 and spread_bps < self.config.exit_bps) or (
            self.state == -1 and spread_bps > -self.config.exit_bps
        ):
            self.close_all_positions(self.config.binance_id)
            self.close_all_positions(self.config.hyperliquid_id)
            self.state = 0

    def on_stop(self) -> None:
        self.close_all_positions(self.config.binance_id)
        self.close_all_positions(self.config.hyperliquid_id)
# end snippet cross-venue-arb


def _make_perp(symbol: str, venue: Venue) -> CryptoPerpetual:
    btc = Currency.from_str("BTC")
    usdt = Currency.from_str("USDT")
    return CryptoPerpetual(
        instrument_id=InstrumentId(Symbol(symbol), venue),
        raw_symbol=Symbol(symbol),
        base_currency=btc,
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=1,
        size_precision=3,
        price_increment=Price.from_str("0.1"),
        size_increment=Quantity.from_str("0.001"),
        ts_event=0,
        ts_init=0,
        multiplier=Quantity.from_int(1),
        lot_size=Quantity.from_str("0.001"),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def run_cross_venue_arb_backtest() -> dict[str, object]:
    """Simultaneous two-venue BacktestEngine run (BINANCE + HYPERLIQUID)."""
    v_bn = Venue("BINANCE")
    v_hl = Venue("HYPERLIQUID")
    usdt = Currency.from_str("USDT")
    inst_bn = _make_perp("BTCUSDT-PERP", v_bn)
    inst_hl = _make_perp("BTC-USD-PERP", v_hl)

    bt_bn = BarType.from_str(f"{inst_bn.id}-1-HOUR-LAST-EXTERNAL")
    bt_hl = BarType.from_str(f"{inst_hl.id}-1-HOUR-LAST-EXTERNAL")

    base_ns = 1_735_689_600_000_000_000
    step_ns = 3_600_000_000_000
    bars: list[Bar] = []
    for i in range(150):
        ts = base_ns + (i + 1) * step_ns
        mid = 94_000.0 + 900.0 * math.sin(i / 10.0)
        # Hyperliquid basis oscillates +-28 bps around Binance perp
        basis = mid * 0.0028 * math.sin(i / 4.0)
        p_bn = inst_bn.make_price(mid)
        p_hl = inst_hl.make_price(mid + basis)
        q = Quantity.from_str("10.000")
        bars.append(Bar(bt_bn, p_bn, p_bn, p_bn, p_bn, q, ts, ts))
        bars.append(Bar(bt_hl, p_hl, p_hl, p_hl, p_hl, q, ts + 1, ts + 1))

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("XARB-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    for venue, taker in ((v_bn, Decimal("0.0004")), (v_hl, Decimal("0.00035"))):
        engine.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            base_currency=usdt,
            starting_balances=[Money(50_000.0, usdt)],
            default_leverage=Decimal(5),
            fee_model=MakerTakerFeeModel(Decimal("0.0001"), taker),
        )
    engine.add_instrument(inst_bn)
    engine.add_instrument(inst_hl)
    engine.add_data(bars)
    engine.add_strategy(
        CrossVenueBasisStrategy(
            CrossVenueBasisConfig(
                binance_id=inst_bn.id,
                hyperliquid_id=inst_hl.id,
                binance_bar_type=bt_bn,
                hyperliquid_bar_type=bt_hl,
            ),
        ),
    )
    engine.run()

    eq_bn = float(engine.generate_account_report(v_bn)["total"].iloc[-1])
    eq_hl = float(engine.generate_account_report(v_hl)["total"].iloc[-1])
    out = {
        "fills": len(engine.generate_order_fills_report()),
        "binance_usdt": round(eq_bn, 2),
        "hyperliquid_usdt": round(eq_hl, 2),
        "combined_usdt": round(eq_bn + eq_hl, 2),
    }
    engine.dispose()
    return out
