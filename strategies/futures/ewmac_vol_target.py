"""Chapter 16: Carver-style multi-speed EWMAC futures trend follower with vol targeting."""

from __future__ import annotations

import math
from decimal import Decimal

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import PerContractFeeModel
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model import (
    AccountType,
    AssetClass,
    Bar,
    BarType,
    Currency,
    FuturesContract,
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


# start snippet ewmac-vol-target
class EwmacFuturesConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type: BarType,
        target_ann_vol: float = 0.15,
        capital_usd: float = 250_000.0,
        vol_span: int = 36,
        max_contracts: int = 5,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type = bar_type
        self.target_ann_vol = target_ann_vol
        self.capital_usd = capital_usd
        self.vol_span = vol_span
        self.max_contracts = max_contracts


class EwmacFuturesStrategy(Strategy):
    """Multi-speed EWMAC (8/32, 16/64) with volatility-targeted contract sizing."""

    def __init__(self, config: EwmacFuturesConfig) -> None:
        super().__init__(config)
        self.ema_8 = ExponentialMovingAverage(8)
        self.ema_32 = ExponentialMovingAverage(32)
        self.ema_16 = ExponentialMovingAverage(16)
        self.ema_64 = ExponentialMovingAverage(64)
        self.prev_close: float | None = None
        self.ewma_var: float | None = None
        self.alpha_vol = 2.0 / (config.vol_span + 1.0)

    def on_start(self) -> None:
        for ind in (self.ema_8, self.ema_32, self.ema_16, self.ema_64):
            self.register_indicator_for_bars(self.config.bar_type, ind)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        px = float(bar.close)
        if self.prev_close is not None and self.prev_close > 0.0:
            ret = (px - self.prev_close) / self.prev_close
            self.ewma_var = (
                ret**2
                if self.ewma_var is None
                else (1.0 - self.alpha_vol) * self.ewma_var + self.alpha_vol * (ret**2)
            )
        self.prev_close = px

        if not self.indicators_initialized() or self.ewma_var is None or self.ewma_var <= 0.0:
            return

        daily_vol = math.sqrt(self.ewma_var)
        ann_vol = max(daily_vol * math.sqrt(252.0), 0.05)

        # Risk-adjusted EWMAC forecasts clipped to [-20, +20] (Carver convention)
        inst = self.cache.instrument(self.config.instrument_id)
        price_vol = max(px * daily_vol, 1e-6)
        f1 = max(-20.0, min(20.0, 5.3 * (self.ema_8.value - self.ema_32.value) / price_vol))
        f2 = max(-20.0, min(20.0, 3.75 * (self.ema_16.value - self.ema_64.value) / price_vol))
        forecast = max(-20.0, min(20.0, 0.5 * (f1 + f2)))

        # Volatility-targeted position: N* = (forecast / 10) * (Capital * sigma_target) / (Notional * sigma_ann)
        contract_notional = px * float(inst.multiplier)
        raw_target = (forecast / 10.0) * (self.config.capital_usd * self.config.target_ann_vol) / (
            contract_notional * ann_vol
        )
        target_lots = max(-self.config.max_contracts, min(self.config.max_contracts, round(raw_target)))
        current_lots = int(self.portfolio.net_position(inst.id))
        delta = target_lots - current_lots
        if delta != 0:
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            self.submit_order(self.order_factory.market(inst.id, side, Quantity.from_int(abs(delta))))

    def on_stop(self) -> None:
        self.close_all_positions(self.config.instrument_id)
# end snippet ewmac-vol-target


def run_futures_ewmac_backtest() -> dict[str, object]:
    """Deterministic backtest on synthetic trending E-mini S&P 500 futures (XCME)."""
    venue = Venue("XCME")
    usd = Currency.from_str("USD")
    es = FuturesContract(
        instrument_id=InstrumentId(Symbol("ESH5"), venue),
        raw_symbol=Symbol("ESH5"),
        asset_class=AssetClass.INDEX,
        underlying="ES",
        activation_ns=1_704_067_200_000_000_000,
        expiration_ns=1_767_225_600_000_000_000,
        currency=usd,
        price_precision=2,
        price_increment=Price.from_str("0.25"),
        multiplier=Quantity.from_int(50),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.04"),
    )
    bar_type = BarType.from_str(f"{es.id}-1-DAY-LAST-EXTERNAL")
    base_ns = 1_704_067_200_000_000_000
    day_ns = 86_400_000_000_000

    bars: list[Bar] = []
    for i in range(260):
        ts = base_ns + (i + 1) * day_ns
        mid = 4_800.0 + 3.2 * i + 260.0 * math.sin(i / 28.0)
        p = es.next_bid_price(mid)
        bars.append(
            Bar(
                bar_type,
                p,
                es.next_ask_price(mid + 12.0),
                es.next_bid_price(mid - 12.0),
                p,
                Quantity.from_int(50_000),
                ts,
                ts,
            ),
        )

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("FUT-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=usd,
        starting_balances=[Money(250_000.0, usd)],
        fee_model=PerContractFeeModel(Money(2.15, usd)),
    )
    engine.add_instrument(es)
    engine.add_data(bars)
    engine.add_strategy(EwmacFuturesStrategy(EwmacFuturesConfig(instrument_id=es.id, bar_type=bar_type)))
    engine.run()
    acct = engine.generate_account_report(venue)
    out = {
        "fills": len(engine.generate_order_fills_report()),
        "positions": len(engine.generate_positions_report()),
        "final_usd": round(float(acct["total"].iloc[-1]), 2),
    }
    engine.dispose()
    return out
