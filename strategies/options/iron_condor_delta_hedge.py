"""Chapters 23–25: Multi-leg options strategies, delta-hedging bands, and Deribit crypto options."""

from __future__ import annotations

import math

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import PerContractFeeModel
from nautilus_trader.model import (
    AccountType,
    AssetClass,
    Bar,
    BarType,
    Currency,
    Equity,
    InstrumentId,
    Money,
    OmsType,
    OptionContract,
    OptionKind,
    OrderSide,
    Price,
    Quantity,
    Symbol,
    TraderId,
    Venue,
)
from nautilus_trader.trading import Strategy

from book_lib.greeks.analytical import bsm_greeks, whalley_wilmott_band
from book_lib.pricing.models import bsm_price, inverse_option_price_btc


# start snippet delta-hedged-strangle
class DeltaHedgedStrangleConfig(StrategyConfig):
    def __init__(
        self,
        *,
        underlying_id: InstrumentId,
        call_id: InstrumentId,
        put_id: InstrumentId,
        underlying_bar_type: BarType,
        call_strike: float,
        put_strike: float,
        expiry_ns: int,
        implied_vol: float = 0.22,
        risk_free_rate: float = 0.04,
        contracts: int = 2,
        hedge_band_multiplier: float = 1.0,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.underlying_id = underlying_id
        self.call_id = call_id
        self.put_id = put_id
        self.underlying_bar_type = underlying_bar_type
        self.call_strike = call_strike
        self.put_strike = put_strike
        self.expiry_ns = expiry_ns
        self.implied_vol = implied_vol
        self.risk_free_rate = risk_free_rate
        self.contracts = contracts
        self.hedge_band_multiplier = hedge_band_multiplier


class DeltaHedgedStrangleStrategy(Strategy):
    """Sells a 2-leg OTM strangle and delta-hedges using Whalley-Wilmott bands."""

    def __init__(self, config: DeltaHedgedStrangleConfig) -> None:
        super().__init__(config)
        self.entered = False
        self.hedge_rebalances = 0

    def on_start(self) -> None:
        self.subscribe_bars(self.config.underlying_bar_type)

    def on_bar(self, bar: Bar) -> None:
        spot = float(bar.close)
        t_rem = max((self.config.expiry_ns - bar.ts_event) / (365.0 * 86_400e9), 1.0 / 365.0)
        qty_opt = Quantity.from_int(self.config.contracts)

        if not self.entered:
            self.submit_order(self.order_factory.market(self.config.call_id, OrderSide.SELL, qty_opt))
            self.submit_order(self.order_factory.market(self.config.put_id, OrderSide.SELL, qty_opt))
            self.entered = True

        g_call = bsm_greeks(
            spot, self.config.call_strike, t_rem, self.config.risk_free_rate, 0.0, self.config.implied_vol, True,
        )
        g_put = bsm_greeks(
            spot, self.config.put_strike, t_rem, self.config.risk_free_rate, 0.0, self.config.implied_vol, False,
        )
        # Short strangle delta & gamma (per 100-multiplier contract)
        mult = 100.0
        opt_delta = -self.config.contracts * mult * (g_call.delta + g_put.delta)
        opt_gamma = abs(-self.config.contracts * mult * (g_call.gamma + g_put.gamma))

        band_shares = (
            self.config.hedge_band_multiplier
            * whalley_wilmott_band(spot, opt_gamma, cost_rate=0.0005, risk_aversion=0.01, r=0.04, t_rem=t_rem)
        )
        band_shares = max(band_shares, 5.0)

        target_shares = round(-opt_delta)
        current_shares = int(self.portfolio.net_position(self.config.underlying_id))
        if abs(target_shares - current_shares) >= band_shares:
            diff = target_shares - current_shares
            side = OrderSide.BUY if diff > 0 else OrderSide.SELL
            self.submit_order(
                self.order_factory.market(self.config.underlying_id, side, Quantity.from_int(abs(diff))),
            )
            self.hedge_rebalances += 1

    def on_stop(self) -> None:
        for iid in (self.config.call_id, self.config.put_id, self.config.underlying_id):
            self.close_all_positions(iid)
# end snippet delta-hedged-strangle


def run_delta_hedged_strangle_backtest() -> dict[str, object]:
    """Deterministic 30-day short strangle + Whalley-Wilmott delta-hedging backtest."""
    venue = Venue("XCBO")
    usd = Currency.from_str("USD")
    base_ns = 1_735_689_600_000_000_000  # 2025-01-01
    day_ns = 86_400_000_000_000
    expiry_ns = base_ns + 45 * day_ns

    spy = Equity(
        InstrumentId(Symbol("SPY"), venue),
        Symbol("SPY"),
        usd,
        2,
        Price.from_str("0.01"),
        0,
        0,
        lot_size=Quantity.from_int(1),
    )
    k_call, k_put = 620.0, 580.0
    call_opt = OptionContract(
        InstrumentId(Symbol("SPY250215C00620000"), venue),
        Symbol("SPY250215C00620000"),
        AssetClass.EQUITY,
        "SPY",
        OptionKind.CALL,
        Price.from_str("620.00"),
        usd,
        base_ns,
        expiry_ns,
        2,
        Price.from_str("0.01"),
        Quantity.from_int(100),
        Quantity.from_int(1),
        0,
        0,
    )
    put_opt = OptionContract(
        InstrumentId(Symbol("SPY250215P00580000"), venue),
        Symbol("SPY250215P00580000"),
        AssetClass.EQUITY,
        "SPY",
        OptionKind.PUT,
        Price.from_str("580.00"),
        usd,
        base_ns,
        expiry_ns,
        2,
        Price.from_str("0.01"),
        Quantity.from_int(100),
        Quantity.from_int(1),
        0,
        0,
    )

    bt_spy = BarType.from_str(f"{spy.id}-1-DAY-LAST-EXTERNAL")
    bt_call = BarType.from_str(f"{call_opt.id}-1-DAY-LAST-EXTERNAL")
    bt_put = BarType.from_str(f"{put_opt.id}-1-DAY-LAST-EXTERNAL")

    bars: list[Bar] = []
    # Realized vol (~14%) < Implied vol (22%) -> positive Variance Risk Premium!
    for i in range(30):
        ts = base_ns + (i + 1) * day_ns
        t_rem = max((expiry_ns - ts) / (365.0 * day_ns), 1.0 / 365.0)
        s = 600.0 + 14.0 * math.sin(i / 4.0)
        c_px = max(bsm_price(s, k_call, t_rem, 0.04, 0.0, 0.22, True), 0.05)
        p_px = max(bsm_price(s, k_put, t_rem, 0.04, 0.0, 0.22, False), 0.05)
        for inst, bt, px in ((call_opt, bt_call, c_px), (put_opt, bt_put, p_px), (spy, bt_spy, s)):
            p_fixed = inst.make_price(px)
            bars.append(Bar(bt, p_fixed, p_fixed, p_fixed, p_fixed, Quantity.from_int(500), ts, ts))

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("OPT-001"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=usd,
        starting_balances=[Money(200_000.0, usd)],
        fee_model=PerContractFeeModel(Money(0.65, usd)),
    )
    for inst in (spy, call_opt, put_opt):
        engine.add_instrument(inst)
    engine.add_data(bars)

    strat = DeltaHedgedStrangleStrategy(
        DeltaHedgedStrangleConfig(
            underlying_id=spy.id,
            call_id=call_opt.id,
            put_id=put_opt.id,
            underlying_bar_type=bt_spy,
            call_strike=k_call,
            put_strike=k_put,
            expiry_ns=expiry_ns,
        ),
    )
    engine.add_strategy(strat)
    engine.run()

    acct = engine.generate_account_report(venue)
    out = {
        "fills": len(engine.generate_order_fills_report()),
        "hedge_rebalances": strat.hedge_rebalances,
        "final_usd": round(float(acct["total"].iloc[-1]), 2),
    }
    engine.dispose()
    return out


# start snippet deribit-inverse-hedge
def simulate_deribit_inverse_short_straddle_pnl() -> dict[str, float]:
    """Simulate a 14-day Deribit BTC inverse short straddle hedged with BTC perps."""
    k = 95_000.0
    iv = 0.65
    n_days = 14
    t_total = 30.0 / 365.0
    dt = 1.0 / 365.0

    # Entry at S0 = 95,000
    s_prev = 95_000.0
    c0, d_c0 = inverse_option_price_btc(s_prev, k, t_total, 0.0, iv, True)
    p0, d_p0 = inverse_option_price_btc(s_prev, k, t_total, 0.0, iv, False)
    opt_val_prev_usd = (c0 + p0) * s_prev
    # Net hedge position in BTC (short straddle -> delta is -(d_c0 + d_p0), so hedge = +(d_c0 + d_p0))
    hedge_btc = d_c0 + d_p0
    cum_hedge_pnl_usd = 0.0

    for day in range(1, n_days + 1):
        s_now = 95_000.0 + 3_500.0 * math.sin(day / 2.5)
        t_rem = t_total - day * dt
        cum_hedge_pnl_usd += hedge_btc * (s_now - s_prev)
        c_now, d_c = inverse_option_price_btc(s_now, k, t_rem, 0.0, iv, True)
        p_now, d_p = inverse_option_price_btc(s_now, k, t_rem, 0.0, iv, False)
        hedge_btc = d_c + d_p
        s_prev = s_now
        opt_val_end_usd = (c_now + p_now) * s_now

    opt_pnl_usd = opt_val_prev_usd - opt_val_end_usd  # Short straddle
    return {
        "entry_premium_usd": round(opt_val_prev_usd, 2),
        "option_pnl_usd": round(opt_pnl_usd, 2),
        "perp_hedge_pnl_usd": round(cum_hedge_pnl_usd, 2),
        "net_pnl_usd": round(opt_pnl_usd + cum_hedge_pnl_usd, 2),
    }
# end snippet deribit-inverse-hedge
