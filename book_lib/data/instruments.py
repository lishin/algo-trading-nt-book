"""Offline instrument definitions for free-data backtesting in NautilusTrader 2.x."""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model import (
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    InstrumentId,
    Money,
    Price,
    Quantity,
    Symbol,
    Venue,
)

BINANCE_VENUE = Venue("BINANCE")


def make_binance_spot_pair(
    base: str,
    quote: str = "USDT",
    *,
    price_precision: int = 2,
    size_precision: int = 6,
    price_increment: str = "0.01",
    size_increment: str = "0.000001",
    min_notional: float = 10.0,
) -> CurrencyPair:
    """Build a Binance spot CurrencyPair instrument offline."""
    base_ccy = Currency.from_str(base)
    quote_ccy = Currency.from_str(quote)
    sym = Symbol(f"{base}{quote}")
    return CurrencyPair(
        instrument_id=InstrumentId(sym, BINANCE_VENUE),
        raw_symbol=sym,
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        price_precision=price_precision,
        size_precision=size_precision,
        price_increment=Price.from_str(price_increment),
        size_increment=Quantity.from_str(size_increment),
        ts_event=0,
        ts_init=0,
        lot_size=None,
        max_quantity=Quantity.from_str("9000.000000")
        if size_precision == 6
        else Quantity.from_str("90000.00000"),
        min_quantity=Quantity.from_str(size_increment),
        max_notional=None,
        min_notional=Money(min_notional, quote_ccy),
        max_price=Price.from_str("1000000.00"),
        min_price=Price.from_str(price_increment),
        margin_init=Decimal(0),
        margin_maint=Decimal(0),
    )


def btcusdt_binance_spot() -> CurrencyPair:
    """BTC/USDT spot on Binance."""
    return make_binance_spot_pair(
        "BTC",
        "USDT",
        price_precision=2,
        size_precision=6,
        price_increment="0.01",
        size_increment="0.000001",
    )


def ethusdt_binance_spot() -> CurrencyPair:
    """ETH/USDT spot on Binance."""
    return make_binance_spot_pair(
        "ETH",
        "USDT",
        price_precision=2,
        size_precision=5,
        price_increment="0.01",
        size_increment="0.00001",
    )


def btcusdt_binance_perp() -> CryptoPerpetual:
    """BTC/USDT USD-M linear perpetual swap on Binance."""
    base_ccy = Currency.from_str("BTC")
    quote_ccy = Currency.from_str("USDT")
    sym = Symbol("BTCUSDT-PERP")
    return CryptoPerpetual(
        instrument_id=InstrumentId(sym, BINANCE_VENUE),
        raw_symbol=Symbol("BTCUSDT"),
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        settlement_currency=quote_ccy,
        is_inverse=False,
        price_precision=1,
        size_precision=3,
        price_increment=Price.from_str("0.1"),
        size_increment=Quantity.from_str("0.001"),
        ts_event=0,
        ts_init=0,
        multiplier=Quantity.from_int(1),
        lot_size=Quantity.from_str("0.001"),
        max_quantity=Quantity.from_str("1000.000"),
        min_quantity=Quantity.from_str("0.001"),
        max_notional=None,
        min_notional=Money(5.0, quote_ccy),
        max_price=Price.from_str("4529764.0"),
        min_price=Price.from_str("556.8"),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


SPOT_INSTRUMENTS = {
    "BTCUSDT": btcusdt_binance_spot,
    "ETHUSDT": ethusdt_binance_spot,
}

UM_INSTRUMENTS = {
    "BTCUSDT": btcusdt_binance_perp,
}
