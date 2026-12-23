#!/usr/bin/env python3
"""Chapter 4 example: Domain model instruments, fixed-point types, and identifiers."""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model import (
    AssetClass,
    BinaryOption,
    ClientOrderId,
    CryptoOption,
    Currency,
    Equity,
    FuturesContract,
    InstrumentId,
    OptionContract,
    OptionKind,
    Price,
    Quantity,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)

from book_lib.data.instruments import btcusdt_binance_perp, btcusdt_binance_spot

ACTIVATION_NS = 1_735_689_600_000_000_000  # 2025-01-01T00:00:00Z
EXPIRATION_NS = 1_742_515_200_000_000_000  # 2025-03-21T00:00:00Z


# start snippet build-instruments
def build_sample_instruments() -> dict[str, object]:
    """Construct one offline instrument for each asset class covered in the book."""
    usd = Currency.from_str("USD")
    btc = Currency.from_str("BTC")

    aapl = Equity(
        instrument_id=InstrumentId(Symbol("AAPL"), Venue("XNAS")),
        raw_symbol=Symbol("AAPL"),
        currency=usd,
        price_precision=2,
        price_increment=Price.from_str("0.01"),
        ts_event=0,
        ts_init=0,
        isin="US0378331005",
        lot_size=Quantity.from_int(1),
    )

    es_fut = FuturesContract(
        instrument_id=InstrumentId(Symbol("ESH5"), Venue("XCME")),
        raw_symbol=Symbol("ESH5"),
        asset_class=AssetClass.INDEX,
        underlying="ES",
        activation_ns=ACTIVATION_NS,
        expiration_ns=EXPIRATION_NS,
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

    spx_call = OptionContract(
        instrument_id=InstrumentId(Symbol("SPX250321C06000000"), Venue("XCBO")),
        raw_symbol=Symbol("SPX250321C06000000"),
        asset_class=AssetClass.INDEX,
        underlying="SPX",
        option_kind=OptionKind.CALL,
        strike_price=Price.from_str("6000.00"),
        currency=usd,
        activation_ns=ACTIVATION_NS,
        expiration_ns=EXPIRATION_NS,
        price_precision=2,
        price_increment=Price.from_str("0.05"),
        multiplier=Quantity.from_int(100),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
    )

    deribit_opt = CryptoOption(
        instrument_id=InstrumentId(Symbol("BTC-21MAR25-100000-C"), Venue("DERIBIT")),
        raw_symbol=Symbol("BTC-21MAR25-100000-C"),
        underlying=btc,
        quote_currency=btc,
        settlement_currency=btc,
        is_inverse=True,
        option_kind=OptionKind.CALL,
        strike_price=Price.from_str("100000.0"),
        activation_ns=ACTIVATION_NS,
        expiration_ns=EXPIRATION_NS,
        price_precision=4,
        size_precision=1,
        price_increment=Price.from_str("0.0005"),
        size_increment=Quantity.from_str("0.1"),
        ts_event=0,
        ts_init=0,
    )

    binary = BinaryOption(
        instrument_id=InstrumentId(Symbol("BTC-GT-100K-YES"), Venue("HYPERLIQUID")),
        raw_symbol=Symbol("BTC-GT-100K-YES"),
        asset_class=AssetClass.CRYPTOCURRENCY,
        currency=Currency.from_str("USDC"),
        activation_ns=ACTIVATION_NS,
        expiration_ns=EXPIRATION_NS,
        price_precision=3,
        size_precision=2,
        price_increment=Price.from_str("0.001"),
        size_increment=Quantity.from_str("0.01"),
        ts_event=0,
        ts_init=0,
        outcome="YES",
    )

    return {
        "equity": aapl,
        "future": es_fut,
        "option": spx_call,
        "crypto_spot": btcusdt_binance_spot(),
        "crypto_perp": btcusdt_binance_perp(),
        "crypto_option": deribit_opt,
        "binary_option": binary,
    }
# end snippet build-instruments


# start snippet fixed-point-demo
def demonstrate_fixed_point() -> dict[str, object]:
    """Compare IEEE-754 binary float drift against Nautilus fixed-point arithmetic."""
    # Classic IEEE-754 failure: 0.1 + 0.2 != 0.3
    float_sum = 0.1 + 0.2
    p1 = Price.from_str("0.10")
    p2 = Price.from_str("0.20")
    fixed_sum = Price(p1.as_decimal() + p2.as_decimal(), precision=2)

    es = build_sample_instruments()["future"]
    # make_price rounds to price_precision (2 decimals); next_bid/ask snap to tick
    rounded_price = es.make_price(5900.126)
    snapped_bid = es.next_bid_price(5900.13)
    snapped_ask = es.next_ask_price(5900.13)

    notional = es.notional_value(
        quantity=Quantity.from_int(2),
        price=Price.from_str("5900.00"),
    )

    trader_id = TraderId("QUANT-001")
    strategy_id = StrategyId("VOL-ARB-01")
    client_order_id = ClientOrderId("O-20250101-0001")

    return {
        "float_exact": float_sum == 0.3,
        "fixed_exact": fixed_sum == Price.from_str("0.30"),
        "fixed_raw": fixed_sum.raw,
        "rounded_price": str(rounded_price),
        "snapped_bid": str(snapped_bid),
        "snapped_ask": str(snapped_ask),
        "es_2lot_notional": str(notional),
        "ids": (str(trader_id), str(strategy_id), str(client_order_id)),
    }
# end snippet fixed-point-demo


if __name__ == "__main__":
    instruments = build_sample_instruments()
    for name, inst in instruments.items():
        print(f"{name:14s} -> {inst.id} (type={inst.type_name})")
    print(demonstrate_fixed_point())
