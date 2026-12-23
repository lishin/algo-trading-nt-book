"""Tests for Chapter 2 smoke test and Chapter 4 domain model examples."""

from __future__ import annotations

from examples.ch02.smoke_test import run_smoke_test
from examples.ch04.domain_objects import (
    build_sample_instruments,
    demonstrate_fixed_point,
)


def test_ch02_smoke_test() -> None:
    res = run_smoke_test()
    assert str(res["nautilus_version"]).startswith("2.")
    assert res["fills"] == 6
    assert res["positions"] == 3


def test_ch04_instruments_and_fixed_point() -> None:
    instruments = build_sample_instruments()
    assert set(instruments.keys()) == {
        "equity",
        "future",
        "option",
        "crypto_spot",
        "crypto_perp",
        "crypto_option",
        "binary_option",
    }
    fp = demonstrate_fixed_point()
    assert fp["float_exact"] is False
    assert fp["fixed_exact"] is True
    assert fp["snapped_bid"] == "5900.00"
    assert fp["snapped_ask"] == "5900.25"
    assert fp["es_2lot_notional"] == "590000.00 USD"
