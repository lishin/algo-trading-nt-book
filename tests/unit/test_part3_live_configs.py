"""Offline config-construction tests for Part III LiveNode builders (IB, Binance, HL, Deribit)."""

from __future__ import annotations

import gc

from configs.live.binance_testnet import build_binance_node
from configs.live.hyperliquid_deribit import build_deribit_node, build_hyperliquid_node
from configs.live.ib_paper import build_ib_paper_node


def test_part3_live_node_builders_construct_cleanly() -> None:
    # NautilusTrader v2 allows one LiveNode per thread; drop each before building the next.
    for builder_fn in (
        lambda: build_ib_paper_node(host="127.0.0.1", port=7497, account_id=None),
        lambda: build_binance_node(testnet=True, enable_execution=False),
        lambda: build_hyperliquid_node(testnet=True, enable_execution=False),
        lambda: build_deribit_node(testnet=True, enable_execution=False),
    ):
        node = builder_fn()
        assert node is not None
        del node
        gc.collect()
