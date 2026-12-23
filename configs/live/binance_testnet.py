"""Binance Spot & USD-M Futures LiveNode builder (v2 API)."""

from __future__ import annotations

import os

from nautilus_trader.adapters.binance import (
    BinanceDataClientConfig,
    BinanceDataClientFactory,
    BinanceEnvironment,
    BinanceExecutionClientConfig,
    BinanceExecutionClientFactory,
    BinanceProductType,
    BinanceSpotMarketDataMode,
)
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNode
from nautilus_trader.model import TraderId


# start snippet binance-live-builder
def build_binance_node(
    *,
    product_type: BinanceProductType = BinanceProductType.SPOT,
    testnet: bool = True,
    enable_execution: bool = False,
    trader_id: str = "BINANCE-001",
) -> LiveNode:
    """Build a NautilusTrader v2 LiveNode for Binance Spot or USD-M Futures."""
    env = BinanceEnvironment.TESTNET if testnet else BinanceEnvironment.LIVE
    api_key = os.getenv("BINANCE_API_KEY")
    api_secret = os.getenv("BINANCE_API_SECRET")

    data_cfg = BinanceDataClientConfig(
        product_type=product_type,
        environment=env,
        spot_market_data_mode=BinanceSpotMarketDataMode.Json,
    )

    builder = LiveNode.builder(
        "BINANCE-NODE",
        TraderId.from_str(trader_id),
        Environment.LIVE,
    ).add_data_client(
        None,
        BinanceDataClientFactory(),
        data_cfg,
    )

    if enable_execution and api_key and api_secret:
        exec_cfg = BinanceExecutionClientConfig(
            product_type=product_type,
            environment=env,
            api_key=api_key,
            api_secret=api_secret,
        )
        builder = builder.add_exec_client(
            None,
            BinanceExecutionClientFactory(),
            exec_cfg,
        )

    return builder.build()
# end snippet binance-live-builder
