"""Hyperliquid L1 DEX & Deribit Options LiveNode builders (v2 API)."""

from __future__ import annotations

import os

from nautilus_trader.adapters.deribit import (
    DeribitDataClientConfig,
    DeribitDataClientFactory,
    DeribitEnvironment,
    DeribitExecutionClientConfig,
    DeribitExecutionClientFactory,
    DeribitProductType,
)
from nautilus_trader.adapters.hyperliquid import (
    HyperliquidDataClientConfig,
    HyperliquidDataClientFactory,
    HyperliquidEnvironment,
    HyperliquidExecutionClientConfig,
    HyperliquidExecutionClientFactory,
)
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNode
from nautilus_trader.model import TraderId


# start snippet hyperliquid-live-builder
def build_hyperliquid_node(
    *,
    testnet: bool = True,
    enable_execution: bool = False,
    trader_id: str = "HL-001",
) -> LiveNode:
    """Build a NautilusTrader v2 LiveNode for Hyperliquid perpetuals & spot.

    Uses an API wallet private key (``HYPERLIQUID_PK``) acting on behalf of a
    master account or vault (never put your main wallet seed phrase on a server).
    """
    env = HyperliquidEnvironment.TESTNET if testnet else HyperliquidEnvironment.MAINNET
    pk = os.getenv("HYPERLIQUID_PK")
    vault = os.getenv("HYPERLIQUID_VAULT_ADDRESS")

    builder = LiveNode.builder(
        "HYPERLIQUID-NODE",
        TraderId.from_str(trader_id),
        Environment.LIVE,
    ).add_data_client(
        None,
        HyperliquidDataClientFactory(),
        HyperliquidDataClientConfig(environment=env),
    )

    if enable_execution and pk:
        builder = builder.add_exec_client(
            None,
            HyperliquidExecutionClientFactory(),
            HyperliquidExecutionClientConfig(
                environment=env,
                private_key=pk,
                vault_address=vault,
            ),
        )

    return builder.build()
# end snippet hyperliquid-live-builder


# start snippet deribit-live-builder
def build_deribit_node(
    *,
    testnet: bool = True,
    enable_execution: bool = False,
    trader_id: str = "DERIBIT-001",
) -> LiveNode:
    """Build a NautilusTrader v2 LiveNode for Deribit BTC/ETH options & perps."""
    env = DeribitEnvironment.TESTNET if testnet else DeribitEnvironment.MAINNET
    api_key = os.getenv("DERIBIT_API_KEY")
    api_secret = os.getenv("DERIBIT_API_SECRET")

    builder = LiveNode.builder(
        "DERIBIT-NODE",
        TraderId.from_str(trader_id),
        Environment.LIVE,
    ).add_data_client(
        None,
        DeribitDataClientFactory(),
        DeribitDataClientConfig(
            product_types=[DeribitProductType.OPTION, DeribitProductType.FUTURE],
            environment=env,
        ),
    )

    if enable_execution and api_key and api_secret:
        builder = builder.add_exec_client(
            None,
            DeribitExecutionClientFactory(),
            DeribitExecutionClientConfig(
                product_types=[DeribitProductType.OPTION, DeribitProductType.FUTURE],
                environment=env,
                api_key=api_key,
                api_secret=api_secret,
            ),
        )

    return builder.build()
# end snippet deribit-live-builder
