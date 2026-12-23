"""Interactive Brokers LiveNode builder for TWS / IB Gateway (v2 API)."""

from __future__ import annotations

import os

from nautilus_trader.adapters.interactive_brokers import (
    InteractiveBrokersDataClientConfig,
    InteractiveBrokersDataClientFactory,
    InteractiveBrokersExecutionClientConfig,
    InteractiveBrokersExecutionClientFactory,
    InteractiveBrokersInstrumentProviderConfig,
    MarketDataType,
    SymbologyMethod,
)
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNode
from nautilus_trader.model import InstrumentId, TraderId


# start snippet ib-live-builder
def build_ib_paper_node(
    *,
    host: str = "127.0.0.1",
    port: int = 7497,
    account_id: str | None = None,
    load_ids: list[str] | None = None,
    trader_id: str = "IB-PAPER-001",
) -> LiveNode:
    """Build a NautilusTrader v2 LiveNode connected to TWS/IB Gateway Paper.

    Default ports: 7497 (TWS Paper), 4002 (IB Gateway Paper),
    7496 (TWS Live), 4001 (IB Gateway Live).
    """
    acct = account_id or os.getenv("TWS_ACCOUNT")
    ids = {InstrumentId.from_str(x) for x in (load_ids or ["SPY.ARCA", "AAPL.NASDAQ"])}

    provider_cfg = InteractiveBrokersInstrumentProviderConfig(
        symbology_method=SymbologyMethod.SIMPLIFIED,
        load_ids=ids,
        build_options_chain=False,
        build_futures_chain=False,
    )

    builder = LiveNode.builder(
        "IB-PAPER-NODE",
        TraderId.from_str(trader_id),
        Environment.LIVE,
    ).add_data_client(
        None,
        InteractiveBrokersDataClientFactory(),
        InteractiveBrokersDataClientConfig(
            host=host,
            port=port,
            client_id=int(os.getenv("IB_DATA_CLIENT_ID", "101")),
            market_data_type=MarketDataType.DELAYED_FROZEN,
            instrument_provider=provider_cfg,
        ),
    )

    if acct:
        builder = builder.add_exec_client(
            None,
            InteractiveBrokersExecutionClientFactory(),
            InteractiveBrokersExecutionClientConfig(
                host=host,
                port=port,
                client_id=int(os.getenv("IB_EXEC_CLIENT_ID", "102")),
                account_id=acct,
                instrument_provider=provider_cfg,
            ),
        )

    return builder.build()
# end snippet ib-live-builder
