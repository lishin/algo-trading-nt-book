"""Live / paper / testnet smoke tests (run manually with `uv run pytest -m live`)."""

from __future__ import annotations

import os
import socket

import pytest


@pytest.mark.live
def test_ib_gateway_tcp_reachable() -> None:
    host = os.getenv("IB_HOST", "127.0.0.1")
    port = int(os.getenv("IB_PORT", "7497"))
    with socket.create_connection((host, port), timeout=3.0) as sock:
        assert sock.fileno() > 0


@pytest.mark.live
def test_hyperliquid_public_info_api() -> None:
    import json
    import urllib.request

    req = urllib.request.Request(
        "https://api.hyperliquid.xyz/info",
        data=b'{"type":"meta"}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        payload = json.loads(resp.read().decode())
    assert "universe" in payload and len(payload["universe"]) > 0


@pytest.mark.live
def test_deribit_public_index_api() -> None:
    import json
    import urllib.request

    url = "https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd"
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        payload = json.loads(resp.read().decode())
    assert payload["result"]["index_price"] > 0.0
