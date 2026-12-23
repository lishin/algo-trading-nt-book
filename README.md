# algo-trading-nt-book

Open-source companion code repository for ***Algorithmic Trading with NautilusTrader: High-Performance Backtesting and Live Execution*** (an independent, unofficial guide).

- **Target:** NautilusTrader 2.x (`nautilus_trader[ib]==2.0.0rc9`, Python 3.13+)
- **Venues:** Interactive Brokers · Binance · Hyperliquid · Deribit
- **Asset classes:** Equities · Futures · Options (BSM, Black-76, CRR/BAW/LSM, 1st/2nd-order Greeks, SVI/SABR/Heston COS, Deribit inverse options) · Crypto Spot & Perps · Multi-Asset Combinations

## Quick Start

```bash
uv python install 3.13
uv sync
uv run pytest -q -m "not live and not network"
```

Download free Binance Vision historical data into a local `ParquetDataCatalog`:

```bash
PYTHONPATH=. uv run python data/scripts/download_binance.py \
  --symbol BTCUSDT --market spot --kind klines --interval 1h \
  --start 2023-01 --end 2025-12
```

## Repository Layout

- `book_lib/` — Reusable quantitative libraries:
  - `data/` — Free Binance Vision loader (SHA-256 verified, ms/µs normalizer) & `ParquetDataCatalog` writers
  - `analytics/` — Custom `PortfolioStatistic`, DSR, Walk-Forward, CPCV, CSCV/PBO, Monte Carlo bootstrap
  - `signals/` — Online Kalman hedge filter, OU half-life, Avellaneda–Stoikov quoting
  - `pricing/` — BSM, Black-76, American CRR/BAW/LSM, Deribit inverse options
  - `greeks/` — Analytical 1st & 2nd-order Greeks, Taylor P&L attribution, Leland vol, Whalley–Wilmott bands
  - `volsurface/` — Newton+Brent IV solver, SVI + Durrleman no-arb, SABR Hagan, Heston COS, Parkinson/Garman–Klass, Carr–Madan variance swap
  - `risk/` — Ledoit–Wolf shrinkage, Fractional Kelly, Risk Parity, HRP, Beta-Weighted Delta, VaR/CVaR
- `examples/` — Runnable chapter teaching examples (`ch02/`–`ch10/`)
- `strategies/` — Production strategies across `equities/`, `futures/`, `crypto/`, `hyperliquid/`, `options/`, `multi_asset/`
- `configs/live/` — Verified v2 `LiveNode` builders for IB, Binance, Hyperliquid, and Deribit (no secrets)
- `docker/` — Docker Compose stack (Redis + external IB Gateway)
- `tests/` — Offline unit tests, deterministic golden-snapshot strategy tests, and `@pytest.mark.live` smoke tests

## License & Disclaimer

Source code in this repository is licensed under the **MIT License** (see `LICENSE`). The book manuscript itself is copyrighted and maintained separately.

This is an independent community project. It is not affiliated with, endorsed by, or supported by Nautech Systems Pty Ltd or the official NautilusTrader project. NautilusTrader® is a registered trademark of Nautech Systems Pty Ltd. Nothing in this repository constitutes investment advice.
