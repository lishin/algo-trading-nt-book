#!/usr/bin/env python3
"""Chapter 10 example: Parallel EMA grid sweep, DSR, CSCV/PBO, WF, and Monte Carlo."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BarType,
    Currency,
    Money,
    NautilusDataType,
    OmsType,
    TraderId,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog
from scipy.stats import kurtosis, skew

from book_lib.analytics.validation import (
    cpcv_splits,
    deflated_sharpe_ratio,
    monte_carlo_trade_bootstrap,
    probability_of_backtest_overfitting,
    walk_forward_splits,
)
from examples.ch05.catalog_and_backtest import CatalogEMAConfig, CatalogEMAStrategy

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_single_ema_worker(args: tuple[str, int, int]) -> tuple[str, list[float], list[float]]:
    """Top-level picklable worker for ProcessPoolExecutor parameter sweep."""
    catalog_str, fast, slow = args
    catalog = ParquetDataCatalog(catalog_str)
    inst = catalog.instruments(instrument_ids=["BTCUSDT.BINANCE"])[0]
    bar_type = BarType.from_str(f"{inst.id}-1-HOUR-LAST-EXTERNAL")
    bars = catalog.query(NautilusDataType.Bar, identifiers=[str(bar_type)])

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(f"SWEEP-{fast:02d}{slow:02d}"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(
            maker_rate=Decimal("0.001"),
            taker_rate=Decimal("0.001"),
        ),
    )
    engine.add_instrument(inst)
    engine.add_data(bars)
    engine.add_strategy(
        CatalogEMAStrategy(
            CatalogEMAConfig(
                instrument_id=inst.id,
                bar_type=bar_type,
                trade_size=Decimal("0.50"),
                fast_period=fast,
                slow_period=slow,
            ),
        ),
    )
    engine.run()

    acct = engine.generate_account_report(Venue("BINANCE"))
    acct.index = pd.to_datetime(acct.index, utc=True)
    usdt = acct[acct["currency"] == "USDT"]["total"].astype(float)
    btc = acct[acct["currency"] == "BTC"]["total"].astype(float)
    usdt_d = usdt[~usdt.index.duplicated(keep="last")].sort_index().resample("1D").last().ffill()
    btc_d = btc[~btc.index.duplicated(keep="last")].sort_index().resample("1D").last().ffill()
    close_s = pd.Series(
        [float(b.close) for b in bars],
        index=pd.to_datetime([b.ts_event for b in bars], unit="ns", utc=True),
    ).resample("1D").last().ffill()
    aligned = pd.DataFrame({"usdt": usdt_d, "btc": btc_d, "close": close_s}).ffill().fillna(0.0)
    daily_eq = (aligned["usdt"] + aligned["btc"] * aligned["close"]).dropna()
    daily_rets = daily_eq[daily_eq > 0.0].pct_change().dropna()

    pos = engine.generate_positions_report()
    trade_pnls: list[float] = []
    if len(pos) > 0 and "realized_pnl" in pos.columns:
        for val in pos["realized_pnl"]:
            trade_pnls.append(float(str(val).split()[0]))

    engine.dispose()
    return f"EMA({fast}/{slow})", daily_rets.to_list(), trade_pnls


# start snippet parallel-sweep-validation
def run_validation_study(
    catalog_dir: Path,
    *,
    param_grid: list[tuple[int, int]] | None = None,
    max_workers: int = 4,
) -> dict[str, object]:
    """Run a parallel parameter sweep and compute DSR, PBO, WF, and Monte Carlo."""
    grid = param_grid or [
        (10, 30),
        (10, 50),
        (15, 45),
        (20, 60),
        (24, 72),
        (30, 90),
        (40, 120),
        (50, 150),
    ]
    tasks = [(str(catalog_dir), f, s) for f, s in grid]
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
            outputs = list(pool.map(_run_single_ema_worker, tasks))
    else:
        outputs = [_run_single_ema_worker(t) for t in tasks]

    min_len = min(len(rets) for _, rets, _ in outputs)
    labels = [lbl for lbl, _, _ in outputs]
    ret_mat = np.column_stack([np.asarray(rets[:min_len], dtype=float) for _, rets, _ in outputs])

    # Per-period (daily) Sharpe across all M trials
    stds = ret_mat.std(axis=0, ddof=1)
    srs = np.where(stds > 0.0, ret_mat.mean(axis=0) / stds, 0.0)
    best_idx = int(np.argmax(srs))
    best_rets = ret_mat[:, best_idx]

    dsr = deflated_sharpe_ratio(
        observed_sr=float(srs[best_idx]),
        n_obs=len(best_rets),
        skewness=float(skew(best_rets)),
        kurtosis=float(kurtosis(best_rets, fisher=False)),
        n_trials=len(grid),
        sr_trials_std=float(np.std(srs, ddof=1)),
    )
    pbo_res = probability_of_backtest_overfitting(ret_mat, n_submatrices=8)

    # Walk-forward & CPCV split counts on this daily return horizon
    wf_rolling = walk_forward_splits(min_len, train_size=180, test_size=90, anchored=False)
    cpcv = cpcv_splits(min_len, n_groups=6, n_test_groups=2, embargo=5)

    # Monte Carlo trade-order permutation on best configuration's realized trade PnLs
    best_pnls = np.asarray(outputs[best_idx][2], dtype=float)
    mc = monte_carlo_trade_bootstrap(best_pnls, n_simulations=1_000, seed=42)

    return {
        "n_trials": len(grid),
        "n_days": min_len,
        "best_config": labels[best_idx],
        "best_daily_sr": round(float(srs[best_idx]), 4),
        "best_ann_sr": round(float(srs[best_idx] * np.sqrt(365.0)), 4),
        "dsr_prob": round(dsr, 4),
        "pbo": pbo_res.pbo,
        "pbo_combinations": pbo_res.n_combinations,
        "wf_rolling_folds": len(wf_rolling),
        "cpcv_folds": len(cpcv),
        "mc_median_dd": mc["median_max_dd"],
        "mc_p95_dd": mc["p95_max_dd"],
    }
# end snippet parallel-sweep-validation


if __name__ == "__main__":
    cat = REPO_ROOT / "data" / "catalog"
    print(run_validation_study(cat))
