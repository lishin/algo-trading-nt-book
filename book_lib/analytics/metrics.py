"""Performance metrics and custom NautilusTrader PortfolioStatistic implementations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from nautilus_trader.analysis import PortfolioStatistic


# start snippet custom-statistic
class GainToPainRatio(PortfolioStatistic):
    """Jack Schwager's Gain-to-Pain Ratio: sum(returns) / sum(|negative returns|)."""

    def calculate_from_returns(self, returns: Any) -> Any | None:
        if returns is None or len(returns) == 0:
            return None
        raw = list(returns.values()) if isinstance(returns, dict) else returns
        vals = np.asarray(raw, dtype=float)
        pain = float(np.abs(vals[vals < 0.0]).sum())
        if pain == 0.0:
            return float("inf") if vals.sum() > 0.0 else 0.0
        return float(vals.sum() / pain)
# end snippet custom-statistic


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    """Compute fractional drawdown series (<= 0) from an equity curve."""
    running_max = equity.cummax()
    return (equity - running_max) / running_max.replace(0.0, np.nan)


def summarize_equity_curve(
    equity: pd.Series,
    *,
    periods_per_year: float = 365.0 * 24.0,
) -> dict[str, float]:
    """Compute core institutional performance metrics from an equity Series."""
    if len(equity) < 2:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "ulcer_index": 0.0,
        }

    rets = equity.pct_change().dropna().to_numpy(dtype=float)
    n = len(rets)
    total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = n / periods_per_year
    cagr = (1.0 + total_ret) ** (1.0 / years) - 1.0 if years > 0 and total_ret > -1.0 else -1.0

    mean_r = float(np.mean(rets))
    std_r = float(np.std(rets, ddof=1)) if n > 1 else 0.0
    ann_vol = std_r * math.sqrt(periods_per_year)
    sharpe = (mean_r / std_r) * math.sqrt(periods_per_year) if std_r > 0 else 0.0

    downside = rets[rets < 0.0]
    down_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
    sortino = (mean_r / down_std) * math.sqrt(periods_per_year) if down_std > 0 else 0.0

    dd = compute_drawdown_series(equity).to_numpy(dtype=float)
    max_dd = float(np.nanmin(dd))
    calmar = cagr / abs(max_dd) if max_dd < 0.0 else 0.0
    ulcer = float(np.sqrt(np.nanmean((dd * 100.0) ** 2)))

    return {
        "total_return": round(total_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "ulcer_index": round(ulcer, 4),
    }
