"""Analytics, performance statistics, and overfitting-validation library."""

from book_lib.analytics.metrics import (
    GainToPainRatio,
    compute_drawdown_series,
    summarize_equity_curve,
)
from book_lib.analytics.validation import (
    PBOResult,
    cpcv_splits,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    monte_carlo_trade_bootstrap,
    probability_of_backtest_overfitting,
    walk_forward_splits,
)

__all__ = [
    "GainToPainRatio",
    "PBOResult",
    "compute_drawdown_series",
    "cpcv_splits",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "monte_carlo_trade_bootstrap",
    "probability_of_backtest_overfitting",
    "summarize_equity_curve",
    "walk_forward_splits",
]
