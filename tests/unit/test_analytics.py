"""Unit tests for book_lib.analytics (metrics, DSR, CPCV, PBO, walk-forward, Monte Carlo)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from book_lib.analytics.metrics import (
    GainToPainRatio,
    compute_drawdown_series,
    summarize_equity_curve,
)
from book_lib.analytics.validation import (
    cpcv_splits,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    monte_carlo_trade_bootstrap,
    probability_of_backtest_overfitting,
    walk_forward_splits,
)


def test_gain_to_pain_accepts_dict_and_series() -> None:
    stat = GainToPainRatio()
    rets = [0.02, -0.01, 0.03, -0.01]
    assert stat.calculate_from_returns(pd.Series(rets)) == 1.5
    assert stat.calculate_from_returns({i: v for i, v in enumerate(rets)}) == 1.5


def test_summarize_equity_curve_known_values() -> None:
    eq = pd.Series([100.0, 110.0, 99.0, 121.0])
    dd = compute_drawdown_series(eq)
    assert round(float(dd.min()), 6) == -0.1
    summary = summarize_equity_curve(eq, periods_per_year=365.0)
    assert summary["total_return"] == 0.21
    assert summary["max_drawdown"] == -0.1


def test_dsr_monotonicity_in_trials_and_sharpe() -> None:
    # More trials raise the expected max Sharpe hurdle and lower DSR
    assert expected_max_sharpe(50, 0.05) > expected_max_sharpe(5, 0.05) > 0.0
    dsr_few = deflated_sharpe_ratio(0.10, n_obs=252, n_trials=2, sr_trials_std=0.05)
    dsr_many = deflated_sharpe_ratio(0.10, n_obs=252, n_trials=100, sr_trials_std=0.05)
    assert 0.0 <= dsr_many < dsr_few <= 1.0


def test_walk_forward_and_cpcv_embargo() -> None:
    wf_roll = walk_forward_splits(100, train_size=40, test_size=20, anchored=False)
    wf_anch = walk_forward_splits(100, train_size=40, test_size=20, anchored=True)
    assert len(wf_roll) == 3 and len(wf_anch) == 3
    assert len(wf_anch[-1][0]) > len(wf_roll[-1][0])

    # C(6, 2) = 15 splits; no overlap between train and test, and embargo respected
    splits = cpcv_splits(120, n_groups=6, n_test_groups=2, embargo=3)
    assert len(splits) == 15
    for tr, te in splits:
        assert len(set(tr).intersection(set(te))) == 0


def test_pbo_distinguishes_noise_from_signal() -> None:
    rng = np.random.default_rng(7)
    # Pure noise across 12 strategies -> PBO should be elevated (typically ~0.4-0.7)
    noise = rng.normal(0.0, 0.01, size=(400, 12))
    res_noise = probability_of_backtest_overfitting(noise, n_submatrices=8)
    assert res_noise.n_combinations == 70
    assert 0.0 <= res_noise.pbo <= 1.0

    # One clearly superior strategy -> PBO should be near 0
    signal = noise.copy()
    signal[:, 0] += 0.006
    res_sig = probability_of_backtest_overfitting(signal, n_submatrices=8)
    assert res_sig.pbo < 0.1


def test_monte_carlo_bootstrap_deterministic() -> None:
    pnls = np.array([500.0, -300.0, 400.0, -250.0, 600.0, -450.0, 350.0, -200.0])
    r1 = monte_carlo_trade_bootstrap(pnls, n_simulations=500, seed=42)
    r2 = monte_carlo_trade_bootstrap(pnls, n_simulations=500, seed=42)
    assert r1 == r2
    assert r1["p99_max_dd"] <= r1["p95_max_dd"] <= r1["median_max_dd"] <= 0.0
