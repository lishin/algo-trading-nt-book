"""Statistical validation: DSR, CPCV, PBO (CSCV), walk-forward, and Monte Carlo."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


# start snippet dsr
def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum Sharpe ratio under N independent zero-skill trials.

    Implements the Extreme Value Theory approximation from Bailey & Lopez de
    Prado (2014):
        E[max SR] ~= sr_std * ((1 - gamma) * Z^{-1}(1 - 1/N)
                               + gamma * Z^{-1}(1 - 1/(N * e)))
    """
    if n_trials <= 1 or sr_std <= 0.0:
        return 0.0
    z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return sr_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(
    observed_sr: float,
    *,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_trials: int = 1,
    sr_trials_std: float = 0.0,
) -> float:
    """Compute the Deflated Sharpe Ratio (DSR) probability in [0, 1].

    Parameters
    ----------
    observed_sr : float
        Non-annualized (per-period) observed Sharpe ratio of the selected strategy.
    n_obs : int
        Number of return observations T.
    skewness : float
        Sample skewness gamma_3 of returns (0 for Gaussian).
    kurtosis : float
        Sample kurtosis gamma_4 of returns (3 for Gaussian, NOT excess kurtosis).
    n_trials : int
        Number of independent strategy configurations tested.
    sr_trials_std : float
        Cross-sectional standard deviation of per-period Sharpe ratios across trials.
    """
    if n_obs <= 2:
        return 0.0
    sr_star = expected_max_sharpe(n_trials, sr_trials_std)
    denom_sq = 1.0 - skewness * observed_sr + ((kurtosis - 1.0) / 4.0) * (observed_sr**2)
    if denom_sq <= 0.0:
        return 0.0
    z_stat = (observed_sr - sr_star) * math.sqrt(n_obs - 1.0) / math.sqrt(denom_sq)
    return float(norm.cdf(z_stat))
# end snippet dsr


# start snippet cpcv-pbo
def walk_forward_splits(
    n_samples: int,
    train_size: int,
    test_size: int,
    *,
    anchored: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding (anchored) or rolling walk-forward (train, test) index pairs."""
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    start_test = train_size
    while start_test + test_size <= n_samples:
        train_start = 0 if anchored else start_test - train_size
        train_idx = np.arange(train_start, start_test)
        test_idx = np.arange(start_test, start_test + test_size)
        splits.append((train_idx, test_idx))
        start_test += test_size
    return splits


def cpcv_splits(
    n_samples: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Combinatorial Purged Cross-Validation (CPCV) index splits with embargo.

    Partitions ``0..n_samples-1`` into ``n_groups`` contiguous blocks and yields
    all C(n_groups, n_test_groups) combinations. Any training indices within
    ``embargo`` steps immediately following a test block are removed.
    """
    blocks = np.array_split(np.arange(n_samples), n_groups)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_ids in itertools.combinations(range(n_groups), n_test_groups):
        test_set = set(test_ids)
        test_idx = np.concatenate([blocks[i] for i in test_ids])
        embargoed = np.zeros(n_samples, dtype=bool)
        for tid in test_ids:
            end_pos = int(blocks[tid][-1]) + 1
            embargoed[end_pos : min(n_samples, end_pos + embargo)] = True
        train_parts = [blocks[i] for i in range(n_groups) if i not in test_set]
        train_raw = np.concatenate(train_parts)
        train_idx = train_raw[~embargoed[train_raw]]
        splits.append((train_idx, test_idx))
    return splits


@dataclass(frozen=True)
class PBOResult:
    """Output of Combinatorially Symmetric Cross-Validation (CSCV) PBO analysis."""

    pbo: float
    n_combinations: int
    median_logit: float
    mean_oos_rank: float


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    n_submatrices: int = 8,
) -> PBOResult:
    """Estimate Probability of Backtest Overfitting (PBO) via CSCV.

    Parameters
    ----------
    returns_matrix : np.ndarray
        Shape (T, M) matrix of periodic returns for M strategy configurations.
    n_submatrices : int
        Even integer S; forms C(S, S/2) symmetric train/test partitions.
    """
    if n_submatrices % 2 != 0 or n_submatrices < 4:
        raise ValueError("n_submatrices must be an even integer >= 4")
    t_len, n_models = returns_matrix.shape
    if n_models < 2:
        raise ValueError("Need at least 2 strategy configurations to compute PBO")

    usable = (t_len // n_submatrices) * n_submatrices
    blocks = np.split(returns_matrix[:usable], n_submatrices, axis=0)
    half = n_submatrices // 2

    def _sharpe_cols(mat: np.ndarray) -> np.ndarray:
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        return np.where(sd > 0.0, mu / sd, 0.0)

    logits: list[float] = []
    oos_ranks: list[float] = []
    for is_ids in itertools.combinations(range(n_submatrices), half):
        is_set = set(is_ids)
        oos_ids = [i for i in range(n_submatrices) if i not in is_set]
        is_mat = np.vstack([blocks[i] for i in is_ids])
        oos_mat = np.vstack([blocks[i] for i in oos_ids])

        sr_is = _sharpe_cols(is_mat)
        sr_oos = _sharpe_cols(oos_mat)
        best_is = int(np.argmax(sr_is))

        # Relative rank omega_bar in (0, 1) of best IS model in OOS performance
        rank = float(np.sum(sr_oos <= sr_oos[best_is])) / (n_models + 1.0)
        omega = min(max(rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))
        oos_ranks.append(omega)

    logits_arr = np.asarray(logits, dtype=float)
    return PBOResult(
        pbo=round(float(np.mean(logits_arr < 0.0)), 4),
        n_combinations=len(logits),
        median_logit=round(float(np.median(logits_arr)), 4),
        mean_oos_rank=round(float(np.mean(oos_ranks)), 4),
    )
# end snippet cpcv-pbo


# start snippet monte-carlo
def monte_carlo_trade_bootstrap(
    trade_pnls: np.ndarray,
    *,
    starting_equity: float = 100_000.0,
    n_simulations: int = 2_000,
    seed: int = 42,
) -> dict[str, float]:
    """Permute trade PnLs to estimate the distribution of max drawdown."""
    rng = np.random.default_rng(seed)
    pnls = np.asarray(trade_pnls, dtype=float)
    if len(pnls) == 0:
        return {"median_max_dd": 0.0, "p95_max_dd": 0.0, "p99_max_dd": 0.0}

    max_dds = np.empty(n_simulations, dtype=float)
    for i in range(n_simulations):
        perm = rng.permutation(pnls)
        eq = starting_equity + np.cumsum(perm)
        peaks = np.maximum(starting_equity, np.maximum.accumulate(eq))
        dds = (eq - peaks) / peaks
        max_dds[i] = float(np.min(dds))

    return {
        "median_max_dd": round(float(np.median(max_dds)), 6),
        "p95_max_dd": round(float(np.quantile(max_dds, 0.05)), 6),
        "p99_max_dd": round(float(np.quantile(max_dds, 0.01)), 6),
    }
# end snippet monte-carlo
