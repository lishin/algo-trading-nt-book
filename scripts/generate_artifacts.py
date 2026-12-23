#!/usr/bin/env python3
"""Generate Markdown tables and figures under artifacts/ from tested examples."""

from __future__ import annotations

from pathlib import Path

from examples.ch05.catalog_and_backtest import run_catalog_backtest
from examples.ch06.orders_and_execution import run_execution_scenarios
from examples.ch08.l2_margin_simulation import run_l2_margin_comparison
from examples.ch09.performance_tearsheet import run_analytics_demo
from examples.ch10.robust_validation import run_validation_study

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat_dir = REPO_ROOT / "data" / "catalog"
    has_catalog = cat_dir.exists() and any(cat_dir.rglob("*.parquet"))

    # Chapter 5: catalog quality & backtest summary
    if has_catalog:
        res5 = run_catalog_backtest(cat_dir)
        tbl5 = "\n".join(
            [
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Bars loaded (`BTCUSDT.BINANCE`, 1h, 2023–2025) | {res5['bars']:,} |",
                f"| Missing-bar gaps detected (> 1.5x step) | {res5['gaps']} |",
                f"| Duplicate timestamps | {res5['duplicates']} |",
                f"| OHLC consistency violations | {res5['ohlc_violations']} |",
                f"| Executed fills (EMA 20/60, 0.50 BTC, 10 bps fee) | {res5['fills']} |",
                f"| Closed positions | {res5['positions']} |",
                f"| Ending equity (starting 100,000.00 USDT) | {res5['final_usdt']:,.2f} USDT |",
                "",
            ],
        )
        (OUT_DIR / "ch05_catalog_summary.md").write_text(tbl5)
        print("Wrote artifacts/ch05_catalog_summary.md")

    # Chapter 6: execution scenario comparison
    res6 = run_execution_scenarios()
    lines6 = [
        "| Scenario | Fills | Positions | Ending USDT |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, vals in res6.items():
        lines6.append(
            f"| `{name}` | {vals['fills']} | {vals['positions']} | {vals['final_usdt']:,.2f} |",
        )
    lines6.append("")
    (OUT_DIR / "ch06_execution_scenarios.md").write_text("\n".join(lines6))
    print("Wrote artifacts/ch06_execution_scenarios.md")

    # Chapter 8: L2 margin & partial-fill comparison
    res8 = run_l2_margin_comparison()
    lines8 = [
        "| Scenario | Fills | Positions | Ending USDT |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, vals in res8.items():
        lines8.append(
            f"| `{name}` | {vals['fills']} | {vals['positions']} | {vals['final_usdt']:,.2f} |",
        )
    lines8.append("")
    (OUT_DIR / "ch08_l2_comparison.md").write_text("\n".join(lines8))
    print("Wrote artifacts/ch08_l2_comparison.md")

    # Chapter 9: analytics table + B&W tearsheet PNG
    if has_catalog:
        plot_path = OUT_DIR / "ch09_tearsheet.png"
        res9 = run_analytics_demo(cat_dir, plot_path=plot_path)
        tbl9 = "\n".join(
            [
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Total Return (MTM NAV) | {res9['total_return'] * 100:.2f}% |",
                f"| CAGR | {res9['cagr'] * 100:.2f}% |",
                f"| Annualized Volatility | {res9['ann_vol'] * 100:.2f}% |",
                f"| MTM Daily Sharpe (365d) | {res9['sharpe']:.4f} |",
                f"| MTM Daily Sortino (365d) | {res9['sortino']:.4f} |",
                f"| Max Drawdown | {res9['max_drawdown'] * 100:.2f}% |",
                f"| Calmar Ratio | {res9['calmar']:.4f} |",
                f"| Ulcer Index | {res9['ulcer_index']:.2f} |",
                f"| Nautilus `Gain To Pain Ratio` (custom stat) | {res9['gain_to_pain']:.4f} |",
                f"| Nautilus `Profit Factor` | {res9['profit_factor']:.4f} |",
                "",
            ],
        )
        (OUT_DIR / "ch09_tearsheet_stats.md").write_text(tbl9)
        print("Wrote artifacts/ch09_tearsheet_stats.md and ch09_tearsheet.png")

    # Chapter 10: parallel sweep & overfitting validation summary
    if has_catalog:
        res10 = run_validation_study(cat_dir, max_workers=4)
        tbl10 = "\n".join(
            [
                "| Validation Metric | Value |",
                "| :--- | ---: |",
                f"| Parameter configurations swept ($M$) | {res10['n_trials']} |",
                f"| Daily return observations ($T$) | {res10['n_days']:,} |",
                f"| In-sample best configuration | `{res10['best_config']}` |",
                f"| Best annualized Sharpe (365d) | {res10['best_ann_sr']:.4f} |",
                f"| Deflated Sharpe Ratio (DSR) probability | {res10['dsr_prob']:.4f} |",
                f"| CSCV Probability of Backtest Overfitting (PBO, 70 splits) | {res10['pbo']:.4f} |",
                f"| Rolling walk-forward folds (180d/90d) | {res10['wf_rolling_folds']} |",
                f"| CPCV folds ($C(6,2)$, 5-day embargo) | {res10['cpcv_folds']} |",
                f"| Monte Carlo median max drawdown (1,000 perms) | {res10['mc_median_dd'] * 100:.2f}% |",
                f"| Monte Carlo 95th-percentile max drawdown | {res10['mc_p95_dd'] * 100:.2f}% |",
                "",
            ],
        )
        (OUT_DIR / "ch10_validation_summary.md").write_text(tbl10)
        print("Wrote artifacts/ch10_validation_summary.md")


if __name__ == "__main__":
    main()
