"""Analyze real-world Kenneth French 49-Industry portfolio optimization results
and generate publication-ready comparison charts and CSV tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "Equal-Weight": "#7F7F7F",
    "GMVP": "#17BECF",
    "Two-Stage (MSE)": "#BCBD22",
    "DFL-QPTH": "#8172B3",
    "DFL-SCQPTH": "#4C72B0",
    "DFL-AA": "#55A868",
    "DFL-AA-KKT": "#DD8452",
}


def main():
    runs = pd.read_csv(HERE / "runs.csv")
    wealth = pd.read_csv(HERE / "wealth_curves.csv", index_col=0, parse_dates=True)

    # Build summary grouped by (method, tol)
    rows = []
    for (method, tol), g in runs.groupby(["method", "tol"], sort=False):
        rows.append(
            {
                "method": method,
                "tol": tol,
                "n_seeds": len(g),
                "ann_return_mean": g["ann_return"].mean(),
                "ann_return_std": g["ann_return"].std(ddof=1) if len(g) > 1 else 0.0,
                "ann_vol_mean": g["ann_vol"].mean(),
                "sharpe_mean": g["sharpe"].mean(),
                "sharpe_std": g["sharpe"].std(ddof=1) if len(g) > 1 else 0.0,
                "max_dd_mean": g["max_drawdown"].mean(),
                "cum_return_mean": g["cum_return"].mean(),
                "avg_turnover_mean": g["avg_turnover"].mean(),
                "mean_regret_mean": g["mean_regret"].mean(),
                "mean_budget_err": g["mean_budget_err"].mean(),
                "max_budget_err": g["max_budget_err"].max(),
                "max_feas_viol": g["max_feas_viol"].max(),
                "test_max_kkt": g["test_max_kkt"].max() if "test_max_kkt" in g else np.nan,
                "train_tot_med": g["total_s"].median() if "total_s" in g else np.nan,
                "train_fwd_med": g["forward_s"].median() if "forward_s" in g else np.nan,
                "train_bwd_med": g["backward_s"].median() if "backward_s" in g else np.nan,
                "train_pol_med": g["polish_s"].median() if "polish_s" in g else np.nan,
                "mean_iters_med": g["mean_iters"].median() if "mean_iters" in g else np.nan,
                "polish_acc_mean": g["polish_acc_rate"].mean() if "polish_acc_rate" in g else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "summary.csv", index=False)
    print("=== Portfolio Out-of-Sample Summary (2021-2026) ===")
    print(summary.to_string(index=False))

    # Plot 1: Cumulative Wealth Curves (2021-2026 out-of-sample)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    plot_cols = [
        ("Equal-Weight", "Equal-Weight (1/N)", "--", 1.6, COLORS["Equal-Weight"]),
        ("GMVP", "GMVP (Min-Variance)", ":", 1.8, COLORS["GMVP"]),
        ("Two-Stage (MSE)", "Two-Stage (MSE + QP)", "-.", 1.9, COLORS["Two-Stage (MSE)"]),
        ("DFL-QPTH_1e-3", "DFL-QPTH (1e-3)", "--", 1.8, COLORS["DFL-QPTH"]),
        ("DFL-SCQPTH_1e-3", "DFL-SCQPTH (1e-3)", "-", 1.8, COLORS["DFL-SCQPTH"]),
        ("DFL-AA-KKT_1e-3", "DFL-AA-KKT-SCQPTH (1e-3)", "-", 2.5, COLORS["DFL-AA-KKT"]),
    ]
    for col, label, ls, lw, color in plot_cols:
        if col in wealth.columns:
            ax.plot(wealth.index, wealth[col], label=label, linestyle=ls, linewidth=lw, color=color)
    ax.set_title("Out-of-Sample Cumulative Wealth on Kenneth French 49 Industries (2021–2026)", fontsize=12)
    ax.set_ylabel("Portfolio Value (Start = 1.0)")
    ax.set_xlabel("Date")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "wealth_curves.png", bbox_inches="tight")
    fig.savefig(HERE / "wealth_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Efficiency vs Feasibility (Runtime, ADMM Iterations, Budget Equality Error)
    dfl = summary[summary["method"].str.startswith("DFL-")].copy()
    tols = sorted(dfl["tol"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=200)

    # 2a: Total Training Time
    ax = axes[0]
    methods_dfl = ["DFL-QPTH", "DFL-SCQPTH", "DFL-AA", "DFL-AA-KKT"]
    x = np.arange(len(tols))
    w = 0.19
    for idx_m, meth in enumerate(methods_dfl):
        vals = []
        for t in tols:
            sub = dfl[(dfl["method"] == meth) & np.isclose(dfl["tol"], t)]
            vals.append(sub["train_tot_med"].iloc[0] if len(sub) else np.nan)
        bars = ax.bar(x + (idx_m - 1.5) * w, vals, width=w, label=meth.replace("DFL-", ""), color=COLORS[meth])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"tol = {t:.0e}" for t in tols])
    ax.set_ylabel("Median Training Time (s)")
    ax.set_title("End-to-End DFL Training Time")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 2b: Mean ADMM Iterations (SCQPTH vs AA vs AA-KKT)
    ax = axes[1]
    admm_meths = ["DFL-SCQPTH", "DFL-AA", "DFL-AA-KKT"]
    w2 = 0.24
    for idx_m, meth in enumerate(admm_meths):
        vals = []
        for t in tols:
            sub = dfl[(dfl["method"] == meth) & np.isclose(dfl["tol"], t)]
            vals.append(sub["mean_iters_med"].iloc[0] if len(sub) else np.nan)
        bars = ax.bar(x + (idx_m - 1.0) * w2, vals, width=w2, label=meth.replace("DFL-", ""), color=COLORS[meth])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"tol = {t:.0e}" for t in tols])
    ax.set_ylabel("Mean ADMM Iterations / Batch")
    ax.set_title("ADMM Iterations on Real Portfolio QP")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 2c: Max Budget Equality Violation |1^T w - 1| (log scale)
    ax = axes[2]
    for idx_m, meth in enumerate(methods_dfl):
        vals = []
        for t in tols:
            sub = dfl[(dfl["method"] == meth) & np.isclose(dfl["tol"], t)]
            vals.append(max(sub["max_budget_err"].iloc[0], 1e-16) if len(sub) else np.nan)
        ax.bar(x + (idx_m - 1.5) * w, vals, width=w, label=meth.replace("DFL-", ""), color=COLORS[meth])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"tol = {t:.0e}" for t in tols])
    ax.set_ylabel(r"Max Budget Violation $|\mathbf{1}^\top w - 1|$")
    ax.set_title("Budget Constraint Accuracy (Test Set)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(HERE / "efficiency_and_feasibility.png", bbox_inches="tight")
    fig.savefig(HERE / "efficiency_and_feasibility.pdf", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Sharpe Ratio & Out-of-Sample Risk-Return Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=200)
    show_rows = []
    for m in ["Equal-Weight", "GMVP", "Two-Stage (MSE)"]:
        r = summary[summary["method"] == m]
        if len(r):
            show_rows.append((m, r.iloc[0]))
    for m in ["DFL-QPTH", "DFL-SCQPTH", "DFL-AA", "DFL-AA-KKT"]:
        r = summary[(summary["method"] == m) & np.isclose(summary["tol"], 1e-3)]
        if len(r):
            show_rows.append((m, r.iloc[0]))

    names = [k for k, _ in show_rows]
    sharpes = [r["sharpe_mean"] for _, r in show_rows]
    sh_errs = [r["sharpe_std"] for _, r in show_rows]
    rets = [r["ann_return_mean"] * 100.0 for _, r in show_rows]
    vols = [r["ann_vol_mean"] * 100.0 for _, r in show_rows]
    cols = [COLORS[k] for k in names]

    ax = axes[0]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, sharpes, xerr=sh_errs, color=cols, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-Sample Annualized Sharpe Ratio")
    ax.set_title("Risk-Adjusted Performance (2021–2026)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for yp, sv in zip(y_pos, sharpes):
        ax.text(sv + 0.015, yp, f"{sv:.3f}", va="center", fontsize=8.5)

    ax = axes[1]
    for nm, vl, rt, cl in zip(names, vols, rets, cols):
        ax.scatter(vl, rt, s=110, color=cl, label=nm, edgecolors="black", linewidth=0.6, zorder=3)
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Return (%)")
    ax.set_title("Out-of-Sample Risk–Return Profile")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(HERE / "performance_comparison.png", bbox_inches="tight")
    fig.savefig(HERE / "performance_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved summary.csv and portfolio plots.")


if __name__ == "__main__":
    main()
