"""Analyze Experiment 3 (Learning p) results and generate publication-grade figures & tables."""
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

METHOD_ORDER = ["SCQPTH", "AA", "KKT", "AA-KKT", "QPTH"]
COLORS = {
    "SCQPTH": "#4C72B0",
    "AA": "#55A868",
    "KKT": "#C44E52",
    "AA-KKT": "#DD8452",
    "QPTH": "#8172B3",
}


def bootstrap_speedup_ci(base_vals: np.ndarray, target_vals: np.ndarray, n_boot: int = 10_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(base_vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = np.median(base_vals[idx], axis=1) / np.median(target_vals[idx], axis=1)
    med = float(np.median(base_vals) / np.median(target_vals))
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return med, float(lo), float(hi)


def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tol, m), g in trials.groupby(["tol", "m"]):
        present = [meth for meth in METHOD_ORDER if meth in set(g["method"])]
        for meth in present:
            sub = g[g["method"] == meth].sort_values("seed")
            n_seeds = len(sub)
            rows.append(
                {
                    "tol": tol,
                    "m": int(m),
                    "method": meth,
                    "n_seeds": n_seeds,
                    "fwd_med": sub["forward_s"].median(),
                    "fwd_err": 1.96 * sub["forward_s"].std(ddof=1) / np.sqrt(max(n_seeds, 1)) if n_seeds > 1 else 0.0,
                    "bwd_med": sub["backward_s"].median(),
                    "bwd_err": 1.96 * sub["backward_s"].std(ddof=1) / np.sqrt(max(n_seeds, 1)) if n_seeds > 1 else 0.0,
                    "tot_med": sub["total_s"].median(),
                    "tot_err": 1.96 * sub["total_s"].std(ddof=1) / np.sqrt(max(n_seeds, 1)) if n_seeds > 1 else 0.0,
                    "tot_sum": sub["total_s"].sum(),
                    "polish_med": sub["polish_s"].median(),
                    "iters_med": sub["mean_iters"].median(),
                    "polish_acc": sub["polish_acc_rate"].mean(),
                    "final_loss_mean": sub["final_loss"].mean(),
                    "test_rel_regret_med": sub["test_rel_regret"].median(),
                    "test_feas_max": sub["test_feas"].max(),
                    "test_kkt_max": sub["test_kkt"].max(),
                }
            )
    return pd.DataFrame(rows)


def compute_comparisons(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tol, m), g in trials.groupby(["tol", "m"]):
        for base, target in [("QPTH", "SCQPTH"), ("QPTH", "AA-KKT"), ("SCQPTH", "AA-KKT"), ("SCQPTH", "AA"), ("KKT", "AA-KKT")]:
            gb = g[g["method"] == base].set_index("seed")
            gt = g[g["method"] == target].set_index("seed")
            common = sorted(set(gb.index) & set(gt.index))
            if not common:
                continue
            b_tot = gb.loc[common, "total_s"].to_numpy()
            t_tot = gt.loc[common, "total_s"].to_numpy()
            b_fwd = gb.loc[common, "forward_s"].to_numpy()
            t_fwd = gt.loc[common, "forward_s"].to_numpy()
            sp_tot, lo_t, hi_t = bootstrap_speedup_ci(b_tot, t_tot)
            sp_fwd, lo_f, hi_f = bootstrap_speedup_ci(b_fwd, t_fwd)
            rows.append(
                {
                    "tol": tol,
                    "m": int(m),
                    "baseline": base,
                    "target": target,
                    "n_paired": len(common),
                    "fwd_speedup": sp_fwd,
                    "fwd_ci_lo": lo_f,
                    "fwd_ci_hi": hi_f,
                    "tot_speedup": sp_tot,
                    "tot_ci_lo": lo_t,
                    "tot_ci_hi": hi_t,
                    "wins": int((t_tot < b_tot).sum()),
                }
            )
    return pd.DataFrame(rows)


def plot_runtime_bars(summary: pd.DataFrame, tol: float, out_prefix: str):
    sub = summary[np.isclose(summary["tol"], tol)]
    ms = sorted(sub["m"].unique())
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(5.2 * len(ms), 4.2), dpi=200)
    if len(ms) == 1:
        axes = [axes]

    for ax, m in zip(axes, ms):
        gm = sub[sub["m"] == m].set_index("method")
        methods = [k for k in METHOD_ORDER if k in gm.index]
        x = np.arange(len(methods))
        w = 0.25
        ax.bar(x - w, gm.loc[methods, "bwd_med"], width=w, label="Backward", color="#E69F00", yerr=gm.loc[methods, "bwd_err"], capsize=2.5)
        ax.bar(x, gm.loc[methods, "fwd_med"], width=w, label="Forward", color="#56B4E9", yerr=gm.loc[methods, "fwd_err"], capsize=2.5)
        ax.bar(x + w, gm.loc[methods, "tot_med"], width=w, label="Total", color="#4D4D4D", yerr=gm.loc[methods, "tot_err"], capsize=2.5)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15, fontsize=9)
        ax.set_title(f"n = 100, m = {m} ({m // 100}n), tol = {tol:.0e}", fontsize=11)
        ax.set_ylabel("100-Epoch Time (s)" if ax is axes[0] else "")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for xi, meth in zip(x, methods):
            tot_v = gm.loc[meth, "tot_med"]
            ax.text(xi + w, tot_v * 1.12, f"{tot_v:.1f}s", ha="center", va="bottom", fontsize=7.5)
    axes[0].legend(frameon=True, fontsize=9)
    fig.suptitle(f"Experiment 3 (Learning p): 100-Epoch Training Runtime (tol = {tol:.0e})", fontsize=12.5, y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / f"{out_prefix}.png", bbox_inches="tight")
    fig.savefig(HERE / f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(epochs: pd.DataFrame, tol: float, out_prefix: str):
    sub = epochs[np.isclose(epochs["tol"], tol)]
    ms = sorted(sub["m"].unique())
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(5.0 * len(ms), 3.9), dpi=200)
    if len(ms) == 1:
        axes = [axes]

    for ax, m in zip(axes, ms):
        gm = sub[sub["m"] == m]
        # Paper-style normalization: divide by abs(min loss across all runs for this (tol, m))
        denom = abs(gm["loss"].min())
        present = [k for k in ["QPTH", "SCQPTH", "AA", "AA-KKT"] if k in set(gm["method"])]
        for meth in present:
            piv = gm[gm["method"] == meth].pivot(index="epoch", columns="seed", values="loss") / denom
            mean = piv.mean(axis=1)
            sem = piv.std(axis=1, ddof=1) / np.sqrt(max(piv.shape[1], 1)) if piv.shape[1] > 1 else 0.0
            ls = "--" if meth == "QPTH" else "-"
            lw = 2.2 if meth in ("AA-KKT", "QPTH") else 1.7
            ax.plot(mean.index, mean.values, label=meth, color=COLORS[meth], linestyle=ls, linewidth=lw)
            ax.fill_between(mean.index, mean - 1.96 * sem, mean + 1.96 * sem, color=COLORS[meth], alpha=0.14)
        ax.set_title(f"n = 100, m = {m}", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized QP Loss" if ax is axes[0] else "")
        ax.grid(linestyle="--", alpha=0.35)
    axes[-1].legend(frameon=True, fontsize=9)
    fig.suptitle(f"Experiment 3 (Learning p): Training Convergence Curves (tol = {tol:.0e})", fontsize=12.5, y=1.02)
    fig.tight_layout()
    fig.savefig(HERE / f"{out_prefix}.png", bbox_inches="tight")
    fig.savefig(HERE / f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_feasibility_and_iters(summary: pd.DataFrame):
    tols = sorted(summary["tol"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    # Panel A: Mean ADMM iterations per batch (SCQPTH vs AA-KKT across m and tol)
    ax = axes[0]
    labels, sc_it, aa_it = [], [], []
    for tol in tols:
        for m in sorted(summary[np.isclose(summary["tol"], tol)]["m"].unique()):
            g = summary[np.isclose(summary["tol"], tol) & (summary["m"] == m)].set_index("method")
            if "SCQPTH" in g.index and "AA-KKT" in g.index:
                labels.append(f"m={m}\n{tol:.0e}")
                sc_it.append(g.loc["SCQPTH", "iters_med"])
                aa_it.append(g.loc["AA-KKT", "iters_med"])
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, sc_it, width=w, label="SCQPTH", color=COLORS["SCQPTH"])
    ax.bar(x + w / 2, aa_it, width=w, label="AA-KKT-SCQPTH", color=COLORS["AA-KKT"])
    for xi, a, b in zip(x, sc_it, aa_it):
        red = (1.0 - b / max(a, 1e-12)) * 100.0
        ax.text(xi + w / 2, b * 1.03, f"-{red:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean ADMM Iterations / Batch")
    ax.set_title("ADMM Iteration Reduction (General Linear Constraints)")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Max constraint feasibility violation on held-out test set
    ax = axes[1]
    labels2, sc_f, aa_f, kkt_f, qpth_f = [], [], [], [], []
    for tol in tols:
        for m in sorted(summary[np.isclose(summary["tol"], tol)]["m"].unique()):
            g = summary[np.isclose(summary["tol"], tol) & (summary["m"] == m)].set_index("method")
            if "SCQPTH" in g.index and "AA-KKT" in g.index:
                labels2.append(f"m={m}\n{tol:.0e}")
                sc_f.append(max(g.loc["SCQPTH", "test_feas_max"], 1e-16))
                aa_f.append(max(g.loc["AA", "test_feas_max"], 1e-16) if "AA" in g.index else np.nan)
                kkt_f.append(max(g.loc["AA-KKT", "test_feas_max"], 1e-16))
                qpth_f.append(max(g.loc["QPTH", "test_feas_max"], 1e-16) if "QPTH" in g.index else np.nan)
    x2 = np.arange(len(labels2))
    w2 = 0.2
    ax.bar(x2 - 1.5 * w2, sc_f, width=w2, label="SCQPTH", color=COLORS["SCQPTH"])
    ax.bar(x2 - 0.5 * w2, aa_f, width=w2, label="AA", color=COLORS["AA"])
    ax.bar(x2 + 0.5 * w2, kkt_f, width=w2, label="AA-KKT", color=COLORS["AA-KKT"])
    ax.bar(x2 + 1.5 * w2, qpth_f, width=w2, label="QPTH", color=COLORS["QPTH"])
    ax.set_yscale("log")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2, fontsize=8.5)
    ax.set_ylabel("Max Constraint Violation (log scale)")
    ax.set_title("Test-Set Linear Constraint Feasibility")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(HERE / "iters_and_feasibility.png", bbox_inches="tight")
    fig.savefig(HERE / "iters_and_feasibility.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    trials = pd.read_csv(HERE / "trials.csv")
    epochs = pd.read_csv(HERE / "epochs.csv")
    summary = summarize(trials)
    comps = compute_comparisons(trials)

    summary.to_csv(HERE / "summary.csv", index=False)
    comps.to_csv(HERE / "comparisons.csv", index=False)

    print("=== Summary ===")
    print(summary.to_string(index=False))
    print("\n=== Paired Speedup Comparisons ===")
    print(comps.to_string(index=False))

    for tol in sorted(summary["tol"].unique()):
        tag = f"{tol:.0e}".replace("-0", "-")
        plot_runtime_bars(summary, tol, f"runtime_{tag}")
        plot_loss_curves(epochs, tol, f"loss_{tag}")
    plot_feasibility_and_iters(summary)
    print("\nSaved summary.csv, comparisons.csv, and plots.")


if __name__ == "__main__":
    main()
