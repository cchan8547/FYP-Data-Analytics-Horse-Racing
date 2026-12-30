#!/usr/bin/env python3
"""Render compact figures from the verified mathematical upgrade tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/semester2_upgrade"
FIGURES = ROOT / "figures"
NAVY = "#173F5F"
TEAL = "#1B998B"
ORANGE = "#E76F51"
GOLD = "#E9C46A"
GREY = "#6B7280"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ridge = pd.read_csv(RESULTS / "isotropic_vs_market_prior_ridge.csv")
    rolling = pd.read_csv(RESULTS / "advanced_rolling_metrics.csv")
    fig, (axis, rolling_axis) = plt.subplots(2, 1, figsize=(10.2, 7.8), constrained_layout=True)
    weight_axis = axis.twinx()
    for method, colour in [("Isotropic Ridge", ORANGE), ("Market-Prior Ridge", NAVY)]:
        subset = ridge[ridge["method"] == method].sort_values("penalty")
        axis.plot(subset["penalty"], subset["validation_log_loss"], marker="o", markersize=4,
                  linewidth=1.8, color=colour, label=method + " log loss")
        weight_axis.plot(subset["penalty"], subset["fitted_market_weight"], marker="s", markersize=3,
                         linewidth=1.2, linestyle="--", color=colour, alpha=0.72)
    axis.set_xscale("log")
    axis.set_xlabel("Ridge penalty (log scale; final point is the numerical limit check)")
    axis.set_ylabel("Multi-block out-of-fold log loss")
    axis.set_ylim(2.02, 2.50)
    axis.grid(alpha=0.18)
    weight_axis.set_ylabel("Fitted market weight")
    weight_axis.set_ylim(0, 1.25)
    axis.set_title("A  Market-prior shrinkage preserves the calibrated-market limit", loc="left",
                   color=NAVY, fontweight="bold")
    axis.legend(fontsize=8, ncol=1, loc="center right",
                title="Solid: log loss; dashed: market weight")

    labels = [("fold_1", "2022/23"), ("fold_2", "2023/24"), ("fold_3", "2024/25"),
              ("holdout", "2025/26")]
    models = [("Market", NAVY), ("Market-Offset Ridge", ORANGE),
              ("Benter Nonnegative Pool", TEAL), ("Benter Unconstrained Pool", GOLD)]
    positions = range(len(labels))
    width = 0.19
    for index, (model, colour) in enumerate(models):
        values = [rolling[(rolling["fold"] == fold) & (rolling["model"] == model)]["log_loss"].iloc[0]
                  for fold, _ in labels]
        rolling_axis.bar([position + (index - 1.5) * width for position in positions], values,
                         width=width, color=colour, label=model)
    rolling_axis.set_xticks(list(positions), [season for _, season in labels])
    rolling_axis.set_ylabel("Outer-fold race log loss")
    rolling_axis.set_ylim(1.94, 2.075)
    rolling_axis.grid(axis="y", alpha=0.18)
    rolling_axis.set_title("B  Rolling and untouched-hold-out model comparison", loc="left",
                           color=NAVY, fontweight="bold")
    rolling_axis.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.savefig(FIGURES / "ridge_prior_and_rolling_ll.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
