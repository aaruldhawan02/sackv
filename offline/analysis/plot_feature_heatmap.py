"""Feature importance heatmap for SACKV.

Reads replay_stats.json and produces two figures:
1. Alpha vs Beta heatmap (retrieval weight vs attention weight) —
   best replay score across all other coefficients for each cell.
2. Coefficient bar chart — winning config's coefficient values,
   showing which features the grid search valued most.

Usage:
    python -m offline.analysis.plot_feature_heatmap
    python -m offline.analysis.plot_feature_heatmap --stats offline/output/replay_stats.json --out-dir offline/output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default="offline/output/replay_stats.json")
    parser.add_argument("--out-dir", default="offline/output")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise SystemExit("matplotlib/numpy not installed. Run: pip install matplotlib numpy")

    stats = json.loads(Path(args.stats).read_text())
    configs = stats["ranked_configs"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Alpha vs Beta heatmap ---
    alphas = sorted(set(float(c["utility_config"]["alpha"]) for c in configs))
    betas = sorted(set(float(c["utility_config"]["beta"]) for c in configs))

    score_grid = np.full((len(betas), len(alphas)), float("-inf"))
    for c in configs:
        a = float(c["utility_config"]["alpha"])
        b = float(c["utility_config"]["beta"])
        s = float(c["avg_replay_score"])
        i = betas.index(b)
        j = alphas.index(a)
        if s > score_grid[i, j]:
            score_grid[i, j] = s

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(score_grid, cmap="RdYlGn", aspect="auto",
                   vmin=score_grid[score_grid > float("-inf")].min(),
                   vmax=score_grid.max())
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:.2f}" for a in alphas])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"{b:.2f}" for b in betas])
    ax.set_xlabel("Alpha (retrieval score weight)")
    ax.set_ylabel("Beta (attention weight)")
    for i in range(len(betas)):
        for j in range(len(alphas)):
            ax.text(j, i, f"{score_grid[i, j]:.3f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Best Replay Score")
    plt.title("SACKV Feature Importance: Retrieval vs Attention Weight\n(best score across all other coefficients)")
    fig.tight_layout()
    heatmap_path = out_dir / "feature_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    print(f"Saved heatmap to {heatmap_path}")
    plt.close(fig)

    # --- Figure 2: Winning config coefficient bar chart ---
    best = configs[0]["utility_config"]
    coeff_names = ["alpha\n(retrieval)", "beta\n(attention)", "gamma\n(recency)", "delta\n(length)", "eta\n(intra-div)", "theta\n(inter-div)"]
    coeff_keys = ["alpha", "beta", "gamma", "delta", "eta", "theta"]
    values = [float(best[k]) for k in coeff_keys]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0", "#00BCD4"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(coeff_names, values, color=colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Coefficient Value")
    ax.set_ylim(0, max(values) * 1.3 + 0.05)
    ax.set_title(f"SACKV Winning Utility Config Coefficients\n(budget_threshold={best['budget_threshold']}, strategy={best['strategy']})")
    fig.tight_layout()
    bar_path = out_dir / "feature_importance_bar.png"
    fig.savefig(bar_path, dpi=150)
    print(f"Saved bar chart to {bar_path}")
    plt.close(fig)

    print("\nWinning config:")
    for k in coeff_keys:
        print(f"  {k}: {best[k]}")


if __name__ == "__main__":
    main()
