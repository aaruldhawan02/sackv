"""Budget vs Quality curve for SACKV.

Reads replay_stats.json and plots quality retention vs memory saved
across budget thresholds. This is the core motivating figure showing
that SACKV degrades gracefully under memory pressure.

Usage:
    python -m offline.analysis.plot_budget_curve
    python -m offline.analysis.plot_budget_curve --stats offline/output/replay_stats.json --out offline/output/budget_curve.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default="offline/output/replay_stats.json")
    parser.add_argument("--out", default="offline/output/budget_curve.png")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib not installed. Run: pip install matplotlib")

    stats = json.loads(Path(args.stats).read_text())
    configs = stats["ranked_configs"]

    # For each budget threshold, pick the best-scoring config
    by_budget: dict[float, dict] = {}
    for c in configs:
        bt = float(c["utility_config"]["budget_threshold"])
        if bt not in by_budget or c["avg_replay_score"] > by_budget[bt]["avg_replay_score"]:
            by_budget[bt] = c

    budgets = sorted(by_budget)
    quality = [by_budget[b]["avg_quality_proxy_score"] or 0.0 for b in budgets]
    memory_saved = [by_budget[b]["avg_estimated_memory_saved"] for b in budgets]
    # budget_threshold = fraction of chunks KEPT, so eviction fraction = 1 - threshold
    eviction_pct = [(1.0 - b) * 100 for b in budgets]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_quality = "#2196F3"
    color_memory = "#F44336"

    ax1.plot(eviction_pct, quality, color=color_quality, marker="o", linewidth=2, label="Quality Retention")
    ax1.set_xlabel("KV Cache Eviction Target (%)")
    ax1.set_ylabel("Quality Proxy Score\n(retained attention-weighted chunk importance)", color=color_quality)
    ax1.set_ylim(0.0, 1.05)
    ax1.tick_params(axis="y", labelcolor=color_quality)

    ax2 = ax1.twinx()
    ax2.plot(eviction_pct, memory_saved, color=color_memory, marker="s", linestyle="--", linewidth=2, label="Actual Memory Saved")
    ax2.set_ylabel("Actual Fraction of KV Cache Freed", color=color_memory)
    ax2.set_ylim(0.0, 0.55)
    ax2.tick_params(axis="y", labelcolor=color_memory)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    plt.title("SACKV: Quality vs Memory Budget Tradeoff\n(best config per budget threshold)")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved to {out}")

    print("\nBudget summary:")
    print(f"{'Eviction%':>10}  {'Quality':>8}  {'MemSaved':>9}")
    for b, q, m in zip(budgets, quality, memory_saved):
        print(f"{(1-b)*100:>9.0f}%  {q:>8.3f}  {m:>9.3f}")


if __name__ == "__main__":
    main()
