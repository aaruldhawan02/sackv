"""Generate paper figures from eval_results_rescored.jsonl.

Produces four figures:
1. Budget vs substring_match/F1 curves (one plot per chunking strategy, 5 policy lines)
2. Chunking strategy comparison at 30% budget
3. Feature ablation bar chart (substring_match/F1 per subset at 30% budget)
4. Cross-dataset generalization table printed to stdout

Usage:
    python -m offline.analysis.plot_eval_results
    python -m offline.analysis.plot_eval_results --results offline/output/eval_results_rescored.jsonl --out-dir offline/output/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_results(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def plot_budget_curves(rows: list[dict], out_dir: Path) -> None:
    """Figure 1: Budget vs EM/F1 curves, one plot per chunking strategy."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib required: pip install matplotlib")

    strategies = sorted({r["strategy"] for r in rows})
    policies = ["no_eviction", "sackv", "logreg", "recency_only", "random"]
    budgets = sorted({r["budget_fraction"] for r in rows})
    colors = {
        "no_eviction": "#2196F3",
        "sackv": "#4CAF50",
        "logreg": "#9C27B0",
        "recency_only": "#FF9800",
        "random": "#F44336",
    }

    for strategy in strategies:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, metric in zip(axes, ["substring_match", "f1"]):
            for policy in policies:
                ys = [
                    _mean([
                        r[metric] for r in rows
                        if r["strategy"] == strategy
                        and r["policy"] == policy
                        and r["budget_fraction"] == budget
                        and r["feature_subset"] == "all_7"
                    ])
                    for budget in budgets
                ]
                ax.plot(
                    [b * 100 for b in budgets], ys,
                    marker="o", label=policy, color=colors.get(policy),
                )
            ax.set_xlabel("% context chunks evicted")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(f"{strategy.capitalize()} — {metric.replace('_', ' ').upper()}")
            ax.legend(fontsize=8)
            ax.set_ylim(0, 1.05)

        fig.suptitle(f"Budget vs Quality ({strategy} chunking)")
        fig.tight_layout()
        out_path = out_dir / f"budget_curve_{strategy}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")


def plot_strategy_comparison(rows: list[dict], out_dir: Path, budget: float = 0.3) -> None:
    """Figure 2: Chunking strategy comparison at a fixed budget."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise SystemExit("matplotlib and numpy required")

    strategies = sorted({r["strategy"] for r in rows})
    policies = ["sackv", "logreg", "recency_only", "random"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ["substring_match", "f1"]):
        x = np.arange(len(strategies))
        width = 0.2
        for i, policy in enumerate(policies):
            ys = [
                _mean([
                    r[metric] for r in rows
                    if r["strategy"] == s
                    and r["policy"] == policy
                    and r["budget_fraction"] == budget
                    and r["feature_subset"] == "all_7"
                ])
                for s in strategies
            ]
            ax.bar(x + i * width, ys, width, label=policy)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels([s.capitalize() for s in strategies])
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Chunking Strategy at {int(budget * 100)}% budget")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    out_path = out_dir / "strategy_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_feature_ablation(rows: list[dict], out_dir: Path, budget: float = 0.3) -> None:
    """Figure 3: Feature ablation bar chart for sackv policy."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise SystemExit("matplotlib and numpy required")

    subsets = ["retrieval_only", "attention_only", "retrieval_plus_attention", "all_7"]
    ablation_rows = [r for r in rows if r["policy"] == "sackv" and r["budget_fraction"] == budget]
    if not ablation_rows:
        print("No ablation rows found — skipping feature ablation plot")
        return

    strategies = sorted({r["strategy"] for r in ablation_rows})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ["substring_match", "f1"]):
        x = np.arange(len(subsets))
        width = 0.25
        for i, strategy in enumerate(strategies):
            ys = [
                _mean([
                    r[metric] for r in ablation_rows
                    if r["feature_subset"] == s and r["strategy"] == strategy
                ])
                for s in subsets
            ]
            ax.bar(x + i * width, ys, width, label=strategy)
        ax.set_xticks(x + width)
        ax.set_xticklabels(subsets, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Feature Ablation — SACKV at {int(budget * 100)}% budget")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    out_path = out_dir / "feature_ablation.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_generalization_table(rows: list[dict], budget: float = 0.3) -> None:
    """Figure 4: Cross-dataset generalization table (stdout)."""
    datasets = sorted({r["dataset"] for r in rows})
    policies = ["no_eviction", "sackv", "logreg", "recency_only", "random"]

    print(f"\n=== Cross-Dataset Generalization (budget={int(budget * 100)}%) ===")
    print(f"{'Policy':>14}  " + "  ".join(f"{d:>12}" for d in datasets))
    for policy in policies:
        vals = []
        for dataset in datasets:
            sm_vals = [
                r["substring_match"] for r in rows
                if r["policy"] == policy
                and r["budget_fraction"] == budget
                and r["dataset"] == dataset
                and r["feature_subset"] == "all_7"
            ]
            vals.append(f"{_mean(sm_vals):.3f}" if sm_vals else "  N/A ")
        print(f"{policy:>14}  " + "  ".join(f"{v:>12}" for v in vals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="offline/output/eval_results_rescored.jsonl")
    parser.add_argument("--out-dir", default="offline/output/figures")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=logging.INFO)

    results_path = Path(args.results)
    if not results_path.exists():
        raise SystemExit(
            f"eval_results.jsonl not found: {results_path}. Run the eval stage first."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_results(results_path)
    print(f"Loaded {len(rows)} eval rows")

    plot_budget_curves(rows, out_dir)
    plot_strategy_comparison(rows, out_dir)
    plot_feature_ablation(rows, out_dir)
    print_generalization_table(rows)


if __name__ == "__main__":
    main()
