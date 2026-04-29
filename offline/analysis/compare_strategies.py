"""Compare logistic regression results across chunking strategies.

Reads logreg_<strategy>.json files produced by train_logreg.py and generates:
1. AUC comparison bar chart (all features vs no-attention, per strategy)
2. Coefficient heatmap across strategies (no-attention features only)

Usage:
    # First run train_logreg.py for each strategy:
    #   python -m offline.analysis.train_logreg --strategy-label retrieval --traces offline/output_retrieval/traces.jsonl --chunked offline/output_retrieval/chunked_examples.jsonl
    #   python -m offline.analysis.train_logreg --strategy-label fixed --traces offline/output_fixed/traces.jsonl --chunked offline/output_fixed/chunked_examples.jsonl
    #   python -m offline.analysis.train_logreg --strategy-label paragraph --traces offline/output_paragraph/traces.jsonl --chunked offline/output_paragraph/chunked_examples.jsonl

    python -m offline.analysis.compare_strategies
    python -m offline.analysis.compare_strategies --results-dir offline/output --out-dir offline/output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="offline/output", help="Directory containing logreg_<strategy>.json files.")
    parser.add_argument("--out-dir", default="offline/output")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise SystemExit("matplotlib/numpy not installed. Run: pip install matplotlib numpy")

    results_dir = Path(args.results_dir)
    result_files = sorted(results_dir.glob("logreg_*.json"))
    if not result_files:
        raise SystemExit(f"No logreg_*.json files found in {results_dir}. Run train_logreg.py first.")

    all_results: list[dict] = []
    for path in result_files:
        data = json.loads(path.read_text())
        all_results.append(data)
        print(f"Loaded: {path.name} — strategy={data['strategy']}, n_chunks={data['n_chunks']}")

    strategies = [r["strategy"] for r in all_results]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: AUC comparison bar chart ---
    auc_full = [r["full"]["cv_auc_mean"] for r in all_results]
    auc_no_attn = [r["no_attention"]["cv_auc_mean"] for r in all_results]
    auc_full_std = [r["full"]["cv_auc_std"] for r in all_results]
    auc_no_attn_std = [r["no_attention"]["cv_auc_std"] for r in all_results]

    x = np.arange(len(strategies))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, auc_full, width, yerr=auc_full_std, capsize=4,
                   color="#2196F3", label="All 7 features", edgecolor="white")
    bars2 = ax.bar(x + width / 2, auc_no_attn, width, yerr=auc_no_attn_std, capsize=4,
                   color="#FF9800", label="Without attention", edgecolor="white")

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in strategies])
    ax.set_ylabel("5-Fold CV AUC")
    ax.set_ylim(0.5, 1.05)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Random baseline")
    ax.legend()
    ax.set_title("SACKV Logistic Regression AUC by Chunking Strategy\n(label = attention > 75th percentile)")
    fig.tight_layout()
    auc_path = out_dir / "strategy_auc_comparison.png"
    fig.savefig(auc_path, dpi=150)
    print(f"\nSaved AUC comparison to {auc_path}")
    plt.close(fig)

    # --- Figure 2: Coefficient heatmap (no-attention features across strategies) ---
    # Use the feature set from the first result as reference
    feat_names = all_results[0]["no_attention"]["feature_names"]
    coeff_matrix = np.zeros((len(feat_names), len(strategies)))
    for j, result in enumerate(all_results):
        coeff_map = result["no_attention"]["coefficients_std"]
        for i, feat in enumerate(feat_names):
            coeff_matrix[i, j] = coeff_map.get(feat, 0.0)

    fig, ax = plt.subplots(figsize=(6 + len(strategies), 6))
    vmax = np.abs(coeff_matrix).max()
    im = ax.imshow(coeff_matrix, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([s.capitalize() for s in strategies], fontsize=11)
    ax.set_yticks(range(len(feat_names)))
    ax.set_yticklabels(feat_names, fontsize=10)
    for i in range(len(feat_names)):
        for j in range(len(strategies)):
            ax.text(j, i, f"{coeff_matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="Standardized Coefficient")
    ax.set_title("Feature Coefficients by Chunking Strategy\n(without recent_attention, standardized scale)")
    fig.tight_layout()
    heatmap_path = out_dir / "strategy_coefficient_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    print(f"Saved coefficient heatmap to {heatmap_path}")
    plt.close(fig)

    # Print summary table
    print("\n=== AUC Summary ===")
    print(f"{'Strategy':>12}  {'Full AUC':>10}  {'No-Attn AUC':>12}  {'Drop':>6}")
    for r in all_results:
        full = r["full"]["cv_auc_mean"]
        no_a = r["no_attention"]["cv_auc_mean"]
        print(f"{r['strategy']:>12}  {full:>10.4f}  {no_a:>12.4f}  {full-no_a:>+6.4f}")


if __name__ == "__main__":
    main()
