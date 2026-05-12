"""Logistic regression baseline for SACKV chunk importance prediction.

Labels each chunk as important (1) if its mean attention over decode steps
exceeds the 75th percentile of attention across all chunks in that example.

Trains sklearn LogisticRegression on the 7 SACKV features and reports:
- Learned coefficients in standardized space (directly comparable across features)
- 5-fold cross-validated AUC, precision, recall, F1
- Comparison plot: all features vs without recent_attention
- Saves results to offline/output/logreg_coefficients.json

Usage:
    python -m offline.analysis.train_logreg
    python -m offline.analysis.train_logreg --traces offline/output/traces.jsonl --chunked offline/output/chunked_examples.jsonl
    python -m offline.analysis.train_logreg --strategy-label fixed --traces offline/output_fixed/traces.jsonl --chunked offline/output_fixed/chunked_examples.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "retrieval_score",
    "recent_attention",
    "decode_recency_norm",
    "chunk_length_norm",
    "position_in_ctx",
    "intra_chunk_diversity",
    "inter_chunk_diversity",
]
DECODE_RECENCY_DENOM = 512.0
CHUNK_LENGTH_DENOM = 512.0


def load_dataset(traces_path: Path, chunked_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X and label vector y from traces + chunked examples.

    Returns:
        X: (n_chunks, 7) feature matrix
        y: (n_chunks,) binary labels — 1 if attention > 75th percentile in example
    """
    chunk_meta: dict[tuple[str, str], dict[int, dict]] = {}
    for line in chunked_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["example_id"], row["strategy"])
        chunk_meta[key] = {int(cid): meta for cid, meta in row["runtime_chunk_map"].items()}

    rows_X: list[list[float]] = []
    rows_y: list[int] = []

    for line in traces_path.read_text().splitlines():
        if not line.strip():
            continue
        trace = json.loads(line)
        key = (trace["example_id"], trace["strategy"])
        meta_map = chunk_meta.get(key, {})
        summaries = trace["chunk_summaries"]
        if not summaries:
            continue

        attentions = [float(s["mean_attention_over_steps"]) for s in summaries]
        threshold = float(np.nanpercentile(attentions, 75))
        if np.isnan(threshold):
            threshold = 0.0

        for s in summaries:
            cid = int(s["chunk_id"])
            meta = meta_map.get(cid, {})
            rows_X.append([
                float(s["retrieval_score"]),
                float(s["recent_attention_final"]),
                min(float(s["decode_recency_final"]) / DECODE_RECENCY_DENOM, 1.0),
                float(meta.get("chunk_length", 0)) / CHUNK_LENGTH_DENOM,
                float(meta.get("position_in_ctx", 0.0)),
                float(meta.get("intra_chunk_diversity", 0.0)),
                float(meta.get("inter_chunk_diversity", 0.0)),
            ])
            rows_y.append(1 if float(s["mean_attention_over_steps"]) >= threshold else 0)

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def run_logreg(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    C: float = 1.0,
) -> dict:
    """Fit logistic regression with 5-fold CV. Returns results dict."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import make_scorer, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=C, max_iter=1000, random_state=42)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "auc": make_scorer(roc_auc_score, response_method="predict_proba"),
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }
    cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
    pipeline.fit(X, y)

    # Standardized coefficients: change in log-odds per 1 std increase in feature.
    # These are directly comparable across features without rescaling artifacts.
    coeff_std = pipeline.named_steps["logreg"].coef_[0]
    scaler = pipeline.named_steps["scaler"]

    return {
        "feature_names": feature_names,
        "coeff_std": coeff_std,
        "intercept": float(pipeline.named_steps["logreg"].intercept_[0]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_std": scaler.scale_.tolist(),
        "cv_auc": cv_results["test_auc"],
        "cv_f1": cv_results["test_f1"],
        "cv_precision": cv_results["test_precision"],
        "cv_recall": cv_results["test_recall"],
        "n_chunks": int(X.shape[0]),
        "positive_rate": float(y.mean()),
    }


def print_results(results: dict, label: str = "") -> None:
    header = f"=== {label} ===" if label else "=== Results ==="
    print(f"\n{header}")
    print(f"  Chunks: {results['n_chunks']}, positive rate: {results['positive_rate']*100:.1f}%")
    for metric in ("auc", "f1", "precision", "recall"):
        scores = results[f"cv_{metric}"]
        print(f"  {metric:12s}: {scores.mean():.4f} ± {scores.std():.4f}")
    print("\n  Standardized coefficients (per 1 std increase):")
    pairs = sorted(
        zip(results["feature_names"], results["coeff_std"]),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    for name, coef in pairs:
        bar = "+" * int(abs(coef) * 5) if coef > 0 else "-" * int(abs(coef) * 5)
        print(f"  {name:30s}: {coef:+.4f}  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", default="offline/output/traces.jsonl")
    parser.add_argument("--chunked", default="offline/output/chunked_examples.jsonl")
    parser.add_argument("--out-dir", default="offline/output")
    parser.add_argument("--strategy-label", default="retrieval", help="Label for plot titles and output filenames.")
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    print("Loading dataset...")
    X, y = load_dataset(Path(args.traces), Path(args.chunked))
    print(f"  {X.shape[0]} chunks, {y.mean()*100:.1f}% labeled important")

    # Run 1: all 7 features
    print("Running CV (all features)...")
    results_full = run_logreg(X, y, FEATURE_NAMES, C=args.C)
    print_results(results_full, f"{args.strategy_label} — all features")

    # Run 2: drop recent_attention
    print("\nRunning CV (no attention)...")
    drop_idx = FEATURE_NAMES.index("recent_attention")
    X_no_attn = np.delete(X, drop_idx, axis=1)
    feat_no_attn = [f for f in FEATURE_NAMES if f != "recent_attention"]
    results_no_attn = run_logreg(X_no_attn, y, feat_no_attn, C=args.C)
    print_results(results_no_attn, f"{args.strategy_label} — no attention")

    # Save JSON
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"logreg_{args.strategy_label}.json"
    out_path.write_text(json.dumps({
        "strategy": args.strategy_label,
        "full": {
            "feature_names": results_full["feature_names"],
            "coefficients_std": {n: float(c) for n, c in zip(results_full["feature_names"], results_full["coeff_std"])},
            "coeff_std_list": [float(c) for c in results_full["coeff_std"]],
            "intercept": results_full["intercept"],
            "scaler_mean": results_full["scaler_mean"],
            "scaler_std": results_full["scaler_std"],
            "cv_auc_mean": float(results_full["cv_auc"].mean()),
            "cv_auc_std": float(results_full["cv_auc"].std()),
            "cv_f1_mean": float(results_full["cv_f1"].mean()),
        },
        "no_attention": {
            "feature_names": results_no_attn["feature_names"],
            "coefficients_std": {n: float(c) for n, c in zip(results_no_attn["feature_names"], results_no_attn["coeff_std"])},
            "coeff_std_list": [float(c) for c in results_no_attn["coeff_std"]],
            "intercept": results_no_attn["intercept"],
            "scaler_mean": results_no_attn["scaler_mean"],
            "scaler_std": results_no_attn["scaler_std"],
            "cv_auc_mean": float(results_no_attn["cv_auc"].mean()),
            "cv_auc_std": float(results_no_attn["cv_auc"].std()),
            "cv_f1_mean": float(results_no_attn["cv_f1"].mean()),
        },
        "label_strategy": "attention_75th_percentile",
        "n_chunks": results_full["n_chunks"],
    }, indent=2) + "\n")
    print(f"\nResults saved to {out_path}")

    if plt is None:
        return

    # Plot: side-by-side coefficient comparison (all features vs no attention)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, results, title in [
        (axes[0], results_full, f"All 7 Features\nAUC={results_full['cv_auc'].mean():.3f}±{results_full['cv_auc'].std():.3f}"),
        (axes[1], results_no_attn, f"Without recent_attention\nAUC={results_no_attn['cv_auc'].mean():.3f}±{results_no_attn['cv_auc'].std():.3f}"),
    ]:
        pairs = sorted(zip(results["feature_names"], results["coeff_std"]), key=lambda x: x[1])
        names, coefs = zip(*pairs)
        colors = ["#2196F3" if c > 0 else "#F44336" for c in coefs]
        ax.barh(names, coefs, color=colors, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Standardized Coefficient\n(log-odds per 1 std increase)")
        ax.set_title(title)

    fig.suptitle(f"SACKV Logistic Regression — {args.strategy_label} chunking\n(label = attention > 75th percentile)", y=1.02)
    fig.tight_layout()
    plot_path = out_dir / f"logreg_{args.strategy_label}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {plot_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
