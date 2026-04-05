"""Logistic regression baseline for SACKV chunk importance prediction.

Labels each chunk as important (1) if its mean attention over decode steps
exceeds the 75th percentile of attention across all chunks in that example.

Trains sklearn LogisticRegression on the 7 SACKV features and reports:
- Learned coefficients (feature importance)
- 5-fold cross-validated AUC, precision, recall, F1
- Saves model coefficients to offline/output/logreg_coefficients.json

Usage:
    python -m offline.analysis.train_logreg
    python -m offline.analysis.train_logreg --traces offline/output/traces.jsonl --chunked offline/output/chunked_examples.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_dataset(traces_path: Path, chunked_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build feature matrix X and label vector y from traces + chunked examples.

    Returns:
        X: (n_chunks, 7) feature matrix
        y: (n_chunks,) binary labels — 1 if attention > 75th percentile in example
        feature_names: list of 7 feature names
    """
    # Load chunked examples keyed by (example_id, strategy)
    chunk_meta: dict[tuple[str, str], dict[int, dict]] = {}
    for line in chunked_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["example_id"], row["strategy"])
        chunk_meta[key] = {
            int(cid): meta
            for cid, meta in row["runtime_chunk_map"].items()
        }

    feature_names = [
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

        # Compute 75th percentile attention threshold for this example
        attentions = [float(s["mean_attention_over_steps"]) for s in summaries]
        threshold = float(np.percentile(attentions, 75))

        for s in summaries:
            cid = int(s["chunk_id"])
            meta = meta_map.get(cid, {})

            retrieval_score = float(s["retrieval_score"])
            recent_attention = float(s["recent_attention_final"])
            decode_recency_norm = min(float(s["decode_recency_final"]) / DECODE_RECENCY_DENOM, 1.0)
            chunk_length_norm = float(meta.get("chunk_length", 0)) / CHUNK_LENGTH_DENOM
            position_in_ctx = float(meta.get("position_in_ctx", 0.0))
            intra_div = float(meta.get("intra_chunk_diversity", 0.0))
            inter_div = float(meta.get("inter_chunk_diversity", 0.0))

            rows_X.append([
                retrieval_score,
                recent_attention,
                decode_recency_norm,
                chunk_length_norm,
                position_in_ctx,
                intra_div,
                inter_div,
            ])
            rows_y.append(1 if float(s["mean_attention_over_steps"]) >= threshold else 0)

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)
    return X, y, feature_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", default="offline/output/traces.jsonl")
    parser.add_argument("--chunked", default="offline/output/chunked_examples.jsonl")
    parser.add_argument("--out-dir", default="offline/output")
    parser.add_argument("--C", type=float, default=1.0, help="Logistic regression regularization (inverse strength).")
    parser.add_argument("--drop-attention", action="store_true", help="Exclude recent_attention from features (tests non-tautological signal).")
    args = parser.parse_args()

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_validate
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import make_scorer, roc_auc_score
    except ImportError:
        raise SystemExit("scikit-learn not installed. Run: pip install scikit-learn")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    print("Loading dataset...")
    X, y, feature_names = load_dataset(Path(args.traces), Path(args.chunked))
    if args.drop_attention:
        drop_idx = feature_names.index("recent_attention")
        X = np.delete(X, drop_idx, axis=1)
        feature_names = [f for f in feature_names if f != "recent_attention"]
        print("  Dropped: recent_attention")
    print(f"  {X.shape[0]} chunks, {y.mean()*100:.1f}% labeled important")

    # 5-fold cross-validated evaluation
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=args.C, max_iter=1000, random_state=42)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "auc": make_scorer(roc_auc_score, response_method="predict_proba"),
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }
    print("Running 5-fold cross-validation...")
    results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False)

    print("\n=== Cross-validation results ===")
    for metric in ("auc", "f1", "precision", "recall"):
        scores = results[f"test_{metric}"]
        print(f"  {metric:12s}: {scores.mean():.4f} ± {scores.std():.4f}")

    # Fit on full dataset to extract coefficients
    pipeline.fit(X, y)
    scaler = pipeline.named_steps["scaler"]
    logreg = pipeline.named_steps["logreg"]
    # Coefficients in original (unscaled) space for interpretability
    coeff_scaled = logreg.coef_[0]
    coeff_original = coeff_scaled / scaler.scale_

    print("\n=== Feature coefficients (original scale) ===")
    print(f"  Intercept: {logreg.intercept_[0]:.4f}")
    pairs = sorted(zip(feature_names, coeff_original), key=lambda x: abs(x[1]), reverse=True)
    for name, coef in pairs:
        direction = "+" if coef > 0 else "-"
        print(f"  {name:30s}: {coef:+.4f}  ({direction}important)")

    # Save coefficients
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coeff_path = out_dir / "logreg_coefficients.json"
    coeff_path.write_text(json.dumps({
        "feature_names": feature_names,
        "coefficients": {name: float(coef) for name, coef in zip(feature_names, coeff_original)},
        "intercept": float(logreg.intercept_[0]),
        "cv_auc_mean": float(results["test_auc"].mean()),
        "cv_auc_std": float(results["test_auc"].std()),
        "cv_f1_mean": float(results["test_f1"].mean()),
        "label_strategy": "attention_75th_percentile",
        "n_chunks": int(X.shape[0]),
        "positive_rate": float(y.mean()),
    }, indent=2) + "\n")
    print(f"\nCoefficients saved to {coeff_path}")

    # Plot coefficient bar chart
    if plt is not None:
        names, coefs = zip(*pairs)
        colors = ["#2196F3" if c > 0 else "#F44336" for c in coefs]
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(names, coefs, color=colors, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient (original scale)")
        ax.set_title(
            f"Logistic Regression Feature Coefficients\n"
            f"(5-fold CV AUC={results['test_auc'].mean():.3f}±{results['test_auc'].std():.3f}, "
            f"label=attention>75th percentile)"
        )
        fig.tight_layout()
        plot_path = out_dir / "logreg_coefficients.png"
        fig.savefig(plot_path, dpi=150)
        print(f"Plot saved to {plot_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
