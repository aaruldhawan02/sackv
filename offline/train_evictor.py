"""Train the offline SACKV evictor MLP and export runtime artifacts."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import pickle
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from offline.chunk_pipeline import (
    DEFAULT_CHUNK_STRATEGIES,
    DEFAULT_EMBED_MODEL_NAME,
    _load_examples_jsonl,
    prepare_chunked_examples,
)
from offline.constants import (
    CHUNKED_EXAMPLES_PATH,
    CHUNKING_DEBUG_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LABEL_THRESHOLD,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SAMPLE_SIZE,
    EVICTOR_META_PATH,
    EVICTOR_PATH,
    EXAMPLES_PATH,
    FAILURES_PATH,
    FEATURE_VERSION,
    LABEL_DEBUG_PATH,
    LABEL_STATS_PATH,
    LABELS_PATH,
    LOGREG_PATH,
    METRICS_PATH,
    MUSIQUE_DATA_PATH,
    PROMPT_TEMPLATE_VERSION,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    SPLITS_PATH,
    TRACE_DEBUG_PATH,
    TRACES_PATH,
    WIKIMQA_DATA_PATH,
)
from offline.data_utils import prepare_normalized_examples
from offline.label_chunks import (
    _load_trace_bundles_jsonl,
    label_traced_chunks,
)
from offline.schemas import LabeledChunkRow
from offline.trace_runner import (
    TransformersTraceRunner,
    _load_chunked_examples_jsonl,
    extract_trace_dataset,
)
from vllm.sackv.features import (
    CHUNK_LENGTH_DENOM,
    DECODE_RECENCY_DENOM,
    FEATURE_NAMES,
    build_feature_vector,
)
from vllm.sackv.mlp_model import SACKVMlpModel

logger = logging.getLogger(__name__)

TRAINING_STAGE = "training"


@dataclass
class _FeatureSource:
    retrieval_score: float
    recent_attention: float
    decode_recency: int
    chunk_length: int
    position_in_ctx: float
    intra_chunk_diversity: float
    inter_chunk_diversity: float


@dataclass
class PreparedTrainingRow:
    example_id: str
    dataset: str
    strategy: str
    chunk_id: int
    label: int
    features: list[float]
    raw_features: dict[str, float]
    prompt_template_version: str
    feature_version: str


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _append_failure(
    failures_path: Path,
    *,
    reason: str,
    example_id: str | None = None,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": TRAINING_STAGE,
        "example_id": example_id,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _load_labeled_rows_jsonl(path: Path) -> list[LabeledChunkRow]:
    rows: list[LabeledChunkRow] = []
    if not path.exists():
        raise FileNotFoundError(f"Labeled rows artifact not found: {path}")

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(LabeledChunkRow(**row))
    return rows


def _feature_source_from_raw(raw_features: dict[str, float]) -> _FeatureSource:
    return _FeatureSource(
        retrieval_score=float(raw_features["retrieval_score"]),
        recent_attention=float(raw_features["recent_attention"]),
        decode_recency=int(raw_features["decode_recency"]),
        chunk_length=int(raw_features["chunk_length"]),
        position_in_ctx=float(raw_features["position_in_ctx"]),
        intra_chunk_diversity=float(raw_features.get("intra_chunk_diversity", 0.0)),
        inter_chunk_diversity=float(raw_features.get("inter_chunk_diversity", 0.0)),
    )


def _validate_or_rebuild_features(row: LabeledChunkRow) -> list[float]:
    if row.raw_features:
        rebuilt = list(build_feature_vector(_feature_source_from_raw(row.raw_features)))
        if row.features:
            if len(row.features) != len(rebuilt):
                raise ValueError(
                    f"Feature length mismatch for example_id={row.example_id!r}, chunk_id={row.chunk_id}."
                )
            for actual, expected in zip(row.features, rebuilt):
                if abs(float(actual) - float(expected)) > 1e-6:
                    raise ValueError(
                        "Stored labeled-row features do not match the shared "
                        f"feature contract for example_id={row.example_id!r}, chunk_id={row.chunk_id}."
                    )
            return [float(value) for value in row.features]
        return rebuilt

    if not row.features:
        raise ValueError(
            f"Usable labeled row is missing both raw_features and features for example_id={row.example_id!r}."
        )
    return [float(value) for value in row.features]


def load_usable_training_rows(
    labels_path: Path = LABELS_PATH,
) -> list[PreparedTrainingRow]:
    labeled_rows = _load_labeled_rows_jsonl(labels_path)
    usable_rows: list[PreparedTrainingRow] = []
    for row in labeled_rows:
        if row.label_source != "ablation" or row.label is None:
            continue
        usable_rows.append(
            PreparedTrainingRow(
                example_id=row.example_id,
                dataset=row.dataset,
                strategy=row.strategy,
                chunk_id=row.chunk_id,
                label=int(row.label),
                features=_validate_or_rebuild_features(row),
                raw_features=dict(row.raw_features),
                prompt_template_version=row.prompt_template_version,
                feature_version=row.feature_version,
            )
        )

    if not usable_rows:
        raise ValueError("No usable labeled rows were found for supervised training.")
    return usable_rows


def _save_splits(
    *,
    splits_path: Path,
    seed: int,
    train_example_ids: list[str],
    val_example_ids: list[str],
) -> None:
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "train_example_ids": train_example_ids,
        "val_example_ids": val_example_ids,
    }
    splits_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_or_create_splits(
    *,
    rows: list[PreparedTrainingRow],
    run_config_path: Path = RUN_CONFIG_PATH,
    splits_path: Path = SPLITS_PATH,
    train_fraction: float = 0.8,
) -> dict[str, list[str]]:
    unique_example_ids = sorted({row.example_id for row in rows})
    if len(unique_example_ids) < 2:
        raise ValueError("At least two distinct example_ids are required for train/val splitting.")

    run_config = _load_json(run_config_path)
    seed = int(run_config.get("seed", 0))

    if splits_path.exists():
        payload = json.loads(splits_path.read_text())
        train_example_ids = sorted(payload["train_example_ids"])
        val_example_ids = sorted(payload["val_example_ids"])
        if set(train_example_ids) & set(val_example_ids):
            raise ValueError("Existing splits.json has overlapping train/val example ids.")
        if set(train_example_ids) | set(val_example_ids) != set(unique_example_ids):
            raise ValueError(
                "Existing splits.json does not match the current usable labeled-row example set."
            )
        if int(payload.get("seed", seed)) != seed:
            raise ValueError(
                "Existing splits.json seed does not match run_config.json. "
                "Remove the stale split artifact or fix the configuration."
            )
        return {
            "train_example_ids": train_example_ids,
            "val_example_ids": val_example_ids,
        }

    rng = random.Random(seed)
    shuffled = list(unique_example_ids)
    rng.shuffle(shuffled)

    split_index = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_fraction))))
    train_example_ids = sorted(shuffled[:split_index])
    val_example_ids = sorted(shuffled[split_index:])
    _save_splits(
        splits_path=splits_path,
        seed=seed,
        train_example_ids=train_example_ids,
        val_example_ids=val_example_ids,
    )
    return {
        "train_example_ids": train_example_ids,
        "val_example_ids": val_example_ids,
    }


def _rows_to_tensors(rows: Iterable[PreparedTrainingRow]) -> tuple[torch.Tensor, torch.Tensor]:
    rows_list = list(rows)
    x = torch.tensor([row.features for row in rows_list], dtype=torch.float32)
    y = torch.tensor([[float(row.label)] for row in rows_list], dtype=torch.float32)
    return x, y


def _split_rows_by_example_id(
    rows: list[PreparedTrainingRow],
    *,
    train_example_ids: list[str],
    val_example_ids: list[str],
) -> tuple[list[PreparedTrainingRow], list[PreparedTrainingRow]]:
    train_id_set = set(train_example_ids)
    val_id_set = set(val_example_ids)
    train_rows = [row for row in rows if row.example_id in train_id_set]
    val_rows = [row for row in rows if row.example_id in val_id_set]
    if not train_rows or not val_rows:
        raise ValueError("Train/validation split produced an empty partition.")
    return train_rows, val_rows


def _run_training_epoch(
    *,
    model: SACKVMlpModel,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    batch_size: int,
) -> float:
    model.train()
    permutation = torch.randperm(x_train.shape[0])
    total_loss = 0.0
    total_examples = 0
    for start in range(0, x_train.shape[0], batch_size):
        batch_indices = permutation[start:start + batch_size]
        batch_x = x_train[batch_indices]
        batch_y = y_train[batch_indices]
        optimizer.zero_grad()
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * batch_x.shape[0]
        total_examples += batch_x.shape[0]
    return total_loss / total_examples


def _evaluate_loss(
    *,
    model: SACKVMlpModel,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    criterion: nn.Module,
) -> float:
    model.eval()
    with torch.no_grad():
        predictions = model(x_eval)
        return float(criterion(predictions, y_eval).item())


def _roc_auc_score(labels: list[int], probabilities: list[float]) -> float | None:
    positives = [prob for label, prob in zip(labels, probabilities) if label == 1]
    negatives = [prob for label, prob in zip(labels, probabilities) if label == 0]
    if not positives or not negatives:
        return None

    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _collect_error_examples(
    *,
    rows: list[PreparedTrainingRow],
    probabilities: list[float],
    threshold: float = 0.5,
    limit: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for row, probability in zip(rows, probabilities):
        predicted_label = 1 if probability >= threshold else 0
        payload = {
            "example_id": row.example_id,
            "dataset": row.dataset,
            "strategy": row.strategy,
            "chunk_id": row.chunk_id,
            "label": row.label,
            "predicted_probability": probability,
            "raw_features": row.raw_features,
        }
        if predicted_label == 1 and row.label == 0:
            false_positives.append(payload)
        elif predicted_label == 0 and row.label == 1:
            false_negatives.append(payload)

    false_positives.sort(key=lambda item: item["predicted_probability"], reverse=True)
    false_negatives.sort(key=lambda item: item["predicted_probability"])
    return false_positives[:limit], false_negatives[:limit]


def _classification_metrics(
    *,
    rows: list[PreparedTrainingRow],
    probabilities: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    labels = [row.label for row in rows]
    predicted = [1 if probability >= threshold else 0 for probability in probabilities]

    tp = sum(1 for y, y_hat in zip(labels, predicted) if y == 1 and y_hat == 1)
    tn = sum(1 for y, y_hat in zip(labels, predicted) if y == 0 and y_hat == 0)
    fp = sum(1 for y, y_hat in zip(labels, predicted) if y == 0 and y_hat == 1)
    fn = sum(1 for y, y_hat in zip(labels, predicted) if y == 1 and y_hat == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    roc_auc = _roc_auc_score(labels, probabilities)
    false_positives, false_negatives = _collect_error_examples(
        rows=rows,
        probabilities=probabilities,
        threshold=threshold,
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _chunk_count_distribution(rows: list[PreparedTrainingRow]) -> dict[str, int]:
    counts = Counter(row.example_id for row in rows)
    distribution = Counter(counts.values())
    return {str(chunk_count): frequency for chunk_count, frequency in sorted(distribution.items())}


def _label_balance(rows: list[PreparedTrainingRow]) -> dict[str, int]:
    counts = Counter(row.label for row in rows)
    return {
        "needed": int(counts.get(1, 0)),
        "not_needed": int(counts.get(0, 0)),
    }


def _predict_probabilities(
    *,
    model: SACKVMlpModel,
    x_eval: torch.Tensor,
) -> list[float]:
    model.eval()
    with torch.no_grad():
        probabilities = model(x_eval).squeeze(1)
    return [float(value) for value in probabilities.tolist()]


def write_metrics(metrics: dict[str, Any], output_path: Path = METRICS_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


def write_evictor_meta(meta: dict[str, Any], output_path: Path = EVICTOR_META_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def validate_runtime_export(evictor_path: Path) -> None:
    from vllm.sackv.evictor import SemanticEvictor

    SemanticEvictor(str(evictor_path))


def update_run_config_for_training(
    *,
    run_config_path: Path,
    metrics_path: Path,
    evictor_path: Path,
    evictor_meta_path: Path,
    splits_path: Path,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config = _load_json(run_config_path)
    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "splits_path": str(splits_path),
            "metrics_path": str(metrics_path),
            "evictor_path": str(evictor_path),
            "evictor_meta_path": str(evictor_meta_path),
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def train_evictor(
    *,
    labels_path: Path = LABELS_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
    splits_path: Path = SPLITS_PATH,
    metrics_path: Path = METRICS_PATH,
    evictor_path: Path = EVICTOR_PATH,
    evictor_meta_path: Path = EVICTOR_META_PATH,
    failures_path: Path = FAILURES_PATH,
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 50,
    patience: int = 5,
) -> dict[str, Any]:
    rows = load_usable_training_rows(labels_path)
    run_config = _load_json(run_config_path)
    torch.manual_seed(int(run_config.get("seed", 0)))
    splits = load_or_create_splits(
        rows=rows,
        run_config_path=run_config_path,
        splits_path=splits_path,
    )
    train_rows, val_rows = _split_rows_by_example_id(
        rows,
        train_example_ids=splits["train_example_ids"],
        val_example_ids=splits["val_example_ids"],
    )

    x_train, y_train = _rows_to_tensors(train_rows)
    x_val, y_val = _rows_to_tensors(val_rows)

    model = SACKVMlpModel()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_state_dict: dict[str, Any] | None = None
    best_val_loss = float("inf")
    best_epoch = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = _run_training_epoch(
            model=model,
            x_train=x_train,
            y_train=y_train,
            optimizer=optimizer,
            criterion=criterion,
            batch_size=batch_size,
        )
        val_loss = _evaluate_loss(
            model=model,
            x_eval=x_val,
            y_eval=y_val,
            criterion=criterion,
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state_dict is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state_dict)
    evictor_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), evictor_path)

    try:
        validate_runtime_export(evictor_path)
    except Exception as exc:  # noqa: BLE001
        _append_failure(
            failures_path,
            reason=f"runtime_export_validation_failed: {exc}",
        )
        raise

    val_probabilities = _predict_probabilities(model=model, x_eval=x_val)
    evaluation = _classification_metrics(rows=val_rows, probabilities=val_probabilities)

    strategies = sorted({row.strategy for row in rows})
    prompt_versions = sorted({row.prompt_template_version for row in rows})
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "input_dim": len(FEATURE_NAMES),
        "optimizer": "Adam",
        "loss": "BCELoss",
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_trained": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_loss_history": train_losses,
        "val_loss_history": val_losses,
        "train_example_count": len(splits["train_example_ids"]),
        "val_example_count": len(splits["val_example_ids"]),
        "train_row_count": len(train_rows),
        "val_row_count": len(val_rows),
        "train_label_balance": _label_balance(train_rows),
        "val_label_balance": _label_balance(val_rows),
        "train_chunk_count_distribution": _chunk_count_distribution(train_rows),
        "val_chunk_count_distribution": _chunk_count_distribution(val_rows),
        "precision": evaluation["precision"],
        "recall": evaluation["recall"],
        "f1": evaluation["f1"],
        "roc_auc": evaluation["roc_auc"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "false_positives": evaluation["false_positives"],
        "false_negatives": evaluation["false_negatives"],
    }
    write_metrics(metrics, output_path=metrics_path)

    evictor_meta = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "input_dim": len(FEATURE_NAMES),
        "feature_order": list(FEATURE_NAMES),
        "normalization_constants": {
            "decode_recency_denom": DECODE_RECENCY_DENOM,
            "chunk_length_denom": CHUNK_LENGTH_DENOM,
        },
        "strategies": strategies,
        "prompt_template_version": prompt_versions[0] if len(prompt_versions) == 1 else prompt_versions,
        "attention_reduction_rule": run_config.get("attention_reduction_rule"),
        "trace_model_name": run_config.get("model_name"),
        "tokenizer_name": run_config.get("tokenizer_name"),
        "decode_config": {
            "max_new_tokens": run_config.get("max_new_tokens"),
            "temperature": run_config.get("temperature"),
            "top_k": run_config.get("top_k"),
            "top_p": run_config.get("top_p"),
            "greedy": run_config.get("greedy"),
            "attention_epsilon": run_config.get("attention_epsilon"),
            "ema_lambda": run_config.get("ema_lambda"),
        },
    }
    write_evictor_meta(evictor_meta, output_path=evictor_meta_path)
    update_run_config_for_training(
        run_config_path=run_config_path,
        metrics_path=metrics_path,
        evictor_path=evictor_path,
        evictor_meta_path=evictor_meta_path,
        splits_path=splits_path,
    )
    return metrics


def train_logreg_baseline(
    *,
    labels_path: Path = LABELS_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
    splits_path: Path = SPLITS_PATH,
    metrics_path: Path = METRICS_PATH,
    logreg_path: Path = LOGREG_PATH,
    evictor_meta_path: Path = EVICTOR_META_PATH,
    failures_path: Path = FAILURES_PATH,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    rows = load_usable_training_rows(labels_path)
    run_config = _load_json(run_config_path)
    splits = load_or_create_splits(
        rows=rows,
        run_config_path=run_config_path,
        splits_path=splits_path,
    )
    train_rows, val_rows = _split_rows_by_example_id(
        rows,
        train_example_ids=splits["train_example_ids"],
        val_example_ids=splits["val_example_ids"],
    )

    x_train = [row.features for row in train_rows]
    y_train = [row.label for row in train_rows]
    x_val = [row.features for row in val_rows]

    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(x_train, y_train)

    val_probabilities = [float(p) for p in model.predict_proba(x_val)[:, 1]]
    evaluation = _classification_metrics(rows=val_rows, probabilities=val_probabilities)

    logreg_path.parent.mkdir(parents=True, exist_ok=True)
    with logreg_path.open("wb") as f:
        pickle.dump(model, f)

    strategies = sorted({row.strategy for row in rows})
    prompt_versions = sorted({row.prompt_template_version for row in rows})
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "model_type": "logreg",
        "input_dim": len(FEATURE_NAMES),
        "train_example_count": len(splits["train_example_ids"]),
        "val_example_count": len(splits["val_example_ids"]),
        "train_row_count": len(train_rows),
        "val_row_count": len(val_rows),
        "train_label_balance": _label_balance(train_rows),
        "val_label_balance": _label_balance(val_rows),
        "train_chunk_count_distribution": _chunk_count_distribution(train_rows),
        "val_chunk_count_distribution": _chunk_count_distribution(val_rows),
        "precision": evaluation["precision"],
        "recall": evaluation["recall"],
        "f1": evaluation["f1"],
        "roc_auc": evaluation["roc_auc"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "false_positives": evaluation["false_positives"],
        "false_negatives": evaluation["false_negatives"],
    }
    write_metrics(metrics, output_path=metrics_path)

    evictor_meta = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "model_type": "logreg",
        "input_dim": len(FEATURE_NAMES),
        "feature_order": list(FEATURE_NAMES),
        "normalization_constants": {
            "decode_recency_denom": DECODE_RECENCY_DENOM,
            "chunk_length_denom": CHUNK_LENGTH_DENOM,
        },
        "strategies": strategies,
        "prompt_template_version": prompt_versions[0] if len(prompt_versions) == 1 else prompt_versions,
        "trace_model_name": run_config.get("model_name"),
        "tokenizer_name": run_config.get("tokenizer_name"),
    }
    write_evictor_meta(evictor_meta, output_path=evictor_meta_path)
    logger.info(
        "Logistic regression baseline: F1=%.3f  AUC=%.3f  (val rows=%d)",
        metrics["f1"],
        metrics["roc_auc"] or 0.0,
        len(val_rows),
    )
    return metrics


def _require_tokenizer_name(args: argparse.Namespace) -> str:
    if args.tokenizer_name is not None:
        return args.tokenizer_name
    run_config = _load_json(args.run_config_path)
    tokenizer_name = run_config.get("tokenizer_name")
    if tokenizer_name is None:
        raise ValueError("Tokenizer name is required for this stage.")
    return tokenizer_name


def _require_model_name(args: argparse.Namespace) -> str:
    if args.model_name is not None:
        return args.model_name
    run_config = _load_json(args.run_config_path)
    model_name = run_config.get("model_name")
    if model_name is None:
        raise ValueError("Model name is required for this stage.")
    return model_name

# TODO figure out which serving time tokenizer, embed-model to use
# NOTE using tokenizer: Qwen2.5-1.5B-Instruct, and embed-model: all-MiniLM-L6-v2
def run_prepare_data_stage(args: argparse.Namespace) -> None:
    """Run offline data preparation and chunking.

    This stage performs the first half of the offline pipeline:
    1. load and normalize raw dataset examples
    2. write `examples.jsonl`
    3. load the configured tokenizer
    4. chunk each normalized example with the shared runtime chunker
    5. write `chunked_examples.jsonl`
    6. update `run_config.json` and debug artifacts(failures.jsonl,)

    Inputs:
        - dataset paths from CLI args
        - tokenizer name
        - chunking strategy / embed model config

    Outputs:
        - `offline/output/examples.jsonl`
        - `offline/output/chunked_examples.jsonl`
        - chunking debug artifact
    """
    examples = prepare_normalized_examples(
        musique_path=args.musique_path or MUSIQUE_DATA_PATH,
        wikimqa_path=args.wikimqa_path or WIKIMQA_DATA_PATH,
        sample_size=args.sample_size,
        seed=args.seed,
        output_path=args.examples_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_require_tokenizer_name(args))
    prepare_chunked_examples(
        examples=examples,
        tokenizer=tokenizer,
        embed_model=args.embed_model,
        strategies=args.strategy or DEFAULT_CHUNK_STRATEGIES,
        output_path=args.chunked_examples_path,
        failures_path=args.failures_path,
        debug_output_path=args.chunk_debug_output_path,
        run_config_path=args.run_config_path,
        fixed_window_size=args.fixed_window_size,
    )


def run_trace_stage(args: argparse.Namespace) -> None:
    """Run offline trace extraction on chunked examples.

    This stage performs decode-time observation collection:
    1. load chunked examples from `chunked_examples.jsonl`
    2. construct a `TransformersTraceRunner`
    3. run baseline generation with full context
    4. record per-step attention-derived chunk observations
    5. summarize chunk traces and write `traces.jsonl`
    6. update trace metadata in `run_config.json`

    Inputs:
        - model name
        - tokenizer name
        - chunked example artifact

    Outputs:
        - `offline/output/traces.jsonl`
        - trace debug artifact
    """
    runner = TransformersTraceRunner(
        model_name=_require_model_name(args),
        tokenizer_name=_require_tokenizer_name(args),
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    extract_trace_dataset(
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        runner=runner,
        output_path=args.traces_path,
        failures_path=args.failures_path,
        debug_output_path=args.trace_debug_output_path,
        run_config_path=args.run_config_path,
    )


def run_label_stage(args: argparse.Namespace) -> None:
    """Run leave-one-out chunk labeling.

    This stage converts trace observations into supervised training rows:
    1. load normalized examples, chunked examples, and trace bundles
    2. rerun generation with one chunk removed at a time
    3. score baseline vs ablated outputs with QA F1
    4. compute F1 drop for each chunk
    5. assign `label=1` when the chunk is needed
    6. write labeled rows and labeling statistics

    Inputs:
        - `examples.jsonl`
        - `chunked_examples.jsonl`
        - `traces.jsonl`
        - model/tokenizer for ablation reruns

    Outputs:
        - `offline/output/labels.jsonl`
        - `offline/output/label_stats.json`
        - labeling debug artifact
    """
    runner = TransformersTraceRunner(
        model_name=_require_model_name(args),
        tokenizer_name=_require_tokenizer_name(args),
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    label_traced_chunks(
        examples=_load_examples_jsonl(args.examples_path),
        chunked_examples=_load_chunked_examples_jsonl(args.chunked_examples_path),
        trace_bundles=_load_trace_bundles_jsonl(args.traces_path),
        runner=runner,
        label_threshold=args.label_threshold,
        output_path=args.labels_path,
        stats_path=args.label_stats_path,
        debug_output_path=args.label_debug_output_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )

def run_train_stage(args: argparse.Namespace) -> None:
    """Train and export the evictor MLP.

    This stage performs supervised training on usable labeled rows:
    1. load usable rows from `labels.jsonl`
    2. create or reuse example-level train/validation splits
    3. train `SACKVMlpModel` with BCELoss
    4. early-stop on validation loss and keep the best checkpoint
    5. export `evictor.pt` and `evictor_meta.json`
    6. validate runtime loading through `SemanticEvictor`

    Inputs:
        - labeled chunk rows
        - run config / split config
        - optimizer and training hyperparameters

    Outputs:
        - `offline/output/splits.json`
        - `offline/output/metrics.json`
        - `offline/output/evictor.pt`
        - `offline/output/evictor_meta.json`
    """
    if args.model_type == "logreg":
        train_logreg_baseline(
            labels_path=args.labels_path,
            run_config_path=args.run_config_path,
            splits_path=args.splits_path,
            metrics_path=args.metrics_path,
            logreg_path=args.logreg_path,
            evictor_meta_path=args.evictor_meta_path,
            failures_path=args.failures_path,
        )
    else:
        train_evictor(
            labels_path=args.labels_path,
            run_config_path=args.run_config_path,
            splits_path=args.splits_path,
            metrics_path=args.metrics_path,
            evictor_path=args.evictor_path,
            evictor_meta_path=args.evictor_meta_path,
            failures_path=args.failures_path,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export the offline SACKV evictor."
    )
    parser.add_argument(
        "stage",
        choices=("prepare-data", "trace", "label", "train", "all"),
        help="Pipeline stage to run.",
    )
    parser.add_argument("--model-name", default=None, help="Trace/label model name.")
    parser.add_argument("--tokenizer-name", default=None, help="Tokenizer name.")
    parser.add_argument(
        "--musique-path",
        type=Path,
        default=None,
        help="Optional explicit path to musique_s.json.",
    )
    parser.add_argument(
        "--wikimqa-path",
        type=Path,
        default=None,
        help="Optional explicit path to wikimqa.json.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Combined normalized-example sample size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Sampling seed for dataset preparation.",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL_NAME,
        help="Embedding model used for chunking.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        choices=list(DEFAULT_CHUNK_STRATEGIES),
        help="Chunking strategy. Repeat to run multiple.",
    )
    parser.add_argument(
        "--fixed-window-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Fixed-window chunk size.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Max decode steps for tracing/labeling.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Execution device for trace/label inference. Defaults to auto-detect (mps, cuda, then cpu).",
    )
    parser.add_argument(
        "--label-threshold",
        type=float,
        default=DEFAULT_LABEL_THRESHOLD,
        help="Absolute F1-drop threshold for needed=1.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=50,
        help="Max training epochs before early stopping.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early-stopping patience on validation loss.",
    )
    parser.add_argument(
        "--model-type",
        choices=("mlp", "logreg"),
        default="logreg",
        help="Model type to train: logreg (baseline) or mlp.",
    )
    parser.add_argument("--logreg-path", type=Path, default=LOGREG_PATH)
    parser.add_argument("--examples-path", type=Path, default=EXAMPLES_PATH)
    parser.add_argument("--chunked-examples-path", type=Path, default=CHUNKED_EXAMPLES_PATH)
    parser.add_argument("--traces-path", type=Path, default=TRACES_PATH)
    parser.add_argument("--labels-path", type=Path, default=LABELS_PATH)
    parser.add_argument("--label-stats-path", type=Path, default=LABEL_STATS_PATH)
    parser.add_argument("--splits-path", type=Path, default=SPLITS_PATH)
    parser.add_argument("--metrics-path", type=Path, default=METRICS_PATH)
    parser.add_argument("--evictor-path", type=Path, default=EVICTOR_PATH)
    parser.add_argument("--evictor-meta-path", type=Path, default=EVICTOR_META_PATH)
    parser.add_argument("--failures-path", type=Path, default=FAILURES_PATH)
    parser.add_argument("--run-config-path", type=Path, default=RUN_CONFIG_PATH)
    parser.add_argument(
        "--chunk-debug-output-path",
        type=Path,
        default=CHUNKING_DEBUG_PATH,
    )
    parser.add_argument(
        "--trace-debug-output-path",
        type=Path,
        default=TRACE_DEBUG_PATH,
    )
    parser.add_argument(
        "--label-debug-output-path",
        type=Path,
        default=LABEL_DEBUG_PATH,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.stage == "prepare-data":
        run_prepare_data_stage(args)
    elif args.stage == "trace":
        run_trace_stage(args)
    elif args.stage == "label":
        run_label_stage(args)
    elif args.stage == "train":
        run_train_stage(args)
    elif args.stage == "all":
        run_prepare_data_stage(args)
        run_trace_stage(args)
        run_label_stage(args)
        run_train_stage(args)


if __name__ == "__main__":
    main()
