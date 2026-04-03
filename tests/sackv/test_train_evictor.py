import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from offline.schemas import LabeledChunkRow
from offline.train_evictor import load_usable_training_rows, train_evictor
from vllm.sackv.features import build_feature_vector


class _FeatureSource:
    def __init__(
        self,
        *,
        retrieval_score: float,
        recent_attention: float,
        decode_recency: int,
        chunk_length: int,
        position_in_ctx: float,
        intra_chunk_diversity: float = 0.0,
        inter_chunk_diversity: float = 0.0,
    ) -> None:
        self.retrieval_score = retrieval_score
        self.recent_attention = recent_attention
        self.decode_recency = decode_recency
        self.chunk_length = chunk_length
        self.position_in_ctx = position_in_ctx
        self.intra_chunk_diversity = intra_chunk_diversity
        self.inter_chunk_diversity = inter_chunk_diversity


def make_labeled_row(*, example_index: int, chunk_id: int, label: int) -> LabeledChunkRow:
    raw_features = {
        "retrieval_score": 0.9 if label == 1 else 0.1,
        "recent_attention": 0.8 if label == 1 else 0.2,
        "decode_recency": 8 if label == 1 else 1,
        "chunk_length": 64,
        "position_in_ctx": 0.1 * chunk_id,
        "intra_chunk_diversity": 0.3,
        "inter_chunk_diversity": 0.6,
    }
    features = list(
        build_feature_vector(
            _FeatureSource(
                retrieval_score=raw_features["retrieval_score"],
                recent_attention=raw_features["recent_attention"],
                decode_recency=raw_features["decode_recency"],
                chunk_length=raw_features["chunk_length"],
                position_in_ctx=raw_features["position_in_ctx"],
            )
        )
    )
    return LabeledChunkRow(
        example_id=f"ex-{example_index}",
        dataset="musique_s",
        strategy="retrieval",
        chunk_id=chunk_id,
        features=features,
        raw_features=raw_features,
        baseline_f1=1.0,
        ablated_f1=0.0 if label == 1 else 1.0,
        f1_drop=1.0 if label == 1 else 0.0,
        label=label,
        label_source="ablation",
    )


class TrainEvictorTest(unittest.TestCase):
    def test_load_usable_training_rows_filters_skips_and_validates_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = Path(tmpdir) / "labels.jsonl"
            usable_row = make_labeled_row(example_index=1, chunk_id=1, label=1)
            skipped_row = LabeledChunkRow(
                example_id="ex-skip",
                dataset="musique_s",
                strategy="retrieval",
                chunk_id=99,
                label=None,
                label_source="skip",
                skip_reason="baseline_zero",
            )
            labels_path.write_text(
                "\n".join(
                    json.dumps(asdict(row), sort_keys=True)
                    for row in (usable_row, skipped_row)
                )
                + "\n"
            )

            rows = load_usable_training_rows(labels_path)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].example_id, "ex-1")
            self.assertEqual(rows[0].label, 1)

    def test_train_evictor_exports_metrics_splits_and_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            labels_path = tmp_path / "labels.jsonl"
            run_config_path = tmp_path / "run_config.json"
            splits_path = tmp_path / "splits.json"
            metrics_path = tmp_path / "metrics.json"
            evictor_path = tmp_path / "evictor.pt"
            evictor_meta_path = tmp_path / "evictor_meta.json"
            failures_path = tmp_path / "failures.jsonl"

            rows = []
            for example_index in range(1, 6):
                rows.append(make_labeled_row(example_index=example_index, chunk_id=1, label=1))
                rows.append(make_labeled_row(example_index=example_index, chunk_id=2, label=0))
            labels_path.write_text(
                "\n".join(json.dumps(asdict(row), sort_keys=True) for row in rows) + "\n"
            )
            run_config_path.write_text(
                json.dumps(
                    {
                        "seed": 7,
                        "model_name": "stub-trace-model",
                        "tokenizer_name": "stub-tokenizer",
                        "attention_reduction_rule": "stub-rule",
                        "max_new_tokens": 64,
                        "temperature": 0.0,
                        "top_k": None,
                        "top_p": None,
                        "greedy": True,
                        "attention_epsilon": 1e-4,
                        "ema_lambda": 0.9,
                    }
                )
            )

            with patch(
                "offline.train_evictor.validate_runtime_export",
                return_value=None,
            ) as validate_mock:
                metrics = train_evictor(
                    labels_path=labels_path,
                    run_config_path=run_config_path,
                    splits_path=splits_path,
                    metrics_path=metrics_path,
                    evictor_path=evictor_path,
                    evictor_meta_path=evictor_meta_path,
                    failures_path=failures_path,
                    batch_size=4,
                    max_epochs=4,
                    patience=2,
                )

            validate_mock.assert_called_once()
            self.assertTrue(splits_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(evictor_path.exists())
            self.assertTrue(evictor_meta_path.exists())
            self.assertIn("best_val_loss", metrics)

            saved_metrics = json.loads(metrics_path.read_text())
            self.assertEqual(saved_metrics["loss"], "BCELoss")
            self.assertIn("precision", saved_metrics)
            self.assertIn("confusion_matrix", saved_metrics)

            saved_splits = json.loads(splits_path.read_text())
            self.assertEqual(saved_splits["seed"], 7)
            self.assertGreater(len(saved_splits["train_example_ids"]), 0)
            self.assertGreater(len(saved_splits["val_example_ids"]), 0)

            saved_meta = json.loads(evictor_meta_path.read_text())
            self.assertEqual(saved_meta["input_dim"], 7)
            self.assertEqual(saved_meta["feature_order"][0], "retrieval_score")
            self.assertEqual(saved_meta["trace_model_name"], "stub-trace-model")
            self.assertEqual(saved_meta["tokenizer_name"], "stub-tokenizer")


if __name__ == "__main__":
    unittest.main()
