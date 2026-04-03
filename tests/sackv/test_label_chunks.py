import json
import tempfile
import unittest
from pathlib import Path

from offline.label_chunks import label_traced_chunks
from offline.schemas import (
    ChunkTraceSummary,
    ChunkedExample,
    ContextDoc,
    OfflineChunkRecord,
    OfflineExample,
    TraceBundle,
)
from vllm.sackv.features import FEATURE_NAMES


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        stripped = text.strip()
        if not stripped:
            return []
        return list(range(len(stripped.split())))


class StubLabelRunner:
    model_name = "stub-model"
    tokenizer_name = "stub-tokenizer"
    max_new_tokens = 64

    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()

    def generate_from_prompt(self, prompt: str) -> dict[str, object]:
        if "Shakespeare evidence" not in prompt:
            return {"generated_text": "Christopher Marlowe"}
        return {"generated_text": "William Shakespeare"}


class ExplodingLabelRunner(StubLabelRunner):
    def generate_from_prompt(self, prompt: str) -> dict[str, object]:  # noqa: ARG002
        raise AssertionError("baseline_zero rows should skip ablation reruns")


def make_example() -> OfflineExample:
    return OfflineExample(
        example_id="ex-1",
        dataset="musique_s",
        query="Who wrote Hamlet?",
        answers=["William Shakespeare"],
        contexts=[
            ContextDoc(doc_id="doc-1", title="Hamlet", text="Shakespeare evidence"),
            ContextDoc(doc_id="doc-2", title=None, text="Distractor evidence"),
        ],
        source_split="train",
        source_file="fixtures/cacheblend_sample.json",
    )


def make_chunked_example() -> ChunkedExample:
    return ChunkedExample(
        example_id="ex-1",
        dataset="musique_s",
        source_split="train",
        source_file="fixtures/cacheblend_sample.json",
        strategy="retrieval",
        prompt="System\n\nRetrieved Context:\nShakespeare evidence\n\nDistractor evidence\n\nQuestion:\nWho wrote Hamlet?\nAnswer:",
        input_ids=[0, 1, 2, 3, 4, 5],
        context_token_offset=2,
        total_context_tokens=4,
        runtime_chunk_map={
            1: {
                "chunk_id": 1,
                "chunk_length": 2,
                "position_in_ctx": 0.0,
            },
            2: {
                "chunk_id": 2,
                "chunk_length": 2,
                "position_in_ctx": 0.5,
            },
        },
        offline_chunks=[
            OfflineChunkRecord(
                chunk_id=1,
                doc_id="doc-1",
                text="Shakespeare evidence",
                retrieval_score=0.9,
                context_relative_start=0,
                context_relative_end=2,
                prompt_relative_start=2,
                prompt_relative_end=4,
                token_end_real=2,
                token_end_block_aligned=2,
            ),
            OfflineChunkRecord(
                chunk_id=2,
                doc_id="doc-2",
                text="Distractor evidence",
                retrieval_score=0.2,
                context_relative_start=2,
                context_relative_end=4,
                prompt_relative_start=4,
                prompt_relative_end=6,
                token_end_real=4,
                token_end_block_aligned=4,
            ),
        ],
        chunker_metadata={"chunking_strategy": "retrieval"},
    )


def make_trace_bundle(*, baseline_output_text: str) -> TraceBundle:
    return TraceBundle(
        example_id="ex-1",
        dataset="musique_s",
        strategy="retrieval",
        model_name="stub-model",
        tokenizer_name="stub-tokenizer",
        decode_mode="greedy",
        max_new_tokens=64,
        eos_token_id=2,
        attention_reduction_rule="stub-rule",
        attention_epsilon=1e-4,
        context_token_offset=2,
        chunk_summaries=[
            ChunkTraceSummary(
                chunk_id=1,
                retrieval_score=0.9,
                mean_attention_over_steps=0.4,
                recent_attention_final=0.3,
                decode_recency_final=2,
                generation_steps_observed=2,
                recent_attention_curve=[0.2, 0.3],
                decode_recency_curve=[1, 2],
            ),
            ChunkTraceSummary(
                chunk_id=2,
                retrieval_score=0.2,
                mean_attention_over_steps=0.1,
                recent_attention_final=0.05,
                decode_recency_final=1,
                generation_steps_observed=2,
                recent_attention_curve=[0.05, 0.05],
                decode_recency_curve=[1, 1],
            ),
        ],
        baseline_output_text=baseline_output_text,
        baseline_output_token_ids=[10, 11],
        baseline_generation_length=2,
        baseline_qa_score=None,
        raw_decode_settings={"greedy": True},
    )


class LabelChunksTest(unittest.TestCase):
    def test_label_traced_chunks_builds_per_chunk_rows_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_path = tmp_path / "labels.jsonl"
            stats_path = tmp_path / "label_stats.json"
            debug_output_path = tmp_path / "debug_example" / "labeling.json"
            failures_path = tmp_path / "failures.jsonl"
            run_config_path = tmp_path / "run_config.json"
            run_config_path.write_text(json.dumps({}))

            rows = label_traced_chunks(
                examples=[make_example()],
                chunked_examples=[make_chunked_example()],
                trace_bundles=[make_trace_bundle(baseline_output_text="William Shakespeare")],
                runner=StubLabelRunner(),
                output_path=output_path,
                stats_path=stats_path,
                debug_output_path=debug_output_path,
                failures_path=failures_path,
                run_config_path=run_config_path,
            )

            self.assertEqual(len(rows), 2)
            row_by_id = {row.chunk_id: row for row in rows}
            self.assertEqual(row_by_id[1].label, 1)
            self.assertEqual(row_by_id[2].label, 0)
            self.assertEqual(row_by_id[1].label_source, "ablation")
            self.assertEqual(row_by_id[1].ablated_output_text, "Christopher Marlowe")
            self.assertEqual(len(row_by_id[1].features), len(FEATURE_NAMES))

            rows_json = [
                json.loads(line)
                for line in output_path.read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows_json), 2)
            self.assertIn("raw_features", rows_json[0])

            stats = json.loads(stats_path.read_text())
            self.assertEqual(stats["label_balance"]["needed"], 1)
            self.assertEqual(stats["label_balance"]["not_needed"], 1)
            self.assertEqual(stats["usable_labeled_rows"], 2)

            debug_payload = json.loads(debug_output_path.read_text())
            self.assertEqual(debug_payload["baseline_answer"], "William Shakespeare")
            self.assertIn("ablated_answer", debug_payload)

            run_config = json.loads(run_config_path.read_text())
            self.assertEqual(run_config["label_threshold"], 0.2)
            self.assertEqual(run_config["feature_version"], "sackv-features/v1")

    def test_label_traced_chunks_skips_rows_when_baseline_f1_is_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_path = tmp_path / "labels.jsonl"
            stats_path = tmp_path / "label_stats.json"
            debug_output_path = tmp_path / "debug_example" / "labeling.json"
            failures_path = tmp_path / "failures.jsonl"
            run_config_path = tmp_path / "run_config.json"
            run_config_path.write_text(json.dumps({}))

            rows = label_traced_chunks(
                examples=[make_example()],
                chunked_examples=[make_chunked_example()],
                trace_bundles=[make_trace_bundle(baseline_output_text="Unknown person")],
                runner=ExplodingLabelRunner(),
                output_path=output_path,
                stats_path=stats_path,
                debug_output_path=debug_output_path,
                failures_path=failures_path,
                run_config_path=run_config_path,
            )

            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row.label is None for row in rows))
            self.assertTrue(all(row.label_source == "skip" for row in rows))
            self.assertTrue(all(row.skip_reason == "baseline_zero" for row in rows))

            stats = json.loads(stats_path.read_text())
            self.assertEqual(stats["usable_labeled_rows"], 0)
            self.assertEqual(stats["skipped_baseline_zero"], 2)
            self.assertFalse(debug_output_path.exists())


if __name__ == "__main__":
    unittest.main()
