import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offline.schemas import ChunkTraceSummary, ChunkedExample, OfflineChunkRecord
from offline.trace_runner import (
    ATTENTION_REDUCTION_RULE,
    TransformersTraceRunner,
    compute_chunk_attention_step,
    extract_trace_dataset,
    reduce_last_token_attention,
    summarize_chunk_traces,
)


def make_chunked_example() -> ChunkedExample:
    return ChunkedExample(
        example_id="ex-1",
        dataset="musique_s",
        source_split="train",
        source_file="fixtures/cacheblend_sample.json",
        strategy="retrieval",
        prompt="System\n\nContext:\nA B C D\n\nQuestion:\nQ\nAnswer:",
        input_ids=[0, 1, 2, 3, 4, 5],
        context_token_offset=2,
        total_context_tokens=4,
        runtime_chunk_map={
            1: {"chunk_id": 1, "token_start": 0, "token_end_real": 2},
            2: {"chunk_id": 2, "token_start": 2, "token_end_real": 4},
        },
        offline_chunks=[
            OfflineChunkRecord(
                chunk_id=1,
                doc_id="doc-1",
                text="A B",
                retrieval_score=0.8,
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
                text="C D",
                retrieval_score=0.4,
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


class StubTraceRunner(TransformersTraceRunner):
    def _run_manual_decode(self, chunked_example: ChunkedExample):  # noqa: ARG002
        return {
            "generated_token_ids": [10, 11],
            "generated_text": "stub answer",
            "per_step_token_attentions": [
                np.array([0.0, 0.0, 0.2, 0.4, 0.6, 0.8], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.7], dtype=np.float32),
            ],
            "eos_token_id": 2,
        }


class TraceRunnerTest(unittest.TestCase):
    def test_reduce_last_token_attention_uses_last_layer_and_averages_heads(self) -> None:
        attentions = [
            np.zeros((1, 2, 1, 4), dtype=np.float32),
            np.array(
                [[[[0.1, 0.2, 0.3, 0.4]], [[0.2, 0.4, 0.6, 0.8]]]],
                dtype=np.float32,
            ),
        ]

        reduced = reduce_last_token_attention(attentions)

        np.testing.assert_allclose(reduced, np.array([0.15, 0.3, 0.45, 0.6]))

    def test_compute_chunk_attention_step_slices_context_region_only(self) -> None:
        chunked_example = make_chunked_example()
        attention = np.array([0.9, 0.8, 0.2, 0.4, 0.6, 0.8], dtype=np.float32)

        step = compute_chunk_attention_step(
            attention,
            offline_chunks=chunked_example.offline_chunks,
            context_token_offset=chunked_example.context_token_offset,
            total_context_tokens=chunked_example.total_context_tokens,
        )

        self.assertAlmostEqual(step[1], 0.3)
        self.assertAlmostEqual(step[2], 0.7)

    def test_summarize_chunk_traces_builds_curves_and_final_recency(self) -> None:
        chunked_example = make_chunked_example()
        summaries = summarize_chunk_traces(
            chunked_example=chunked_example,
            per_step_chunk_attentions=[
                {1: 0.3, 2: 0.7},
                {1: 0.0, 2: 0.6},
            ],
            ema_lambda=0.9,
            attention_epsilon=1e-4,
        )

        summary_by_id = {summary.chunk_id: summary for summary in summaries}
        self.assertEqual(summary_by_id[1].generation_steps_observed, 2)
        self.assertEqual(summary_by_id[1].decode_recency_final, 1)
        self.assertEqual(summary_by_id[2].decode_recency_final, 2)
        self.assertEqual(len(summary_by_id[1].recent_attention_curve), 2)
        self.assertIsInstance(summary_by_id[1], ChunkTraceSummary)

    def test_extract_trace_dataset_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_path = tmp_path / "traces.jsonl"
            failures_path = tmp_path / "failures.jsonl"
            debug_output_path = tmp_path / "debug_example" / "trace.json"
            run_config_path = tmp_path / "run_config.json"
            run_config_path.write_text(json.dumps({}))

            runner = StubTraceRunner(
                model_name="stub-model",
                tokenizer_name="stub-tokenizer",
                max_new_tokens=64,
            )
            traces = extract_trace_dataset(
                chunked_examples=[make_chunked_example()],
                runner=runner,
                output_path=output_path,
                failures_path=failures_path,
                debug_output_path=debug_output_path,
                run_config_path=run_config_path,
            )

            self.assertEqual(len(traces), 1)
            self.assertTrue(output_path.exists())
            self.assertTrue(debug_output_path.exists())

            rows = [
                json.loads(line)
                for line in output_path.read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model_name"], "stub-model")
            self.assertEqual(rows[0]["attention_reduction_rule"], ATTENTION_REDUCTION_RULE)
            self.assertEqual(rows[0]["baseline_output_text"], "stub answer")

            debug_payload = json.loads(debug_output_path.read_text())
            self.assertIn("per_step_chunk_attention_table", debug_payload)
            self.assertIn("final_generated_answer", debug_payload)

            run_config = json.loads(run_config_path.read_text())
            self.assertEqual(run_config["model_name"], "stub-model")
            self.assertEqual(run_config["tokenizer_name"], "stub-tokenizer")
            self.assertEqual(run_config["max_new_tokens"], 64)

    def test_generate_from_token_ids_returns_generated_text(self) -> None:
        calls = []

        class CapturingRunner(TransformersTraceRunner):
            def _generate_from_input_ids(self, input_ids, *, capture_attentions):
                calls.append({"input_ids": input_ids, "capture_attentions": capture_attentions})
                return {
                    "generated_token_ids": [42],
                    "generated_text": "the answer",
                    "per_step_token_attentions": [],
                    "eos_token_id": 2,
                }

        runner = CapturingRunner(model_name="stub", tokenizer_name="stub")
        result = runner.generate_from_token_ids([1, 2, 3])

        self.assertEqual(result, "the answer")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["input_ids"], [1, 2, 3])
        self.assertFalse(calls[0]["capture_attentions"])


if __name__ == "__main__":
    unittest.main()
