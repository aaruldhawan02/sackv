import json
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline.chunk_pipeline import prepare_chunked_examples
from offline.data_utils import prepare_normalized_examples
from offline.label_chunks import label_traced_chunks
from offline.trace_runner import TransformersTraceRunner, extract_trace_dataset
from offline.train_evictor import train_evictor
from vllm.sackv.mlp_model import SACKVMlpModel


FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "cacheblend_sample.json"
)


class FakeTokenizer:
    def __init__(self) -> None:
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._next_id = 1

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        tokens = text.split()
        token_ids: list[int] = []
        for token in tokens:
            if token not in self._token_to_id:
                token_id = self._next_id
                self._next_id += 1
                self._token_to_id[token] = token_id
                self._id_to_token[token_id] = token
            token_ids.append(self._token_to_id[token])
        return token_ids

    def decode(self, tokens, skip_special_tokens=True):  # noqa: ARG002
        return " ".join(self._id_to_token.get(int(token), str(token)) for token in tokens)


class FakeEmbedder:
    model_name = "fake-embedder"

    def encode(self, text):
        lowered = str(text).lower()
        if "hamlet" in lowered:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "sky" in lowered or "blue" in lowered:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


@dataclass
class FakeChunkMeta:
    chunk_id: int
    token_start: int
    token_end: int
    token_end_real: int
    doc_id: str
    retrieval_score: float
    recent_attention: float = 0.0
    decode_recency: int = 0
    chunk_length: int = 0
    position_in_ctx: float = 0.0
    blocks: list[int] = field(default_factory=list)


class FakeSemanticChunker:
    def __init__(
        self,
        tokenizer,
        strategy,
        block_size,
        fixed_window_size,
        embed_model,
    ):
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.block_size = block_size
        self.fixed_window_size = fixed_window_size
        self.embed_model = embed_model

    def chunk(self, tokens, query_embedding, doc_boundaries=None, doc_ids=None):  # noqa: ARG002
        assert self.strategy == "retrieval"
        assert doc_boundaries is not None
        assert doc_ids is not None
        total_tokens = len(tokens)
        chunk_map = {}
        for chunk_id, ((start, end), doc_id) in enumerate(
            zip(doc_boundaries, doc_ids),
            start=1,
        ):
            chunk_map[chunk_id] = FakeChunkMeta(
                chunk_id=chunk_id,
                token_start=start,
                token_end=end,
                token_end_real=end,
                doc_id=doc_id,
                retrieval_score=0.9,
                chunk_length=end - start,
                position_in_ctx=start / total_tokens if total_tokens else 0.0,
            )
        return chunk_map


class StubTraceRunner(TransformersTraceRunner):
    def _answer_for_prompt(self, prompt: str) -> str:
        lowered = prompt.lower()
        if "who wrote hamlet?" in lowered:
            return "William Shakespeare" if "shakespeare" in lowered else "Christopher Marlowe"
        if "what color is the daytime sky?" in lowered:
            return "blue" if "blue" in lowered else "green"
        return "unknown"

    def _run_manual_decode(self, chunked_example):  # noqa: ANN001
        attention = np.zeros(
            chunked_example.context_token_offset + chunked_example.total_context_tokens,
            dtype=np.float32,
        )
        attention[
            chunked_example.context_token_offset:
            chunked_example.context_token_offset + chunked_example.total_context_tokens
        ] = 1.0
        return {
            "generated_token_ids": [10, 11],
            "generated_text": self._answer_for_prompt(chunked_example.prompt),
            "per_step_token_attentions": [attention, attention.copy()],
            "eos_token_id": 2,
        }

    def generate_from_prompt(self, prompt: str) -> dict[str, object]:
        return {
            "generated_text": self._answer_for_prompt(prompt),
            "generated_token_ids": [10, 11],
            "per_step_token_attentions": [],
            "eos_token_id": 2,
        }


def _validate_export_with_model(evictor_path: Path) -> None:
    model = SACKVMlpModel()
    state = torch.load(evictor_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()


class OfflinePipelineTest(unittest.TestCase):
    def test_end_to_end_offline_pipeline_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            musique_path = tmp_path / "musique_s.json"
            wikimqa_path = tmp_path / "wikimqa.json"
            examples_path = tmp_path / "examples.jsonl"
            chunked_examples_path = tmp_path / "chunked_examples.jsonl"
            traces_path = tmp_path / "traces.jsonl"
            labels_path = tmp_path / "labels.jsonl"
            label_stats_path = tmp_path / "label_stats.json"
            metrics_path = tmp_path / "metrics.json"
            splits_path = tmp_path / "splits.json"
            evictor_path = tmp_path / "evictor.pt"
            evictor_meta_path = tmp_path / "evictor_meta.json"
            failures_path = tmp_path / "failures.jsonl"
            run_config_path = tmp_path / "run_config.json"
            chunk_debug_path = tmp_path / "debug_example" / "chunking.json"
            trace_debug_path = tmp_path / "debug_example" / "trace.json"
            label_debug_path = tmp_path / "debug_example" / "labeling.json"

            musique_path.write_text(FIXTURE_PATH.read_text())
            wikimqa_path.write_text("[]")
            run_config_path.write_text(
                json.dumps(
                    {
                        "seed": 7,
                        "tokenizer_name": "fake-tokenizer",
                        "model_name": "stub-model",
                    }
                )
            )

            examples = prepare_normalized_examples(
                musique_path=musique_path,
                wikimqa_path=wikimqa_path,
                sample_size=10,
                seed=7,
                output_path=examples_path,
                failures_path=failures_path,
                run_config_path=run_config_path,
            )
            self.assertEqual(len(examples), 2)

            with patch(
                "offline.chunk_pipeline._get_runtime_chunker_class",
                return_value=FakeSemanticChunker,
            ), patch(
                "offline.chunk_pipeline._get_embedder",
                return_value=FakeEmbedder(),
            ):
                chunked_examples = prepare_chunked_examples(
                    examples=examples,
                    tokenizer=FakeTokenizer(),
                    embed_model="fake-embedder",
                    strategies=("retrieval",),
                    output_path=chunked_examples_path,
                    failures_path=failures_path,
                    debug_output_path=chunk_debug_path,
                    run_config_path=run_config_path,
                )

            self.assertEqual(len(chunked_examples), 2)
            self.assertTrue(all(example.context_token_offset > 0 for example in chunked_examples))

            runner = StubTraceRunner(
                model_name="stub-model",
                tokenizer_name="stub-tokenizer",
                tokenizer=FakeTokenizer(),
                model=object(),
            )
            trace_bundles = extract_trace_dataset(
                chunked_examples=chunked_examples,
                runner=runner,
                output_path=traces_path,
                failures_path=failures_path,
                debug_output_path=trace_debug_path,
                run_config_path=run_config_path,
            )
            self.assertEqual(len(trace_bundles), 2)
            self.assertTrue(
                all(bundle.chunk_summaries for bundle in trace_bundles)
            )

            labeled_rows = label_traced_chunks(
                examples=examples,
                chunked_examples=chunked_examples,
                trace_bundles=trace_bundles,
                runner=runner,
                output_path=labels_path,
                stats_path=label_stats_path,
                debug_output_path=label_debug_path,
                failures_path=failures_path,
                run_config_path=run_config_path,
            )
            self.assertEqual(len(labeled_rows), 2)
            self.assertTrue(all(row.label_source == "ablation" for row in labeled_rows))

            with patch(
                "offline.train_evictor.validate_runtime_export",
                side_effect=_validate_export_with_model,
            ):
                metrics = train_evictor(
                    labels_path=labels_path,
                    run_config_path=run_config_path,
                    splits_path=splits_path,
                    metrics_path=metrics_path,
                    evictor_path=evictor_path,
                    evictor_meta_path=evictor_meta_path,
                    failures_path=failures_path,
                    batch_size=2,
                    max_epochs=4,
                    patience=2,
                )

            self.assertTrue(examples_path.exists())
            self.assertTrue(chunked_examples_path.exists())
            self.assertTrue(traces_path.exists())
            self.assertTrue(labels_path.exists())
            self.assertTrue(evictor_path.exists())
            self.assertTrue(evictor_meta_path.exists())
            self.assertIn("best_val_loss", metrics)


if __name__ == "__main__":
    unittest.main()
