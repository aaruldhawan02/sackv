import json
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np

from offline.chunk_pipeline import prepare_chunked_examples, semantic_chunk_offline
from offline.prompt_template import (
    ANSWER_HEADER,
    CONTEXT_HEADER,
    QUESTION_HEADER,
    build_offline_prompt,
)
from offline.schemas import ContextDoc, OfflineExample


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        stripped = text.strip()
        if not stripped:
            return []
        return list(range(len(stripped.split())))

    def decode(self, tokens, skip_special_tokens=True):  # noqa: ARG002
        return " ".join(str(token) for token in tokens)


class FakeEmbedder:
    model_name = "fake-embedder"

    def encode(self, text):  # noqa: ARG002
        return np.array([1.0, 2.0, 3.0], dtype=np.float32)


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
        if self.strategy == "retrieval":
            assert doc_boundaries is not None
            assert doc_ids is not None
            return {
                index: FakeChunkMeta(
                    chunk_id=index,
                    token_start=start,
                    token_end=end,
                    token_end_real=end,
                    doc_id=doc_id,
                    retrieval_score=0.4 + (0.1 * index),
                    chunk_length=end - start,
                    position_in_ctx=start / len(tokens) if tokens else 0.0,
                )
                for index, ((start, end), doc_id) in enumerate(
                    zip(doc_boundaries, doc_ids),
                    start=1,
                )
            }
        if self.strategy == "paragraph":
            return {}

        chunk_map = {}
        chunk_id = 1
        for start in range(0, len(tokens), self.fixed_window_size):
            end = min(start + self.fixed_window_size, len(tokens))
            chunk_map[chunk_id] = FakeChunkMeta(
                chunk_id=chunk_id,
                token_start=start,
                token_end=end,
                token_end_real=end,
                doc_id=f"{self.strategy}_{chunk_id}",
                retrieval_score=0.5,
                chunk_length=end - start,
                position_in_ctx=start / len(tokens) if tokens else 0.0,
            )
            chunk_id += 1
        return chunk_map


def make_example() -> OfflineExample:
    return OfflineExample(
        example_id="ex-1",
        dataset="musique_s",
        query="Who wrote Hamlet?",
        answers=["William Shakespeare"],
        contexts=[
            ContextDoc(
                doc_id="doc-1",
                title="Hamlet",
                text="Hamlet is a tragedy written by Shakespeare.",
            ),
            ContextDoc(
                doc_id="doc-2",
                title=None,
                text="William Shakespeare wrote Hamlet.",
            ),
        ],
        source_split="train",
        source_file="fixtures/cacheblend_sample.json",
    )


class ChunkPipelineTest(unittest.TestCase):
    def test_build_offline_prompt_tracks_doc_boundaries(self) -> None:
        prompt = build_offline_prompt(make_example(), FakeTokenizer())

        self.assertIn(f"{CONTEXT_HEADER}:", prompt.prompt)
        self.assertIn(f"{QUESTION_HEADER}:", prompt.prompt)
        self.assertIn(f"{ANSWER_HEADER}:", prompt.prompt)
        self.assertEqual(prompt.doc_ids, ["doc-1", "doc-2"])
        self.assertEqual(prompt.doc_boundaries[0][0], 0)
        self.assertEqual(prompt.doc_boundaries[0][1], prompt.doc_boundaries[1][0])
        self.assertEqual(prompt.doc_boundaries[-1][1], prompt.total_context_tokens)
        self.assertGreater(prompt.context_token_offset, 0)

    def test_semantic_chunk_offline_builds_runtime_and_offline_chunks(self) -> None:
        with patch(
            "offline.chunk_pipeline._get_runtime_chunker_class",
            return_value=FakeSemanticChunker,
        ), patch(
            "offline.chunk_pipeline._get_embedder",
            return_value=FakeEmbedder(),
        ):
            chunked = semantic_chunk_offline(
                example=make_example(),
                strategy="retrieval",
                tokenizer=FakeTokenizer(),
                embed_model="fake-embedder",
            )

        self.assertEqual(chunked.strategy, "retrieval")
        self.assertEqual(len(chunked.offline_chunks), 2)
        self.assertEqual(sorted(chunked.runtime_chunk_map.keys()), [1, 2])
        self.assertEqual(
            chunked.offline_chunks[0].prompt_relative_start,
            chunked.context_token_offset + chunked.offline_chunks[0].context_relative_start,
        )
        self.assertEqual(
            chunked.chunker_metadata["retrieval_score_normalization_rule"],
            "clip_to_[0,1]",
        )
        self.assertEqual(chunked.chunker_metadata["requested_strategy"], "retrieval")

    def test_semantic_chunk_offline_uses_real_runtime_semantic_chunker(self) -> None:
        from vllm.sackv.chunker import SemanticChunker

        fake_embedder = FakeEmbedder()
        with patch(
            "offline.chunk_pipeline._get_runtime_chunker_class",
            return_value=SemanticChunker,
        ), patch(
            "offline.chunk_pipeline._get_embedder",
            return_value=fake_embedder,
        ), patch(
            "vllm.sackv.chunker.SentenceTransformer",
            return_value=fake_embedder,
        ):
            chunked = semantic_chunk_offline(
                example=make_example(),
                strategy="retrieval",
                tokenizer=FakeTokenizer(),
                embed_model="fake-embedder",
            )

        self.assertEqual(chunked.strategy, "retrieval")
        self.assertEqual(len(chunked.offline_chunks), 2)
        self.assertEqual(sorted(chunked.runtime_chunk_map.keys()), [1, 2])
        first_meta = chunked.runtime_chunk_map[1]
        self.assertEqual(first_meta.doc_id, "doc-1")
        self.assertEqual(first_meta.recent_attention, 0.0)
        self.assertEqual(first_meta.decode_recency, 0)
        self.assertEqual(first_meta.blocks, [])
        self.assertAlmostEqual(first_meta.retrieval_score, 1.0)
        self.assertEqual(
            chunked.offline_chunks[0].context_relative_start,
            first_meta.token_start,
        )
        self.assertEqual(
            chunked.offline_chunks[0].context_relative_end,
            first_meta.token_end_real,
        )

    def test_semantic_chunk_offline_paragraph_falls_back_to_fixed(self) -> None:
        with patch(
            "offline.chunk_pipeline._get_runtime_chunker_class",
            return_value=FakeSemanticChunker,
        ), patch(
            "offline.chunk_pipeline._get_embedder",
            return_value=FakeEmbedder(),
        ):
            chunked = semantic_chunk_offline(
                example=make_example(),
                strategy="paragraph",
                tokenizer=FakeTokenizer(),
                embed_model="fake-embedder",
                fixed_window_size=4,
            )

        self.assertEqual(chunked.strategy, "fixed")
        self.assertEqual(chunked.chunker_metadata["requested_strategy"], "paragraph")
        self.assertEqual(chunked.chunker_metadata["chunking_strategy"], "fixed")
        self.assertGreaterEqual(len(chunked.offline_chunks), 1)

    def test_prepare_chunked_examples_writes_outputs_and_debug(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            output_path = tmp_path / "chunked_examples.jsonl"
            debug_output_path = tmp_path / "debug_example" / "chunking.json"
            failures_path = tmp_path / "failures.jsonl"
            run_config_path = tmp_path / "run_config.json"
            run_config_path.write_text(json.dumps({"tokenizer_name": "fake-tokenizer"}))

            with patch(
                "offline.chunk_pipeline._get_runtime_chunker_class",
                return_value=FakeSemanticChunker,
            ), patch(
                "offline.chunk_pipeline._get_embedder",
                return_value=FakeEmbedder(),
            ):
                chunked_examples = prepare_chunked_examples(
                    examples=[make_example()],
                    tokenizer=FakeTokenizer(),
                    embed_model="fake-embedder",
                    strategies=("fixed", "retrieval"),
                    output_path=output_path,
                    failures_path=failures_path,
                    debug_output_path=debug_output_path,
                    run_config_path=run_config_path,
                    fixed_window_size=4,
                )

            self.assertEqual(len(chunked_examples), 2)
            self.assertTrue(output_path.exists())
            self.assertTrue(debug_output_path.exists())

            rows = [
                json.loads(line)
                for line in output_path.read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 2)
            self.assertIn("runtime_chunk_map", rows[0])
            self.assertIn("offline_chunks", rows[0])

            debug_payload = json.loads(debug_output_path.read_text())
            self.assertIn("prompt_text", debug_payload)
            self.assertIn("chunk_texts", debug_payload)

            run_config = json.loads(run_config_path.read_text())
            self.assertEqual(run_config["chunking_strategy"], ["fixed", "retrieval"])
            self.assertEqual(run_config["embedding_model_name"], "fake-embedder")


if __name__ == "__main__":
    unittest.main()
