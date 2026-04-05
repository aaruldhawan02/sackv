import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from offline.replay_eval import (
    evaluate_replay_for_config,
    select_final_utility_config,
)
from offline.schemas import (
    ChunkTraceSummary,
    ChunkedExample,
    FinalConfigSummary,
    OfflineChunkRecord,
    OfflineExample,
    TraceBundle,
    UtilityConfig,
)
from vllm.sackv.evictor import SemanticEvictor
from vllm.v1.core.kv_cache_utils import ChunkMeta


@dataclass
class _RuntimeMeta:
    chunk_length: int
    position_in_ctx: float
    intra_chunk_diversity: float
    inter_chunk_diversity: float


class ReplayEvalTest(unittest.TestCase):
    def _make_chunked_example(self) -> ChunkedExample:
        return ChunkedExample(
            example_id="ex-1",
            dataset="musique_s",
            source_split="unknown",
            source_file="offline/data/musique_s.json",
            strategy="retrieval",
            prompt="prompt",
            input_ids=[1, 2, 3],
            context_token_offset=1,
            total_context_tokens=100,
            runtime_chunk_map={
                1: _RuntimeMeta(
                    chunk_length=40,
                    position_in_ctx=0.1,
                    intra_chunk_diversity=0.2,
                    inter_chunk_diversity=0.3,
                ),
                2: _RuntimeMeta(
                    chunk_length=60,
                    position_in_ctx=0.5,
                    intra_chunk_diversity=0.1,
                    inter_chunk_diversity=0.1,
                ),
            },
            offline_chunks=[
                OfflineChunkRecord(
                    chunk_id=1,
                    doc_id="doc-1",
                    text="relevant evidence",
                    retrieval_score=0.9,
                    context_relative_start=0,
                    context_relative_end=40,
                    prompt_relative_start=1,
                    prompt_relative_end=41,
                    token_end_real=41,
                    token_end_block_aligned=48,
                ),
                OfflineChunkRecord(
                    chunk_id=2,
                    doc_id="doc-2",
                    text="background evidence",
                    retrieval_score=0.2,
                    context_relative_start=40,
                    context_relative_end=100,
                    prompt_relative_start=41,
                    prompt_relative_end=101,
                    token_end_real=101,
                    token_end_block_aligned=112,
                ),
            ],
        )

    def _make_trace_bundle(self) -> TraceBundle:
        return TraceBundle(
            example_id="ex-1",
            dataset="musique_s",
            strategy="retrieval",
            model_name="stub-model",
            tokenizer_name="stub-tokenizer",
            decode_mode="greedy",
            max_new_tokens=64,
            eos_token_id=None,
            attention_reduction_rule="last_layer_mean_heads_mean_chunk_span_context_only",
            attention_epsilon=1e-4,
            context_token_offset=1,
            chunk_summaries=[
                ChunkTraceSummary(
                    chunk_id=1,
                    retrieval_score=0.9,
                    mean_attention_over_steps=0.6,
                    recent_attention_final=0.5,
                    decode_recency_final=1,
                    generation_steps_observed=4,
                ),
                ChunkTraceSummary(
                    chunk_id=2,
                    retrieval_score=0.2,
                    mean_attention_over_steps=0.1,
                    recent_attention_final=0.1,
                    decode_recency_final=10,
                    generation_steps_observed=4,
                ),
            ],
        )

    def test_evaluate_replay_for_config_ranks_lower_utility_chunk_first(self) -> None:
        config = UtilityConfig(
            alpha=0.5,
            beta=0.3,
            gamma=0.2,
            delta=0.1,
            eta=0.0,
            theta=0.0,
            budget_threshold=0.8,
            strategy="retrieval",
            feature_order=[
                "retrieval_score",
                "recent_attention",
                "decode_recency_norm",
                "chunk_length_norm",
                "position_in_ctx",
                "intra_chunk_diversity",
                "inter_chunk_diversity",
            ],
        )
        replay_row = evaluate_replay_for_config(
            example=OfflineExample(
                example_id="ex-1",
                dataset="musique_s",
                query="question",
                answers=["answer"],
                contexts=[],
            ),
            chunked_example=self._make_chunked_example(),
            trace_bundle=self._make_trace_bundle(),
            config=config,
        )
        self.assertEqual(replay_row.eviction_order[0], 2)
        self.assertEqual(replay_row.chunks_evicted, [2])
        self.assertGreater(replay_row.replay_score, 0.0)

    def test_select_final_utility_config_writes_runtime_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            replay_stats_path = tmp_path / "replay_stats.json"
            utility_config_path = tmp_path / "utility_config.json"
            summary_path = tmp_path / "final_config_summary.json"
            run_config_path = tmp_path / "run_config.json"

            replay_stats_path.write_text(
                json.dumps(
                    {
                        "ranked_configs": [
                            {
                                "utility_config": {
                                    "alpha": 0.5,
                                    "beta": 0.3,
                                    "gamma": 0.2,
                                    "delta": 0.1,
                                    "eta": 0.0,
                                    "theta": 0.0,
                                    "budget_threshold": 0.8,
                                    "strategy": "retrieval",
                                },
                                "avg_replay_score": 0.75,
                            }
                        ]
                    }
                )
            )
            run_config_path.write_text(
                json.dumps(
                    {
                        "dataset_names": ["musique_s"],
                        "prompt_template_version": "sackv-prompt/v1",
                        "attention_reduction_rule": "stub-rule",
                        "attention_epsilon": 1e-4,
                        "max_new_tokens": 64,
                    }
                )
            )

            utility_config, summary = select_final_utility_config(
                replay_stats_path=replay_stats_path,
                run_config_path=run_config_path,
                utility_config_path=utility_config_path,
                final_config_summary_path=summary_path,
            )

            self.assertTrue(utility_config_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertEqual(utility_config.selection_source, "replay")
            self.assertEqual(summary.selection_source, "replay")

    def test_semantic_evictor_loads_utility_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "utility_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "alpha": 0.5,
                        "beta": 0.3,
                        "gamma": 0.2,
                        "delta": 0.1,
                        "eta": 0.0,
                        "theta": 0.0,
                        "budget_threshold": 0.8,
                        "strategy": "retrieval",
                        "feature_order": [
                            "retrieval_score",
                            "recent_attention",
                            "decode_recency_norm",
                            "chunk_length_norm",
                            "position_in_ctx",
                            "intra_chunk_diversity",
                            "inter_chunk_diversity",
                        ],
                        "feature_version": "sackv-features/v2",
                        "schema_version": "sackv-offline/v1",
                        "prompt_template_version": "sackv-prompt/v1",
                        "attention_reduction_rule": "stub-rule",
                        "attention_epsilon": 1e-4,
                        "max_new_tokens": 64,
                        "selection_source": "replay",
                    }
                )
            )

            evictor = SemanticEvictor(str(config_path))
            chunk_map = {
                1: ChunkMeta(
                    chunk_id=1,
                    token_start=0,
                    token_end=16,
                    token_end_real=12,
                    doc_id="doc1",
                    retrieval_score=0.9,
                    recent_attention=0.6,
                    decode_recency=1,
                    chunk_length=12,
                    position_in_ctx=0.1,
                    intra_chunk_diversity=0.2,
                    inter_chunk_diversity=0.3,
                    blocks=[1, 2],
                ),
                2: ChunkMeta(
                    chunk_id=2,
                    token_start=16,
                    token_end=32,
                    token_end_real=28,
                    doc_id="doc2",
                    retrieval_score=0.1,
                    recent_attention=0.0,
                    decode_recency=20,
                    chunk_length=12,
                    position_in_ctx=0.5,
                    intra_chunk_diversity=0.1,
                    inter_chunk_diversity=0.1,
                    blocks=[3, 4],
                ),
            }
            scores = evictor.score_all(chunk_map)
            self.assertGreater(scores[1], scores[2])
            self.assertEqual(evictor.select_candidates(chunk_map, eviction_target=2), [2])


if __name__ == "__main__":
    unittest.main()
