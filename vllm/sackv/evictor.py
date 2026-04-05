"""SACKV SemanticEvictor — loads a utility config and scores chunks for eviction.

Loaded once at vLLM server startup via --sackv-evictor-path.
The required artifact is `utility_config.json` produced by the offline
replay/select pipeline.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

from vllm.sackv.features import (
    FEATURE_NAMES,
    compute_utility_score,
)
from vllm.v1.core.kv_cache_utils import ChunkMap, ChunkMeta

logger = logging.getLogger(__name__)


@dataclass
class _RuntimeUtilityConfig:
    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    theta: float
    budget_threshold: float
    strategy: str
    feature_order: list[str]
    feature_version: str
    schema_version: str
    prompt_template_version: str
    attention_reduction_rule: str
    attention_epsilon: float
    max_new_tokens: int
    selection_source: str


class SemanticEvictor:
    """Scores active chunks by utility and returns the lowest-utility chunks first."""

    def __init__(self, evictor_path: str) -> None:
        if not os.path.isfile(evictor_path):
            raise FileNotFoundError(
                f"SACKV evictor artifact not found: {evictor_path!r}. "
                "Run the offline replay/select pipeline to produce utility_config.json."
            )
        if not evictor_path.endswith(".json"):
            raise ValueError(
                "SACKV evictor artifact must be a utility_config.json file produced "
                "by the offline replay/select pipeline."
            )
        self._utility_config = self._load_utility_config(evictor_path)
        logger.info(
            "Loaded SACKV utility config: strategy=%s budget_threshold=%.3f selection=%s",
            self._utility_config.strategy,
            self._utility_config.budget_threshold,
            self._utility_config.selection_source,
        )

    def _load_utility_config(self, evictor_path: str) -> _RuntimeUtilityConfig:
        with open(evictor_path) as f:
            payload = json.load(f)
        required_keys = {
            "alpha",
            "beta",
            "gamma",
            "delta",
            "eta",
            "theta",
            "budget_threshold",
            "strategy",
            "feature_order",
            "feature_version",
            "schema_version",
            "prompt_template_version",
            "attention_reduction_rule",
            "attention_epsilon",
            "max_new_tokens",
            "selection_source",
        }
        missing = sorted(required_keys - set(payload))
        if missing:
            raise ValueError(
                f"SACKV utility config is missing required keys: {missing}."
            )
        if list(payload["feature_order"]) != list(FEATURE_NAMES):
            raise ValueError(
                "SACKV utility config feature_order does not match the shared runtime feature contract."
            )
        return _RuntimeUtilityConfig(
            alpha=float(payload["alpha"]),
            beta=float(payload["beta"]),
            gamma=float(payload["gamma"]),
            delta=float(payload["delta"]),
            eta=float(payload["eta"]),
            theta=float(payload["theta"]),
            budget_threshold=float(payload["budget_threshold"]),
            strategy=str(payload["strategy"]),
            feature_order=list(payload["feature_order"]),
            feature_version=str(payload["feature_version"]),
            schema_version=str(payload["schema_version"]),
            prompt_template_version=str(payload["prompt_template_version"]),
            attention_reduction_rule=str(payload["attention_reduction_rule"]),
            attention_epsilon=float(payload["attention_epsilon"]),
            max_new_tokens=int(payload["max_new_tokens"]),
            selection_source=str(payload["selection_source"]),
        )

    def score_all(self, chunk_map: ChunkMap) -> dict[int, float]:
        if not chunk_map:
            return {}

        return {
            chunk_id: float(compute_utility_score(meta, self._utility_config))
            for chunk_id, meta in chunk_map.items()
        }

    def select_candidates(
        self,
        chunk_map: ChunkMap,
        eviction_target: int,
    ) -> list[int]:
        if not chunk_map or eviction_target <= 0:
            return []

        scores = self.score_all(chunk_map)
        ranked = sorted(scores, key=lambda chunk_id: scores[chunk_id])
        to_evict: list[int] = []
        freed = 0
        for chunk_id in ranked:
            if freed >= eviction_target:
                break
            to_evict.append(chunk_id)
            freed += len(chunk_map[chunk_id].blocks)

        logger.debug(
            "SACKV eviction scores=%s selected=%s target_blocks=%d",
            scores,
            to_evict,
            eviction_target,
        )
        return to_evict
