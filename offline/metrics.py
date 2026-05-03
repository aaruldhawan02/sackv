"""Shared scoring utilities for the SACKV offline pipeline."""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_qa_text(text: str) -> str:
    """Normalize free-form QA text using a SQuAD-style rule set."""
    lowered = text.lower()
    no_punctuation = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = _ARTICLES_RE.sub(" ", no_punctuation)
    return " ".join(no_articles.split())


def exact_match(prediction: str, references: list[str]) -> float:
    """Return 1.0 if the normalized prediction matches any normalized reference."""
    if not references or not prediction:
        return 0.0
    normalized_prediction = normalize_qa_text(prediction)
    return float(any(normalize_qa_text(ref) == normalized_prediction for ref in references))


def qa_f1_score(prediction: str, references: list[str]) -> float:
    """Return the max token-level F1 against all provided references."""
    normalized_prediction = normalize_qa_text(prediction)
    if not references:
        return 0.0

    prediction_tokens = normalized_prediction.split()
    if not prediction_tokens:
        return 0.0

    best_score = 0.0
    for reference in references:
        reference_tokens = normalize_qa_text(reference).split()
        if not reference_tokens:
            continue
        overlap = Counter(prediction_tokens) & Counter(reference_tokens)
        overlap_count = sum(overlap.values())
        if overlap_count == 0:
            score = 0.0
        else:
            precision = overlap_count / len(prediction_tokens)
            recall = overlap_count / len(reference_tokens)
            score = 2.0 * precision * recall / (precision + recall)
        best_score = max(best_score, score)
    return best_score


def quality_proxy_from_trace_weights(
    *,
    retained_weights: list[float],
    total_weights: list[float],
) -> float:
    """Return the retained importance mass ratio for one replay decision."""
    total = sum(total_weights)
    if total <= 0.0:
        return 1.0
    return max(0.0, min(1.0, sum(retained_weights) / total))


def replay_tradeoff_score(
    *,
    quality_proxy_score: float,
    estimated_memory_saved: float,
    budget_threshold: float,
    memory_lambda: float = 0.1,
) -> float:
    """Balance retained quality proxy against memory saved under a target budget."""
    target_saved = max(0.0, 1.0 - float(budget_threshold))
    under_target_penalty = max(0.0, target_saved - estimated_memory_saved)
    overshoot_penalty = max(0.0, estimated_memory_saved - target_saved)
    return (
        float(quality_proxy_score)
        + memory_lambda * float(estimated_memory_saved)
        - 0.5 * under_target_penalty
        - 0.1 * overshoot_penalty
    )
