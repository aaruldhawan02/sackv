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
