"""Dataset preparation utilities for the SACKV offline pipeline.

This module owns section 1 of the offline pipeline:
1. load local dataset inputs
2. normalize into `OfflineExample`
3. validate / deduplicate / sample deterministically
4. write `offline/output/examples.jsonl`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from offline.constants import (
    DEFAULT_SAMPLE_SIZE,
    EXAMPLES_PATH,
    FAILURES_PATH,
    MUSIQUE_DATA_PATH,
    OFFLINE_DATA_DIR,
    PROMPT_TEMPLATE_VERSION,
    RUN_CONFIG_PATH,
    SCHEMA_VERSION,
    UTILITY_FORMULA_VERSION,
    UNKNOWN_SOURCE_SPLIT,
    WIKIMQA_DATA_PATH,
)
from offline.prompt_template import PROMPT_TEMPLATE_VERSION as STUB_PROMPT_VERSION
from offline.schemas import ContextDoc, OfflineExample

logger = logging.getLogger(__name__)

DATASET_STAGE = "dataset_prep"
KNOWN_SPLITS = ("train", "validation", "test", "dev", "unknown")


def _read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def _normalize_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_answers(raw_example: dict[str, Any]) -> list[str]:
    candidates = (
        raw_example.get("answers"),
        raw_example.get("answer"),
        raw_example.get("gold_answers"),
        raw_example.get("gold_answer"),
    )
    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, list):
            answers = [_normalize_string(item) for item in candidate]
            return [answer for answer in answers if answer]
        answer = _normalize_string(candidate)
        return [answer] if answer else []
    return []


def _extract_context_rows(raw_example: dict[str, Any]) -> list[Any]:
    for key in (
        "contexts",
        "ctxs",
        "paragraphs",
        "passages",
        "retrieved_contexts",
    ):
        value = raw_example.get(key)
        if isinstance(value, list):
            return value
    return []


def _normalize_contexts(
    raw_contexts: Iterable[Any],
    dataset: str,
) -> list[ContextDoc]:
    contexts: list[ContextDoc] = []
    for index, raw_context in enumerate(raw_contexts):
        if not isinstance(raw_context, dict):
            continue

        text = _normalize_string(
            raw_context.get("text")
            or raw_context.get("content")
            or raw_context.get("paragraph")
            or raw_context.get("passage")
            or raw_context.get("body")
        )
        if not text:
            continue

        title = _normalize_string(
            raw_context.get("title")
            or raw_context.get("name")
            or raw_context.get("heading")
        )
        doc_id = _normalize_string(
            raw_context.get("doc_id")
            or raw_context.get("id")
            or raw_context.get("passage_id")
            or title
            or f"{dataset}_ctx_{index}"
        )
        if not doc_id:
            continue

        contexts.append(
            ContextDoc(
                doc_id=doc_id,
                title=title or None,
                text=text,
            )
        )
    return contexts


def _iter_raw_examples(payload: Any) -> Iterable[tuple[str, int, dict[str, Any]]]:
    """Yield `(source_split, row_index, raw_example)` triples from common JSON shapes."""
    if isinstance(payload, list):
        for row_index, raw_example in enumerate(payload):
            if isinstance(raw_example, dict):
                yield UNKNOWN_SOURCE_SPLIT, row_index, raw_example
        return

    if not isinstance(payload, dict):
        raise ValueError("Dataset payload must be a JSON list or object.")

    if any(key in payload for key in ("query", "question", "answers", "answer")):
        yield UNKNOWN_SOURCE_SPLIT, 0, payload
        return

    for container_key in ("data", "examples", "items"):
        container = payload.get(container_key)
        if isinstance(container, list):
            for row_index, raw_example in enumerate(container):
                if isinstance(raw_example, dict):
                    yield UNKNOWN_SOURCE_SPLIT, row_index, raw_example
            return

    split_found = False
    for split_name, raw_examples in payload.items():
        if not isinstance(raw_examples, list):
            continue
        split_found = True
        normalized_split = split_name if split_name in KNOWN_SPLITS else UNKNOWN_SOURCE_SPLIT
        for row_index, raw_example in enumerate(raw_examples):
            if isinstance(raw_example, dict):
                yield normalized_split, row_index, raw_example

    if not split_found:
        raise ValueError("Unsupported dataset JSON structure.")


def _stable_example_id(
    dataset: str,
    query: str,
    answers: list[str],
    contexts: list[ContextDoc],
) -> str:
    payload = {
        "dataset": dataset,
        "query": query,
        "answers": answers,
        "contexts": [asdict(context) for context in contexts],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"{dataset}-{digest[:16]}"


def _append_failure(
    failures_path: Path,
    *,
    dataset: str,
    source_file: str,
    row_index: int,
    reason: str,
    source_split: str = UNKNOWN_SOURCE_SPLIT,
) -> None:
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": SCHEMA_VERSION,
        "stage": DATASET_STAGE,
        "dataset": dataset,
        "source_file": source_file,
        "source_split": source_split,
        "row_index": row_index,
        "reason": reason,
    }
    with failures_path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _normalize_raw_example(
    raw_example: dict[str, Any],
    *,
    dataset: str,
    source_file: Path,
    source_split: str,
) -> OfflineExample:
    query = _normalize_string(raw_example.get("query") or raw_example.get("question"))
    answers = _normalize_answers(raw_example)
    contexts = _normalize_contexts(_extract_context_rows(raw_example), dataset=dataset)

    example_id = _stable_example_id(
        dataset=dataset,
        query=query,
        answers=answers,
        contexts=contexts,
    )
    return OfflineExample(
        example_id=example_id,
        dataset=dataset,
        query=query,
        answers=answers,
        contexts=contexts,
        source_split=_normalize_string(
            raw_example.get("source_split")
            or raw_example.get("split")
            or raw_example.get("dataset_split")
            or raw_example.get("partition")
            or source_split
            or UNKNOWN_SOURCE_SPLIT
        )
        or UNKNOWN_SOURCE_SPLIT,
        source_file=str(source_file),
        prompt_template_version=STUB_PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )


def _validate_example(example: OfflineExample) -> str | None:
    if not example.query:
        return "empty_query"
    if not example.answers:
        return "missing_answers"
    if not example.contexts:
        return "missing_contexts"
    for context in example.contexts:
        if not context.doc_id:
            return "missing_context_doc_id"
        if not context.text:
            return "missing_context_text"
    return None


def _load_dataset(
    path: Path,
    *,
    dataset: str,
    failures_path: Path,
) -> tuple[list[OfflineExample], dict[str, int]]:
    payload = _read_json(path)

    normalized_examples: list[OfflineExample] = []
    counts = {
        "loaded": 0,
        "invalid": 0,
        "empty_contexts": 0,
    }

    for source_split, row_index, raw_example in _iter_raw_examples(payload):
        counts["loaded"] += 1
        example = _normalize_raw_example(
            raw_example,
            dataset=dataset,
            source_file=path,
            source_split=source_split,
        )
        if not example.contexts:
            counts["empty_contexts"] += 1
            _append_failure(
                failures_path,
                dataset=dataset,
                source_file=str(path),
                row_index=row_index,
                reason="zero_valid_contexts",
                source_split=example.source_split,
            )
            continue

        validation_error = _validate_example(example)
        if validation_error is not None:
            counts["invalid"] += 1
            _append_failure(
                failures_path,
                dataset=dataset,
                source_file=str(path),
                row_index=row_index,
                reason=validation_error,
                source_split=example.source_split,
            )
            continue

        normalized_examples.append(example)

    return normalized_examples, counts


def load_musique_dataset(
    path: Path = MUSIQUE_DATA_PATH,
    *,
    failures_path: Path = FAILURES_PATH,
) -> tuple[list[OfflineExample], dict[str, int]]:
    """Canonical loader for `musique_s.json`."""
    return _load_dataset(path, dataset="musique_s", failures_path=failures_path)


def load_wikimqa_dataset(
    path: Path = WIKIMQA_DATA_PATH,
    *,
    failures_path: Path = FAILURES_PATH,
) -> tuple[list[OfflineExample], dict[str, int]]:
    """Canonical loader for `wikimqa.json`."""
    return _load_dataset(path, dataset="wikimqa", failures_path=failures_path)


def deduplicate_examples(examples: Iterable[OfflineExample]) -> tuple[list[OfflineExample], int]:
    """Deduplicate normalized examples by canonical `example_id`."""
    deduped: dict[str, OfflineExample] = {}
    duplicates = 0
    for example in sorted(examples, key=lambda item: (item.dataset, item.example_id)):
        if example.example_id in deduped:
            duplicates += 1
            continue
        deduped[example.example_id] = example
    return list(deduped.values()), duplicates


def deterministic_sample(
    examples: list[OfflineExample],
    *,
    sample_size: int,
    seed: int,
) -> list[OfflineExample]:
    """Sample deterministically from a sorted pool, then restore stable ordering."""
    ordered = sorted(examples, key=lambda item: (item.dataset, item.example_id))
    if sample_size >= len(ordered):
        return ordered

    rng = random.Random(seed)
    sampled = rng.sample(ordered, sample_size)
    return sorted(sampled, key=lambda item: (item.dataset, item.example_id))


def write_examples_jsonl(
    examples: Iterable[OfflineExample],
    output_path: Path = EXAMPLES_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), sort_keys=True) + "\n")


def update_run_config(
    *,
    run_config_path: Path,
    dataset_names: list[str],
    sample_size: int,
    seed: int,
) -> None:
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if run_config_path.exists():
        config = json.loads(run_config_path.read_text())

    config.update(
        {
            "schema_version": SCHEMA_VERSION,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "utility_formula_version": UTILITY_FORMULA_VERSION,
            "dataset_names": dataset_names,
            "sample_size": sample_size,
            "seed": seed,
        }
    )
    run_config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def prepare_normalized_examples(
    *,
    musique_path: Path = MUSIQUE_DATA_PATH,
    wikimqa_path: Path = WIKIMQA_DATA_PATH,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = 0,
    output_path: Path = EXAMPLES_PATH,
    failures_path: Path = FAILURES_PATH,
    run_config_path: Path = RUN_CONFIG_PATH,
) -> list[OfflineExample]:
    """Load, normalize, deduplicate, sample, and write offline examples."""
    available_datasets: list[tuple[str, Path, Any]] = []
    if musique_path.exists():
        available_datasets.append(("musique_s", musique_path, load_musique_dataset))
    if wikimqa_path.exists():
        available_datasets.append(("wikimqa", wikimqa_path, load_wikimqa_dataset))

    if not available_datasets:
        raise FileNotFoundError(
            "No dataset inputs found. Expected at least one of "
            f"{musique_path} or {wikimqa_path}."
        )

    combined_examples: list[OfflineExample] = []
    dataset_counts: dict[str, dict[str, int]] = {}

    for dataset_name, path, loader in available_datasets:
        examples, counts = loader(path=path, failures_path=failures_path)
        combined_examples.extend(examples)
        dataset_counts[dataset_name] = counts
        logger.info("Loaded %s raw examples from %s", counts["loaded"], path)
        logger.info(
            "%s dropped %s invalid rows and %s empty-context rows",
            dataset_name,
            counts["invalid"],
            counts["empty_contexts"],
        )

    deduped_examples, duplicate_count = deduplicate_examples(combined_examples)
    sampled_examples = deterministic_sample(
        deduped_examples,
        sample_size=sample_size,
        seed=seed,
    )
    sampled_counts = Counter(example.dataset for example in sampled_examples)

    write_examples_jsonl(sampled_examples, output_path=output_path)
    update_run_config(
        run_config_path=run_config_path,
        dataset_names=[dataset_name for dataset_name, _, _ in available_datasets],
        sample_size=min(sample_size, len(deduped_examples)),
        seed=seed,
    )

    logger.info("Total examples after deduplication: %s", len(deduped_examples))
    logger.info("Total duplicates removed before sampling: %s", duplicate_count)
    logger.info("Final sampled count overall: %s", len(sampled_examples))
    for dataset_name in sorted(sampled_counts):
        logger.info(
            "Final sampled count for %s: %s",
            dataset_name,
            sampled_counts[dataset_name],
        )

    return sampled_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare normalized offline examples for the SACKV pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=OFFLINE_DATA_DIR,
        help="Directory containing musique_s.json and wikimqa.json.",
    )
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
        help="Sample size across the combined deduplicated pool.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for combined-pool sampling.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=EXAMPLES_PATH,
        help="JSONL artifact path for normalized examples.",
    )
    parser.add_argument(
        "--failures-path",
        type=Path,
        default=FAILURES_PATH,
        help="Shared JSONL failure log path.",
    )
    parser.add_argument(
        "--run-config-path",
        type=Path,
        default=RUN_CONFIG_PATH,
        help="Run-config metadata path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    musique_path = args.musique_path or (args.data_dir / MUSIQUE_DATA_PATH.name)
    wikimqa_path = args.wikimqa_path or (args.data_dir / WIKIMQA_DATA_PATH.name)

    prepare_normalized_examples(
        musique_path=musique_path,
        wikimqa_path=wikimqa_path,
        sample_size=args.sample_size,
        seed=args.seed,
        output_path=args.output_path,
        failures_path=args.failures_path,
        run_config_path=args.run_config_path,
    )


if __name__ == "__main__":
    main()
