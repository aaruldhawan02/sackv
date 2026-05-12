"""Re-score eval_results.jsonl with substring_match metric.

substring_match = 1 if any normalized reference answer appears as a substring
of the normalized generated text. More appropriate than exact_match for
instruction-tuned models that wrap answers in full sentences.

Usage:
    python -m offline.analysis.rescore_eval
    python -m offline.analysis.rescore_eval --results offline/output/eval_results.jsonl --examples offline/output/examples.jsonl --out offline/output/eval_results_rescored.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().strip())


def substring_match(generated: str, references: list[str]) -> float:
    if not references or not generated:
        return 0.0
    gen_norm = normalize(generated)
    return float(any(normalize(ref) in gen_norm for ref in references if ref.strip()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="offline/output/eval_results.jsonl")
    parser.add_argument("--examples", default="offline/output/examples.jsonl")
    parser.add_argument("--out", default="offline/output/eval_results_rescored.jsonl")
    args = parser.parse_args()

    examples_path = Path(args.examples)
    results_path = Path(args.results)
    out_path = Path(args.out)

    answer_map: dict[str, list[str]] = {}
    for line in examples_path.read_text().splitlines():
        if line.strip():
            ex = json.loads(line)
            answer_map[ex["example_id"]] = ex["answers"]

    rows = []
    for line in results_path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))

    rescored = 0
    for row in rows:
        answers = answer_map.get(row["example_id"], [])
        row["substring_match"] = substring_match(row.get("generated_text", ""), answers)
        rescored += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    print(f"Rescored {rescored} rows -> {out_path}")

    baseline = [r for r in rows if r["policy"] == "no_eviction" and r["budget_fraction"] == 0.0 and r["feature_subset"] == "all_7"]
    if baseline:
        sm = sum(r["substring_match"] for r in baseline) / len(baseline)
        print(f"Baseline substring_match (no_eviction, budget=0): {sm:.3f}")

    print("\n=== Substring Match by Policy (budget=30%, feature_subset=all_7) ===")
    for policy in ["no_eviction", "sackv", "logreg", "recency_only", "random"]:
        subset = [r for r in rows if r["policy"] == policy and r["budget_fraction"] == 0.3 and r["feature_subset"] == "all_7"]
        if subset:
            sm = sum(r["substring_match"] for r in subset) / len(subset)
            print(f"  {policy:15s}: {sm:.3f}")


if __name__ == "__main__":
    main()
