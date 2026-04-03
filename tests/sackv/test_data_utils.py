import json
import tempfile
import unittest
from pathlib import Path

from offline.constants import PROMPT_TEMPLATE_VERSION, SCHEMA_VERSION
from offline.data_utils import (
    deterministic_sample,
    load_musique_dataset,
    prepare_normalized_examples,
)


FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "cacheblend_sample.json"
)


class DataUtilsTest(unittest.TestCase):
    def test_load_musique_dataset_normalizes_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            failures_path = Path(tmpdir) / "failures.jsonl"
            examples, counts = load_musique_dataset(
                path=FIXTURE_PATH,
                failures_path=failures_path,
            )
            failure_text = failures_path.read_text()

            self.assertEqual(counts["loaded"], 3)
            self.assertEqual(counts["invalid"], 1)
            self.assertEqual(counts["empty_contexts"], 0)
            self.assertEqual(len(examples), 2)

            first = examples[0]
            second = examples[1]
            self.assertEqual(first.dataset, "musique_s")
            self.assertEqual(first.source_split, "train")
            self.assertEqual(first.prompt_template_version, PROMPT_TEMPLATE_VERSION)
            self.assertEqual(first.schema_version, SCHEMA_VERSION)
            self.assertEqual(len(first.contexts), 1)
            self.assertEqual(second.contexts[0].doc_id, "Sky")
            self.assertTrue(failure_text.strip())

    def test_deterministic_sample_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            failures_path = Path(tmpdir) / "failures.jsonl"
            examples, _ = load_musique_dataset(
                path=FIXTURE_PATH,
                failures_path=failures_path,
            )

        first = deterministic_sample(examples, sample_size=1, seed=7)
        second = deterministic_sample(examples, sample_size=1, seed=7)

        self.assertEqual(
            [item.example_id for item in first],
            [item.example_id for item in second],
        )

    def test_prepare_normalized_examples_writes_outputs_and_updates_run_config(
        self,
    ) -> None:
        wikimqa_rows = [
            {
                "query": "Where is the Eiffel Tower?",
                "answers": ["Paris"],
                "paragraphs": [
                    {
                        "id": "doc_eiffel",
                        "title": "Eiffel Tower",
                        "content": "The Eiffel Tower is in Paris, France.",
                    }
                ],
                "split": "test",
            },
            {
                "query": "Where is the Eiffel Tower?",
                "answers": ["Paris"],
                "paragraphs": [
                    {
                        "id": "doc_eiffel",
                        "title": "Eiffel Tower",
                        "content": "The Eiffel Tower is in Paris, France.",
                    }
                ],
                "split": "test",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            musique_path = tmp_path / "musique_s.json"
            wikimqa_path = tmp_path / "wikimqa.json"
            output_path = tmp_path / "examples.jsonl"
            failures_path = tmp_path / "failures.jsonl"
            run_config_path = tmp_path / "run_config.json"

            musique_path.write_text(FIXTURE_PATH.read_text())
            wikimqa_path.write_text(json.dumps(wikimqa_rows))
            run_config_path.write_text(
                json.dumps(
                    {
                        "feature_version": "sackv-features/v1",
                        "label_threshold": 0.1,
                        "ema_lambda": 0.9,
                    }
                )
            )

            examples = prepare_normalized_examples(
                musique_path=musique_path,
                wikimqa_path=wikimqa_path,
                sample_size=10,
                seed=13,
                output_path=output_path,
                failures_path=failures_path,
                run_config_path=run_config_path,
            )

            self.assertEqual(len(examples), 3)
            self.assertTrue(output_path.exists())
            self.assertTrue(failures_path.exists())

            output_rows = [
                json.loads(line)
                for line in output_path.read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(output_rows), 3)
            self.assertIn("source_file", output_rows[0])
            self.assertIn("source_split", output_rows[0])

            run_config = json.loads(run_config_path.read_text())
            self.assertEqual(run_config["dataset_names"], ["musique_s", "wikimqa"])
            self.assertEqual(run_config["sample_size"], 3)
            self.assertEqual(run_config["seed"], 13)
            self.assertEqual(
                run_config["prompt_template_version"],
                PROMPT_TEMPLATE_VERSION,
            )


if __name__ == "__main__":
    unittest.main()
