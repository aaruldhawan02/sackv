import unittest

from offline.metrics import normalize_qa_text, qa_f1_score


class MetricsTest(unittest.TestCase):
    def test_normalize_qa_text_removes_articles_punctuation_and_case(self) -> None:
        normalized = normalize_qa_text("The, Quick! Brown Fox")

        self.assertEqual(normalized, "quick brown fox")

    def test_qa_f1_score_uses_best_reference(self) -> None:
        score = qa_f1_score(
            "William Shakespeare",
            ["Christopher Marlowe", "William Shakespeare"],
        )

        self.assertAlmostEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
