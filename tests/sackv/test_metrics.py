import unittest

from offline.metrics import exact_match, normalize_qa_text, qa_f1_score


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


class ExactMatchTest(unittest.TestCase):
    def test_exact_match_hit(self):
        assert exact_match("scientist A", ["scientist A", "A"]) == 1.0

    def test_exact_match_miss(self):
        assert exact_match("scientist B", ["scientist A"]) == 0.0

    def test_exact_match_normalizes(self):
        assert exact_match("The Scientist A", ["scientist a"]) == 1.0

    def test_exact_match_empty_references(self):
        assert exact_match("anything", []) == 0.0

    def test_exact_match_empty_prediction(self):
        assert exact_match("", ["scientist A"]) == 0.0


if __name__ == "__main__":
    unittest.main()
