import unittest

from vllm.sackv.features import FEATURE_NAMES, build_feature_vector


class _OfflineFeatureSource:
    def __init__(self, raw_features: dict[str, float]) -> None:
        self.retrieval_score = float(raw_features["retrieval_score"])
        self.recent_attention = float(raw_features["recent_attention"])
        self.decode_recency = int(raw_features["decode_recency"])
        self.chunk_length = int(raw_features["chunk_length"])
        self.position_in_ctx = float(raw_features["position_in_ctx"])
        self.intra_chunk_diversity = float(raw_features.get("intra_chunk_diversity", 0.0))
        self.inter_chunk_diversity = float(raw_features.get("inter_chunk_diversity", 0.0))


class _RuntimeFeatureSource:
    def __init__(self) -> None:
        self.retrieval_score = 0.8
        self.recent_attention = 0.25
        self.decode_recency = 32
        self.chunk_length = 64
        self.position_in_ctx = 0.5
        self.intra_chunk_diversity = 0.3
        self.inter_chunk_diversity = 0.6


class FeatureUtilsTest(unittest.TestCase):
    def test_offline_and_runtime_feature_vectors_match_exactly(self) -> None:
        runtime_source = _RuntimeFeatureSource()
        raw_features = {
            "retrieval_score": runtime_source.retrieval_score,
            "recent_attention": runtime_source.recent_attention,
            "decode_recency": float(runtime_source.decode_recency),
            "chunk_length": float(runtime_source.chunk_length),
            "position_in_ctx": runtime_source.position_in_ctx,
            "intra_chunk_diversity": runtime_source.intra_chunk_diversity,
            "inter_chunk_diversity": runtime_source.inter_chunk_diversity,
        }

        runtime_vector = build_feature_vector(runtime_source)
        offline_vector = build_feature_vector(_OfflineFeatureSource(raw_features))

        self.assertEqual(list(FEATURE_NAMES), [
            "retrieval_score",
            "recent_attention",
            "decode_recency_norm",
            "chunk_length_norm",
            "position_in_ctx",
            "intra_chunk_diversity",
            "inter_chunk_diversity",
        ])
        self.assertEqual(runtime_vector, offline_vector)


if __name__ == "__main__":
    unittest.main()
