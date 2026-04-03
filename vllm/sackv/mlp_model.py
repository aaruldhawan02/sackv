"""SACKV MLP model definition — owned by P3, used by P4.

Architecture (fully specified in design doc):
    Input(7) → Linear(7→64) → ReLU → Linear(64→64) → ReLU
             → Linear(64→32) → ReLU → Linear(32→1) → Sigmoid

Output: P(needed=1) — probability a chunk is needed for correct generation.
Used as the utility score for ranking: higher = more important to keep.

Shared between:
    offline/train_evictor.py  (P3 trains and saves evictor.pt)
    vllm/sackv/evictor.py     (P4 loads evictor.pt at server startup)

P3: train this model, then save with:
    torch.save(model.state_dict(), "evictor.pt")

P4: do not modify — coordinate with P3 before changing the architecture,
    since any change invalidates the trained weights.

Input feature vector (7 features, all normalized to [0, 1]):
    [0] retrieval_score        cosine_sim(embed(chunk), embed(query))
    [1] recent_attention       EMA of per-chunk mean attention (lambda=0.9)
    [2] decode_recency_norm    min(decode_recency / 512, 1.0)
    [3] chunk_length_norm      chunk_length / 512
    [4] position_in_ctx        token_start / total_context_tokens
    [5] intra_chunk_diversity  mean pairwise cosine distance between sentences
    [6] inter_chunk_diversity  1 - max cosine similarity to any other chunk
"""

import torch
import torch.nn as nn


class SACKVMlpModel(nn.Module):
    """3-hidden-layer MLP for chunk utility scoring."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: float tensor of shape (batch_size, 7) or (7,)
        Returns:
            float tensor of shape (batch_size, 1) or (1,) with P(needed=1)
        """
        return self.net(x)
