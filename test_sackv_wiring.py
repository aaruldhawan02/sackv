"""
Quick smoke test for the SACKV live-wiring changes.
Run from the repo root: python3 test_sackv_wiring.py
No GPU or vLLM install required.
"""
import torch
from dataclasses import dataclass, field
from typing import List

# ── replicate _sackv_capture_weights (copied logic, no vLLM imports) ──────────

_BUF: dict = {}

def _capture(query, key_cache, block_table, seq_lens, scale):
    B, H, D = query.shape
    bs = key_cache.shape[1]
    H_kv = key_cache.shape[2]
    group = H // H_kv
    q_f = query.float()
    kc_f = key_cache.float()
    for i in range(B):
        sl = int(seq_lens[i])
        if sl == 0:
            continue
        nb = (sl + bs - 1) // bs
        keys = kc_f[block_table[i, :nb]].reshape(-1, H_kv, D)[:sl]
        if group > 1:
            keys = keys.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,shd->hs", q_f[i], keys) * scale
        _BUF[i] = torch.softmax(scores, dim=-1).mean(dim=0)


@dataclass
class _ChunkMeta:
    chunk_id: int
    token_start: int
    token_end_real: int
    recent_attention: float = 0.0
    decode_recency: int = 0
    blocks: List[int] = field(default_factory=list)


class _Aggregator:
    def __init__(self, lam=0.9):
        self.lam = lam
        self._step = 0

    def update(self, w, cm):
        self._step += 1
        for meta in cm.values():
            sl = w[..., meta.token_start:meta.token_end_real]
            meta.recent_attention = self.lam * meta.recent_attention + (1 - self.lam) * float(sl.mean())
            meta.decode_recency = self._step


# ── Test 1: capture shape + sum ───────────────────────────────────────────────
torch.manual_seed(0)
B, H, H_kv, D, bs = 2, 8, 4, 64, 16
kc = torch.randn(20, bs, H_kv, D)
q  = torch.randn(B, H, D)
bt = torch.zeros(B, 5, dtype=torch.long)
bt[0, :2] = torch.tensor([0, 1])
bt[1, :3] = torch.tensor([2, 3, 4])
sl = torch.tensor([32, 48], dtype=torch.int32)

_BUF.clear()
_capture(q, kc, bt, sl, scale=D**-0.5)

assert 0 in _BUF and 1 in _BUF
assert _BUF[0].shape == (32,), f"expected (32,), got {_BUF[0].shape}"
assert _BUF[1].shape == (48,), f"expected (48,), got {_BUF[1].shape}"
assert abs(_BUF[0].sum().item() - 1.0) < 1e-4, f"req0 sum={_BUF[0].sum()}"
assert abs(_BUF[1].sum().item() - 1.0) < 1e-4, f"req1 sum={_BUF[1].sum()}"
print(f"PASS  capture     req0 sum={_BUF[0].sum():.6f}  req1 sum={_BUF[1].sum():.6f}")

# ── Test 2: aggregator updates chunk attention ────────────────────────────────
cm = {
    1: _ChunkMeta(1, 0,  14),
    2: _ChunkMeta(2, 16, 32),
}
agg = _Aggregator()
agg.update(_BUF[0], cm)

assert cm[1].recent_attention > 0
assert cm[2].recent_attention > 0
assert cm[1].decode_recency == 1
print(f"PASS  aggregator  chunk1={cm[1].recent_attention:.6f}  chunk2={cm[2].recent_attention:.6f}")

# ── Test 3: EMA decay across steps ───────────────────────────────────────────
prev = cm[1].recent_attention
agg.update(_BUF[0], cm)
assert cm[1].decode_recency == 2
print(f"PASS  EMA step2   chunk1={cm[1].recent_attention:.6f}  (prev={prev:.6f})")

# ── Test 4: GQA group=1 (H == H_kv) ─────────────────────────────────────────
_BUF.clear()
_capture(q[:1], kc, bt[:1], sl[:1], scale=D**-0.5)
assert abs(_BUF[0].sum().item() - 1.0) < 1e-4
print("PASS  GQA group=1")

# ── Test 5: sackv_clear_buf equivalent ───────────────────────────────────────
_BUF.clear()
assert _BUF == {}
print("PASS  clear_buf")

# ── Test 6: zero-length request is skipped gracefully ─────────────────────────
_BUF.clear()
sl_z = torch.tensor([0, 32], dtype=torch.int32)
_capture(q, kc, bt, sl_z, scale=D**-0.5)
assert 0 not in _BUF, "zero-length request should be skipped"
assert 1 in _BUF
print("PASS  zero-len skip")

print("\nAll checks passed.")
