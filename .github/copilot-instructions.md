# Copilot Instructions for This Repository

This repository is a fork of `vllm-project/vllm` with local SACKV work layered on top. Treat it as a full vLLM codebase first, and a focused semantic KV-eviction project second.

## Big Picture

- Core library code lives under `vllm/`.
- Low-level kernels and native code live under `csrc/`; avoid touching them for Python-only SACKV work.
- Tests live under `tests/`, with local SACKV coverage in `tests/sackv/`.
- User and contributor docs live under `docs/`.
- Local SACKV code lives under `vllm/sackv/` and integrates into vLLM's v1 KV cache path under `vllm/v1/core/`.

## SACKV Architecture

The SACKV feature spans a small number of files and depends on strict data flow:

1. `vllm/sackv/chunker.py`
   Called once per request at ingestion time on the RAG context only. It returns a `ChunkMap`.
2. `vllm/v1/core/kv_cache_utils.py`
   Defines `ChunkMeta` and `ChunkMap`, which are the shared request-level state passed between components.
3. `vllm/v1/core/kv_cache_manager.py`
   Adds `sackv_tag_blocks()` and `sackv_maybe_evict()` to connect chunk metadata to actual KV blocks and perform eviction.
4. `vllm/sackv/evictor.py`
   Loads the frozen MLP and scores chunks for eviction.
5. `vllm/sackv/mlp_model.py`
   Defines the MLP architecture shared between offline training and online inference. Do not change this casually; trained weights depend on it.

## SACKV Invariants

- `ChunkMeta.token_end` is block-aligned. `token_end_real` is the true chunk end.
- `ChunkMeta.recent_attention` and `ChunkMeta.decode_recency` are mutable runtime fields updated during decode.
- `ChunkMeta.blocks` starts empty and is filled after prefill by `sackv_tag_blocks()`.
- `KVCacheBlock.chunk_id is None` means protected blocks such as system prompt or query blocks. These must not become eviction candidates.
- The chunker receives context-only tokens. Callers are expected to strip system prompt and query tokens before chunking.
- `sackv_tag_blocks()` must receive only the RAG-context KV blocks, in order.
- `sackv_maybe_evict()` must run after attention aggregation updates chunk attention/recency for the current decode step.
- Eviction is chunk-atomic. Never partially evict a chunk.
- `sackv_maybe_evict()` mutates the `ChunkMap` in place by deleting evicted chunk IDs. Code that reads the map on later steps must tolerate missing chunks naturally.

## Important Paths

- `vllm/sackv/chunker.py`: semantic chunking strategies (`paragraph`, `retrieval`, `fixed`)
- `vllm/sackv/evictor.py`: feature extraction and chunk ranking
- `vllm/sackv/mlp_model.py`: frozen scoring model definition
- `vllm/v1/core/kv_cache_utils.py`: `ChunkMeta`, `ChunkMap`, `KVCacheBlock.chunk_id`
- `vllm/v1/core/kv_cache_manager.py`: block tagging and eviction entry points
- `tests/sackv/test_chunker.py`: chunker invariants and strategy behavior
- `tests/sackv/test_data_structures.py`: metadata structure expectations
- `tests/sackv/test_evictor.py`: evictor and KV cache manager SACKV behavior
- `offline/smoke_chunker.py`: manual smoke test against real dataset input

## Developer Workflow

Use `uv` for Python environment management.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements/lint.txt
pre-commit install
```

For Python-only changes, prefer the precompiled install:

```bash
VLLM_USE_PRECOMPILED=1 uv pip install -e .
```

If you touch native code under `csrc/`, use:

```bash
uv pip install -e .
```

## Testing

- Read test dependency versions from `requirements/test.txt`.
- For minimal local test setup, the repo guidance is:

```bash
uv pip install pytest pytest-asyncio tblib
```

- For SACKV work, start with:

```bash
pytest tests/sackv/ -v
```

- Run targeted files while iterating:

```bash
pytest tests/sackv/test_chunker.py -v
pytest tests/sackv/test_data_structures.py -v
pytest tests/sackv/test_evictor.py -v
```

- SACKV unit tests are designed to run without a GPU; MiniLM, tokenizers, and torch-heavy paths are mocked where appropriate.
- For linting, use:

```bash
pre-commit run
pre-commit run --all-files
pre-commit run ruff-check --all-files
pre-commit run mypy-3.10 --all-files --hook-stage manual
```

## Project-Specific Conventions

- Prefer targeted changes in the SACKV integration points instead of broad edits across vLLM internals.
- Preserve upstream style and structure; this is a fork, not a greenfield project.
- Keep block size assumptions consistent with vLLM defaults unless you are intentionally changing that contract.
- When modifying chunk logic, preserve contiguity, block alignment, and the distinction between `token_end` and `token_end_real`.
- When modifying eviction logic, maintain the decode-step ordering contract and the protected meaning of `chunk_id=None`.
- If you change behavior in `vllm/sackv/` or the SACKV hooks in `vllm/v1/core/`, update or add tests in `tests/sackv/`.

## Upstream Contribution Rules

Before proposing an upstream PR to `vllm-project/vllm`, follow the checks documented in `AGENTS.md`:

```bash
gh issue view <issue_number> --repo vllm-project/vllm --comments
gh pr list --repo vllm-project/vllm --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm --state open --search "<short area keywords>"
```

- Do not proceed with duplicate or trivial busywork PRs.
- A human submitter must understand and review every changed line.
- AI-assisted PR descriptions must state why the work is not duplicative, which tests were run, and that AI assistance was used.
- If you create a commit, include attribution trailers such as `Co-authored-by:` as required by `AGENTS.md`.
