## Proposed Technique (How do you intend to solve it?, What are the key components)
1. Draft an initial hypothesis from your narrowed question  
	1. Review literature to refine wording and scope
	2. Compare results to criteria; if inconclusive, refine and repeat
2. One paragraph on the Approach Overview
	1. Describe different components and stages of your technique using text/figure/example/flowchart/etc.
3. One paragraph on the Approach Details
	1. Describe the details of each component in this subsection
### Hypothesis (If X, then Y)
- **If** KV-cache eviction is performed at the level of semantically coherent retrieved chunks rather than opaque token blocks, **then** output quality under tight KV budgets will degrade less severely in long-context RAG workloads.
- This is because relevance in RAG is often concentrated at the paragraph, passage, or document level rather than uniformly distributed across individual tokens.
- By combining **retrieval-time relevance** with **decode-time utility signals** such as recent attention and recency of use, a lightweight learned chunk-utility model can identify which cached context is still important and evict low-value chunks more safely than token-level or recency-only policies.
### Approach Overview
- We propose a **semantic-aware chunk-level KV eviction framework** for long-context RAG inference. The method begins by segmenting retrieved context into semantic chunks, such as passages, paragraphs, or fixed-size windows, and aligning those chunks with token spans in the final prompt so that the KV blocks generated during prefill can be associated with their parent chunk. During decoding, the system continues normal autoregressive generation, but it additionally aggregates token-level attention into chunk-level usage signals that estimate how useful each chunk remains over time. When the KV budget exceeds a threshold, the system computes a **lightweight parameterized utility score** for each active chunk using features such as retrieval score, recent attention, decode recency, and chunk length, and evicts the lowest-utility chunks in complete semantic units rather than fragmenting them at the token level. This design aims to preserve semantically coherent evidence while reducing KV-cache footprint and long-context memory pressure.
#### Dataflow
- Data Flow = retrieved documents → semantic chunks → chunk metadata → tokenized prompt → KV blocks tagged by chunk → decode-time attention traces → per-chunk feature vectors → parameterized utility scores → eviction decisions
#### Pipeline
1. **Offline trace collection and parameter tuning pipeline**
    - Construct evaluation examples from long-context RAG workloads.
    - Chunk retrieved documents into semantic units.
    - Run full-cache inference with no semantic eviction.
    - Record decode-time chunk-level attention behavior and usage signals.
    - Use trace-based replay and small-scale validation to tune the coefficients of a parameterized chunk-utility formula.
    - Select the coefficient setting that gives the best quality–memory tradeoff.
2. **Online chunk-aware inference pipeline**
    - Retrieve documents for a user query.
    - Chunk the retrieved context and attach chunk metadata to the request.
    - Run prefill normally while associating KV blocks with their chunk ids.
    - During decode, aggregate attention over the cached context into chunk-level usage signals.
    - When the KV budget crosses a threshold, compute a parameterized utility score for each active chunk.
    - Evict the lowest-utility chunks in complete semantic units and continue decoding.
3. **Evaluation pipeline**
    - Compare chunk-level eviction against no eviction and token/block-level baselines.
    - Measure answer quality, hallucination/factual degradation, KV memory usage, and latency/throughput under varying budget constraints.
    - Run ablations over chunking strategy, utility-score coefficients, and budget threshold.
### Approach Details
- The proposed technique has four main components. The first is a **Semantic Chunker**, which operates on the retrieved context before prefill and segments it into semantically meaningful units, such as retrieval-aligned passages, paragraphs, or fixed-size windows. The second is a **Chunk-Aware KV Mapping Layer**, which preserves the alignment between chunk spans, token spans, and the KV blocks produced during prefill so that later eviction decisions can act on complete semantic units. The third is a **Decode-Time Observation and Feature Aggregation Layer**, which monitors generation and converts token-level attention into chunk-level utility signals such as recent attention, recency of use, chunk size, and retrieval relevance. The fourth is a **Semantic Evictor**, which uses a parameterized utility formula rather than a learned online predictor. Together, these components replace purely token-level or recency-only cache management with a chunk-level decision process that better matches the document structure of RAG.
- Instead of training a neural model to predict chunk usefulness at runtime, we define a lightweight utility function over normalized chunk features. The current feature contract is:
    1. `retrieval_score`
    2. `recent_attention`
    3. `decode_recency_norm`
    4. `chunk_length_norm`
    5. `position_in_ctx`
    6. `intra_chunk_diversity`
    7. `inter_chunk_diversity`
- A representative utility formulation is: $$U(c)=\alpha\cdot R(c)+\beta\cdot A(c)+\gamma\cdot(1-D(c))-\delta\cdot L(c)+\eta\cdot I_\mathrm{intra}(c)+\theta\cdot I_\mathrm{inter}(c)$$
	- $R(c)$ is the chunk’s retrieval relevance score,  
	- $A(c)$ is its recent decode-time attention,  
	- $D(c)$ is normalized decode recency or staleness,  
	- $L(c)$ is normalized chunk length or memory cost,  
	- $I_{\text{intra}}(c)$ is **intra-chunk diversity**, which captures how internally varied or information-rich the chunk appears,  
	- $I_{\text{inter}}(c)$ is **inter-chunk diversity**, which captures how distinct the chunk is relative to other active chunks in the context,  
	- and $\alpha,\beta,\gamma,\delta,\eta,\theta$ are coefficients tuned offline.
- The addition of the two diversity features is motivated by the idea that chunk utility should not depend only on relevance and recent usage, but also on **information redundancy and coverage**. A chunk with high intra-chunk diversity may contain multiple distinct pieces of useful evidence and therefore be more valuable to preserve than a highly repetitive chunk. Similarly, a chunk with high inter-chunk diversity may provide information that is less redundant with the rest of the retrieved context, making it riskier to evict even if its recent attention is modest. These two features are inspired by diversity-aware ideas explored in prior work, and they allow the eviction policy to move beyond a purely recency- or attention-driven view of utility.
- The offline stage therefore focuses on **trace collection and coefficient selection** rather than supervised label generation. First, the system runs full-cache inference on a set of RAG examples and records chunk-level traces, including attention-based usage patterns over decode steps. It then computes the full 7-feature representation for each chunk, combining retrieval-time signals, decode-time usage signals, and diversity-based structural signals. Next, these traces are used in a replay-style offline analysis to test different coefficient settings and budget thresholds. The most promising settings are then evaluated on a smaller validation set using real eviction runs. This allows the project to keep the online policy lightweight and interpretable while still grounding the scoring rule in empirical behavior.
#### Design Tradeoffs
#### Dataflow Example
- **Example description + inputs**
- Query: _“Which scientist proposed theory X, and in what year was it published?”_
- Retrieved contexts:
    - `doc1`: passage describing theory X and its author
    - `doc2`: passage describing the publication year
    - `doc3`: partially relevant background passage
- Chunking strategy: paragraph-based
- Max KV budget: fixed threshold where eviction may be triggered during decoding
```python
request = {  
    "query": "Which scientist proposed theory X, and in what year was it published?",  
    "retrieved_contexts": [  
        {"doc_id": "doc1", "text": "Theory X was proposed by Scientist A ..."},  
        {"doc_id": "doc2", "text": "The paper introducing Theory X was published in 1987 ..."},  
        {"doc_id": "doc3", "text": "Background on related theories ..."}  
    ]  
}
```
##### End-to-end dataflow for this example
1. **Retrieve documents**
    - The retriever returns several passages relevant to the query, each with a retrieval score.
2. **Chunk the retrieved context**
    - The retrieved passages are segmented into semantic chunks.
	```python
	chunks = [  
	    {"chunk_id": 1, "doc_id": "doc1", "text": "Theory X was proposed by Scientist A ..."},  
	    {"chunk_id": 2, "doc_id": "doc2", "text": "The paper introducing Theory X was published in 1987 ..."},  
	    {"chunk_id": 3, "doc_id": "doc3", "text": "Background on related theories ..."}  
	]
	```
3. **Assemble and tokenize the prompt**
    - The system prompt, retrieved chunks, and user query are combined into the final prompt.
    - Each chunk is mapped to a token span in the prompt.
4. **Run prefill**
    - The full prompt is processed through the model.
    - KV-cache entries are created for all prompt tokens.
    - Each resulting KV block is tagged with the chunk it originated from.
5. **Begin decoding**
    - The model starts generating the answer token by token.
    - At each decode step, the current token attends over the cached prompt and any generated history.
6. **Aggregate attention into chunk-level signals**
    - Token-level attention over the retrieved-context region is reduced into chunk-level signals.
	```python
	chunk_features = {  
	    1: {"retrieval_score": 0.93, "recent_attention": 0.41, "decode_recency": 2, "chunk_length": 0.28},  
	    2: {"retrieval_score": 0.89, "recent_attention": 0.37, "decode_recency": 1, "chunk_length": 0.24},  
	    3: {"retrieval_score": 0.32, "recent_attention": 0.04, "decode_recency": 11, "chunk_length": 0.31}  
	}
	```
7. **Compute parameterized chunk utility scores**
    - If the KV budget is exceeded, the system computes utility scores for all active chunks.
	```python
	utility = {  
	    1: 0.78,  
	    2: 0.74,  
	    3: 0.09  
	}
	```
8. **Evict low-utility semantic chunks**
    - Instead of removing scattered tokens, the system evicts complete low-value chunks, for example chunk 3.
    - This preserves the integrity of answer-bearing evidence in chunks 1 and 2.
9. **Continue decoding with reduced memory footprint**
    - The model continues generating the final answer using the preserved chunks.
    - Expected answer:  
        `output = "Theory X was proposed by Scientist A and published in 1987."`
10. **Compare against baselines**
	- Evaluate whether semantic chunk eviction preserved answer quality better than token/block-level eviction under the same KV budget.
#### 0. Offline Pipeline
- This part is separate from live inference. It happens beforehand so the deployed server can use a small frozen MLP later.
- Answers the question: "Given a chunk, can we predict whether it will still matter later during decoding?"
- Span Invariant Note:
	1. All token spans use half-open intervals `[start, end)`
	2. `token_end_real` is used for attention slicing
	3. `token_end` is used only for block ownership / alignment if needed
##### 0. Define Code Metadata 
###### Steps
1. Create `vllm/sackv/features.py` as the single shared feature-contract file.
2. Define one canonical feature builder in `vllm/sackv/features.py` that returns features in this exact order:
    1. `retrieval_score`
    2. `recent_attention`
    3. `decode_recency_norm`
    4. `chunk_length_norm`
    5. `position_in_ctx`
    6. `intra_chunk_diversity`
    7. `inter_chunk_diversity
3. Define normalization constants and feature version metadata in `vllm/sackv/features.py`.
4. Define the online utility formula contract in `vllm/sackv/features.py` or `vllm/sackv/evictor.py`, for example: $$U(c)=\alpha\cdot R(c)+\beta\cdot A(c)+\gamma\cdot(1-D(c))-\delta\cdot L(c)+\eta\cdot I_\mathrm{intra}(c)+\theta\cdot I_\mathrm{inter}(c)$$
5. Define the main offline transformation chain explicitly:
    - `OfflineExample -> ChunkedExample -> TraceBundle -> ReplayEvaluationRows -> tuned coefficients`
6. Create `offline/schemas.py` and move all offline dataclasses there so all offline stages import the same schema definitions before writing pipeline logic:
    - `OfflineExample`
    - `ContextDoc`
    - `ChunkedExample`
    - `OfflineChunkRecord`
    - `TraceBundle`
    - `ChunkTraceSummary`
    - `ReplayEvaluationRow`
    - `UtilityConfig`
7. Remove `LabeledChunkRow` from the core offline pipeline unless you want to preserve it only for optional future experiments.
8. Add a schema/version field to every artifact row written by the offline pipeline.
9. Decide and document all span conventions up front:
    - all token spans should use half-open intervals `[start, end)`
    - `token_end_real` = true non-rounded end
    - `token_end` = rounded-up/block-aligned end only if needed for KV ownership
10. Keep a strict separation between:
    - **offline approximation objects** used for trace collection and parameter tuning
    - **runtime objects** used during live vLLM serving
11. Make the offline pipeline resumable at each major stage:
    - after normalized examples
    - after chunked examples
    - after traces
    - after replay evaluation
    - after coefficient selection
12. Create `offline/output/run_config.json` to store:
    1. dataset names
    2. sample size
    3. seed
    4. model name
    5. tokenizer name
    6. embedding model name
    7. chunking strategy
    8. prompt template version
    9. attention reduction rule
    10. attention epsilon
    11. `max_new_tokens`
    12. EMA lambda
    13. utility formula version
13. Create `offline/output/failures.jsonl` as the shared failure log for all offline stages.
14. Add `offline/constants.py`:
    - `SCHEMA_VERSION`
    - `FEATURE_VERSION`
    - `PROMPT_TEMPLATE_VERSION`
    - `UTILITY_FORMULA_VERSION`
    - `DEFAULT_CHUNK_SIZE`
    - `DEFAULT_EMA_LAMBDA`
    - `DEFAULT_ATTENTION_EPSILON`
    - `DEFAULT_MAX_NEW_TOKENS`
15. Replace `DEFAULT_LABEL_THRESHOLD` with coefficient-search or replay-evaluation defaults, such as:
    - `DEFAULT_BUDGET_THRESHOLDS`
    - `DEFAULT_GRID_SEARCH_SPACE`
16. Add a `UtilityConfig` dataclass in `offline/schemas.py` to store:
    - `alpha`
    - `beta`
    - `gamma`
    - `delta`
    - `eta`
    - `theta`
    - budget threshold
    - strategy
17. Artifact generated at this stage:
    1. `offline/output/run_config.json`
    2. `offline/constants.py`
###### Key Components
- `vllm/sackv/features.py`
    - shared 7-feature contract
    - normalization rules
    - utility formula definition
- `offline/schemas.py`
    - shared offline dataclasses
- `offline/constants.py`
    - schema / feature / prompt / utility defaults
- `offline/train_evictor.py` or renamed orchestration file such as `offline/tune_utility.py`
    - runs offline stages end-to-end
- `offline/replay_eval.py` (recommended new file)
    - evaluates candidate coefficient settings on collected traces
- `offline/trace_runner.py`
    - collects full-cache decode traces
- `vllm/sackv/evictor.py`
    - consumes tuned coefficients online
###### Input Artifacts
- raw dataset inputs from:
    - `offline/data/musique_s.json`
    - `offline/data/wikimqa.json`
- prompt-template version from:
    - `offline/prompt_template.py`
- feature contract from:
    - `vllm/sackv/features.py`
###### Data Structures
```python
@dataclass  
class UtilityConfig:  
alpha: float  
beta: float  
gamma: float  
delta: float  
eta: float  
theta: float  
budget_threshold: float  
strategy: str  
  
@dataclass  
class ReplayEvaluationRow:  
example_id: str  
strategy: str  
utility_config: dict[str, float]  
estimated_memory_saved: float  
estimated_chunks_evicted: int  
quality_proxy_score: float  
replay_score: float

FEATURE_ORDER = [  
"retrieval_score",  
"recent_attention",  
"decode_recency_norm",  
"chunk_length_norm",  
"position_in_ctx",  
"intra_chunk_diversity",  
"inter_chunk_diversity",  
]
```
###### Input Example
```python
request = {
    "query": "Which scientist proposed theory X, and in what year was it published?",
    "retrieved_contexts": [
        {"doc_id": "doc1", "text": "Theory X was proposed by Scientist A ..."},
        {"doc_id": "doc2", "text": "The paper introducing Theory X was published in 1987 ..."},
        {"doc_id": "doc3", "text": "Background on related theories ..."}
    ]
}

chunk_features = {
    1: {
        "retrieval_score": 0.93,
        "recent_attention": 0.41,
        "decode_recency_norm": 0.08,
        "chunk_length_norm": 0.28,
        "position_in_ctx": 0.10,
        "intra_chunk_diversity": 0.64,
        "inter_chunk_diversity": 0.71
    },
    2: {
        "retrieval_score": 0.89,
        "recent_attention": 0.37,
        "decode_recency_norm": 0.04,
        "chunk_length_norm": 0.24,
        "position_in_ctx": 0.36,
        "intra_chunk_diversity": 0.58,
        "inter_chunk_diversity": 0.62
    },
    3: {
        "retrieval_score": 0.32,
        "recent_attention": 0.04,
        "decode_recency_norm": 0.67,
        "chunk_length_norm": 0.31,
        "position_in_ctx": 0.71,
        "intra_chunk_diversity": 0.22,
        "inter_chunk_diversity": 0.18
    }
}
```
###### Output Example
```python
utility_config = {
    "alpha": 0.35,
    "beta": 0.30,
    "gamma": 0.20,
    "delta": 0.10,
    "eta": 0.10,
    "theta": 0.15,
    "budget_threshold": 0.80,
    "strategy": "paragraph"
}

utility_scores = {
    1: 0.81,
    2: 0.76,
    3: 0.11
}

eviction_order = [3, 2, 1]
```
###### Output Artifacts
- `offline/output/run_config.json`
- `offline/output/examples.jsonl`
- `offline/output/chunked_examples.jsonl`
- `offline/output/traces.jsonl`
- `offline/output/replay_eval.jsonl`
- `offline/output/utility_config.json`
- `offline/output/debug_example/trace.json`
- `offline/output/failures.jsonl`
##### 1. Dataset Preparation + Setup
###### Steps
1. Load `musique_s.json` and `wikimqa` dataset inputs from a concrete local data directory:
    - `offline/data/musique_s.json`
    - `offline/data/wikimqa.json` (or the exact WikiMQA filename used in the repo)
2. Clarify the sampling target:
    - sample **5,000 total examples for musique_s.json
3. Define dataset loading behavior:
	1. 
4. Create `offline/data_utils.py` with one canonical loader function per dataset.
5. Define `source_split` explicitly as the dataset partition or source grouping, e.g.:
    - `"train"`
    - `"validation"`
    - `"test"`
    - `"unknown"` if unavailable
6. Define `source_file` explicitly as optional provenance metadata storing the original local file path or filename the example came from.
7. Assign deterministic `example_id`s so splits, replay evaluation, and resume logic remain stable.
8. Add deterministic sampling by:
    - seed
    - dataset name
    - example_id sorting
9. Create `offline/prompt_template.py` as a **versioned stub only** for this stage.
10. In `offline/prompt_template.py`, define:
	- `PROMPT_TEMPLATE_VERSION`
	- an optional placeholder renderer / stub function
11. Do **not** implement full prompt assembly in this section; full prompt construction belongs later in chunking / prompt assembly.
12. Insert `prompt_template_version` into every `OfflineExample` at dataset-prep time.
13. Deduplicate examples by `example_id` before sampling.
14. Strip empty or whitespace-only contexts before saving normalized examples.
15. Skip or log examples with zero valid contexts to `offline/output/failures.jsonl`.
16. Add dataset validation checks:
	- query must be non-empty
	- answers must exist
	- at least one context must exist
	- every context must have `doc_id` and `text`
17. Save the sampled normalized examples to disk before any chunking or trace collection:
	- `offline/output/examples.jsonl`
18. Save normalized examples with metadata fields:
	- `example_id`
	- `dataset`
	- `source_split`
	- `source_file`
	- `prompt_template_version`
	- `schema_version`
19. Add logging for:
	- total examples loaded per dataset
	- total examples after deduplication
	- total dropped due to schema issues
	- total dropped due to empty contexts
	- final sampled count overall
	- final sampled count per dataset
20. Create `tests/sackv/fixtures/cacheblend_sample.json` as a tiny deterministic fixture for smoke tests.
21. Artifact generated at this stage:
	- `offline/output/examples.jsonl`
	- `offline/output/failures.jsonl` for dataset-stage failures
###### Key Components
- `offline/data_utils.py`
    - dataset-specific loaders
    - normalization into `OfflineExample`
    - deterministic sampling
    - validation and provenance handling
- `offline/schemas.py`
    - `ContextDoc`
    - `OfflineExample`
- `offline/prompt_template.py`
    - prompt template version constant
    - placeholder renderer only
- `offline/constants.py`
    - schema version
    - prompt template version
    - default seed / dataset defaults if needed
###### Input Artifacts
- `offline/data_utils.py`
    - dataset-specific loaders
    - normalization into `OfflineExample`
    - deterministic sampling
    - validation and provenance handling
- `offline/schemas.py`
    - `ContextDoc`
    - `OfflineExample`
- `offline/prompt_template.py`
    - prompt template version constant
    - placeholder renderer only
- `offline/constants.py`
    - schema version
    - prompt template version
    - default seed / dataset defaults if needed
###### Algorithms 
- **Dataset Loading**
    - load raw dataset files from local disk
- **Validation**
    - reject malformed rows
    - reject empty-context rows
- **Deduplication**
    - remove duplicate examples by `example_id`
- **Deterministic Sampling**
    - select a stable subset of 5,000 total examples across dataset
- **Artifact Writing**
    - save normalized examples for downstream chunking / tracing
###### Data Structures
```python
class ContextDoc:  
doc_id: str  
title: str | None  
text: str

@dataclass  
class OfflineExample:  
example_id: str  
dataset: str  
query: str  
answers: list[str]  
contexts: list[ContextDoc]  
source_split: str  
source_file: str | None = None  
prompt_template_version: str | None = None  
schema_version: str | None = None
```
###### Input Example
```python
raw_example = {  
"question": "Which scientist proposed theory X, and in what year was it published?",  
"answers": ["Scientist A, 1987"],  
"contexts": [  
{"doc_id": "doc1", "title": "Theory X", "text": "Theory X was proposed by Scientist A ..."},  
{"doc_id": "doc2", "title": "Publication History", "text": "The paper introducing Theory X was published in 1987 ..."},  
{"doc_id": "doc3", "title": "Background", "text": "Background on related theories ..."}  
]  
}
```
###### Output Example
```python
offline_example = {  
"example_id": "musique_000123",  
"dataset": "musique",  
"query": "Which scientist proposed theory X, and in what year was it published?",  
"answers": ["Scientist A, 1987"],  
"contexts": [  
{"doc_id": "doc1", "title": "Theory X", "text": "Theory X was proposed by Scientist A ..."},  
{"doc_id": "doc2", "title": "Publication History", "text": "The paper introducing Theory X was published in 1987 ..."},  
{"doc_id": "doc3", "title": "Background", "text": "Background on related theories ..."}  
],  
"source_split": "train",  
"source_file": "offline/data/musique_s.json",  
"prompt_template_version": "v1",  
"schema_version": "v1"  
}
```
###### Output Artifacts
- `offline/output/examples.jsonl`
- `offline/output/failures.jsonl`
- `tests/sackv/fixtures/cacheblend_sample.json`
##### 2. Perform chunking on retrieved documents
- The offline wrapper may enrich chunk metadata for analysis and artifact generation, but it must not change the serving-time chunk semantics produced by the shared runtime chunker.
- This stage operates on the normalized `OfflineExample` artifacts produced in Section 1.
- For now, assume chunking is run on **one dataset at a time** (for example, only Musique or only WikiMQA in a given run), even if the code later supports multiple datasets.
###### Steps
1. Reuse `vllm/sackv/chunker.py` for both offline and online so chunking logic does not drift.
2. Keep the **runtime** `ChunkMeta` minimal and unchanged unless there is a strong online need.
3. Add a strict chunker contract that returns `ChunkedExample` with:
    - `prompt`
    - `input_ids`
    - `context_token_offset`
    - `prompt_template_version`
    - `runtime_chunk_map`
    - `offline_chunks`
4. Rename ambiguous span fields only in offline artifacts, not in the runtime serving object:
    - `token_end_real`
    - `token_end_block_aligned`
5. Do **not** add offline-only fields directly to the runtime `ChunkMeta` in the live serving path.
6. Create a thin offline wrapper module, e.g. `offline/chunk_pipeline.py`, to adapt the shared runtime chunker output into richer offline artifacts.
7. Define a **real prompt layout contract** in this section before computing any `context_token_offset`.
8. Extend `offline/prompt_template.py` from a stub into a minimal concrete prompt builder for offline chunking only.
9. Define the exact prompt layout used for offline chunking, for example:
    1. system prompt
    2. context header
    3. concatenated retrieved contexts
    4. question header
    5. user query
10. Compute `context_token_offset` only after the prompt layout is concretely defined and tokenized.
11. Run `SemanticChunker` with the selected chunking strategy:
    - `fixed`
    - `retrieval`
    - `paragraph`
12. Compute `retrieval_score = cosine_sim(embed(chunk), embed(query))` via `sentence-transformers/all-MiniLM-L6-v2`.
13. Reuse the current runtime retrieval-score behavior from `vllm/sackv/chunker.py`; if it already normalizes cosine similarity to `[0,1]`, keep that as the offline contract and record the normalization rule in offline metadata.
14. Keep runtime `ChunkMeta` fields aligned with the live path, e.g.:
	```python
	class ChunkMeta:  
	    chunk_id: int  
	    token_start: int  
	    token_end: int  
	    token_end_real: int  
	    doc_id: str  
	    retrieval_score: float  
	    recent_attention: float  
	    decode_recency: int  
	    chunk_length: int  
	    position_in_ctx: float  
	    blocks: list[int]
	```
15. Introduce a separate **offline chunk record** inside `offline/schemas.py` for richer offline-only metadata, for example:
	```python
	@dataclass  
	class OfflineChunkRecord:  
	    chunk_id: int  
	    doc_id: str  
	    text: str  
	    retrieval_score: float  
	    context_relative_start: int  
	    context_relative_end: int  
	    prompt_relative_start: int  
	    prompt_relative_end: int  
	    token_end_real: int  
	    token_end_block_aligned: int | None
	```
16. Define one explicit offline chunker interface:
	```python
	chunked_example = semantic_chunk_offline(  
	    example=offline_example,  
	    strategy="fixed" | "retrieval" | "paragraph",  
	    tokenizer=tokenizer,  
	    embed_model=embed_model,  
	)
	```
17. Return a structured object, not just `ChunkMap`, for example:
	```python
	@dataclass  
	class ChunkedExample:  
	    example_id: str  
	    dataset: str  
	    strategy: str  
	    prompt: str  
	    input_ids: list[int]  
	    context_token_offset: int  
	    total_context_tokens: int  
	    runtime_chunk_map: dict[int, ChunkMeta]  
	    offline_chunks: list[OfflineChunkRecord]  
	    prompt_template_version: str  
	    schema_version: str | None = None
	```
18. Preserve raw chunk text only in the offline chunk record, not in runtime `ChunkMeta`.
19. Be explicit that runtime chunk spans are the serving contract, while offline chunk spans may include richer debugging and alignment fields.
20. Compute and store both:
    - `context_relative_start`, `context_relative_end`
    - `prompt_relative_start`, `prompt_relative_end`
21. Save intermediate chunking output for debugging:
    - `offline/output/chunked_examples.jsonl`
22. Add assertions:
    - chunk spans do not overlap
    - chunk ids are unique per example
    - `context_relative_start < context_relative_end`
    - `prompt_relative_start < prompt_relative_end`
    - chunk order matches prompt order
23. For paragraph strategy, add explicit fallback behavior:
    - if no paragraph boundaries exist, fallback to sentence split or fixed window
24. For fixed strategy, define:
    - fixed size in tokens
    - whether overlap is allowed
    - default overlap = 0
25. For retrieval strategy, define exactly:
    - one retrieved passage = one chunk
    - whether title is merged with text
26. Save retrieval-score config metadata alongside outputs:
    - embedding model name
    - similarity metric
    - normalization method
27. Save chunker metadata with each chunked artifact row:
    - dataset
    - chunking strategy
    - embedding model
    - similarity metric
    - retrieval-score normalization rule
    - fixed-window size if applicable
    - overlap size if applicable
    - prompt template version
28. Add a debug artifact for one sample example showing:
    - raw retrieved contexts
    - prompt text
    - tokenized prompt
    - chunk texts
    - context-relative spans
    - prompt-relative spans
29. Artifact generated at this stage:
    - `offline/output/chunked_examples.jsonl`
    - `offline/output/debug_example/chunking.json`
    - `offline/output/failures.jsonl` for chunking failures
###### Key Components
- `vllm/sackv/chunker.py`
    - shared runtime chunking logic
    - runtime-compatible `ChunkMeta`
- `offline/chunk_pipeline.py`
    - offline wrapper around shared chunker
    - prompt construction
    - offset computation
    - artifact generation
- `offline/prompt_template.py`
    - concrete offline prompt builder for chunking stage
- `offline/schemas.py`
    - `ChunkedExample`
    - `OfflineChunkRecord`
###### Input Artifacts
- `vllm/sackv/chunker.py`
    - shared runtime chunking logic
    - runtime-compatible `ChunkMeta`
- `offline/chunk_pipeline.py`
    - offline wrapper around shared chunker
    - prompt construction
    - offset computation
    - artifact generation
- `offline/prompt_template.py`
    - concrete offline prompt builder for chunking stage
- `offline/schemas.py`
    - `ChunkedExample`
    - `OfflineChunkRecord`
###### Algorithms 
- **Prompt Construction**
    - construct a concrete prompt from one `OfflineExample`
- **Semantic Chunking**
    - split retrieved context using one selected strategy:
        - paragraph
        - retrieval-unit
        - fixed-size
- **Embedding-Based Retrieval Scoring**
    - compute chunk-query similarity using cosine similarity
- **Token Span Alignment**
    - map chunk spans into tokenized prompt positions
- **Offline Artifact Enrichment**
    - keep runtime chunk metadata minimal
    - add richer debugging/alignment fields in `OfflineChunkRecord`
###### Data Structures
```python
@dataclass
class OfflineChunkRecord:
    chunk_id: int
    doc_id: str
    text: str
    retrieval_score: float
    context_relative_start: int
    context_relative_end: int
    prompt_relative_start: int
    prompt_relative_end: int
    token_end_real: int
    token_end_block_aligned: int | None

@dataclass
class ChunkedExample:
    example_id: str
    dataset: str
    strategy: str
    prompt: str
    input_ids: list[int]
    context_token_offset: int
    total_context_tokens: int
    runtime_chunk_map: dict[int, ChunkMeta]
    offline_chunks: list[OfflineChunkRecord]
    prompt_template_version: str
    schema_version: str | None = None
```
###### Input Example
```python
offline_example = {
    "example_id": "musique_000123",
    "dataset": "musique",
    "query": "Which scientist proposed theory X, and in what year was it published?",
    "answers": ["Scientist A, 1987"],
    "contexts": [
        {"doc_id": "doc1", "title": "Theory X", "text": "Theory X was proposed by Scientist A ..."},
        {"doc_id": "doc2", "title": "Publication History", "text": "The paper introducing Theory X was published in 1987 ..."},
        {"doc_id": "doc3", "title": "Background", "text": "Background on related theories ..."}
    ],
    "source_split": "train",
    "source_file": "offline/data/musique_s.json",
    "prompt_template_version": "v1",
    "schema_version": "v1"
}
```
###### Output Example
```python
chunked_example = {
    "example_id": "musique_000123",
    "dataset": "musique",
    "strategy": "paragraph",
    "prompt": "System: ... Context: [chunk1] [chunk2] [chunk3] Question: Which scientist proposed theory X, and in what year was it published?",
    "input_ids": [101, 202, 303, 404],
    "context_token_offset": 128,
    "total_context_tokens": 246,
    "runtime_chunk_map": {
        1: {"chunk_id": 1, "token_start": 128, "token_end": 176, "token_end_real": 171, "doc_id": "doc1", "retrieval_score": 0.93, "recent_attention": 0.0, "decode_recency": 0, "chunk_length": 43, "position_in_ctx": 0.00, "blocks": []},
        2: {"chunk_id": 2, "token_start": 176, "token_end": 224, "token_end_real": 219, "doc_id": "doc2", "retrieval_score": 0.89, "recent_attention": 0.0, "decode_recency": 0, "chunk_length": 43, "position_in_ctx": 0.20, "blocks": []}
    },
    "offline_chunks": [
        {"chunk_id": 1, "doc_id": "doc1", "text": "Theory X was proposed by Scientist A ...", "retrieval_score": 0.93, "context_relative_start": 0, "context_relative_end": 43, "prompt_relative_start": 128, "prompt_relative_end": 171, "token_end_real": 171, "token_end_block_aligned": 176}
    ],
    "prompt_template_version": "v1",
    "schema_version": "v1"
}
```
###### Output Artifacts
- `offline/output/chunked_examples.jsonl`
- `offline/output/debug_example/chunking.json`
- `offline/output/failures.jsonl`
##### 3. The trace extractor produces a dataset of observations
- This stage turns **offline decode behavior** into a structured **trace dataset** that captures how chunks are used during generation.
- The trace runner consumes **`ChunkedExample` artifacts from Section 2**, not raw dataset examples.
- The goal of this stage is to observe, for each chunk in a chunked prompt, **how much the model attends to that chunk over time during generation**, and then convert those observations into the feature signals used later by the parameterized utility formula.
- This stage does **not** produce final labels for supervised training. Instead, it produces reusable trace artifacts that support:
    1. feature computation
    2. replay-based utility evaluation
    3. coefficient tuning
    4. small-scale validation runs
###### Steps
1. Define the v1 decode defaults for trace extraction:
    - `max_new_tokens = 64`
    - `temperature = 0.0`
    - `greedy = True`
    - `top_k = None`
    - `top_p = None`
2. Define the v1 non-trivial attention threshold for recency updates:
    - `attention_epsilon = 1e-4`
3. Update `offline/schemas.py` in this stage so the existing `TraceBundle` and `ChunkTraceSummary` dataclasses match the trace artifact contract defined in Section 3.
4. Define the **input artifact contract** for this stage:
    - input artifact = `ChunkedExample`
    - required fields:
        - `example_id`
        - `dataset`
        - `strategy`
        - `prompt`
        - `input_ids`
        - `context_token_offset`
        - `total_context_tokens`
        - `runtime_chunk_map`
        - `offline_chunks`
        - `prompt_template_version`
        - `schema_version`
5. Create `offline/trace_runner.py` with a `TransformersTraceRunner` that is explicitly marked as an **offline approximation** used only for:
    - trace extraction
    - chunk-level observation generation
    - replay-based offline analysis
    - later utility-coefficient tuning
6. Define the **offline runner requirements**:
    - model must support causal language modeling
    - tokenizer must align with the model
    - runner must support returning per-step attention tensors
    - runner must use a **manual decode loop**, not `.generate()`, so trace capture is deterministic and inspectable
7. Define the **generation / decoding procedure** for v1:
    - free generation, not teacher forcing
    - decode autoregressively from the prompt
    - stop at:
        - first EOS token, or
        - `max_new_tokens`, whichever comes first
    - use one fixed decoding configuration for trace generation:
        - greedy decoding
        - `temperature = 0.0`
        - `top_k = None`
        - `top_p = None`
        - `max_new_tokens = 64`
8. Record the decode procedure in artifact metadata:
    - model name
    - tokenizer name
    - decoding mode
    - `max_new_tokens`
    - EOS token id
    - prompt template version
    - attention reduction rule
    - attention epsilon
9. Define the **token-level attention input** at each decode step ttt:
    - the runner extracts attention for the newly generated token over all prior prompt/generation positions
    - denote this as: $A^{(t)}\in\mathbb{R}^{L\times H\times S_t}$
		- \(L\) = number of layers  
		- \(H\) = number of heads  
		- \(S_t\) = current sequence length available to attend over at step \(t\)
10. Define the exact **attention reduction rule** for v1:  
	- use **last-layer attention only**  
	- average across heads  
	- exclude non-context tokens before chunk aggregation:  
	- system prompt tokens  
	- question/user query tokens  
	- scaffolding tokens outside retrieved-context region  
	- reduce token-level attention to a chunk-level scalar using **mean attention over the chunk’s token span**
11. Define the chunk-level attention computation explicitly:
    - if chunk c owns token positions $T_{c}$, then: $$\mathrm{mean}_{\mathrm{attn},c}^{t}=\frac{1}{\lvert T_{c} \rvert}\sum_{j \in T_{c}} \text{attn}_{j}^{t}$$
12. Define the per-step summary updates:
    - `recent_attention` is updated using an EMA: $$\text{recent attention}_c\leftarrow\lambda\cdot\text{recent attention}_c+(1-\lambda)\cdot\mathrm{mean~attn}_c^{(t)}$$
	- `decode_recency` is updated based on whether the chunk received non-trivial attention at the current decode step  
	- if `mean_attn_c^(t) > attention_epsilon`, then the chunk is considered “used” at step \(t\)
13. Create a helper in `offline/trace_runner.py` to convert token-level attentions into chunk-level observations using:  
	- `runtime_chunk_map`  
	- `offline_chunks`  
	- `context_token_offset`
14. Extend trace processing in this stage to support the **7-feature v2 contract**:
    - `retrieval_score`
    - `recent_attention`
    - `decode_recency_norm`
    - `chunk_length_norm`
    - `position_in_ctx`
    - `intra_chunk_diversity`
    - `inter_chunk_diversity`
15. Compute the first five features directly from chunk metadata and trace summaries.
16. Compute `intra_chunk_diversity` as an internal diversity statistic for a chunk, intended to capture how varied or information-rich the chunk is within itself.
17. Compute `inter_chunk_diversity` as a relative diversity statistic across chunks in the same context, intended to capture how distinct a chunk is from other active chunks.
18. Store these two diversity signals in trace-derived feature records or in a replay-evaluation stage if they are computed after raw trace collection.
19. Define the **output artifact contract** for this stage:
	```python
	@dataclass  
	class ChunkTraceSummary:  
	    chunk_id: int  
	    retrieval_score: float  
	    mean_attention_over_steps: float  
	    recent_attention_final: float  
	    decode_recency_final: int  
	    generation_steps_observed: int  
	    recent_attention_curve: list[float]  
	    decode_recency_curve: list[int]  
	@dataclass  
	class TraceBundle:  
	    schema_version: str  
	    example_id: str  
	    dataset: str  
	    strategy: str  
	    prompt_template_version: str  
	    model_name: str  
	    tokenizer_name: str  
	    decode_mode: str  
	    max_new_tokens: int  
	    eos_token_id: int | None  
	    baseline_output_text: str  
	    baseline_output_token_ids: list[int] | None  
	    baseline_generation_length: int  
	    baseline_qa_score: float | None  
	    context_token_offset: int  
	    chunk_summaries: list[ChunkTraceSummary]
	```
20. Save one `TraceBundle` row per `ChunkedExample` to:
    - `offline/output/traces.jsonl`
21. Define what the **observation dataset** contains:
    - one row per `ChunkedExample`
    - each row contains:
        - baseline generation metadata
        - one `ChunkTraceSummary` per chunk
    - each `ChunkTraceSummary` contains chunk-level signals aggregated over all decode steps
22. Store raw decode settings in every trace artifact:
    - `max_new_tokens`
    - `temperature`
    - `top_k`
    - `top_p`
    - `greedy`
23. Store the final baseline answer text and, if available, generated token ids.
24. Optionally store baseline QA score against reference answers if computed at this stage.
25. Add sanity checks:
    - every chunk in `runtime_chunk_map` must appear exactly once in `chunk_summaries`
    - chunk ids in `chunk_summaries` must match the chunked input artifact
    - `generation_steps_observed` must match the number of decode steps actually run
    - all chunk-level curves must have the same length for a given example
26. Add a debug mode that dumps one fully traced example:
    - prompt text
    - tokenized prompt
    - chunk spans
    - per-step token attention slices for the context region
    - per-step chunk attention table
    - recent-attention evolution
    - decode-recency evolution
    - final generated answer
27. Artifact generated at this stage:
    - `offline/output/traces.jsonl`
    - `offline/output/debug_example/trace.json`
    - `offline/output/failures.jsonl` for trace-stage failures
###### Key Components
- `offline/trace_runner.py`
    - `TransformersTraceRunner`
    - manual decode loop
    - per-step attention extraction
- `offline/schemas.py`
    - `TraceBundle`
    - `ChunkTraceSummary`
- `vllm/sackv/features.py`
    - shared 7-feature contract
    - normalization rules for trace-derived features
- [[LLM Trace]]
- Trace Extractor
	1. Inference Runner 
		- Runs the model with the full prompt, no semantic eviction, ordinary decode
		- Its job is to produce the baseline generation.
	2. Attention Hook / Recorder 
		- Hooks into the decode loop and captures attention information per step.
		1. At decode step t, attention from the current token to prior tokens can be represented as: $A^{(t)}\in\mathbb{R}^{L\times H\times S_t}$
			- $L$ = numbers of layers 
			- $H$ = number of heads 
			- $S_{t}$ = current context length at step t
	3. Chunk-Level Aggregator
		- Uses the chunk map to convert token-level attention into chunk-level summaries.
		- stores rolling summaries such as:  
		- mean attention  
		- EMA attention  
		- recency since last attended
###### Input Artifacts
- `offline/output/chunked_examples.jsonl`
- `offline/prompt_template.py`
- `offline/constants.py`
- model/tokenizer specified in `offline/output/run_config.json`
###### Algorithms 
- **Manual Decode Trace Collection**
    - autoregressive generation with fixed decode settings
- **Attention Reduction**
    - last layer
    - average across heads
    - restrict to retrieved-context region
    - mean over chunk token spans
- **Chunk-Level Summary Updates**
    - EMA update for `recent_attention`
    - threshold-based update for `decode_recency`
- **Trace Artifact Construction**
    - write one `TraceBundle` per example
- **Feature Preparation Support**
    - trace outputs provide the raw inputs needed later for:
        - utility-score computation
        - replay evaluation
        - coefficient tuning
###### Data Structures
```python
@dataclass  
class ChunkTraceSummary:  
chunk_id: int  
retrieval_score: float  
mean_attention_over_steps: float  
recent_attention_final: float  
decode_recency_final: int  
generation_steps_observed: int  
recent_attention_curve: list[float]  
decode_recency_curve: list[int]  
  
@dataclass  
class TraceBundle:  
schema_version: str  
example_id: str  
dataset: str  
strategy: str  
prompt_template_version: str  
model_name: str  
tokenizer_name: str  
decode_mode: str  
max_new_tokens: int  
eos_token_id: int | None  
baseline_output_text: str  
baseline_output_token_ids: list[int] | None  
baseline_generation_length: int  
baseline_qa_score: float | None  
context_token_offset: int  
chunk_summaries: list[ChunkTraceSummary]
```
###### Input Example
```python
chunked_example = {
    "example_id": "musique_000123",
    "dataset": "musique",
    "strategy": "paragraph",
    "prompt": "System: ... Context: [chunk1] [chunk2] [chunk3] Question: Which scientist proposed theory X, and in what year was it published?",
    "input_ids": [101, 202, 303, 404],
    "context_token_offset": 128,
    "total_context_tokens": 246,
    "runtime_chunk_map": {
        1: {"chunk_id": 1, "token_start": 128, "token_end": 176, "token_end_real": 171, "doc_id": "doc1", "retrieval_score": 0.93, "recent_attention": 0.0, "decode_recency": 0, "chunk_length": 43, "position_in_ctx": 0.00, "blocks": []},
        2: {"chunk_id": 2, "token_start": 176, "token_end": 224, "token_end_real": 219, "doc_id": "doc2", "retrieval_score": 0.89, "recent_attention": 0.0, "decode_recency": 0, "chunk_length": 43, "position_in_ctx": 0.20, "blocks": []}
    },
    "offline_chunks": [
        {"chunk_id": 1, "doc_id": "doc1", "text": "Theory X was proposed by Scientist A ...", "retrieval_score": 0.93, "context_relative_start": 0, "context_relative_end": 43, "prompt_relative_start": 128, "prompt_relative_end": 171, "token_end_real": 171, "token_end_block_aligned": 176}
    ],
    "prompt_template_version": "v1",
    "schema_version": "v1"
}
```
###### Output Example
```python
trace_bundle = {
    "schema_version": "v1",
    "example_id": "musique_000123",
    "dataset": "musique",
    "strategy": "paragraph",
    "prompt_template_version": "v1",
    "model_name": "meta-llama/Llama-3-8B",
    "tokenizer_name": "meta-llama/Llama-3-8B",
    "decode_mode": "greedy",
    "max_new_tokens": 64,
    "eos_token_id": 128001,
    "baseline_output_text": "Theory X was proposed by Scientist A and published in 1987.",
    "baseline_output_token_ids": [501, 502, 503],
    "baseline_generation_length": 12,
    "baseline_qa_score": None,
    "context_token_offset": 128,
    "chunk_summaries": [
        {
            "chunk_id": 1,
            "retrieval_score": 0.93,
            "mean_attention_over_steps": 0.41,
            "recent_attention_final": 0.38,
            "decode_recency_final": 2,
            "generation_steps_observed": 12,
            "recent_attention_curve": [0.45, 0.43, 0.40],
            "decode_recency_curve": [0, 1, 2]
        },
        {
            "chunk_id": 2,
            "retrieval_score": 0.89,
            "mean_attention_over_steps": 0.37,
            "recent_attention_final": 0.35,
            "decode_recency_final": 1,
            "generation_steps_observed": 12,
            "recent_attention_curve": [0.39, 0.38, 0.37],
            "decode_recency_curve": [0, 0, 1]
        }
    ]
}
```
###### Output Artifacts
- `offline/output/traces.jsonl`
- `offline/output/debug_example/trace.json`
- `offline/output/failures.jsonl`
##### 4. Replay evaluation and coefficient tuning for semantic chunk utility
- This stage no longer produces supervised labels for an MLP.
- Instead, it converts chunk-level trace observations into **offline replay evaluations** used to tune the coefficients of the parameterized chunk-utility formula.
- The unit of analysis is still **one chunk instance inside one example**, but the output is now:
    - candidate utility scores
    - replay-based eviction outcomes
    - quality / memory tradeoff statistics
    - selected coefficient settings for online use
- This stage uses the traces from Section 3 to estimate which coefficient settings produce the best eviction behavior under memory pressure.
- The tuning methodology is a **two-stage policy search pipeline**:
	1. **Replay-based coarse search** over many candidate coefficient settings
	2. **Small real eviction validation** on the top-ranked settings from replay
###### Steps
1. Define the **source of truth for evaluation examples**:
    - load `OfflineExample` by `example_id`
    - `ChunkedExample` provides prompt/chunk structure
    - `TraceBundle` provides chunk-level decode observations
    - `OfflineExample` provides reference answers if QA quality is computed during replay validation
2. Define the stage inputs explicitly:
    - `ChunkedExample`
    - `TraceBundle`
    - `OfflineExample` loaded by `example_id`
    - candidate `UtilityConfig`
3. Replace `offline/label_chunks.py` with a new module such as:
    - `offline/replay_eval.py`
4. Create `offline/metrics.py` for shared evaluation utilities, especially:
    - QA F1
    - quality–memory tradeoff scoring
    - replay summary metrics
    - final validation metrics
5. Define the role of this stage:
    - simulate semantic chunk eviction decisions offline
    - evaluate many candidate coefficient settings
    - identify which settings preserve useful chunks while reducing memory pressure
    - narrow the search space cheaply with replay
    - confirm the final choice with a smaller number of real eviction runs
6. Use the 7-feature contract from `vllm/sackv/features.py`:
    1. `retrieval_score`
    2. `recent_attention`
    3. `decode_recency_norm`
    4. `chunk_length_norm`
    5. `position_in_ctx`
    6. `intra_chunk_diversity`
    7. `inter_chunk_diversity`
7. Build all features using the shared feature helper from `vllm/sackv/features.py`, not duplicated logic in the replay evaluator.
8. Define the parameterized chunk-utility formula explicitly: $$U(c)=\alpha\cdot R(c)+\beta\cdot A(c)+\gamma\cdot(1-D(c))-\delta\cdot L(c)+\eta\cdot I_\mathrm{intra}(c)+\theta\cdot I_\mathrm{inter}(c)$$
	- $R(c)$ is the chunk’s retrieval relevance score,  
	- $A(c)$ is its recent decode-time attention,  
	- $D(c)$ is normalized decode recency or staleness,  
	- $L(c)$ is normalized chunk length or memory cost,  
	- $I_{\text{intra}}(c)$ is **intra-chunk diversity**, which captures how internally varied or information-rich the chunk appears,  
	- $I_{\text{inter}}(c)$ is **inter-chunk diversity**, which captures how distinct the chunk is relative to other active chunks in the context,  
	- and $\alpha,\beta,\gamma,\delta,\eta,\theta$ are coefficients tuned offline.
9. Define a `UtilityConfig` dataclass in `offline/schemas.py`:
	```python
	@dataclass  
	class UtilityConfig:  
	    alpha: float  
	    beta: float  
	    gamma: float  
	    delta: float  
	    eta: float  
	    theta: float  
	    budget_threshold: float  
	    strategy: str
	```
10. Define a **candidate search space** over utility coefficients and budget thresholds.
    - For v1, use a coarse deterministic search such as grid search
    - Example search dimensions:
        - α,β,γ,δ,η,θ
        - budget threshold
        - chunking strategy
    - This stage is **policy tuning / hyperparameter search**, not supervised learning
11. Define the **Stage 1 replay evaluation procedure**:
    1. load one `ChunkedExample`
    2. load its corresponding `TraceBundle`
    3. compute the 7-feature vector for each chunk
    4. compute utility scores for all chunks under a candidate `UtilityConfig`
    5. simulate eviction decisions by ranking chunks from lowest to highest utility
    6. estimate how much memory would be saved and which semantic chunks would be removed
    7. record replay metrics for that coefficient setting
12. The replay evaluator should **not** reconstruct ablated prompts or rerun the model for every chunk.
13. Instead, it should use trace-derived observations as an offline approximation for how chunks were used during generation.
14. Define the replay output schema explicitly:
	```python
	@dataclass  
	class ReplayEvaluationRow:  
	    schema_version: str  
	    example_id: str  
	    dataset: str  
	    strategy: str  
	    utility_config: dict[str, float]  
	    chunk_scores: dict[int, float]  
	    eviction_order: list[int]  
	    chunks_evicted: list[int]  
	    estimated_memory_saved: float  
	    estimated_chunks_evicted: int  
	    replay_score: float  
	    quality_proxy_score: float | None
	```
15. Define what `replay_score` means:
	- a scalar offline objective that balances:
	    - chunk utility preservation
	    - estimated memory savings
	    - amount of evidence removed
16. Optionally define: $$\mathrm{replay_score=quality_proxy-\lambda\cdot memory_cost}$$
or another quality–memory tradeoff function used to rank coefficient settings.
17. If desired, include a small validation subset where promising `UtilityConfig`s are evaluated with **real eviction runs**, but keep that as a later substage rather than the core replay loop.  
18. Save one replay row per `(example_id, utility_config)` pair to:
	- `offline/output/replay_eval.jsonl`
19. Save aggregate summary statistics across all replay runs to:
	- `offline/output/replay_stats.json`
20. After replay evaluation, **aggregate replay metrics across examples** for each candidate `UtilityConfig`.
	- rank all configs by aggregate replay score
	- select the **top-k** candidate configs for real validation
	- recommended v1:
	    - top 3 to top 5 configs
21. Define the **Stage 2 real validation procedure**:
    - run actual semantic chunk eviction inference for the top-k configs on a smaller held-out validation set
    - this stage accounts for the fact that after real eviction, future attention patterns and generations may change
    - evaluate:
        - QA quality / F1
        - memory savings
        - number of chunks evicted
        - any latency proxy or serving metric available
22. Make it explicit that:
    - **replay is used for cheap ranking of many candidate configs**
    - **real validation is used for final model selection**
    - the final deployed config must be chosen from the second-stage validation results, not replay alone
23. Save real validation summary metrics to:
    - `offline/output/validation_stats.json`
24. Save the chosen utility formula configuration to:
    - `offline/output/utility_config.json`
25. Add validation:
    - every `TraceBundle` used in replay must correspond to one `ChunkedExample`
    - every chunk in `runtime_chunk_map` must receive a utility score
    - replay output must include a complete eviction ranking
    - every top-k config must produce one validation summary row in Stage 2
26. Add skip/failure handling:
    - if feature computation fails, log to `offline/output/failures.jsonl`
    - if a trace artifact is malformed, skip the example/config pair and record the reason
    - if a real validation run fails, record the config and failure reason separately
27. Add a debug artifact showing one example with:
    - chunk features
    - utility scores
    - eviction order
    - estimated memory saved
    - retained vs evicted semantic chunks
28. Artifact generated at this stage:
    - `offline/output/replay_eval.jsonl`
    - `offline/output/replay_stats.json`
    - `offline/output/validation_stats.json`
    - `offline/output/utility_config.json`
    - `offline/output/debug_example/replay.json`
    - `offline/output/failures.jsonl` for replay-stage failures
###### Key Components
- **Replay Evaluator**
    - replaces the old semantic labeler
    - evaluates candidate parameterized utility formulas offline
    - does not assign supervised binary labels
- **Utility Scorer**
    - computes chunk utility scores from the 7-feature contract
- **Replay Policy Simulator**
    - ranks chunks and simulates eviction under a budget threshold
- **Replay Statistics Aggregator**
    - compares coefficient settings and identifies promising configurations
- **Real Validation Runner**
    - runs actual semantic chunk eviction on a smaller held-out set for the top-k configs
- [[Policy Tuning]]
- [[Hyperparameter Search]]
###### Input Artifacts
- `offline/output/chunked_examples.jsonl`
- `offline/output/traces.jsonl`
- `offline/output/examples.jsonl` (optional for answer-based validation)
- `vllm/sackv/features.py`
- `offline/constants.py`
###### Algorithms 
- **Feature Construction**
    - build the 7-feature chunk representation
- **Parameterized Utility Scoring**
    - compute U(c)U(c)U(c) under a candidate coefficient setting
- **Replay-Based Eviction Simulation**
    - simulate chunk eviction order using utility scores
- **Configuration Search**
    - compare many candidate `UtilityConfig`s using replay
- **Top-k Selection**
    - select the most promising configs from replay
- **Real Validation**
    - evaluate top-k configs with actual eviction runs
- **Coefficient Selection**
    - choose the best utility formula for later online use
###### Data Structures
```python
@dataclass
class UtilityConfig:
    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    theta: float
    budget_threshold: float
    strategy: str

@dataclass
class ReplayEvaluationRow:
    schema_version: str
    example_id: str
    dataset: str
    strategy: str
    utility_config: dict[str, float]
    chunk_scores: dict[int, float]
    eviction_order: list[int]
    chunks_evicted: list[int]
    estimated_memory_saved: float
    estimated_chunks_evicted: int
    replay_score: float
    quality_proxy_score: float | None
```
###### Input Example
```python
trace_bundle = {
    "example_id": "musique_000123",
    "dataset": "musique",
    "strategy": "paragraph",
    "chunk_summaries": [
        {"chunk_id": 1, "retrieval_score": 0.93, "recent_attention_final": 0.38, "decode_recency_final": 2},
        {"chunk_id": 2, "retrieval_score": 0.89, "recent_attention_final": 0.35, "decode_recency_final": 1},
        {"chunk_id": 3, "retrieval_score": 0.32, "recent_attention_final": 0.04, "decode_recency_final": 11}
    ]
}

utility_config = {
    "alpha": 0.35,
    "beta": 0.30,
    "gamma": 0.20,
    "delta": 0.10,
    "eta": 0.10,
    "theta": 0.15,
    "budget_threshold": 0.80,
    "strategy": "paragraph"
}
```
###### Output Example
```python
replay_row = {
    "schema_version": "v1",
    "example_id": "musique_000123",
    "dataset": "musique",
    "strategy": "paragraph",
    "utility_config": {
        "alpha": 0.35,
        "beta": 0.30,
        "gamma": 0.20,
        "delta": 0.10,
        "eta": 0.10,
        "theta": 0.15,
        "budget_threshold": 0.80,
        "strategy": "paragraph"
    },
    "chunk_scores": {
        1: 0.81,
        2: 0.76,
        3: 0.11
    },
    "eviction_order": [3, 2, 1],
    "chunks_evicted": [3],
    "estimated_memory_saved": 0.19,
    "estimated_chunks_evicted": 1,
    "replay_score": 0.74,
    "quality_proxy_score": 0.91
}
```
###### Output Artifacts
- `offline/output/replay_eval.jsonl`
- `offline/output/replay_stats.json`
- `offline/output/validation_stats.json`
- `offline/output/utility_config.json`
- `offline/output/debug_example/replay.json`
- `offline/output/failures.jsonl`
##### 5. Final utility configuration selection + runtime integration
- This stage no longer trains an offline MLP.
- Instead, it selects the **final parameterized utility configuration** from the replay + validation results and integrates that configuration into the online runtime evictor.
- The goal of this stage is to bridge the offline tuning pipeline and the live serving system.
- Input rows come from:
    - `offline/output/replay_eval.jsonl`
    - `offline/output/replay_stats.json`
    - `offline/output/validation_stats.json` (if real validation was run)
- The final output of this stage is a runtime-ready `utility_config.json` that the online semantic evictor loads during serving.
###### Steps
1. Replace the old MLP-training responsibility with **final configuration selection**.
2. Create or rename the orchestration entry point to something like:
    - `offline/select_utility.py`
    - or extend `offline/replay_eval.py` to include final selection/export
3. Use the replay results from Section 4 to identify the top-performing candidate `UtilityConfig`s.
4. If `validation_stats.json` exists, choose the final config from the **real eviction validation results**, not replay alone.
5. If real validation was not run, choose the best config from aggregate replay score and mark it as replay-selected in metadata.
6. Make the selection rule explicit:
    - primary criterion: best quality–memory tradeoff
    - secondary criterion: lower eviction aggressiveness / higher stability if scores are close
7. Save the chosen config to:
    - `offline/output/utility_config.json`
8. Include in `utility_config.json`:
    - `alpha`
    - `beta`
    - `gamma`
    - `delta`
    - `eta`
    - `theta`
    - `budget_threshold`
    - `strategy`
    - `feature_order`
    - `feature_version`
    - `schema_version`
    - `prompt_template_version`
    - `attention_reduction_rule`
    - `attention_epsilon`
    - `max_new_tokens`
    - `selection_source` (`"replay"` or `"real_validation"`)
9. Add a final config summary artifact:
    - `offline/output/final_config_summary.json`
10. In that summary artifact, include:
- selected config
- replay score
- validation metrics if available
- dataset used
- chunking strategy
- budget threshold
11. Modify `vllm/sackv/evictor.py` so the runtime evictor loads `utility_config.json` at startup.
12. Do **not** load an MLP model in the runtime path for v1.
13. Make `vllm/sackv/evictor.py` import the shared feature builder and normalization contract from `vllm/sackv/features.py`.
14. Ensure the runtime evictor computes the same 7-feature contract as the offline pipeline:
15. `retrieval_score`
16. `recent_attention`
17. `decode_recency_norm`
18. `chunk_length_norm`
19. `position_in_ctx`
20. `intra_chunk_diversity`
21. `inter_chunk_diversity`
22. Implement runtime utility scoring using the selected coefficients:
U(c)=α⋅R(c)+β⋅A(c)+γ⋅(1−D(c))−δ⋅L(c)+η⋅Iintra(c)+θ⋅Iinter(c)U(c)=\alpha\cdot R(c)+\beta\cdot A(c)+\gamma\cdot(1-D(c))-\delta\cdot L(c)+\eta\cdot I_{\text{intra}}(c)+\theta\cdot I_{\text{inter}}(c)U(c)=α⋅R(c)+β⋅A(c)+γ⋅(1−D(c))−δ⋅L(c)+η⋅Iintra​(c)+θ⋅Iinter​(c)
23. When memory pressure crosses the configured threshold:
- compute utility for all active chunks
- rank chunks from lowest to highest utility
- evict the lowest-utility chunks until the budget returns to the safe band
17. Add a runtime-load validation step:
- confirm `utility_config.json` exists
- confirm all required keys are present
- confirm feature order matches `vllm/sackv/features.py`
- confirm coefficient values are numeric and budget threshold is valid
18. Add a runtime parity check:
- verify that offline and online feature ordering are identical
- verify runtime scoring uses the same normalization assumptions as offline replay
19. Create or update CLI/config support so the runtime can accept:
- `--sackv-utility-config-path`
20. Add logging at runtime startup:
- selected strategy
- budget threshold
- coefficient values
- feature version
21. Add debug logging at runtime eviction time:
- current active chunk scores
- eviction order
- chunks evicted
- estimated memory reclaimed
22. Save runtime integration failures to:
- `offline/output/failures.jsonl` if discovered during offline export checks
- runtime logs if discovered during serving startup
23. Artifact generated at this stage:
- `offline/output/utility_config.json`
- `offline/output/final_config_summary.json`
- `offline/output/failures.jsonl` for selection/export/integration failures
###### Key Components
- **Utility Configuration Selector**
    - chooses the final coefficient setting from replay and/or validation results
- **Runtime Semantic Evictor**
    - loads the exported utility configuration
    - computes runtime chunk utility scores
    - performs threshold-triggered chunk eviction
- `vllm/sackv/features.py`
    - shared 7-feature contract
    - normalization rules
    - runtime/offline parity
- `vllm/sackv/evictor.py`
    - online utility scoring
    - chunk ranking
    - eviction execution
- `offline/select_utility.py` or equivalent export logic
    - final config selection and serialization
###### Input Artifacts
- `offline/output/replay_eval.jsonl`
- `offline/output/replay_stats.json`
- `offline/output/validation_stats.json` (optional but preferred)
- `vllm/sackv/features.py`
- `offline/constants.py`
###### Algorithms 
- **Configuration Selection**
    - choose the best candidate `UtilityConfig` from replay/validation results
- **Runtime Utility Scoring**
    - compute U(c)U(c)U(c) for each active chunk using the selected coefficients
- **Eviction Ranking**
    - rank chunks ascending by utility
- **Threshold-Triggered Eviction**
    - remove the lowest-utility chunks until memory pressure is reduced
- **Parity Validation**
    - ensure offline and runtime feature/scoring contracts match exactly
###### Data Structures
```python
@dataclass
class UtilityConfig:
    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    theta: float
    budget_threshold: float
    strategy: str
    feature_order: list[str]
    feature_version: str
    schema_version: str
    prompt_template_version: str
    attention_reduction_rule: str
    attention_epsilon: float
    max_new_tokens: int
    selection_source: str  # "replay" | "real_validation"
@dataclass
class FinalConfigSummary:
    schema_version: str
    strategy: str
    utility_config: dict[str, float]
    replay_score: float | None
    validation_score: float | None
    selection_source: str
    dataset: str
    notes: str | None = None
```
###### Input Example
```python
top_configs = [
    {
        "alpha": 0.35,
        "beta": 0.30,
        "gamma": 0.20,
        "delta": 0.10,
        "eta": 0.10,
        "theta": 0.15,
        "budget_threshold": 0.80,
        "strategy": "paragraph",
        "replay_score": 0.74,
        "validation_score": 0.71
    },
    {
        "alpha": 0.40,
        "beta": 0.25,
        "gamma": 0.20,
        "delta": 0.10,
        "eta": 0.10,
        "theta": 0.10,
        "budget_threshold": 0.80,
        "strategy": "paragraph",
        "replay_score": 0.72,
        "validation_score": 0.68
    }
]
```
###### Output Example
```python
utility_config = {
    "alpha": 0.35,
    "beta": 0.30,
    "gamma": 0.20,
    "delta": 0.10,
    "eta": 0.10,
    "theta": 0.15,
    "budget_threshold": 0.80,
    "strategy": "paragraph",
    "feature_order": [
        "retrieval_score",
        "recent_attention",
        "decode_recency_norm",
        "chunk_length_norm",
        "position_in_ctx",
        "intra_chunk_diversity",
        "inter_chunk_diversity"
    ],
    "feature_version": "v2",
    "schema_version": "v1",
    "prompt_template_version": "v1",
    "attention_reduction_rule": "last_layer_mean_heads_mean_chunk_tokens",
    "attention_epsilon": 1e-4,
    "max_new_tokens": 64,
    "selection_source": "real_validation"
}
```
###### Output Artifacts
- `offline/output/utility_config.json`
- `offline/output/final_config_summary.json`
- `offline/output/failures.jsonl`
##### 6. Testing + Smoke Validation
- This stage validates that the full offline-to-online semantic eviction pipeline works correctly on small, reproducible examples before larger experiments are run.
- The goal is to confirm:
    - schema correctness
    - feature-contract parity
    - artifact generation across all phases
    - runtime loading of the selected utility configuration
    - end-to-end semantic eviction behavior on small inputs
1. Create `tests/sackv/test_feature_utils.py` to verify offline and runtime feature vectors match exactly.
###### Steps
1. Create `tests/sackv/test_feature_utils.py` to verify offline and runtime feature vectors match exactly for the shared **7-feature v2 contract**:
    - `retrieval_score`
    - `recent_attention`
    - `decode_recency_norm`
    - `chunk_length_norm`
    - `position_in_ctx`
    - `intra_chunk_diversity`
    - `inter_chunk_diversity`
2. Create `tests/sackv/test_offline_pipeline.py` for:
    - dataset normalization
    - chunk offset correctness
    - prompt-template version propagation
    - trace generation shape/coverage
    - replay evaluation row completeness
    - export/load of `utility_config.json`
3. Create `tests/sackv/test_runtime_integration.py` for:
    - loading `utility_config.json` into `vllm/sackv/evictor.py`
    - runtime coefficient parsing
    - runtime utility-score computation
    - eviction ranking consistency
4. Add a one-example smoke test command to `README.md`, for example:
    - dataset prep → chunking → trace extraction → replay evaluation → utility config export
5. Add a ten-example end-to-end smoke test command to `README.md`.
6. Add `.gitignore` entries for:
    - `offline/output/`
    - `offline/data/`
    - local model checkpoints
    - local trace dumps / debug artifacts
7. Add a smoke test for **Section 1**:
    - confirm `examples.jsonl` is generated
    - confirm malformed examples are logged to `failures.jsonl`
8. Add a smoke test for **Section 2**:
    - confirm `chunked_examples.jsonl` is generated
    - confirm prompt-relative and context-relative spans are valid
    - confirm chunk ordering is preserved
9. Add a smoke test for **Section 3**:
    - confirm `traces.jsonl` is generated
    - confirm every chunk gets one `ChunkTraceSummary`
    - confirm decode-step curves are non-empty and aligned
10. Add a smoke test for **Section 4**:
    - confirm `replay_eval.jsonl` is generated
    - confirm replay rows exist for each `(example_id, utility_config)` pair
    - confirm top-k selection works
    - confirm `validation_stats.json` is generated if real validation is enabled
11. Add a smoke test for **Section 5**:
    - confirm `utility_config.json` is generated
    - confirm runtime can load the config successfully
    - confirm coefficient values and feature order match the shared feature contract
12. Add parity validation:
    - offline and runtime must compute the same utility score for the same chunk features and `UtilityConfig`
    - eviction ordering must match between offline replay scoring and runtime scoring for a fixed synthetic example
13. Add schema validation tests for:
    - `OfflineExample`
    - `ChunkedExample`
    - `TraceBundle`
    - `ChunkTraceSummary`
    - `ReplayEvaluationRow`
    - `UtilityConfig`
14. Add failure-handling tests:
    - malformed trace artifact
    - missing required config field
    - invalid budget threshold
    - missing dataset file
    - feature vector length mismatch
15. Add one deterministic fixture under:
    - `tests/sackv/fixtures/cacheblend_sample.json`
    - and optionally a tiny traced fixture such as:
        - `tests/sackv/fixtures/trace_sample.json`
16. Add debug verification tests:
    - `offline/output/debug_example/chunking.json`
    - `offline/output/debug_example/trace.json`
    - `offline/output/debug_example/replay.json`
17. Add a final one-example end-to-end assertion:
    - selected config produces a valid eviction order
    - at least one low-utility chunk is identified when threshold is exceeded
    - no runtime schema mismatch occurs
18. Artifacts verified at this stage:
    - `offline/output/examples.jsonl`
    - `offline/output/chunked_examples.jsonl`
    - `offline/output/traces.jsonl`
    - `offline/output/replay_eval.jsonl`
    - `offline/output/replay_stats.json`
    - `offline/output/validation_stats.json` (if enabled)
    - `offline/output/utility_config.json`
    - `offline/output/final_config_summary.json`
    - `offline/output/failures.jsonl`
###### Key Components
- `tests/sackv/test_feature_utils.py`
    - feature parity and utility-score parity tests
- `tests/sackv/test_offline_pipeline.py`
    - offline artifact generation and schema checks
- `tests/sackv/test_runtime_integration.py`
    - runtime config loading and eviction logic
- `README.md`
    - smoke test commands and usage examples
- `.gitignore`
    - excludes generated outputs and local data
###### Input Artifacts
- `offline/output/examples.jsonl`
- `offline/output/chunked_examples.jsonl`
- `offline/output/traces.jsonl`
- `offline/output/replay_eval.jsonl`
- `offline/output/utility_config.json`
- `offline/output/final_config_summary.json`
- `offline/constants.py`
- `vllm/sackv/features.py`
- `vllm/sackv/evictor.py`
###### Algorithms
- **Schema Validation**
    - confirm all generated artifacts conform to expected dataclasses
- **Feature Parity Validation**
    - offline and runtime compute identical feature vectors
- **Utility Score Parity Validation**
    - offline replay score computation and runtime score computation agree
- **Eviction Order Validation**
    - ranking logic is deterministic and correct for fixed examples
- **Smoke Testing**
    - run the pipeline on 1 example and 10 examples to validate end-to-end behavior
###### Data Structures
```python
@dataclass  
class UtilityConfig:  
    alpha: float  
    beta: float  
    gamma: float  
    delta: float  
    eta: float  
    theta: float  
    budget_threshold: float  
    strategy: str  
    feature_order: list[str]  
    feature_version: str  
    schema_version: str  
    prompt_template_version: str  
    attention_reduction_rule: str  
    attention_epsilon: float  
    max_new_tokens: int  
    selection_source: str
FEATURE_ORDER = [  
    "retrieval_score",  
    "recent_attention",  
    "decode_recency_norm",  
    "chunk_length_norm",  
    "position_in_ctx",  
    "intra_chunk_diversity",  
    "inter_chunk_diversity",  
]
```
###### Input Example
```python
utility_config = {  
    "alpha": 0.35,  
    "beta": 0.30,  
    "gamma": 0.20,  
    "delta": 0.10,  
    "eta": 0.10,  
    "theta": 0.15,  
    "budget_threshold": 0.80,  
    "strategy": "paragraph",  
    "feature_order": [  
        "retrieval_score",  
        "recent_attention",  
        "decode_recency_norm",  
        "chunk_length_norm",  
        "position_in_ctx",  
        "intra_chunk_diversity",  
        "inter_chunk_diversity"  
    ],  
    "feature_version": "v2",  
    "schema_version": "v1",  
    "prompt_template_version": "v1",  
    "attention_reduction_rule": "last_layer_mean_heads_mean_chunk_tokens",  
    "attention_epsilon": 1e-4,  
    "max_new_tokens": 64,  
    "selection_source": "real_validation"  
}
```
###### Output Example
```python
smoke_test_result = {  
    "examples_loaded": 1,  
    "chunked_examples_generated": 1,  
    "trace_bundles_generated": 1,  
    "replay_rows_generated": 5,  
    "utility_config_loaded": True,  
    "runtime_feature_parity": True,  
    "runtime_score_parity": True,  
    "eviction_order_valid": True,  
    "failures_logged": 0  
}
```
###### Output Artifacts
- `offline/output/examples.jsonl`
- `offline/output/chunked_examples.jsonl`
- `offline/output/traces.jsonl`
- `offline/output/replay_eval.jsonl`
- `offline/output/replay_stats.json`
- `offline/output/validation_stats.json`
- `offline/output/utility_config.json`
- `offline/output/final_config_summary.json`
- `offline/output/debug_example/chunking.json`
- `offline/output/debug_example/trace.json`
- `offline/output/debug_example/replay.json`
- `offline/output/failures.jsonl`
##### File Map
- Files to create:
	- `offline/schemas.py`
    - `offline/constants.py`
    - `offline/data_utils.py`
    - `offline/prompt_template.py` or `offline/templates.py`
    - `offline/chunk_pipeline.py`
    - `offline/trace_runner.py`
    - `offline/replay_eval.py`
    - `offline/metrics.py`
    - `offline/select_utility.py` _(or fold this logic into `offline/replay_eval.py` if you prefer a smaller file set)_
    - `vllm/sackv/features.py`
    - `tests/sackv/test_feature_utils.py`
    - `tests/sackv/test_offline_pipeline.py`
    - `tests/sackv/test_runtime_integration.py`
##### Artifact Flow
1. `run_config.json` is produced at pipeline start and referenced by all later stages.
2. `examples.jsonl` is produced by dataset preparation and consumed by chunking.
3. `chunked_examples.jsonl` is produced by chunking and consumed by trace extraction and replay evaluation.
4. `traces.jsonl` is produced by trace extraction and consumed by replay evaluation / coefficient tuning.
5. `replay_eval.jsonl` is produced by replay evaluation and consumed by coefficient ranking / top-k selection.
6. `replay_stats.json` is produced by replay evaluation and consumed by final utility configuration selection.
7. `validation_stats.json` is produced by small real eviction validation on the top-k configs and consumed by final utility configuration selection.
8. `utility_config.json` is produced by final utility configuration selection and consumed by the online runtime evictor.
9. `final_config_summary.json` is produced during final selection and used for reporting/debugging.
10. `failures.jsonl` is appended to by every stage and used for debugging.
11. `debug_example/chunking.json` is produced by chunking and used for debugging span/prompt alignment.
12. `debug_example/trace.json` is produced by trace extraction and used for debugging attention aggregation.
13. `debug_example/replay.json` is produced by replay evaluation and used for debugging utility scores and eviction order.