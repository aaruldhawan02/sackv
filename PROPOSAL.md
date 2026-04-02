## **Proposed Technique (How do you intend to solve it?, What are the key components)**

1. Draft an initial hypothesis from your narrowed question
   1. Review literature to refine wording and scope
   2. Compare results to criteria; if inconclusive, refine and repeat
2. One paragraph on the Approach Overview
   1. Describe different components and stages of your technique using text/figure/example/flowchart/etc.
3. One paragraph on the Approach Details
   1. Describe the details of each component in this subsection

### Hypothesis (If X, then Y)

- Chunk-level semantic eviction will preserve output quality under tight KV budgets better than block-level or recency-only eviction because RAG relevance is structured at the passage/chunk level rather than the individual token-block level. By combining retrieval-time relevance with decode-time attention and recency signals, a learned chunk utility model can identify which cached context is still important and evict low-value context more safely

### Approach Overview

- a **KV-cache management method for RAG inference** that tries to evict memory more intelligently than block-level or recency-only methods. Instead of treating the cache as isolated token blocks, it treats retrieved context as **semantic chunks**, tracks how useful each chunk appears during decoding, and evicts the least useful chunks when the KV budget gets tight.
- Data Flow = retrieved documents → semantic chunks → chunk metadata → tokenized prompt → KV blocks tagged by chunk → decode-time attention traces → per-chunk feature vectors → MLP utility scores → eviction decisions

### Approach Details

#### 0. Offline Pipeline

- This part is separate from live inference. It happens beforehand so the deployed server can use a small frozen MLP later.
- Answers the question: "Given a chunk, can we predict whether it will still matter later during decoding?"
- construct a dataset of the form: chunk features  →  is this chunk needed later?
- Pipeline:

  1. create realistic **RAG examples**
  2. break retrieved context into **chunks**
  3. observe how those chunks are attended to during decode
  4. assign a **label** saying whether removing each chunk hurts the answer enough to matter
- Feature Note:

  - The feature order must be identical in offline training and online runtime:

  1. `retrieval_score`
  2. `recent_attention`
  3. `decode_recency_norm`
  4. `chunk_length_norm`
  5. `position_in_ctx`
- Span Invariant Note:

  1. All token spans use half-open intervals `[start, end)`
  2. `token_end_real` is used for attention slicing
  3. `token_end` is used only for block ownership / alignment if needed
- Offline/Online Boundary Note:

  1. Offline runner is an approximation used for observability and supervision generation
  2. Online vLLM runtime is the real deployment path
  3. Shared contracts:
     - chunk metadata schema
     - feature builder
     - exported MLP weights
- Implementation order:

  1. Implement `vllm/sackv/features.py` and `offline/schemas.py`
  2. Implement `offline/data_utils.py` + `offline/prompt_template.py`
  3. Implement/reuse `vllm/sackv/chunker.py`
  4. Generate `examples.jsonl` and `chunked_examples.jsonl`
  5. Implement `offline/trace_runner.py`
  6. Generate `traces.jsonl`
  7. Implement `offline/metrics.py` + `offline/label_chunks.py`
  8. Generate `labels.jsonl`
  9. Implement `offline/train_evictor.py`
  10. Export `evictor.pt` + `evictor_meta.json`
  11. Add tests and smoke runs

##### 0. Define Code Metadata

1. Create `vllm/sackv/features.py` as the single shared feature-contract file.
2. Define one canonical feature builder in `vllm/sackv/features.py` that returns features in this exact order:
   1. `retrieval_score`
   2. `recent_attention`
   3. `decode_recency_norm`
   4. `chunk_length_norm`
   5. `position_in_ctx`
3. Define normalization constants and feature version metadata in `vllm/sackv/features.py`.
4. Define the main offline transformation chain explicitly:
   - OfflineExample -> ChunkedExample -> TraceBundle -> LabeledChunkRow -> (X, y)
5. Create `offline/schemas.py` and move all offline dataclasses there so all offline stages import the same schema definitions and also before writing pipeline logic:
   - `OfflineExample`
   - `ContextDoc`
   - `ChunkedExample`
   - `TraceBundle`
   - `ChunkTraceSummary`
   - `LabeledChunkRow`
6. Add a schema/version field to every artifact row written by the offline pipeline.
7. Decide and document all span conventions up front:
   - all token spans should use half-open intervals `[start, end)`
   - `token_end_real` = true non-rounded end
   - `token_end` = rounded-up/block-aligned end only if needed for KV ownership
8. Keep a strict separation between:
   - **offline approximation objects** used for trace generation
   - **runtime objects** used during live vLLM serving
9. Make the offline pipeline resumable at each major stage:
   - after normalized examples
   - after chunked examples
   - after traces
   - after labels
   - after training
10. Create `offline/output/run_config.json` to store:
    1. dataset names
    2. sample size
    3. seed
    4. model name
    5. tokenizer name
    6. embedding model name
    7. chunking strategy
    8. prompt template version
    9. attention reduction rule
    10. label threshold
    11. EMA lambda
11. Create `offline/output/failures.jsonl` as the shared failure log for all offline stages.
12. Add `offline/constants.py`
    - `SCHEMA_VERSION`
    - `FEATURE_VERSION`
    - `PROMPT_TEMPLATE_VERSION`
    - `DEFAULT_CHUNK_SIZE`
    - `DEFAULT_LABEL_THRESHOLD`
    - `DEFAULT_EMA_LAMBDA`
13. Artifact generated at this stage:
    1. `offline/output/run_config.json`
    2. `offline/constants.py`

##### 1. Dataset Preparation + Setup

1. Load `musique_s.json` + `wikimqa` dataset inputs from a concrete local data directory, e.g. `offline/data/`.
2. Define the exact expected dataset input paths up front:
   * `offline/data/musique_s.json`
   * `offline/data/wikimqa.json` or the exact WikiMQA filename used in the repo
3. Clarify sampling target:
   * sample  **5,000 total examples across both datasets** , not 5,000 per dataset
4. Define dataset loading behavior:
   * if both datasets are present, load both
   * deduplicate examples before sampling
   * sample deterministically from the combined pool
5. Create `offline/data_utils.py` with one canonical loader function per dataset.
6. Normalize all datasets into one shared schema:
   ```python
   @dataclass  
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
7. Define `source_split` explicitly as the dataset partition or source grouping, e.g.:
   * `"train"`
   * `"validation"`
   * `"test"`
   * `"unknown"` if unavailable
8. Define `source_file` explicitly as optional provenance metadata storing the original local file path or filename the example came from.
9. Assign deterministic `example_id`s so splits and resuming are stable.
10. Add deterministic sampling by:
    * seed
    * dataset name
    * example_id sorting
11. Create `offline/prompt_template.py` as a **versioned stub only** for this section.
12. In `offline/prompt_template.py`, define:
    * `PROMPT_TEMPLATE_VERSION`
    * optional placeholfder renderer / stub function
13. Do **not** implement full prompt assembly in this section; full prompt construction belongs later in chunking / prompt assembly.
14. Insert `prompt_template_version` into every `OfflineExample` at dataset-prep time.
15. Deduplicate examples by `example_id` before sampling.
16. Strip empty or whitespace-only contexts before saving normalized examples.
17. Skip or log examples with zero valid contexts to `offline/output/failures.jsonl`.
18. Add dataset validation checks:
    * query must be non-empty
    * answers must exist
    * at least one context must exist
    * every context must have `doc_id` and `text`
19. Save the sampled normalized examples to disk before any inference, for example:
    * `offline/output/examples.jsonl`
20. Add a canonical prompt-template definition file at `offline/prompt_template.py` or `offline/templates.py`.
21. Version the prompt template and include `prompt_template_version` in every `OfflineExample`.
22. Deduplicate examples by `example_id` before sampling.
23. Strip empty or whitespace-only contexts before saving normalized examples.
24. Skip or log examples with zero valid contexts to `offline/output/failures.jsonl`.
25. Save normalized examples with metadata fields:
    * `example_id`
    * `dataset`
    * `source_split`
    * `prompt_template_version`
    * `schema_version`
26. Add logging for:
    * total examples loaded per dataset
    * total examples after deduplication
    * total dropped due to schema issues
    * total dropped due to empty contexts
    * final sampled count overall
    * final sampled count per dataset
27. Create `tests/sackv/fixtures/cacheblend_sample.json` as a tiny deterministic fixture for smoke tests.
28. Artifact generated at this stage:
    * `offline/output/examples.jsonl`
    * `offline/output/failures.jsonl` for dataset-stage failures

##### 2. Perform chunking on retrieved documents
- The offline wrapper may enrich chunk metadata for analysis and artifact generation, but it must not change the serving-time chunk semantics produced by the shared runtime chunker.
1. Reuse `vllm/sackv/chunker.py` for both offline and online so chunking logic does not drift.
2. Keep the **runtime** `ChunkMeta` minimal and unchanged unless there is a strong online need.
3. Rename `token_end` in offline artifacts to something less ambiguous if possible:
	- `token_end_real`
	- `token_end_block_aligned`
4. Do **not** add offline-only fields directly to the runtime `ChunkMeta` in the live serving path.
5. Create a thin offline wrapper module, e.g. `offline/chunk_pipeline.py`, to adapt the shared runtime chunker output into richer offline artifacts.
6. Define a **real prompt layout contract** in this section before computing any `context_token_offset`.
7. Extend `offline/prompt_template.py` from a stub into a minimal concrete prompt builder for offline chunking only.
8. Define the exact prompt layout used for offline chunking, for example:
    1. system prompt
    2. context header
    3. concatenated retrieved contexts
    4. question header
    5. user query
9.  Compute `context_token_offset` only after the prompt layout is concretely defined and tokenized.
10. Run `SemanticChunker` (all 3 strategies). Compute `retrieval_score = cosine_sim(embed(chunk), embed(query))` via `sentence-transformers/all-MiniLM-L6-v2`.
11. Keep runtime `ChunkMeta` fields aligned with the live path, e.g.:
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
12. Introduce a separate **offline chunk record** inside `offline/schemas.py` for richer offline-only metadata, for example:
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
13. Define one explicit offline chunker interface:
	```python
	chunked_example = semantic_chunk_offline(  
	    example=offline_example,  
	    strategy="fixed" | "retrieval" | "paragraph",  
	    tokenizer=tokenizer,  
	    embed_model=embed_model,  
	)
	```
14. Return a structured object, not just `ChunkMap`, for example:
	```python
	@dataclass  
	class ChunkedExample:  
		example_id: str  
		strategy: str  
		prompt: str  
		input_ids: list[int]  
		context_token_offset: int  
		total_context_tokens: int  
		runtime_chunk_map: dict[int, ChunkMeta]  
		offline_chunks: list[OfflineChunkRecord]  
		prompt_template_version: str
	```
15. Treat renamed span fields as **offline-schema-only**:
	- `token_end_real`
	- `token_end_block_aligned`
16. Do **not** rename runtime `token_end` inside `vllm/sackv/chunker.py` if that would cause drift from the live path.
17. Preserve raw chunk text only in the offline chunk record, not in runtime `ChunkMeta`.
18. Be explicit that runtime chunk spans are the serving contract, while offline chunk spans may include richer debugging and alignment fields.
19. Add one implementation step to compute and store both:
	- `context_relative_start`, `context_relative_end`
	- `prompt_relative_start`, `prompt_relative_end`
20. Save intermediate chunking output for debugging:
	- `offline/output/chunked_examples.jsonl`
21. Reuse the current runtime retrieval-score behavior from `vllm/sackv/chunker.py`; if it already normalizes cosine similarity to `[0,1]`, keep that as the offline contract and record the normalization rule in offline metadata.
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

###### Semantic Chunker

- operates before prefill and converts the RAG prompt into chunk-aligned spans such as paragraph-based, retrieval-unit-aligned, or fixed-size chunks; this produces the chunk metadata used downstream
- Before Chunking we have:

```python
request = {  
"system_prompt": "...",  
"retrieved_contexts": [doc1, doc2, doc3],  
"user_query": "..."  
}
```

- Output is a list of chunks:

```python
class ChunkMeta: 
	chunk_id: int 
	token_start: int 
	token_end: int # block-aligned (rounded up to nearest block_size=16) 
	token_end_real: int # pre-rounding; used by Aggregator for attention slicing 
	doc_id: str 
	retrieval_score: float # cosine_sim(embed(chunk), embed(query)); range [0,1] 
	recent_attention: float # EMA of per-chunk mean attention; init 0.0 (updated by P2) 
	decode_recency: int # monotonic counter; incremented by P2 every decode step 
	chunk_length: int # token_end_real - token_start 
	position_in_ctx: float # token_start / total_context_tokens; range [0,1] 
	blocks: List[int] # physical KV block IDs owned by this chunk
```

```python
# ChunkMap: chunk_id → ChunkMeta (retrieval_score via cosine similarity)
ChunkMap = {
    1: {
        "token_start": 0,
        "token_end": 180,
        "doc_id": "wiki_42",
        "retrieval_score": 0.91
    },
    2: {
        "token_start": 181,
        "token_end": 290,
        "doc_id": "wiki_07",
        "retrieval_score": 0.43
    },
    3: {
        "token_start": 291,
        "token_end": 510,
        "doc_id": "wiki_15",
        "retrieval_score": 0.78
    }
}
```

1. Content Extractor

   - Separate the parts of the request that are chunkable from the parts that are not (the system prompt, the user query, scaffolding text like “Use the following context…”)

   ```python
   request = {  
   "system_prompt": "...",  
   "retrieved_contexts": [doc1, doc2, doc3],  
   "user_query": "..."  
   }
   ```

   - becomes:

   ```python
   chunkable_contexts = [  
   {"doc_id": "wiki_42", "text": "..."},  
   {"doc_id": "wiki_07", "text": "..."},  
   {"doc_id": "wiki_15", "text": "..."}  
   ]
   ```
2. Strategy Selector

   - This component determines which splitter to apply.

   1. Paragraph-based Chunking Strategy (primary)
      - Split on `\n\n` / sentence boundaries. Variable chunk sizes (~50–300 tokens).
      - **Best expected accuracy.**
      - Strength
        - keeps semantically coherent units
        - easy to interpret
      - Weakness
        - paragraph lengths can vary a lot
        - some paragraphs may be too long or too short
   2. Retrieval-unit aligned Chunking Strategy (Ablation)
      - Chunk = RAG passage boundaries.
      - Highest signal quality — but requires retriever metadata.
      - Strength
        - preserves retrieval semantics exactly
        - simplest alignment with retrieval score
      - Weakness
        - chunk granularity depends on retriever design
        - may be too coarse or too uneven
   3. Fixed-size window Chunking Strategy (Baseline)
      - Fixed N tokens per chunk (default 256).
      - **Control condition** — isolates chunking vs. eviction quality.
      - Strength
        - uniform size
        - easier to analyze
        - easier to compare across examples
      - Weakness
        - may cut through semantic boundaries
        - can separate related facts across windows
3. Boundary Builder / Segmenter

   - This is the component that actually slices text into chunks.
   - raw retrieved text → list of chunk text spans
4. Chunk Object Builder

   - Wrap each chunk text span into a structured object.
5. Embedding + Retrieval Score Computer

   - Assign a semantic relevance score to each chunk.

   ```python
   chunk = {  
   "chunk_id": 1,  
   "doc_id": "wiki_42",  
   "text": "...",  
   "retrieval_score": 0.91  
   }
   ```
6. Prompt Assembler

   - Assemble the final full prompt while preserving where each chunk appears.
   - Output is a prompt plus a mapping between chunks and their prompt offsets

   ```python
   System: You are a QA assistant.  

   Context:  
   [Chunk 1 text]  
   [Chunk 2 text]  
   [Chunk 3 text]  

   Question:  
   Who was connected to event B in location C?
   ```
7. Token Span Aligner

   - Map each chunk to a token interval in the tokenized prompt.
   - Chunk gets its token span:

   ```python
   ChunkMeta = {  
   "chunk_id": 1,  
   "doc_id": "wiki_42",  
   "token_start": 0,  
   "token_end": 180,  
   "retrieval_score": 0.91  
   }
   ```
8. ChunkMap Builder

   - Create the request-attached lookup table(ChunkMap) used downstream.
9. Runtime Metadata Initializer

   - the chunker may also initialize runtime fields to default values.

##### 3. The trace extractor produces a dataset of observations
- This stage turns **offline decode behavior** into **training data about chunk usefulness**.
- The trace runner consumes **`ChunkedExample` artifacts from Section 2**, not raw dataset examples.
- The goal of this stage is to observe, for each chunk in a chunked prompt, **how much the model attends to that chunk over time during generation**.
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
        - `strategy`
        - `prompt`
        - `input_ids`
        - `context_token_offset`
        - `total_context_tokens`
        - `runtime_chunk_map`
        - `offline_chunks`
        - `prompt_template_version`
5. Create `offline/trace_runner.py` with a `TransformersTraceRunner` that is explicitly marked as an **offline approximation** used only for:
    - trace extraction
    - chunk-level observation generation
    - later label construction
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
    - use one fixed decoding configuration for trace generation
    - recommended v1 default:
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
9. Define the **token-level attention input** at each decode step ttt:
    - the runner extracts attention for the newly generated token over all prior prompt/generation positions
    - denote this as:
    A(t)∈RL×H×StA^{(t)} \in \mathbb{R}^{L \times H \times S_t}A(t)∈RL×H×St​
    where:
    - LLL = number of layers
    - HHH = number of heads
    - StS_tSt​ = current sequence length available to attend over at step ttt
10. Define the exact **attention reduction rule** for v1:
    - use **last-layer attention only**
    - average across heads
    - exclude non-context tokens before chunk aggregation:
        - system prompt tokens
        - question/user query tokens
        - scaffolding tokens outside retrieved-context region
    - reduce token-level attention to a chunk-level scalar using **mean attention over the chunk’s token span**
11. Define the chunk-level attention computation explicitly:
    - if chunk ccc owns token positions TcT_cTc​, then:
    mean_attnc(t)=1∣Tc∣∑j∈Tcattnj(t)\mathrm{mean\_attn}_c^{(t)} = \frac{1}{|T_c|}\sum_{j \in T_c} \mathrm{attn}_j^{(t)}mean_attnc(t)​=∣Tc​∣1​j∈Tc​∑​attnj(t)​
12. Define the per-step summary updates:
    - `recent_attention` is updated using an EMA:
    recent_attentionc←λ⋅recent_attentionc+(1−λ)⋅mean_attnc(t)\mathrm{recent\_attention}_c \leftarrow \lambda \cdot \mathrm{recent\_attention}_c + (1-\lambda)\cdot \mathrm{mean\_attn}_c^{(t)}recent_attentionc​←λ⋅recent_attentionc​+(1−λ)⋅mean_attnc(t)​
    - `decode_recency` is updated based on whether the chunk received non-trivial attention at the current decode step
    - define one fixed epsilon threshold for “non-trivial attention”
13. Create a helper in `offline/trace_runner.py` to convert token-level attentions into chunk-level observations using:
	- `runtime_chunk_map`
	- `offline_chunks`
	- `context_token_offset`
14. Define the **output artifact contract** for this stage:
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
15. Save one `TraceBundle` row per chunked example to:
	- `offline/output/traces.jsonl`
16. Define what the “observation dataset” contains:
	- one row per `ChunkedExample`
	- each row contains:
	    - baseline generation metadata
	    - one `ChunkTraceSummary` per chunk
	- each `ChunkTraceSummary` contains chunk-level signals aggregated over all decode steps
17. Store raw decode settings in every trace artifact:
	- `max_new_tokens`
	- `temperature`
	- `top_k`
	- `top_p`
	- `greedy`
18. Store the final baseline answer text and, if available, generated token ids.
19. Optionally store baseline QA score against reference answers if computed at this stage.
20. Add sanity checks:
	- every chunk in `runtime_chunk_map` must appear exactly once in `chunk_summaries`
	- chunk ids in `chunk_summaries` must match the chunked input artifact
	- `generation_steps_observed` must match the number of decode steps actually run
	- all chunk-level curves must have the same length for a given example
21. Add a debug mode that dumps one fully traced example:
	- prompt text
	- tokenized prompt
	- chunk spans
	- per-step token attention slices for the context region
	- per-step chunk attention table
	- recent-attention evolution
	- decode-recency evolution
	- final generated answer
22. Artifact generated at this stage:
	- `offline/output/traces.jsonl`
	- `offline/output/debug_example/trace.json`
	- `offline/output/failures.jsonl` for trace-stage failures

###### [[LLM Trace]]

- shows **how the model used each chunk during decoding**, i.e. which were actually used during generation
- it adds **decode-time behavioral evidence** on top of retrieval-time relevance.

```python
trace_row = {  
    "chunk_id": 1,  
    "retrieval_score": 0.91,  
    "mean_attention_over_steps": ...,  # summary of how much this chunk was attended to overall during generation.
    "recent_attention_curve": [...],  # time series showing chunk attention over decode steps.
    "decode_recency_curve": [...],  # A measure of how recently the chunk was used.
    "ground_truth_output": "..."  # The full-cache output or reference answer used later when comparing leave-one-out results.
}
```

###### Trace Extractor

1. Inference Runner

   - Runs the model with the full prompt, no semantic eviction, ordinary decode
   - Its job is to produce the baseline generation.
2. Attention Hook / Recorder

   - Hooks into the decode loop and captures attention information per step.

   1. At decode step t, attention from the current token to prior tokens can be represented as: $A^{(t)}\in\mathbb{R}^{L\times H\times S_t}$
      - where $L$ = numbers of layers
      - $H$ = number of heads
      - $S_{t}$ = current context length at step t
3. Chunk-Level Aggregator

   - Uses the chunk map to convert token-level attention into chunk-level summaries.

   1. Then these token-level scores are aggregated into chunk-level means. If chunk c owns token positions $T_{c}$, then a simple chunk attention signal could be: $\mathrm{mean~attn}_c^{(t)}=\frac{1}{|T_c|}\sum_{j\in T_c}\mathrm{attn}_j^{(t)}$
   2. Then it stores curves or rolling summaries like mean attention, EMA attention, recency since last attended

##### 4. Produce labels indicating if a chunk is needed or not for each chunk within a training example

- This stage converts chunk-level trace observations into **supervised training rows** for the evictor MLP.
- The unit of supervision is **one chunk instance inside one example**.
- This stage runs **leave-one-out ablations offline** and measures whether removing a chunk hurts answer quality enough to mark it as needed.
1. Define the **source of truth for gold answers**:
    - the labeler must load `OfflineExample` by `example_id`
    - do **not** duplicate answers into `ChunkedExample`
    - `ChunkedExample` provides prompt/chunk structure
    - `TraceBundle` provides baseline trace features
    - `OfflineExample` provides `answers`
2. Define the stage inputs explicitly:
    - `ChunkedExample`
    - `TraceBundle`
    - `OfflineExample` loaded by `example_id`
3. Create `offline/metrics.py` for shared scoring utilities, especially QA F1.
4. Define the exact QA F1 behavior in `offline/metrics.py`:
    - normalization rules
    - handling multiple gold answers
    - score against all references and take the max F1
    - baseline and ablated outputs must use the same metric implementation
5. Define the ablation procedure:
    - for each chunk in the example:
        1. reconstruct the prompt from the **remaining chunks**
        2. keep system prompt unchanged
        3. keep question/user query unchanged
        4. preserve remaining chunk order
    - do **not** remove chunk text by raw substring slicing from the prompt
    - use prompt reconstruction through `offline/prompt_template.py`
6. Define the scoring rule explicitly as **absolute F1 drop**: ΔF1c=F1full−F1without c\Delta F1_c = F1_{\mathrm{full}} - F1_{\mathrm{without\ }c}ΔF1c​=F1full​−F1without c​
	- label `needed = 1` if: ΔF1c>0.20\Delta F1_c > 0.20ΔF1c​>0.20
	- this is **absolute drop**, not relative percentage drop
7. Define behavior when baseline F1 is zero:
    - compute `baseline_f1` against reference answers first
    - if `baseline_f1 == 0`:
        - do not assign a hard label
        - mark the chunk row with:
            - `label_source = "skip"`
            - `skip_reason = "baseline_zero"`
    - exclude these rows from supervised training
8. Create `offline/label_chunks.py` as a separate module from trace generation.
9. Update `offline/schemas.py` in this stage so `LabeledChunkRow` matches the actual output contract for labeling.
10. Define the labeled-row schema explicitly:
	```python
	@dataclass  
	class LabeledChunkRow:  
	    schema_version: str  
	    example_id: str  
	    dataset: str  
	    strategy: str  
	    chunk_id: int  
	    features: list[float]  
	    raw_features: dict[str, float]  
	    baseline_f1: float  
	    ablated_f1: float | None  
	    f1_drop: float | None  
	    label: int | None  
	    label_source: str           # "ablation" | "skip" | "fallback"  
	    skip_reason: str | None     # e.g. "baseline_zero", "ablation_failed"
	```
11. Build features using the shared feature helper from `vllm/sackv/features.py`, not duplicated logic in the labeler.
	1. Store both:
	- `raw_features`
	- normalized `features` so debugging and parity checks remain possible.
12. For each chunk, store ablation metadata:
	- `baseline_f1`
	- `ablated_f1`
	- `f1_drop`
	- `label`
	- `label_source`
	- `skip_reason`
13. Save one labeled row per chunk to:
	- `offline/output/labels.jsonl`
14. Add validation:
	- every traced chunk must produce one labeled row
	- skipped rows must still be written with `label=None`
	- only rows with `label_source="ablation"` and non-null labels are used for training
15. Add skip/failure handling:
	- if ablated rerun fails, write a row with:
	    - `label_source = "skip"` or `"fallback"`
	    - `skip_reason = "ablation_failed"`
	- log the failure to `offline/output/failures.jsonl`
16. Track labeling stats:
	- total chunk rows
	- usable labeled rows
	- skipped rows
	- skipped due to `baseline_zero`
	- skipped due to ablation failure
	- label balance among usable rows
17. Save per-strategy aggregate stats to:
	- `offline/output/label_stats.json`
18. Add a debug artifact showing one baseline answer and one ablated answer side-by-side:
	- `offline/output/debug_example/labeling.json`
19. Artifact generated at this stage:
	- `offline/output/labels.jsonl`
	- `offline/output/label_stats.json`
	- `offline/output/debug_example/labeling.json`
	- `offline/output/failures.jsonl` for labeling failures

###### Semantic Labeler

- decides whether a chunk was actually important enough to keep.
- It takes:
  - the full-cache output
  - the chunk map
  - the recorded traces
  - one chunk at a time removed from the prompt/cache
- Pipeline
  1. run full inference with all chunks
  2. remove one chunk c
  3. rerun inference
  4. compare output quality
  5. assign label 1 if performance drop is large
- output is a binary supervised dataset:

```python
labeled_example = {  # This is one supervised row for one chunk.
    "features": [  
        retrieval_score,  
        recent_attention,  
        decode_recency_norm,  
        chunk_length_norm,  
        position_in_ctx  
    ],  
    "label": 1  # needed  
}
```

1. Baseline Output Manager
   - This is the “gold baseline” for the example.
   - Stores:
     - full prompt
     - full-cache output
     - evaluation target / reference answer
2. Ablation Generator
   - Creates one modified prompt per chunk so if there are n chunks, this produces n leave-one-out variants.
   - The labeler runs a leave-one-out test:
     1. remove chunk c
     2. rerun inference
     3. compare the new answer to the full-cache answer
3. Re-Inference Runner
   - Runs the model again for each leave-one-out prompt.
   - This is expensive, which is why it belongs offline.
4. Output Comparator
   - Compares the leave-one-out answer against the baseline/reference using a quality metric such as F1.
   - $\Delta F1_c=F1_{\mathrm{full}}-F1_{\mathrm{without~}c}$
     - if $\Delta F1_c$ is large enough (greater than 20%), the chunk is labeled "needed"
5. Threshold Labeler
   - Applies a rule like: $\mathrm{label}_c=\begin{cases}1&\mathrm{if}\Delta F1_c>0.20\\0&\mathrm{otherwise}&\end{cases}$

##### 5. Now the project trains a small classifier that predicts whether a chunk is needed.

- This stage trains the offline evictor MLP using **usable labeled rows only**.
- Input rows come from `labels.jsonl`.
- Only rows with:
    - `label_source = "ablation"`
    - `label is not None`  
    - are used for supervised training.
1. Keep `vllm/sackv/mlp_model.py` unchanged for v1 unless there is a strong reason to modify the architecture.
2. Because the current model ends with **Sigmoid**, use **`BCELoss`** for training.
3. Do **not** switch to `BCEWithLogitsLoss` unless Sigmoid is removed from the model.
4. Create `offline/train_evictor.py` as the orchestration entry point.
5. Make `offline/train_evictor.py` import the shared feature builder and normalization contract from `vllm/sackv/features.py`.
6. Load only usable labeled rows from `offline/output/labels.jsonl`:
    - `label_source == "ablation"`
    - `label is not None`
7. Build the supervised matrices: X∈RN×5,y∈{0,1}NX \in \mathbb{R}^{N \times 5}, \quad y \in \{0,1\}^NX∈RN×5,y∈{0,1}N
	- where each row is one chunk instance from one example
8. Split train/validation by **`example_id`**, never by chunk row.
9. Use the same run seed already stored in `offline/output/run_config.json` for split generation.
10. If `offline/output/splits.json` already exists, reuse it rather than resampling a new split.
11. If `splits.json` does not exist, create it once and persist it before training starts.
12. Save split assignment to:
	- `offline/output/splits.json`
13. Use the standard v1 split:
	- 80% train
	- 20% validation
14. Define the training loss explicitly:
	- `BCELoss`
15. Use an optimizer such as Adam.
16. Add early stopping on validation loss.
17. Save the **best checkpoint only**, not just the final epoch.
18. Save label-balance statistics and chunk-count distribution in training metrics.
19. Save confusion matrix and a few false-positive / false-negative examples in metrics artifacts if feasible.
20. Log at least:
	- train loss
	- validation loss
	- precision
	- recall
	- F1
	- ROC-AUC if useful
21. Save a training report to:
	- `offline/output/metrics.json`
22. Save the trained model to:
	- `offline/output/evictor.pt`
23. Save export metadata to:
	- `offline/output/evictor_meta.json`
24. Include the following fields in `evictor_meta.json`:
	- `input_dim = 5`
	- feature order
	- normalization constants
	- feature version
	- schema version
	- strategy
	- prompt template version
	- attention reduction rule
	- trace model name
	- tokenizer name
	- decode config
25. Add a runtime-load validation step after export to confirm `evictor.pt` can be loaded by the online `SemanticEvictor` without shape mismatch.
26. Add CLI stages to `offline/train_evictor.py`:
	- `prepare-data`
	- `trace`
	- `label`
	- `train`
	- `all`
27. Artifact generated at this stage:
	- `offline/output/splits.json`
	- `offline/output/metrics.json`
	- `offline/output/evictor.pt`
	- `offline/output/evictor_meta.json`
	- `offline/output/failures.jsonl` for training/export failures

###### MLP Trainer

- learns a function that maps chunk features to needed probability
- Takes in a matrix of features and labels: $X\in\mathbb{R}^{N\times5},\quad y\in\{0,1\}^N$
  - each row being one chunk from one training example
- Output is a frozen model file, like `evictor.pt`, that maps a 5-dimensional chunk feature vector to a utility / needed probability. The important point is that deployment no longer needs heavy training-time logic; it only needs a cheap forward pass through this tiny MLP.

1. MLP Model Definition
   ![[MLP model architecture.png]]
2. Dataset Builder
   - Collect all labeled chunk rows across all examples into matrices: $X\in\mathbb{R}^{N\times5},\quad y\in\{0,1\}^N$
   - Each row is one chunk instance.
3. Feature Preprocessor
   - Applies any normalization needed, such as min-max scaling, z-score normalization, keeping normalized features in [0,1][0,1][0,1]
4. Train / Validation Split
   - Splits chunk rows into:
     - train set
     - validation set
     - maybe test set
   - Ideally split by **top-level example**, not randomly by chunk, so chunks from the same prompt don’t leak across splits.
5. Loss + Optimizer
   - $\mathcal{L}=-\left[y\log\hat{p}+(1-y)\log(1-\hat{p})\right]$
6. Evaluation / Calibration
   - Checks:
     - validation loss
     - precision / recall
     - threshold choice
     - maybe calibration of output probabilities
   - This matters because at inference time the score is used for ranking chunks.
7. Exporter
   - Saves the frozen model file, e.g. `evictor.pt`.

##### 6. Testing + Smoke Validation

1. Create `tests/sackv/test_feature_utils.py` to verify offline and runtime feature vectors match exactly.
2. Create `tests/sackv/test_offline_pipeline.py` for:
   - dataset normalization
   - chunk offset correctness
   - trace generation shape/coverage
   - label row completeness
   - export/load of `evictor.pt`
3. Add a one-example smoke test command to `README.md`.
4. Add a ten-example end-to-end smoke test command to `README.md`.
5. Add `.gitignore` entries for:
   - `offline/output/`
   - `offline/data/`
6. local model checkpoints
7. Artifacts verified at this stage:
   - `offline/output/examples.jsonl`
   - `offline/output/chunked_examples.jsonl`
   - `offline/output/traces.jsonl`
   - `offline/output/labels.jsonl`
   - `offline/output/evictor.pt`
   - `offline/output/evictor_meta.json`

##### File Map

- Files to create:
  - `offline/schemas.py`
  - `offline/data_utils.py`
  - `offline/prompt_template.py` or `offline/templates.py`
  - `offline/trace_runner.py`
  - `offline/label_chunks.py`
  - `offline/metrics.py`
  - `offline/train_evictor.py`
  - `vllm/sackv/features.py`
  - `tests/sackv/test_feature_utils.py`
  - `tests/sackv/test_offline_pipeline.py`
  - Files to modify:
  - `vllm/sackv/chunker.py`
  - `vllm/sackv/mlp_model.py`
  - `vllm/sackv/evictor.py`
  - `README.md`
  - `.gitignore`

##### Artifact Flow

1. `examples.jsonl` is produced by dataset preparation and consumed by chunking.
2. `chunked_examples.jsonl` is produced by chunking and consumed by trace extraction and labeling.
3. `traces.jsonl` is produced by trace extraction and consumed by labeling and training.
4. `labels.jsonl` is produced by labeling and consumed by training.
5. `splits.json` is produced before training and consumed by training/evaluation.
6. `evictor.pt` and `evictor_meta.json` are produced by training and consumed by online runtime.
7. `failures.jsonl` is appended to by every stage and used for debugging.
8. `run_config.json` is produced at pipeline start and referenced by all later stages.

#### 1. RAG retrieval

##### 1. First, context is retrieved from the RAG databases.

```python
retrieved_contexts = [
    {
        "doc_id": "wiki_42",
        "text": "Passage about person A and event B...",
        "retrieval_score": 0.91
    },
    {
        "doc_id": "wiki_07",
        "text": "Passage about location C...",
        "retrieval_score": 0.43
    },
    {
        "doc_id": "wiki_15",
        "text": "Passage about relationship between B and C...",
        "retrieval_score": 0.78
    }
]
query = "Who was connected to event B in location C?"
```

#### 2. Ingestion

##### 1. Semantic Chunker takes the retrieved RAG prompt and divides only the **retrieved context region** into semantic chunks

- The architecture explicitly says the system prompt and user query are not chunked/evicted, while retrieved passages are chunked. (Is this a valid consideration? Doesn't the system prompt and user query still provide important context on how the attention scores for each retrieved chunks token vectors get? If KV blocks with the system prompt and user query are removed wouldn't those affect how related chunks are semantically scored?)

#### 3. Prefill

- Now the full prompt is tokenized and run through the model as usual. SACKV does not change the main transformer math here; it adds semantic ownership metadata to the cache created during prefill.

##### 1. Generate KV Matrices

###### vLLM Prefill Engine

1. Take in prompt as a token sequence:

```python
input_ids = [s_1, s_2, ..., s_S]
```

2. output logits for the next token after the prompt + K and V tensors for every prompt token, layer, and head

- What is the design/ components of the vLLM Prefill Engine?

##### 2. Map Chunks to KV Blocks

1. Take in KV Cache Blocks and map to chunks

###### Chunk-Aware Block Manager

- the main vLLM fork: it extends each KV block with a `chunk_id` and keeps a registry of `ChunkMeta`, including span boundaries, retrieval score, recent attention, recency, and the list of owned blocks
- What are the logical blocks and what is meant by vLLM would only care about mapping logical blocks to physical blocks?
- A standard block might become:

```python
KVCacheBlock = {
    "block_id": 17,
    "ref_count": 1,
    "chunk_id": 2
}
```

- And the manager stores something like:

```python
ChunkMeta = {
    "chunk_id": 2,
    "token_start": 181,
    "token_end": 290,
    "doc_id": "wiki_07",
    "retrieval_score": 0.43,
    "recent_attention": 0.0,
    "decode_recency": 0,
    "chunk_length": 109,
    "position_in_ctx": 181 / total_ctx_tokens,
    "blocks": [17, 18, 19]
}
```

- What is the design/ components of the Chunk-Aware Block Manager?

#### 4. Decode Loop

- every newly generated token attends over the cache. SACKV uses those attention weights as evidence about which retrieved chunks are currently useful.
- The decode loop is not only generating the next token, but also producing a live signal about cache usefulness. When budget is still safe, decode continues normally. When usage exceeds the threshold, SACKV pauses long enough to rank chunks and reclaim space by evicting complete low-value chunks

##### 1. Create new token QKV blocks and update token-level attention weights over all prior tokens

- Attention Forward Pass: vLLM FlashAttention kernel runs normally.

###### vLLM Attention Kernel

- What is the design/ components of the vLLM Attention Kernel?

##### 2. Calculate chunk attention

- At decode step t, you have attention over token positions + a ChunkMap that tells which token positions belong to which chunk
- AttentionAggregator.update() Reads ChunkMap and updates recent_attention + decode_recency. **No deletions happen here.**

###### Chunk Semantic Ownership Table - Is this the same as ChunkMap?

```python
token_to_chunk = {  
0: None, # system  
1: None, # system  
...  
50: 1,  
51: 1,  
...  
180: 1,  
181: 2,  
...  
}
```

2. Attention Aggregator produces recent Attention score

```python
ChunkMeta[2] = {
    ...
    "recent_attention": 0.14,
    "decode_recency": 37
}
```

###### Attention Aggregator

- runs during decode and converts token-level attention into chunk-level utility signals using a running EMA-style summary
- Takes in
- $\mathrm{mean_{attn\_this\_step}}[c]=\frac{1}{|T_{c}|}\sum_{j\in T_{c}}\alpha_{j}$
- $\text{recent}_{\text{attention}}[c] = \lambda \cdot \text{recent}_{\text{attention}}[c] + (1 - \lambda) \cdot \text{mean}_{\text{attn\_this\_step}}[c]$
- What is the design/ components of the Attention Aggregator?

#### 5. Eviction

- Use a threshold-triggered batch eviction strategy: after each decode step, check cache usage; if it exceeds the threshold, rank chunks and evict the lowest-utility ones in a batch.

##### 1. Use Semantic Evictor to compute needed probability for each chunk during Eviction time

1. At eviction time, each chunk gets turned into a feature vector

```python
features[chunk_id] = [
    retrieval_score,
    recent_attention,
    decode_recency_norm,
    chunk_length_norm,
    position_in_ctx
]
```

2. The lowest-utility chunks are selected until enough cache space would be freed.

###### Semantic Evictor

- a frozen MLP trained offline to predict whether a chunk is “needed”; when memory pressure rises, it ranks chunks by utility and selects low-utility chunks for batch eviction.
- $u_c=\mathrm{MLP}(f_c)$
- Rank the chunks: $u_{(1)}\leq u_{(2)}\leq\cdots\leq u_{(n)}$
- What is the design/ components of the Semantic Evictor?

##### 2. Chunk-Aware Block Manager uses semantic ownership table to free KV Blocks linked to chunks

- Budget check + eviction: May delete entries from ChunkMap. Always runs after aggregator update — never before.

###### Chunk-Aware Block Manager

- It already has:

```python
chunk_id -> [block_0, block_1, ..., block_k]
```

- So for an evicted chunk:

```python
chunk_2.blocks = [17, 18, 19]
```

- What is the design/ components of the Chunk-Aware Block Manager?

##### 3. Loop or continue decoding process

- The cache usage drops below the target band, and decode resumes.
- So the system loops:
  - decode
  - aggregate attention
  - check budget
  - maybe evict
  - continue decoding
