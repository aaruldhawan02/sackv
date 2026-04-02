"""Offline prompt builder used for chunking-time alignment.

This prompt layout is intentionally minimal and concrete so the offline
pipeline can compute a deterministic `context_token_offset`.
"""

from __future__ import annotations

from dataclasses import dataclass

from offline.constants import PROMPT_TEMPLATE_VERSION
from offline.schemas import ContextDoc, OfflineExample

OFFLINE_SYSTEM_PROMPT = (
    "You are a question-answering assistant. Use the retrieved context to "
    "answer the question."
)
CONTEXT_HEADER = "Retrieved Context"
QUESTION_HEADER = "Question"
ANSWER_HEADER = "Answer"


@dataclass
class PromptBuildResult:
    """Concrete prompt layout plus alignment metadata for chunking."""

    prompt: str
    input_ids: list[int]
    context_text: str
    context_token_offset: int
    total_context_tokens: int
    rendered_contexts: list[str]
    doc_boundaries: list[tuple[int, int]]
    doc_ids: list[str]


def render_context_doc(doc: ContextDoc, *, merge_title: bool = True) -> str:
    """Render one retrieved context document into the offline prompt."""
    if merge_title and doc.title:
        return f"Title: {doc.title}\n{doc.text}"
    return doc.text


def build_offline_prompt_from_contexts(
    *,
    query: str,
    contexts: list[ContextDoc],
    tokenizer,
    merge_titles: bool = True,
) -> PromptBuildResult:
    """Build the concrete offline prompt from a query plus ordered contexts.

    Prompt layout:
    1. system prompt
    2. context header
    3. concatenated retrieved contexts
    4. question header
    5. user query
    6. answer header
    """
    rendered_contexts = [
        render_context_doc(doc, merge_title=merge_titles) for doc in contexts
    ]
    context_text = ""
    doc_boundaries: list[tuple[int, int]] = []
    doc_ids: list[str] = []

    for doc, rendered_context in zip(contexts, rendered_contexts):
        candidate_context = (
            rendered_context
            if not context_text
            else f"{context_text}\n\n{rendered_context}"
        )
        context_start = len(tokenizer.encode(context_text, add_special_tokens=False))
        context_end = len(
            tokenizer.encode(candidate_context, add_special_tokens=False)
        )
        context_text = candidate_context
        doc_boundaries.append((context_start, context_end))
        doc_ids.append(doc.doc_id)

    prompt_prefix = f"{OFFLINE_SYSTEM_PROMPT}\n\n{CONTEXT_HEADER}:\n"
    prompt_suffix = f"\n\n{QUESTION_HEADER}:\n{query.strip()}\n{ANSWER_HEADER}:"
    prompt = f"{prompt_prefix}{context_text}{prompt_suffix}"
    context_token_offset = len(tokenizer.encode(prompt_prefix, add_special_tokens=False))
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    total_context_tokens = len(tokenizer.encode(context_text, add_special_tokens=False))

    return PromptBuildResult(
        prompt=prompt,
        input_ids=input_ids,
        context_text=context_text,
        context_token_offset=context_token_offset,
        total_context_tokens=total_context_tokens,
        rendered_contexts=rendered_contexts,
        doc_boundaries=doc_boundaries,
        doc_ids=doc_ids,
    )


def build_offline_prompt(
    example: OfflineExample,
    tokenizer,
    *,
    merge_titles: bool = True,
) -> PromptBuildResult:
    """Build the concrete offline prompt and alignment metadata."""
    return build_offline_prompt_from_contexts(
        query=example.query,
        contexts=example.contexts,
        tokenizer=tokenizer,
        merge_titles=merge_titles,
    )
