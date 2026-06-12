"""Relevance grading and sufficiency checking.

These two small LLM calls are what make the loop "agentic":
  - grade_relevance(): keep good chunks, drop junk (filter step) — graded in
    ONE batched call instead of one call per chunk to save tokens/requests
  - is_sufficient(): decide whether to answer now or loop again
"""

from __future__ import annotations

import re
from typing import List

from .llm_client import chat

_GRADE_SYSTEM = "You are a strict relevance grader. Answer with only YES or NO."

_BATCH_GRADE_SYSTEM = (
    "You are a strict relevance grader. You are given a question and a "
    "numbered list of document chunks. Return the numbers of ONLY the chunks "
    "that are relevant and useful for answering the question, as a "
    "comma-separated list (for example: 1, 3, 4). If none are relevant, "
    "reply with exactly NONE. Return only the numbers or NONE — no other text."
)


def is_relevant(chunk_text: str, query: str) -> bool:
    """Return True if the chunk is relevant to the query (single-chunk call)."""
    prompt = (
        f"Question: {query}\n\n"
        f"Document chunk:\n{chunk_text}\n\n"
        "Is this chunk relevant and useful for answering the question? "
        "Answer YES or NO."
    )
    return "YES" in chat(prompt, system=_GRADE_SYSTEM, temperature=0.0).upper()


def grade_relevance(chunk_texts: List[str], query: str) -> List[bool]:
    """Grade a list of chunks in a SINGLE LLM call.

    Returns a list of booleans aligned with `chunk_texts`. Batching keeps the
    agentic loop from spending one request per chunk, which previously blew
    past the server's tokens-per-minute limit.
    """
    if not chunk_texts:
        return []

    numbered = "\n\n".join(
        f"[{i + 1}]\n{text}" for i, text in enumerate(chunk_texts)
    )
    prompt = (
        f"Question: {query}\n\n"
        f"Document chunks:\n{numbered}\n\n"
        "Which chunk numbers are relevant and useful for answering the "
        "question? Reply with a comma-separated list of numbers, or NONE."
    )
    reply = chat(prompt, system=_BATCH_GRADE_SYSTEM, temperature=0.0)

    if "NONE" in reply.upper():
        return [False] * len(chunk_texts)

    relevant_ids = {int(n) for n in re.findall(r"\d+", reply)}
    return [(i + 1) in relevant_ids for i in range(len(chunk_texts))]



def is_sufficient(context: List[str], query: str) -> bool:
    """Return True if the accumulated context is enough to answer fully."""
    if not context:
        return False
    joined = "\n\n---\n\n".join(context)
    prompt = (
        f"Question: {query}\n\n"
        f"Accumulated context:\n{joined}\n\n"
        "Can the question be FULLY and confidently answered using ONLY this "
        "context? Answer YES or NO."
    )
    return "YES" in chat(prompt, system=_GRADE_SYSTEM, temperature=0.0).upper()
