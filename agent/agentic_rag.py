"""The Agentic RAG loop.

This is the "brain" that ties the pieces together. Each iteration:
  1. Transform   -> generate a step-back (broader) question
  2. Retrieve    -> fetch chunks for BOTH original + step-back queries
  3. Grade       -> keep only relevant chunks (filter)
  4. Accumulate  -> merge into a growing context pool (dedupe)
  5. Reflect     -> if not enough, loop again (stepping back further)
  6. Generate    -> once sufficient (or max iters), answer with citations

The loop stops when the context is sufficient OR max_iterations is hit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .config import get_config
from .grader import grade_relevance, is_sufficient
from .llm_client import chat
from .query_transform import decompose_query, reformulate_query
from .vector_store import Chunk, get_store

NO_ANSWER = "Information is not available in the document."

ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "provided context below. Do not use any outside or prior knowledge. "
    "Read the context carefully and extract the answer even if it is stated "
    "indirectly or spread across multiple passages. If the question has "
    "several parts (for example a name AND a location), answer each part you "
    "can find and only mark the specific missing parts as not found — never "
    "discard the parts you did find. Cite sources inline using their "
    "[source] names. Only if NONE of the question can be answered from the "
    f"context, reply with exactly: \"{NO_ANSWER}\". "
    "Answer should be precise and in very professional format."
)


@dataclass
class AgentState:
    """Shared memory carried through the loop."""
    query: str
    context_pool: List[Chunk] = field(default_factory=list)
    iterations: int = 0
    trace: List[dict] = field(default_factory=list)  # step-by-step log
    answer: str = ""

    def context_texts(self) -> List[str]:
        return [f"[{c.source}] {c.text}" for c in self.context_pool]


def _accumulate(pool: List[Chunk], new: List[Chunk]) -> List[Chunk]:
    """Append new chunks, de-duplicating by text content."""
    seen = {c.text for c in pool}
    for c in new:
        if c.text not in seen:
            pool.append(c)
            seen.add(c.text)
    return pool


def _retrieve_and_grade(queries: List[str], original_query: str) -> tuple[List[Chunk], int]:
    """Retrieve chunks for every query, keep those relevant to the goal.

    All unique candidates are graded in a SINGLE batched LLM call (instead of
    one call per chunk) to stay well under the server's rate limits.

    Returns (relevant_chunks, raw_candidate_count).
    """
    store = get_store()
    candidates: List[Chunk] = []
    seen = set()
    raw_count = 0
    for q in queries:
        for c in store.search(q):
            raw_count += 1
            if c.text in seen:
                continue
            candidates.append(c)
            seen.add(c.text)

    flags = grade_relevance([c.text for c in candidates], original_query)
    relevant = [c for c, keep in zip(candidates, flags) if keep]
    return relevant, raw_count


def run_agent(query: str) -> dict:
    """Execute the full agentic loop and return the answer + a trace."""
    cfg = get_config()
    state = AgentState(query=query)

    # Split a multi-part question into focused sub-queries once up front.
    sub_queries = decompose_query(query)

    while state.iterations < cfg.agent.max_iterations:
        level = state.iterations
        if level == 0:
            # First pass: the original question + each focused sub-query.
            queries = sub_queries
        else:
            # Later passes: grounded reformulations (synonyms / related terms)
            # of every sub-query, widening recall while staying on-topic.
            queries = [reformulate_query(q, level=level) for q in sub_queries]
        label = " | ".join(queries)

        relevant, raw_count = _retrieve_and_grade(queries, query)

        before = len(state.context_pool)
        _accumulate(state.context_pool, relevant)
        added = len(state.context_pool) - before

        state.iterations += 1

        # Reflect: do we have enough to answer confidently?
        sufficient = is_sufficient(state.context_texts(), query)

        state.trace.append({
            "iteration": state.iterations,
            "step_back_question": label,
            "specific_relevant": len(relevant),
            "broad_relevant": raw_count,
            "relevant_chunks_added": added,
            "context_pool_size": len(state.context_pool),
            "sufficient": sufficient,
        })

        if sufficient:
            break

    # Fallback: if the relevance grader discarded every chunk, the context
    # pool is empty even though matching documents may exist. Pull raw chunks
    # for EACH sub-query (skipping the relevance filter) so every facet of a
    # multi-part question still gets real context after max iterations.
    used_fallback = False
    if not state.context_pool:
        raw: List[Chunk] = []
        for q in sub_queries:
            raw.extend(get_store().search(q))
        if raw:
            _accumulate(state.context_pool, raw)
            used_fallback = True
            state.trace.append({
                "iteration": state.iterations,
                "step_back_question": "(fallback) raw chunks for: " + " | ".join(sub_queries),
                "specific_relevant": len(state.context_pool),
                "broad_relevant": len(raw),
                "relevant_chunks_added": len(state.context_pool),
                "context_pool_size": len(state.context_pool),
                "sufficient": False,
            })

    # Generate the final grounded answer from the accumulated context.
    context = "\n\n---\n\n".join(state.context_texts()) or "(no context found)"
    prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    state.answer = chat(prompt, system=ANSWER_SYSTEM)

    return {
        "query": query,
        "answer": state.answer,
        "iterations": state.iterations,
        "used_fallback": used_fallback,
        "sources": sorted({c.source for c in state.context_pool}),
        "trace": state.trace,
    }
