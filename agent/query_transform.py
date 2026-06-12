"""Query transformation for better retrieval.

Two complementary techniques:

  1. decompose_query()   -> split a multi-part question into focused
     sub-queries so each fact (e.g. "name" and "location") gets its own
     retrieval pass instead of competing in one blended search.

  2. reformulate_query() -> a GROUNDED "step-back". Instead of producing an
     abstract meta-question (which never matches document text), it rewrites
     the query with alternative keywords/synonyms that are likely to appear
     verbatim in the source documents.
"""

from __future__ import annotations

from typing import List

from .llm_client import chat

# --------------------------------------------------------------------------
# 1) Decomposition
# --------------------------------------------------------------------------

DECOMPOSE_SYSTEM = (
    "You break a user's question into the minimal set of focused search "
    "queries needed to find the answer inside a document. If the question "
    "asks about several distinct facts (for example 'customer name and "
    "locations'), output ONE short keyword-style query per fact. If it is "
    "already a single simple question, output just that one query. "
    "Keep each query short and concrete (the kind of wording that appears in "
    "documents). Return each query on its own line. No numbering, no bullets, "
    "no preamble."
)


def _clean_lines(raw: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for line in raw.splitlines():
        q = line.strip().lstrip("-•*0123456789. \t").strip()
        if q and q.lower() not in seen:
            out.append(q)
            seen.add(q.lower())
    return out


def decompose_query(query: str, max_queries: int = 4) -> List[str]:
    """Return focused sub-queries. Always includes at least the original."""
    raw = chat(query, system=DECOMPOSE_SYSTEM, temperature=0.0)
    queries = _clean_lines(raw)[:max_queries]
    if query not in queries:
        queries = [query] + queries
    return queries or [query]


# --------------------------------------------------------------------------
# 2) Grounded reformulation (the improved "step-back")
# --------------------------------------------------------------------------

REFORMULATE_SYSTEM = (
    "You rewrite a search query to improve document retrieval. Produce a "
    "SINGLE alternative phrasing using different keywords and synonyms that "
    "are likely to appear verbatim in a business or technical document. "
    "Stay concrete and on-topic — do NOT turn it into an abstract, generic, "
    "or 'how is this typically done' question. Return ONLY the rewritten "
    "query, with no preamble."
)


def reformulate_query(query: str, level: int = 0) -> str:
    """Rewrite `query` with alternative wording to widen recall.

    Higher `level` widens the wording slightly (synonyms / related terms)
    while staying grounded in the document's likely vocabulary.
    """
    prompt = f"Original query: {query}\nRewritten query:"
    if level > 0:
        prompt = (
            f"Original query: {query}\n"
            "Rewrite using broader related terms (synonyms, related concepts) "
            "but keep it concrete. Rewritten query:"
        )
    return chat(prompt, system=REFORMULATE_SYSTEM, temperature=0.0).strip()


# Backwards-compatible alias: older code/imports used step_back_question().
def step_back_question(query: str, level: int = 0) -> str:
    return reformulate_query(query, level=level)
