"""Thin wrapper around the OpenAI-compatible client.

Both chat completion and embeddings go through your custom server, using
the base_url / model names from config.yaml. Keeping this in one place
means the rest of the code never imports the openai SDK directly.
"""

from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Callable, List, TypeVar

from openai import OpenAI, RateLimitError

from .config import get_config

T = TypeVar("T")

# Fallback wait (seconds) when the server doesn't tell us how long to back off.
_DEFAULT_RATE_LIMIT_WAIT = 5.0


def _retry_after_seconds(exc: RateLimitError) -> float:
    """Best-effort parse of how long to wait from a 429 error.

    The server reports the delay in its message (e.g. "try again in 1.25
    seconds"); fall back to a default if we can't find it.
    """
    match = re.search(r"try again in ([\d.]+)\s*s", str(exc))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return _DEFAULT_RATE_LIMIT_WAIT


def _with_rate_limit_retry(call: Callable[[], T]) -> T:
    """Run `call`, waiting and retrying when the server returns 429.

    The agentic loop makes many calls in quick succession and can exceed the
    server's tokens-per-minute budget. We honor the server's requested wait
    (plus a small buffer) so a transient rate limit doesn't fail the request.
    """
    cfg = get_config()
    attempts = cfg.llm.max_retries + 1
    for attempt in range(attempts):
        try:
            return call()
        except RateLimitError as exc:
            if attempt == attempts - 1:
                raise
            time.sleep(_retry_after_seconds(exc) + 0.5)
    # Unreachable, but keeps type checkers happy.
    raise RuntimeError("retry loop exited unexpectedly")


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    """Create (once) an OpenAI client pointed at your custom server.

    `max_retries` lets the SDK transparently retry transient failures
    (429 rate limits, 5xx, connection drops) with exponential backoff, and
    `timeout` bounds how long any single request can hang.
    """
    cfg = get_config()
    return OpenAI(
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        max_retries=cfg.llm.max_retries,
        timeout=cfg.llm.timeout,
    )


def chat(prompt: str, system: str | None = None, temperature: float | None = None) -> str:
    """Send a single-turn prompt to the LLM and return the text reply."""
    cfg = get_config()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = _with_rate_limit_retry(lambda: _client().chat.completions.create(
        model=cfg.llm.model,
        messages=messages,
        temperature=cfg.llm.temperature if temperature is None else temperature,
        max_tokens=cfg.llm.max_tokens,
    ))
    return (response.choices[0].message.content or "").strip()


def embed(texts: List[str]) -> List[List[float]]:
    """Turn a list of texts into embedding vectors via the custom server.

    Requests are split into batches (embeddings.batch_size in config.yaml) so
    we never exceed the server's maximum allowed batch size.
    """
    cfg = get_config()
    batch_size = max(1, cfg.embeddings.batch_size)
    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = _with_rate_limit_retry(
            lambda b=batch: _client().embeddings.create(model=cfg.embeddings.model, input=b)
        )
        # Preserve input order within and across batches.
        vectors.extend(item.embedding for item in response.data)
    return vectors
