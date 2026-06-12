"""Simple client for the Agentic RAG Flask API.

Usage:
    # 1. Build/refresh the index from files in data/
    python client.py ingest

    # 2. Ask a question
    python client.py ask "What is the agentic loop in RAG?"

    # 3. Check the server + LLM settings
    python client.py health

Set a different server URL with the API_URL env var:
    API_URL=http://localhost:5001 python client.py health
"""

from __future__ import annotations

import json
import os
import sys

import requests

# Base URL of the running Flask app (override with the API_URL env var).
API_URL = os.getenv("API_URL", "http://localhost:5001")


def _print(data: dict) -> None:
    """Pretty-print a JSON response."""
    print(json.dumps(data, indent=2, ensure_ascii=False))


def health() -> None:
    """Show server status and the active LLM settings."""
    resp = requests.get(f"{API_URL}/health", timeout=30)
    _print(resp.json())


def ingest() -> None:
    """Build/refresh the FAISS index from the data/ folder."""
    resp = requests.post(f"{API_URL}/ingest", timeout=300)
    _print(resp.json())


def ask(query: str) -> None:
    """Run the agentic loop on a question and print the answer + trace."""
    resp = requests.post(f"{API_URL}/ask", json={"query": query}, timeout=300)
    data = resp.json()

    if "answer" not in data:
        _print(data)  # error payload
        return

    print("\n=== ANSWER ===")
    print(data["answer"])
    print("\n=== SOURCES ===")
    print(", ".join(data.get("sources", [])) or "(none)")
    print(f"\n=== LOOP RAN {data.get('iterations')} ITERATION(S) ===")
    for step in data.get("trace", []):
        print(
            f"  #{step['iteration']} "
            f"step-back: {step['step_back_question']!r} "
            f"(+{step['relevant_chunks_added']} chunks, "
            f"pool={step['context_pool_size']})"
        )


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "health":
        health()
    elif command == "ingest":
        ingest()
    elif command == "ask":
        if len(sys.argv) < 3:
            print('Usage: python client.py ask "your question here"')
            sys.exit(1)
        ask(" ".join(sys.argv[2:]))
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
