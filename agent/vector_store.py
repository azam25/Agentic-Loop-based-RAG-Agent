"""A minimal FAISS vector store saved to disk.

We store two things side by side:
  - index.faiss : the FAISS index of embedding vectors (for fast search)
  - chunks.pkl  : the original text chunks + metadata, in the same order

Searching returns the stored text chunks for the closest vectors.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np

from .config import get_config
from .llm_client import embed


@dataclass
class Chunk:
    """A piece of a document plus where it came from."""
    text: str
    source: str


class VectorStore:
    """Wraps a FAISS index and the matching list of text chunks."""

    def __init__(self) -> None:
        cfg = get_config()
        self.index_dir = cfg.index_path
        self.index_file = self.index_dir / "index.faiss"
        self.chunks_file = self.index_dir / "chunks.pkl"
        self.index: faiss.Index | None = None
        self.chunks: List[Chunk] = []

    # ---------- building ----------

    def build(self, chunks: List[Chunk]) -> int:
        """Embed all chunks and build a fresh index from scratch.

        Returns the embedding dimension of the built index.
        """
        if not chunks:
            raise ValueError("No chunks to index. Add documents to the data/ folder.")

        vectors = embed([c.text for c in chunks])
        matrix = np.array(vectors, dtype="float32")
        # Normalize so inner-product search == cosine similarity.
        faiss.normalize_L2(matrix)

        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        self.index = index
        self.chunks = chunks
        self.save()
        return int(matrix.shape[1])

    # ---------- persistence ----------

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))
        with open(self.chunks_file, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self) -> bool:
        """Load index from disk. Returns False if nothing was saved yet."""
        if not self.index_file.exists() or not self.chunks_file.exists():
            return False
        self.index = faiss.read_index(str(self.index_file))
        with open(self.chunks_file, "rb") as f:
            self.chunks = pickle.load(f)
        return True

    # ---------- searching ----------

    def search(self, query: str, top_k: int | None = None) -> List[Chunk]:
        """Return the `top_k` chunks most similar to the query."""
        if self.index is None and not self.load():
            raise RuntimeError("Index not built. Run ingestion first (POST /ingest).")

        k = top_k or get_config().retrieval.top_k
        query_vec = np.array(embed([query]), dtype="float32")
        faiss.normalize_L2(query_vec)

        scores, ids = self.index.search(query_vec, k)
        results: List[Chunk] = []
        for idx in ids[0]:
            if 0 <= idx < len(self.chunks):
                results.append(self.chunks[idx])
        return results


# Module-level singleton reused across requests.
_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
        _store.load()  # best-effort; may be empty until first ingest
    return _store
