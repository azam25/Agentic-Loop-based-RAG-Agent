"""Load documents from the data/ folder, split them, and build the index.

Supported file types: .txt, .md, .pdf
Run this once after dropping files into data/ (the Flask /ingest endpoint
calls `ingest()` for you).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from pypdf import PdfReader
from werkzeug.utils import secure_filename

from .config import get_config
from .vector_store import Chunk, get_store

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def save_uploads(files: Iterable) -> List[str]:
    """Save uploaded files (Werkzeug FileStorage objects) into the data/ folder.

    Only files with a supported extension are kept. Returns the list of
    filenames that were actually saved.
    """
    cfg = get_config()
    data_dir = cfg.data_path
    data_dir.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []
    for storage in files:
        if not storage or not getattr(storage, "filename", ""):
            continue
        name = secure_filename(storage.filename)
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        storage.save(str(data_dir / name))
        saved.append(name)
    return saved


def _read_file(path: Path) -> str:
    """Return the plain-text content of a supported file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _split_text(text: str, source: str) -> List[Chunk]:
    """Split text into overlapping chunks for better retrieval recall."""
    cfg = get_config().retrieval
    size, overlap = cfg.chunk_size, cfg.chunk_overlap

    chunks: List[Chunk] = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + size
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source))
        # Step forward, leaving an overlap so context isn't cut mid-thought.
        start += max(size - overlap, 1)
    return chunks


def ingest() -> dict:
    """Read every supported file in data/, chunk it, and rebuild the index.

    Returns a status dict that also contains an ordered list of ``steps`` so a
    UI can show exactly what happened under the hood (scan -> read -> chunk ->
    embed -> index).
    """
    cfg = get_config()
    data_dir = cfg.data_path
    data_dir.mkdir(parents=True, exist_ok=True)

    steps: List[dict] = []

    # Step 1: scan the data folder.
    candidates = [
        p for p in sorted(data_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    steps.append({
        "name": "Scan knowledge base",
        "detail": f"Found {len(candidates)} supported file(s) in '{cfg.retrieval.data_dir}/'.",
    })

    if not candidates:
        return {
            "status": "empty",
            "message": f"No supported documents found in {data_dir}. "
                       f"Add .txt/.md/.pdf files and try again.",
            "files": [],
            "chunks": 0,
            "steps": steps,
        }

    # Step 2: read & extract text from each file.
    all_chunks: List[Chunk] = []
    files_processed: List[str] = []
    per_file: List[str] = []
    for path in candidates:
        text = _read_file(path)
        file_chunks = _split_text(text, source=path.name)
        all_chunks.extend(file_chunks)
        files_processed.append(path.name)
        per_file.append(f"{path.name} ({len(file_chunks)} chunks)")

    steps.append({
        "name": "Read & extract text",
        "detail": "Extracted text from: " + ", ".join(per_file) + ".",
    })

    # Step 3: split into overlapping chunks (already done above; report config).
    steps.append({
        "name": "Split into chunks",
        "detail": f"Created {len(all_chunks)} chunks "
                  f"(size {cfg.retrieval.chunk_size} chars, "
                  f"overlap {cfg.retrieval.chunk_overlap}).",
    })

    if not all_chunks:
        return {
            "status": "empty",
            "message": f"No text could be extracted from {data_dir}.",
            "files": files_processed,
            "chunks": 0,
            "steps": steps,
        }

    # Step 4 + 5: embed every chunk and build the FAISS index.
    dim = get_store().build(all_chunks)
    steps.append({
        "name": "Generate embeddings",
        "detail": f"Embedded {len(all_chunks)} chunks with "
                  f"'{cfg.embeddings.model}' (vector dim {dim}).",
    })
    steps.append({
        "name": "Build vector index",
        "detail": f"Built FAISS cosine index over {len(all_chunks)} vectors. "
                  f"Saved to '{cfg.retrieval.index_dir}/'.",
    })

    return {
        "status": "ok",
        "files": files_processed,
        "chunks": len(all_chunks),
        "steps": steps,
    }
