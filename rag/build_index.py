"""
Build embedding index from chunks using local sentence-transformers (no OpenAI).
Run: python -m rag.build_index   or   python rag/build_index.py
"""
import json
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_INPUT = BASE_DIR / "output" / "chunks.jsonl"
CHUNKS_FALLBACK = BASE_DIR / "chunks.jsonl"  # use processed chunks.jsonl in rag/ if output/ missing
EMBEDDINGS_PATH = BASE_DIR / "output" / "embeddings.npy"
CHUNKS_META_PATH = BASE_DIR / "output" / "chunks_meta.json"
INDEX_CONFIG_PATH = BASE_DIR / "output" / "index_config.json"
EMBEDDINGS_PARTIAL_PATH = BASE_DIR / "output" / "embeddings.partial.npy"

# Local model: no API key, runs on your machine
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256  # increase (e.g. 512) for faster runs if you have enough RAM


def load_chunks(path: Path) -> List[dict]:
    """Load JSONL; supports records that span multiple lines (e.g. text with embedded newlines)."""
    chunks = []
    buffer = ""
    max_buffer_lines = 500  # safety: skip malformed if > this many lines
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            buffer += line
            if buffer.strip():
                try:
                    obj = json.loads(buffer)
                    chunks.append(obj)
                    buffer = ""
                except json.JSONDecodeError as e:
                    if "Unterminated string" in str(e) or "Expecting" in str(e):
                        if buffer.count("\n") > max_buffer_lines:
                            buffer = ""
                        continue
                    raise
    if buffer.strip():
        try:
            chunks.append(json.loads(buffer))
        except json.JSONDecodeError:
            pass
    return chunks


def main() -> None:
    path = CHUNKS_INPUT if CHUNKS_INPUT.exists() else (CHUNKS_FALLBACK if CHUNKS_FALLBACK.exists() else None)
    if path is None:
        raise FileNotFoundError(
            f"Chunks file not found. Put chunks.jsonl in rag/output/ or rag/ (e.g. {CHUNKS_FALLBACK})"
        )
    print(f"Loading chunks from {path}")
    chunks = load_chunks(path)
    if not chunks:
        raise ValueError("No chunks found in chunks.jsonl")

    texts = [c["text"] for c in chunks]
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    if EMBEDDINGS_PARTIAL_PATH.exists():
        EMBEDDINGS_PARTIAL_PATH.unlink()

    meta = [
        {
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "chunk_index": c["chunk_index"],
            "text": c["text"],
            "metadata": c.get("metadata", {}),
        }
        for c in chunks
    ]
    with open(CHUNKS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    with open(INDEX_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "embedding_model": EMBEDDING_MODEL,
                "num_chunks": len(chunks),
                "embedding_dim": int(embeddings.shape[1]),
            },
            f,
            indent=2,
        )

    print(f"Saved embeddings to {EMBEDDINGS_PATH}")
    print(f"Saved chunk metadata to {CHUNKS_META_PATH}")
    print(f"Saved index config to {INDEX_CONFIG_PATH}")


if __name__ == "__main__":
    main()
