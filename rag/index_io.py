"""Load index files only (numpy + json). No sentence-transformers — fast import for web boot."""
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
EMBEDDINGS_PATH = BASE_DIR / "output" / "embeddings.npy"
CHUNKS_META_PATH = BASE_DIR / "output" / "chunks_meta.json"
INDEX_CONFIG_PATH = BASE_DIR / "output" / "index_config.json"


def load_index() -> Tuple[np.ndarray, List[dict], dict]:
    if not EMBEDDINGS_PATH.exists() or not CHUNKS_META_PATH.exists() or not INDEX_CONFIG_PATH.exists():
        raise FileNotFoundError("Index files are missing. Run build_index first (e.g. python -m rag.build_index).")

    embeddings = np.load(EMBEDDINGS_PATH)
    with open(CHUNKS_META_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(INDEX_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return embeddings, chunks, config
