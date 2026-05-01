"""
FastAPI server: RAG query API for integration + optional web UI.
Run: python -m rag.api   or   uvicorn rag.api:app --reload --port 8000

Render: python -m rag.render_serve   (uses $PORT, avoids importing heavy ML at import time)

Integration: use POST /v1/query (or POST /query). Enable CORS if calling from another origin.
Docs: http://localhost:8000/docs
"""
import logging
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from groq import Groq

from rag.auth_microsoft import require_microsoft_bearer
from rag.config_loader import (
    auth_microsoft_enabled,
    get_azure_client_id,
    get_azure_redirect_uri,
    get_azure_tenant_id,
    get_groq_api_key,
    get_supermemory_api_key,
)
from rag.index_io import CHUNKS_META_PATH, EMBEDDINGS_PATH, INDEX_CONFIG_PATH, load_index

logger = logging.getLogger(__name__)

def _index_file_status() -> dict[str, Any]:
    paths = {
        "embeddings.npy": EMBEDDINGS_PATH,
        "chunks_meta.json": CHUNKS_META_PATH,
        "index_config.json": INDEX_CONFIG_PATH,
    }
    out: dict[str, Any] = {"files": {}, "missing_files": []}
    for name, p in paths.items():
        if p.exists():
            try:
                out["files"][name] = {"exists": True, "size_bytes": p.stat().st_size}
            except OSError:
                out["files"][name] = {"exists": True}
        else:
            out["files"][name] = {"exists": False}
            out["missing_files"].append(name)
    return out


app = FastAPI(
    title="RAG Document Q&A API",
    description="Query your indexed documents. Answers are grounded in docs only; citations include source links.",
    version="1.0.0",
)

# Allow other apps (e.g. frontends, other services) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_embeddings: np.ndarray | None = None
_chunks: list[dict] | None = None
_config: dict | None = None
_embedding_model = None
_groq_client: Groq | None = None
_supermemory_api_key: str | None = None

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


# --- Request/Response models (for /docs and integration) ---

class QueryRequest(BaseModel):
    question: str = Field(..., description="Question to answer from the document index")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to use for the answer")
    candidate_k: int = Field(20, ge=1, le=100, description="Candidate chunks before reranking")
    file_type: str | None = Field(None, description="Filter by file extension (e.g. pdf, docx)")
    source_contains: str | None = Field(None, description="Filter by source path substring")


class CitationOut(BaseModel):
    source_path: str
    source_url: str | None = None
    chunk_id: str
    file_type: str | None
    pages: list


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]


def _ensure_embedding_model() -> None:
    """Load sentence-transformers on first use so HTTP server can bind before heavy imports."""
    global _embedding_model
    if _embedding_model is not None or _config is None:
        return
    try:
        from rag.query import get_embedding_model

        _embedding_model = get_embedding_model(_config)
    except Exception:
        logger.exception("Failed to load embedding model")
        _embedding_model = None


def _run_rag_query(req: QueryRequest) -> QueryResponse:
    if _groq_client is None:
        return QueryResponse(
            answer="Groq API key required (config or env). Set GROQ_API_KEY.",
            citations=[],
        )

    # SuperMemory path: use their API for retrieval, Groq for generation
    if _supermemory_api_key:
        from rag.query import run_query_supermemory

        result: dict[str, Any] = run_query_supermemory(
            req.question,
            _groq_client,
            _supermemory_api_key,
            top_k=req.top_k,
        )
    else:
        # Local index fallback
        if _embeddings is None or _chunks is None or _config is None:
            return QueryResponse(
                answer="Index not loaded. Run build_index first (python -m rag.build_index).",
                citations=[],
            )
        _ensure_embedding_model()
        if _embedding_model is None:
            return QueryResponse(
                answer="Embedding model failed to load (memory, disk, or dependency error). Check Render logs.",
                citations=[],
            )
        from rag.query import run_query

        result = run_query(
            req.question,
            _embeddings,
            _chunks,
            _config,
            _embedding_model,
            _groq_client,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            file_type=req.file_type,
            source_contains=req.source_contains,
        )

    citations_out = [
        CitationOut(
            source_path=c.get("source_path", "unknown"),
            source_url=c.get("source_url") or None,
            chunk_id=c.get("chunk_id", ""),
            file_type=c.get("file_type"),
            pages=c.get("pages") or [],
        )
        for c in result["citations"]
    ]
    return QueryResponse(answer=result["answer"], citations=citations_out)


# --- API v1 (for integration: stable paths) ---

v1 = FastAPI(title="RAG API v1", description="Stable endpoints for integration.")

@v1.get("/health", tags=["health"])
def v1_health() -> dict[str, Any]:
    """Health check. Returns index status for integration."""
    using_supermemory = bool(_supermemory_api_key)
    index_loaded = _embeddings is not None and _chunks is not None
    ready = _groq_client is not None and (using_supermemory or index_loaded)
    return {
        "status": "ok",
        "ready": ready,
        "retrieval": "supermemory" if using_supermemory else "local",
        "index_loaded": index_loaded,
        "index_files": _index_file_status(),
    }


@v1.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    dependencies=[Depends(require_microsoft_bearer)],
)
def v1_query(req: QueryRequest) -> QueryResponse:
    """Ask a question. Returns answer and citations (source_path, source_url, chunk_id, pages)."""
    return _run_rag_query(req)


# --- Root endpoints (backward compatible) ---

@app.on_event("startup")
def startup() -> None:
    global _embeddings, _chunks, _config, _embedding_model, _groq_client, _supermemory_api_key
    _embedding_model = None
    _supermemory_api_key = get_supermemory_api_key()
    if _supermemory_api_key:
        logger.info("SuperMemory API key found — using SuperMemory for retrieval")
    else:
        try:
            _embeddings, _chunks, _config = load_index()
        except FileNotFoundError:
            _embeddings, _chunks, _config = None, None, None
        except Exception:
            logger.exception("load_index failed")
            _embeddings, _chunks, _config = None, None, None
    groq_key = get_groq_api_key()
    _groq_client = Groq(api_key=groq_key) if groq_key else None
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok", **{k: str(v) for k, v in _index_file_status()["files"].items()}}


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    dependencies=[Depends(require_microsoft_bearer)],
)
def query(req: QueryRequest) -> QueryResponse:
    return _run_rag_query(req)


# Mount v1 under /v1
app.mount("/v1", v1)


@app.get("/auth/msal-config", tags=["auth"])
def msal_config() -> dict[str, Any]:
    """Public config for the web UI (MSAL). Does not expose secrets."""
    return {
        "authMicrosoftEnabled": auth_microsoft_enabled(),
        "tenantId": get_azure_tenant_id() or "",
        "clientId": get_azure_client_id() or "",
        "redirectUri": get_azure_redirect_uri() or "",
    }


@app.get("/", response_model=None)
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse("UI not found. Add static/index.html", status_code=404)
    return FileResponse(index_path)


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)


if __name__ == "__main__":
    main()
