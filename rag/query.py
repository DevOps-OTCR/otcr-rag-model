"""
Retrieval + answer generation over the built index. CLI and core logic for the API.
- Embeddings: local sentence-transformers (same model as build_index), OR SuperMemory API.
- Chat: Groq only — light model for context compression, heavy for answer.
"""
import argparse
import json
import logging
import re
from typing import Any, List, Tuple

import numpy as np
import requests as http_requests
from groq import Groq
from sentence_transformers import SentenceTransformer

from rag.config_loader import get_groq_api_key, get_supermemory_api_key
from rag.index_io import load_index

logger = logging.getLogger(__name__)

# Groq: light for compression, heavy for answer
GROQ_LIGHT_MODEL = "llama-3.1-8b-instant"
GROQ_HEAVY_MODEL = "llama-3.3-70b-versatile"
DEFAULT_COMPRESSION_MAX_TOKENS = 700

REFUSAL_MESSAGE = (
    "I cannot answer this. The information is not present in the indexed documents."
)

SYSTEM_PROMPT = """You are a retrieval QA assistant for OTCR Consulting at the University of Illinois Urbana-Champaign. You answer only from the provided context so members can find policies, past work, and organizational knowledge.

RULES:
- Answer ONLY using the provided context chunks. Do not use any external or general knowledge.
- Every factual claim in your answer must be directly supported by the context.
- If the answer is not in the context, respond with exactly: "I cannot answer this. The information is not present in the provided documents."
- Do not speculate, infer beyond the text, or add information not in the context.
- When you cite information, reference the source (e.g. "According to [Source: filename]" or "[Source: filename, chunk N]").
- Be concise and accurate. Prioritize traceability and correctness over completeness."""

OTCR_ORG_CONTEXT = ""


def get_embedding_model(config: dict) -> SentenceTransformer:
    """Load the same sentence-transformers model used at index build time."""
    name = config.get("embedding_model") or "sentence-transformers/all-MiniLM-L6-v2"
    return SentenceTransformer(name)


def cosine_top_k(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec) + 1e-12
    doc_norms = np.linalg.norm(doc_vecs, axis=1) + 1e-12
    scores = (doc_vecs @ query_vec) / (doc_norms * query_norm)
    return np.argsort(-scores)[:k]


def _query_terms(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 2]


def rerank(query: str, retrieved: List[dict]) -> List[dict]:
    terms = set(_query_terms(query))
    if not terms:
        return retrieved

    scored = []
    for item in retrieved:
        txt = (item.get("text") or "").lower()
        if not txt:
            scored.append((0.0, item))
            continue
        match_count = sum(1 for t in terms if t in txt)
        lexical_score = match_count / max(len(terms), 1)
        scored.append((lexical_score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored]


def build_context(retrieved: List[dict]) -> str:
    blocks = []
    for i, item in enumerate(retrieved, start=1):
        source = item.get("metadata", {}).get("source_path", "unknown")
        text = item.get("text", "")
        blocks.append(f"[Chunk {i}] Source: {source}\n{text}")
    return "\n\n".join(blocks)


def build_citations(retrieved: List[dict]) -> List[dict]:
    return [
        {
            "source_path": item.get("metadata", {}).get("source_path", "unknown"),
            "source_url": item.get("metadata", {}).get("source_url") or "",
            "chunk_id": item.get("chunk_id", ""),
            "file_type": item.get("metadata", {}).get("file_type"),
            "pages": item.get("metadata", {}).get("pages") or [],
        }
        for item in retrieved
    ]


SUPERMEMORY_SEARCH_URL = "https://api.supermemory.ai/v3/search"


def supermemory_search(api_key: str, query: str, limit: int = 10) -> List[dict]:
    """Call SuperMemory /v3/search and return a list of chunk dicts compatible with build_context."""
    resp = http_requests.post(
        SUPERMEMORY_SEARCH_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"q": query, "limit": limit, "rerank": True, "onlyMatchingChunks": False},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    retrieved: List[dict] = []
    for doc in data.get("results", []):
        doc_title = doc.get("title") or "unknown"
        doc_meta = doc.get("metadata") or {}
        for chunk in doc.get("chunks", []):
            if not chunk.get("isRelevant", True):
                continue
            retrieved.append({
                "text": chunk.get("content", ""),
                "chunk_id": doc.get("documentId", ""),
                "doc_id": doc.get("documentId", ""),
                "metadata": {
                    "source_path": doc_meta.get("source_path") or doc_title,
                    "source_url": doc_meta.get("source_url") or doc_meta.get("url") or "",
                    "file_type": doc_meta.get("file_type") or "",
                    "pages": doc_meta.get("pages") or [],
                },
            })
    return retrieved


def run_query_supermemory(
    question: str,
    groq_client: Groq,
    supermemory_api_key: str,
    *,
    top_k: int = 5,
    answer_model: str = GROQ_HEAVY_MODEL,
) -> dict[str, Any]:
    """SuperMemory retrieval → single Groq call (no compression step)."""
    try:
        retrieved = supermemory_search(supermemory_api_key, question, limit=top_k)
    except Exception:
        logger.exception("SuperMemory search failed")
        return {"answer": "SuperMemory search failed. Check API key and connectivity.", "citations": []}

    if not retrieved:
        return {"answer": REFUSAL_MESSAGE, "citations": []}

    context = build_context(retrieved)
    full_context = OTCR_ORG_CONTEXT.strip() + "\n\n" + context
    user_prompt = f"Question: {question}\n\nContext:\n{full_context}"

    response = groq_client.chat.completions.create(
        model=answer_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=2048,
    )
    answer = (response.choices[0].message.content or "").strip()
    citations = build_citations(retrieved)
    return {"answer": answer, "citations": citations}


def run_query(
    question: str,
    embeddings: np.ndarray,
    chunks: List[dict],
    config: dict,
    embedding_model: SentenceTransformer,
    groq_client: Groq,
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    file_type: str | None = None,
    source_contains: str | None = None,
    use_compress_context: bool = True,
    compression_model: str = GROQ_LIGHT_MODEL,
    answer_model: str = GROQ_HEAVY_MODEL,
    compression_max_tokens: int = DEFAULT_COMPRESSION_MAX_TOKENS,
) -> dict[str, Any]:
    query_vec = np.array(embedding_model.encode([question])[0], dtype=np.float32)

    filtered_pairs = []
    for i, chunk in enumerate(chunks):
        meta = chunk.get("metadata", {})
        ft = (meta.get("file_type") or "").lower()
        sp = (meta.get("source_path") or "").lower()
        if file_type and ft != file_type.lower():
            continue
        if source_contains and source_contains.lower() not in sp:
            continue
        filtered_pairs.append((i, chunk))

    if not filtered_pairs:
        return {"answer": REFUSAL_MESSAGE, "citations": []}

    filtered_idxs = [idx for idx, _ in filtered_pairs]
    filtered_vecs = embeddings[filtered_idxs]
    k = min(candidate_k, len(filtered_pairs))
    idxs_local = cosine_top_k(query_vec, filtered_vecs, k)
    candidates = [filtered_pairs[i][1] for i in idxs_local.tolist()]
    reranked = rerank(question, candidates)
    retrieved = reranked[: min(top_k, len(reranked))]

    if not retrieved:
        return {"answer": REFUSAL_MESSAGE, "citations": []}

    context = build_context(retrieved)
    final_context = context

    if use_compress_context:
        final_context = compress_context(
            groq_client=groq_client,
            query=question,
            context=context,
            model=compression_model,
            max_tokens=compression_max_tokens,
        )

    # Prepend OTCR org context so the model can answer "what is OTCR" etc.
    full_context = OTCR_ORG_CONTEXT.strip() + "\n\n" + final_context
    user_prompt = f"Question: {question}\n\nContext:\n{full_context}"

    response = groq_client.chat.completions.create(
        model=answer_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=2048,
    )
    answer = (response.choices[0].message.content or "").strip()
    citations = build_citations(retrieved)
    return {"answer": answer, "citations": citations}


def compress_context(
    groq_client: Groq,
    query: str,
    context: str,
    model: str,
    max_tokens: int,
) -> str:
    compression_system = (
        "You compress retrieval context for QA. Keep only facts needed to answer the query. "
        "Preserve key numbers, names, and source references. Remove repetition and filler."
    )
    compression_user = (
        f"Query: {query}\n\n"
        "Compress the context below into concise bullet points.\n\n"
        f"Context:\n{context}"
    )

    response = groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": compression_system},
            {"role": "user", "content": compression_user},
        ],
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Query RAG index (run after build_index).")
    parser.add_argument("query", type=str, help="User question")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--candidate-k", type=int, default=20, help="Candidate pool before reranking")
    parser.add_argument("--file-type", type=str, default=None, help="Filter by file type (e.g. pdf, docx)")
    parser.add_argument("--source-contains", type=str, default=None, help="Filter by source path substring")
    parser.add_argument("--no-compress", action="store_true", help="Skip light-model compression pass")
    parser.add_argument("--compression-model", type=str, default=GROQ_LIGHT_MODEL)
    parser.add_argument("--answer-model", type=str, default=GROQ_HEAVY_MODEL)
    parser.add_argument("--compression-max-tokens", type=int, default=DEFAULT_COMPRESSION_MAX_TOKENS)
    args = parser.parse_args()

    embeddings, chunks, config = load_index()
    groq_key = get_groq_api_key()
    if not groq_key:
        raise ValueError("GROQ_API_KEY required (config or env). Get a key at console.groq.com")
    embedding_model = get_embedding_model(config)
    groq_client = Groq(api_key=groq_key)

    result = run_query(
        args.query,
        embeddings,
        chunks,
        config,
        embedding_model,
        groq_client,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        file_type=args.file_type,
        source_contains=args.source_contains,
        use_compress_context=not args.no_compress,
        compression_model=args.compression_model,
        answer_model=args.answer_model,
        compression_max_tokens=args.compression_max_tokens,
    )

    print("\nAnswer:\n")
    print(result["answer"])
    print("\nReferences:")
    for c in result["citations"]:
        path = c.get("source_path", "unknown")
        cid = c.get("chunk_id", "")
        pages = c.get("pages") or []
        page_str = f" (pages {pages})" if pages else ""
        print(f"  - {path} | chunk: {cid}{page_str}")


if __name__ == "__main__":
    main()
