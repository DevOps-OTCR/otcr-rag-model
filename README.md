# RAG Model

Ingest files from OneDrive → chunk → push into SuperMemory → query. Answers are grounded only in your documents, with citations. FastAPI server provides a CLI, web UI, and a stable JSON API for integration.

## Architecture
```mermaid
flowchart LR
    subgraph Ingest
        M365[M365] --> Auth[Auth] --> List[List] --> DL[Download] --> Parse[Parse] --> Chunk[Chunk] --> SM[(SuperMemory)]
    end
    subgraph Query
        Q[Question] --> SM --> Ctx[Context] --> LLM[Groq LLM] --> A[Answer + citations]
    end
```

Chunks are processed and indexed in SuperMemory; the API queries SuperMemory at runtime and Groq generates the answer.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r rag/requirements.txt
```

**Config:** Copy `rag/config.example.json` → `rag/config.json` and fill in:

| Key | Required | Purpose |
|---|---|---|
| `CLIENT_ID`, `TENANT_ID` | yes | [Azure Portal](https://portal.azure.com) → App registrations. Scopes: `User.Read`, `Files.Read.All`, `Sites.Read.All`. Used for ingest and (when enabled) Microsoft sign-in. |
| `GROQ_API_KEY` | yes | [console.groq.com](https://console.groq.com). Used for the answer LLM. |
| `SUPERMEMORY_API_KEY` | yes | Retrieval backend. |
| `AUTH_MICROSOFT_ENABLED` | optional | When `true`, `/query` and `/v1/query` require a Microsoft bearer token. |
| `MSAL_REDIRECT_URI` | optional | Override the SPA redirect URI (must match an Azure SPA redirect entry). |

`config.json` is gitignored. Every key can also be supplied via environment variable (same name), plus `ALLOWED_EMAIL_DOMAINS` (comma-separated) to restrict who can call the API when Microsoft auth is on.

## Run (from repo root)

1. **Ingest** (OneDrive → chunks → SuperMemory):
   `python -m rag.ingest`
2. **Query**
   - CLI: `python -m rag.query "Your question?"`
   - API + UI: `python -m rag.api` → open http://localhost:8000

Re-run ingest when you want to refresh the document snapshot.

## Using the API

Start the server from the repo root:

```bash
python -m rag.api
# or: uvicorn rag.api:app --reload --port 8000
```

- **Web UI:** http://localhost:8000
- **Interactive docs:** http://localhost:8000/docs
- **MSAL config (for the UI):** GET `/auth/msal-config`

### Query endpoint (for integration)

**POST** `/v1/query` (stable) or **POST** `/query`

When `AUTH_MICROSOFT_ENABLED` is true, send `Authorization: Bearer <ms-id-token>`.

**Request (JSON):**
```json
{
  "question": "Your question here",
  "top_k": 5,
  "candidate_k": 20,
  "file_type": null,
  "source_contains": null
}
```

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | Required. Question to answer from the index. |
| `top_k` | int | Chunks used for the answer (default 5, 1–20). |
| `candidate_k` | int | Candidates before rerank (default 20, 1–100). |
| `file_type` | string \| null | Filter by extension, e.g. `"pdf"`, `"docx"`. |
| `source_contains` | string \| null | Filter by source path substring. |

**Response (JSON):**
```json
{
  "answer": "Answer text grounded in the documents...",
  "citations": [
    {
      "source_path": "/path/to/file.pdf",
      "source_url": "https://...",
      "chunk_id": "abc_0001",
      "file_type": "pdf",
      "pages": [1, 2]
    }
  ]
}
```

- `source_url` is the OneDrive/SharePoint link when available (from ingest).
- If SuperMemory or Groq isn't configured, `answer` will be an error message and `citations` will be `[]`.

**Example (curl):**
```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the remote work policy?"}'
```

**Health:** **GET** `/v1/health` returns
```json
{"status":"ok","ready":true,"retrieval":"supermemory"}
```
CORS is enabled so other origins can call the API.

## Project layout

```
otcr-rag-model/
├─ README.md
├─ .gitignore
└─ rag/
   ├─ __init__.py
   ├─ ingest.py            # M365 auth, download, parse, chunk
   ├─ query.py             # retrieval + answer (CLI + core logic)
   ├─ api.py               # FastAPI app, web UI, /v1 mount
   ├─ render_serve.py      # uvicorn entrypoint for Render (binds 0.0.0.0:$PORT)
   ├─ config_loader.py     # reads config.json + env
   ├─ auth_microsoft.py    # validates Entra ID bearer tokens
   ├─ config.example.json  # template (copy to config.json, gitignored)
   ├─ requirements.txt
   ├─ static/              # web UI assets (index.html, images)
   ├─ downloads/           # raw files from M365 (gitignored)
   └─ output/              # local chunk artifacts (gitignored)
```

## Hosting (Render)

- **Build:** `pip install -r rag/requirements.txt`
- **Start:** `python -m rag.render_serve`
  (binds `0.0.0.0` to the `PORT` Render sets.)
- **Env:** `GROQ_API_KEY` and `SUPERMEMORY_API_KEY`. Optionally `AUTH_MICROSOFT_ENABLED` + `AZURE_TENANT_ID` + `AZURE_CLIENT_ID` + `MSAL_REDIRECT_URI` (lock down `/query`), and `ALLOWED_EMAIL_DOMAINS`.
- Alternative start: `python -m uvicorn rag.api:app --host 0.0.0.0 --port $PORT`

## Hosting the frontend on GitHub Pages

The FastAPI server already serves the UI at `/`. If you want a separate public frontend on GitHub Pages talking to your Render-hosted backend:

1. **Generate `docs/index.html`** pointing at your backend:
   ```bash
   python scripts/build_pages.py https://your-app.onrender.com
   ```
   This copies `rag/static/index.html` to `docs/index.html` and sets the `<meta name="api-base">` so all `fetch(...)` and asset URLs resolve to your backend.
2. **Commit and push** `docs/index.html` and `docs/.nojekyll`.
3. **Enable Pages:** repo Settings → Pages → Source = `Deploy from a branch`, Branch = `main` / `/docs`.
4. **Add the Pages URL** (`https://<user>.github.io/<repo>/`) as a SPA redirect URI in your Azure app registration, and set `MSAL_REDIRECT_URI` on the backend to the same value. Re-run `build_pages.py` and re-deploy whenever the URL changes.
5. **CORS** is already `*` on the backend, so cross-origin fetches from Pages work out of the box.

Re-run the build script anytime you change `rag/static/index.html` so the Pages copy stays in sync.

## Security

`.gitignore` excludes `rag/config.json`, `certs/`, `*.pem`/`*.key`/`*.crt`, `.env*`, Python caches, and the local `rag/output/` artifacts. Never commit credentials or TLS private keys. If a secret was ever committed by mistake, rotate it immediately.
