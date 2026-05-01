"""
HTTP server for Render: binds 0.0.0.0:$PORT with proxy-friendly settings.

Start command:
  python -m rag.render_serve
"""
import os

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "rag.api:app",
        host="0.0.0.0",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
