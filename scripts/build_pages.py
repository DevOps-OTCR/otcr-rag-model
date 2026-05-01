"""Generate docs/index.html for GitHub Pages from rag/static/index.html.

Sets the meta[name="api-base"] content to the deployed backend URL so the
Pages frontend talks to your hosted FastAPI (Render, etc.) instead of trying
to call relative paths that don't exist on Pages.

Usage:
    python scripts/build_pages.py https://your-backend.onrender.com
    # or
    API_BASE=https://your-backend.onrender.com python scripts/build_pages.py
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = REPO_ROOT / "rag" / "static" / "index.html"
OUT_DIR = REPO_ROOT / "docs"
OUT = OUT_DIR / "index.html"


def main() -> int:
    api_base = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("API_BASE", "")).strip().rstrip("/")
    if not api_base:
        print("error: pass the backend URL, e.g. https://your-app.onrender.com", file=sys.stderr)
        return 2

    if not SOURCE.exists():
        print(f"error: source not found: {SOURCE}", file=sys.stderr)
        return 1

    html = SOURCE.read_text(encoding="utf-8")
    new_html, n = re.subn(
        r'(<meta\s+name="api-base"\s+content=")[^"]*(")',
        lambda m: f"{m.group(1)}{api_base}{m.group(2)}",
        html,
        count=1,
    )
    if n != 1:
        print('error: meta[name="api-base"] not found in source', file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(new_html, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO_ROOT)} (api-base={api_base})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
