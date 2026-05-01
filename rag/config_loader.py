"""Load rag/config.json. Used for CLIENT_ID, TENANT_ID (ingest), GROQ_API_KEY, and optional Microsoft web auth."""
import json
import os
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config() -> dict:
    """Load config.json. Returns {} if file is missing."""
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)



def get_groq_api_key() -> str | None:
    """GROQ_API_KEY from config.json or from environment (used for chat: compression + answer)."""
    config = load_config()
    key = config.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    return key or None


def get_supermemory_api_key() -> str | None:
    """SUPERMEMORY_API_KEY from config.json or environment (used for retrieval via SuperMemory)."""
    config = load_config()
    key = config.get("SUPERMEMORY_API_KEY") or os.environ.get("SUPERMEMORY_API_KEY")
    return key or None


def auth_microsoft_enabled() -> bool:
    """Microsoft sign-in required for /query when True (config or AUTH_MICROSOFT_ENABLED env)."""
    env = os.environ.get("AUTH_MICROSOFT_ENABLED", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    config = load_config()
    return bool(config.get("AUTH_MICROSOFT_ENABLED"))


def get_azure_tenant_id() -> str | None:
    return (os.environ.get("AZURE_TENANT_ID") or load_config().get("TENANT_ID") or "").strip() or None


def get_azure_client_id() -> str | None:
    return (os.environ.get("AZURE_CLIENT_ID") or load_config().get("CLIENT_ID") or "").strip() or None


def get_azure_redirect_uri() -> str | None:
    """MSAL redirect (and post-logout) URI when the SPA URL is not fixed. Set per deploy.

    Env: AZURE_REDIRECT_URI or MSAL_REDIRECT_URI.
    Config: MSAL_REDIRECT_URI or AZURE_REDIRECT_URI (optional keys).
    If unset, the browser uses the current page URL (previous behavior).
    Must exactly match an entry under the Azure app's SPA redirect URIs.
    """
    config = load_config()
    u = (
        os.environ.get("AZURE_REDIRECT_URI")
        or os.environ.get("MSAL_REDIRECT_URI")
        or config.get("MSAL_REDIRECT_URI")
        or config.get("AZURE_REDIRECT_URI")
        or ""
    )
    u = str(u).strip()
    return u or None
