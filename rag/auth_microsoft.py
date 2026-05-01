"""Validate Microsoft Entra ID (Azure AD) ID tokens on API requests."""
from __future__ import annotations

import os
from typing import Annotated, Any

import jwt
from fastapi import Header, HTTPException
from jwt import PyJWKClient

from rag.config_loader import (
    auth_microsoft_enabled,
    get_azure_client_id,
    get_azure_tenant_id,
)

_jwks_clients: dict[str, PyJWKClient] = {}


def _jwks_client(tenant_id: str) -> PyJWKClient:
    if tenant_id not in _jwks_clients:
        url = f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys"
        _jwks_clients[tenant_id] = PyJWKClient(url, cache_keys=True)
    return _jwks_clients[tenant_id]


def decode_and_validate_id_token(token: str) -> dict[str, Any]:
    tenant_id = get_azure_tenant_id()
    client_id = get_azure_client_id()
    if not tenant_id or not client_id:
        raise HTTPException(
            status_code=500,
            detail="Microsoft auth is enabled but TENANT_ID or CLIENT_ID is missing.",
        )
    issuer = f"https://login.microsoftonline.com/{tenant_id}/v2.0"
    jwks = _jwks_client(tenant_id)
    signing_key = jwks.get_signing_key_from_jwt(token)
    try:
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=issuer,
            leeway=60,
        )
    except jwt.ExpiredSignatureError as e:
        raise HTTPException(status_code=401, detail="Token expired. Sign in again.") from e
    except jwt.PyJWTError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e!s}") from e

    allowed = os.environ.get("ALLOWED_EMAIL_DOMAINS", "").strip()
    if allowed:
        domains = {d.strip().lower() for d in allowed.split(",") if d.strip()}
        email = (
            (payload.get("email") or payload.get("preferred_username") or "") or ""
        ).lower()
        if "@" not in email:
            raise HTTPException(status_code=403, detail="Token has no email claim.")
        domain = email.split("@", 1)[1]
        if domain not in domains:
            raise HTTPException(
                status_code=403,
                detail="Your account is not allowed for this app.",
            )
    return payload


def require_microsoft_bearer(
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, Any] | None:
    if not auth_microsoft_enabled():
        return None
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="Sign in with Microsoft (missing Authorization: Bearer token).",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty bearer token.")
    return decode_and_validate_id_token(token)
