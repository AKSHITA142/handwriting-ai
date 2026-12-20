"""Who is calling? The app sends the Supabase access token: `Authorization: Bearer <token>`.

We ask Supabase Auth itself (GET /auth/v1/user), which works for both old (HS256 secret) and new
(asymmetric key) Supabase projects and needs no JWT library. Results are cached for 5 minutes.

DEV_KEY (optional secret) lets you test the API before the frontend exists:
    Authorization: Bearer <DEV_KEY>            -> user "dev"
    Authorization: Bearer <DEV_KEY>:alice      -> user "dev-alice"
Remove DEV_KEY from the Modal secret before real users arrive.
"""
from __future__ import annotations

import hmac
import os
import re
import time

import httpx

_cache: dict[str, tuple[float, str]] = {}


class AuthError(Exception):
    pass


def user_from_header(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError("Please sign in.")
    token = authorization.split(" ", 1)[1].strip()

    dev = os.environ.get("DEV_KEY", "")
    if len(dev) >= 24 and "PASTE" not in dev.upper():   # a short or placeholder key would be guessable: ignore it
        key, _, name = token.partition(":")
        if hmac.compare_digest(key, dev):
            name = re.sub(r"[^a-zA-Z0-9_-]", "", name)[:32]
            return f"dev-{name}" if name else "dev"

    hit = _cache.get(token)
    if hit and hit[0] > time.time():
        return hit[1]
    url, anon = os.environ.get("SUPABASE_URL", "").rstrip("/"), os.environ.get("SUPABASE_ANON_KEY", "")
    if not url or not anon:
        raise AuthError("Sign-in is not configured on the server.")
    try:
        r = httpx.get(f"{url}/auth/v1/user", headers={"Authorization": f"Bearer {token}", "apikey": anon},
                      timeout=10)
    except httpx.HTTPError:
        raise AuthError("Could not reach the sign-in service. Please try again.")
    if r.status_code != 200:
        raise AuthError("Your session has expired. Please sign in again.")
    uid = r.json().get("id")
    if not uid or not re.fullmatch(r"[0-9a-fA-F-]{36}", uid):
        raise AuthError("Unexpected sign-in response.")
    _cache[token] = (time.time() + 300, uid)
    return uid
