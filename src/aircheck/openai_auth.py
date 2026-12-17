"""Official 'Sign in with ChatGPT' (OAuth 2.0 PKCE + Plan Usage) token store.

Uses OpenAI's dynamic client registration flow for local/self-hosted apps:
- First login sends `client_id=dynamic_agent_client`, a persistent `ext_agent_host_id`,
  and `agent_name_hint` to `https://auth.openai.com/api/accounts/authorize` with PKCE
  and scopes `openid profile email offline_access resource.invoke chatgpt.tokens.use.direct`.
- On callback, OpenAI returns a permanent issued `client_id` (`oaiapp_...`) alongside
  `code` and `state`. That `oaiapp_...` ID is saved and reused for the token exchange,
  future refreshes, and any later re-authorization.
- Access tokens (~1 h) are refreshed automatically using the rotating 30-day refresh
  token under a lock so concurrent probes never race on single-use refresh tokens.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

log = logging.getLogger(__name__)

AUTHORIZE_URL = "https://auth.openai.com/api/accounts/authorize"
TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
REVOKE_URL = "https://auth.openai.com/api/accounts/oauth/revoke"
MODELS_URL = "https://api.openai.com/v1/models"
RESPONSES_URL = "https://api.openai.com/v1/responses"
RESOURCE = "https://api.openai.com/v1"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
DEFAULT_MODEL = "gpt-6.1-terra"
PREFERRED_MODELS = (
    "gpt-6.1-terra",
    "gpt-6-luna",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5-mini",
    "gpt-5.4-mini",
    "gpt-4.1-mini",
    "gpt-5",
    "gpt-4.1",
    "gpt-4o-mini",
)
VALID_MODES = ("all", "verifier")
PENDING_TTL_S = 15 * 60

_LOCKS: dict[Path, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[resolved] = lock
        return lock


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _decode_jwt_payload(token: str | None) -> dict:
    if not token or "." not in token:
        return {}
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    seg = parts[1]
    seg += "=" * (-len(seg) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(seg.encode("ascii")).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


class OpenAIAuthStore:
    """Persistent JSON store (`0o600`) for ChatGPT OAuth credentials and watch mode."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = _lock_for(path)

    def load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            log.warning("openai_auth: could not read %s", self.path)
            return {}

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(prefix=".openai-auth-", dir=str(self.path.parent))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(raw)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def status(self) -> dict:
        data = self.load()
        pending = data.get("pending")
        if (
            isinstance(pending, dict)
            and time.time() - float(pending.get("created_at") or 0) > PENDING_TTL_S
        ):
            pending = None
        connected = bool(data.get("refresh_token") or data.get("access_token"))
        return {
            "connected": connected,
            "email": data.get("email") or "",
            "name": data.get("name") or "",
            "client_id": data.get("client_id") or "",
            "mode": data.get("mode") if data.get("mode") in VALID_MODES else "all",
            "model": data.get("model") or DEFAULT_MODEL,
            "available_models": list(data.get("available_models") or []),
            "expires_at": int(data.get("expires_at") or 0),
            "pending": pending if isinstance(pending, dict) else None,
        }

    def mtime(self) -> float:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return 0.0

    def start_oauth(
        self,
        *,
        redirect_uri: str,
        app_name: str = "Aircheck",
    ) -> str:
        """Create a PKCE login session, persist its pending state, and return the
        OpenAI authorization URL."""
        with self._lock:
            data = self.load()
            host_id = data.get("host_id") or f"urn:uuid:{uuid.uuid4()}"
            data["host_id"] = host_id
            verifier, challenge = _pkce_pair()
            state = secrets.token_urlsafe(24)
            nonce = secrets.token_urlsafe(24)
            saved_client_id = data.get("client_id") or ""
            is_registered = saved_client_id.startswith("oaiapp_")

            params = {
                "response_type": "code",
                "client_id": saved_client_id if is_registered else DYNAMIC_CLIENT_ID,
                "redirect_uri": redirect_uri,
                "scope": SCOPES,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "nonce": nonce,
                "resource": RESOURCE,
                "ext_agent_host_id": host_id,
            }
            if not is_registered:
                params["agent_name_hint"] = app_name

            auth_url = f"{AUTHORIZE_URL}?{urlencode(params)}"
            data["pending"] = {
                "state": state,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "auth_url": auth_url,
                "created_at": int(time.time()),
            }
            self.save(data)
            return auth_url

    def complete_oauth(
        self,
        *,
        code: str,
        state: str,
        client_id: str | None = None,
        client: httpx.Client | None = None,
    ) -> dict:
        """Exchange the authorization `code` for ChatGPT plan tokens and save them."""
        code = code.strip()
        state = state.strip()
        if not code or not state:
            raise ValueError("Missing code or state in OAuth callback")

        with self._lock:
            data = self.load()
            pending = data.get("pending")
            if not isinstance(pending, dict):
                raise ValueError("No pending ChatGPT sign-in session (start sign-in again)")
            if time.time() - float(pending.get("created_at") or 0) > PENDING_TTL_S:
                data.pop("pending", None)
                self.save(data)
                raise ValueError("Sign-in session expired (start sign-in again)")
            if not secrets.compare_digest(str(pending.get("state") or ""), state):
                raise ValueError("OAuth state mismatch (start sign-in again)")

            issued_id = (client_id or "").strip()
            if issued_id and issued_id != DYNAMIC_CLIENT_ID:
                effective_client_id = issued_id
            elif (data.get("client_id") or "").startswith("oaiapp_"):
                effective_client_id = data["client_id"]
            else:
                raise ValueError("OpenAI did not return a client_id (oaiapp_...) in callback")

            form = {
                "grant_type": "authorization_code",
                "client_id": effective_client_id,
                "code": code,
                "code_verifier": pending["code_verifier"],
                "redirect_uri": pending["redirect_uri"],
                "resource": RESOURCE,
            }
            own = client is None
            http = client or httpx.Client(timeout=25.0)
            try:
                r = http.post(TOKEN_URL, data=form)
                if r.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI token exchange failed (HTTP {r.status_code}): {r.text[:240]}"
                    )
                tok = r.json()
                access_token = str(tok.get("access_token") or "")
                refresh_token = str(tok.get("refresh_token") or "")
                if not access_token:
                    raise RuntimeError("OpenAI token response missing access_token")
                expires_in = int(tok.get("expires_in") or 3600)

                claims = _decode_jwt_payload(tok.get("id_token")) or _decode_jwt_payload(
                    access_token
                )
                email = str(claims.get("email") or data.get("email") or "")
                name = str(claims.get("name") or data.get("name") or "")

                available = _fetch_available_models(http, access_token)
            finally:
                if own:
                    http.close()

            data["client_id"] = effective_client_id
            data["access_token"] = access_token
            if refresh_token:
                data["refresh_token"] = refresh_token
            data["expires_at"] = int(time.time()) + expires_in
            data["email"] = email
            data["name"] = name
            data.setdefault("mode", "all")
            if available:
                data["available_models"] = available
                cur_model = data.get("model") or DEFAULT_MODEL
                if cur_model not in available:
                    picked = next((m for m in PREFERRED_MODELS if m in available), None)
                    data["model"] = picked or cur_model
            else:
                data.setdefault("model", DEFAULT_MODEL)
            data.pop("pending", None)
            self.save(data)
            return self.status()

    def complete_oauth_from_url(
        self, callback_url: str, *, client: httpx.Client | None = None
    ) -> dict:
        """Parse `code`, `state`, and `client_id` from a pasted callback URL (for LAN
        browsers where `http://localhost:8080/watch/openai/callback` cannot reach the server)."""
        raw = callback_url.strip()
        parsed = urlparse(raw)
        qs = parse_qs(parsed.query)
        if "error" in qs:
            err = qs["error"][0]
            desc = (qs.get("error_description") or [""])[0]
            raise ValueError(f"OpenAI authorization error: {err} {desc}".strip())
        code = (qs.get("code") or [""])[0]
        state = (qs.get("state") or [""])[0]
        client_id = (qs.get("client_id") or [""])[0] or None
        return self.complete_oauth(code=code, state=state, client_id=client_id, client=client)

    def get_access_token(self, *, client: httpx.Client | None = None) -> str:
        """Return a valid access token, refreshing atomically if expired or near expiry."""
        with self._lock:
            data = self.load()
            token = data.get("access_token") or ""
            expires_at = float(data.get("expires_at") or 0)
            if token and expires_at - 90 > time.time():
                return str(token)
            refresh_token = data.get("refresh_token") or ""
            client_id = data.get("client_id") or ""
            if not refresh_token or not client_id:
                if token:
                    return str(token)
                raise RuntimeError("ChatGPT is not signed in")

            own = client is None
            http = client or httpx.Client(timeout=25.0)
            try:
                r = http.post(
                    TOKEN_URL,
                    data={
                        "grant_type": "refresh_token",
                        "client_id": client_id,
                        "refresh_token": refresh_token,
                        "resource": RESOURCE,
                    },
                )
                if r.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI token refresh failed (HTTP {r.status_code}): {r.text[:200]}"
                    )
                tok = r.json()
            finally:
                if own:
                    http.close()

            new_access = str(tok.get("access_token") or "")
            if not new_access:
                raise RuntimeError("OpenAI token refresh returned no access_token")
            data["access_token"] = new_access
            if tok.get("refresh_token"):
                data["refresh_token"] = str(tok["refresh_token"])
            data["expires_at"] = int(time.time()) + int(tok.get("expires_in") or 3600)
            self.save(data)
            return new_access

    def update_preferences(self, *, mode: str | None = None, model: str | None = None) -> dict:
        with self._lock:
            data = self.load()
            if mode in VALID_MODES:
                data["mode"] = mode
            if model and model.strip():
                data["model"] = model.strip()
            self.save(data)
            return self.status()

    def logout(self, *, client: httpx.Client | None = None) -> None:
        with self._lock:
            data = self.load()
            refresh_token = data.get("refresh_token") or ""
            client_id = data.get("client_id") or ""
            if refresh_token and client_id:
                own = client is None
                http = client or httpx.Client(timeout=10.0)
                try:
                    http.post(
                        REVOKE_URL,
                        data={"client_id": client_id, "token": refresh_token},
                    )
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    if own:
                        http.close()
            for k in (
                "access_token",
                "refresh_token",
                "expires_at",
                "email",
                "name",
                "available_models",
                "pending",
            ):
                data.pop(k, None)
            self.save(data)


def _fetch_available_models(client: httpx.Client, access_token: str) -> list[str]:
    try:
        r = client.get(
            MODELS_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15.0,
        )
        if r.status_code != 200:
            return []
        payload = r.json()
        # ChatGPT plan endpoint returns {"models": [{"slug": ..., "input_modalities": [...]}]},
        # while standard OpenAI API key endpoint returns {"data": [{"id": ...}]}.
        ids: list[str] = []
        if isinstance(payload.get("models"), list):
            for m in payload["models"]:
                if not isinstance(m, dict):
                    continue
                slug = str(m.get("slug") or "")
                mods = m.get("input_modalities")
                if slug and (not mods or "image" in mods) and not slug.startswith("codex-"):
                    ids.append(slug)
        else:
            for m in payload.get("data") or []:
                if isinstance(m, dict) and m.get("id"):
                    ids.append(str(m["id"]))
        skip = ("audio", "realtime", "tts", "transcribe", "image", "embed")
        preferred = [m for m in PREFERRED_MODELS if m in ids]
        others = sorted(
            m
            for m in ids
            if m not in preferred
            and m.startswith(("gpt-4", "gpt-5", "gpt-6"))
            and not any(x in m for x in skip)
        )
        return preferred + others
    except Exception:  # noqa: BLE001
        return []
