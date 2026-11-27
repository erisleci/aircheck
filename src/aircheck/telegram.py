"""Send a plain-text message to the Telegram chat in TELEGRAM_CHAT_ID."""

from __future__ import annotations

import logging

import httpx

from .config import Settings

log = logging.getLogger(__name__)

API = "https://api.telegram.org"
LIMIT = 4000  # Telegram allows 4096 characters per message


def configured(settings: Settings) -> bool:
    return settings.telegram_bot_token is not None and bool(settings.telegram_chat_id)


def _chunks(text: str) -> list[str]:
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if cur and len(cur) + len(line) > LIMIT:
            out.append(cur)
            cur = ""
        cur += line
    return [*out, cur] if cur else out


def send(settings: Settings, text: str, client: httpx.Client | None = None) -> bool:
    """Send `text`, split into several messages if it's long. False when Telegram isn't
    configured; raises on an API error."""
    if not configured(settings):
        return False
    token = settings.telegram_bot_token.get_secret_value()  # type: ignore[union-attr]
    http = client or httpx.Client(timeout=20)
    try:
        for part in _chunks(text):
            r = http.post(
                f"{API}/bot{token}/sendMessage",
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": part,
                    "disable_web_page_preview": True,
                },
            )
            if r.status_code != 200:
                # The URL holds the token, so log only Telegram's description.
                raise RuntimeError(f"telegram: {r.status_code} {r.json().get('description')}")
    finally:
        if client is None:
            http.close()
    return True
