"""Send plain-text messages and videos to the Telegram chat in TELEGRAM_CHAT_ID."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from .config import Settings

log = logging.getLogger(__name__)

API = "https://api.telegram.org"
LIMIT = 4000  # Telegram allows 4096 characters per message
VIDEO_CAPTION_LIMIT = 1024
VIDEO_LIMIT_BYTES = 50 * 1024 * 1024  # 50 MB Bot API upload limit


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


def _error_desc(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("description"):
            return str(data["description"])
    except Exception:  # noqa: BLE001
        pass
    return "request failed"


def _scrub_token(text: str, token: str) -> str:
    return text.replace(token, "[redacted]") if token else text


def send(settings: Settings, text: str, client: httpx.Client | None = None) -> bool:
    """Send `text`, split into several messages if it's long. False when Telegram isn't
    configured; raises on an API error."""
    if not configured(settings):
        return False
    token = settings.telegram_bot_token.get_secret_value()  # type: ignore[union-attr]
    http = client or httpx.Client(timeout=20)
    try:
        for part in _chunks(text):
            try:
                r = http.post(
                    f"{API}/bot{token}/sendMessage",
                    json={
                        "chat_id": settings.telegram_chat_id,
                        "text": part,
                        "disable_web_page_preview": True,
                    },
                )
            except httpx.HTTPError as e:
                raise RuntimeError(f"telegram: {_scrub_token(str(e), token)}") from None
            if r.status_code != 200:
                # The URL holds the token, so log only Telegram's description.
                raise RuntimeError(f"telegram: {r.status_code} {_error_desc(r)}")
    finally:
        if client is None:
            http.close()
    return True


def send_video(
    settings: Settings,
    path: Path,
    caption: str = "",
    *,
    client: httpx.Client | None = None,
) -> bool:
    """Send an MP4 video via Telegram Bot API `sendVideo` (multipart/form-data).

    Returns False when Telegram isn't configured. Enforces Telegram's 50 MB upload cap
    and never leaks the bot token in errors.
    """
    if not configured(settings):
        return False
    if not path.is_file():
        raise FileNotFoundError(f"video file not found: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("video file is empty")
    if size > VIDEO_LIMIT_BYTES:
        raise ValueError(
            f"video is {size / (1024 * 1024):.1f} MB, which exceeds Telegram's 50 MB limit"
        )
    token = settings.telegram_bot_token.get_secret_value()  # type: ignore[union-attr]
    http = client or httpx.Client(timeout=120)
    data: dict[str, str] = {
        "chat_id": str(settings.telegram_chat_id),
        "supports_streaming": "true",
    }
    clean_caption = (caption or "").strip()
    if clean_caption:
        data["caption"] = clean_caption[:VIDEO_CAPTION_LIMIT]
    try:
        with path.open("rb") as fh:
            try:
                r = http.post(
                    f"{API}/bot{token}/sendVideo",
                    data=data,
                    files={"video": (path.name, fh, "video/mp4")},
                )
            except httpx.HTTPError as e:
                raise RuntimeError(f"telegram: {_scrub_token(str(e), token)}") from None
        if r.status_code != 200:
            raise RuntimeError(f"telegram: {r.status_code} {_error_desc(r)}")
    finally:
        if client is None:
            http.close()
    return True
