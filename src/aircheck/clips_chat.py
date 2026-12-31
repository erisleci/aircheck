"""ChatGPT Scene Assistant for Clip Studio.

Uses the existing ChatGPT subscription OAuth (`OpenAIAuthStore` in `openai_auth.py`) or
an explicit `OPENAI_API_KEY` via OpenAI's Responses API, with strict tool calling,
multimodal frame inspection, loop guardrails, SSE streaming, and SQLite persistence.
"""

from __future__ import annotations

import codecs
import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import clips, openai_auth
from .config import Settings

log = logging.getLogger(__name__)

MAX_API_CALLS = 16
MAX_TOOL_EXECUTIONS = 24
MAX_FRAME_INSPECTIONS = 6
MAX_DIALOGUE_INSPECTIONS = 3
MAX_AUTO_RENDERS = 1
MAX_HISTORY_MESSAGES = 24

_ACTIVE_SESSIONS: set[int] = set()
_ACTIVE_LOCK = threading.Lock()

SYSTEM_PROMPT = """You are the Aircheck Clip Studio assistant, helping create short vertical or
square social media clips (Instagram Reels/Stories, TikTok, YouTube Shorts) from
Albanian-dubbed animated movies owned in this local library.

Workflow & rules:
1. Always ground recommendations in the local library using `search_movies` first.
   Never invent movies, copy IDs, dub credits, ratings, or URLs.
2. When asked for popular movies we have, call
   `search_movies(query=null, sort="popular", limit=10)` and report the popularity signal
   transparently (ratings snapshot, TMDB popular list, or unavailable).
3. Before creating or finalizing a clip for a scene, verify exact timestamps in the local file:
   - Call `movie_details(copy_id)` to check exact duration and audio streams (skip checking
     unrelated existing drafts unless the user asks about them).
   - Use `inspect_scene(mode="frames")` in 2-3 focused coarse-to-fine passes (wide window ->
     tight window) to visually confirm the scene and timestamps.
   - Optionally use `inspect_scene(mode="dialogue")` (<=120s) for Albanian lines or
     `inspect_scene(mode="boundaries")` to snap cuts cleanly to silence or scene changes.
4. Keep clips punchy (typically 15-45 seconds; hard limits 1s-120s), default to 9:16
   vertical with `blur` framing unless the user asks otherwise.
5. Once the scene is visually confirmed, call `save_clip(render=true)` promptly (do not keep
   over-searching) and then `write_social_copy` with natural Albanian (`social_sq`),
   English (`social_en`), and hashtags (only include a watch link if `published_url` was
   returned by a tool).
6. Never fabricate facts outside tool outputs. Be concise, practical, and friendly."""


FUNCTIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_movies",
        "description": (
            "Search or list eligible owned movies in the local library,"
            " optionally ranked by popularity."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": ["string", "null"],
                    "description": (
                        "Optional title, alias, year, or studio filter; null to list top movies."
                    ),
                },
                "sort": {
                    "type": "string",
                    "enum": ["relevance", "popular", "votes"],
                    "description": "Sort order.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 12,
                    "description": "Maximum number of movies to return (1-12).",
                },
            },
            "required": ["query", "sort", "limit"],
        },
    },
    {
        "type": "function",
        "name": "movie_details",
        "description": (
            "Inspect one movie copy's exact duration, dimensions, audio tracks,"
            " dub credits, and published link."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "copy_id": {
                    "type": "integer",
                    "description": "Eligible movie copy ID from search_movies.",
                },
            },
            "required": ["copy_id"],
        },
    },
    {
        "type": "function",
        "name": "inspect_scene",
        "description": (
            "Verify a scene window in a movie via sampled frames (vision), targeted Whisper"
            " Albanian dialogue, or silence/scene-cut boundary snapping."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "copy_id": {"type": "integer"},
                "start_ms": {"type": "integer", "minimum": 0},
                "end_ms": {"type": "integer", "minimum": 1000},
                "mode": {
                    "type": "string",
                    "enum": ["frames", "dialogue", "boundaries"],
                },
                "samples": {
                    "type": "integer",
                    "minimum": 3,
                    "maximum": 12,
                    "description": "Number of evenly spaced frames when mode='frames' (3-12).",
                },
            },
            "required": ["copy_id", "start_ms", "end_ms", "mode", "samples"],
        },
    },
    {
        "type": "function",
        "name": "save_clip",
        "description": (
            "Create a new clip (clip_id=null) or update an existing session clip,"
            " optionally transcribing Albanian captions and/or queuing an MP4 render."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "clip_id": {"type": ["integer", "null"]},
                "copy_id": {"type": "integer"},
                "start_ms": {"type": "integer", "minimum": 0},
                "end_ms": {"type": "integer", "minimum": 1000},
                "name": {"type": "string"},
                "aspect": {"type": "string", "enum": ["9:16", "4:5", "1:1", "16:9"]},
                "framing": {"type": "string", "enum": ["blur", "crop", "cinema"]},
                "crop_x": {"type": "number", "minimum": 0, "maximum": 1},
                "audio_pos": {"type": "integer", "minimum": 0},
                "title_overlay": {"type": "string"},
                "captions": {
                    "type": "boolean",
                    "description": (
                        "If true, queue Whisper Albanian caption transcription for this clip."
                    ),
                },
                "render": {
                    "type": "boolean",
                    "description": (
                        "If true, queue MP4 rendering (after transcription if captions=true)."
                    ),
                },
            },
            "required": [
                "clip_id",
                "copy_id",
                "start_ms",
                "end_ms",
                "name",
                "aspect",
                "framing",
                "crop_x",
                "audio_pos",
                "title_overlay",
                "captions",
                "render",
            ],
        },
    },
    {
        "type": "function",
        "name": "write_social_copy",
        "description": "Save Albanian caption, English caption, and hashtags on a clip.",
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "clip_id": {"type": "integer"},
                "social_sq": {"type": "string"},
                "social_en": {"type": "string"},
                "hashtags": {"type": "string"},
            },
            "required": ["clip_id", "social_sq", "social_en", "hashtags"],
        },
    },
    {
        "type": "function",
        "name": "clip_status",
        "description": "Check current render/transcription status, duration, and URLs for a clip.",
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "clip_id": {"type": "integer"},
            },
            "required": ["clip_id"],
        },
    },
]


class ChatError(RuntimeError):
    """Base error for ChatGPT assistant operations."""


class ChatAuthError(ChatError):
    """ChatGPT / OpenAI credentials are missing or rejected."""


class ChatStreamError(ChatError):
    """Malformed, failed, incomplete, or premature SSE stream."""


class SessionBusyError(ChatError):
    """Another assistant turn is already running for this session."""


# ---- auth & provider resolution -----------------------------------------------


def provider_summary(settings: Settings) -> dict[str, Any]:
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    st = store.status()
    oauth_connected = bool(st["connected"])
    api_key_set = settings.openai_api_key is not None
    if oauth_connected:
        provider: str | None = "oauth"
        model = st["model"]
    elif api_key_set:
        provider = "api_key"
        model = settings.openai_model
    else:
        provider = None
        model = st["model"]
    models = st["available_models"] or list(openai_auth.PREFERRED_MODELS)
    return {
        "provider": provider,
        "connected": provider is not None,
        "oauth_connected": oauth_connected,
        "api_key_set": api_key_set,
        "email": st["email"],
        "name": st["name"],
        "model": model,
        "available_models": models,
        "pending": st["pending"],
    }


def resolve_provider(settings: Settings, requested: str | None = None) -> tuple[str, str]:
    """Return `(provider, model)` without ever failing over from OAuth to API key."""
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    st = store.status()
    oauth_connected = bool(st["connected"])
    api_key_set = settings.openai_api_key is not None
    req = (requested or "").strip().lower() or None

    if req == "oauth":
        if not oauth_connected:
            raise ChatAuthError(
                "ChatGPT subscription is not connected. Sign in with ChatGPT first."
            )
        return "oauth", str(st["model"] or openai_auth.DEFAULT_MODEL)
    if req == "api_key":
        if not api_key_set:
            raise ChatAuthError("OPENAI_API_KEY is not configured.")
        return "api_key", str(settings.openai_model)
    if oauth_connected:
        return "oauth", str(st["model"] or openai_auth.DEFAULT_MODEL)
    if api_key_set:
        return "api_key", str(settings.openai_model)
    raise ChatAuthError("Connect ChatGPT (or configure OPENAI_API_KEY) to use the assistant.")


def _is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "gpt-6", "gpt-reserve", "o1", "o3", "o4"))


def build_responses_request(
    *,
    provider: str,
    model: str,
    input_items: list[dict[str, Any]],
    allow_tools: bool = True,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build Responses API JSON body and extra headers for OAuth or API-key mode."""
    if provider == "oauth":
        body: dict[str, Any] = {
            "model": model,
            "store": False,
            "stream": True,
            "instructions": SYSTEM_PROMPT,
            "input": input_items,
        }
        if allow_tools:
            body["tools"] = [
                {
                    "type": "namespace",
                    "name": "clips",
                    "description": "Search and edit the local movie library.",
                    "tools": FUNCTIONS,
                }
            ]
        if _is_reasoning_model(model):
            body["reasoning"] = {"effort": "low"}
        headers = {"Accept": "text/event-stream"}
        return body, headers

    body = {
        "model": model,
        "store": False,
        "stream": False,
        "instructions": SYSTEM_PROMPT,
        "input": input_items,
    }
    if allow_tools:
        body["tools"] = FUNCTIONS
    if _is_reasoning_model(model):
        body["reasoning"] = {"effort": "low"}
    headers = {"Accept": "application/json"}
    return body, headers


# ---- SSE parser & Responses API client ----------------------------------------


@dataclass
class FunctionCall:
    call_id: str
    name: str
    arguments_raw: str
    namespace: str | None = None
    raw_item: dict[str, Any] = field(default_factory=dict)

    @property
    def short_name(self) -> str:
        name = self.name.strip()
        if "." in name:
            _, _, tail = name.rpartition(".")
            return tail
        return name


@dataclass
class ModelTurnResult:
    text: str
    streamed_text: bool
    output_items: list[dict[str, Any]]
    function_calls: list[FunctionCall]


def normalize_tool_name(name: str, namespace: str | None = None) -> str:
    clean = (name or "").strip()
    if "." in clean:
        prefix, _, tail = clean.partition(".")
        if prefix == "clips" or (namespace and prefix == namespace):
            return tail
    return clean


def _parse_output_items(output: list[Any]) -> tuple[str, list[dict[str, Any]], list[FunctionCall]]:
    texts: list[str] = []
    items: list[dict[str, Any]] = []
    calls: list[FunctionCall] = []
    for raw in output:
        if not isinstance(raw, dict):
            continue
        items.append(raw)
        itype = raw.get("type")
        if itype == "message":
            for part in raw.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                    texts.append(part["text"])
        elif itype == "function_call":
            call_id = str(raw.get("call_id") or raw.get("id") or "")
            name = str(raw.get("name") or "")
            args = raw.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {})
            if call_id and name:
                calls.append(
                    FunctionCall(
                        call_id=call_id,
                        name=normalize_tool_name(name, raw.get("namespace")),
                        arguments_raw=args,
                        namespace=raw.get("namespace"),
                        raw_item=raw,
                    )
                )
    return "".join(texts), items, calls


class SSEEventDecoder:
    """Incremental RFC-compliant SSE frame decoder supporting arbitrary UTF-8 chunks and CRLF."""

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._event_name: str | None = None
        self._data_lines: list[str] = []

    def feed_bytes(self, chunk: bytes) -> list[tuple[str | None, str]]:
        return self.feed_text(self._utf8.decode(chunk, final=False))

    def finish(self) -> list[tuple[str | None, str]]:
        events = self.feed_text(self._utf8.decode(b"", final=True))
        if self._buf:
            events.extend(self._process_line(self._buf))
            self._buf = ""
        ev = self._flush_event()
        if ev is not None:
            events.append(ev)
        return events

    def feed_text(self, text: str) -> list[tuple[str | None, str]]:
        if not text:
            return []
        self._buf += text
        events: list[tuple[str | None, str]] = []
        while True:
            nl = self._buf.find("\n")
            if nl == -1:
                break
            line = self._buf[:nl]
            self._buf = self._buf[nl + 1 :]
            if line.endswith("\r"):
                line = line[:-1]
            events.extend(self._process_line(line))
        return events

    def _process_line(self, line: str) -> list[tuple[str | None, str]]:
        if line == "":
            ev = self._flush_event()
            return [ev] if ev is not None else []
        if line.startswith(":"):
            return []
        field_name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            self._event_name = value
        elif field_name == "data":
            self._data_lines.append(value)
        return []

    def _flush_event(self) -> tuple[str | None, str] | None:
        if not self._data_lines:
            self._event_name = None
            return None
        ev = (self._event_name, "\n".join(self._data_lines))
        self._event_name = None
        self._data_lines = []
        return ev


def parse_sse_stream(
    byte_chunks: Iterator[bytes],
    *,
    on_text_delta: Callable[[str], None] | None = None,
) -> ModelTurnResult:
    """Consume an OpenAI Responses API SSE stream, committing only on `response.completed`."""
    decoder = SSEEventDecoder()
    deltas: list[str] = []
    tracked_items: dict[str, dict[str, Any]] = {}
    arg_buffers: dict[str, list[str]] = {}
    done_items: list[dict[str, Any]] = []
    completed_response: dict[str, Any] | None = None

    def handle_event(event_type_hdr: str | None, data: str) -> None:
        nonlocal completed_response
        raw = data.strip()
        if not raw or raw == "[DONE]":
            return
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ChatStreamError(f"Malformed JSON in OpenAI SSE stream: {exc}") from exc
        if not isinstance(ev, dict):
            return
        et = str(ev.get("type") or event_type_hdr or "")

        if et == "response.output_text.delta":
            delta = ev.get("delta")
            if isinstance(delta, str) and delta:
                deltas.append(delta)
                if on_text_delta is not None:
                    on_text_delta(delta)
        elif et == "response.output_item.added":
            item = ev.get("item")
            if isinstance(item, dict):
                key = str(item.get("id") or ev.get("output_index", len(tracked_items)))
                tracked_items[key] = dict(item)
                if item.get("type") == "function_call":
                    arg_buffers.setdefault(key, [])
        elif et == "response.function_call_arguments.delta":
            key = str(ev.get("item_id") or ev.get("output_index", ""))
            delta = ev.get("delta")
            if isinstance(delta, str):
                arg_buffers.setdefault(key, []).append(delta)
        elif et == "response.function_call_arguments.done":
            key = str(ev.get("item_id") or ev.get("output_index", ""))
            args = ev.get("arguments")
            if isinstance(args, str):
                arg_buffers[key] = [args]
                if key in tracked_items:
                    tracked_items[key]["arguments"] = args
        elif et == "response.output_item.done":
            item = ev.get("item")
            if isinstance(item, dict):
                key = str(item.get("id") or ev.get("output_index", ""))
                merged = dict(item)
                if merged.get("type") == "function_call" and not merged.get("arguments"):
                    merged["arguments"] = "".join(arg_buffers.get(key, []))
                tracked_items[key] = merged
                done_items.append(merged)
        elif et == "response.completed":
            resp = ev.get("response")
            if not isinstance(resp, dict):
                raise ChatStreamError("response.completed missing response object")
            status = str(resp.get("status") or "completed")
            if status not in ("completed", ""):
                raise ChatStreamError(f"OpenAI response ended with status {status!r}")
            completed_response = resp
        elif et == "response.failed":
            err = (ev.get("response") or {}).get("error") or ev.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ChatStreamError(f"OpenAI response failed: {msg or 'unknown error'}")
        elif et == "response.incomplete":
            details = (ev.get("response") or {}).get("incomplete_details") or {}
            reason = details.get("reason") if isinstance(details, dict) else "incomplete"
            raise ChatStreamError(f"OpenAI response incomplete: {reason or 'truncated'}")
        elif et == "error":
            err = ev.get("error") or ev
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ChatStreamError(f"OpenAI stream error: {msg or 'unknown error'}")

    for chunk in byte_chunks:
        for hdr, payload in decoder.feed_bytes(chunk):
            handle_event(hdr, payload)
    for hdr, payload in decoder.finish():
        handle_event(hdr, payload)

    if completed_response is None:
        raise ChatStreamError("OpenAI stream ended prematurely before response.completed")

    raw_output = completed_response.get("output")
    if isinstance(raw_output, list) and raw_output:
        completed_text, items, calls = _parse_output_items(raw_output)
    else:
        completed_text, items, calls = _parse_output_items(done_items)
        if not completed_text and isinstance(completed_response.get("output_text"), str):
            completed_text = completed_response["output_text"]

    streamed = "".join(deltas)
    if streamed:
        return ModelTurnResult(
            text=streamed,
            streamed_text=True,
            output_items=items,
            function_calls=calls,
        )
    if completed_text and on_text_delta is not None:
        on_text_delta(completed_text)
    return ModelTurnResult(
        text=completed_text,
        streamed_text=bool(completed_text),
        output_items=items,
        function_calls=calls,
    )


def call_responses_api(
    settings: Settings,
    *,
    provider: str,
    model: str,
    input_items: list[dict[str, Any]],
    allow_tools: bool = True,
    on_text_delta: Callable[[str], None] | None = None,
    client: httpx.Client | None = None,
    timeout: float = 90.0,
) -> ModelTurnResult:
    """Execute one OpenAI Responses API call using OAuth SSE or API-key JSON."""
    own = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        if provider == "oauth":
            store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
            try:
                token = store.get_access_token(client=http)
            except Exception as exc:  # noqa: BLE001
                raise ChatAuthError(f"ChatGPT authentication failed: {exc}") from exc
        else:
            if settings.openai_api_key is None:
                raise ChatAuthError("OPENAI_API_KEY is not configured")
            token = settings.openai_api_key.get_secret_value()

        body, extra_headers = build_responses_request(
            provider=provider, model=model, input_items=input_items, allow_tools=allow_tools
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            **extra_headers,
        }

        if body.get("stream"):
            with http.stream(
                "POST",
                openai_auth.RESPONSES_URL,
                headers=headers,
                json=body,
                timeout=timeout,
            ) as resp:
                if resp.status_code in (401, 403):
                    msg = resp.read().decode("utf-8", errors="replace")[:240]
                    raise ChatAuthError(
                        f"OpenAI rejected credentials (HTTP {resp.status_code}): {msg}"
                    )
                if resp.status_code != 200:
                    msg = resp.read().decode("utf-8", errors="replace")[:240]
                    raise ChatError(f"OpenAI API error (HTTP {resp.status_code}): {msg}")
                ctype = (resp.headers.get("content-type") or "").lower()
                if "application/json" in ctype:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                    return _parse_json_response(payload, on_text_delta=on_text_delta)
                return parse_sse_stream(resp.iter_bytes(), on_text_delta=on_text_delta)

        resp = http.post(
            openai_auth.RESPONSES_URL,
            headers=headers,
            json=body,
            timeout=timeout,
        )
        if resp.status_code in (401, 403):
            raise ChatAuthError(
                f"OpenAI rejected credentials (HTTP {resp.status_code}): {resp.text[:240]}"
            )
        if resp.status_code != 200:
            raise ChatError(f"OpenAI API error (HTTP {resp.status_code}): {resp.text[:240]}")
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in ctype:
            return parse_sse_stream(iter([resp.content]), on_text_delta=on_text_delta)
        return _parse_json_response(resp.json(), on_text_delta=on_text_delta)
    finally:
        if own:
            http.close()


def _parse_json_response(
    payload: dict[str, Any],
    *,
    on_text_delta: Callable[[str], None] | None = None,
) -> ModelTurnResult:
    status = str(payload.get("status") or "completed")
    if status == "failed":
        err = payload.get("error") or {}
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise ChatStreamError(f"OpenAI response failed: {msg or 'unknown error'}")
    if status == "incomplete":
        raise ChatStreamError("OpenAI response incomplete")
    raw_output = payload.get("output") or []
    text, items, calls = _parse_output_items(raw_output)
    if not text and isinstance(payload.get("output_text"), str):
        text = payload["output_text"]
    if text and on_text_delta is not None:
        on_text_delta(text)
    return ModelTurnResult(
        text=text,
        streamed_text=bool(text),
        output_items=items,
        function_calls=calls,
    )


# ---- SQLite session persistence -----------------------------------------------


def create_session(conn: sqlite3.Connection, title: str = "New conversation") -> int:
    clean = clips.sanitize_text(title, max_len=80) or "New conversation"
    with conn:
        row = conn.execute(
            "INSERT INTO clip_chat_sessions (title) VALUES (?) RETURNING id",
            (clean,),
        ).fetchone()
    return int(row["id"])


def list_sessions(conn: sqlite3.Connection, *, limit: int = 30) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT s.*,
                  (SELECT count(*) FROM clip_chat_messages m
                   WHERE m.session_id = s.id) AS msg_count
           FROM clip_chat_sessions s
           ORDER BY s.updated_at DESC, s.id DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_session(conn: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM clip_chat_sessions WHERE id = ?", (session_id,)).fetchone()
    return dict(row) if row is not None else None


def get_session_messages(conn: sqlite3.Connection, session_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT id, session_id, role, content, meta, created_at
           FROM clip_chat_messages
           WHERE session_id = ?
           ORDER BY id ASC""",
        (session_id,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        meta: dict[str, Any] = {}
        try:
            parsed = json.loads(r["meta"] or "{}")
            if isinstance(parsed, dict):
                meta = parsed
        except ValueError:
            pass
        out.append(
            {
                "id": int(r["id"]),
                "session_id": int(r["session_id"]),
                "role": r["role"],
                "content": r["content"],
                "meta": meta,
                "created_at": int(r["created_at"]),
            }
        )
    return out


def delete_session(conn: sqlite3.Connection, session_id: int) -> bool:
    with conn:
        rc = conn.execute("DELETE FROM clip_chat_sessions WHERE id = ?", (session_id,)).rowcount
    return rc > 0


def _save_message(
    conn: sqlite3.Connection,
    session_id: int,
    role: str,
    content: str,
    meta: dict[str, Any] | None = None,
) -> int:
    # Strip any accidental base64 image payloads before persisting to SQLite.
    safe_meta = _strip_binary_meta(meta or {})
    with conn:
        row = conn.execute(
            """INSERT INTO clip_chat_messages (session_id, role, content, meta)
               VALUES (?, ?, ?, ?) RETURNING id""",
            (session_id, role, content, json.dumps(safe_meta, ensure_ascii=False)),
        ).fetchone()
        conn.execute(
            "UPDATE clip_chat_sessions SET updated_at = unixepoch() WHERE id = ?",
            (session_id,),
        )
    return int(row["id"])


def _strip_binary_meta(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_binary_meta(v)
            for k, v in obj.items()
            if k not in ("contact_sheet_b64", "image_url", "access_token", "refresh_token")
        }
    if isinstance(obj, list):
        return [_strip_binary_meta(x) for x in obj]
    return obj


def _load_history_for_model(conn: sqlite3.Connection, session_id: int) -> list[dict[str, Any]]:
    """Build Responses API input history from persisted turns (no images or reasoning)."""
    rows = conn.execute(
        """SELECT role, content, meta FROM clip_chat_messages
           WHERE session_id = ?
           ORDER BY id DESC
           LIMIT ?""",
        (session_id, MAX_HISTORY_MESSAGES),
    ).fetchall()
    rows.reverse()
    items: list[dict[str, Any]] = []
    for r in rows:
        role = r["role"]
        if role == "user":
            items.append({"role": "user", "content": r["content"]})
        elif role == "assistant":
            items.append({"role": "assistant", "content": r["content"]})
        elif role == "tool":
            # Compact grounded context summary so prior discovered copy_ids/clip_ids survive turns.
            items.append({"role": "assistant", "content": f"[Tool record] {r['content']}"})
    return items


def _session_allowed_ids(
    conn: sqlite3.Connection,
    session_id: int,
    *,
    active_copy_id: int | None = None,
    active_clip_id: int | None = None,
) -> tuple[set[int], set[int]]:
    allowed_copies: set[int] = set()
    allowed_clips: set[int] = set()
    if active_copy_id is not None and active_copy_id > 0:
        allowed_copies.add(int(active_copy_id))
    if active_clip_id is not None and active_clip_id > 0:
        allowed_clips.add(int(active_clip_id))
        crow = conn.execute("SELECT copy_id FROM clips WHERE id = ?", (active_clip_id,)).fetchone()
        if crow and crow["copy_id"]:
            allowed_copies.add(int(crow["copy_id"]))
    for r in conn.execute("SELECT id, copy_id FROM clips WHERE session_id = ?", (session_id,)):
        allowed_clips.add(int(r["id"]))
        if r["copy_id"]:
            allowed_copies.add(int(r["copy_id"]))
    for r in conn.execute(
        "SELECT meta FROM clip_chat_messages WHERE session_id = ? AND role = 'tool'",
        (session_id,),
    ):
        try:
            meta = json.loads(r["meta"] or "{}")
        except ValueError:
            continue
        if isinstance(meta, dict):
            for cid in meta.get("copy_ids") or []:
                if isinstance(cid, int):
                    allowed_copies.add(cid)
            if isinstance(meta.get("clip_id"), int):
                allowed_clips.add(meta["clip_id"])
    return allowed_copies, allowed_clips


# ---- tool execution with guardrails -------------------------------------------


class _ToolRunner:
    def __init__(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        session_id: int,
        *,
        allowed_copy_ids: set[int],
        allowed_clip_ids: set[int],
        tmdb: Any | None = None,
    ) -> None:
        self.conn = conn
        self.settings = settings
        self.session_id = session_id
        self.allowed_copy_ids = allowed_copy_ids
        self.allowed_clip_ids = allowed_clip_ids
        self.tmdb = tmdb

        self.total_calls = 0
        self.frame_calls = 0
        self.dialogue_calls = 0
        self.render_calls = 0
        self._dedup_cache: dict[str, tuple[int, Any]] = {}

    def execute(
        self, call: FunctionCall
    ) -> tuple[Any, list[tuple[str, dict[str, Any]]], str, dict[str, Any]]:
        """Execute one tool call.

        Returns `(tool_output_for_model, ui_events, summary_text, summary_meta)`.
        """
        name = call.short_name
        ui_events: list[tuple[str, dict[str, Any]]] = []
        if self.total_calls >= MAX_TOOL_EXECUTIONS:
            return (
                json.dumps({"error": f"Tool execution budget exceeded ({MAX_TOOL_EXECUTIONS})"}),
                ui_events,
                f"{name}: budget exceeded",
                {"tool": name, "error": "budget_exceeded"},
            )
        try:
            args = json.loads(call.arguments_raw or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            return (
                json.dumps({"error": f"Invalid tool arguments: {exc}"}),
                ui_events,
                f"{name}: invalid arguments",
                {"tool": name, "error": "invalid_arguments"},
            )

        dedup_key = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        if dedup_key in self._dedup_cache:
            count, cached_out = self._dedup_cache[dedup_key]
            self._dedup_cache[dedup_key] = (count + 1, cached_out)
            if count >= 2:
                return (
                    json.dumps(
                        {
                            "error": (
                                f"Duplicate tool call blocked: {name} already ran"
                                " with identical arguments."
                            )
                        }
                    ),
                    ui_events,
                    f"{name}: duplicate blocked",
                    {"tool": name, "duplicate": True},
                )
            if isinstance(cached_out, str):
                try:
                    parsed = json.loads(cached_out)
                    if isinstance(parsed, dict):
                        parsed["note"] = "Cached result from identical call earlier in this turn."
                        return (
                            json.dumps(parsed, ensure_ascii=False),
                            ui_events,
                            f"{name}: cached",
                            {"tool": name, "cached": True},
                        )
                except ValueError:
                    pass
            return cached_out, ui_events, f"{name}: cached", {"tool": name, "cached": True}

        self.total_calls += 1
        ui_events.append(("tool", {"name": name, "status": "running", "args": args}))

        try:
            output, extra_events, summary, meta = self._dispatch(name, args)
        except Exception as exc:  # noqa: BLE001
            err_payload = json.dumps({"error": str(exc)}, ensure_ascii=False)
            ui_events.append(("tool", {"name": name, "status": "error", "error": str(exc)}))
            return (
                err_payload,
                ui_events,
                f"{name}: error ({exc})",
                {"tool": name, "error": str(exc)},
            )

        ui_events.extend(extra_events)
        ui_events.append(("tool", {"name": name, "status": "done", "summary": summary}))
        self._dedup_cache[dedup_key] = (1, output)
        return output, ui_events, summary, meta

    def _dispatch(
        self, name: str, args: dict[str, Any]
    ) -> tuple[Any, list[tuple[str, dict[str, Any]]], str, dict[str, Any]]:
        if name == "search_movies":
            query = args.get("query")
            sort = str(args.get("sort") or "popular")
            limit = max(1, min(int(args.get("limit") or 10), 12))
            res = clips.list_eligible_movies(
                self.conn,
                self.settings,
                query=query,
                sort=sort,
                limit=limit,
                tmdb=self.tmdb,
            )
            copy_ids = [int(m["copy_id"]) for m in res["movies"]]
            self.allowed_copy_ids.update(copy_ids)
            summary = f"search_movies({query!r}, sort={sort}) -> {len(copy_ids)} film(s)"
            return (
                json.dumps(res, ensure_ascii=False),
                [
                    (
                        "movies",
                        {
                            "movies": res["movies"],
                            "popularity_signal": res["popularity_signal"],
                            "popularity_note": res["popularity_note"],
                        },
                    )
                ],
                summary,
                {"tool": name, "copy_ids": copy_ids, "popularity_signal": res["popularity_signal"]},
            )

        if name == "movie_details":
            copy_id = int(args["copy_id"])
            if copy_id not in self.allowed_copy_ids:
                raise clips.ClipValidationError(
                    f"copy_id {copy_id} has not been discovered in this session;"
                    " call search_movies first."
                )
            details = clips.get_movie_details(self.conn, self.settings, copy_id, probe_file=True)
            summary = f"movie_details(copy_id={copy_id}) -> {details['display_title']}"
            return (
                json.dumps(details, ensure_ascii=False),
                [],
                summary,
                {"tool": name, "copy_ids": [copy_id]},
            )

        if name == "inspect_scene":
            copy_id = int(args["copy_id"])
            if copy_id not in self.allowed_copy_ids:
                raise clips.ClipValidationError(
                    f"copy_id {copy_id} has not been discovered in this session;"
                    " call search_movies first."
                )
            mode = str(args["mode"])
            start_ms = int(args["start_ms"])
            end_ms = int(args["end_ms"])
            if start_ms < 0 or end_ms <= start_ms:
                raise clips.ClipValidationError("end_ms must be greater than start_ms (and >= 0)")
            if mode == "frames":
                if self.frame_calls >= MAX_FRAME_INSPECTIONS:
                    raise clips.ClipValidationError(
                        f"Frame inspection limit reached ({MAX_FRAME_INSPECTIONS} per turn)"
                    )
                self.frame_calls += 1
            elif mode == "dialogue":
                if self.dialogue_calls >= MAX_DIALOGUE_INSPECTIONS:
                    raise clips.ClipValidationError(
                        f"Dialogue inspection limit reached ({MAX_DIALOGUE_INSPECTIONS} per turn)"
                    )
                self.dialogue_calls += 1

            samples = max(3, min(int(args.get("samples") or 6), 12))
            res = clips.inspect_scene(
                self.conn,
                self.settings,
                copy_id,
                start_ms,
                end_ms,
                mode,
                samples=samples,
            )
            if mode == "frames":
                sheet_b64 = res.pop("contact_sheet_b64", "")
                text_meta = json.dumps(res, ensure_ascii=False)
                if sheet_b64:
                    model_out: Any = [
                        {"type": "input_text", "text": text_meta},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{sheet_b64}",
                            "detail": "high",
                        },
                    ]
                else:
                    model_out = text_meta
                ui_ev = [
                    (
                        "frames",
                        {
                            "copy_id": copy_id,
                            "movie": res["movie"],
                            "start_ms": res["start_ms"],
                            "end_ms": res["end_ms"],
                            "frames": res["frames"],
                        },
                    )
                ]
                summary = (
                    f"inspect_scene(copy_id={copy_id}, frames, "
                    f"{clips.format_clock_short(res['start_ms'])}-{clips.format_clock_short(res['end_ms'])})"
                )
                return (
                    model_out,
                    ui_ev,
                    summary,
                    {"tool": name, "copy_ids": [copy_id], "mode": mode},
                )

            summary = (
                f"inspect_scene(copy_id={copy_id}, {mode}, "
                f"{clips.format_clock_short(start_ms)}-{clips.format_clock_short(end_ms)})"
            )
            return (
                json.dumps(res, ensure_ascii=False),
                [],
                summary,
                {"tool": name, "copy_ids": [copy_id], "mode": mode},
            )

        if name == "save_clip":
            clip_id = args.get("clip_id")
            copy_id = int(args["copy_id"])
            if copy_id not in self.allowed_copy_ids:
                raise clips.ClipValidationError(
                    f"copy_id {copy_id} has not been discovered in this session;"
                    " call search_movies first."
                )
            if clip_id is not None and int(clip_id) not in self.allowed_clip_ids:
                raise clips.ClipValidationError(
                    f"clip_id {clip_id} does not belong to this session."
                )
            want_render = bool(args.get("render"))
            want_captions = bool(args.get("captions"))
            if want_render:
                if self.render_calls >= MAX_AUTO_RENDERS:
                    want_render = False
                    render_note = (
                        "Automatic render limit (1 per turn) reached; clip saved as draft."
                    )
                else:
                    self.render_calls += 1
                    render_note = ""
            else:
                render_note = ""

            # Clamp end_ms to actual source duration & 120s cap after rejecting reversed ranges.
            start_ms = int(args["start_ms"])
            end_ms = int(args["end_ms"])
            if start_ms < 0 or end_ms <= start_ms:
                raise clips.ClipValidationError("end_ms must be greater than start_ms (and >= 0)")
            details = clips.get_movie_details(self.conn, self.settings, copy_id, probe_file=True)
            dur_ms = int(details["duration_ms"] or 0)
            if dur_ms > 0:
                if start_ms >= dur_ms:
                    raise clips.ClipValidationError("start_ms is past end of movie")
                end_ms = min(end_ms, dur_ms)
            if end_ms - start_ms > clips.MAX_DURATION_MS:
                end_ms = start_ms + clips.MAX_DURATION_MS

            if clip_id is None:
                row = clips.create_clip(
                    self.conn,
                    self.settings,
                    copy_id=copy_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    audio_pos=int(args["audio_pos"]),
                    aspect=str(args["aspect"]),
                    framing=str(args["framing"]),
                    crop_x=float(args["crop_x"]),
                    title_overlay=str(args["title_overlay"]),
                    burn_captions=want_captions,
                    name=str(args["name"]),
                    session_id=self.session_id,
                    queue_transcribe_job=want_captions,
                    queue_render_job=want_render,
                    probe_source_file=True,
                )
            else:
                existing = self.conn.execute(
                    "SELECT revision FROM clips WHERE id = ?", (int(clip_id),)
                ).fetchone()
                if existing is None:
                    raise clips.ClipError(f"clip {clip_id} not found")
                row = clips.update_clip(
                    self.conn,
                    self.settings,
                    int(clip_id),
                    expected_revision=int(existing["revision"]),
                    copy_id=copy_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    audio_pos=int(args["audio_pos"]),
                    aspect=str(args["aspect"]),
                    framing=str(args["framing"]),
                    crop_x=float(args["crop_x"]),
                    title_overlay=str(args["title_overlay"]),
                    burn_captions=True if want_captions else None,
                    name=str(args["name"]),
                    queue_transcribe_job=want_captions,
                    queue_render_job=want_render,
                    probe_source_file=True,
                )
            state = clips.clip_state(self.conn, self.settings, row)
            self.allowed_clip_ids.add(state["id"])
            payload = {"clip": state, **({"note": render_note} if render_note else {})}
            summary = f"save_clip(#{state['id']} '{state['name']}', status={state['status']})"
            return (
                json.dumps(payload, ensure_ascii=False),
                [("clip", state)],
                summary,
                {"tool": name, "clip_id": state["id"], "copy_ids": [copy_id]},
            )

        if name == "write_social_copy":
            clip_id = int(args["clip_id"])
            if clip_id not in self.allowed_clip_ids:
                raise clips.ClipValidationError(
                    f"clip_id {clip_id} does not belong to this session."
                )
            row = clips.update_clip_social(
                self.conn,
                clip_id,
                social_sq=str(args["social_sq"]),
                social_en=str(args["social_en"]),
                hashtags=str(args["hashtags"]),
            )
            state = clips.clip_state(self.conn, self.settings, row)
            summary = f"write_social_copy(#{clip_id})"
            return (
                json.dumps({"clip": state}, ensure_ascii=False),
                [("clip", state)],
                summary,
                {"tool": name, "clip_id": clip_id},
            )

        if name == "clip_status":
            clip_id = int(args["clip_id"])
            if clip_id not in self.allowed_clip_ids:
                raise clips.ClipValidationError(
                    f"clip_id {clip_id} does not belong to this session."
                )
            row = self.conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            if row is None:
                raise clips.ClipError(f"clip {clip_id} not found")
            state = clips.clip_state(self.conn, self.settings, row)
            summary = f"clip_status(#{clip_id}) -> {state['status']}"
            return (
                json.dumps({"clip": state}, ensure_ascii=False),
                [("clip", state)],
                summary,
                {"tool": name, "clip_id": clip_id},
            )

        raise clips.ClipValidationError(f"Unknown tool: {name!r}")


# ---- browser SSE stream & bounded multi-step turn -----------------------------


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def acquire_session_turn(session_id: int) -> bool:
    with _ACTIVE_LOCK:
        if session_id in _ACTIVE_SESSIONS:
            return False
        _ACTIVE_SESSIONS.add(session_id)
        return True


def release_session_turn(session_id: int) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_SESSIONS.discard(session_id)


def _stream_oauth_step(
    client: httpx.Client,
    settings: Settings,
    model: str,
    input_items: list[dict[str, Any]],
    *,
    allow_tools: bool = True,
):
    """Stream one OAuth Responses API call, yielding `("text", {"delta": ...})` live
    and returning the final `ModelTurnResult` via generator return."""
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    try:
        token = store.get_access_token(client=client)
    except Exception as exc:  # noqa: BLE001
        raise ChatAuthError(f"ChatGPT authentication failed: {exc}") from exc
    body, extra_headers = build_responses_request(
        provider="oauth", model=model, input_items=input_items, allow_tools=allow_tools
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        **extra_headers,
    }
    with client.stream(
        "POST",
        openai_auth.RESPONSES_URL,
        headers=headers,
        json=body,
        timeout=90.0,
    ) as resp:
        if resp.status_code in (401, 403):
            msg = resp.read().decode("utf-8", errors="replace")[:240]
            raise ChatAuthError(f"OpenAI rejected credentials (HTTP {resp.status_code}): {msg}")
        if resp.status_code != 200:
            msg = resp.read().decode("utf-8", errors="replace")[:240]
            raise ChatError(f"OpenAI API error (HTTP {resp.status_code}): {msg}")
        ctype = (resp.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            res = _parse_json_response(payload)
            if res.text:
                yield ("text", {"delta": res.text})
            return res

        decoder = SSEEventDecoder()
        deltas: list[str] = []
        tracked_items: dict[str, dict[str, Any]] = {}
        arg_buffers: dict[str, list[str]] = {}
        done_items: list[dict[str, Any]] = []
        completed_response: dict[str, Any] | None = None

        def handle(hdr: str | None, data: str):
            nonlocal completed_response
            raw = data.strip()
            if not raw or raw == "[DONE]":
                return None
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ChatStreamError(f"Malformed JSON in SSE: {exc}") from exc
            if not isinstance(ev, dict):
                return None
            et = str(ev.get("type") or hdr or "")
            if et == "response.output_text.delta":
                d = ev.get("delta")
                if isinstance(d, str) and d:
                    deltas.append(d)
                    return ("text", {"delta": d})
            elif et == "response.output_item.added":
                item = ev.get("item")
                if isinstance(item, dict):
                    k = str(item.get("id") or ev.get("output_index", len(tracked_items)))
                    tracked_items[k] = dict(item)
                    if item.get("type") == "function_call":
                        arg_buffers.setdefault(k, [])
            elif et == "response.function_call_arguments.delta":
                k = str(ev.get("item_id") or ev.get("output_index", ""))
                d = ev.get("delta")
                if isinstance(d, str):
                    arg_buffers.setdefault(k, []).append(d)
            elif et == "response.function_call_arguments.done":
                k = str(ev.get("item_id") or ev.get("output_index", ""))
                a = ev.get("arguments")
                if isinstance(a, str):
                    arg_buffers[k] = [a]
                    if k in tracked_items:
                        tracked_items[k]["arguments"] = a
            elif et == "response.output_item.done":
                item = ev.get("item")
                if isinstance(item, dict):
                    k = str(item.get("id") or ev.get("output_index", ""))
                    merged = dict(item)
                    if merged.get("type") == "function_call" and not merged.get("arguments"):
                        merged["arguments"] = "".join(arg_buffers.get(k, []))
                    tracked_items[k] = merged
                    done_items.append(merged)
            elif et == "response.completed":
                r_obj = ev.get("response")
                if not isinstance(r_obj, dict):
                    raise ChatStreamError("response.completed missing response")
                st = str(r_obj.get("status") or "completed")
                if st not in ("completed", ""):
                    raise ChatStreamError(f"OpenAI response status {st!r}")
                completed_response = r_obj
            elif et == "response.failed":
                err = (ev.get("response") or {}).get("error") or ev.get("error") or {}
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ChatStreamError(f"OpenAI response failed: {msg or 'unknown error'}")
            elif et == "response.incomplete":
                details = (ev.get("response") or {}).get("incomplete_details") or {}
                reason = details.get("reason") if isinstance(details, dict) else "incomplete"
                raise ChatStreamError(f"OpenAI response incomplete: {reason or 'truncated'}")
            elif et == "error":
                err = ev.get("error") or ev
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ChatStreamError(f"OpenAI stream error: {msg or 'unknown error'}")
            return None

        for chunk in resp.iter_bytes():
            for hdr, payload in decoder.feed_bytes(chunk):
                emitted = handle(hdr, payload)
                if emitted is not None:
                    yield emitted
        for hdr, payload in decoder.finish():
            emitted = handle(hdr, payload)
            if emitted is not None:
                yield emitted

        if completed_response is None:
            raise ChatStreamError("OpenAI stream ended prematurely before response.completed")
        raw_out = completed_response.get("output")
        if isinstance(raw_out, list) and raw_out:
            comp_text, items, calls = _parse_output_items(raw_out)
        else:
            comp_text, items, calls = _parse_output_items(done_items)
            if not comp_text and isinstance(completed_response.get("output_text"), str):
                comp_text = completed_response["output_text"]
        streamed = "".join(deltas)
        if not streamed and comp_text:
            yield ("text", {"delta": comp_text})
        return ModelTurnResult(
            text=streamed or comp_text,
            streamed_text=bool(streamed or comp_text),
            output_items=items,
            function_calls=calls,
        )


def run_chat_turn(
    conn: sqlite3.Connection,
    settings: Settings,
    session_id: int,
    user_message: str,
    *,
    active_copy_id: int | None = None,
    active_clip_id: int | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    tmdb: Any | None = None,
    http_client: httpx.Client | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Run one bounded multi-step ChatGPT assistant turn, yielding `(event, payload)` pairs.

    Callers should hold `acquire_session_turn(session_id)` and release it in `finally`.
    """
    clean_msg = clips.sanitize_text(user_message, max_len=4_000, multiline=True)
    if not clean_msg:
        raise clips.ClipValidationError("Message cannot be empty")
    sess = get_session(conn, session_id)
    if sess is None:
        raise ChatError(f"Chat session {session_id} not found")

    provider, default_model = resolve_provider(settings, requested=provider_override)
    model = (model_override or "").strip() or default_model

    # Persist user message and title session on first turn.
    _save_message(conn, session_id, "user", clean_msg)
    if sess["title"] == "New conversation":
        new_title = clean_msg.splitlines()[0][:60].strip()
        if new_title:
            with conn:
                conn.execute(
                    """UPDATE clip_chat_sessions SET title = ?, updated_at = unixepoch()
                       WHERE id = ?""",
                    (new_title, session_id),
                )

    history = _load_history_for_model(conn, session_id)
    allowed_copies, allowed_clips = _session_allowed_ids(
        conn,
        session_id,
        active_copy_id=active_copy_id,
        active_clip_id=active_clip_id,
    )
    if active_clip_id or active_copy_id:
        ctx_parts = []
        if active_copy_id:
            ctx_parts.append(f"Selected movie copy_id={active_copy_id}")
        if active_clip_id:
            ctx_parts.append(f"Selected clip_id={active_clip_id}")
        history.append({"role": "user", "content": f"[Editor context: {', '.join(ctx_parts)}]"})

    runner = _ToolRunner(
        conn,
        settings,
        session_id,
        allowed_copy_ids=allowed_copies,
        allowed_clip_ids=allowed_clips,
        tmdb=tmdb,
    )

    final_texts: list[str] = []
    input_items = list(history)
    own_http = http_client is None
    client = http_client or httpx.Client(timeout=90.0)
    try:
        for step in range(MAX_API_CALLS):
            yield (
                "progress",
                {
                    "step": step + 1,
                    "max_steps": MAX_API_CALLS,
                    "provider": provider,
                    "model": model,
                },
            )
            streamed_chunks: list[str] = []

            def collect_delta(chunk: str, buf: list[str] = streamed_chunks) -> None:
                buf.append(chunk)

            # Note: to emit live text deltas while streaming from OpenAI, we run the HTTP
            # stream inside a queue-less helper when streaming, or yield chunk by chunk.
            # Let's stream live when provider == "oauth"!
            if provider == "oauth":
                stream_gen = _stream_oauth_step(client, settings, model, input_items)
                result = None
                try:
                    while True:
                        ev = next(stream_gen)
                        yield ev
                except StopIteration as stop:
                    result = stop.value
            else:
                result = call_responses_api(
                    settings,
                    provider=provider,
                    model=model,
                    input_items=input_items,
                    on_text_delta=collect_delta,
                    client=client,
                )
                for chunk in streamed_chunks:
                    yield ("text", {"delta": chunk})

            assert result is not None
            if result.text:
                final_texts.append(result.text)

            # Stateless replay: preserve all output items (including reasoning & function_call).
            if result.output_items:
                input_items.extend(result.output_items)

            if not result.function_calls:
                break

            for fc in result.function_calls:
                tool_output, ui_events, summary, meta = runner.execute(fc)
                yield from ui_events
                _save_message(conn, session_id, "tool", summary, meta)
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": fc.call_id,
                        "output": tool_output,
                    }
                )
        else:
            # Make one final tool-free wrap-up call so the user gets a useful summary
            # of everything inspected/created instead of an abrupt cutoff.
            wrap_input = [
                *input_items,
                {
                    "role": "user",
                    "content": (
                        "[System note: Tool step limit reached for this turn. "
                        "Briefly summarize the exact scenes/timestamps or clips found so far "
                        "and tell the user what to reply next to continue.]"
                    ),
                },
            ]
            try:
                if provider == "oauth":
                    stream_gen = _stream_oauth_step(
                        client, settings, model, wrap_input, allow_tools=False
                    )
                    wrap_res = None
                    try:
                        while True:
                            ev = next(stream_gen)
                            yield ev
                    except StopIteration as stop:
                        wrap_res = stop.value
                else:
                    wrap_chunks: list[str] = []
                    wrap_res = call_responses_api(
                        settings,
                        provider=provider,
                        model=model,
                        input_items=wrap_input,
                        allow_tools=False,
                        on_text_delta=wrap_chunks.append,
                        client=client,
                    )
                    for chunk in wrap_chunks:
                        yield ("text", {"delta": chunk})
                if wrap_res is not None and wrap_res.text:
                    final_texts.append(wrap_res.text)
            except Exception:  # noqa: BLE001
                note = "\n\n(Reached maximum assistant reasoning steps for this turn.)"
                final_texts.append(note)
                yield ("text", {"delta": note})

        combined = "\n\n".join(t.strip() for t in final_texts if t.strip()).strip()
        if combined:
            _save_message(
                conn, session_id, "assistant", combined, {"provider": provider, "model": model}
            )
        yield (
            "done",
            {
                "session_id": session_id,
                "provider": provider,
                "model": model,
                "text": combined,
            },
        )
    finally:
        if own_http:
            client.close()
