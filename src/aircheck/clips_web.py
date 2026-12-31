"""FastAPI router for Clip Studio & ChatGPT Scene Assistant (`/clips`).

One-way dependency: this module imports shared helpers from `web.py`, and `web.py`
never imports `clips_web.py`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)

from . import clips, clips_chat, db, telegram
from .web import Conn, back, render

router = APIRouter(prefix="/clips")


def _wants_json(request: Request) -> bool:
    ctype = (request.headers.get("content-type") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    return "application/json" in ctype or (
        "application/json" in accept and "text/html" not in accept
    )


async def _read_payload(request: Request) -> dict[str, Any]:
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = await request.json()
        if not isinstance(data, dict):
            raise HTTPException(400, "JSON body must be an object")
        return data
    form = await request.form()
    return {k: v for k, v in form.items()}


def _as_opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _parse_start_end(data: dict[str, Any]) -> tuple[int | None, int | None]:
    start_ms: int | None = None
    end_ms: int | None = None
    if data.get("start_ms") not in (None, ""):
        start_ms = int(data["start_ms"])
    elif data.get("start") not in (None, ""):
        start_ms = clips.parse_timestamp_ms(str(data["start"]))
    if data.get("end_ms") not in (None, ""):
        end_ms = int(data["end_ms"])
    elif data.get("end") not in (None, ""):
        end_ms = clips.parse_timestamp_ms(str(data["end"]))
    return start_ms, end_ms


def _clip_row_or_404(conn: sqlite3.Connection, clip_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Clip not found")
    return row


# ---- Studio page & static routes (registered BEFORE `/{clip_id}`) ------------


@router.get("")
def clips_studio(
    request: Request,
    session: int | None = None,
    clip: int | None = None,
    copy: int | None = None,
    view: str = "studio",
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    view_mode = "gallery" if view == "gallery" else "studio"

    sessions = clips_chat.list_sessions(conn, limit=30)
    active_session: dict[str, Any] | None = None
    if session is not None:
        active_session = clips_chat.get_session(conn, session)
    if active_session is None and sessions:
        active_session = sessions[0]
    if active_session is None:
        sid = clips_chat.create_session(conn)
        active_session = clips_chat.get_session(conn, sid)
        sessions = clips_chat.list_sessions(conn, limit=30)
    assert active_session is not None
    messages = clips_chat.get_session_messages(conn, int(active_session["id"]))

    saved_clips = clips.list_clips(conn, settings, limit=100)
    active_clip: dict[str, Any] | None = None
    if clip is not None:
        row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip,)).fetchone()
        if row is not None:
            active_clip = clips.clip_state(conn, settings, row)
    if active_clip is None and saved_clips:
        active_clip = saved_clips[0]

    movies_result = clips.list_eligible_movies(
        conn, settings, sort="popular", limit=100, tmdb=getattr(request.app.state, "tmdb", None)
    )
    movies = movies_result["movies"]

    selected_copy_id = copy or (active_clip["copy_id"] if active_clip else None)
    if selected_copy_id is None and movies:
        selected_copy_id = movies[0]["copy_id"]

    selected_movie_details: dict[str, Any] | None = None
    if selected_copy_id is not None:
        try:
            selected_movie_details = clips.get_movie_details(
                conn, settings, int(selected_copy_id), probe_file=True
            )
        except clips.ClipError:
            selected_movie_details = None

    # Build frame strip timestamps around the clip's start and end for no-JS usability.
    strip_times: list[dict[str, Any]] = []
    if selected_movie_details and selected_movie_details.get("duration_ms"):
        dur_ms = int(selected_movie_details["duration_ms"])
        start_anchor = active_clip["start_ms"] if active_clip else min(60_000, dur_ms // 5)
        span = 30_000
        win_s = max(0, start_anchor - span // 2)
        win_e = min(dur_ms, win_s + span)
        step = max(2_000, (win_e - win_s) // 8)
        t = win_s
        while t <= win_e and len(strip_times) < 9:
            strip_times.append(
                {
                    "ms": t,
                    "label": clips.format_clock_short(t),
                    "url": f"/copies/{selected_copy_id}/frame?t={t / 1000.0:.1f}",
                }
            )
            t += step

    ai = clips_chat.provider_summary(settings)
    return render(
        request,
        conn,
        "clips.html",
        nav_path="/clips",
        view_mode=view_mode,
        ai=ai,
        sessions=sessions,
        active_session=active_session,
        messages=messages,
        saved_clips=saved_clips,
        active_clip=active_clip,
        movies=movies,
        popularity_note=movies_result["popularity_note"],
        selected_copy_id=selected_copy_id,
        selected_movie=selected_movie_details,
        strip_times=strip_times,
        aspects=list(clips.ASPECTS.keys()),
        framings=list(clips.FRAMINGS),
        telegram_ready=telegram.configured(settings),
        overlays_ready=clips.text_overlays_available(settings),
    )


@router.get("/movies")
def clips_movies_list(
    request: Request,
    q: str = "",
    sort: str = "popular",
    limit: int = 24,
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    res = clips.list_eligible_movies(
        conn,
        settings,
        query=q or None,
        sort=sort,
        limit=limit,
        tmdb=getattr(request.app.state, "tmdb", None),
    )
    return JSONResponse(res)


@router.get("/movies/{copy_id}")
def clips_movie_detail(
    request: Request,
    copy_id: int,
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    try:
        details = clips.get_movie_details(conn, settings, copy_id, probe_file=True)
    except clips.SourceUnavailableError as exc:
        raise HTTPException(404, str(exc)) from None
    except clips.ClipError as exc:
        raise HTTPException(400, str(exc)) from None
    return JSONResponse(details)


@router.post("/drafts")
async def clips_create_draft(request: Request, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    data = await _read_payload(request)
    copy_id = _as_opt_int(data.get("copy_id"))
    if copy_id is None:
        if _wants_json(request):
            raise HTTPException(400, "copy_id is required")
        return back("/clips", "Pick a movie first.", error=True)
    try:
        start_ms, end_ms = _parse_start_end(data)
        row = clips.create_clip(
            conn,
            settings,
            copy_id=copy_id,
            start_ms=start_ms,
            end_ms=end_ms,
            audio_pos=_as_opt_int(data.get("audio_pos")) or 0,
            aspect=str(data.get("aspect") or "9:16"),
            framing=str(data.get("framing") or "blur"),
            crop_x=float(data.get("crop_x") if data.get("crop_x") not in (None, "") else 0.5),
            fade_ms=_as_opt_int(data.get("fade_ms"))
            if data.get("fade_ms") not in (None, "")
            else clips.DEFAULT_FADE_MS,
            title_overlay=str(data.get("title_overlay") or ""),
            burn_captions=_as_bool(data.get("burn_captions")),
            name=str(data.get("name") or ""),
            session_id=_as_opt_int(data.get("session_id")),
            queue_transcribe_job=_as_bool(data.get("transcribe")),
            queue_render_job=_as_bool(data.get("render")),
            probe_source_file=True,
        )
    except clips.SourceUnavailableError as exc:
        if _wants_json(request):
            raise HTTPException(404, str(exc)) from None
        return back("/clips", str(exc), error=True)
    except (clips.ClipValidationError, clips.ClipError, ValueError) as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back("/clips", str(exc), error=True)

    state = clips.clip_state(conn, settings, row)
    if _wants_json(request):
        return JSONResponse({"clip": state}, status_code=201)
    return back(f"/clips?clip={state['id']}", f"Created clip draft: {state['name']}.")


@router.post("/chat/sessions")
async def clips_chat_create_session(request: Request, conn: sqlite3.Connection = Conn):
    data = await _read_payload(request)
    title = str(data.get("title") or "New conversation")
    sid = clips_chat.create_session(conn, title=title)
    sess = clips_chat.get_session(conn, sid)
    if _wants_json(request):
        return JSONResponse({"session": sess}, status_code=201)
    return back(f"/clips?session={sid}")


@router.get("/chat/sessions/{session_id}")
def clips_chat_get_session(session_id: int, conn: sqlite3.Connection = Conn):
    sess = clips_chat.get_session(conn, session_id)
    if sess is None:
        raise HTTPException(404, "Chat session not found")
    msgs = clips_chat.get_session_messages(conn, session_id)
    return JSONResponse({"session": sess, "messages": msgs})


@router.post("/chat/sessions/{session_id}/delete")
def clips_chat_delete_session(request: Request, session_id: int, conn: sqlite3.Connection = Conn):
    deleted = clips_chat.delete_session(conn, session_id)
    if not deleted:
        raise HTTPException(404, "Chat session not found")
    if _wants_json(request):
        return JSONResponse({"deleted": True, "session_id": session_id})
    return back("/clips", "Conversation deleted. Saved clips were kept.")


@router.post("/chat/sessions/{session_id}/turn")
async def clips_chat_turn(request: Request, session_id: int):
    settings = request.app.state.settings
    tmdb = getattr(request.app.state, "tmdb", None)
    http_client = getattr(request.app.state, "clips_chat_http", None)
    data = await _read_payload(request)
    message = str(data.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "Message cannot be empty")
    active_copy_id = _as_opt_int(data.get("active_copy_id"))
    active_clip_id = _as_opt_int(data.get("active_clip_id"))
    provider_override = str(data.get("provider") or "").strip() or None
    model_override = str(data.get("model") or "").strip() or None

    # Validate session exists before acquiring turn lock.
    check_conn = db.connect(settings.db_path)
    try:
        if clips_chat.get_session(check_conn, session_id) is None:
            raise HTTPException(404, "Chat session not found")
    finally:
        check_conn.close()

    if not clips_chat.acquire_session_turn(session_id):
        raise HTTPException(409, "Assistant is already replying in this conversation")

    def event_stream() -> Iterator[str]:
        stream_conn = db.connect(settings.db_path)
        try:
            for ev_name, ev_data in clips_chat.run_chat_turn(
                stream_conn,
                settings,
                session_id,
                message,
                active_copy_id=active_copy_id,
                active_clip_id=active_clip_id,
                provider_override=provider_override,
                model_override=model_override,
                tmdb=tmdb,
                http_client=http_client,
            ):
                yield clips_chat.format_sse(ev_name, ev_data)
        except Exception as exc:  # noqa: BLE001
            yield clips_chat.format_sse("error", {"message": str(exc)})
        finally:
            stream_conn.close()
            clips_chat.release_session_turn(session_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


# ---- Per-clip dynamic routes (`/{clip_id}/*`) ---------------------------------


@router.post("/{clip_id}/edit")
async def clips_edit(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    _clip_row_or_404(conn, clip_id)
    data = await _read_payload(request)
    exp_rev = _as_opt_int(data.get("expected_revision"))
    if exp_rev is None:
        raise HTTPException(400, "expected_revision is required")

    action = str(data.get("action") or "save").strip().lower()
    want_render = action == "render" or _as_bool(data.get("render"))
    want_transcribe = action == "transcribe" or _as_bool(data.get("transcribe"))

    captions_arg: Any = None
    if "captions" in data and data["captions"] is not None:
        captions_arg = data["captions"]
    elif "captions_json" in data and str(data["captions_json"]).strip():
        try:
            captions_arg = json.loads(str(data["captions_json"]))
        except json.JSONDecodeError as exc:
            if _wants_json(request):
                raise HTTPException(400, f"Invalid captions JSON: {exc}") from None
            return back(f"/clips?clip={clip_id}", "Captions JSON is invalid.", error=True)

    try:
        start_ms, end_ms = _parse_start_end(data)
        row = clips.update_clip(
            conn,
            settings,
            clip_id,
            expected_revision=exp_rev,
            copy_id=_as_opt_int(data.get("copy_id")),
            start_ms=start_ms,
            end_ms=end_ms,
            audio_pos=_as_opt_int(data.get("audio_pos")),
            aspect=str(data["aspect"]) if data.get("aspect") else None,
            framing=str(data["framing"]) if data.get("framing") else None,
            crop_x=float(data["crop_x"]) if data.get("crop_x") not in (None, "") else None,
            fade_ms=_as_opt_int(data.get("fade_ms")),
            title_overlay=str(data["title_overlay"]) if "title_overlay" in data else None,
            captions=captions_arg,
            burn_captions=_as_bool(data.get("burn_captions"))
            if "burn_captions" in data or "burn_captions_present" in data
            else None,
            name=str(data["name"]) if "name" in data else None,
            social_sq=str(data["social_sq"]) if "social_sq" in data else None,
            social_en=str(data["social_en"]) if "social_en" in data else None,
            hashtags=str(data["hashtags"]) if "hashtags" in data else None,
            queue_transcribe_job=want_transcribe,
            queue_render_job=want_render,
            probe_source_file=True,
        )
    except clips.RevisionConflict as exc:
        if _wants_json(request):
            raise HTTPException(409, str(exc)) from None
        return back(f"/clips?clip={clip_id}", f"Clip changed in another tab: {exc}", error=True)
    except clips.SourceUnavailableError as exc:
        if _wants_json(request):
            raise HTTPException(404, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except (clips.ClipValidationError, clips.ClipError, ValueError) as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)

    state = clips.clip_state(conn, settings, row)
    if _wants_json(request):
        return JSONResponse({"clip": state})
    msg = (
        "Saved and queued transcription."
        if want_transcribe
        else ("Saved and queued MP4 render." if want_render else "Clip saved.")
    )
    return back(f"/clips?clip={clip_id}", msg)


@router.post("/{clip_id}/render")
async def clips_render(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    _clip_row_or_404(conn, clip_id)
    data = await _read_payload(request)
    exp_rev = _as_opt_int(data.get("expected_revision"))
    if exp_rev is None:
        raise HTTPException(400, "expected_revision is required")
    try:
        row, job_id = clips.queue_render(conn, settings, clip_id, expected_revision=exp_rev)
    except clips.RevisionConflict as exc:
        if _wants_json(request):
            raise HTTPException(409, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except clips.SourceUnavailableError as exc:
        if _wants_json(request):
            raise HTTPException(404, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except clips.ClipError as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)

    state = clips.clip_state(conn, settings, row)
    if _wants_json(request):
        return JSONResponse({"clip": state, "job_id": job_id})
    return back(f"/clips?clip={clip_id}", "MP4 render queued.")


@router.post("/{clip_id}/transcribe")
async def clips_transcribe(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    _clip_row_or_404(conn, clip_id)
    data = await _read_payload(request)
    exp_rev = _as_opt_int(data.get("expected_revision"))
    if exp_rev is None:
        raise HTTPException(400, "expected_revision is required")
    then_render = _as_bool(data.get("then_render"))
    try:
        row, job_id = clips.queue_transcribe(
            conn, settings, clip_id, expected_revision=exp_rev, then_render=then_render
        )
    except clips.RevisionConflict as exc:
        if _wants_json(request):
            raise HTTPException(409, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except clips.SourceUnavailableError as exc:
        if _wants_json(request):
            raise HTTPException(404, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except clips.ClipError as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)

    state = clips.clip_state(conn, settings, row)
    if _wants_json(request):
        return JSONResponse({"clip": state, "job_id": job_id})
    return back(f"/clips?clip={clip_id}", "Albanian caption transcription queued.")


@router.post("/{clip_id}/snap")
async def clips_snap(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    if row["copy_id"] is None:
        raise HTTPException(404, "Source movie is no longer linked to this clip")
    data = await _read_payload(request)
    try:
        start_ms, end_ms = _parse_start_end(data)
        s_ms = start_ms if start_ms is not None else int(row["start_ms"])
        e_ms = end_ms if end_ms is not None else int(row["end_ms"])
        res = clips.inspect_scene(
            conn,
            settings,
            int(row["copy_id"]),
            s_ms,
            e_ms,
            "boundaries",
            audio_pos=int(row["audio_pos"]),
        )
    except clips.SourceUnavailableError as exc:
        raise HTTPException(404, str(exc)) from None
    except (clips.ClipValidationError, clips.ClipError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from None
    res["proposed_start_clock"] = clips.format_ms(int(res["proposed_start_ms"]))
    res["proposed_end_clock"] = clips.format_ms(int(res["proposed_end_ms"]))
    return JSONResponse(res)


@router.post("/{clip_id}/social")
async def clips_social(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    _clip_row_or_404(conn, clip_id)
    data = await _read_payload(request)
    try:
        row = clips.update_clip_social(
            conn,
            clip_id,
            name=str(data["name"]) if "name" in data else None,
            social_sq=str(data["social_sq"]) if "social_sq" in data else None,
            social_en=str(data["social_en"]) if "social_en" in data else None,
            hashtags=str(data["hashtags"]) if "hashtags" in data else None,
        )
    except clips.ClipError as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    state = clips.clip_state(conn, settings, row)
    if _wants_json(request):
        return JSONResponse({"clip": state})
    return back(f"/clips?clip={clip_id}", "Social copy saved.")


@router.get("/{clip_id}/status")
def clips_status(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    return JSONResponse({"clip": clips.clip_state(conn, settings, row)})


@router.api_route("/{clip_id}/video", methods=["GET", "HEAD"])
def clips_video(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    rev = row["rendered_rev"]
    if rev is None:
        raise HTTPException(404, "Clip has not been rendered yet")
    path = clips.clip_video_path(settings, clip_id, int(rev))
    if not path.is_file():
        raise HTTPException(404, "Rendered video file not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.api_route("/{clip_id}/download", methods=["GET", "HEAD"])
def clips_download(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    rev = row["rendered_rev"]
    if rev is None:
        raise HTTPException(404, "Clip has not been rendered yet")
    path = clips.clip_video_path(settings, clip_id, int(rev))
    if not path.is_file():
        raise HTTPException(404, "Rendered video file not found")
    filename = clips.slugify_filename(row["name"] or row["source_title"], clip_id)
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="attachment",
    )


@router.api_route("/{clip_id}/cover", methods=["GET", "HEAD"])
def clips_cover(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    rev = row["rendered_rev"]
    if rev is None:
        raise HTTPException(404, "Clip cover not available")
    path = clips.clip_cover_path(settings, clip_id, int(rev))
    if not path.is_file():
        raise HTTPException(404, "Clip cover not found")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/{clip_id}/captions.srt")
def clips_captions_srt(clip_id: int, conn: sqlite3.Connection = Conn):
    row = _clip_row_or_404(conn, clip_id)
    dur_ms = int(row["end_ms"]) - int(row["start_ms"])
    cues = clips.parse_captions(row["captions"], duration_ms=dur_ms, allow_clamp=True)
    if not cues:
        raise HTTPException(404, "Clip has no captions")
    srt = clips.build_srt(cues)
    filename = clips.slugify_filename(row["name"] or row["source_title"], clip_id).replace(
        ".mp4", ".srt"
    )
    return Response(
        srt,
        media_type="application/x-subrip; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/{clip_id}/telegram")
async def clips_send_telegram(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    row = _clip_row_or_404(conn, clip_id)
    rev = row["rendered_rev"]
    if rev is None:
        msg = "Render the clip before sending to Telegram."
        if _wants_json(request):
            raise HTTPException(400, msg)
        return back(f"/clips?clip={clip_id}", msg, error=True)
    path = clips.clip_video_path(settings, clip_id, int(rev))
    if not path.is_file():
        msg = "Rendered clip file is missing."
        if _wants_json(request):
            raise HTTPException(404, msg)
        return back(f"/clips?clip={clip_id}", msg, error=True)
    if not telegram.configured(settings):
        msg = "Telegram is not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)."
        if _wants_json(request):
            raise HTTPException(400, msg)
        return back(f"/clips?clip={clip_id}", msg, error=True)

    data = await _read_payload(request)
    lang = str(data.get("lang") or "sq").strip().lower()
    caption_body = (
        row["social_en"]
        if lang == "en" and row["social_en"]
        else (row["social_sq"] or row["social_en"] or row["name"])
    )
    tags = (row["hashtags"] or "").strip()
    caption = (
        f"{caption_body}\n\n{tags}".strip() if tags and tags not in caption_body else caption_body
    )
    http_client = getattr(request.app.state, "telegram_http", None)
    try:
        telegram.send_video(settings, path, caption=caption, client=http_client)
    except Exception as exc:  # noqa: BLE001
        if _wants_json(request):
            raise HTTPException(502, str(exc)) from None
        return back(f"/clips?clip={clip_id}", f"Telegram upload failed: {exc}", error=True)
    if _wants_json(request):
        return JSONResponse({"sent": True, "clip_id": clip_id})
    return back(f"/clips?clip={clip_id}", "Sent clip to Telegram.")


@router.post("/{clip_id}/delete")
def clips_delete(request: Request, clip_id: int, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    _clip_row_or_404(conn, clip_id)
    try:
        clips.delete_clip(conn, settings, clip_id)
    except clips.ClipBusyError as exc:
        if _wants_json(request):
            raise HTTPException(409, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    except clips.ClipError as exc:
        if _wants_json(request):
            raise HTTPException(400, str(exc)) from None
        return back(f"/clips?clip={clip_id}", str(exc), error=True)
    if _wants_json(request):
        return JSONResponse({"deleted": True, "clip_id": clip_id})
    return back("/clips", "Clip deleted.")
