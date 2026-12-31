"""Web, streaming, Range, OAuth, Telegram video, and worker tests for Clip Studio."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from aircheck import clips, clips_chat, db, jobs, openai_auth, services, storage, telegram
from aircheck.app import create_app
from aircheck.tmdb import TmdbClient


def _seed_movie(
    conn: sqlite3.Connection, settings, *, name: str = "Mbreti Luan", filename: str = "m.mp4"
) -> int:
    path = settings.media_root / "movies" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * 1024)
    st = path.stat()
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, tmdb_id, title_sq, title_en, year)
               VALUES ('movie', 8587, ?, 'The Lion King', 1994) RETURNING id""",
            (name,),
        ).fetchone()["id"]
        cid = conn.execute(
            """INSERT INTO copies (title_id, path, dub_label, duration_s, width, height,
                                   size_bytes, source_kind, health, needs_trim)
               VALUES (?, ?, 'Jess', 3600, 1920, 1080, ?, 'manual', 'ok', 0) RETURNING id""",
            (tid, str(path), st.st_size),
        ).fetchone()["id"]
    return int(cid)


def _fake_probe():
    return clips.SourceProbe(
        duration_ms=3_600_000,
        width=1920,
        height=1080,
        video_codec="h264",
        pix_fmt="yuv420p",
        audio=(clips.AudioStream(0, 1, "aac", "sq", 2, 48000, "Albanian"),),
    )


def test_studio_views_disconnected_oauth_and_apikey(settings, monkeypatch):
    monkeypatch.setattr(clips, "probe_source", lambda _p: _fake_probe())

    # 1. Disconnected: shows onboarding + Sign in with ChatGPT + manual editor still works!
    with TestClient(create_app(settings)) as client:
        _seed_movie(client.app.state.db, settings)
        r = client.get("/clips")
        assert r.status_code == 200
        assert "Clip Studio" in r.text
        assert "Sign in with ChatGPT" in r.text
        assert "Create clip draft" in r.text
        assert 'href="/clips"' in r.text

    # 2. API key mode
    s_key = settings.model_copy(update={"openai_api_key": SecretStr("sk-test")})
    with TestClient(create_app(s_key)) as client:
        r = client.get("/clips")
        assert r.status_code == 200
        assert "OpenAI API key" in r.text

    # 3. OAuth connected mode
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    store.save(
        {
            "client_id": "oaiapp_1",
            "access_token": "tok",
            "refresh_token": "ref",
            "expires_at": int(time.time()) + 3600,
            "email": "studio@example.com",
            "model": "gpt-6.1-terra",
        }
    )
    with TestClient(create_app(settings)) as client:
        r = client.get("/clips")
        assert r.status_code == 200
        assert "studio@example.com" in r.text
        assert "Popular films in my library" in r.text


def test_oauth_return_cookie_allowlist_and_clear(settings, monkeypatch):
    with TestClient(create_app(settings), base_url="http://localhost:8080") as client:
        # Start OAuth from /clips: redirect_uri stays /watch/openai/callback, cookie set to /clips.
        r = client.post("/watch/openai/start", data={"next": "/clips"}, follow_redirects=False)
        assert r.status_code == 303
        loc = r.headers["location"]
        assert "auth.openai.com" in loc
        assert "redirect_uri=http%3A%2F%2Flocalhost%3A8080%2Fwatch%2Fopenai%2Fcallback" in loc
        set_cookie = r.headers.get("set-cookie", "")
        assert r.cookies.get("openai_oauth_next") == "clips"
        assert "HttpOnly" in set_cookie
        assert "SameSite=lax" in set_cookie

        # Callback error returns to /clips and clears cookie.
        client.cookies.set("openai_oauth_next", "clips")
        r_err = client.get(
            "/watch/openai/callback?error=access_denied",
            follow_redirects=False,
        )
        assert r_err.status_code == 303
        assert r_err.headers["location"].startswith("/clips?")
        assert 'openai_oauth_next=""' in r_err.headers.get(
            "set-cookie", ""
        ) or "Max-Age=0" in r_err.headers.get("set-cookie", "")

        # Untrusted next value falls back to /watch!
        r_evil = client.post(
            "/watch/openai/start",
            data={"next": "https://evil.example/phish"},
            follow_redirects=False,
        )
        assert r_evil.cookies.get("openai_oauth_next") == "watch"

        # Logout with next=/clips returns to /clips and clears cookie.
        r_out = client.post("/watch/openai/logout", data={"next": "/clips"}, follow_redirects=False)
        assert r_out.status_code == 303
        assert r_out.headers["location"].startswith("/clips?")


def test_clip_crud_409_range_download_and_job_cycle(settings, monkeypatch):
    monkeypatch.setattr(clips, "probe_source", lambda _p: _fake_probe())

    def fake_render(s, src, spec, dest_mp4, dest_cover, dest_srt=None, **kwargs):
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)
        payload = bytes(range(256)) * 16  # 4096 bytes
        dest_mp4.write_bytes(payload)
        dest_cover.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
        if dest_srt and spec.captions:
            dest_srt.write_text(clips.build_srt(spec.captions), encoding="utf-8")
        return _fake_probe(), len(payload)

    monkeypatch.setattr(clips, "render_clip_file", fake_render)

    with TestClient(create_app(settings)) as client:
        copy_id = _seed_movie(client.app.state.db, settings)

        # Movies list & details JSON
        rm = client.get("/clips/movies")
        assert rm.status_code == 200
        assert rm.json()["movies"][0]["copy_id"] == copy_id
        rd = client.get(f"/clips/movies/{copy_id}")
        assert rd.status_code == 200
        assert len(rd.json()["audio_streams"]) == 1

        # Create draft via JSON
        rc = client.post(
            "/clips/drafts",
            json={
                "copy_id": copy_id,
                "start_ms": 10_000,
                "end_ms": 25_000,
                "name": "Hakuna Matata",
            },
        )
        assert rc.status_code == 201
        clip_id = rc.json()["clip"]["id"]
        assert rc.json()["clip"]["revision"] == 1

        # Edit clip -> rev 2
        re1 = client.post(
            f"/clips/{clip_id}/edit",
            json={
                "expected_revision": 1,
                "aspect": "4:5",
                "captions": [{"start_ms": 500, "end_ms": 2_000, "text": "Shqip ëç"}],
                "burn_captions": True,
                "render": True,
            },
        )
        assert re1.status_code == 200
        assert re1.json()["clip"]["revision"] == 2
        assert re1.json()["clip"]["status"] == "queued"

        # Stale edit -> 409
        re_stale = client.post(
            f"/clips/{clip_id}/edit",
            json={"expected_revision": 1, "aspect": "1:1"},
        )
        assert re_stale.status_code == 409

        # Cannot delete while render is queued -> 409
        r_del_busy = client.post(f"/clips/{clip_id}/delete", headers={"Accept": "application/json"})
        assert r_del_busy.status_code == 409

        # Run real jobs.run_one() on clip worker handlers!
        conn = client.app.state.db
        clip_handlers = services.job_handlers(
            settings, only=("clip_render", "clip_transcribe", "clip_inspect")
        )(conn)
        assert jobs.run_one(conn, clip_handlers) is True

        st = client.get(f"/clips/{clip_id}/status").json()["clip"]
        assert st["status"] == "ready"
        assert st["rendered_rev"] == 2

        # Inline video + Range 206 + invalid Range 416 + HEAD
        rv = client.get(f"/clips/{clip_id}/video")
        assert rv.status_code == 200
        assert rv.headers["content-type"] == "video/mp4"
        assert "inline" in rv.headers.get("content-disposition", "")

        r_head = client.head(f"/clips/{clip_id}/video")
        assert r_head.status_code == 200
        assert r_head.content == b""

        r_range = client.get(f"/clips/{clip_id}/video", headers={"Range": "bytes=0-99"})
        assert r_range.status_code == 206
        assert len(r_range.content) == 100
        assert r_range.headers["content-range"] == "bytes 0-99/4096"

        r_bad_range = client.get(
            f"/clips/{clip_id}/video", headers={"Range": "bytes=9999999-99999999"}
        )
        assert r_bad_range.status_code == 416

        # Download attachment filename, cover JPEG, and UTF-8 SRT
        r_dl = client.get(f"/clips/{clip_id}/download")
        assert r_dl.status_code == 200
        assert "attachment" in r_dl.headers["content-disposition"]
        assert f"hakuna-matata-{clip_id}.mp4" in r_dl.headers["content-disposition"]

        r_cov = client.get(f"/clips/{clip_id}/cover")
        assert r_cov.status_code == 200
        assert r_cov.headers["content-type"] == "image/jpeg"

        r_srt = client.get(f"/clips/{clip_id}/captions.srt")
        assert r_srt.status_code == 200
        assert "Shqip ëç" in r_srt.text

        # Delete clip succeeds now that job finished.
        r_del = client.post(f"/clips/{clip_id}/delete", headers={"Accept": "application/json"})
        assert r_del.status_code == 200
        assert not clips.clip_dir(settings, clip_id).exists()


def test_telegram_send_video_multipart_limit_and_token_safety(
    settings, tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(clips, "probe_source", lambda _p: _fake_probe())
    secret_token = "999999:SUPER_SECRET_BOT_TOKEN_XYZ"
    s = settings.model_copy(
        update={
            "telegram_bot_token": SecretStr(secret_token),
            "telegram_chat_id": "-100123456",
        }
    )

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"mp4-binary-data")
    captured = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.content
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        assert telegram.send_video(s, mp4, caption="Mbreti Luan 🎬", client=client) is True

    assert captured["url"].endswith("/sendVideo")
    assert "multipart/form-data" in captured["content_type"]
    assert b'name="supports_streaming"' in captured["body"]
    assert b"true" in captured["body"]
    assert b"mp4-binary-data" in captured["body"]

    # 50 MB size guard
    big = tmp_path / "huge.mp4"
    with big.open("wb") as f:
        f.truncate(telegram.VIDEO_LIMIT_BYTES + 1)
    with pytest.raises(ValueError, match="50 MB"):
        telegram.send_video(s, big)

    # Error never leaks bot token!
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"ok": False, "description": "Bad Request: wrong file"})

    with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
        with pytest.raises(RuntimeError) as exc_info:
            telegram.send_video(s, mp4, client=client)
        assert secret_token not in str(exc_info.value)
        assert "wrong file" in str(exc_info.value)

    # Route test: POST /clips/{id}/telegram
    with TestClient(create_app(s)) as client:
        copy_id = _seed_movie(client.app.state.db, s)
        row = clips.create_clip(
            client.app.state.db, s, copy_id=copy_id, start_ms=0, end_ms=5_000, social_sq="Skena!"
        )
        clip_id = int(row["id"])
        out_mp4 = clips.clip_video_path(s, clip_id, 1)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"mp4-data")
        with client.app.state.db:
            client.app.state.db.execute(
                "UPDATE clips SET rendered_rev = 1, output_size = 8 WHERE id = ?", (clip_id,)
            )
        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as tg_http:
            client.app.state.telegram_http = tg_http
            rt = client.post(f"/clips/{clip_id}/telegram", json={"lang": "sq"})
        assert rt.status_code == 200
        assert rt.json()["sent"] is True


def test_sse_chat_turn_streaming_and_concurrent_409(settings):
    s = settings.model_copy(update={"openai_api_key": SecretStr("sk-test")})
    with TestClient(create_app(s)) as client:
        rs = client.post("/clips/chat/sessions", json={"title": "Test chat"})
        assert rs.status_code == 201
        sid = rs.json()["session"]["id"]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Hello from studio!"}],
                        }
                    ],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as chat_http:
            client.app.state.clips_chat_http = chat_http
            r = client.post(f"/clips/chat/sessions/{sid}/turn", json={"message": "Hi"})
            assert r.status_code == 200
            assert "text/event-stream" in r.headers["content-type"]
            assert r.headers["cache-control"] == "no-store"
            assert r.headers["x-accel-buffering"] == "no"
            assert "event: text" in r.text
            assert "Hello from studio!" in r.text
            assert "event: done" in r.text

        # Concurrent turn on same session returns 409!
        assert clips_chat.acquire_session_turn(sid) is True
        try:
            r_busy = client.post(f"/clips/chat/sessions/{sid}/turn", json={"message": "Again"})
            assert r_busy.status_code == 409
        finally:
            clips_chat.release_session_turn(sid)

        # Deleting session retains saved clips.
        copy_id = _seed_movie(client.app.state.db, s)
        clip_row = clips.create_clip(
            client.app.state.db,
            s,
            copy_id=copy_id,
            start_ms=0,
            end_ms=5_000,
            session_id=sid,
            probe_source_file=False,
        )
        r_del = client.post(
            f"/clips/chat/sessions/{sid}/delete", headers={"Accept": "application/json"}
        )
        assert r_del.status_code == 200
        kept = client.app.state.db.execute(
            "SELECT session_id FROM clips WHERE id = ?", (clip_row["id"],)
        ).fetchone()
        assert kept is not None and kept["session_id"] is None


def test_workers_claim_disjoint_job_types_and_tmdb_popular(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        general = set(
            services.job_handlers(
                settings,
                exclude=(
                    "publish",
                    "publish_auto",
                    "publish_upload",
                    "clip_render",
                    "clip_transcribe",
                    "clip_inspect",
                ),
            )(conn)
        )
        pub_enc = set(services.job_handlers(settings, only=("publish", "publish_auto"))(conn))
        pub_up = set(services.job_handlers(settings, only=("publish_upload",))(conn))
        clip_w = set(
            services.job_handlers(
                settings, only=("clip_render", "clip_transcribe", "clip_inspect")
            )(conn)
        )
        all_h = set(services.job_handlers(settings)(conn))

        assert clip_w == {"clip_render", "clip_transcribe", "clip_inspect"}
        assert general.isdisjoint(clip_w)
        assert pub_enc.isdisjoint(clip_w)
        assert pub_up.isdisjoint(clip_w)
        assert general | pub_enc | pub_up | clip_w == all_h
    finally:
        conn.close()

    # TmdbClient.popular_movies() bounded & clean error handling
    def tmdb_ok(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/3/movie/popular"
        assert request.url.params["page"] == "20"  # clamped from 999
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": 8587,
                        "title": "The Lion King",
                        "release_date": "1994-06-24",
                        "popularity": 95.5,
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(tmdb_ok)) as hc:
        tc = TmdbClient("test-key", client=hc)
        res = tc.popular_movies(page=999)
        assert len(res) == 1 and res[0].tmdb_id == 8587

    def tmdb_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with httpx.Client(transport=httpx.MockTransport(tmdb_err)) as hc:
        tc = TmdbClient("test-key", client=hc)
        assert tc.popular_movies(page=1) == []
