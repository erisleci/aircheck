"""Tests for the ChatGPT Scene Assistant (`aircheck.clips_chat`)."""

from __future__ import annotations

import json
import sqlite3
import time

import httpx
import pytest
from pydantic import SecretStr

from aircheck import clips, clips_chat, db, openai_auth, storage


def _sse_event(ev_type: str, payload: dict) -> bytes:
    return f"event: {ev_type}\r\ndata: {json.dumps(payload, ensure_ascii=False)}\r\n\r\n".encode()


def _setup_oauth(settings, *, expired: bool = False, model: str = "gpt-6.1-terra"):
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    store.save(
        {
            "client_id": "oaiapp_test123",
            "access_token": "old-tok" if expired else "valid-tok",
            "refresh_token": "refresh-tok-1",
            "expires_at": int(time.time()) - 10 if expired else int(time.time()) + 3600,
            "email": "user@example.com",
            "model": model,
            "mode": "all",
        }
    )
    return store


def _seed_movie_row(
    conn: sqlite3.Connection, settings, *, tmdb_id: int = 8587, title_sq: str = "Mbreti Luan"
) -> int:
    movie_path = settings.media_root / "movies" / f"movie-{tmdb_id}.mp4"
    movie_path.parent.mkdir(parents=True, exist_ok=True)
    movie_path.write_bytes(b"placeholder-video-bytes")
    st = movie_path.stat()
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, tmdb_id, title_sq, title_en, year)
               VALUES ('movie', ?, ?, 'The Lion King', 1994) RETURNING id""",
            (tmdb_id, title_sq),
        ).fetchone()["id"]
        cid = conn.execute(
            """INSERT INTO copies (title_id, path, dub_label, duration_s, width, height,
                                   size_bytes, source_kind, health, needs_trim)
               VALUES (?, ?, 'Jess', 5400, 1920, 1080, ?, 'manual', 'ok', 0) RETURNING id""",
            (tid, str(movie_path), st.st_size),
        ).fetchone()["id"]
    return int(cid)


def test_oauth_request_shape_namespace_refresh_and_no_failover(settings):
    storage.ensure_layout(settings)
    # Configure both OAuth (expired) and API key to verify OAuth never silently fails over.
    s = settings.model_copy(update={"openai_api_key": SecretStr("sk-billable-key")})
    _setup_oauth(s, expired=True, model="gpt-6.1-terra")

    seen_requests: list[tuple[str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == openai_auth.TOKEN_URL:
            return httpx.Response(
                200,
                json={
                    "access_token": "fresh-oauth-token",
                    "refresh_token": "refresh-tok-2",
                    "expires_in": 3600,
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((url, dict(request.headers), body))
        stream = (
            b": keepalive comment\r\n\r\n"
            + _sse_event(
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "Përshënd"},
            )
            + _sse_event(
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "etje!"},
            )
            + _sse_event(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "Përshëndetje!"}],
                            }
                        ],
                    },
                },
            )
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=stream)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider, model = clips_chat.resolve_provider(s)
        assert provider == "oauth"
        assert model == "gpt-6.1-terra"
        deltas: list[str] = []
        res = clips_chat.call_responses_api(
            s,
            provider=provider,
            model=model,
            input_items=[{"role": "user", "content": "Hello"}],
            on_text_delta=deltas.append,
            client=client,
        )

    assert res.text == "Përshëndetje!"
    assert "".join(deltas) == "Përshëndetje!"  # No duplication from response.completed!
    assert len(seen_requests) == 1
    url, headers, body = seen_requests[0]
    assert url == openai_auth.RESPONSES_URL
    assert headers["authorization"] == "Bearer fresh-oauth-token"
    assert headers["accept"] == "text/event-stream"
    assert body["store"] is False
    assert body["stream"] is True
    assert body["reasoning"] == {"effort": "low"}
    assert body["tools"][0]["type"] == "namespace"
    assert body["tools"][0]["name"] == "clips"
    for forbidden in ("temperature", "max_output_tokens", "previous_response_id"):
        assert forbidden not in body

    # Verify OAuth auth error NEVER falls back to billable OPENAI_API_KEY.
    def reject_oauth(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] != "Bearer sk-billable-key"
        return httpx.Response(401, text="invalid_token")

    with httpx.Client(transport=httpx.MockTransport(reject_oauth)) as client:
        with pytest.raises(clips_chat.ChatAuthError):
            clips_chat.call_responses_api(
                s,
                provider="oauth",
                model="gpt-6.1-terra",
                input_items=[{"role": "user", "content": "hi"}],
                client=client,
            )


def test_api_key_mode_flat_tools_and_json(settings):
    storage.ensure_layout(settings)
    s = settings.model_copy(
        update={"openai_api_key": SecretStr("sk-test-key"), "openai_model": "gpt-4.1-mini"}
    )
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Here are your films."}],
                    }
                ],
            },
        )

    provider, model = clips_chat.resolve_provider(s)
    assert provider == "api_key"
    assert model == "gpt-4.1-mini"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = clips_chat.call_responses_api(
            s,
            provider=provider,
            model=model,
            input_items=[{"role": "user", "content": "list movies"}],
            client=client,
        )
    assert res.text == "Here are your films."
    headers, body = seen[0]
    assert headers["authorization"] == "Bearer sk-test-key"
    assert body["stream"] is False
    assert body["tools"][0]["type"] == "function"
    assert "reasoning" not in body


def test_sse_fragmented_utf8_premature_eof_and_failed_after_text():
    # Split every 3 bytes right across UTF-8 multibyte chars ('ë', 'ç') and CRLF.
    full = (
        _sse_event(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": "Ç'kemi ëngjëll"},
        )
        + _sse_event(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "clips.search_movies",
                },
            },
        )
        + _sse_event(
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "delta": '{"query":null,',
            },
        )
        + _sse_event(
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "delta": '"sort":"popular","limit":5}',
            },
        )
        + _sse_event(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "clips.search_movies",
                    "arguments": '{"query":null,"sort":"popular","limit":5}',
                },
            },
        )
        + _sse_event(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [
                        {"type": "reasoning", "id": "rs_1", "summary": []},
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "clips.search_movies",
                            "arguments": '{"query":null,"sort":"popular","limit":5}',
                        },
                    ],
                },
            },
        )
    )
    chunks = [full[i : i + 3] for i in range(0, len(full), 3)]
    deltas: list[str] = []
    res = clips_chat.parse_sse_stream(iter(chunks), on_text_delta=deltas.append)
    assert res.text == "Ç'kemi ëngjëll"
    assert len(res.function_calls) == 1
    assert res.function_calls[0].short_name == "search_movies"
    assert res.function_calls[0].call_id == "call_1"
    assert any(it.get("type") == "reasoning" for it in res.output_items)

    # Premature EOF before response.completed must raise and never commit tool calls!
    truncated = _sse_event(
        "response.output_item.done",
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "c1",
                "name": "search_movies",
                "arguments": "{}",
            },
        },
    )
    with pytest.raises(clips_chat.ChatStreamError, match="prematurely"):
        clips_chat.parse_sse_stream(iter([truncated]))

    # response.failed after partial text must raise!
    failed = _sse_event(
        "response.output_text.delta", {"type": "response.output_text.delta", "delta": "Partial..."}
    ) + _sse_event(
        "response.failed",
        {"type": "response.failed", "response": {"error": {"message": "server exploded"}}},
    )
    with pytest.raises(clips_chat.ChatStreamError, match="server exploded"):
        clips_chat.parse_sse_stream(iter([failed]))


def test_full_multistep_turn_vision_guardrails_and_persistence(settings, monkeypatch):
    storage.ensure_layout(settings)
    _setup_oauth(settings, expired=False, model="gpt-6.1-terra")
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        copy_id = _seed_movie_row(conn, settings)
        session_id = clips_chat.create_session(conn)

        # Mock ffprobe & inspect_scene so the chat loop test is pure & fast.
        fake_probe = clips.SourceProbe(
            duration_ms=5_400_000,
            width=1920,
            height=1080,
            video_codec="h264",
            pix_fmt="yuv420p",
            audio=(clips.AudioStream(0, 1, "aac", "sq", 2, 48000, "Albanian"),),
        )
        monkeypatch.setattr(clips, "probe_source", lambda _p: fake_probe)
        monkeypatch.setattr(
            clips,
            "inspect_scene",
            lambda _c, _s, cid, s_ms, e_ms, mode, samples=6, audio_pos=0: {
                "mode": "frames",
                "copy_id": cid,
                "movie": "Mbreti Luan (1994)",
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_ms": 5_400_000,
                "frames": [
                    {
                        "at_ms": s_ms,
                        "label": "00:01:00.000",
                        "frame_url": f"/copies/{cid}/frame?t=60.0",
                    }
                ],
                "contact_sheet_b64": "ZmFrZWpwZWc=",
            },
        )

        recorded_inputs: list[list[dict]] = []
        step = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            recorded_inputs.append(body["input"])
            step["n"] += 1
            n = step["n"]
            if n == 1:
                output = [
                    {"type": "reasoning", "id": "rs_step1", "summary": []},
                    {
                        "type": "function_call",
                        "call_id": "call_search",
                        "namespace": "clips",
                        "name": "search_movies",
                        "arguments": json.dumps({"query": None, "sort": "popular", "limit": 5}),
                    },
                ]
            elif n == 2:
                output = [
                    {
                        "type": "function_call",
                        "call_id": "call_details",
                        "name": "clips.movie_details",
                        "arguments": json.dumps({"copy_id": copy_id}),
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_frames",
                        "name": "clips.inspect_scene",
                        "arguments": json.dumps(
                            {
                                "copy_id": copy_id,
                                "start_ms": 60_000,
                                "end_ms": 90_000,
                                "mode": "frames",
                                "samples": 4,
                            }
                        ),
                    },
                ]
            elif n == 3:
                output = [
                    {
                        "type": "function_call",
                        "call_id": "call_save",
                        "name": "save_clip",
                        "arguments": json.dumps(
                            {
                                "clip_id": None,
                                "copy_id": copy_id,
                                "start_ms": 60_000,
                                "end_ms": 85_000,
                                "name": "Hakuna Matata",
                                "aspect": "9:16",
                                "framing": "blur",
                                "crop_x": 0.5,
                                "audio_pos": 0,
                                "title_overlay": "Mbreti Luan",
                                "captions": False,
                                "render": True,
                            }
                        ),
                    }
                ]
            elif n == 4:
                # Extract saved clip_id from previous function_call_output.
                prev_out = json.loads(body["input"][-1]["output"])
                cid_saved = prev_out["clip"]["id"]
                output = [
                    {
                        "type": "function_call",
                        "call_id": "call_social",
                        "name": "clips.write_social_copy",
                        "arguments": json.dumps(
                            {
                                "clip_id": cid_saved,
                                "social_sq": "Skena më e bukur e Mbretit Luan!",
                                "social_en": "Iconic scene from The Lion King!",
                                "hashtags": "#mbretiluan #filma",
                            }
                        ),
                    }
                ]
            else:
                stream = _sse_event(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "delta": "Clip created and queued for rendering!",
                    },
                ) + _sse_event(
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "Clip created and queued for rendering!",
                                        }
                                    ],
                                }
                            ],
                        },
                    },
                )
                return httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, content=stream
                )

            stream = _sse_event(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {"status": "completed", "output": output},
                },
            )
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=stream
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            events = list(
                clips_chat.run_chat_turn(
                    conn,
                    settings,
                    session_id,
                    "Make a viral vertical clip from our most popular film",
                    http_client=client,
                )
            )

        ev_names = [e[0] for e in events]
        assert "movies" in ev_names
        assert "frames" in ev_names
        assert "clip" in ev_names
        assert ev_names[-1] == "done"

        # Check vision output & reasoning replay in step 3 input.
        step3_input = recorded_inputs[2]
        assert any(
            it.get("type") == "reasoning" and it.get("id") == "rs_step1" for it in step3_input
        )
        frame_out = next(
            it
            for it in step3_input
            if it.get("type") == "function_call_output" and it.get("call_id") == "call_frames"
        )
        assert isinstance(frame_out["output"], list)
        assert frame_out["output"][1]["type"] == "input_image"
        assert frame_out["output"][1]["image_url"] == "data:image/jpeg;base64,ZmFrZWpwZWc="

        # Verify SQLite persistence: NO base64 images, NO reasoning items, NO tokens stored!
        msgs = clips_chat.get_session_messages(conn, session_id)
        dumped = json.dumps(msgs)
        assert "ZmFrZWpwZWc=" not in dumped
        assert "rs_step1" not in dumped
        assert "valid-tok" not in dumped
        assert msgs[-1]["role"] == "assistant"
        assert "Clip created" in msgs[-1]["content"]

        # Verify clip + render job + social copy created in DB.
        clip_row = conn.execute(
            "SELECT * FROM clips WHERE session_id = ?", (session_id,)
        ).fetchone()
        assert clip_row is not None
        assert clip_row["name"] == "Hakuna Matata"
        assert clip_row["social_sq"] == "Skena më e bukur e Mbretit Luan!"
        assert clip_row["render_job_id"] is not None
    finally:
        conn.close()


def test_tool_runner_guardrails_dedup_budgets_and_id_injection(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        copy_id = _seed_movie_row(conn, settings)
        sid = clips_chat.create_session(conn)
        runner = clips_chat._ToolRunner(
            conn,
            settings,
            sid,
            allowed_copy_ids=set(),
            allowed_clip_ids=set(),
        )

        # Undiscovered copy_id is blocked.
        out, _, _, _ = runner.execute(
            clips_chat.FunctionCall("c1", "movie_details", json.dumps({"copy_id": copy_id}))
        )
        assert "search_movies first" in json.loads(out)["error"]

        # Undiscovered clip_id is blocked.
        out, _, _, _ = runner.execute(
            clips_chat.FunctionCall(
                "c2",
                "write_social_copy",
                json.dumps({"clip_id": 999, "social_sq": "a", "social_en": "b", "hashtags": "#c"}),
            )
        )
        assert "does not belong" in json.loads(out)["error"]

        # Dedup identical calls: 1st runs, 2nd returns cached note, 3rd blocks.
        args = json.dumps({"query": None, "sort": "popular", "limit": 5})
        o1, _, _, _ = runner.execute(clips_chat.FunctionCall("s1", "search_movies", args))
        o2, _, _, _ = runner.execute(clips_chat.FunctionCall("s2", "search_movies", args))
        o3, _, _, _ = runner.execute(clips_chat.FunctionCall("s3", "search_movies", args))
        assert "movies" in json.loads(o1)
        assert "Cached result" in json.loads(o2)["note"]
        assert "Duplicate tool call blocked" in json.loads(o3)["error"]
    finally:
        conn.close()
