"""Tests for continuous channel watching, source reservation, and vision movie detection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from aircheck import db, epg, recorder, watch
from aircheck.app import create_app
from aircheck.config import Settings


def _make_settings(tmp_path: Path) -> Settings:
    marker = tmp_path / "media" / ".aircheck-media"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("ok", encoding="utf-8")
    return Settings(
        _env_file=None,
        media_root=tmp_path / "media",
        scratch_root=tmp_path / "scratch",
        appdata_root=tmp_path / "appdata",
        media_markers=str(marker),
        workers_enabled=False,
    )


def _add_source(conn, name: str, *, watch_only: int = 0, max_connections: int = 1) -> int:
    with conn:
        return int(
            conn.execute(
                """INSERT INTO iptv_sources
                       (name, m3u_url, kind, max_connections, priority, enabled, watch_only)
                   VALUES (?, ?, 'm3u', ?, 1, 1, ?)""",
                (
                    name,
                    f"http://tuner.local/{name}.m3u",
                    max_connections,
                    watch_only,
                ),
            ).lastrowid
        )


def test_source_reserved_excluded_from_scheduled_recording(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)

    regular_id = _add_source(conn, "tuner1", max_connections=1)
    dedicated_id = _add_source(conn, "tuner2", max_connections=2)
    with conn:
        for sid in (regular_id, dedicated_id):
            conn.execute(
                """INSERT INTO channel_streams (channel, source_id, name, stream_url, priority)
                   VALUES ('cufo', ?, 'AL: CUFO', 'http://tuner.local/live/1.ts', 1)""",
                (sid,),
            )

    assert epg.connections(conn) == 3

    wid = watch.create_watch(
        conn,
        source_id=dedicated_id,
        stream_name="Kids Cinema 2",
        stream_url="http://tuner.local/live/2.ts",
        reserve_provider=True,
    )
    assert wid > 0

    assert epg.connections(conn) == 1
    streams = recorder.Recorder._streams(conn, "cufo")
    assert [r["source_id"] for r in streams] == [regular_id]

    rec = recorder.Recorder(s, lambda: conn)
    slot = rec._slot_checker(conn)
    assert slot(regular_id, object()) is True
    assert slot(dedicated_id, object()) is False
    conn.close()


def test_parse_detection_json_and_gemini_detector(tmp_path: Path):
    raw = """```json
    {
      "kind": "movie",
      "title": "The Lion King",
      "year": 1994,
      "confidence": "high",
      "is_credits": false,
      "reasoning": "Young Simba and Nala in the elephant graveyard, 2D animation."
    }
    ```"""
    res = watch.parse_detection_json(raw)
    assert res.kind == "movie"
    assert res.title == "The Lion King"
    assert res.year == 1994
    assert res.confidence == "high"
    assert res.is_credits is False

    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"\xff\xd8\xff\xd9")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        body = json.loads(request.content)
        parts = body["contents"][0]["parts"]
        assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "kind": "movie",
                                            "title": "Shrek",
                                            "year": 2001,
                                            "confidence": "high",
                                            "is_credits": False,
                                            "reasoning": "Green ogre and Donkey in swamp.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    det = watch.GeminiDetector("test-key", "gemini-2.5-flash", client=client)
    out = det(sheet)
    assert out.kind == "movie"
    assert out.title == "Shrek"
    assert out.year == 2001
    assert out.sheet_path == sheet


def test_build_contact_sheet_from_real_ts(tmp_path: Path):
    seg = tmp_path / "1000.ts"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=8",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
            "-c:v", "mpeg2video", "-c:a", "mp2", "-f", "mpegts", str(seg),
        ],
        check=True,
        timeout=30,
    )
    sheet = tmp_path / "out" / "sheet.jpg"
    built = watch.build_contact_sheet([seg], sheet, max_frames=6)
    assert built is not None
    assert built[0] == sheet
    assert built[1] >= 2
    assert sheet.stat().st_size > 1000
    info = recorder.probe_clip(sheet)
    assert info is not None
    assert info["width"] <= 1024 and info["height"] <= 512


def test_state_machine_hysteresis_ad_breaks_and_export(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "tuner2")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids 24/7",
        stream_url="http://tuner.local/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    exported: list[tuple[str, int, int]] = []

    def fake_export(c, st, watch_row, airing_row):
        exported.append(
            (airing_row["detected_title"], airing_row["started_at"], airing_row["ended_at"])
        )
        p = tmp_path / f"{airing_row['id']}.ts"
        with c:
            c.execute(
                "UPDATE watch_airings SET status = 'recorded', output_path = ? WHERE id = ?",
                (str(p), airing_row["id"]),
            )
        return p

    t0 = 1_700_000_000
    mid_probe = watch.ProbeResult(
        kind="movie", title="The Lion King", year=1994, tmdb_id=8587, confidence="high", wanted=True
    )
    cur = watch.apply_probe(
        conn, s, w(), mid_probe, seg_ts=t0 + 60, seg_end_ts=t0 + 120, now=t0 + 120,
        watch_started_at=t0, exporter=fake_export,
    )
    assert cur is not None and cur["joined_mid"] == 1

    watch.apply_probe(
        conn, s, w(), mid_probe, seg_ts=t0 + 3600, seg_end_ts=t0 + 3660, now=t0 + 3660,
        watch_started_at=t0, exporter=fake_export,
    )
    promo = watch.ProbeResult(kind="promo", confidence="high", reasoning="channel ident")
    watch.apply_probe(
        conn, s, w(), promo, seg_ts=t0 + 3900, seg_end_ts=t0 + 3960, now=t0 + 3960,
        watch_started_at=t0, exporter=fake_export,
    )
    toy = watch.ProbeResult(
        kind="movie", title="Toy Story", year=1995, tmdb_id=862, confidence="high", wanted=True
    )
    cur = watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 4200, seg_end_ts=t0 + 4260, now=t0 + 4260,
        watch_started_at=t0, exporter=fake_export,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story" and cur["joined_mid"] == 0
    assert exported == []

    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 5000, seg_end_ts=t0 + 5060, now=t0 + 5060,
        watch_started_at=t0, exporter=fake_export,
    )
    cur = watch.apply_probe(
        conn, s, w(), promo, seg_ts=t0 + 5300, seg_end_ts=t0 + 5360, now=t0 + 5360,
        watch_started_at=t0, exporter=fake_export,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story"
    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 6000, seg_end_ts=t0 + 6060, now=t0 + 6060,
        watch_started_at=t0, exporter=fake_export,
    )
    fluke = watch.ProbeResult(
        kind="movie", title="Cars", year=2006, tmdb_id=920, confidence="medium", wanted=True
    )
    cur = watch.apply_probe(
        conn, s, w(), fluke, seg_ts=t0 + 6600, seg_end_ts=t0 + 6660, now=t0 + 6660,
        watch_started_at=t0, exporter=fake_export,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story"
    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 8500, seg_end_ts=t0 + 8560, now=t0 + 8560,
        watch_started_at=t0, exporter=fake_export,
    )

    shrek = watch.ProbeResult(
        kind="movie", title="Shrek", year=2001, tmdb_id=808, confidence="high", wanted=False,
        wanted_reason="already owned",
    )
    watch.apply_probe(
        conn, s, w(), shrek, seg_ts=t0 + 8800, seg_end_ts=t0 + 8860, now=t0 + 8860,
        watch_started_at=t0, exporter=fake_export,
    )
    assert exported == []
    cur = watch.apply_probe(
        conn, s, w(), shrek, seg_ts=t0 + 9100, seg_end_ts=t0 + 9160, now=t0 + 9160,
        watch_started_at=t0, exporter=fake_export,
    )
    assert cur is not None and cur["detected_title"] == "Shrek"
    assert len(exported) == 1
    assert exported[0][0] == "Toy Story"
    conn.close()


def test_watch_web_routes(tmp_path: Path):
    s = _make_settings(tmp_path)
    app = create_app(s)
    with TestClient(app) as client:
        conn = app.state.db
        sid = _add_source(conn, "tuner2")

        r = client.get("/watch")
        assert r.status_code == 200
        assert "Continuous channel watch" in r.text

        r = client.post(
            "/watch",
            data={
                "source_id": str(sid),
                "stream_name": "Kids Cinema 2",
                "stream_url": "http://tuner.local/live/2.ts",
                "probe_interval_s": "300",
                "keep_hours": "6",
                "reserve_provider": "1",
                "auto_record": "1",
            },
            follow_redirects=True,
        )
        assert r.status_code == 200
        assert "Kids Cinema 2" in r.text
        src = conn.execute("SELECT watch_only FROM iptv_sources WHERE id = ?", (sid,)).fetchone()
        assert src["watch_only"] == 1

        rs = client.get("/sources")
        assert rs.status_code == 200
        assert "watch only" in rs.text

        wid = conn.execute("SELECT id FROM stream_watches").fetchone()["id"]
        assert client.post(f"/watch/{wid}/toggle", follow_redirects=True).status_code == 200
        assert (
            conn.execute("SELECT enabled FROM stream_watches WHERE id = ?", (wid,)).fetchone()[0]
            == 0
        )
        assert client.post(f"/watch/{wid}/delete", follow_redirects=True).status_code == 200
        assert conn.execute("SELECT count(*) FROM stream_watches").fetchone()[0] == 0


def test_adaptive_probe_intervals(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "tuner2")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids 24/7",
        stream_url="http://tuner.local/live/1.ts",
        probe_interval_s=300,
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    assert watch.next_probe_interval_s(conn, w(), t0) == (300, "scanning")

    promo = watch.ProbeResult(kind="promo", confidence="high")
    for k in range(3):
        watch.apply_probe(
            conn, s, w(), promo, seg_ts=t0 + k * 300, seg_end_ts=t0 + k * 300 + 60,
            now=t0 + k * 300 + 60,
        )
    assert watch.next_probe_interval_s(conn, w(), t0 + 1000) == (600, "idle")

    toy = watch.ProbeResult(
        kind="movie", title="Toy Story", year=1995, tmdb_id=862, confidence="high", wanted=True
    )
    watch.apply_probe(conn, s, w(), toy, seg_ts=t0 + 1200, seg_end_ts=t0 + 1260, now=t0 + 1260)
    assert watch.next_probe_interval_s(conn, w(), t0 + 1260) == (300, "confirming")

    watch.apply_probe(conn, s, w(), toy, seg_ts=t0 + 1500, seg_end_ts=t0 + 1560, now=t0 + 1560)
    assert watch.next_probe_interval_s(conn, w(), t0 + 1560) == (1200, "cruising")

    assert watch.next_probe_interval_s(conn, w(), t0 + 1200 + 76 * 60) == (300, "near end")

    shrek = watch.ProbeResult(
        kind="movie", title="Shrek", year=2001, tmdb_id=808, confidence="high", wanted=False
    )
    watch.apply_probe(conn, s, w(), shrek, seg_ts=t0 + 6000, seg_end_ts=t0 + 6060, now=t0 + 6060)
    assert watch.next_probe_interval_s(conn, w(), t0 + 6060) == (180, "confirming switch")

    watch.apply_probe(conn, s, w(), shrek, seg_ts=t0 + 6240, seg_end_ts=t0 + 6300, now=t0 + 6300)
    watch.apply_probe(conn, s, w(), shrek, seg_ts=t0 + 6540, seg_end_ts=t0 + 6600, now=t0 + 6600)
    assert watch.next_probe_interval_s(conn, w(), t0 + 6600) == (1500, "cruising (skip)")
    conn.close()


def test_single_probe_short_flickers_are_dropped(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "tuner2")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Mixed Kids",
        stream_url="http://tuner.local/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    a = watch.ProbeResult(kind="movie", title="Guess A", year=1998, confidence="high", wanted=False)
    b = watch.ProbeResult(kind="movie", title="Guess B", year=2000, confidence="high", wanted=False)
    ep = watch.ProbeResult(kind="episode", title="Tom and Jerry", year=1940, confidence="high")
    watch.apply_probe(conn, s, w(), a, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60)
    watch.apply_probe(conn, s, w(), b, seg_ts=t0 + 300, seg_end_ts=t0 + 360, now=t0 + 360)
    watch.apply_probe(conn, s, w(), ep, seg_ts=t0 + 600, seg_end_ts=t0 + 660, now=t0 + 660)

    assert conn.execute("SELECT count(*) FROM watch_airings").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM watch_probes").fetchone()[0] == 3
    conn.close()


def test_telegram_notifications_on_wanted_and_saved(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "tuner2")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema 2",
        stream_url="http://tuner.local/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    sent: list[str] = []

    def fake_send(text: str) -> bool:
        sent.append(text)
        return True

    t0 = 1_700_000_000
    skip_p = watch.ProbeResult(
        kind="movie", title="Shrek", year=2001, tmdb_id=808, confidence="high", wanted=False
    )
    watch.apply_probe(
        conn, s, w(), skip_p, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60, notify=fake_send
    )
    watch.apply_probe(
        conn, s, w(), skip_p, seg_ts=t0 + 300, seg_end_ts=t0 + 360, now=t0 + 360, notify=fake_send
    )
    assert sent == []

    promo = watch.ProbeResult(kind="promo", confidence="high")
    watch.apply_probe(
        conn, s, w(), promo, seg_ts=t0 + 600, seg_end_ts=t0 + 660, now=t0 + 660, notify=fake_send
    )
    wanted_p = watch.ProbeResult(
        kind="movie", title="Toy Story", year=1995, tmdb_id=862, confidence="high", wanted=True
    )
    watch.apply_probe(
        conn, s, w(), wanted_p, seg_ts=t0 + 900, seg_end_ts=t0 + 960, now=t0 + 960, notify=fake_send
    )
    assert sent == []
    watch.apply_probe(
        conn, s, w(), wanted_p, seg_ts=t0 + 1200, seg_end_ts=t0 + 1260, now=t0 + 1260,
        notify=fake_send,
    )
    assert len(sent) == 1
    assert "Toy Story (1995)" in sent[0]
    assert "Kids Cinema 2" in sent[0]
    assert "themoviedb.org/movie/862" in sent[0]
    watch.apply_probe(
        conn, s, w(), wanted_p, seg_ts=t0 + 1800, seg_end_ts=t0 + 1860, now=t0 + 1860,
        notify=fake_send,
    )
    assert len(sent) == 1

    next_wanted = watch.ProbeResult(
        kind="movie", title="Mulan", year=1998, tmdb_id=10674, confidence="high", wanted=True
    )
    watch.apply_probe(
        conn, s, w(), next_wanted, seg_ts=t0 + 5000, seg_end_ts=t0 + 5060, now=t0 + 5060,
        notify=fake_send,
    )
    assert len(sent) == 1
    watch.apply_probe(
        conn, s, w(), next_wanted, seg_ts=t0 + 5200, seg_end_ts=t0 + 5260, now=t0 + 5260,
        notify=fake_send,
    )
    assert len(sent) == 2
    assert "Mulan (1998)" in sent[1]
    conn.close()


def test_unrelated_mismatches_do_not_split_and_continuity_window(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "tuner2")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema 2",
        stream_url="http://tuner.local/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    lk3 = watch.ProbeResult(
        kind="movie", title="The Lion King 1½", year=2004, tmdb_id=11430,
        confidence="high", wanted=False,
    )
    watch.apply_probe(conn, s, w(), lk3, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60)
    assert watch.continuity_hint(conn, w(), t0 + 300) is None
    watch.apply_probe(conn, s, w(), lk3, seg_ts=t0 + 300, seg_end_ts=t0 + 360, now=t0 + 360)

    hint = watch.continuity_hint(conn, w(), t0 + 1200)
    assert hint is not None and "The Lion King 1½" in hint
    assert watch.continuity_hint(conn, w(), t0 + 70 * 60) is None

    guard = watch.ProbeResult(kind="episode", title="The Lion Guard", year=2016, confidence="high")
    lk1 = watch.ProbeResult(
        kind="movie", title="The Lion King", year=1994, tmdb_id=8587, confidence="high"
    )
    cur = watch.apply_probe(
        conn, s, w(), guard, seg_ts=t0 + 1000, seg_end_ts=t0 + 1060, now=t0 + 1060
    )
    assert cur is not None and cur["detected_title"] == "The Lion King 1½"
    cur = watch.apply_probe(
        conn, s, w(), lk1, seg_ts=t0 + 1200, seg_end_ts=t0 + 1260, now=t0 + 1260
    )
    assert cur is not None and cur["detected_title"] == "The Lion King 1½"
    conn.close()


def test_different_years_do_not_merge_and_case4_closes_after_gap(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema",
        stream_url="http://example.invalid/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    alice = watch.ProbeResult(
        kind="movie", title="Alice in Wonderland", year=1951, tmdb_id=12092,
        confidence="high", wanted=False,
    )
    watch.apply_probe(conn, s, w(), alice, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60)
    watch.apply_probe(conn, s, w(), alice, seg_ts=t0 + 300, seg_end_ts=t0 + 360, now=t0 + 360)

    pp2004 = watch.ProbeResult(
        kind="movie", title="The Prince and the Pauper", year=2004, tmdb_id=None,
        confidence="high", wanted=False,
    )
    pp1990 = watch.ProbeResult(
        kind="movie", title="The Prince and the Pauper", year=1990, tmdb_id=25831,
        confidence="high", wanted=True,
    )
    cur = watch.apply_probe(
        conn, s, w(), pp2004, seg_ts=t0 + 600, seg_end_ts=t0 + 660, now=t0 + 660
    )
    assert cur is not None and cur["detected_title"] == "Alice in Wonderland"
    cur = watch.apply_probe(
        conn, s, w(), pp1990, seg_ts=t0 + 900, seg_end_ts=t0 + 960, now=t0 + 960
    )
    assert cur is not None and cur["detected_title"] == "Alice in Wonderland"
    assert conn.execute("SELECT count(*) FROM watch_airings").fetchone()[0] == 1

    sp1 = watch.ProbeResult(
        kind="episode", title="Spirit Riding Free", year=2017, confidence="high"
    )
    cur = watch.apply_probe(
        conn, s, w(), sp1, seg_ts=t0 + 1500, seg_end_ts=t0 + 1560, now=t0 + 1560
    )
    assert cur is None
    row = conn.execute(
        "SELECT status FROM watch_airings WHERE detected_title = 'Alice in Wonderland'"
    ).fetchone()
    assert row["status"] == "skipped"
    conn.close()


def test_should_verify_and_two_tier_verification(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema",
        stream_url="http://example.invalid/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    shrek = watch.ProbeResult(
        kind="movie", title="Shrek 2", year=2004, tmdb_id=809, confidence="high", wanted=False
    )
    assert watch.should_verify_probe(conn, w(), shrek) is None
    watch.apply_probe(conn, s, w(), shrek, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60)

    hunch = watch.ProbeResult(
        kind="movie", title="The Hunchback of Notre Dame", year=1996,
        confidence="high", wanted=False,
    )
    assert watch.should_verify_probe(conn, w(), hunch) == "bouncing"

    wanted_guess = watch.ProbeResult(
        kind="movie", title="The Prince and the Pauper", year=1990, tmdb_id=25831,
        confidence="high", wanted=True,
    )
    assert watch.should_verify_probe(conn, w(), wanted_guess) == "wanted"

    low_guess = watch.ProbeResult(
        kind="movie", title="Some Film", year=2003, confidence="low", wanted=False
    )
    assert watch.should_verify_probe(conn, w(), low_guess) == "low confidence"

    ep = watch.ProbeResult(kind="episode", title="Sofia", confidence="low")
    assert watch.should_verify_probe(conn, w(), ep) is None

    sheet = tmp_path / "1700000300.jpg"
    sheet.write_bytes(b"\xff\xd8\xff\xd9")
    watcher = watch.Watcher(s, lambda: conn)
    calls: list[Path] = []

    def fake_verifier(p: Path) -> watch.ProbeResult:
        calls.append(p)
        return watch.ProbeResult(
            kind="movie", title="Little Longnose", year=2003, confidence="high", wanted=False
        )

    out = watcher._verify_if_needed(
        conn, w(), wanted_guess, sheet, [(t0 + 300, tmp_path / "seg.ts")],
        tmp_path, t0 + 360, lambda p: wanted_guess, fake_verifier, False,
    )
    assert len(calls) == 1
    assert out.title == "Little Longnose"
    conn.close()


def test_maybe_probe_skips_stale_segments(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema",
        stream_url="http://example.invalid/live/1.ts",
    )
    seg_dir = watch.watch_segments_dir(s, wid)
    seg_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_700_000_000
    (seg_dir / f"{t0}.ts").write_bytes(b"x" * 20_000)
    (seg_dir / f"{t0 + 60}.ts").write_bytes(b"x" * 20_000)

    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    watcher = watch.Watcher(s, lambda: conn, detector=lambda p: watch.ProbeResult(kind="promo"))
    watcher._maybe_probe(conn, w, now=float(t0 + 3600))
    assert wid not in watcher.inflight
    watcher._pool.shutdown(wait=False)
    conn.close()


def test_fallback_verifier_rotates_on_429_and_cools_down(tmp_path: Path):
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"\xff\xd8\xff\xd9")
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = request.url.path.split("/models/")[1].split(":")[0]
        seen_models.append(model)
        if model == "m1":
            return httpx.Response(429, json={"error": {"code": 429}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "kind": "movie",
                                            "title": "The Legend of the Titanic",
                                            "year": 1999,
                                            "confidence": "high",
                                            "is_credits": False,
                                            "reasoning": "Mouse in sailor shirt on Titanic.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    d1 = watch.GeminiDetector("k", "m1", max_retries=1, client=client)
    d2 = watch.GeminiDetector("k", "m2", max_retries=1, client=client)
    fb = watch.FallbackDetector([d1, d2])

    r1 = fb(sheet)
    assert r1.title == "The Legend of the Titanic"
    assert seen_models == ["m1", "m2"]

    r2 = fb(sheet)
    assert r2.title == "The Legend of the Titanic"
    assert seen_models == ["m1", "m2", "m2"]


def test_openai_oauth_flow_refresh_and_responses_detector(tmp_path: Path):
    import base64 as _b64
    from urllib.parse import parse_qs, urlparse

    from aircheck import openai_auth

    store = openai_auth.OpenAIAuthStore(tmp_path / "openai-auth.json")
    auth_url = store.start_oauth(
        redirect_uri="http://localhost:8080/watch/openai/callback",
        app_name="Aircheck",
    )
    parsed = urlparse(auth_url)
    qs = parse_qs(parsed.query)
    assert qs["client_id"] == ["dynamic_agent_client"]
    assert qs["code_challenge_method"] == ["S256"]
    assert "chatgpt.tokens.use.direct" in qs["scope"][0]
    assert qs["resource"] == ["https://api.openai.com/v1"]
    assert qs["ext_agent_host_id"][0].startswith("urn:uuid:")
    state = qs["state"][0]

    payload = _b64.urlsafe_b64encode(json.dumps({"email": "user@example.com"}).encode()).rstrip(
        b"="
    ).decode()
    fake_id = f"hdr.{payload}.sig"
    token_calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/token"):
            form = parse_qs(request.content.decode())
            token_calls.append(form)
            if form["grant_type"] == ["authorization_code"]:
                assert form["client_id"] == ["oaiapp_abc123"]
                assert form["resource"] == ["https://api.openai.com/v1"]
                return httpx.Response(
                    200,
                    json={
                        "access_token": "tok_1",
                        "refresh_token": "ref_1",
                        "expires_in": 10,
                        "id_token": fake_id,
                    },
                )
            assert form["grant_type"] == ["refresh_token"]
            assert form["refresh_token"] == ["ref_1"]
            return httpx.Response(
                200,
                json={"access_token": "tok_2", "refresh_token": "ref_2", "expires_in": 3600},
            )
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(
                200, json={"data": [{"id": "gpt-5-mini"}, {"id": "gpt-4.1-mini"}]}
            )
        if request.url.path.endswith("/v1/responses"):
            assert request.headers["authorization"] == "Bearer tok_2"
            body = json.loads(request.content)
            assert body["model"] == "gpt-5-mini"
            assert body["reasoning"] == {"effort": "low"}
            img = body["input"][0]["content"][1]
            assert img["type"] == "input_image"
            assert img["image_url"].startswith("data:image/jpeg;base64,")
            return httpx.Response(
                200,
                json={
                    "output_text": json.dumps(
                        {
                            "kind": "movie",
                            "title": "Little Longnose",
                            "year": 2003,
                            "confidence": "high",
                            "is_credits": False,
                            "reasoning": "Jacob and the King from Little Longnose.",
                        }
                    )
                },
            )
        if request.url.path.endswith("/oauth/revoke"):
            return httpx.Response(200)
        raise AssertionError(f"unexpected URL {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cb = (
        f"http://localhost:8080/watch/openai/callback"
        f"?code=auth_code_1&state={state}&client_id=oaiapp_abc123"
    )
    st = store.complete_oauth_from_url(cb, client=client)
    assert st["connected"] is True
    assert st["email"] == "user@example.com"
    assert st["client_id"] == "oaiapp_abc123"
    assert st["model"] == "gpt-5-mini"

    url2 = store.start_oauth(redirect_uri="http://localhost:8080/watch/openai/callback")
    assert parse_qs(urlparse(url2).query)["client_id"] == ["oaiapp_abc123"]

    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"\xff\xd8\xff\xd9")
    det = watch.OpenAIDetector(store=store, model="gpt-5-mini", client=client)
    out = det(sheet)
    assert out.title == "Little Longnose"
    assert out.year == 2003
    assert len(token_calls) == 2

    st2 = store.update_preferences(mode="verifier", model="gpt-4.1-mini")
    assert st2["mode"] == "verifier" and st2["model"] == "gpt-4.1-mini"
    store.logout(client=client)
    assert store.status()["connected"] is False


def test_title_card_switches_immediately_and_stuck_unknown_verifies_once(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids Cinema",
        stream_url="http://example.invalid/live/1.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    arrietty = watch.ProbeResult(
        kind="movie", title="Arrietty", year=2010, tmdb_id=51739, confidence="high", wanted=False
    )
    watch.apply_probe(conn, s, w(), arrietty, seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60)
    watch.apply_probe(conn, s, w(), arrietty, seg_ts=t0 + 300, seg_end_ts=t0 + 360, now=t0 + 360)

    annabelle = watch.ProbeResult(
        kind="movie", title="Annabelle's Wish", year=1997, tmdb_id=13664,
        confidence="high", is_credits=True, wanted=False,
    )
    cur = watch.apply_probe(
        conn, s, w(), annabelle, seg_ts=t0 + 600, seg_end_ts=t0 + 660, now=t0 + 660
    )
    assert cur is not None and cur["detected_title"] == "Annabelle's Wish"
    assert cur["probes"] == 2

    unk = watch.ProbeResult(kind="unknown", confidence="low")
    assert watch.should_verify_probe(conn, w(), unk) is None
    watch.apply_probe(conn, s, w(), unk, seg_ts=t0 + 900, seg_end_ts=t0 + 960, now=t0 + 960)
    assert watch.should_verify_probe(conn, w(), unk) == "stuck unknown"
    watch.apply_probe(conn, s, w(), unk, seg_ts=t0 + 1200, seg_end_ts=t0 + 1260, now=t0 + 1260)
    assert watch.should_verify_probe(conn, w(), unk) is None
    conn.close()


def _raw_frame(path: Path, rgb) -> None:
    """Write a 320x180 RGB numpy frame to `path` as a PNG."""
    import numpy as np

    arr = np.asarray(rgb, dtype=np.uint8)
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-i", "-",
            "-frames:v", "1", str(path),
        ],
        input=arr.tobytes(),
        check=True,
        timeout=30,
    )  # fmt: skip


def test_text_frames_are_picked_and_repeats_dropped(tmp_path: Path):
    import numpy as np

    rng = np.random.default_rng(0)
    # Pale sky with yellow "lettering": dense thin strokes in two horizontal bands.
    card = np.zeros((180, 320, 3), dtype=np.uint8)
    card[:] = (150, 200, 240)
    for band in (60, 100):
        for x in range(40, 280, 4):
            if rng.random() < 0.8:
                card[band : band + 14, x : x + 2] = (255, 220, 0)
    other = np.zeros_like(card)
    other[:] = (150, 200, 240)
    for band in (40, 120):  # a different card: lettering on other lines
        for x in range(30, 290, 3):
            if rng.random() < 0.8:
                other[band : band + 14, x : x + 1] = (255, 220, 0)
    plain = np.zeros((180, 320, 3), dtype=np.uint8)
    plain[:] = (90, 140, 60)
    plain[40:140, 120:200] = (200, 60, 60)  # one big flat shape, no text

    paths = []
    for name, img in (("a", plain), ("b", card), ("c", card), ("d", other)):
        p = tmp_path / f"{name}.png"
        _raw_frame(p, img)
        paths.append(p)

    feats = {p.stem: watch._text_features(p) for p in paths}
    assert feats["b"][0] >= watch.TEXT_MIN_SCORE
    assert feats["a"][0] < watch.TEXT_MIN_SCORE
    picked = watch._select_text(paths, 5)
    # The plain frame is skipped and the repeated card counts once.
    assert [p.stem for p in picked] in (["b", "d"], ["d", "b"], ["c", "d"], ["d", "c"])


def test_stuck_unknown_verifies_on_the_whole_unknown_stretch(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn,
        source_id=sid,
        stream_name="Kids 24/7",
        stream_url="http://tuner.local/kids.ts",
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    seg_dir = watch.watch_segments_dir(s, wid)
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=5:duration=3,hue=h={i * 36}",
                "-c:v", "mpeg2video", "-f", "mpegts", str(seg_dir / f"{t0 + i * 60}.ts"),
            ],
            check=True,
            timeout=30,
        )  # fmt: skip

    # A known programme probed on segments t0 and t0+60, then two unknowns.
    known = watch.ProbeResult(kind="episode", title="Tom and Jerry", confidence="high")
    watch.apply_probe(conn, s, w(), known, seg_ts=t0, seg_end_ts=t0 + 120, now=t0 + 140)
    unk = watch.ProbeResult(kind="unknown", confidence="low")
    watch.apply_probe(
        conn, s, w(), unk, seg_ts=t0 + 300, seg_end_ts=t0 + 420, now=t0 + 440
    )
    assert watch.should_verify_probe(conn, w(), unk) == "stuck unknown"

    segs = [(t0 + 480, seg_dir / f"{t0 + 480}.ts"), (t0 + 540, seg_dir / f"{t0 + 540}.ts")]
    stretch = watch._unknown_stretch_segments(conn, seg_dir, wid, segs)
    # Everything after the known probe's two segments, up to the newest probed segment.
    assert stretch == [seg_dir / f"{t0 + i * 60}.ts" for i in range(2, 10)]

    sheet = watch.watch_sheets_dir(s, wid) / f"{t0 + 600}.jpg"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(b"\xff\xd8\xff\xd9")
    seen: list[Path] = []

    def fake_verifier(p: Path) -> watch.ProbeResult:
        seen.append(p)
        return watch.ProbeResult(
            kind="movie", title="The Emperor's New Clothes", year=1991, confidence="high"
        )

    watcher = watch.Watcher(s, lambda: conn)
    out = watcher._verify_if_needed(
        conn, w(), unk, sheet, segs, seg_dir, t0 + 600, lambda p: unk, fake_verifier, False
    )
    watcher._pool.shutdown(wait=False)
    assert out.title == "The Emperor's New Clothes"
    assert seen and seen[0].name == f"{t0 + 600}-verify.jpg" and seen[0].stat().st_size > 1000
    conn.close()
