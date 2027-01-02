"""Tests for continuous channel watching, source reservation, and vision movie detection."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from aircheck import db, epg, recorder, watch
from aircheck.app import create_app
from aircheck.config import Settings
from aircheck.tmdb import TmdbMovie
from aircheck.wanted import why_not_wanted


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


def _save_due(conn, s, now: int, exporter) -> None:
    """What the watcher does with the films that are certainly over by `now`."""
    for a in watch.due_exports(conn, now):
        w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (a["watch_id"],)).fetchone()
        watch.finalize_airing(
            conn, s, w, a, ended_at=a["ended_at"], next_ts=now, exporter=exporter
        )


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
        watch_started_at=t0,
    )
    assert cur is not None and cur["joined_mid"] == 1

    watch.apply_probe(
        conn, s, w(), mid_probe, seg_ts=t0 + 3600, seg_end_ts=t0 + 3660, now=t0 + 3660,
        watch_started_at=t0,
    )
    promo = watch.ProbeResult(kind="promo", confidence="high", reasoning="channel ident")
    watch.apply_probe(
        conn, s, w(), promo, seg_ts=t0 + 3900, seg_end_ts=t0 + 3960, now=t0 + 3960,
        watch_started_at=t0,
    )
    toy = watch.ProbeResult(
        kind="movie", title="Toy Story", year=1995, tmdb_id=862, confidence="high", wanted=True
    )
    cur = watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 4200, seg_end_ts=t0 + 4260, now=t0 + 4260,
        watch_started_at=t0,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story" and cur["joined_mid"] == 0
    assert exported == []

    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 5000, seg_end_ts=t0 + 5060, now=t0 + 5060,
        watch_started_at=t0,
    )
    cur = watch.apply_probe(
        conn, s, w(), promo, seg_ts=t0 + 5300, seg_end_ts=t0 + 5360, now=t0 + 5360,
        watch_started_at=t0,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story"
    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 6000, seg_end_ts=t0 + 6060, now=t0 + 6060,
        watch_started_at=t0,
    )
    fluke = watch.ProbeResult(
        kind="movie", title="Cars", year=2006, tmdb_id=920, confidence="medium", wanted=True
    )
    cur = watch.apply_probe(
        conn, s, w(), fluke, seg_ts=t0 + 6600, seg_end_ts=t0 + 6660, now=t0 + 6660,
        watch_started_at=t0,
    )
    assert cur is not None and cur["detected_title"] == "Toy Story"
    watch.apply_probe(
        conn, s, w(), toy, seg_ts=t0 + 8500, seg_end_ts=t0 + 8560, now=t0 + 8560,
        watch_started_at=t0,
    )

    shrek = watch.ProbeResult(
        kind="movie", title="Shrek", year=2001, tmdb_id=808, confidence="high", wanted=False,
        wanted_reason="already owned",
    )
    watch.apply_probe(
        conn, s, w(), shrek, seg_ts=t0 + 8800, seg_end_ts=t0 + 8860, now=t0 + 8860,
        watch_started_at=t0,
    )
    assert exported == []
    cur = watch.apply_probe(
        conn, s, w(), shrek, seg_ts=t0 + 9100, seg_end_ts=t0 + 9160, now=t0 + 9160,
        watch_started_at=t0,
    )
    assert cur is not None and cur["detected_title"] == "Shrek"
    # Saved once it can no longer turn out to be still on.
    assert exported == []
    end = conn.execute("SELECT * FROM watch_airings WHERE ended_at IS NOT NULL").fetchall()[-1]
    assert watch.is_ending(end)
    _save_due(conn, s, end["ended_at"] + watch.EXPORT_AFTER_S - 60, fake_export)
    assert exported == []
    _save_due(conn, s, end["ended_at"] + watch.EXPORT_AFTER_S, fake_export)
    assert [e[0] for e in exported] == ["Toy Story"]
    conn.close()


def test_watch_web_routes(tmp_path: Path):
    s = _make_settings(tmp_path)
    app = create_app(s)
    with TestClient(app) as client:
        conn = app.state.db
        sid = _add_source(conn, "tuner2")

        r = client.get("/watch")
        assert r.status_code == 200
        assert "Channel watch" in r.text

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


@pytest.mark.parametrize(
    ("year", "keep", "expected"),
    [
        (2024, 0, "skipped"),
        (2013, 0, "skipped"),
        (2012, 0, "recorded"),
        (None, 0, "recorded"),
        (2024, 1, "recorded"),  # Save was pressed
    ],
)
def test_film_without_tmdb_match_goes_by_detected_year(
    tmp_path: Path, year: int | None, keep: int, expected: str
):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn,
        source_id=_add_source(conn, "dedicated"),
        stream_name="Kids Cinema 2",
        stream_url="http://example.invalid/live/7708.ts",
        reserve_provider=True,
    )
    t0 = 1_700_000_000
    aid = conn.execute(
        """INSERT INTO watch_airings (watch_id, status, detected_title, detected_year, kind,
               confidence, started_at, last_seen_at, probes, joined_mid, keep_requested)
           VALUES (?, 'watching', 'Unlisted Film', ?, 'movie', 'medium', ?, ?, 5, 0, ?)""",
        (wid, year, t0, t0 + 5400, keep),
    ).lastrowid
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    airing = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    got = watch.finalize_airing(
        conn, s, w, airing, ended_at=t0 + 5400, exporter=lambda *_: tmp_path / "film.ts"
    )
    assert got == expected
    if expected == "skipped":
        note = conn.execute("SELECT note FROM watch_airings WHERE id = ?", (aid,)).fetchone()[0]
        assert note == f"not wanted: from {year}"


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


def test_opening_frames_only_verify_the_film_they_belong_to(tmp_path: Path, monkeypatch):
    """Another film came on while the last one was still open: its opening frames must not
    overrule the new reading, and the page shows what is on now."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn,
        source_id=_add_source(conn, "dedicated"),
        stream_name="KIDS",
        stream_url="http://example.invalid/live/1.ts",
    )
    t0 = 1_700_000_000
    seg_dir = watch.watch_segments_dir(s, wid)
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i in range(12):
        (seg_dir / f"{t0 + i * 60}.ts").write_bytes(b"x")
    segs = [(t0 + i * 60, seg_dir / f"{t0 + i * 60}.ts") for i in (10, 11)]

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    def film(title: str, year: int, wanted: bool) -> watch.ProbeResult:
        return watch.ProbeResult(
            kind="movie", title=title, year=year, confidence="high", wanted=wanted
        )

    watch.apply_probe(
        conn, s, w(), film("Old Film", 2013, False), seg_ts=t0, seg_end_ts=t0 + 60, now=t0 + 60
    )
    with conn:
        conn.execute("UPDATE watch_airings SET started_at = ?, joined_mid = 0", (t0,))

    def fake_sheet(paths, out, **kw):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return out, len(paths)

    monkeypatch.setattr(watch, "build_contact_sheet", fake_sheet)
    monkeypatch.setattr(watch, "resolve_probe", lambda conn, s, p: p)
    monkeypatch.setattr(watch.recorder, "segment_length", lambda p: 60.0)
    sheet = watch.watch_sheets_dir(s, wid) / f"{t0 + 720}.jpg"
    seen: list[str] = []

    def run(title: str, year: int) -> watch.ProbeResult:
        def det(p: Path, context: str | None = None) -> watch.ProbeResult:
            seen.append(p.name)
            res = film(title, year, True)
            res.sheet_path = p
            return res

        watcher = watch.Watcher(s, lambda: db.connect(s.db_path))
        try:
            out = watcher._verify_if_needed(
                conn, w(), det(sheet), sheet, segs, seg_dir, t0 + 720, det, det, False
            )
            watcher._run_probe(wid, segs, det, det, t0 + 720, t0)
        finally:
            watcher._pool.shutdown(wait=False)
        return out

    run("Old Film", 2013)
    assert f"{t0 + 720}-verify.jpg" in seen  # its own opening still helps
    shown = conn.execute("SELECT sheet_path FROM watch_probes ORDER BY id DESC").fetchone()[0]
    assert shown == str(sheet)
    seen.clear()
    run("New Film", 2012)
    assert set(seen) == {sheet.name}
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


def test_watch_airing_titles_link_to_copy_or_tmdb(tmp_path: Path):
    """There is no per-title page: an owned film links to its copy, any other to TMDB."""
    s = _make_settings(tmp_path)
    app = create_app(s)
    with TestClient(app) as client:
        conn = app.state.db
        sid = _add_source(conn, "tuner3")
        with conn:
            wid = conn.execute(
                """INSERT INTO stream_watches (source_id, channel_key, stream_name, stream_url)
                   VALUES (?, 'kids', 'Kids', 'http://tuner.local/live/3.ts')""",
                (sid,),
            ).lastrowid
            owned = conn.execute(
                "INSERT INTO titles (kind, tmdb_id, title_en, year) "
                "VALUES ('movie', 862, 'Toy Story', 1995)"
            ).lastrowid
            copy_id = conn.execute(
                """INSERT INTO copies (title_id, dub_label, path, source_kind, health, height)
                   VALUES (?, 'unknown', ?, 'iptv', 'ok', 1080)""",
                (owned, str(tmp_path / "t.mkv")),
            ).lastrowid
            not_owned = conn.execute(
                "INSERT INTO titles (kind, tmdb_id, title_en, year) "
                "VALUES ('movie', 808, 'Shrek', 2001)"
            ).lastrowid
            for title_id, tmdb_id, name, start in (
                (owned, 862, "Toy Story", 1000),
                (not_owned, None, "Shrek", 2000),
                (None, None, "Mystery", 3000),
            ):
                conn.execute(
                    """INSERT INTO watch_airings (watch_id, status, tmdb_id, title_id,
                           detected_title, kind, started_at, last_seen_at)
                       VALUES (?, 'skipped', ?, ?, ?, 'movie', ?, ?)""",
                    (wid, tmdb_id, title_id, name, start, start + 600),
                )
        page = client.get("/watch").text
        assert "/titles/" not in page
        assert f'href="/copies/{copy_id}"' in page
        assert 'href="https://www.themoviedb.org/movie/808"' in page
        assert "<strong>Mystery</strong>" in page


def _segs(folder: Path, starts: list[int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for ts in starts:
        (folder / f"{ts}.ts").write_bytes(b"\x47" * 188)


def test_live_playlist_slides_and_detects_pts_discontinuities(tmp_path: Path, monkeypatch):
    bounds: dict[str, tuple[float, float]] = {
        "1000.ts": (1.4, 60.0),
        "1060.ts": (61.4, 60.0),
        "1120.ts": (121.4, 60.0),
        "1180.ts": (181.4, 60.0),
        "1240.ts": (241.4, 12.0),  # cut short by a restart
        # Capture restarted only 2 s later: wall clock looks continuous, PTS resets to 1.4.
        "1254.ts": (1.4, 60.0),
        # Initial stream pre-buffer burst delivered 60 s in 30 s of wall time: PTS is continuous.
        "1284.ts": (61.4, 60.0),
        "1344.ts": (121.4, 60.0),
    }
    monkeypatch.setattr(recorder, "segment_bounds", lambda p: bounds.get(p.name))
    monkeypatch.setattr(watch, "_live_seq", {})
    monkeypatch.setattr(watch, "_live_bounds", {})
    monkeypatch.setattr(watch, "_live_target_dur", {})
    seg = tmp_path / "segments"
    assert watch.live_playlist(seg, 9) is None
    _segs(seg, [1000])  # still being written
    assert watch.live_playlist(seg, 9) is None

    _segs(seg, [1060, 1120, 1180])
    text = watch.live_playlist(seg, 9, window=2)
    assert "#EXT-X-MEDIA-SEQUENCE:0" in text
    assert "live/1060.ts" in text and "live/1120.ts" in text
    assert "1180.ts" not in text  # the newest file is still growing
    assert "1000.ts" not in text  # outside the window
    assert "#EXT-X-TARGETDURATION:65" in text

    # One more minute: the window slides and numbering carries on from the last reload.
    _segs(seg, [1240])
    text = watch.live_playlist(seg, 9, window=2)
    assert "#EXT-X-MEDIA-SEQUENCE:1" in text
    assert text.index("live/1120.ts") < text.index("live/1180.ts")
    assert "#EXT-X-DISCONTINUITY\n" not in text

    # Fast restart (1240 -> 1254) resets PTS so it MUST emit #EXT-X-DISCONTINUITY,
    # while the burst segment (1254 -> 1284, 30 s wall time, continuous PTS) MUST NOT.
    _segs(seg, [1254, 1284, 1344])
    text = watch.live_playlist(seg, 9, window=3)
    assert "#EXT-X-DISCONTINUITY\n#EXTINF:60.000,\nlive/1254.ts" in text
    assert "#EXT-X-DISCONTINUITY\n#EXTINF:60.000,\nlive/1284.ts" not in text
    assert "#EXT-X-DISCONTINUITY-SEQUENCE:0" in text

    # Sliding past the discontinuity increments DISCONTINUITY-SEQUENCE.
    text = watch.live_playlist(seg, 9, window=2)
    assert "live/1254.ts" in text and "live/1284.ts" in text
    assert "#EXT-X-DISCONTINUITY-SEQUENCE:1" in text
    assert "#EXT-X-MEDIA-SEQUENCE:4" in text

    # Stale buffer (capture stopped > 5 min ago) returns None.
    assert watch.live_playlist(seg, 9, now=time.time() + watch.LIVE_STALE_S + 10) is None


def test_live_playlist_handles_deleted_middle_segment(tmp_path: Path, monkeypatch):
    bounds = {f"{1000 + i * 60}.ts": (1.4 + i * 60.0, 60.0) for i in range(6)}
    monkeypatch.setattr(recorder, "segment_bounds", lambda p: bounds.get(p.name))
    monkeypatch.setattr(watch, "_live_seq", {})
    monkeypatch.setattr(watch, "_live_bounds", {})
    monkeypatch.setattr(watch, "_live_target_dur", {})
    seg = tmp_path / "segments"
    _segs(seg, [1000, 1060, 1120, 1180, 1240])
    text = watch.live_playlist(seg, 11, window=4)
    assert "#EXT-X-MEDIA-SEQUENCE:0" in text
    # Delete a previously served middle segment: emitted list keeps only the contiguous tail.
    (seg / "1060.ts").unlink()
    text = watch.live_playlist(seg, 11, window=4)
    assert "1000.ts" not in text and "1060.ts" not in text
    assert "live/1120.ts" in text and "live/1180.ts" in text
    assert "#EXT-X-MEDIA-SEQUENCE:2" in text


def test_watch_live_routes_serve_the_buffer(tmp_path: Path, monkeypatch):
    bounds = {"5000.ts": (1.4, 60.0), "5060.ts": (61.4, 60.0), "5120.ts": (121.4, 60.0)}
    monkeypatch.setattr(recorder, "segment_bounds", lambda p: bounds.get(p.name))
    monkeypatch.setattr(watch, "_live_seq", {})
    monkeypatch.setattr(watch, "_live_bounds", {})
    monkeypatch.setattr(watch, "_live_target_dur", {})
    s = _make_settings(tmp_path)
    app = create_app(s)
    with TestClient(app) as client:
        assert client.get("/watch/7/live.m3u8").status_code == 404
        _segs(watch.watch_segments_dir(s, 7), [5000, 5060, 5120])
        r = client.get("/watch/7/live.m3u8")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/vnd.apple.mpegurl")
        assert r.headers["cache-control"] == "no-store"
        assert "live/5000.ts" in r.text and "live/5060.ts" in r.text
        head_pl = client.head("/watch/7/live.m3u8")
        assert head_pl.status_code == 200 and head_pl.text == ""
        seg = client.get("/watch/7/live/5060.ts")
        assert seg.status_code == 200 and seg.headers["content-type"] == "video/mp2t"
        assert client.head("/watch/7/live/5060.ts").status_code == 200
        assert client.get("/watch/7/live/9999.ts").status_code == 404
        assert client.get("/watch/7/live/..%2Fx.ts").status_code == 404


def test_continuity_keeps_an_unidentified_film_open(tmp_path: Path):
    """Unknown probes inside an open film are compared with the film's own earlier frames;
    a confident "same programme" keeps it open past the ad-break limit without counting
    as an identification, and a "no" lets it close as before."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    sid = _add_source(conn, "dedicated")
    wid = watch.create_watch(
        conn, source_id=sid, stream_name="E KIDS", stream_url="http://example.invalid/live/1.ts"
    )

    def w():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    t0 = 1_700_000_000
    seg_dir = watch.watch_segments_dir(s, wid)
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i in (0, 1, 30, 31):
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=5:duration=3,hue=h={i * 9}",
                "-c:v", "mpeg2video", "-f", "mpegts", str(seg_dir / f"{t0 + i * 60}.ts"),
            ],
            check=True,
            timeout=30,
        )  # fmt: skip

    film = watch.ProbeResult(
        kind="movie", title="The Trojan Dog", year=1999, tmdb_id=124154, confidence="medium",
        wanted=True,
    )
    cur = watch.apply_probe(conn, s, w(), film, seg_ts=t0, seg_end_ts=t0 + 120, now=t0 + 140)
    assert cur is not None

    sheet = watch.watch_sheets_dir(s, wid) / f"{t0 + 1900}.jpg"
    built = watch.build_contact_sheet(
        [seg_dir / f"{t0 + 1800}.ts", seg_dir / f"{t0 + 1860}.ts"], sheet
    )
    assert built is not None

    class FakeDetector:
        def __init__(self, answer: watch.ContinuityResult):
            self.answer = answer
            self.seen: list[Path] = []

        def __call__(self, p: Path) -> watch.ProbeResult:  # pragma: no cover - unused
            raise AssertionError("identification is not asked here")

        def same_programme(self, p: Path) -> watch.ContinuityResult:
            self.seen.append(p)
            return self.answer

    yes = FakeDetector(watch.ContinuityResult(True, "high", "same mice and cats"))
    unk = watch.ProbeResult(kind="unknown", confidence="low", reasoning="clothed mice")
    out = watch.check_continuity(conn, w(), unk, built[0], seg_dir, yes, t0 + 1900)
    assert out.continues is True
    assert "same as The Trojan Dog" in out.reasoning
    stacked = yes.seen[0]
    assert stacked.name == f"{t0 + 1900}-continuity.jpg" and stacked.stat().st_size > 1000

    # 25 min of unknowns (past MAX_AD_BREAK_S), each matched by the continuity check.
    for k in range(6):
        ts = t0 + 300 + k * 300
        probe = watch.ProbeResult(kind="unknown", confidence="low", continues=True)
        cur = watch.apply_probe(conn, s, w(), probe, seg_ts=ts, seg_end_ts=ts + 120, now=ts + 140)
    assert cur is not None and cur["status"] == "watching"
    assert cur["probes"] == 1 and cur["confidence"] == "medium"
    assert cur["last_seen_at"] == t0 + 300 + 5 * 300 + 120
    hits = conn.execute(
        "SELECT COUNT(*) FROM watch_probes WHERE airing_id = ? AND kind = 'unknown'", (cur["id"],)
    ).fetchone()[0]
    assert hits == 6

    # A "no" (or a low-confidence yes) does not keep it open.
    for answer in (
        watch.ContinuityResult(False, "high", "different characters"),
        watch.ContinuityResult(True, "low", "hard to tell"),
    ):
        p = watch.ProbeResult(kind="unknown", confidence="low")
        det = FakeDetector(answer)
        out = watch.check_continuity(conn, w(), p, built[0], seg_dir, det, t0 + 1900)
        assert out.continues is False

    # Not asked: past the run cap, for non-unknown probes, or for plain-callable detectors.
    capped = FakeDetector(watch.ContinuityResult(True, "high", ""))
    late = t0 + watch.CONTINUITY_MAX_RUN_S + 60
    p = watch.ProbeResult(kind="unknown", confidence="low")
    assert watch.check_continuity(conn, w(), p, built[0], seg_dir, capped, late).continues is False
    promo = watch.ProbeResult(kind="promo", confidence="high")
    assert watch.check_continuity(conn, w(), promo, built[0], seg_dir, capped, t0 + 1900) is promo
    assert not capped.seen
    p = watch.ProbeResult(kind="unknown", confidence="low")
    assert watch.check_continuity(conn, w(), p, built[0], seg_dir, lambda x: p, t0 + 1900) is p

    # Without continuity, misses past MAX_AD_BREAK_S close the film at the last sighting.
    for k in range(6):
        ts = t0 + 2100 + k * 240
        probe = watch.ProbeResult(kind="unknown", confidence="low")
        watch.apply_probe(conn, s, w(), probe, seg_ts=ts, seg_end_ts=ts + 120, now=ts + 140)
    row = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()
    assert row["ended_at"] is not None  # over; matched often enough to be saved
    assert row["ended_at"] >= t0 + 1920
    conn.close()


def test_gemini_and_fallback_continuity_question(tmp_path: Path):
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"\xff\xd8\xff\xd9")
    asked: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        asked.append(body)
        if "gemini-bad" in str(request.url):
            return httpx.Response(503)
        text = json.dumps({"same": True, "confidence": "medium", "reasoning": "same mice"})
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bad = watch.GeminiDetector("k", "gemini-bad", client=client, max_retries=1)
    good = watch.GeminiDetector("k", "gemini-good", client=client)
    res = watch.FallbackDetector([bad, good]).same_programme(sheet)
    assert res == watch.ContinuityResult(True, "medium", "same mice")
    cfg = asked[-1]["generationConfig"]
    assert cfg["responseSchema"] == watch.CONTINUITY_SCHEMA
    assert "BOTTOM" in asked[-1]["contents"][0]["parts"][0]["text"]
    assert watch.parse_continuity_json('{"same": "yes", "confidence": "x"}') == (
        watch.ContinuityResult(False, "low", "")
    )


def _saving(tmp_path: Path):
    """A watch with Narnia (not wanted) on air after Space Chimps; returns a prober."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn, source_id=_add_source(conn, "p"), stream_name="Kids",
        stream_url="http://example.invalid/1.ts",
    )  # fmt: skip
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, tmdb_id, title_en, year)
               VALUES ('movie', 411, 'Narnia', 2005)"""
        ).lastrowid
    spans: list[tuple[int, int]] = []

    def export(c, st, w, a):
        spans.append(watch.export_span(c, a))
        with c:
            c.execute("UPDATE watch_airings SET status = 'recorded' WHERE id = ?", (a["id"],))
        return tmp_path / "x.ts"

    def row():
        return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

    def probe(title: str, tmdb: int, ts: int, *, card: bool = False):
        p = watch.ProbeResult(
            kind="movie", title=title, tmdb_id=tmdb, confidence="high", is_credits=card,
            wanted=False, wanted_reason="not animated", title_id=tid if tmdb == 411 else None,
        )  # fmt: skip
        _save_due(conn, s, ts, export)
        return watch.apply_probe(conn, s, row(), p, seg_ts=ts, seg_end_ts=ts + 60, now=ts + 60)

    probe("Space Chimps", 11802, 10_000)
    probe("Space Chimps", 11802, 12_000)
    air = probe("Narnia", 411, 13_600, card=True)
    probe("Narnia", 411, 18_000)
    return s, conn, row, probe, air, spans, tid


def test_save_on_air_waits_for_the_end_and_keeps_the_whole_film(tmp_path: Path):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)
    assert watch.request_save(conn, row(), air) is True
    assert spans == []  # nothing exported while it's on
    probe("Narnia", 411, 20_000)
    probe("Finding Dory", 127380, 21_000, card=True)
    a = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (air["id"],)).fetchone()
    assert watch.is_ending(a) and spans == []
    assert watch.request_save(conn, row(), a) is True  # it may still come back
    probe("Finding Dory", 127380, 24_000)
    a = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (air["id"],)).fetchone()
    assert a["status"] == "recorded"  # not wanted by the rule, but asked for
    start, end = spans[0]
    # Reaches back to when Space Chimps was last seen, and past when Dory was seen.
    assert start == 12_060 - watch.PAD_BEFORE_S
    assert end >= 21_000
    # The film is over: Save exports right away now.
    assert watch.request_save(conn, row(), a) is False
    conn.close()


def test_saved_film_reports_what_the_stream_lost(tmp_path: Path, monkeypatch):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)
    seg_dir = watch.watch_segments_dir(s, row()["id"])
    seg_dir.mkdir(parents=True, exist_ok=True)
    start = air["started_at"]
    # five minutes missing half an hour in, and one segment that broke off 20 s early
    for ts in range(start - 300, start + 3600, 60):
        if not start + 1800 <= ts < start + 2100:
            (seg_dir / f"{ts}.ts").write_bytes(b"x")
    short = seg_dir / f"{start + 600}.ts"
    monkeypatch.setattr(watch.recorder, "segment_length", lambda p: 40.0 if p == short else 60.0)
    monkeypatch.setattr(watch.recorder, "drop_stand_ins", lambda segs: (segs, 0))
    monkeypatch.setattr(watch.recorder, "join_segments", lambda parts, out: 0)
    with conn:
        conn.execute(
            "UPDATE watch_airings SET ended_at = ?, last_seen_at = ? WHERE id = ?",
            (start + 3600, start + 3600, air["id"]),
        )
    a = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (air["id"],)).fetchone()
    out = watch.export_airing(conn, s, row(), a, notify=lambda text: True)
    side = json.loads(watch.sidecar_path(out).read_text())
    assert len(side["recording_gaps"]) == 1  # the short one is no reason to distrust the copy
    assert "lost 5 min" in side["recording_gaps"][0]
    note = conn.execute("SELECT note FROM watch_airings WHERE id = ?", (air["id"],)).fetchone()[0]
    assert "2 gaps (320 s lost)" in note
    conn.close()


def test_cancelled_save_is_skipped_again(tmp_path: Path):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)
    watch.request_save(conn, row(), air)
    watch.cancel_save(conn, air)
    probe("Finding Dory", 127380, 21_000, card=True)
    a = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (air["id"],)).fetchone()
    assert a["status"] == "skipped" and spans == []
    assert conn.execute("SELECT count(*) FROM want_anyway").fetchone()[0] == 0
    conn.close()


def test_stopping_the_watch_exports_a_requested_save(tmp_path: Path, monkeypatch):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)
    watch.request_save(conn, row(), air)
    got = []

    def export(c, st, w, a):
        got.append(a["id"])
        return Path("x")

    monkeypatch.setattr(watch, "export_airing", export)
    watch.Watcher._save_requested(SimpleNamespace(s=s), conn, row()["id"])
    assert got == [air["id"]] and row()["current_airing_id"] is None
    conn.close()


def test_saved_film_stays_wanted_until_a_healthy_copy(tmp_path: Path):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)

    def why():
        return why_not_wanted(conn, tid, year_cutoff=2015)

    assert why() == "not animated"
    watch.request_save(conn, row(), air)
    assert why() is None
    f = tmp_path / "narnia.mkv"
    f.touch()
    with conn:
        conn.execute(
            """INSERT INTO copies (title_id, path, source_kind, health, audio_lang)
               VALUES (?, ?, 'iptv', 'suspect', 'sq')""",
            (tid, str(f)),
        )
    assert why() is None  # a broken copy doesn't count
    with conn:
        conn.execute("UPDATE copies SET health = 'ok'")
    assert why() == "already owned"
    conn.close()


def test_save_route_on_air(tmp_path: Path):
    s, conn, row, probe, air, spans, tid = _saving(tmp_path)
    conn.close()
    app = create_app(s)
    with TestClient(app) as client:
        r = client.post(f"/watch/airings/{air['id']}/save", follow_redirects=True)
        assert "once it ends" in r.text and "Saves when it ends" in r.text
        r = client.post(f"/watch/airings/{air['id']}/unsave", follow_redirects=True)
        assert "Saves when it ends" not in r.text


def _split_watch(tmp_path: Path):
    """A watch plus a prober that records which airings get exported."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn,
        source_id=_add_source(conn, "dedicated"),
        stream_name="Kids Cinema 2",
        stream_url="http://example.invalid/live/1.ts",
    )
    saved: list[str] = []

    def exporter(conn, _s, _w, airing):
        with conn:
            conn.execute(
                "UPDATE watch_airings SET status = 'recorded' WHERE id = ?", (airing["id"],)
            )
        saved.append(airing["detected_title"])
        return tmp_path / "film.ts"

    def probe(minute: int, kind: str = "unknown", title: str | None = None, **kw):
        ts = 1_700_000_000 + minute * 60
        kw.setdefault("confidence", "high" if title else "low")
        _save_due(conn, s, ts, exporter)
        w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
        p = watch.ProbeResult(kind=kind, title=title, **kw)
        return watch.apply_probe(
            conn, s, w, p, seg_ts=ts, seg_end_ts=ts + 120, now=ts + 140, notify=lambda _: True
        )

    return conn, probe, saved


CAROL = {"kind": "movie", "title": "A Christmas Carol", "tmdb_id": 1, "wanted": True}
KLAUS = {"kind": "movie", "title": "Klaus", "tmdb_id": 2, "wanted": False}


@pytest.mark.parametrize(
    ("matches", "series_probes", "expected"),
    [
        ((53, 59, 65, 71), 1, "recorded"),
        ((58, 68), 1, "skipped"),  # one medium reading, and little to back it
        ((53, 59, 65, 71), 2, "skipped"),  # the series was named twice: it was on
    ],
)
def test_a_misread_scene_does_not_make_a_film_too_short(
    tmp_path: Path, matches: tuple[int, ...], series_probes: int, expected: str
):
    # Hercules and Xena: unknown for 33 min, once "Mummies Alive!", then named (medium)
    # 43 min in and only matched by its pictures after that.
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **KLAUS)
    probe(5, **KLAUS)
    for m in (25, 29, 31):
        probe(m)
    for m in (38, 41)[:series_probes]:
        probe(m, "episode", "Mummies Alive!")
    probe(48, **{**CAROL, "confidence": "medium"})
    for m in matches:
        probe(m, continues=True)
    probe(78, **KLAUS)
    probe(81, **KLAUS)
    probe(140, **KLAUS)  # past the wait before a save
    film = conn.execute("SELECT * FROM watch_airings WHERE tmdb_id = 1").fetchone()
    assert film["status"] == expected
    conn.close()


@pytest.mark.parametrize(
    ("before", "wanted", "expected"),
    [
        ("unknown", True, "recorded"),  # recognised half an hour in
        ("episode", True, "skipped"),  # something else was on until then
        ("unknown", False, "skipped"),
    ],
)
def test_film_recognised_late_is_not_too_short(
    tmp_path: Path, before: str, wanted: bool, expected: str
):
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, "episode", "Tom and Jerry")
    for m in (10, 20, 28):
        probe(m, before, "Tom and Jerry" if before == "episode" else None)
    for m in (30, 35, 55):
        probe(m, **{**CAROL, "wanted": wanted})
    probe(63, "episode", "Spirit Riding Free")
    probe(66, "episode", "Spirit Riding Free")
    probe(120, "episode", "Spirit Riding Free")
    row = conn.execute("SELECT * FROM watch_airings").fetchone()
    assert row["ended_at"] - row["started_at"] < watch.MIN_MOVIE_S
    assert row["status"] == expected
    conn.close()


def test_misread_in_the_middle_does_not_split_a_film(tmp_path: Path):
    conn, probe, saved = _split_watch(tmp_path)
    probe(0, "episode", "Tom and Jerry")
    probe(10, **CAROL)
    probe(15, **CAROL)
    probe(25, **KLAUS)
    probe(28, **KLAUS)
    assert saved == []
    probe(33, **CAROL)
    cur = probe(36, **CAROL)
    assert cur["detected_title"] == "A Christmas Carol" and cur["status"] == "watching"
    probe(60, **CAROL)
    probe(70, "episode", "Tom and Jerry")
    probe(73, "episode", "Tom and Jerry")
    assert saved == []
    probe(120, "episode", "Tom and Jerry")
    assert saved == ["A Christmas Carol"]
    rows = conn.execute("SELECT * FROM watch_airings ORDER BY id").fetchall()
    assert [r["status"] for r in rows] == ["recorded", "skipped"]
    assert rows[1]["note"] == "misread: A Christmas Carol was still on"
    conn.close()


def test_film_that_seemed_over_is_reopened_and_saved_whole(tmp_path: Path):
    conn, probe, saved = _split_watch(tmp_path)
    probe(0, "episode", "Tom and Jerry")
    for m in (10, 15, 40, 58):
        probe(m, **CAROL)
    # Past 45 min two readings of a programme that isn't on used to save half a film.
    probe(63, "episode", "Spirit Riding Free")
    probe(66, "episode", "Spirit Riding Free")
    assert watch.is_ending(conn.execute("SELECT * FROM watch_airings").fetchone())
    cur = probe(80, **CAROL)
    assert cur["status"] == "watching" and cur["ended_at"] is None and saved == []
    probe(100, **CAROL)
    for m in (108, 111, 170):
        probe(m, "episode", "Tom and Jerry")
    assert saved == ["A Christmas Carol"]
    (row,) = conn.execute("SELECT * FROM watch_airings").fetchall()
    assert row["ended_at"] - row["started_at"] > 90 * 60
    conn.close()


def test_no_reopening_past_a_film_of_its_own(tmp_path: Path):
    conn, probe, _ = _split_watch(tmp_path)
    for m in (0, 5, 30, 50):
        probe(m, **CAROL)
    probe(55, **KLAUS)
    probe(58, **KLAUS)
    with conn:  # Save was pressed on it
        conn.execute("UPDATE watch_airings SET keep_requested = 1 WHERE detected_title = 'Klaus'")
    probe(80, **CAROL)
    probe(83, **CAROL)
    rows = conn.execute("SELECT * FROM watch_airings ORDER BY id").fetchall()
    assert [r["detected_title"] for r in rows] == [CAROL["title"], KLAUS["title"], CAROL["title"]]
    assert watch.is_ending(rows[0]) and watch.is_ending(rows[1])
    conn.close()


@pytest.mark.parametrize("kept", [True, False])
def test_series_name_does_not_end_a_film_being_saved(tmp_path: Path, kept: bool):
    conn, probe, saved = _split_watch(tmp_path)
    daltons = {
        "kind": "movie", "title": "Lucky Luke: The Ballad of the Daltons", "tmdb_id": 3,
        "wanted": False,
    }  # fmt: skip
    probe(0, **daltons)
    probe(5, **daltons)
    with conn:
        conn.execute("UPDATE watch_airings SET keep_requested = ?", (int(kept),))
    for m in (18, 21, 40, 60):
        cur = probe(m, "episode", "Lucky Luke")
    assert (cur is not None) == kept
    if kept:
        assert cur["probes"] == 2  # no identification of the film
        for m in (78, 81, 140):
            probe(m, "episode", "Luke")  # a shorter name still, but another programme
            probe(m + 1, "episode", "Tom and Jerry")
        assert saved == [daltons["title"]]
    conn.close()


def _ended(tmp_path: Path, now: int, ago: int):
    """A watcher and a wanted film that ended `ago` seconds before `now`."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn, source_id=_add_source(conn, "p"), stream_name="Kids",
        stream_url="http://example.invalid/1.ts",
    )  # fmt: skip
    end = now - ago
    with conn:
        aid = conn.execute(
            """INSERT INTO watch_airings (watch_id, status, detected_title, detected_year, kind,
                   confidence, started_at, ended_at, last_seen_at, probes, wanted)
               VALUES (?, 'watching', 'Film', 1990, 'movie', 'high', ?, ?, ?, 5, 1)""",
            (wid, end - 5400, end, end),
        ).lastrowid
    w = watch.Watcher(s, lambda: db.connect(s.db_path))

    def settle():
        for _, fut in w.exporting.values():
            fut.exception(timeout=10)

    def status():
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()

    return s, conn, w, wid, settle, status


def test_watcher_saves_an_ended_film_when_due(tmp_path: Path, monkeypatch):
    now = 1_700_000_000
    s, conn, w, wid, settle, status = _ended(tmp_path, now, watch.EXPORT_AFTER_S)
    got = []

    def export(c, st, wa, a):
        with c:
            c.execute("UPDATE watch_airings SET status = 'recorded' WHERE id = ?", (a["id"],))
        got.append(a["id"])
        return Path("x")

    monkeypatch.setattr(watch, "export_airing", export)
    w._export_ended(conn, now - 1)
    assert not w.exporting
    w.inflight[wid] = object()  # a probe that might reopen it
    w._export_ended(conn, now)
    assert not w.exporting
    del w.inflight[wid]
    w._export_ended(conn, now)
    settle()
    # No probe starts until the save has been taken note of.
    row = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    w._force_probe.add(wid)
    w._maybe_probe(conn, row, now)
    assert wid in w._force_probe
    w._export_ended(conn, now)
    assert got == [status()["id"]] and status()["status"] == "recorded" and not w.exporting
    conn.close()


def test_failing_save_is_retried_then_reported(tmp_path: Path, monkeypatch):
    now = 1_700_000_000
    s, conn, w, wid, settle, status = _ended(tmp_path, now, watch.EXPORT_AFTER_S)
    tries = []

    def export(*_):
        tries.append(1)
        raise OSError("disk full")

    monkeypatch.setattr(watch, "export_airing", export)
    for i in range(watch.EXPORT_TRIES):
        t = now + i * (watch.EXPORT_RETRY_S + 1)
        w._export_ended(conn, t)
        settle()
        w._export_ended(conn, t)
        assert len(tries) == i + 1  # not again at once
    assert status()["status"] == "failed" and "disk full" in status()["note"]
    w._export_ended(conn, now + 86400)
    assert not w.exporting
    conn.close()


def test_segments_of_a_film_not_saved_yet_are_kept(tmp_path: Path):
    now = 1_700_000_000
    s, conn, w, wid, settle, status = _ended(tmp_path, now, 600)
    seg_dir = watch.watch_segments_dir(s, wid)
    seg_dir.mkdir(parents=True)
    start = status()["started_at"]
    for ts in (start - 3 * 3600, start - watch.WIDEN_S, start):
        (seg_dir / f"{ts}.ts").write_bytes(b"x")
    with conn:
        conn.execute("UPDATE stream_watches SET keep_hours = 1")

    def kept():
        row = conn.execute("SELECT * FROM stream_watches").fetchone()
        w._cleanup(conn, row, now)
        return len(list(seg_dir.glob("*.ts")))

    assert kept() == 2
    with conn:
        conn.execute("UPDATE watch_airings SET status = 'recorded'")
    assert kept() == 0
    conn.close()


def test_watch_page_shows_a_film_that_has_yet_to_be_saved(tmp_path: Path):
    s, conn, w, wid, settle, status = _ended(tmp_path, int(time.time()), 600)
    conn.close()
    with TestClient(create_app(s)) as client:
        assert "unless it comes back on" in client.get("/watch").text
        r = client.post(f"/watch/{wid}/delete", follow_redirects=True)
        assert "still being saved" in r.text


def test_repeat_long_after_a_film_is_a_new_airing(tmp_path: Path):
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **CAROL)
    probe(5, **CAROL)
    probe(10, **KLAUS)
    probe(13, **KLAUS)
    probe(100, **CAROL)
    probe(103, **CAROL)
    assert conn.execute("SELECT count(*) FROM watch_airings").fetchone()[0] == 3
    conn.close()


def test_unknown_matched_to_the_film_does_not_confirm_a_switch(tmp_path: Path):
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **CAROL)
    probe(5, **CAROL)
    probe(25, continues=True)
    assert probe(45, **KLAUS)["detected_title"] == "A Christmas Carol"
    assert probe(48, **KLAUS)["detected_title"] == "Klaus"
    conn.close()


@pytest.mark.parametrize("kept", [True, False])
def test_one_title_card_does_not_end_a_film_we_want(tmp_path: Path, kept: bool):
    # A stadium scene in The Pirate Fairy was read as the title card of Pixie Hollow Games.
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **{**CAROL, "wanted": False})
    with conn:
        conn.execute("UPDATE watch_airings SET keep_requested = ?", (int(kept),))
    cur = probe(17, **KLAUS, is_credits=True)
    assert cur["detected_title"] == ("A Christmas Carol" if kept else "Klaus")
    if kept:
        cur = probe(20, **KLAUS)  # read twice: it really changed
        assert cur["detected_title"] == "Klaus"
    conn.close()


def _unknowns(tmp_path: Path):
    """A watch and a prober that also runs flag_unknown, as the live loop does."""
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    wid = watch.create_watch(
        conn, source_id=_add_source(conn, "p"), stream_name="Kids",
        stream_url="http://example.invalid/1.ts",
    )  # fmt: skip
    sent: list[str] = []

    def probe(minute: int, kind: str, title: str | None = None, conf: str = "high", wanted=None):
        def row():
            return conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()

        ts = 1_000_000 + minute * 60
        p = watch.ProbeResult(kind=kind, title=title, confidence=conf, wanted=wanted)
        watch.apply_probe(conn, s, row(), p, seg_ts=ts, seg_end_ts=ts + 120, now=ts + 120)
        return watch.flag_unknown(conn, s, row(), notify=lambda t: bool(sent.append(t)) or True)

    def spans():
        return [
            ((u["started_at"] - 1_000_000) // 60, (u["ended_at"] - 1_000_000) // 60)
            for u in conn.execute("SELECT * FROM watch_unknowns ORDER BY started_at")
        ]

    return s, conn, probe, spans, sent


def test_unidentified_stretch_is_listed_once(tmp_path: Path):
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    probe(0, "episode", "Huntik")
    for m in (10, 20, 30, 40):
        assert probe(m, "unknown", conf="low") is None  # still going
    assert probe(50, "episode", "Angel's Friends") is not None
    assert probe(60, "episode", "Angel's Friends") is None
    assert spans() == [(2, 50)]
    assert len(sent) == 1 and "48 min" in sent[0]
    conn.close()


def test_film_readings_that_came_to_nothing_are_unidentified(tmp_path: Path):
    # The Little Mermaid (1998): recognised 20 min in, then skipped as too short.
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    probe(0, "episode", "Huntik")
    probe(10, "unknown", conf="low")
    probe(20, "promo", conf="medium")
    probe(30, "movie", "The Little Mermaid", "medium", True)
    probe(41, "movie", "The Little Mermaid", "medium", True)
    probe(52, "episode", "Angel's Friends")
    probe(55, "episode", "Angel's Friends")
    note = conn.execute("SELECT note FROM watch_airings").fetchone()["note"]
    assert note.startswith("too short")
    assert spans() == [(2, 52)]
    conn.close()


def test_a_single_wrong_film_reading_stays_in_the_stretch(tmp_path: Path):
    # Westward Ho!: unknown throughout, then one "Pocahontas II" that was dropped.
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    probe(0, "episode", "Huntik")
    for m in (23, 29, 35, 38):
        probe(m, "unknown", conf="low")
    assert probe(48, "movie", "Pocahontas II", "high", False) is None
    probe(53, "episode", "Simsala Grimm")
    probe(56, "episode", "Simsala Grimm")
    assert spans() == [(2, 53)]
    conn.close()


def test_known_programmes_and_short_gaps_are_not_listed(tmp_path: Path):
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    probe(0, "episode", "Huntik")
    probe(10, "unknown", conf="low")
    probe(20, "unknown", conf="low")
    probe(30, "episode", "Huntik")  # 28 min: an episode, not a film
    # An unwanted film cut off early is known all the same.
    probe(40, "movie", "Tarzan II", "high", False)
    probe(50, "movie", "Tarzan II", "high", False)
    probe(62, "unknown", conf="low")
    probe(72, "episode", "Huntik")
    probe(75, "episode", "Huntik")
    for m in range(85, 145, 10):
        probe(m, "promo", conf="medium")
    probe(145, "episode", "Huntik")
    assert spans() == [] and sent == []
    conn.close()


def test_endless_unknown_stretch_is_listed_while_buffered(tmp_path: Path):
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    probe(0, "episode", "Huntik")
    for m in range(10, 260, 10):
        probe(m, "unknown", conf="low")
    assert spans() == [(2, 192)]
    probe(260, "episode", "Huntik")
    assert spans() == [(2, 192), (200, 260)]
    conn.close()


def test_unknown_stretch_routes(tmp_path: Path, monkeypatch):
    s, conn, probe, spans, sent = _unknowns(tmp_path)
    wid = conn.execute("SELECT id FROM stream_watches").fetchone()["id"]
    now = int(time.time())
    sheets = watch.watch_sheets_dir(s, wid)
    sheets.mkdir(parents=True, exist_ok=True)
    for name in ("77.jpg", "77-verify.jpg"):
        (sheets / name).write_bytes(b"x")

    def add(start: int) -> int:
        return conn.execute(
            "INSERT INTO watch_unknowns (watch_id, started_at, ended_at) VALUES (?, ?, ?)",
            (wid, start, start + 3000),
        ).lastrowid

    with conn:
        uid, other, old = add(now - 7200), add(now - 3600), add(now - 20 * 3600)
        conn.execute(
            """INSERT INTO watch_probes (watch_id, probed_at, segment_ts, kind, sheet_path)
               VALUES (?, 77, ?, 'unknown', ?)""",
            (wid, now - 7000, str(sheets / "77.jpg")),
        )
    exported = []

    def export(c, st, w, a):
        exported.append(dict(a))
        return tmp_path / "film.ts" if len(exported) > 1 else None

    monkeypatch.setattr(watch, "export_airing", export)
    film = SimpleNamespace(
        tmdb_id=275186, title="Westward Ho!", original_title="Westward Ho!", year=1988
    )
    app = create_app(s)
    with TestClient(app) as client:
        app.state.tmdb = SimpleNamespace(movie_details=lambda ref: film)
        page = client.get("/watch").text
        assert f"/watch/unknown/{uid}/save" in page and "77-verify.jpg" in page
        assert f"/watch/unknown/{old}/save" not in page  # its start is no longer buffered
        r = client.post(f"/watch/unknown/{uid}/save", data={"tmdb_id": "nonsense"})
        assert "paste the film" in r.text and exported == []
        link = {"tmdb_id": "https://www.themoviedb.org/movie/275186-westward-ho"}
        # Nothing buffered: it stays listed and leaves no airing behind.
        r = client.post(f"/watch/unknown/{uid}/save", data=link)
        assert "No buffered segments" in r.text and f"/watch/unknown/{uid}/save" in r.text
        assert conn.execute("SELECT count(*) FROM watch_airings").fetchone()[0] == 0
        r = client.post(f"/watch/unknown/{uid}/save", data=link)
        assert "queued for ingest" in r.text and f"/watch/unknown/{uid}/save" not in r.text
        assert (exported[1]["detected_title"], exported[1]["tmdb_id"]) == ("Westward Ho!", 275186)
        assert exported[1]["started_at"] == now - 7200
        r = client.post(f"/watch/unknown/{other}/dismiss")
        assert f"/watch/unknown/{other}/save" not in r.text
        assert client.post(f"/watch/unknown/{uid}/save", data=link).status_code == 404
    conn.close()


SURE = {**CAROL, "confidence": "high"}
GUESS = {**KLAUS, "confidence": "medium"}


def test_a_guess_does_not_replace_a_sure_title(tmp_path: Path):
    # One reading of the credits, then "Five Weeks in a Balloon" (medium) took over.
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **{**SURE, "wanted": False}, is_credits=True)
    assert probe(5, **GUESS)["detected_title"] == "A Christmas Carol"
    assert probe(8, **GUESS)["detected_title"] == "A Christmas Carol"
    # No sign of the film for 15 min: it was a real switch.
    assert probe(21, **GUESS)["detected_title"] == "Klaus"
    conn.close()


def test_a_repeated_guess_ends_a_film_that_ran_its_length(tmp_path: Path):
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **SURE)
    probe(40, **SURE)
    assert probe(60, **GUESS)["detected_title"] == "A Christmas Carol"
    assert probe(63, **GUESS)["detected_title"] == "Klaus"
    conn.close()


def _ask_continuity(tmp_path: Path, monkeypatch, conn, minute: int, answer, **reading):
    """check_continuity with the pictures left out; returns (probe, was the model asked)."""
    asked: list[Path] = []

    class Det:
        def same_programme(self, p: Path):
            asked.append(p)
            return watch.ContinuityResult(*answer, "same faces")

    monkeypatch.setattr(watch, "_continuity_reference_segments", lambda *a: [tmp_path])
    monkeypatch.setattr(watch, "build_contact_sheet", lambda *a, **k: (tmp_path / "r.jpg", 6))
    monkeypatch.setattr(watch, "stack_sheets", lambda *a: tmp_path / "s.jpg")
    w = conn.execute("SELECT * FROM stream_watches").fetchone()
    p = watch.ProbeResult(**reading, raw_json=json.dumps({"title": reading["title"]}))
    now = 1_700_000_000 + minute * 60
    out = watch.check_continuity(conn, w, p, tmp_path / "x.jpg", tmp_path, Det(), now)
    return out, bool(asked)


def test_same_pictures_set_a_guess_aside(tmp_path: Path, monkeypatch):
    conn, probe, _ = _split_watch(tmp_path)
    probe(0, **SURE)

    def ask(minute, answer, **reading):
        return _ask_continuity(tmp_path, monkeypatch, conn, minute, answer, **reading)

    out, _ = ask(5, (True, "high"), **GUESS)
    assert (out.kind, out.title, out.tmdb_id, out.continues) == ("unknown", None, None, True)
    assert "Klaus" in out.reasoning
    for answer in ((True, "medium"), (False, "high")):  # lookalikes got a medium yes
        out, asked = ask(5, answer, **GUESS)
        assert asked and out.title == "Klaus" and not out.continues
    # The film itself, and a title read for sure (perhaps a sequel), are not asked about.
    assert not ask(5, (True, "high"), **SURE)[1]
    assert not ask(5, (True, "high"), **{**KLAUS, "confidence": "high"})[1]

    # Set aside once, the same guess again after 45 min is believed.
    probe(50, continues=True, raw_json='{"title": "Klaus"}')
    assert not ask(55, (True, "high"), **GUESS)[1]
    conn.close()


def test_a_guessed_film_gets_its_real_name(tmp_path: Path, monkeypatch):
    conn, probe, _ = _split_watch(tmp_path)
    first = probe(0, **GUESS)
    out, _ = _ask_continuity(tmp_path, monkeypatch, conn, 5, (True, "high"), **SURE)
    assert out.renames and out.title == "A Christmas Carol"
    cur = probe(5, **SURE, renames=True)
    assert cur["id"] == first["id"] and cur["started_at"] == first["started_at"]
    assert (cur["detected_title"], cur["tmdb_id"], cur["wanted"]) == ("A Christmas Carol", 1, 1)
    # Not when Save was pressed on it, nor once it has run a film's length.
    with conn:
        conn.execute("UPDATE watch_airings SET confidence = 'medium', keep_requested = 1")
    klaus = {**KLAUS, "confidence": "high"}
    assert not _ask_continuity(tmp_path, monkeypatch, conn, 9, (True, "high"), **klaus)[1]
    with conn:
        conn.execute("UPDATE watch_airings SET keep_requested = 0")
    assert not _ask_continuity(tmp_path, monkeypatch, conn, 50, (True, "high"), **klaus)[1]
    conn.close()


def test_what_the_model_saw_reaches_the_matcher(tmp_path: Path):
    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)

    class Tmdb:
        films = [
            TmdbMovie(9838, "King Solomon's Mines", "King Solomon's Mines", 1985, [28], None, 2.9),
            TmdbMovie(272271, "King Solomon's Mines", "King Solomon's Mines", 1986, [16]),
        ]

        def search_movie(self, query, language="en-US", year=None):
            return [m for m in self.films if year in (None, m.year)]

        def movie_details(self, tmdb_id):
            return next(m for m in self.films if m.tmdb_id == tmdb_id)

    p = watch.parse_detection_json(
        '{"kind": "movie", "title": "King Solomon\'s Mines", "year": 1986, "animated": true,'
        ' "confidence": "high", "is_credits": true, "reasoning": ""}'
    )
    out = watch.resolve_probe(conn, s, p, tmdb=Tmdb())
    assert (out.tmdb_id, out.resolved_year, out.wanted) == (272271, 1986, True)
    conn.close()


def test_other_feeds_of_a_watched_channel(tmp_path: Path, monkeypatch):
    from aircheck.channels import same_channel

    assert same_channel("AL: TAO TAO ᴿᴬᵂ", "|ALB| TAO TAO HD")
    assert same_channel("AL: TAO TAO ᴿᴬᵂ", "GOLD: TAO TAO ᴴᴰ", "ALBANIA KIDS")
    assert not same_channel("AL: TAO TAO ᴿᴬᵂ", "GOLD: TAO TAO ᴴᴰ", "ROMANIA")
    assert not same_channel("AL: TAO TAO", "AL: TAO TAO 2")
    assert not same_channel("AL: KIDS", "|ALB| KIDS HD")  # could be any channel

    s = _make_settings(tmp_path)
    conn = db.connect(s.db_path)
    db.migrate(conn)
    own = _add_source(conn, "own", watch_only=1)
    spare = _add_source(conn, "spare", watch_only=1)
    busy = _add_source(conn, "busy", watch_only=1)
    _add_source(conn, "recordings")
    wid = watch.create_watch(
        conn, source_id=own, stream_name="AL: TAO TAO ᴿᴬᵂ", stream_url="http://own/1.ts"
    )
    watch.create_watch(conn, source_id=busy, stream_name="AL: SOFIA", stream_url="http://busy/9.ts")
    lists = {
        "own": [("AL: TAO TAO ᴿᴬᵂ", "http://own/1.ts"), ("AL: TAO TAO HD", "http://own/2.ts")],
        "spare": [("|ALB| TAO TAO HD", "http://spare/3.ts"), ("|TR| TAO TAO", "http://spare/4.ts")],
    }

    def search(src, query, client=None, *, limit=50):
        return [watch.streams.LiveStream(n, None, u) for n, u in lists[src["name"]]]

    monkeypatch.setattr(watch.streams, "search_live_streams", search)
    feeds = watch.other_feeds(conn, wid)
    assert [(f["source_id"], f["stream_url"]) for f in feeds] == [
        (own, "http://own/2.ts"),
        (spare, "http://spare/3.ts"),
    ]
    w = watch.Watcher(s, lambda: conn)
    assert len(w._watch_streams(conn, wid)) == 1  # only looked up once a feed breaks up
    w.alternates[wid] = (0.0, feeds)
    assert [r["stream_url"] for r in w._watch_streams(conn, wid)] == [
        "http://own/1.ts", "http://own/2.ts", "http://spare/3.ts",
    ]  # fmt: skip
    conn.close()


def test_broadcast_counts_per_channel(tmp_path: Path):
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        conn = app.state.db
        sid = _add_source(conn, "kids")

        def channel(name: str) -> int:
            return conn.execute(
                """INSERT INTO stream_watches (source_id, channel_key, stream_name, stream_url)
                   VALUES (?, ?, ?, 'http://tuner.local/live/3.ts')""",
                (sid, name, name),
            ).lastrowid

        def air(wid, tmdb_id, start, end, probes=2, conf="high", status="skipped", note=None):
            conn.execute(
                """INSERT INTO watch_airings (watch_id, status, tmdb_id, detected_title, kind,
                       confidence, started_at, ended_at, last_seen_at, probes, note)
                   VALUES (?, ?, ?, 'Film', 'movie', ?, ?, ?, ?, ?, ?)""",
                (wid, status, tmdb_id, conf, start * 60, end * 60, end * 60, probes, note),
            )

        with conn:
            one, two = channel("One"), channel("Two")
            air(one, 862, 0, 80)
            air(one, 862, 90, 100)  # the end of the same broadcast
            air(one, 862, 400, 410, probes=1)  # its second half confirms it
            air(one, 862, 420, 480)
            air(two, 862, 90, 170, probes=1)  # one reading, but a film's length
            air(two, 862, 600, 620, probes=1)  # a single short reading
            air(two, 862, 900, 990, note="misread: Shrek was still on")
            air(two, 808, 1100, 1190, conf="medium")
            air(two, 809, 1200, 1290, conf="medium", status="recorded", probes=1)
        assert watch.broadcast_counts(conn) == {862: [("One", 2), ("Two", 1)], 809: [("Two", 1)]}
        page = client.get("/watch").text
        assert "One <b>×2</b>" in page and "Two <b>×1</b>" in page
        assert "not confirmed" in page
