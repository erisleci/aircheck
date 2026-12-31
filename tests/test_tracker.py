import json
import types
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from aircheck import db, jobs, sources, tracker
from aircheck.app import create_app

TZ = ZoneInfo("Europe/Tirane")


def ts(h, m=0, day=8):
    return datetime(2026, 11, day, h, m, tzinfo=TZ).timestamp()


@pytest.fixture
def conn(settings):
    c = db.connect(settings.db_path)
    db.migrate(c)
    yield c
    c.close()


def test_window_open_closed_and_since(settings):
    w = tracker.window(settings, datetime(2026, 11, 8, 3, 0, tzinfo=TZ))
    assert w.open_now and w.closes_at.hour == 7 and w.since.day == 8
    early = tracker.window(settings, datetime(2026, 11, 8, 0, 30, tzinfo=TZ))
    assert not early.open_now and early.opens_at.day == 8 and early.since.day == 7
    evening = tracker.window(settings, datetime(2026, 11, 8, 20, 0, tzinfo=TZ))
    assert evening.opens_at.day == 9 and evening.since.day == 8


def add_fetch(conn, n, *, status, progress=None, updated=None, started=None, year=1990):
    with conn:
        item = conn.execute(
            """INSERT INTO site_items (site, external_id, url, title_sq, year, dub_label, status)
               VALUES ('demo', ?, 'u', ?, ?, 'Studio A', 'queued')""",
            (str(n), f"Film {n}", year),
        ).lastrowid
        return conn.execute(
            """INSERT INTO jobs (type, payload, status, progress, updated_at, started_at)
               VALUES ('fetch', ?, ?, ?, ?, ?)""",
            (
                json.dumps({"site": "demo", "item_id": item}),
                status,
                json.dumps(progress) if progress else None,
                int(updated or 0),
                started,
            ),
        ).lastrowid


def test_build_now_tonight_and_estimate(settings, conn):
    now = ts(2)
    add_fetch(
        conn,
        1,
        status="running",
        progress={"stage": "downloading", "done": 5e8, "total": 2e9, "rate": 25e6},
    )
    for i in range(2, 5):  # three done tonight: 1 GB each in 40 s
        add_fetch(
            conn,
            i,
            status="done",
            updated=ts(1, 10 + i),
            progress={
                "stage": "done",
                "result": "downloaded",
                "bytes": 1e9,
                "seconds": 40,
                "rate": 25e6,
            },
        )
    add_fetch(
        conn, 5, status="done", updated=ts(1, 30), progress={"stage": "done", "result": "missing"}
    )
    add_fetch(
        conn,
        6,
        status="done",
        updated=ts(20, day=7),  # yesterday: not tonight
        progress={
            "stage": "done",
            "result": "downloaded",
            "bytes": 1e9,
            "seconds": 40,
            "rate": 25e6,
        },
    )
    for i in range(7, 17):
        add_fetch(conn, i, status="queued")
    with conn:  # ingest takes 60 s
        conn.execute(
            """INSERT INTO jobs (type, status, started_at, updated_at)
               VALUES ('ingest', 'done', 100, 160)"""
        )

    tr = tracker.build(conn, settings, now)
    (n,) = tr.now
    assert n["kind"] == "download" and n["name"] == "Film 1 (1990)"
    assert n["pct"] == pytest.approx(25) and n["eta_s"] == pytest.approx(60)
    assert tr.tonight["downloaded"] == 3 and tr.tonight["missing"] == 1
    assert tr.tonight["bytes"] == 3e9 and tr.tonight["rate"] == pytest.approx(3e9 / 120)
    assert [h["name"] for h in tracker.history(conn)][:2] == ["Film 5 (1990)", "Film 4 (1990)"]
    assert len(tr.next_up) == 5

    e = tr.estimate
    assert e.remaining == 11 and e.from_history
    assert e.film_bytes == pytest.approx(1e9) and e.rate == pytest.approx(25e6)
    assert e.per_film_s == pytest.approx(40 + 60)
    assert e.nights == 1 and e.finish_at is not None  # 1100 s fits before 07:00
    assert e.finish_at.timestamp() == pytest.approx(now + 1100)


def test_estimate_spans_nights_and_uses_defaults(settings, conn):
    for i in range(400):
        add_fetch(conn, i, status="queued")
    e = tracker.build(conn, settings, ts(6, 30)).estimate
    assert not e.from_history and e.rate == tracker.DEFAULT_RATE
    # 400 * (50 s + 60 s) = 12.2 h; 30 min left tonight, then 6 h nights.
    assert e.finish_at is None and e.nights == 1 + 2


def test_fetch_job_records_progress(settings, conn, monkeypatch):
    from aircheck import services

    def fake_fetch(conn_, item_id, downloads, *, min_free_bytes, on_progress=None):
        out = downloads / "x.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"z" * 1000)
        on_progress(500, 1000, 1e6)
        mid = json.loads(conn_.execute("SELECT progress FROM jobs").fetchone()[0])
        assert mid == {"stage": "downloading", "done": 500, "total": 1000, "rate": 1e6}
        conn_.execute("UPDATE site_items SET status = 'downloaded' WHERE id = ?", (item_id,))
        return out

    monkeypatch.setitem(sources._REGISTRY, "demo", types.SimpleNamespace(fetch=fake_fetch))
    monkeypatch.setattr(sources, "SITES", ("demo",))
    monkeypatch.setattr(sources, "ALL_SITES", ("demo",))
    jid = add_fetch(conn, 1, status="queued")
    with conn:
        conn.execute("UPDATE jobs SET payload = json_set(payload, '$.now', json('true'))")
    assert jobs.run_one(conn, services.job_handlers(settings)(conn))
    row = conn.execute(
        "SELECT status, progress, started_at FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert row["status"] == "done" and row["started_at"]
    p = json.loads(row["progress"])
    assert p["result"] == "downloaded" and p["bytes"] == 1000 and p["seconds"] >= 0


def test_tracker_pages(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        r = client.get("/tracker")
        assert r.history[0].headers["location"] == "/downloads#now"
        assert r.status_code == 200 and "/tracker/live" in r.text
        live = client.get("/tracker/live")
        assert live.status_code == 200 and "<html" not in live.text
        assert "Nothing is queued." in live.text
        conn = db.connect(settings.db_path)
        add_fetch(
            conn,
            1,
            status="running",
            progress={"stage": "downloading", "done": 1e9, "total": 2e9, "rate": 30e6},
        )
        add_fetch(conn, 2, status="queued")
        conn.close()
        live = client.get("/tracker/live").text
        assert "Film 1 (1990)" in live and "50%" in live and "30.0 MB/s" in live
        assert "2 films left" in live


def test_last_night_excludes_daytime_downloads(settings, conn):
    p = {"stage": "done", "result": "downloaded", "bytes": 1e9, "seconds": 40, "rate": 25e6}
    add_fetch(conn, 1, status="done", updated=ts(3, day=7), progress=p)  # in the window
    add_fetch(conn, 2, status="done", updated=ts(20, day=7), progress=p)  # by hand, evening
    tr = tracker.build(conn, settings, ts(0, 30))  # before tonight's window
    assert not tr.window.open_now and tr.tonight["downloaded"] == 1
    assert len(tracker.history(conn)) == 2


def test_tracker_says_when_a_delayed_queue_starts(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        add_fetch(conn, 1, status="queued")
        with conn:
            conn.execute("UPDATE jobs SET run_after = unixepoch() + 1800")
        conn.close()
        live = client.get("/tracker/live").text
        assert "Film 1 (1990) starts at" in live
