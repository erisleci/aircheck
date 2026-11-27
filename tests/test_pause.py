"""Pausing and resuming queued fetches (the Downloads page's buttons)."""

import json
import types

from fastapi.testclient import TestClient

from aircheck import jobs, services, sources, window
from aircheck.app import create_app
from tests.test_tracker import add_fetch, conn  # noqa: F401  (fixture)


def _register_plugin(monkeypatch, fetch_fn):
    mod = types.SimpleNamespace(fetch=fetch_fn)
    monkeypatch.setitem(sources._REGISTRY, "demo", mod)
    monkeypatch.setattr(sources, "SITES", ("demo",))
    monkeypatch.setattr(sources, "ALL_SITES", ("demo",))


def now_job(conn):  # noqa: F811
    jid = add_fetch(conn, 1, status="queued")
    with conn:
        conn.execute("UPDATE jobs SET payload = json_set(payload, '$.now', json('true'))")
    return jid


def job(conn, jid):  # noqa: F811
    return conn.execute(
        "SELECT status, attempts, run_after - unixepoch() AS wait FROM jobs WHERE id = ?", (jid,)
    ).fetchone()


def test_a_paused_download_waits_and_resume_lets_it_run(settings, conn, monkeypatch):  # noqa: F811
    ran = []
    _register_plugin(monkeypatch, lambda *a, **kw: ran.append(1))
    jid = now_job(conn)
    window.pause(conn)
    handlers = services.job_handlers(settings)(conn)
    assert jobs.run_one(conn, handlers)
    j = job(conn, jid)
    assert not ran and j["status"] == "queued" and j["attempts"] == 0 and j["wait"] > 3600
    assert not jobs.run_one(conn, handlers)  # nothing ready while paused

    window.resume(conn)
    assert not window.paused(conn) and job(conn, jid)["wait"] <= 0
    assert jobs.run_one(conn, handlers) and ran and job(conn, jid)["status"] == "done"


def test_pausing_stops_the_running_download_at_its_next_report(settings, conn, monkeypatch):  # noqa: F811
    reports = []

    def fake_fetch(conn_, item_id, downloads, *, min_free_bytes, on_progress=None):
        on_progress(100, 1000, 1.0)
        reports.append(100)
        window.pause(conn_)  # the button, pressed mid-download
        on_progress(200, 1000, 1.0)
        reports.append(200)

    _register_plugin(monkeypatch, fake_fetch)
    jid = now_job(conn)
    assert jobs.run_one(conn, services.job_handlers(settings)(conn))
    assert reports == [100]
    j = job(conn, jid)
    assert j["status"] == "queued" and j["attempts"] == 0 and j["wait"] > 3600


def test_downloads_page_buttons(settings, conn):  # noqa: F811
    jid = add_fetch(conn, 1, status="queued")
    with conn:
        conn.execute("UPDATE jobs SET run_after = 2000000000")
    with TestClient(create_app(settings)) as client:
        assert "Pause downloads" in client.get("/downloads").text
        client.post("/downloads/pause")
        page = client.get("/downloads").text
        assert window.paused(conn) and "Resume downloads" in page and "paused" in page
        client.post("/downloads/resume")
        assert not window.paused(conn)
        with conn:
            conn.execute("UPDATE jobs SET run_after = 2000000000")
        client.post("/downloads/now")
        row = conn.execute("SELECT payload, run_after FROM jobs WHERE id = ?", (jid,)).fetchone()
        assert json.loads(row["payload"])["now"] is True and row["run_after"] < 2_000_000_000
        assert client.post("/downloads/nope").status_code == 404
