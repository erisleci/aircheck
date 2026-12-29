import os

import pytest

from aircheck import db, jobs
from aircheck.inbox import InboxScanner


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "c.db")
    db.migrate(c)
    yield c
    c.close()


def test_run_one_success_and_retry(conn):
    calls = []

    def ok(p):
        calls.append(p)

    def boom(p):
        raise ValueError("nope")

    jobs.enqueue(conn, "ok", {"n": 1})
    assert jobs.run_one(conn, {"ok": ok}) is True
    assert calls == [{"n": 1}]
    assert jobs.run_one(conn, {"ok": ok}) is False

    jid = jobs.enqueue(conn, "boom", {})
    jobs.run_one(conn, {"boom": boom})
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
    assert row["status"] == "queued" and row["attempts"] == 1
    assert "ValueError: nope" in row["last_error"]
    # Backed off: not runnable yet.
    assert jobs.run_one(conn, {"boom": boom}) is False


def test_gives_up_after_max_attempts(conn):
    jid = jobs.enqueue(conn, "boom", {})
    for _ in range(jobs.MAX_ATTEMPTS):
        conn.execute("UPDATE jobs SET run_after = 0 WHERE id = ?", (jid,))
        jobs.run_one(conn, {"boom": lambda p: 1 / 0})
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "failed"


def test_recover_requeues_running(conn):
    jobs.enqueue(conn, "x", {})
    jobs.claim(conn, ["x"])
    assert jobs.recover(conn) == 1
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "queued"


def test_pending_by_payload(conn):
    jobs.enqueue(conn, "ingest", {"path": "/a.mkv"})
    assert jobs.pending(conn, "ingest", "path", "/a.mkv")
    assert not jobs.pending(conn, "ingest", "path", "/b.mkv")


def test_repeating_job_queues_its_next_run(conn):
    # A handler that re-queues itself must not see its own running row as "pending".
    def tick(p):
        if not jobs.pending(conn, "tick", "repeat", True):
            jobs.enqueue(conn, "tick", {"repeat": True}, delay_s=3600)
        # Another job's running or queued row still counts.
        assert jobs.pending(conn, "tick", "repeat", True)

    jobs.enqueue(conn, "tick", {"repeat": True})
    assert jobs.run_one(conn, {"tick": tick}) is True
    rows = conn.execute("SELECT status, run_after - created_at FROM jobs ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("done", 0), ("queued", 3600)]


def test_inbox_waits_for_file_to_settle(settings, conn):
    inbox = settings.scratch_root / "inbox"
    inbox.mkdir(parents=True)
    f = inbox / "film.mkv"
    f.write_bytes(b"x" * 10)
    (inbox / "film.mkv.aircheck.json").write_text("{}")
    (inbox / ".hidden.partial.mkv").write_bytes(b"x")
    os.utime(f, (1000, 1000))
    s = InboxScanner(settings)

    assert s.scan(conn, now=2000) == []  # first sighting
    assert s.scan(conn, now=2010) == []  # unchanged but not settled long enough
    assert s.scan(conn, now=2031) == [f]
    assert s.scan(conn, now=2050) == []  # already queued

    # Still growing: never queued.
    g = inbox / "growing.mkv"
    for i, t in enumerate((3000, 3040, 3080)):
        g.write_bytes(b"x" * (i + 1))
        os.utime(g, (t, t))
        assert g not in s.scan(conn, now=t + 1)


def test_ingest_jobs_run_before_downloads(conn):
    order = []
    for _ in range(3):
        jobs.enqueue(conn, "fetch", {})
    jobs.enqueue(conn, "ingest", {})
    handlers = {
        "fetch": lambda p: order.append("fetch"),
        "ingest": lambda p: order.append("ingest"),
    }
    while jobs.run_one(conn, handlers):
        pass
    assert order == ["ingest", "fetch", "fetch", "fetch"]


def test_a_final_error_is_not_tried_again(conn):
    class Hopeless(Exception):
        final = True

    def handler(payload):
        raise Hopeless("the same every time")

    jid = jobs.enqueue(conn, "x", {})
    assert jobs.run_one(conn, {"x": handler})
    assert conn.execute("SELECT status FROM jobs WHERE id = ?", (jid,)).fetchone()[0] == "failed"
