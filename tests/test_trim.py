import atexit
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aircheck import db, jobs, media, trim
from aircheck.app import create_app
from aircheck.services import job_handlers

T0 = 1_794_174_600  # rec_start

_MKV_CACHE_TMP = tempfile.TemporaryDirectory(prefix="aircheck-test-trim-")
atexit.register(_MKV_CACHE_TMP.cleanup)
_MKV_CACHE: dict[int, Path] = {}


def make_mkv(path, seconds=240):
    """Build (once per duration) and copy a test MKV. Keep libx264's default preset:
    test_cut_ending_at_a_hole_in_the_file relies on B-frames to exercise the retry path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = _MKV_CACHE.get(seconds)
    if cached is None:
        cached = Path(_MKV_CACHE_TMP.name) / f"sample_{seconds}.mkv"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", f"testsrc=size=160x90:rate=10:duration={seconds}",
             "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
             "-c:v", "libx264", "-g", "10", "-c:a", "aac",
             "-metadata:s:a:0", "language=alb", str(cached)],
            check=True,
        )  # fmt: skip
        _MKV_CACHE[seconds] = cached
    shutil.copy2(cached, path)
    return path


def add_copy(conn, path, *, with_recording=True):
    with conn:
        if with_recording:
            pid = conn.execute(
                """INSERT INTO epg_programmes (channel, provider, start, end, title)
                   VALUES ('cufo', 'xmltv', ?, ?, 'Film')""",
                (T0 + 30, T0 + 200),
            ).lastrowid
            conn.execute(
                """INSERT INTO recordings (programme_id, decided_by, status, rec_start, rec_end)
                   VALUES (?, 'rule', 'done', ?, ?)""",
                (pid, T0, T0 + 240),
            )
        return conn.execute(
            """INSERT INTO copies (path, duration_s, source_kind, source_ref, health, needs_trim)
               VALUES (?, 240, 'iptv', ?, 'ok', 1)""",
            (str(path), f"cufo:{T0 + 30}"),
        ).lastrowid


@pytest.fixture
def conn(settings):
    c = db.connect(settings.db_path)
    db.migrate(c)
    yield c
    c.close()


def row(conn, cid):
    return conn.execute("SELECT * FROM copies WHERE id = ?", (cid,)).fetchone()


def test_suggest_and_strip(conn, tmp_path):
    cid = add_copy(conn, tmp_path / "a.mkv")
    assert trim.suggest(conn, row(conn, cid)) == (30.0, 200.0)
    other = add_copy(conn, tmp_path / "b.mkv", with_recording=False)
    with conn:
        conn.execute("UPDATE copies SET source_ref = 'x' WHERE id = ?", (other,))
    assert trim.suggest(conn, row(conn, other)) == (0.0, 240.0)
    s = trim.strip(30, 30, 240)
    assert s[0] == 0 and len(s) == 9 and s[-1] == 240  # can't go before the file starts
    s = trim.strip(200, 10, 240)
    assert len(s) == trim.FRAMES and s[-1] == 240


def test_queue_checks_the_times(conn, tmp_path):
    cid = add_copy(conn, tmp_path / "a.mkv")
    with pytest.raises(trim.TrimError, match="after the start"):
        trim.queue(conn, cid, 100, 50)
    with pytest.raises(trim.TrimError, match="less than a minute"):
        trim.queue(conn, cid, 10, 40)
    trim.queue(conn, cid, 20, 500)
    trim.queue(conn, cid, 30, 200)  # replaces the first
    (j,) = trim.pending(conn).values()
    assert jobs.pending(conn, "trim", "copy_id", cid)
    assert '"end_s": 200' in j["payload"]
    assert conn.execute("SELECT count(*) FROM jobs WHERE type = 'trim'").fetchone()[0] == 1


def test_cut_keeps_the_film_and_trashes_the_rest(settings, conn):
    src = make_mkv(settings.media_root / "movies" / "Film (2001)" / "Film (2001) - unknown.mkv")
    cid = add_copy(conn, src)
    frames = settings.frames_dir / str(cid)
    assert trim.frame(src, 31.5, frames).stat().st_size > 0
    trim.queue(conn, cid, 30, 200)
    handlers = job_handlers(settings)(conn)
    (j,) = trim.pending(conn).values()
    handlers["trim"](__import__("json").loads(j["payload"]))

    c = row(conn, cid)
    assert c["needs_trim"] == 0 and 168 <= c["duration_s"] <= 172
    p = media.probe(src)
    assert abs(p.duration_s - 170) < 2 and p.audio[0].language == "alb"
    trashed = list((settings.media_root / "trash").iterdir())
    assert len(trashed) == 1 and abs(media.probe(trashed[0]).duration_s - 240) < 1
    assert not frames.exists()
    assert not list(src.parent.glob(".*trimming*"))
    # A trim made by hand teaches auto-trim both of its edges, and the copy is checked.
    edges = conn.execute("SELECT kind, cut_s FROM trim_edges WHERE copy_id = ?", (cid,))
    assert sorted(tuple(e) for e in edges) == [("end", 200.0), ("start", 30.0)]
    assert jobs.pending(conn, "check", "copy_id", cid)


def test_cut_refuses_a_bad_result(settings, conn, tmp_path):
    src = make_mkv(tmp_path / "f.mkv", seconds=120)
    cid = add_copy(conn, src)
    with pytest.raises(trim.TrimError, match="came out"):
        trim.cut(conn, cid, 30, 3000, to_trash=lambda p: p)  # past the end of the file
    assert row(conn, cid)["needs_trim"] == 1 and abs(media.probe(src).duration_s - 120) < 1


def test_cut_ending_at_a_hole_in_the_file(conn, tmp_path):
    """A frame shown after the hole but decoded before it must not stretch the cut."""
    whole = make_mkv(tmp_path / "whole.mkv", seconds=120)
    src = tmp_path / "holed.mkv"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(whole), "-map", "0",
         "-c", "copy", "-bsf:v", "setts=ts=TS+gte(PTS*TB\\,100)*300/TB",
         "-bsf:a", "setts=ts=TS+gte(PTS*TB\\,100)*300/TB", str(src)],
        check=True,
    )  # fmt: skip
    cid = add_copy(conn, src)
    trim.cut(conn, cid, 10, 100, to_trash=lambda p: p)
    assert 87 <= row(conn, cid)["duration_s"] <= 92


def test_trim_pages(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        src = make_mkv(settings.media_root / "unsorted" / "Lerri Djali (2002).mkv")
        cid = add_copy(conn, src)
        page = client.get("/trim").text
        assert "Lerri Djali (2002)" in page and f'href="/trim/{cid}?back_to=' in page
        assert '<span class="count">1<span class="aloud"> to trim</span></span>' in page
        page = client.get(f"/trim/{cid}").text
        assert 'value="0:00:30"' in page and 'value="0:03:20"' in page
        assert f"/copies/{cid}/frame?t=30.0" in page
        r = client.get(f"/copies/{cid}/frame?t=30")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"

        r = client.post(f"/trim/{cid}", data={"start": "0:00:30", "end": "abc"})
        assert "h:mm:ss" in r.text
        r = client.post(f"/trim/{cid}", data={"start": "0:30", "end": "3:20"})
        assert "Trim queued: keep 0:00:30 to 0:03:20" in r.text
        assert "0:00:30 to 0:03:20</small>" in r.text

        r = client.post(f"/trim/{cid}/skip")
        assert "No recordings need trimming" in r.text
        assert not jobs.pending(conn, "trim", "copy_id", cid)
        conn.close()


def test_an_automatic_trim_can_be_undone(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        src = make_mkv(settings.media_root / "movies" / "Lerri Djali (2002).mkv")
        cid = add_copy(conn, src)
        with conn:
            conn.execute(
                "INSERT INTO auto_trims (copy_id, status, start_s, end_s, detail)"
                " VALUES (?, 'applied', 30, 200, 'start at 0:00:30: 4 trims agree')",
                (cid,),
            )
        trim.queue(conn, cid, 30, 200, auto=True)
        (j,) = trim.pending(conn).values()
        job_handlers(settings)(conn)["trim"](__import__("json").loads(j["payload"]))
        with conn:
            conn.execute("UPDATE jobs SET status = 'done' WHERE id = ?", (j["id"],))
        # An automatic trim doesn't teach.
        assert conn.execute("SELECT count(*) FROM trim_edges").fetchone()[0] == 0
        page = client.get("/trim?tab=automatic").text
        assert "Trimmed automatically" in page and f'action="/trim/{cid}/undo"' in page

        r = client.post(f"/trim/{cid}/undo")
        assert "Put back untrimmed" in r.text
        c = row(conn, cid)
        assert c["needs_trim"] == 1 and abs(c["duration_s"] - 240) < 1
        assert abs(media.probe(src).duration_s - 240) < 1
        a = conn.execute("SELECT status FROM auto_trims WHERE copy_id = ?", (cid,)).fetchone()
        assert a[0] == "undone"
        assert "An automatic trim was undone" in client.get("/trim").text
        conn.close()


def test_an_unsure_guess_is_filled_in(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        src = make_mkv(settings.media_root / "movies" / "Lerri Djali (2002).mkv")
        cid = add_copy(conn, src)
        with conn:
            conn.execute(
                "INSERT INTO auto_trims (copy_id, status, start_s, end_s, detail)"
                " VALUES (?, 'unsure', 41, 190, 'the idents after the film weren''t heard')",
                (cid,),
            )
        assert "Auto-trim left it: the idents after the film" in client.get("/trim").text
        page = client.get(f"/trim/{cid}").text
        assert "Auto-trim wasn't sure" in page
        assert 'value="0:00:41"' in page and 'value="0:03:10"' in page
        conn.close()
