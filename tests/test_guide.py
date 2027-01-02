import atexit
import json
import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aircheck import db, epg, jobs
from aircheck.app import create_app
from aircheck.channels import channel_for_stream
from aircheck.matcher import Matcher
from aircheck.recorder import Recorder, coverage, lost_notes, pick_segments
from tests.test_matcher import FakeTmdb

T0 = 1_800_000_000  # a fixed "now"


@pytest.fixture
def conn(settings):
    c = db.connect(settings.db_path)
    db.migrate(c)
    with c:
        c.execute("INSERT INTO iptv_sources (name, m3u_url, max_connections) VALUES ('p', 'x', 1)")
    yield c
    c.close()


def show(title, start, minutes, original=None, year=None, cat="Fëmijë/Të rinj", genres=None):
    return {
        "title": title,
        "original_title": original,
        "year": year,
        "show_start": start,
        "show_end": start + minutes * 60,
        "categories": cat,
        "genres": genres or ["animacion"],
        "show_id": f"EPG_{title}_{start}",
    }


def test_streams_map_to_channels():
    assert channel_for_stream("AL: ÇUFO TV")[0].key == "cufo"
    assert channel_for_stream("GOLD: FAMILY ᴴᴰ") == (channel_for_stream("AL: FAMILY HD")[0], 2)
    assert channel_for_stream("AL-VIP: TRING FAMILY ᴿᴬᵂ")[0].key == "tring-family"
    assert channel_for_stream("SAT: BANG BANG ᴿᴬᵂ")[1] == 4
    for other in ("AL: E FAMILY HD", "AL: FAMILY 4K", "GOLD: TOP CHANNEL", "CUFO"):
        assert channel_for_stream(other) is None, other


def test_classify():
    assert epg.classify(show("Mbreti Luan", T0, 90)) == "movie"
    assert epg.classify(show("Shpirtrat", T0, 90, cat="Serial")) == "episode"
    assert epg.classify(show("S1E2 - Aventura", T0, 70)) == "episode"
    assert epg.classify(show("Sfungjerbob", T0, 25)) == "other"
    assert epg.classify(show("Unknown show", T0, 240, cat="")) == "other"
    assert epg.classify(show("Programi i Tring Family", T0, 120, cat="")) == "other"


def test_store_updates_and_drops_vanished(conn, settings):
    first = show("Lajme", T0 - 3600, 30)
    a, b = show("Mbreti Luan", T0, 90, year=1994), show("Shrek", T0 + 7200, 90, year=2001)
    epg.store(conn, settings, "cufo", [first, a, b], T0)
    epg.store(conn, settings, "cufo", [first, a, b], T0)  # same again: no duplicates
    assert conn.execute("SELECT count(*) FROM epg_programmes").fetchone()[0] == 3
    # The guide drops Shrek and moves Mbreti Luan by 10 minutes, which a scheduled
    # recording follows.
    pid = conn.execute("SELECT id FROM epg_programmes WHERE title = 'Mbreti Luan'").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 3600)
    moved = show("Mbreti Luan", T0 + 600, 90, year=1994)
    epg.store(conn, settings, "cufo", [first, moved, show("Tarzan", T0 + 7200, 90)], T0 + 1)
    titles = [r[0] for r in conn.execute("SELECT title FROM epg_programmes ORDER BY start")]
    assert titles == ["Lajme", "Mbreti Luan", "Tarzan"]
    r = conn.execute(
        "SELECT r.*, p.start FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id"
    ).fetchone()
    assert r["id"] == rid and r["start"] == T0 + 600
    assert r["rec_start"] == T0 + 600 - settings.record_pad_before_s


def test_match_once_per_title_and_wanted(conn, settings):
    tmdb = FakeTmdb()
    epg.store(
        conn,
        settings,
        "cufo",
        [
            show("Mbreti Luan", T0, 90, original="The Lion King", year=1994),
            show("Mbreti Luan", T0 + 86400, 90, original="The Lion King", year=1994),
            show("Shrek", T0 + 4 * 3600, 90, original="Shrek", year=2001),
            show("Sfungjerbob", T0 + 3 * 3600, 20),
        ],
        T0,
    )
    epg.match_films(conn, Matcher(conn, tmdb), T0 - 3600)
    rows = epg.programmes(conn, T0 - 1, T0 + 2 * 86400)
    assert [r["title"] for r in rows] == ["Mbreti Luan", "Shrek", "Mbreti Luan"]
    assert all(r["title_id"] for r in rows)
    lion_searches = [q for q, _ in tmdb.searches if "Lion" in q or "Luan" in q]
    assert len(lion_searches) <= 3  # the second airing reuses the first answer
    assert {epg.status(conn, r, settings).state for r in rows} == {"wanted"}


def test_schedule_clash_and_auto(conn, settings):
    tmdb = FakeTmdb()
    epg.store(
        conn, settings, "cufo",
        [show("Mbreti Luan", T0, 90, original="The Lion King", year=1994),
         show("Mbreti Luan", T0 + 86400, 90, original="The Lion King", year=1994)],
        T0 - 7200,
    )  # fmt: skip
    epg.store(
        conn, settings, "bang-bang",
        [show("Shrek", T0 + 1800, 90, original="Shrek", year=2001)], T0 - 7200,
    )  # fmt: skip
    epg.match_films(conn, Matcher(conn, tmdb), T0 - 7200)
    made = epg.auto_schedule(conn, settings, now=T0 - 7200)
    recs = conn.execute(
        """SELECT p.title, p.start, p.channel, r.decided_by FROM recordings r
           JOIN epg_programmes p ON p.id = r.programme_id ORDER BY p.start"""
    ).fetchall()
    # One connection: the older film takes its first airing, Shrek overlaps it and waits.
    assert len(made) == 1
    assert [(r["title"], r["start"]) for r in recs] == [("Mbreti Luan", T0)]
    shrek = conn.execute("SELECT id FROM epg_programmes WHERE title = 'Shrek'").fetchone()[0]
    _, warnings = epg.schedule(conn, settings, shrek, now=T0 - 7200)
    assert warnings and "overlaps Mbreti Luan" in warnings[0]
    # Cancelling by hand stops the rule from scheduling that film again.
    lion = conn.execute("SELECT id FROM recordings WHERE decided_by = 'rule'").fetchone()[0]
    epg.cancel(conn, lion)
    assert epg.auto_schedule(conn, settings, now=T0 - 7200) == []
    with pytest.raises(epg.ScheduleError):
        epg.schedule(conn, settings, shrek, now=T0 + 86400)  # over by then


def test_coverage():
    assert coverage([0, 60, 120], 0, 180) == (180, [])
    covered, gaps = coverage([0, 60, 600, 660], 0, 720)
    assert covered == 270 and gaps == [(150, 600)]  # a segment may run 30 s long
    assert coverage([], 0, 300) == (0, [(0, 300)])


def test_lost_notes_only_gaps_inside_the_programme(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    import time

    time.tzset()
    # recording 0-6000, programme 300-4560; a gap of 4056-4860 cuts off its last 8 min,
    # a gap after the programme does not count
    notes = lost_notes([(4056, 4860), (5000, 5500)], 0, 300, 4560)
    assert notes == [
        "the recording lost 8 min of the programme (01:07-01:16); the file jumps at 1:07:36"
    ]
    assert lost_notes([(10, 40)], 0, 0, 4000) == []


def test_recorder_joins_segments_and_queues_ingest(conn, settings):
    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 2, year=1994)], T0 - 600)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 600)
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    folder = settings.captures_dir / "cufo"
    folder.mkdir(parents=True)
    stale = folder / f"{r['rec_start'] - 3 * 86400}.ts"  # older than KEEP_SEGMENTS_S
    stale.write_bytes(b"old")
    recent = folder / f"{r['rec_start'] - 7200}.ts"  # kept, to join again if need be
    recent.write_bytes(b"old")
    for i, ts in enumerate(range(r["rec_start"], r["rec_end"], 60)):
        (folder / f"{ts}.ts").write_bytes(bytes([i]) * 188)
    with conn:
        conn.execute("UPDATE recordings SET status = 'recording' WHERE id = ?", (rid,))
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, r["rec_end"] + 1)
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert r["status"] == "done", r["note"]
    out = settings.recordings_dir / str(rid)
    ts = next(out.glob("*.ts"))
    assert ts.stat().st_size >= 188
    side = json.loads(next(out.glob("*.aircheck.json")).read_text())
    assert side["source_kind"] == "iptv" and side["expected_duration_s"] == 120
    assert jobs.pending(conn, "ingest", "path", str(ts))
    assert not stale.exists()  # old segments are cleared once nothing needs them
    assert recent.exists()


def test_recorder_fails_without_segments(conn, settings):
    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 2, year=1994)], T0 - 600)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 600)
    Recorder(settings, lambda: conn).tick(conn, T0 + 3 * 3600)
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert r["status"] == "failed" and "wasn't running" in r["note"]


def guide_text(client, query=""):
    """Today and tomorrow: late in the evening, a film an hour ahead is tomorrow's."""
    pages = [client.get(f"/guide?day={d}{query}") for d in (0, 1)]
    assert all(r.status_code == 200 for r in pages)
    return "".join(r.text for r in pages)


def test_guide_page_and_record_button(settings):
    import time

    now = int(time.time())
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        with conn:
            conn.execute(
                "INSERT INTO iptv_sources (name, m3u_url, max_connections) VALUES ('p', 'x', 1)"
            )
        epg.store(
            conn, settings, "cufo",
            [show("Mbreti Luan", now + 3600, 90, original="The Lion King", year=1994),
             show("Sfungjerbob", now + 600, 20)], now,
        )  # fmt: skip
        text = guide_text(client)
        assert "Mbreti Luan" in text and "Sfungjerbob" not in text
        assert "Sfungjerbob" in guide_text(client, "&all=1")
        pid = conn.execute("SELECT id FROM epg_programmes WHERE kind = 'movie'").fetchone()[0]
        r = client.post(f"/guide/{pid}/record", data={"back_to": "/guide?day=0"})
        assert r.status_code == 200 and "will be recorded" in r.text
        rec = conn.execute("SELECT * FROM recordings").fetchone()
        assert rec["status"] == "scheduled" and rec["decided_by"] == "user"
        r = client.post(f"/recordings/{rec['id']}/cancel", data={"back_to": "/guide"})
        assert "cancelled" in r.text
        assert conn.execute("SELECT status FROM recordings").fetchone()[0] == "skipped"
        conn.close()


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.code = cmd, None
        FakeProc.started.append(self)

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.code = -9


def two_films_at_once(conn, settings, providers):
    with conn:
        conn.execute("DELETE FROM iptv_sources")
        for i, (name, n) in enumerate(providers, 1):
            sid = conn.execute(
                "INSERT INTO iptv_sources (name, m3u_url, max_connections, priority)"
                " VALUES (?, 'x', ?, ?)",
                (name, n, i),
            ).lastrowid
            for ch in ("cufo", "bang-bang"):
                conn.execute(
                    "INSERT INTO channel_streams (channel, source_id, name, stream_url, priority)"
                    " VALUES (?, ?, ?, ?, 1)",
                    (ch, sid, f"{name}: {ch}", f"http://{name}/{ch}.ts"),
                )
    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 90, year=1994)], T0 - 600)
    epg.store(conn, settings, "bang-bang", [show("Shrek", T0, 90, year=2001)], T0 - 600)
    for (pid,) in conn.execute("SELECT id FROM epg_programmes").fetchall():
        epg.schedule(conn, settings, pid, now=T0 - 600)


def fake_subprocess(popen):
    """The recorder's subprocess module with Popen (ffmpeg capturing) swapped out; run()
    stays real, so clips can still be probed and generated."""
    import subprocess
    import types

    return types.SimpleNamespace(
        Popen=popen,
        run=subprocess.run,
        SubprocessError=subprocess.SubprocessError,
        TimeoutExpired=subprocess.TimeoutExpired,
        DEVNULL=subprocess.DEVNULL,
        PIPE=subprocess.PIPE,
    )


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    from aircheck import recorder, streams

    FakeProc.started = []
    monkeypatch.setattr(recorder, "subprocess", fake_subprocess(FakeProc))
    monkeypatch.setattr(streams, "resolve", lambda url, client=None: url)
    return FakeProc


def test_two_providers_record_two_channels_at_once(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1), ("b", 1)])
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, T0)
    urls = sorted(p.cmd[p.cmd.index("-i") + 1] for p in fake_ffmpeg.started)
    # The older film (1994, on cufo) takes provider a; Shrek goes to b.
    assert urls == ["http://a/cufo.ts", "http://b/bang-bang.ts"]
    assert rec.in_use() == {1: 1, 2: 1}


def test_one_connection_records_one_channel(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1)])
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, T0)
    assert [p.cmd[p.cmd.index("-i") + 1] for p in fake_ffmpeg.started] == ["http://a/cufo.ts"]
    note = conn.execute(
        """SELECT r.note FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           WHERE p.channel = 'bang-bang'"""
    ).fetchone()[0]
    assert "free IPTV connection" in note


def test_broken_stream_fails_over_to_next_provider(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1), ("b", 1)])
    with conn:  # only Mbreti Luan
        conn.execute(
            "DELETE FROM recordings WHERE programme_id IN"
            " (SELECT id FROM epg_programmes WHERE channel = 'bang-bang')"
        )
    rec = Recorder(settings, lambda: conn)
    rec._start_backups = lambda conn, want: None  # backups are tested below
    rec.tick(conn, T0)
    fake_ffmpeg.started[-1].code = 1  # provider a's stream dies straight away
    rec.tick(conn, T0 + 5)  # noticed: hard failure, next stream
    rec.tick(conn, T0 + 10)  # started again
    urls = [p.cmd[p.cmd.index("-i") + 1] for p in fake_ffmpeg.started]
    assert urls[:2] == ["http://a/cufo.ts", "http://b/cufo.ts"]
    assert rec.captures["cufo"].source_id == 2


def only_cufo(conn):
    with conn:
        conn.execute(
            "DELETE FROM recordings WHERE programme_id IN"
            " (SELECT id FROM epg_programmes WHERE channel = 'bang-bang')"
        )


def test_free_connection_records_a_backup_on_another_provider(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1), ("b", 1)])
    only_cufo(conn)
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, T0)
    cmds = [p.cmd for p in fake_ffmpeg.started]
    assert [c[c.index("-i") + 1] for c in cmds] == ["http://a/cufo.ts", "http://b/cufo.ts"]
    assert "/cufo/backup/" in cmds[1][-1]
    assert rec.in_use() == {1: 1, 2: 1}
    # provider a drops: the backup keeps recording, the main capture waits for a
    fake_ffmpeg.started[0].code = 1
    rec.tick(conn, T0 + 5)
    assert rec.backups["cufo"].proc is not None and rec.backups["cufo"].source_id == 2


def test_backup_gives_way_to_another_channel(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1), ("b", 1)])
    rec = Recorder(settings, lambda: conn)
    with conn:  # Shrek starts later
        conn.execute(
            "UPDATE recordings SET rec_start = rec_start + 3600 WHERE programme_id IN"
            " (SELECT id FROM epg_programmes WHERE channel = 'bang-bang')"
        )
    start = conn.execute("SELECT min(rec_start) FROM recordings").fetchone()[0]
    rec.tick(conn, start)
    assert set(rec.backups) == {"cufo"}
    rec.tick(conn, start + 3600)
    assert not rec.backups and set(rec.captures) == {"cufo", "bang-bang"}
    assert rec.captures["bang-bang"].source_id is not None  # it got a connection


def test_pick_segments():
    from aircheck.recorder import Part

    def m(*spans):
        return [(t, f"x{t}", n) for t, n in spans]

    full = m(*[(t, 60) for t in range(0, 720, 60)])
    # no holes: the main capture, backup unused
    parts, why, left = pick_segments(full, full, 0, 720)
    assert [x.path for x in parts] == [f"x{t}" for t in range(0, 720, 60)] and why == ""
    # the stream dropped 20 s into the minute at 60 and came back at 140: 80-140 is a
    # hole even though the segments' names alone (60, 140) look nearly continuous
    main = m((0, 60), (60, 20), *[(t, 60) for t in range(140, 720, 60)])
    backup = [(t, f"b{t}", 60) for t in range(0, 720, 60)]
    parts, why, left = pick_segments(main, backup, 0, 720)
    fills = [(x.start, x.path, x.inpoint, x.outpoint) for x in parts if x.fill]
    assert fills == [(80, "b60", 20, 60), (120, "b120", 0, 20)]
    assert why == "gaps filled from the backup (60 s)" and left == []
    # the backup's provider runs 3 s behind: the same moment is 3 s later in its files
    parts, _, _ = pick_segments(main, backup, 0, 720, shift=3)
    fills = [(x.start, x.path, x.inpoint, x.outpoint) for x in parts if x.fill]
    assert fills == [(80, "b60", 23, 60), (117, "b120", 0, 23)]
    # a hole the backup doesn't cover either stays a hole
    parts, why, left = pick_segments(main, backup[:2], 0, 720)
    assert left == [(120, 140)] and isinstance(parts[0], Part)
    # backup covered more: it is the base
    parts, why, _ = pick_segments(m((0, 60)), backup, 0, 720)
    assert why == "used the backup" and parts[0].path == "b0" and len(parts) == 12
    # unknown lengths (unreadable segments): a segment lasts until the next one
    assert pick_segments(m((0, None), (60, None)), [], 0, 120)[2] == []


def test_a_skipped_stream_stays_out_after_a_refresh(conn):
    """A source's "AL: FAMILY HD" carried the wrong channel: skipped, the next refresh of
    its channel list leaves it out, and the source's other Family HD stream stays."""
    from aircheck import streams

    sid = conn.execute("SELECT id FROM iptv_sources WHERE name = 'p'").fetchone()[0]
    listed = [
        ("family-hd", "AL: FAMILY HD", "http://h/1.ts", 1),
        ("family-hd", "GOLD: FAMILY ᴴᴰ", "http://h/2.ts", 2),
    ]
    streams.save_streams(conn, sid, listed)
    assert streams.skip_stream(conn, "p", "AL: FAMILY HD", "wrong channel") == ["family-hd"]
    names = lambda: [r[0] for r in conn.execute("SELECT name FROM channel_streams")]  # noqa: E731
    assert names() == ["GOLD: FAMILY ᴴᴰ"]
    streams.save_streams(conn, sid, listed)
    assert names() == ["GOLD: FAMILY ᴴᴰ"]
    assert streams.unskip_stream(conn, "p", "AL: FAMILY HD") == 1
    streams.save_streams(conn, sid, listed)
    assert sorted(names()) == ["AL: FAMILY HD", "GOLD: FAMILY ᴴᴰ"]
    with pytest.raises(ValueError):
        streams.skip_stream(conn, "nobody", "AL: FAMILY HD")


def test_sources_page_add_edit_delete(settings, monkeypatch):
    from aircheck import streams

    monkeypatch.setattr(
        streams, "test",
        lambda src, client=None, play=True: streams.TestResult(
            ok=True, lines=["1 stream plays"],
            streams=[("cufo", "AL: CUFO", "http://tuner.local/live/1.ts", 1)],
        ),
    )  # fmt: skip
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        r = client.post(
            "/sources",
            data={"name": "tuner2", "playlist": "http://tuner.local/lineup.m3u?token=secret",
                  "max_connections": "2"},
        )  # fmt: skip
        assert "Added" in r.text and "1 stream plays" in r.text
        src = conn.execute("SELECT * FROM iptv_sources WHERE name = 'tuner2'").fetchone()
        assert src["m3u_url"] == "http://tuner.local/lineup.m3u?token=secret"
        assert src["max_connections"] == 2
        assert "secret" not in client.get("/sources").text
        shown = client.get("/sources?show=1").text
        assert "token=secret" in shown and "Hide full URLs" in shown
        assert conn.execute("SELECT count(*) FROM channel_streams").fetchone()[0] == 1
        r = client.post(
            f"/sources/{src['id']}/edit",
            data={"name": "tuner2", "url": "http://tuner.local/new.m3u", "max_connections": "3",
                  "priority": "1"},
        )  # fmt: skip
        src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (src["id"],)).fetchone()
        assert src["m3u_url"] == "http://tuner.local/new.m3u" and src["max_connections"] == 3
        assert src["enabled"] == 0  # the box was left unticked
        r = client.post("/sources", data={"name": "x", "playlist": ""})
        assert "Not added" in r.text
        client.post(f"/sources/{src['id']}/delete")
        assert conn.execute("SELECT count(*) FROM channel_streams").fetchone()[0] == 0
        conn.close()


def test_sources_page_keeps_backup_addresses(settings, monkeypatch):
    from aircheck import streams

    monkeypatch.setattr(
        streams, "test", lambda src, client=None, play=True: streams.TestResult(ok=True)
    )
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        r = client.post(
            "/sources",
            data={"name": "b", "playlist": "http://tuner.local/lineup.m3u",
                  "backups": "mirror.example:8080/\nhttps://Two.example"},
        )  # fmt: skip
        assert "Added" in r.text
        src = conn.execute("SELECT * FROM iptv_sources WHERE name = 'b'").fetchone()
        assert src["backup_urls"] == "http://mirror.example:8080\nhttps://two.example"
        assert "http://mirror.example:8080\nhttps://two.example</textarea>" in r.text
        r = client.post(
            f"/sources/{src['id']}/edit",
            data={"name": "b", "priority": "1", "enabled": "1", "backups": "ftp://no"},
        )
        assert "Not saved" in r.text
        client.post(
            f"/sources/{src['id']}/edit",
            data={"name": "b", "priority": "1", "enabled": "1", "backups": ""},
        )
        src = conn.execute("SELECT * FROM iptv_sources WHERE name = 'b'").fetchone()
        assert src["backup_urls"] == ""
        conn.close()


def test_backup_addresses_parse_and_swap_in():
    from aircheck import streams

    assert streams.parse_backups(" a.example:81 , http://b.example/x\n\nA.example:81") == [
        "http://a.example:81", "http://b.example",
    ]  # fmt: skip
    with pytest.raises(ValueError):
        streams.parse_backups("ftp://c.example")
    url = "http://main:80/live/1.ts?x=1"
    assert streams.alternates(url, "b1\nhttps://b2:8443") == [
        url, "http://b1/live/1.ts?x=1", "https://b2:8443/live/1.ts?x=1",
    ]  # fmt: skip
    assert streams.alternates("/srv/lineup.m3u", "b1") == ["/srv/lineup.m3u"]
    # a stream listed from a backup goes back to the main address too
    main = "http://main:80/lineup.m3u"
    assert streams.stream_urls("http://b1/live/1.ts", main, "b1") == [
        "http://b1/live/1.ts", "http://main:80/live/1.ts",
    ]  # fmt: skip
    # a stream on some other host has no alternates
    assert streams.stream_urls("http://cdn/x.ts", main, "b1") == ["http://cdn/x.ts"]


def test_playlist_is_read_from_a_backup_address():
    """The main address refuses (HTTP 503): the playlist comes from the backup."""
    import httpx

    from aircheck import streams

    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.host)
        if req.url.host == "main":
            return httpx.Response(503)
        body = '#EXTM3U\n#EXTINF:-1 group-title="AL| KIDS",AL: ÇUFO\nhttp://backup:8080/live/7.ts\n'
        return httpx.Response(200, text=body)

    src = {"name": "p", "m3u_url": "http://main/lineup.m3u", "backup_urls": "http://backup:8080"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        found = streams.find_streams(src, client)
    assert [s[2] for s in found] == ["http://backup:8080/live/7.ts"]
    assert seen == ["main", "backup"]


def test_recording_opens_the_stream_on_a_backup_address(monkeypatch):
    from aircheck import recorder, streams

    def resolve(url, client=None):
        if "//main" in url:
            raise OSError("connection refused")
        return url + "?token=1"

    monkeypatch.setattr(streams, "resolve", resolve)
    st = {"stream_url": "http://main/live/1.ts", "provider_url": "http://main/lineup.m3u",
          "provider_backups": "http://b2"}  # fmt: skip
    assert streams.resolve_any(recorder._stream_urls(st)) == "http://b2/live/1.ts?token=1"
    st["provider_backups"] = ""
    with pytest.raises(OSError):
        streams.resolve_any(recorder._stream_urls(st))


def test_parse_xmltv_plain_and_gzipped():
    import gzip

    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <tv>
      <channel id="Cufo.al"><display-name>Cufo</display-name></channel>
      <programme start="20261108180000 +0000" stop="20261108193000 +0000" channel="Cufo.al">
        <title>Mbreti Luan</title>
        <title>The Lion King</title>
        <date>1994</date>
        <category>Animation</category>
      </programme>
    </tv>"""
    start = 1794150000  # 2026-11-08 15:00 UTC
    end = start + 86400
    for payload in (xml, gzip.compress(xml)):
        parsed = epg.parse_xmltv(payload, start, end)
        assert len(parsed["cufo"]) == 1
        p = parsed["cufo"][0]
        assert p["title"] == "Mbreti Luan" and p["original_title"] == "The Lion King"
        assert p["year"] == 1994 and epg.animated(p)


_GUIDE_MEDIA_TMP = tempfile.TemporaryDirectory(prefix="aircheck-test-guide-")
atexit.register(_GUIDE_MEDIA_TMP.cleanup)
_GUIDE_CLIPS: dict[tuple[bool, float, str, str], Path] = {}
_REPLAY_SRC: Path | None = None
_REPLAY_CLIPS: dict[tuple[bool, bool], Path] = {}


def make_clip(path, black: bool, seconds=3, size="320x240", acodec="aac"):
    import subprocess

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    key = (black, seconds, size, acodec)
    cached = _GUIDE_CLIPS.get(key)
    if cached is None:
        cached = Path(_GUIDE_MEDIA_TMP.name) / f"clip_{len(_GUIDE_CLIPS)}.ts"
        video = f"color=c=black:s={size}:r=25" if black else f"testsrc=s={size}:r=25"
        audio = "anullsrc=r=48000:cl=stereo" if black else "sine=f=440:r=48000"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", video,
             "-f", "lavfi", "-i", audio, "-t", str(seconds), "-c:v", "libx264", "-c:a", acodec,
             "-f", "mpegts", str(cached)],
            check=True,
        )  # fmt: skip
        _GUIDE_CLIPS[key] = cached
    shutil.copy2(cached, dst)


def test_blank_spots_the_providers_stand_in_picture(tmp_path):
    from aircheck.recorder import blank

    make_clip(tmp_path / "black.ts", black=True)
    make_clip(tmp_path / "real.ts", black=False)
    assert blank(tmp_path / "black.ts")
    assert not blank(tmp_path / "real.ts")


def test_blank_needs_both_dark_and_silent(tmp_path, monkeypatch):
    import subprocess

    from aircheck import recorder

    def clip(name, video, audio):
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", video]
        if audio:
            cmd += ["-f", "lavfi", "-i", audio, "-c:a", "aac"]
        subprocess.run([*cmd, "-t", "2", "-c:v", "libx264", str(tmp_path / name)], check=True)
        return tmp_path / name

    black, bars = "color=c=black:s=320x240:r=25", "testsrc=s=320x240:r=25"
    assert not recorder.blank(clip("dark-scene.ts", black, "sine=f=440:r=48000"))
    assert not recorder.blank(clip("silent-scene.ts", bars, "anullsrc=r=48000:cl=stereo"))
    assert recorder.blank(clip("no-sound.ts", black, None))
    assert not recorder.blank(tmp_path / "missing.ts")

    # a channel that is heard is settled without decoding its picture
    real, calls = subprocess.run, []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or real(cmd, **k))
    assert not recorder.blank(tmp_path / "dark-scene.ts")
    assert len(calls) == 1 and "-vn" in calls[0]


@pytest.mark.parametrize("broken", ["missing", "empty", "junk"])
def test_join_goes_past_a_segment_that_cannot_be_read(tmp_path, monkeypatch, broken):
    """ffmpeg stops at such a file and reports success: the rest of the film was lost."""
    from aircheck import recorder

    monkeypatch.setattr(recorder, "JOIN_SLACK_S", 1)
    parts = []
    for i in range(3):
        p = tmp_path / f"{T0 + 60 * i}.ts"
        if i != 1:
            make_clip(p, black=False)
        elif broken != "missing":
            p.write_bytes(b"" if broken == "empty" else b"junk" * 500)
        parts.append(recorder.Part(T0 + 60 * i, p))
    out = tmp_path / "joined.ts"
    assert recorder.join_segments(parts, out) == 0
    assert recorder.segment_length(out) == pytest.approx(6, abs=0.5)
    assert sorted(p.name for p in tmp_path.glob("joined*")) == ["joined.ts"]


def test_join_that_fails_does_not_hold_up_the_captures(conn, settings, fake_ffmpeg, monkeypatch):
    two_films_at_once(conn, settings, [("a", 1), ("b", 1)])
    rec = Recorder(settings, lambda: conn)
    with conn:  # Mbreti Luan is over, Shrek is on
        conn.execute(
            "UPDATE recordings SET rec_end = ?, status = 'recording' WHERE programme_id IN"
            " (SELECT id FROM epg_programmes WHERE channel = 'cufo')",
            (T0 - 1,),
        )
    tries = []

    def finish(conn, r):
        tries.append(r["id"])
        raise OSError("No space left on device")

    monkeypatch.setattr(rec, "finish", finish)
    rec.tick(conn, T0)
    assert rec.captures["bang-bang"].proc is not None
    rec.tick(conn, T0 + 5)
    assert len(tries) == 1  # not every five seconds
    rec.tick(conn, T0 + 301)
    assert len(tries) == 2


def test_a_stream_that_drops_after_a_healthy_run_is_reopened_at_once(
    conn, settings, fake_ffmpeg, monkeypatch
):
    two_films_at_once(conn, settings, [("a", 1)])
    only_cufo(conn)
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, T0)
    rec.captures["cufo"].played = True
    fake_ffmpeg.started[-1].code = 0
    rec.tick(conn, T0 + 600)
    assert len(fake_ffmpeg.started) == 2 and rec.captures["cufo"].proc is not None
    # dropped again right away: this time it waits
    rec.captures["cufo"].played = True
    fake_ffmpeg.started[-1].code = 0
    rec.tick(conn, T0 + 640)
    assert len(fake_ffmpeg.started) == 2


def test_join_drops_the_stand_in_a_provider_sent_as_a_file(tmp_path):
    from aircheck.recorder import drop_stand_ins

    def seg(t, black=False, seconds=3):
        make_clip(tmp_path / f"{t}.ts", black=black, seconds=seconds)
        return (t, tmp_path / f"{t}.ts")

    segs = [
        seg(T0),
        seg(T0 + 60),  # the stream dropped 40 s later: short, but real
        seg(T0 + 100, seconds=45),  # 45 s of video in 5 s: downloaded, not aired
        seg(T0 + 105),
        seg(T0 + 110, black=True),  # black and silent, cut short by a restart
        seg(T0 + 115),
        seg(T0 + 175),
    ]
    kept, dropped = drop_stand_ins(segs)
    assert dropped == 2
    assert [t - T0 for t, _ in kept] == [0, 60, 105, 115, 175]


def test_recorder_re_encodes_segments_a_reconnect_brought_in_another_format(conn, settings):
    """On a reconnect the provider handed out another feed: the first segment is AAC at
    640x360, the rest MP2 at 320x240. The odd one is re-encoded to the format most of the
    recording came in, so the joined file has one sound codec and one picture size (mixed,
    the ingest's remux fails with "Invalid data found when processing input")."""
    import subprocess

    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 2, year=1994)], T0 - 600)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 600)
    with conn:
        conn.execute(
            "UPDATE recordings SET status = 'recording', rec_start = ?, rec_end = ? WHERE id = ?",
            (T0, T0 + 40, rid),
        )
    main = settings.captures_dir / "cufo"
    main.mkdir(parents=True)
    for t in range(0, 40, 10):
        if t == 0:
            make_clip(main / f"{T0 + t}.ts", black=False, seconds=10, size="640x360")
        else:
            make_clip(main / f"{T0 + t}.ts", black=False, seconds=10, acodec="mp2")
    rec = Recorder(settings, lambda: conn)
    rec.finish(conn, conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone())
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert r["status"] == "done", r["note"]
    assert "re-encoded 1 segment that came in another format" in r["note"], r["note"]
    out = Path(r["output_path"])
    assert not list(out.parent.glob(".fill-*"))
    widths = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=width",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert {w.strip(",") for w in widths} == {"320"} and 950 <= len(widths) <= 1010
    remux = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-map", "0", "-c", "copy", "-f", "matroska",
         "-y", str(out.with_suffix(".mkv"))],
        capture_output=True, text=True,
    )  # fmt: skip
    assert remux.returncode == 0, remux.stderr
    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-map", "0:a", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr  # fmt: skip
    assert "Invalid data" not in decode and "Header missing" not in decode


def test_recorder_fills_a_short_dropout_from_a_backup_in_another_format(conn, settings):
    """A 6 s dropout, under the minute the segments' names could show, is filled from the
    backup. The backup's provider sends 640x360 with AAC sound where the main one sends
    320x240 with MP2: the cut is re-encoded to match, so the join is one clean format."""
    import subprocess

    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 2, year=1994)], T0 - 600)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 600)
    with conn:
        conn.execute(
            "UPDATE recordings SET status = 'recording', rec_start = ?, rec_end = ? WHERE id = ?",
            (T0, T0 + 40, rid),
        )
    main, backup = settings.captures_dir / "cufo", settings.captures_dir / "cufo" / "backup"
    backup.mkdir(parents=True)
    for t in range(0, 40, 10):
        make_clip(main / f"{T0 + t}.ts", black=False, seconds=4 if t == 10 else 10,
                  acodec="mp2")  # fmt: skip
        make_clip(backup / f"{T0 + t}.ts", black=False, seconds=10, size="640x360")
    rec = Recorder(settings, lambda: conn)
    rec.finish(conn, conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone())
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert r["status"] == "done" and "gaps filled from the backup (6 s)" in r["note"], r["note"]
    out = Path(r["output_path"])
    assert not list(out.parent.glob(".fill-*"))
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=width",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    probe = [w.strip(",") for w in probe]
    assert set(probe) == {"320"} and 950 <= len(probe) <= 1010  # 40 s at 25 fps, one size
    errors = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-map", "0:a", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr  # fmt: skip
    assert "Invalid data" not in errors and "Header missing" not in errors


def test_provider_shift_measures_how_far_apart_two_providers_run(tmp_path):
    """The same programme reaches each provider with its own delay; the backup's cut has
    to be taken that much later (or earlier) to meet the main picture."""
    import subprocess

    from aircheck.recorder import provider_shift

    def audio(name, start, codec):
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
             "anoisesrc=color=pink:seed=7:r=48000,lowpass=3000", "-ss", str(start), "-t", "60",
             "-c:a", codec, "-f", "mpegts", str(tmp_path / name)],
            check=True,
        )  # fmt: skip
        return tmp_path / name

    main = [(T0, audio("m.ts", 0, "mp2"), 60.0)]
    # the backup's minute, named the same second, holds the programme 2.5 s further on
    backup = [(T0, audio("b.ts", 2.5, "aac"), 60.0)]
    assert abs(provider_shift(main, backup, T0) + 2.5) < 0.2
    # a backup minute named 10 s later holding the same moment: it runs 10 s behind
    backup = [(T0 + 10, audio("c.ts", 0, "aac"), 60.0)]
    assert abs(provider_shift(main, backup, T0) - 10) < 0.2


def test_capture_checks_what_a_run_wrote_after_it_ended_by_itself(settings, monkeypatch):
    """The stand-in served at download speed: ffmpeg writes it and exits in seconds, so
    the checks made while it runs never see it."""
    import time

    from aircheck import recorder, streams

    black: set[str] = set()

    class Exits:
        def __init__(self, cmd, **kw):
            url, out = cmd[cmd.index("-i") + 1], cmd[-1]
            make_clip(out.replace("%s", str(int(time.time()))), black=url in black)

        def poll(self):
            return 0

    monkeypatch.setattr(recorder, "subprocess", fake_subprocess(Exits))
    monkeypatch.setattr(streams, "resolve", lambda url, client=None: url)
    stream_rows = [
        {"id": i, "source_id": 1, "name": n, "provider": "p", "stream_url": f"http://p/{i}.ts"}
        for i, n in ((1, "AL: CUFO"), (2, "GOLD: CUFO"))
    ]
    cap = recorder.Capture(settings, "cufo", lambda: stream_rows, lambda sid, me: True)
    black.add("http://p/1.ts")
    now = time.time()
    cap.poll(now)  # started, wrote the stand-in, ended
    cap.poll(now + 8)
    assert recorder.segments(cap.dir) == []
    assert recorder.PLACEHOLDER in cap.error and cap.stream["name"] == "GOLD: CUFO"

    time.sleep(1.1)  # a new second, so a new segment name
    cap.poll(now + 30)  # the next stream: real, then it ends too
    cap.poll(now + 31)
    assert len(recorder.segments(cap.dir)) == 1  # a real segment is kept
    assert "ffmpeg exited" in cap.error


def upcoming(conn, settings, minutes_ahead=20):
    import time

    now = int(time.time())
    epg.store(
        conn, settings, "cufo",
        [show("Mbreti Luan", now + minutes_ahead * 60, 90, year=1994)], now - 60,
    )  # fmt: skip
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=now)
    with conn:
        sid = conn.execute("SELECT id FROM iptv_sources").fetchone()[0]
        for prio, name in enumerate(("AL: CUFO", "GOLD: CUFO"), 1):
            conn.execute(
                "INSERT INTO channel_streams (channel, source_id, name, stream_url, priority)"
                " VALUES ('cufo', ?, ?, ?, ?)",
                (sid, name, f"http://p/{prio}.ts", prio),
            )
    return now, rid


@pytest.fixture
def fake_clip(monkeypatch):
    """ffmpeg that writes a test clip: black for the URLs in `black`, else real."""
    from aircheck import recorder, streams

    black: set[str] = set()

    class Proc:
        def __init__(self, cmd, **kw):
            url, out = cmd[cmd.index("-i") + 1], cmd[-1]
            make_clip(out, black=url in black, seconds=12)
            self.stderr = __import__("io").BytesIO(b"")
            Proc.urls.append(url)

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    Proc.urls = []
    monkeypatch.setattr(recorder, "subprocess", fake_subprocess(Proc))
    monkeypatch.setattr(recorder, "TEST_S", 12)
    monkeypatch.setattr(recorder, "PLACEHOLDER_WAIT_S", 0)
    monkeypatch.setattr(streams, "resolve", lambda url, client=None: url)
    return Proc, black


def test_upcoming_recording_gets_a_test_clip(conn, settings, fake_clip):
    proc, _ = fake_clip
    now, rid = upcoming(conn, settings)  # starts in 20 min: inside the 30 min lead
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, now)  # queued and started
    rec.tick(conn, now + 1)  # finished, probed
    t = conn.execute("SELECT * FROM recording_tests WHERE recording_id = ?", (rid,)).fetchone()
    assert t["status"] == "ok", t["note"]
    assert t["stream"] == "AL: CUFO (p)" and "320×240 h264, aac audio" in t["note"]
    assert t["thumb_path"] and Path(t["thumb_path"]).exists()
    rec.tick(conn, now + 2)
    assert len(proc.urls) == 1  # one automatic test per recording


def test_black_stream_moves_test_to_next_stream(conn, settings, fake_clip):
    proc, black = fake_clip
    black.add("http://p/1.ts")
    now, rid = upcoming(conn, settings)
    rec = Recorder(settings, lambda: conn)
    for i in range(4):
        rec.tick(conn, now + i)
    t = conn.execute("SELECT * FROM recording_tests").fetchone()
    assert t["status"] == "ok" and t["stream"] == "GOLD: CUFO (p)"
    assert "AL: CUFO (p): black and silent" in t["note"]
    black.add("http://p/2.ts")
    with conn:
        conn.execute(
            "INSERT INTO recording_tests (recording_id, channel, requested_by)"
            " VALUES (?, 'cufo', 'user')",
            (rid,),
        )
    for i in range(4, 9):
        rec.tick(conn, now + i)
    t = conn.execute("SELECT * FROM recording_tests ORDER BY id DESC").fetchone()
    assert t["status"] == "failed" and "may be off air" in t["note"]


def test_no_automatic_test_far_ahead_and_cleanup(conn, settings, fake_clip):
    from aircheck import services

    now, rid = upcoming(conn, settings, minutes_ahead=180)
    rec = Recorder(settings, lambda: conn)
    rec.tick(conn, now)
    assert conn.execute("SELECT count(*) FROM recording_tests").fetchone()[0] == 0
    with conn:
        conn.execute(
            "INSERT INTO recording_tests (recording_id, channel, requested_by)"
            " VALUES (?, 'cufo', 'user')",
            (rid,),
        )
    rec.tick(conn, now)
    rec.tick(conn, now + 1)
    t = conn.execute("SELECT * FROM recording_tests").fetchone()
    assert t["status"] == "ok" and Path(t["clip_path"]).exists()
    assert services.clean_tests(settings, conn, now=now + 3600) == 0  # still fresh
    assert services.clean_tests(settings, conn, now=now + 13 * 3600) == 2
    t = conn.execute("SELECT * FROM recording_tests").fetchone()
    assert t["clip_path"] is None and not list(settings.tests_dir.iterdir())


def test_test_gives_way_to_a_recording(conn, settings, fake_ffmpeg):
    two_films_at_once(conn, settings, [("a", 1)])
    with conn:  # Shrek's channel is tested just before both films start
        conn.execute(
            "INSERT INTO recording_tests (channel, requested_by) VALUES ('bang-bang', 'user')"
        )
    rec = Recorder(settings, lambda: conn)
    rec.run_tests(conn, T0 - 400)
    assert rec.in_use() == {1: 1}
    rec.tick(conn, T0)  # Mbreti Luan's window opens; the test is in the way
    rec.tick(conn, T0 + 15)  # the capture's next try
    t = conn.execute("SELECT * FROM recording_tests").fetchone()
    assert t["status"] == "queued" and "recording needed the connection" in t["note"]
    assert [p.cmd[p.cmd.index("-i") + 1] for p in fake_ffmpeg.started][-1] == "http://a/cufo.ts"


def test_guide_test_now_button(settings):
    import time

    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        with conn:
            conn.execute("INSERT INTO iptv_sources (name, m3u_url) VALUES ('p', 'x')")
        now = int(time.time())
        epg.store(conn, settings, "cufo", [show("Mbreti Luan", now + 7200, 90, year=1994)], now)
        pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
        rid, _ = epg.schedule(conn, settings, pid, now=now)
        assert "Test now" in guide_text(client)
        r = client.post(f"/recordings/{rid}/test", data={"back_to": "/guide"})
        assert "Testing the channel" in r.text and "Test queued" in r.text
        client.post(f"/recordings/{rid}/test", data={"back_to": "/guide"})
        assert conn.execute("SELECT count(*) FROM recording_tests").fetchone()[0] == 1
        assert client.get("/tests/1/thumb.jpg").status_code == 404
        conn.close()


def test_guide_tmdb_link_falls_back_to_kind_search():
    from aircheck.web import _tmdb_ref

    base = dict.fromkeys(
        ["tmdb_id", "title_en", "t_title_sq", "t_year", "k_movie_id", "k_movie_title",
         "k_movie_year", "k_tv_id", "k_tv_name", "k_tv_year"]
    )  # fmt: skip
    matched = base | {"kind": "movie", "tmdb_id": 8587, "title_en": "The Lion King",
                      "t_year": 1994, "k_movie_id": 1}  # fmt: skip
    assert _tmdb_ref(matched) == {"url": "https://www.themoviedb.org/movie/8587",
                                  "name": "The Lion King", "year": 1994, "sure": True}  # fmt: skip
    film = base | {"kind": "movie", "k_movie_id": 5, "k_movie_title": "Monster Zone"}
    assert _tmdb_ref(film)["url"].endswith("/movie/5") and not _tmdb_ref(film)["sure"]
    show = base | {"kind": "episode", "k_tv_id": 7, "k_tv_name": "Chuggington"}
    assert _tmdb_ref(show)["url"] == "https://www.themoviedb.org/tv/7"
    assert _tmdb_ref(base | {"kind": "other"}) is None


def replayed_clip(path, replay: bool = True, picture_too: bool = True):
    """20 s of a moving picture that never repeats (rule 30) and noise; with `replay`,
    then seconds 8-20 again (the provider jumping 12 s back), or only the sound again
    with `picture_too` off."""
    global _REPLAY_SRC
    import subprocess

    key = (replay, picture_too)
    cached = _REPLAY_CLIPS.get(key)
    if cached is None:
        if _REPLAY_SRC is None:
            _REPLAY_SRC = Path(_GUIDE_MEDIA_TMP.name) / "replay.src.ts"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "cellauto=s=80x60:rule=30:r=25,scale=320:240:flags=neighbor",
                 "-f", "lavfi", "-i", "anoisesrc=color=pink:seed=3:r=48000,lowpass=3000",
                 "-t", "32", "-c:v", "libx264", "-c:a", "mp2", "-f", "mpegts", str(_REPLAY_SRC)],
                check=True,
            )  # fmt: skip
        cached = Path(_GUIDE_MEDIA_TMP.name) / f"replay_{int(replay)}_{int(picture_too)}.ts"
        if not replay:
            v, a = (
                "[0:v]trim=0:32,setpts=PTS-STARTPTS[v]",
                "[0:a]atrim=0:32,asetpts=PTS-STARTPTS[a]",
            )
        else:
            a = (
                "[0:a]asplit[a1][a2];[a1]atrim=0:20,asetpts=PTS-STARTPTS[x];"
                "[a2]atrim=8:20,asetpts=PTS-STARTPTS[y];[x][y]concat=n=2:v=0:a=1[a]"
            )
            # without the picture: the video just carries on (20-32 s), never repeating
            cut = "8:20" if picture_too else "20:32"
            v = (
                f"[0:v]split[v1][v2];[v1]trim=0:20,setpts=PTS-STARTPTS[p];"
                f"[v2]trim={cut},setpts=PTS-STARTPTS[q];[p][q]concat=n=2:v=1:a=0[v]"
            )
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(_REPLAY_SRC),
             "-filter_complex", f"{v};{a}", "-map", "[v]", "-map", "[a]",
             "-c:v", "libx264", "-c:a", "mp2", "-f", "mpegts", str(cached)],
            check=True,
        )  # fmt: skip
        _REPLAY_CLIPS[key] = cached
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dst)
    return dst


def test_replay_at_spots_a_provider_sending_its_buffer_again(tmp_path):
    """Before a stream drops, a provider can lose its own feed and send again what it
    sent seconds earlier: sound and picture jump back. The same sound over a picture
    that carries on (music looped under rolling credits) is the programme itself."""
    from aircheck.recorder import replay_at

    at = replay_at(replayed_clip(tmp_path / "r.ts"))
    # a fingerprint value sums up ~2 s of sound: the match starts up to that much early,
    # the safe side (the backup fills from there)
    assert at is not None and 17.5 <= at <= 20.5, at
    assert replay_at(replayed_clip(tmp_path / "c.ts", replay=False)) is None
    assert replay_at(replayed_clip(tmp_path / "m.ts", picture_too=False)) is None


def test_recorder_fills_a_replay_from_the_backup(conn, settings):
    """A main segment that replays its buffer counts as ending where the replay starts,
    and the backup fills the rest of it."""
    epg.store(conn, settings, "cufo", [show("Mbreti Luan", T0, 2, year=1994)], T0 - 600)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    rid, _ = epg.schedule(conn, settings, pid, now=T0 - 600)
    with conn:
        conn.execute(
            "UPDATE recordings SET status = 'recording', rec_start = ?, rec_end = ? WHERE id = ?",
            (T0, T0 + 32, rid),
        )
    main, backup = settings.captures_dir / "cufo", settings.captures_dir / "cufo" / "backup"
    backup.mkdir(parents=True)
    replayed_clip(main / f"{T0}.ts")
    make_clip(backup / f"{T0}.ts", black=False, seconds=32, acodec="mp2")
    rec = Recorder(settings, lambda: conn)
    rec.finish(conn, conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone())
    r = conn.execute("SELECT * FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert "cut 1 replay of the provider's buffer" in r["note"], r["note"]
    assert "gaps filled from the backup" in r["note"], r["note"]


def test_plan_join_lines_joins_up_by_the_sound(tmp_path):
    """The clock can't tell a provider that paused (nothing lost) from one that skipped
    seconds on a reconnect, or one that resent seconds it had sent. The sound can: each
    join is placed in the other capture's sound, and only what is really missing is
    filled; resent seconds are cut off the segment."""
    import subprocess

    from aircheck import fingerprint
    from aircheck.recorder import plan_join, segment_length

    ref = tmp_path / "ref.ts"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "cellauto=s=80x60:rule=30:r=25,scale=320:240:flags=neighbor",
         "-f", "lavfi", "-i", "anoisesrc=color=pink:seed=5:r=48000,lowpass=3000",
         "-t", "130", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "mp2",
         "-f", "mpegts", str(ref)],
        check=True,
    )  # fmt: skip

    def cut(name, a, b):
        out = tmp_path / name
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(ref),
             "-vf", f"trim={a}:{b},setpts=PTS-STARTPTS",
             "-af", f"atrim={a}:{b},asetpts=PTS-STARTPTS",
             "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "mp2", "-f", "mpegts", str(out)],
            check=True,
        )  # fmt: skip
        return out

    def seg(t, path):
        return (T0 + t, path, segment_length(path))

    # the backup: whole, 2 s behind
    backup = [seg(2, cut("b0.ts", 0, 65)), seg(67, cut("b1.ts", 65, 130))]
    main = [
        seg(0, cut("m0.ts", 0, 30)),  # pauses at 30 ...
        seg(36, cut("m1.ts", 30, 60)),  # ... and carries on 6 s later: nothing lost
        seg(66, cut("m2.ts", 70, 95)),  # a reconnect lost 60-70, with no hole on the clock
        seg(91, cut("m3.ts", 90, 125)),  # a reconnect resent 90-95
    ]
    parts, why, left, joins = plan_join(
        main, backup, T0, T0 + 126, 2.0, lambda p: fingerprint.compute(p)
    )
    fills = [(x.path.name, x.inpoint, x.outpoint) for x in parts if x.path.name.startswith("b")]
    # 60-70 is lost: the end of the backup's first segment and the start of its second
    assert [f[0] for f in fills] == ["b0.ts", "b1.ts"], fills
    assert abs(fills[0][1] - 60) < 0.6 and abs(fills[0][2] - 65) < 0.6, fills
    assert fills[1][1] == 0 and abs(fills[1][2] - 5) < 0.6, fills
    m3 = next(x for x in parts if x.path.name == "m3.ts")
    assert m3.inpoint is not None and abs(m3.inpoint - 5) < 0.6, m3  # 90-95 cut off
    assert joins == 2 and why.startswith("gaps filled from the backup"), why


def _lion_and_shrek(conn, settings, end=90):
    """Mbreti Luan at T0 and Shrek at T0 + 3 h, both matched and scheduled by the rule."""
    with conn:
        conn.execute("UPDATE iptv_sources SET max_connections = 3")
    guide = [
        show("Mbreti Luan", T0, end, original="The Lion King", year=1994),
        show("Shrek", T0 + 3 * 3600, 90, original="Shrek", year=2001),
    ]
    epg.store(conn, settings, "cufo", guide, T0 - 7200)
    epg.match_films(conn, Matcher(conn, FakeTmdb()), T0 - 7200)
    assert len(epg.auto_schedule(conn, settings, now=T0 - 7200)) == 2


def _recs(conn):
    return {
        r["title"]: r
        for r in conn.execute(
            """SELECT r.*, p.title, p.start, p.end, t.title_en FROM recordings r
               JOIN epg_programmes p ON p.id = r.programme_id
               LEFT JOIN titles t ON t.id = r.title_id"""
        )
    }


def test_recording_follows_a_new_end(conn, settings):
    _lion_and_shrek(conn, settings)
    shrek = show("Shrek", T0 + 3 * 3600, 90, original="Shrek", year=2001)

    def lion(minutes):
        return show("Mbreti Luan", T0, minutes, original="The Lion King", year=1994)

    epg.store(conn, settings, "cufo", [lion(120), shrek], T0 - 3600)
    after = settings.record_pad_after_s
    assert _recs(conn)["Mbreti Luan"]["rec_end"] == T0 + 120 * 60 + after
    # On air: a later end counts, an earlier one doesn't cut it short.
    with conn:
        conn.execute("UPDATE recordings SET status = 'recording'")
    epg.store(conn, settings, "cufo", [lion(100), shrek], T0 + 600)
    assert _recs(conn)["Mbreti Luan"]["rec_end"] == T0 + 120 * 60 + after
    epg.store(conn, settings, "cufo", [lion(150), shrek], T0 + 700)
    assert _recs(conn)["Mbreti Luan"]["rec_end"] == T0 + 150 * 60 + after
    # Stopped by hand: it stays stopped.
    with conn:
        conn.execute("UPDATE recordings SET rec_end = ?", (T0 + 800,))
    epg.store(conn, settings, "cufo", [lion(170), shrek], T0 + 900)
    assert _recs(conn)["Mbreti Luan"]["rec_end"] == T0 + 800


def test_recording_follows_its_film_to_another_films_slot(conn, settings):
    """Tarzan takes Mbreti Luan's slot and Mbreti Luan airs later: nothing vanishes from
    the guide's start times, so the recording used to stay and save Tarzan as it."""
    _lion_and_shrek(conn, settings)
    epg.store(
        conn, settings, "cufo",
        [show("Tarzan", T0, 90, original="Tarzan", year=1999),
         show("Mbreti Luan", T0 + 5400, 90, original="The Lion King", year=1994),
         show("Shrek", T0 + 3 * 3600, 90, original="Shrek", year=2001)], T0 - 3600,
    )  # fmt: skip
    recs = _recs(conn)
    assert set(recs) == {"Mbreti Luan", "Shrek"}
    lion = recs["Mbreti Luan"]
    assert lion["start"] == T0 + 5400 and lion["title_en"] == "The Lion King"
    assert lion["rec_start"] == T0 + 5400 - settings.record_pad_before_s
    matches = dict(
        conn.execute(
            """SELECT p.title, t.title_en FROM epg_matches m JOIN titles t ON t.id = m.title_id
               JOIN epg_programmes p ON p.id = m.programme_id"""
        ).fetchall()
    )
    assert matches == {"Mbreti Luan": "The Lion King", "Shrek": "Shrek"}  # none for Tarzan yet


def test_replaced_slot_is_settled_by_what_is_on_now(conn, settings):
    _lion_and_shrek(conn, settings)
    epg.store(
        conn, settings, "cufo",
        [show("Shrek", T0, 90, original="Shrek", year=2001),
         show("Diçka e panjohur", T0 + 3 * 3600, 90)], T0 - 3600,
    )  # fmt: skip
    assert all(r["title_id"] is None for r in _recs(conn).values())
    epg.match_films(conn, Matcher(conn, FakeTmdb()), T0 - 3600)
    epg.settle_changed(conn, settings)
    recs = _recs(conn)
    assert recs["Shrek"]["title_en"] == "Shrek" and recs["Shrek"]["note"] is None
    # Nothing says what this is, so it may still be the film under another name: kept.
    unknown = recs["Diçka e panjohur"]
    assert unknown["status"] == "scheduled" and unknown["note"] == epg.SLOT_CHANGED


def test_replaced_by_an_unwanted_film_is_dropped_unless_asked_for(conn, settings):
    for by, left in (("rule", 0), ("user", 1)):
        with conn:
            conn.execute("DELETE FROM epg_programmes")
        lion = show("Mbreti Luan", T0, 90, original="The Lion King", year=1994)
        epg.store(conn, settings, "cufo", [lion], T0 - 7200)
        epg.match_films(conn, Matcher(conn, FakeTmdb()), T0 - 7200)
        pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
        epg.schedule(conn, settings, pid, decided_by=by, now=T0 - 7200)
        shrek = show("Shrek", T0, 90, original="Shrek", year=2001, genres=["film"])
        epg.store(conn, settings, "cufo", [shrek], T0 - 3600)
        assert _recs(conn)["Shrek"]["title_id"] is None
        epg.match_films(conn, Matcher(conn, FakeTmdb()), T0 - 3600)
        with conn:
            conn.execute("UPDATE titles SET animated = 0 WHERE title_en = 'Shrek'")
        epg.settle_changed(conn, settings)
        recs = _recs(conn)
        assert len(recs) == left
        if left:
            assert recs["Shrek"]["title_en"] == "Shrek" and recs["Shrek"]["note"] is None


def test_tmdb_outage_is_not_no_such_film(conn, settings):
    class Down(FakeTmdb):
        def search_movie(self, *a, **k):
            self.searches.append(a)
            raise TimeoutError("down")

    epg.store(
        conn, settings, "cufo",
        [show("Mbreti Luan", T0 + d * 86400, 90, original="The Lion King", year=1994)
         for d in (0, 1)], T0,
    )  # fmt: skip
    down = Down()
    assert epg.match_films(conn, Matcher(conn, down), T0 - 60) == 0
    asked = len(down.searches)
    assert conn.execute("SELECT count(*) FROM epg_matches").fetchone()[0] == 0
    assert 0 < asked <= 4  # the second airing doesn't ask again in the same pass
    assert epg.match_films(conn, Matcher(conn, FakeTmdb()), T0 - 60) == 1
    assert conn.execute("SELECT count(title_id) FROM epg_matches").fetchone()[0] == 2


def test_no_such_film_is_asked_again_after_a_week(conn, settings):
    """Even when it airs every day: an answer passed on doesn't count as a new one."""
    tmdb = FakeTmdb()
    asked = []
    for day in range(16):
        now = T0 + day * 86400
        epg.store(conn, settings, "cufo", [show("Film i Panjohur", now + 3600, 90)], now)
        asked.append(epg.match_films(conn, Matcher(conn, tmdb), now))
    assert [d for d, n in enumerate(asked) if n] == [0, 7, 14]


def test_guide_outage_is_retried_soon_and_reported_once(conn, settings, monkeypatch):
    from aircheck import services, streams, telegram

    sent, ok = [], {"cufo": 5, "bang-bang": -1}
    monkeypatch.setattr(telegram, "send", lambda s, text, **k: sent.append(text) or True)
    monkeypatch.setattr(streams, "sync_streams", lambda conn: None)
    monkeypatch.setattr(epg, "refresh", lambda *a, **k: ok)
    handler = services.job_handlers(settings)(conn)["epg"]

    def run():
        row = conn.execute(
            "SELECT id, payload FROM jobs WHERE type = 'epg' AND status = 'queued'"
        ).fetchone()
        payload = json.loads(row["payload"]) if row else {"repeat": True}
        if row:
            jobs.finish(conn, row["id"])
        handler(payload)
        return round(
            conn.execute(
                "SELECT run_after - unixepoch() FROM jobs WHERE type = 'epg' AND status = 'queued'"
            ).fetchone()[0], -1
        )  # fmt: skip

    assert [run() for _ in range(5)] == [1800, 3600, 7200, 14400, 21600]
    assert len(sent) == 1 and "bang-bang" in sent[0]
    ok["bang-bang"] = 3
    assert run() == settings.epg_refresh_h * 3600
    ok["bang-bang"] = -1
    assert run() == 1800  # a new outage starts over


def test_repeating_job_cannot_be_cancelled(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        jid = jobs.enqueue(conn, "epg", {"repeat": True}, delay_s=3600)
        once = jobs.enqueue(conn, "epg", {"repeat": False}, delay_s=3600)
        for j in (jid, once):
            client.post(f"/jobs/{j}/cancel", follow_redirects=False)
        got = dict(conn.execute("SELECT id, status FROM jobs").fetchall())
        assert got[jid] == "queued" and got[once] == "cancelled"
        conn.close()


# ---- a feed that breaks up ----------------------------------------------------------------


def sound(path, expr, seconds=62):
    import subprocess

    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=gray:s=64x36:r=25",
         "-f", "lavfi", "-i", f"aevalsrc='{expr}':s=48000", "-t", str(seconds),
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-f", "mpegts", str(path)],
        check=True,
    )  # fmt: skip
    return path


TONE = "0.3*sin(2*PI*440*t)"


def test_choppy_minutes_hears_a_feed_that_breaks_up(tmp_path):
    from aircheck import media

    # a scrap of sound every nine frames, from the second minute on
    late = sound(tmp_path / "late.ts", f"{TONE}*if(lt(t,60),1,lt(mod(t,0.36),0.05))", 180)
    minutes, length = media.choppy_minutes(late)
    assert minutes == [1, 2] and length == pytest.approx(3, abs=0.05)
    health = media.health_check(late, media.probe(late))
    assert health.status == "bad" and "break up for 2 of 3 min (from 0:01:00)" in health.reasons[0]
    # steady sound, silence, and uneven speech-like pauses are all fine
    for name, expr in [
        ("tone", TONE),
        ("silent", "0"),
        ("words", f"{TONE}*gt(sin(5*t)+sin(8.3*t)+sin(12.7*t),0)"),
    ]:
        assert media.choppy_minutes(sound(tmp_path / f"{name}.ts", expr))[0] == [], name


def test_capture_leaves_a_feed_that_breaks_up(settings, monkeypatch):
    from aircheck import recorder, streams

    broken = {"http://p/1.ts"}
    playing = []

    class Proc:
        def __init__(self, cmd, **kw):
            playing.append(cmd[cmd.index("-i") + 1])

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(recorder, "subprocess", fake_subprocess(Proc))
    monkeypatch.setattr(streams, "resolve", lambda url, client=None: url)
    monkeypatch.setattr(recorder, "blank", lambda p, seconds=8: False)
    monkeypatch.setattr(
        recorder.media, "choppy_minutes", lambda p: ([0], 1) if p.read_text() in broken else ([], 1)
    )
    streams = [
        {"id": i, "source_id": 1, "name": n, "provider": "p", "stream_url": f"http://p/{i}.ts"}
        for i, n in ((1, "AL: CUFO"), (2, "GOLD: CUFO"))
    ]
    cap = recorder.Capture(settings, "cufo", lambda: streams, lambda sid, me: True)

    def run(start, minutes):
        for m in range(minutes):
            now = start + 60 * m
            cap.poll(now)
            if cap.proc is not None:
                (cap.dir / f"{now}.ts").write_text(playing[-1])
        return start + 60 * minutes

    t = run(T0, 3)
    assert playing == ["http://p/1.ts"]  # one broken minute may pass
    t = run(t, 3)
    assert playing == ["http://p/1.ts", "http://p/2.ts"]
    t = run(t, 20)
    assert len(playing) == 2 and cap.error == ""  # the other feed is fine: stay
    broken.add("http://p/2.ts")
    t = run(t, 5)
    assert playing[2:] == ["http://p/1.ts"]  # tried long ago, so worth another go
    t = run(t, 7)
    assert len(playing) <= 4 and cap.proc is not None  # both broken: no hopping every minute
    assert recorder.CHOPPY in cap.error
    n = len(playing)
    run(t, 12)
    assert n < len(playing) <= n + 3
