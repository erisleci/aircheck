import atexit
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from aircheck import db, epg, fingerprint, series, shows, storage
from aircheck.ingest import Hints, Ingester, IngestError
from aircheck.matcher import Matcher
from aircheck.tmdb import TmdbEpisode, TmdbMovie, TmdbShow
from tests.test_guide import T0, show
from tests.test_ingest import SQ, FakeDetector
from tests.test_shows import FakeTmdb as ShowsTmdb
from tests.test_shows import guide

TV = [
    TmdbShow(1, "Inspector Gadget", "Inspector Gadget", 1983, [16]),
    TmdbShow(46345, "Tokyo Mew Mew", "東京ミュウミュウ", 2002, [16]),
]
SEASONS = {
    1: {1: ["Winter Olympics", "Gadget in Winterland", "Haunted Castle"], 0: ["Christmas"]},
    46345: {1: [f"Episode {i}" for i in range(1, 11)]},
}
MOVIES = [TmdbMovie(8587, "The Lion King", "The Lion King", 1994, [16])]


class FakeTmdb(ShowsTmdb):
    def __init__(self):
        super().__init__(TV, MOVIES)
        self.season_calls = []

    def tv_details(self, tv_id):
        s = next(x for x in self.tv if x.tmdb_id == tv_id)
        return TmdbShow(
            s.tmdb_id, s.name, s.original_name, s.year, s.genre_ids,
            name_sq="Inspektori Gaxhet" if tv_id == 1 else None,
            seasons=sorted(SEASONS[tv_id]),
        )  # fmt: skip

    def tv_season(self, tv_id, season, language="en-US"):
        self.season_calls.append((tv_id, season, language))
        names = SEASONS[tv_id][season]
        return [
            TmdbEpisode(
                tmdb_id=tv_id * 1000 + season * 100 + i,
                season=season,
                episode=i,
                name=(f"Episodi {i}" if language.startswith("sq") else n),
                air_date=f"{1983 + season}-09-{i:02d}",
            )
            for i, n in enumerate(names, 1)
        ]


@pytest.fixture
def conn(settings):
    storage.ensure_layout(settings)
    c = db.connect(settings.db_path)
    db.migrate(c)
    with c:
        c.execute("INSERT INTO iptv_sources (name, m3u_url, max_connections) VALUES ('p', 'x', 1)")
    yield c
    c.close()


def gadget(start, minutes=21):
    return show("Inspektori Gaxhet", start, minutes, "Inspector Gadget", 1983)


def setup_guide(conn, settings, tmdb):
    guide(conn, settings, [gadget(T0), gadget(T0 + 1800), gadget(T0 + 3600),
                           gadget(T0 + 86400), gadget(T0 + 88200), gadget(T0 + 90000)],
          channel="bang-bang", tmdb=tmdb)  # fmt: skip
    mew = [
        show("S0E7 - Vajzat Mjau", start, 25, "S0E7 - Tokyo Mew Mew", 2002)
        for start in (T0 + 7200, T0 + 30000)
    ]
    guide(conn, settings, mew, channel="tring-kids", tmdb=tmdb)
    shows.track(conn, settings, tmdb, now=T0 - 3600, send=lambda text: True)


def scheduled(conn):
    return [
        (r["title"], r["start"], r["status"], r["note"])
        for r in conn.execute(
            """SELECT p.title, p.start, r.status, r.note FROM recordings r
               JOIN epg_programmes p ON p.id = r.programme_id ORDER BY p.start"""
        )
    ]


def test_numbered():
    assert series.numbered("S2E7 - Heroinat e Dritës") == series.EpisodeRef(2, [7])
    assert series.numbered("S1E3-E4 - Peppa") == series.EpisodeRef(1, [3, 4])
    assert series.numbered("Derrkucja Pepa") is None
    assert series.parse_tv_ref("https://www.themoviedb.org/tv/1234-inspector-gadget") == 1234
    assert series.parse_tv_ref("tv/99") == 99 and series.parse_tv_ref("abc") is None


def test_follow_reads_episodes_and_schedules_every_airing(conn, settings):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    # Nothing is recorded for a show you don't follow.
    assert epg.auto_schedule_episodes(conn, settings, now=T0 - 3600) == []

    sid = series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    show_row = conn.execute("SELECT * FROM titles WHERE id = ?", (sid,)).fetchone()
    assert show_row["kind"] == "show" and show_row["title_sq"] == "Inspektori Gaxhet"
    eps = series.episodes(conn, sid)
    # Specials last; TMDB's "Episodi 1" stand-in isn't taken as an Albanian name.
    assert [(e["season"], e["episode"], e["title_en"]) for e in eps][:1] == [
        (1, 1, "Winter Olympics")
    ]
    assert eps[-1]["season"] == 0 and all(e["title_sq"] is None for e in eps)
    assert series.progress(conn, sid) == (0, 3)
    # Following twice is harmless.
    assert series.follow(conn, tmdb, title="Inspector Gadget", now=T0) == sid

    made = epg.auto_schedule_episodes(conn, settings, now=T0 - 3600)
    got = scheduled(conn)
    # Every unnumbered airing: the guide can't tell a repeat, the audio will.
    starts = [T0, T0 + 1800, T0 + 3600, T0 + 86400, T0 + 88200, T0 + 90000]
    assert [s for _, s, _, _ in got] == starts
    assert len(made) == 6
    r = conn.execute("SELECT * FROM recordings ORDER BY id").fetchone()
    assert (r["rec_start"], r["rec_end"]) == (T0 - 120, T0 + 21 * 60 + 300)
    # Running it again adds nothing; a refresh doesn't skip them as "a series".
    assert epg.auto_schedule_episodes(conn, settings, now=T0 - 3600) == []
    assert epg.skip_series(conn) == 0

    series.unfollow(conn, sid)
    assert {s for _, _, s, _ in scheduled(conn)} == {"skipped"}


def test_a_daily_cap_keeps_the_days_first_airings(conn, settings):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    sid = series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    with conn:
        conn.execute("UPDATE series_follow SET max_per_day = 2 WHERE title_id = ?", (sid,))
    epg.auto_schedule_episodes(conn, settings, now=T0 - 3600)
    assert [s for _, s, _, _ in scheduled(conn)] == [T0, T0 + 1800, T0 + 86400, T0 + 88200]
    # 0: numbered airings only.
    series.unfollow(conn, sid)
    with conn:
        conn.execute("DELETE FROM recordings")
    sid = series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    with conn:
        conn.execute("UPDATE series_follow SET max_per_day = 0 WHERE title_id = ?", (sid,))
    assert epg.auto_schedule_episodes(conn, settings, now=T0 - 3600) == []
    assert series.cap_text(series.daily_cap(0, settings)) == "numbered airings only"
    assert series.cap_text(series.daily_cap(None, settings)) == "every airing"


def test_repeats_are_deleted_after_a_few_days(settings):
    import os

    from aircheck import services

    folder = settings.media_root / "trash" / "repeats"
    folder.mkdir(parents=True)
    old, new = folder / "old.mkv", folder / "new.mkv"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    kept = settings.media_root / "trash" / "film.mkv"  # other trash isn't touched
    kept.write_bytes(b"x")
    t = 1_800_000_000
    for f, age_d in ((old, 4), (new, 1), (kept, 40)):
        os.utime(f, (t - age_d * 86400, t - age_d * 86400))
    assert services.clean_repeats(settings, now=t) == 1
    assert not old.exists() and new.exists() and kept.exists()


def test_numbered_airing_once_and_not_when_owned(conn, settings):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    sid = series.follow(conn, tmdb, title="Vajzat Mjau", now=T0)
    epg.auto_schedule_episodes(conn, settings, now=T0 - 3600)
    got = scheduled(conn)
    # S0E7: the show has one season, so it is S01E07; its second airing is skipped.
    assert [(t, s) for t, s, _, _ in got] == [("S0E7 - Vajzat Mjau", T0 + 7200)]
    ep = series.find_episodes(conn, sid, series.numbered("S0E7 - x"))
    assert [(e["season"], e["episode"]) for e in ep] == [(1, 7)]


def test_a_film_takes_the_place_of_an_episode(conn, settings):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    epg.auto_schedule_episodes(conn, settings, now=T0 - 3600)
    epg.store(conn, settings, "cufo",
              [show("Mbreti Luan", T0 + 600, 90, original="The Lion King", year=1994)],
              T0 - 3600)  # fmt: skip
    epg.match_films(conn, Matcher(conn, tmdb), T0 - 7200)
    assert len(epg.auto_schedule(conn, settings, now=T0 - 3600)) == 1
    by_start = {s: (st, note) for _, s, st, note in scheduled(conn)}
    assert by_start[T0] == ("skipped", "gave way to the film Mbreti Luan")
    assert by_start[T0 + 600][0] == "scheduled"
    # The episodes don't take it back.
    epg.auto_schedule_episodes(conn, settings, now=T0 - 3600)
    assert scheduled(conn)[0][2] == "skipped"


# ---- ingest ----------------------------------------------------------------------


_EPISODE_CACHE_TMP = tempfile.TemporaryDirectory(prefix="aircheck-test-series-")
atexit.register(_EPISODE_CACHE_TMP.cleanup)
_EPISODE_CACHE: dict[tuple[int, float, float], Path] = {}


def make_episode(path: Path, seed: int, seconds=60, pad_s=0.0) -> Path:
    """A clip whose audio is noise from `seed` (the "episode"), after pad_s of other
    noise (the end of the last programme)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (seed, seconds, pad_s)
    cached = _EPISODE_CACHE.get(key)
    if cached is None:
        cached = Path(_EPISODE_CACHE_TMP.name) / f"ep_{len(_EPISODE_CACHE)}.ts"
        audio = f"anoisesrc=seed={seed}:color=pink:d={seconds}:r=22050"
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if pad_s:
            cmd += ["-f", "lavfi", "-i", f"anoisesrc=seed=999:color=pink:d={pad_s}:r=22050"]
        cmd += [
            "-f",
            "lavfi",
            "-i",
            audio,
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=160x120:d={seconds + pad_s}",
        ]
        if pad_s:
            cmd += [
                "-filter_complex",
                "[0:a][1:a]concat=n=2:v=0:a=1[a]",
                "-map",
                "[a]",
                "-map",
                "2:v",
            ]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-g", "5", "-c:a", "aac", str(cached)]
        subprocess.run(cmd, check=True)
        _EPISODE_CACHE[key] = cached
    shutil.copy2(cached, path)
    return path


@pytest.fixture
def ing(conn, settings):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    return Ingester(settings, conn, Matcher(conn, tmdb), FakeDetector(SQ), health_gap_s=1.0)


def hints(tv_id=1, title="Inspektori Gaxhet", start=T0, pad_s=0.0, **kw):
    return Hints(
        title_sq=title, show_tmdb_id=tv_id, source_kind="iptv",
        source_ref=f"bang-bang:{start}", slot_start_s=pad_s, slot_duration_s=60, **kw,
    )  # fmt: skip


def test_numbered_episode_is_filed_under_the_show(ing, settings, conn):
    src = make_episode(settings.scratch_root / "rec" / "a.ts", seed=7)
    r = ing.ingest(src, hints(46345, "S0E7 - Vajzat Mjau", season=0, episodes=[7]))
    assert r.status == "filed", r.notes
    show_dir = settings.media_root / "shows" / "Tokyo Mew Mew (2002) [tmdbid-46345]"
    assert r.path == show_dir / "Season 01" / "Tokyo Mew Mew S01E07.mkv"
    assert (show_dir / "tvshow.nfo").exists()
    nfo = r.path.with_suffix(".nfo").read_text()
    assert "<season>1</season>" in nfo and "<episode>7</episode>" in nfo
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (r.copy_id,)).fetchone()
    # A TV recording keeps its padding until it's trimmed, like a film.
    assert c["needs_trim"] == 1 and c["needs_episode"] == 0
    ep = conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
    assert (ep["kind"], ep["season"], ep["episode"]) == ("episode", 1, 7)
    assert conn.execute("SELECT count(*) FROM fingerprints").fetchone()[0] == 1
    # The film pages and tools leave episodes alone.
    assert ing.rewrite_nfos() == 0
    with pytest.raises(IngestError):
        ing.relabel(r.copy_id, "Jess")


def test_unnumbered_waits_then_repeats_go_to_trash(ing, settings, conn):
    rec = settings.scratch_root / "rec"
    first = ing.ingest(make_episode(rec / "1.ts", seed=2), hints())
    assert first.status == "unsorted", first.notes
    assert first.path.parent == settings.media_root / "unsorted" / "shows" / (
        "Inspector Gadget (1983) [tmdbid-1]"
    )
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (first.copy_id,)).fetchone()
    assert c["needs_episode"] == 1

    # The same episode again, with a different lead-in: a repeat, not kept.
    again = ing.ingest(make_episode(rec / "2.ts", seed=2, pad_s=7.3),
                       hints(start=T0 + 1800, pad_s=7.3))  # fmt: skip
    assert again.status == "duplicate" and "repeat of a recording we have" in again.notes
    assert again.path.parent == settings.media_root / "trash" / "repeats"
    note = conn.execute(
        """SELECT r.note FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           WHERE p.start = ?""",
        (T0 + 1800,),
    ).fetchone()
    assert note is None or "repeat" in (note[0] or "")
    # ... but kept as another airing of the copy it repeats (docs/DESIGN.md "Checks").
    backups = conn.execute("SELECT copy_id, path FROM copy_backups").fetchall()
    assert [tuple(b) for b in backups] == [(first.copy_id, str(again.path))]
    # Another episode is new.
    other = ing.ingest(make_episode(rec / "3.ts", seed=3), hints(start=T0 + 3600))
    assert other.status == "unsorted"

    # Naming it moves it into the show.
    ep2 = conn.execute(
        "SELECT id FROM titles WHERE kind = 'episode' AND season = 1 AND episode = 2"
        " AND parent_id = ?",
        (first.title_id,),
    ).fetchone()[0]
    dest = ing.identify(first.copy_id, [ep2])
    assert dest.name == "Inspector Gadget S01E02.mkv" and dest.exists()
    assert not first.path.exists()
    assert series.owned(conn, ep2)
    fp = conn.execute("SELECT episodes FROM fingerprints WHERE copy_id = ?", (first.copy_id,))
    assert json.loads(fp.fetchone()[0]) == [ep2]

    # A later airing of it is a repeat of S01E02.
    third = ing.ingest(
        make_episode(rec / "4.ts", seed=2, pad_s=3), hints(start=T0 + 86400, pad_s=3)
    )
    assert third.status == "duplicate" and "repeat of S01E02" in third.notes

    # "Already have it" keeps the fingerprint, so the next airing is caught too.
    moved = ing.discard_episode(other.copy_id, have_it=True)
    assert moved.parent == settings.media_root / "trash"
    fourth = ing.ingest(make_episode(rec / "5.ts", seed=3), hints(start=T0 + 88200))
    assert fourth.status == "duplicate"


def test_known_audio_files_itself_when_the_copy_is_gone(ing, settings, conn):
    rec = settings.scratch_root / "rec"
    first = ing.ingest(make_episode(rec / "1.ts", seed=4), hints())
    ep1 = conn.execute(
        "SELECT id FROM titles WHERE kind = 'episode' AND season = 1 AND episode = 1"
    ).fetchone()[0]
    dest = ing.identify(first.copy_id, [ep1])
    dest.unlink()  # deleted by hand
    again = ing.ingest(make_episode(rec / "2.ts", seed=4, pad_s=5), hints(pad_s=5))
    assert again.status == "filed" and "identified by its audio" in again.notes
    assert again.path.name == "Inspector Gadget S01E01.mkv"


def test_identify_checks_the_episodes(ing, settings, conn):
    first = ing.ingest(make_episode(settings.scratch_root / "1.ts", seed=5), hints())
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM titles WHERE kind = 'episode' AND parent_id = ? AND season = 1"
            " ORDER BY episode",
            (first.title_id,),
        )
    ]
    with pytest.raises(IngestError):
        ing.identify(first.copy_id, [ids[0], ids[2]])  # not one after the other
    dest = ing.identify(first.copy_id, [ids[1], ids[0]])
    assert dest.name == "Inspector Gadget S01E01-E02.mkv"
    assert dest.with_suffix(".nfo").read_text().count("<episodedetails>") == 2


def test_fingerprint_compare(tmp_path):
    a = fingerprint.compute(make_episode(tmp_path / "a.mkv", seed=1))
    b = fingerprint.compute(make_episode(tmp_path / "b.mkv", seed=2))
    shifted = fingerprint.compute(make_episode(tmp_path / "c.mkv", seed=1, pad_s=4.1), 4.1)
    assert fingerprint.compare(shifted, {1: a})[0] > 0.9
    assert fingerprint.compare(b, {1: a})[0] == 0
    assert fingerprint.from_blob(fingerprint.to_blob(a)) == a


def test_shows_and_episodes_pages(settings):
    import time

    from fastapi.testclient import TestClient

    from aircheck.app import create_app

    now = int(time.time())
    tmdb = FakeTmdb()
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.tmdb = tmdb
        conn = db.connect(settings.db_path)
        with conn:
            conn.execute(
                "INSERT INTO iptv_sources (name, m3u_url, max_connections) VALUES ('p', 'x', 1)"
            )
        guide(conn, settings, [gadget(now + 600), gadget(now + 2400)], channel="bang-bang",
              tmdb=tmdb)  # fmt: skip
        shows.track(conn, settings, tmdb, now=now, send=lambda text: True)
        r = client.get("/shows")
        assert r.status_code == 200 and "Inspektori Gaxhet" in r.text
        key = conn.execute("SELECT key FROM shows").fetchone()[0]
        r = client.post("/shows/follow", data={"key": key})
        assert "Following Inspektori Gaxhet: 3 episodes on TMDB, 0 owned, 2 airings" in r.text
        sid = conn.execute("SELECT title_id FROM series_follow").fetchone()[0]
        assert "Winter Olympics" in client.get(f"/shows/{sid}").text
        assert "every airing" in client.get("/shows").text
        r = client.post(f"/shows/{sid}/per-day", data={"per_day": "3"})
        assert "Unnumbered airings: up to 3 a day." in r.text
        r = client.post(f"/shows/{sid}/per-day", data={"per_day": ""})
        assert "Unnumbered airings: every airing." in r.text
        assert conn.execute("SELECT max_per_day FROM series_follow").fetchone()[0] is None
        assert "Following" in client.get("/guide?all=1").text

        ing = Ingester(settings, conn, Matcher(conn, tmdb), None, health_gap_s=1.0)
        res = ing.ingest(make_episode(settings.scratch_root / "1.ts", seed=8), hints())
        assert res.status == "unsorted"
        r = client.get("/episodes")
        assert f"/episodes/{res.copy_id}" in r.text
        page = client.get(f"/episodes/{res.copy_id}")
        assert page.status_code == 200 and "Gadget in Winterland" in page.text
        ep2 = conn.execute(
            "SELECT id FROM titles WHERE kind = 'episode' AND season = 1 AND episode = 2"
        ).fetchone()[0]
        r = client.post(f"/episodes/{res.copy_id}", data={"episode": [str(ep2)]})
        assert "Filed as Inspector Gadget S01E02" in r.text
        assert "S01E02.mkv" in client.get(f"/shows/{sid}?have=yes").text
        # It waits on the Trim page too, by its episode.
        r = client.get("/trim")
        assert f"/trim/{res.copy_id}" in r.text and "Inspector Gadget S01E02" in r.text
        page = client.get(f"/trim/{res.copy_id}")
        assert page.status_code == 200 and "first frame of the episode" in page.text
        # Films only on the catalog.
        assert "Inspector Gadget" not in client.get("/").text

        r = client.post(f"/shows/{sid}/unfollow")
        assert "No longer following" in r.text
        conn.close()


def test_airing_history(conn, settings):
    from aircheck import aired

    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    epg.store(conn, settings, "cufo",
              [show("Mbreti Luan", T0 - 86400, 90, original="The Lion King", year=1994),
               show("Mbreti Luan", T0 + 50000, 90, original="The Lion King", year=1994),
               show("Film i ri", T0 - 3600, 90, original="New Film", year=2020)],
              T0 - 90000)  # fmt: skip
    epg.match_films(conn, Matcher(conn, tmdb), T0 - 90000)
    series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    # Two hours in: two Gadget slots and yesterday's Lion King have aired.
    got = {a.name: a for a in aired.history(conn, settings.year_cutoff, now=T0 + 2400)}
    assert "Film i ri" not in got  # from 2020
    lion = got["Mbreti Luan"]
    assert (lion.kind, lion.count, lion.last, lion.next) == ("film", 1, T0 - 86400, T0 + 50000)
    gadget_ = got["Inspektori Gaxhet"]
    assert (gadget_.kind, gadget_.count, gadget_.first, gadget_.last) == ("show", 2, T0, T0 + 1800)
    assert gadget_.next == T0 + 3600 and gadget_.state == "following"
    assert gadget_.channels == ["bang-bang"]
    # Tokyo Mew Mew hasn't aired yet: listed last.
    assert list(got)[-1] == "Vajzat Mjau" and got["Vajzat Mjau"].last is None
    assert aired.since(conn) == T0 - 86400


def test_a_repeat_is_named_only_after_the_recordings_it_mostly_matches(ing, settings, conn):
    """Every episode shares the theme song with every other: a rerun of S01E01 that
    also shares 22 s of theme with S01E02 is S01E01, not "S01E01, S01E02"."""
    import random

    from aircheck import fingerprint

    ing.ingest(make_episode(settings.scratch_root / "rec" / "1.ts", seed=9), hints())
    with conn:  # only the two fingerprints below
        conn.execute("DELETE FROM fingerprints")
    rnd = random.Random(1)
    new = [rnd.getrandbits(32) for _ in range(960)]  # ~2 min
    theme = int(22 * fingerprint.ITEMS_PER_S)
    other = new[:theme] + [rnd.getrandbits(32) for _ in range(960 - theme)]
    eps = {
        n: conn.execute(
            "SELECT id, parent_id FROM titles WHERE kind = 'episode' AND season = 1"
            " AND episode = ?",
            (n,),
        ).fetchone()
        for n in (1, 2)
    }
    show = eps[1]["parent_id"]
    with conn:
        for n, fp in ((1, new), (2, other)):
            conn.execute(
                "INSERT INTO fingerprints (show_id, copy_id, episodes, fp, duration_s)"
                " VALUES (?, NULL, ?, ?, 120)",
                (show, json.dumps([eps[n]["id"]]), fingerprint.to_blob(fp)),
            )
    what, found = ing._repeat(show, new)
    assert [e["id"] for e in found] == [eps[1]["id"]], (what, [e["episode"] for e in found])


def test_show_with_a_missing_file_is_not_complete(conn, settings, tmp_path):
    tmdb = FakeTmdb()
    setup_guide(conn, settings, tmdb)
    sid = series.follow(conn, tmdb, title="Inspektori Gaxhet", now=T0)
    eps = [e["id"] for e in series.episodes(conn, sid) if e["season"] > 0]
    files = [tmp_path / f"{i}.mkv" for i in eps]
    with conn:
        for eid, f in zip(eps, files, strict=True):
            f.touch()
            cid = conn.execute(
                """INSERT INTO copies (title_id, path, source_kind, health)
                   VALUES (?, ?, 'iptv', 'ok')""",
                (eid, str(f)),
            ).lastrowid
            conn.execute("INSERT INTO copy_episodes (copy_id, title_id) VALUES (?, ?)", (cid, eid))
    files[0].unlink()  # a disk that dropped out, or a file removed by hand
    assert series.progress(conn, sid) == (3, 3)
    assert series.finish_complete(conn, settings, send=lambda text: True) == []
    files[0].touch()
    with conn:  # the episode list was never read to the end
        conn.execute("UPDATE series_follow SET synced_at = NULL")
    assert series.finish_complete(conn, settings, send=lambda text: True) == []
    with conn:
        conn.execute("UPDATE series_follow SET synced_at = ?", (T0,))
    assert series.finish_complete(conn, settings, send=lambda text: True) == ["Inspektori Gaxhet"]
