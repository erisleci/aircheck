import pytest

from aircheck import db, epg, kinds, shows
from aircheck.normalize import normalize
from aircheck.tmdb import TmdbMovie, TmdbShow
from tests.test_guide import T0, show


def _hits(items, query, year, names):
    words = set(normalize(query).split())
    return [
        x
        for x in items
        if (not year or x.year == year)
        and any(words <= set(normalize(n).split()) for n in names(x) if n)
    ]


class FakeTmdb:
    def __init__(self, tv=(), movies=()):
        self.tv, self.movies = list(tv), list(movies)
        self.searches = []

    def search_tv(self, query, year=None):
        self.searches.append(("tv", query, year))
        return _hits(self.tv, query, year, lambda s: [s.name, s.original_name])

    def search_movie(self, query, language="en-US", year=None):
        self.searches.append(("movie", query, year))
        return _hits(self.movies, query, year, lambda m: [m.title, m.original_title])

    def movie_details(self, tmdb_id):
        return next(m for m in self.movies if m.tmdb_id == tmdb_id)


TV = [
    TmdbShow(46345, "Tokyo Mew Mew", "東京ミュウミュウ", 2002, [16]),
    TmdbShow(63090, "Transformers: Robots In Disguise", "", 2015, [16]),
    TmdbShow(1, "Bluey", "Bluey", 2018, [16]),
    TmdbShow(2, "Anne of Green Gables", "", 1979, [18]),
    TmdbShow(3, "Unicorn Academy", "", 2023, [16]),
    TmdbShow(4, "Peppa Pig", "", 2004, [16]),
    TmdbShow(7, "Astro Boy", "", 1963, [16]),
    TmdbShow(8, "Lost Cities with Albert Lin", "", 2016, [99]),
    TmdbShow(11, "Mission: Impossible", "", 1966, [10759]),
    TmdbShow(12, "Blaze and the Monster Machines", "", 2014, [16]),
]
MOVIES = [
    TmdbMovie(13685, "Merry Madagascar", "Merry Madagascar", 2009, [16], runtime=22),
    TmdbMovie(8960, "Astro Boy", "Astro Boy", 2009, [16], runtime=94),
    TmdbMovie(9, "Masha i Medved 3", "", 2019, [16]),
    TmdbMovie(10, "Albert", "Albert", 2016, [16], runtime=44),
    TmdbMovie(13, "Mission: Impossible III", "", 2006, [28]),
    TmdbMovie(14, "Blaze and the Monster Machines", "", 2014, [16]),
    TmdbMovie(8587, "The Lion King", "The Lion King", 1994, [16]),
    TmdbMovie(5, "Peppa Pig: The Golden Boots", "", 2015, [16]),
    TmdbMovie(6, "Unicorn Academy", "", 2010, [27]),  # an unrelated film of the same name
]


@pytest.fixture
def conn(settings):
    c = db.connect(settings.db_path)
    db.migrate(c)
    yield c
    c.close()


def guide(conn, settings, items, channel="tring-kids", tmdb=None):
    """Store guide slots, then decide film or series as epg.refresh() does."""
    if items:
        epg.store(conn, settings, channel, items, T0)
    kinds.refresh(conn, tmdb, T0)
    epg.skip_series(conn)


def kind_of(conn, title):
    return conn.execute("SELECT kind FROM epg_programmes WHERE title = ?", (title,)).fetchone()[0]


def test_clean():
    assert shows.clean("S1E10 - Robotët Transformues") == "Robotët Transformues"
    assert shows.clean("S0E10 - Tokyo Mew Mew") == "Tokyo Mew Mew"
    assert shows.clean("Zana e vogel e debores-0113") == "Zana e vogel e debores"
    assert shows.clean("Transformers: Robots in Disguise I.") == "Transformers: Robots in Disguise"


def test_film_or_series_from_tmdb(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    guide(
        conn,
        settings,
        [
            # A short film in a short slot.
            show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009),
            # A long block of a series.
            show("Akademia njëbrirëshe", T0 + 3600, 69, "Unicorn Academy", 2023),
            # The film's name is longer: the series fits better.
            show("Derrkucja Pepa", T0 + 9000, 15, "Peppa Pig", 2004),
            show("Mbreti Luan", T0 + 12000, 90, "The Lion King", 1994),
            # Not on TMDB: the slot length decides, as before.
            show("Plastelina Magjike", T0 + 20000, 30, "Plastelina magjike", None),
            show("Film i panjohur", T0 + 30000, 90, "Film i panjohur", 2001),
            show("S1E2 - Vajzat Mjau", T0 + 40000, 25, "S1E2 - Tokyo Mew Mew", 2002),
            # The guide's year is the film's, but a 94-minute film can't fit 25 minutes.
            show("Djali Astro", T0 + 50000, 25, "Astro Boy", 2009),
            # A sequel from another year is no match.
            show("Masha dhe Ariu", T0 + 60000, 23, "Masha i Medved", 2007),
            # "Albert" is the film, not a show that merely has the word in its name.
            show("Albert", T0 + 70000, 45, "Albert", 2016),
            # Only ever in a long slot: the film, though the series has the exact name.
            show("Mission Impossible", T0 + 80000, 125, "Mission Impossible", 2006),
            # TMDB has both under the same name; the series also has short slots.
            show("Blaze", T0 + 90000, 72, "Blaze and the Monster Machines", 2014),
            show("Blaze", T0 + 100000, 24, "Blaze and the Monster Machines", 2014),
        ],
        tmdb=tmdb,
    )
    assert kind_of(conn, "Merry Madagascar") == "movie"
    assert kind_of(conn, "Akademia njëbrirëshe") == "episode"
    assert kind_of(conn, "Derrkucja Pepa") == "episode"
    assert kind_of(conn, "Mbreti Luan") == "movie"
    assert kind_of(conn, "Plastelina Magjike") == "episode"
    assert kind_of(conn, "Film i panjohur") == "movie"
    assert kind_of(conn, "S1E2 - Vajzat Mjau") == "episode"
    assert kind_of(conn, "Djali Astro") == "episode"
    assert kind_of(conn, "Masha dhe Ariu") == "episode"
    assert kind_of(conn, "Albert") == "movie"
    assert kind_of(conn, "Mission Impossible") == "movie"
    assert {
        r[0] for r in conn.execute("SELECT kind FROM epg_programmes WHERE title = 'Blaze'")
    } == {"episode"}
    # An episode is never looked up as a film.
    assert not [s for s in tmdb.searches if s[0] == "movie" and s[1] == "Tokyo Mew Mew"]

    # The next refresh keeps the decision without asking TMDB again.
    n = len(tmdb.searches)
    guide(conn, settings, [show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009)], tmdb=tmdb)
    assert kind_of(conn, "Merry Madagascar") == "movie"
    assert len(tmdb.searches) == n


def test_serial_category_falls_back_to_tmdb_movie(conn, settings):
    movies = MOVIES + [
        TmdbMovie(50932, "O' Christmas Tree", "O' Christmas Tree", 1999, [16], runtime=48)
    ]
    tmdb = FakeTmdb(TV, movies)
    guide(
        conn,
        settings,
        [
            # Film mis-tagged as Serial in the guide: no TMDB TV show, exact TMDB film.
            show("Bredhi i vogël", T0, 50, "O’ Christmas Tree", 1999, cat="Serial"),
            # Real local series tagged as Serial, not on TMDB: stays series even in a 90m slot.
            show("Stand Up Show", T0 + 4000, 90, "Stand Up Show", None, cat="Serial"),
            # Explicit S1E2 prefix with no TMDB TV show still stays series without movie lookup.
            show("S1E2 - Merry Madagascar", T0 + 10000, 35, "S1E2 - Merry Madagascar", 2009),
        ],
        tmdb=tmdb,
    )
    assert kind_of(conn, "Bredhi i vogël") == "movie"
    assert kinds.lookup(conn, "o christmas tree")["reason"] == "TMDB film"
    assert kind_of(conn, "Stand Up Show") == "episode"
    assert kinds.lookup(conn, "stand up show")["reason"] == "episode in the guide"
    assert kind_of(conn, "S1E2 - Merry Madagascar") == "episode"
    assert not [s for s in tmdb.searches if s[0] == "movie" and s[1] == "Merry Madagascar"]


def test_set_by_hand_wins(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    guide(conn, settings, [show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009)], tmdb=tmdb)
    kinds.set_by_hand(conn, "merry madagascar", "series")
    assert kind_of(conn, "Merry Madagascar") == "episode"
    guide(conn, settings, [show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009)], tmdb=tmdb)
    assert kind_of(conn, "Merry Madagascar") == "episode"
    assert kinds.lookup(conn, "merry madagascar")["source"] == "user"


STUART_TV = TmdbShow(5800, "Stuart Little", "Stuart Little", 2003, [16])
STUART = TmdbMovie(10137, "Stuart Little", "Stuart Little", 1999, [16], runtime=84)


def test_a_film_and_a_series_of_the_same_name_are_kept_apart(conn, settings):
    tmdb = FakeTmdb(TV + [STUART_TV], MOVIES + [STUART])
    # The film airs first and the name is decided as a film...
    guide(
        conn,
        settings,
        [show("Stjuarti i vogël 1", T0, 85, "Stuart Little", 1999)],
        "prince-kids",
        tmdb,
    )
    assert kind_of(conn, "Stjuarti i vogël 1") == "movie"
    # ...then the 2003 cartoon, under the same name, in short slots.
    eps = [
        show("Stjuarti i vogël", T0 + 86400, 21, "Stuart Little", 2003),
        show("Stjuarti i vogël", T0 + 86400 + 1260, 24, "Stuart Little", 2003),
    ]
    guide(conn, settings, eps, "cufo", tmdb)
    assert kind_of(conn, "Stjuarti i vogël 1") == "movie"
    assert {
        r[0]
        for r in conn.execute("SELECT kind FROM epg_programmes WHERE title = 'Stjuarti i vogël'")
    } == {"episode"}
    assert kinds.lookup(conn, "stuart little")["kind"] == "movie"
    assert kinds.lookup(conn, "stuart little 2003")["tv_id"] == 5800
    # The next read stores them under the plain name again; the split holds.
    guide(conn, settings, eps, "cufo", tmdb)
    assert kind_of(conn, "Stjuarti i vogël 1") == "movie"
    assert {
        r[0]
        for r in conn.execute(
            "SELECT show_key FROM epg_programmes WHERE title = 'Stjuarti i vogël'"
        )
    } == {"stuart little 2003"}
    out = shows.track(conn, settings, tmdb, now=T0, send=lambda t: True)
    assert [(r["title"], r["tmdb_id"]) for r in out] == [("Stjuarti i vogël", 5800)]


def test_a_film_older_than_the_series_is_split_off(conn, settings):
    tmdb = FakeTmdb(TV + [STUART_TV], MOVIES + [STUART])
    eps = [show("Stjuarti i vogël", T0 + 600, 21, "Stuart Little", 2003)]
    guide(conn, settings, eps, "cufo", tmdb)
    assert kinds.lookup(conn, "stuart little")["kind"] == "series"
    guide(
        conn,
        settings,
        [show("Stjuarti i vogël 1", T0 + 9000, 85, "Stuart Little", 1999)],
        "prince-kids",
        tmdb,
    )
    assert kind_of(conn, "Stjuarti i vogël 1") == "movie"
    assert kind_of(conn, "Stjuarti i vogël") == "episode"


def test_close_calls_are_asked_about_once(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    guide(
        conn,
        settings,
        [
            # TMDB has both; the series fits only one point better.
            show("Blaze", T0 + 600, 72, "Blaze and the Monster Machines", 2014),
            show("Blaze", T0 + 9000, 24, "Blaze and the Monster Machines", 2014),
            # Also a close call, but neither animated nor old: not asked about.
            show(
                "Mission Impossible", T0 + 20000, 125, "Mission Impossible", 2006, genres=["aksion"]
            ),
            # Sure: no film of that name.
            show("Qenushja Blui", T0 + 30000, 15, "Bluey", 2018),
        ],
        tmdb=tmdb,
    )
    settings.year_cutoff = 2015
    assert kinds.lookup(conn, "mission impossible")["unsure"] == 1
    items = kinds.review(conn, settings.year_cutoff, T0)
    assert [u.key for u in items] == ["blaze and the monster machines"]
    assert sorted(items[0].minutes) == [24, 72]
    sent = []
    out = kinds.notify(conn, settings, T0, send=lambda t: sent.append(t) or True)
    assert [u.key for u in out] == ["blaze and the monster machines"]
    assert "Blaze (Blaze and the Monster Machines), 2014: guessed a series" in sent[0]
    assert "TMDB has the film Blaze and the Monster Machines (2014)" in sent[0]
    assert sent[0].endswith("/guide#unsure")
    assert kinds.notify(conn, settings, T0 + 60, send=lambda t: sent.append(t) or True) == []
    assert len(sent) == 1
    # Decided by hand: off the list.
    kinds.set_by_hand(conn, "blaze and the monster machines", "series")
    assert kinds.review(conn, settings.year_cutoff, T0) == []


def test_close_call_waits_for_telegram(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    slot = show("Blaze", T0 + 600, 24, "Blaze and the Monster Machines", 2014)
    guide(
        conn,
        settings,
        [slot, {**slot, "show_start": T0 + 9000, "show_end": T0 + 9000 + 72 * 60}],
        tmdb=tmdb,
    )
    settings.year_cutoff = 2015
    assert kinds.notify(conn, settings, T0, send=lambda t: False) == []
    assert len(kinds.notify(conn, settings, T0, send=lambda t: True)) == 1


def test_guide_page_lists_close_calls(settings):
    from fastapi.testclient import TestClient

    from aircheck.app import create_app

    settings.year_cutoff = 2015
    with TestClient(create_app(settings)) as client:
        conn = client.app.state.db
        now = int(__import__("time").time())
        slots = [
            show("Blaze", now + 600, 72, "Blaze and the Monster Machines", 2014),
            show("Blaze", now + 9000, 24, "Blaze and the Monster Machines", 2014),
        ]
        guide(conn, settings, slots, tmdb=FakeTmdb(TV, MOVIES))
        page = client.get("/guide").text
        assert 'id="unsure"' in page and "Guessed a series" in page
        r = client.post(
            "/guide/unsure",
            data={"key": "blaze and the monster machines", "kind": "movie"},
            follow_redirects=False,
        )
        assert r.status_code == 303
        assert kinds.lookup(conn, "blaze and the monster machines")["source"] == "user"
        assert {r[0] for r in conn.execute("SELECT kind FROM epg_programmes")} == {"movie"}
        assert 'id="unsure"' not in client.get("/guide").text
        r = client.post("/guide/unsure", data={"key": "nope", "kind": "movie"})
        assert r.status_code == 404


def test_rule_recording_of_a_series_is_skipped(conn, settings):
    slot = show("Akademia", T0 + 3600, 69, "Unicorn Academy", 2023)
    epg.store(conn, settings, "cufo", [slot], T0)
    pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
    with conn:
        conn.execute(
            "INSERT INTO recordings (programme_id, status, decided_by)"
            " VALUES (?, 'scheduled', 'rule')",
            (pid,),
        )
    guide(conn, settings, [], tmdb=FakeTmdb(TV, MOVIES))
    assert conn.execute("SELECT status FROM recordings").fetchone()[0] == "skipped"


def test_announces_new_old_animated_shows_once(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    guide(
        conn,
        settings,
        [
            show("S0E7 - Vajzat Mjau", T0 + 600, 25, "S0E7 - Tokyo Mew Mew", 2002, "Serial"),
            show("S0E8 - Vajzat Mjau", T0 + 3600, 25, "S0E8 - Tokyo Mew Mew", 2002, "Serial"),
            # The guide says 2012; TMDB knows it first aired in 2015.
            show(
                "S1E6 - Robotët", T0 + 7200, 15, "S1E6 - Transformers: Robots in Disguise I.", 2012
            ),
            show("Qenushja Blui", T0 + 9000, 15, "Bluey", 2018),
            # Not animated on TMDB, though old.
            show("Ana Flokëkuqja", T0 + 9900, 24, "Anne of Green Gables", 1979, genres=["dramë"]),
            # Not on TMDB: the guide's genre and year decide.
            show("Masha dhe Ariu", T0 + 11000, 23, "Masha i Medved", 2007),
            show("Mbreti Luan", T0 + 12000, 90, "The Lion King", 1994),  # a film
            show("Merry Madagascar", T0 + 15000, 35, "Merry Madagascar", 2009),  # a short film
            show("Unknown show", T0 + 20000, 30, cat=""),
        ],
        tmdb=tmdb,
    )
    sent = []
    out = shows.track(conn, settings, tmdb, now=T0, send=lambda t: sent.append(t) or True)
    assert sorted(r["title"] for r in out) == ["Masha dhe Ariu", "Vajzat Mjau"]
    assert len(sent) == 1
    assert "already in the TV guide" in sent[0]
    assert "Vajzat Mjau (Tokyo Mew Mew), 2002. Tring Kids, next" in sent[0]
    assert "not on TMDB" in sent[0]
    assert "Madagascar" not in sent[0]

    # The next refresh: nothing again, then a new show is "new".
    assert shows.track(conn, settings, tmdb, now=T0 + 60, send=sent.append) == []
    tmdb.tv.append(TmdbShow(60572, "Pokémon", "", 1997, [16]))
    guide(conn, settings, [show("Pokemon", T0 + 5000, 25, "Pokémon", 1997)], "cufo", tmdb)
    out = shows.track(conn, settings, tmdb, now=T0 + 120, send=lambda t: sent.append(t) or True)
    assert [r["title"] for r in out] == ["Pokemon"]
    assert sent[-1].startswith("New show before 2013")


class JinTmdb(FakeTmdb):
    """TMDB's answers for "Jin Jin": shows called "Jin", and films of the year asked for."""

    def search_tv(self, query, year=None):
        return [] if year else [TmdbShow(46198, "Jin", "", 2009, [18])]

    def search_movie(self, query, language="en-US", year=None):
        return [TmdbMovie(39104, "Dragon Ball Z: Super Android 13!", "", 1992, [16], runtime=46)]


def test_an_old_series_tmdb_cannot_identify_is_asked_about_once(conn, settings):
    tmdb = JinTmdb()
    guide(
        conn,
        settings,
        [
            show("Xhin Xhini", T0 + 600, 65, "Jin Jin", 1992, "Serial", genres=[""]),
            show("Seriali i ri", T0 + 9000, 30, "Seriali i ri", 2020, "Serial", genres=[""]),
            show("Pa vit", T0 + 12000, 30, "Pa vit", None, "Serial", genres=[""]),
        ],
        tmdb=tmdb,
    )
    # Neither the show "Jin" nor a film that only shares the year.
    k = kinds.lookup(conn, "jin jin")
    assert (k["kind"], k["tv_id"], k["movie_id"]) == ("series", None, None)
    sent = []

    def send(text):
        sent.append(text)
        return True

    out = shows.track(conn, settings, tmdb, now=T0, send=send)
    assert [r["title"] for r in out] == ["Xhin Xhini"]
    assert sent[0].startswith("Old series I couldn't identify")
    assert "Xhin Xhini (Jin Jin), 1992, not on TMDB. Tring Kids, next" in sent[0]
    assert "/shows?all=1" in sent[0]
    assert shows.track(conn, settings, tmdb, now=T0 + 60, send=send) == []


def test_an_unidentified_series_that_has_aired_is_not_announced(conn, settings):
    tmdb = JinTmdb()
    slot = show("Xhin Xhini", T0 + 600, 65, "Jin Jin", 1992, "Serial", genres=[""])
    guide(conn, settings, [slot], tmdb=tmdb)
    assert shows.track(conn, settings, tmdb, now=T0 + 90000, send=lambda t: True) == []


def test_tmdb_without_genres_leaves_it_to_the_guide(conn, settings):
    # TMDB lists Eckhart (2000) with no genres at all: the guide's "animacion" decides.
    tmdb = FakeTmdb([TmdbShow(139423, "Eckhart", "", 2000, []),
                     TmdbShow(15, "Heartland", "", 2007, [])], MOVIES)  # fmt: skip
    guide(
        conn,
        settings,
        [
            show("Ekhart", T0 + 600, 21, "Eckhart-0101", 2000),
            show("Ekhart", T0 + 1900, 23, "Eckhart-0101", 2000),
            show("Heartland", T0 + 9000, 44, "Heartland", 2007, genres=["dramë"]),
        ],
        tmdb=tmdb,
    )
    out = shows.track(conn, settings, tmdb, now=T0, send=lambda t: True)
    assert [(r["title"], r["tmdb_id"]) for r in out] == [("Ekhart", 139423)]
    assert conn.execute("SELECT animated FROM shows WHERE key = 'heartland'").fetchone()[0] == 0


def test_correction_when_an_announced_show_is_a_film(conn, settings):
    # Announced from the guide alone (no TMDB), then found to be a film.
    guide(conn, settings, [show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009)])
    sent = []
    shows.track(conn, settings, None, now=T0, send=lambda t: sent.append(t) or True)
    assert "Merry Madagascar" in sent[-1]
    tmdb = FakeTmdb(TV, MOVIES)
    guide(conn, settings, [], tmdb=tmdb)
    shows.track(conn, settings, tmdb, now=T0 + 60, send=lambda t: sent.append(t) or True)
    assert sent[-1].startswith("Correction: Merry Madagascar is a film")
    assert conn.execute("SELECT count(*) FROM shows").fetchone()[0] == 0


def test_waits_for_telegram(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    slot = show("S0E7 - Vajzat Mjau", T0 + 600, 25, "Tokyo Mew Mew", 2002)
    guide(conn, settings, [slot], tmdb=tmdb)
    assert shows.track(conn, settings, tmdb, now=T0, send=lambda t: False) == []
    out = shows.track(conn, settings, tmdb, now=T0 + 60, send=lambda t: True)
    assert [r["title"] for r in out] == ["Vajzat Mjau"]


def test_same_show_under_two_titles_is_announced_once(conn, settings):
    tmdb = FakeTmdb(TV, MOVIES)
    guide(
        conn,
        settings,
        [
            show("Vajzat Mjau", T0 + 600, 25, "Tokyo Mew Mew", 2002),
            show("Vajzat Mjau 2", T0 + 3600, 25, "Mew Mew Tokyo", 2002),
        ],
        tmdb=tmdb,
    )
    out = shows.track(conn, settings, tmdb, now=T0, send=lambda t: True)
    assert len(out) == 1
    assert conn.execute("SELECT count(*) FROM shows WHERE notified_at IS NULL").fetchone()[0] == 0


def test_guide_page_kind_button(settings):
    from fastapi.testclient import TestClient

    from aircheck.app import create_app

    with TestClient(create_app(settings)) as client:
        conn = client.app.state.db
        slot = show("Merry Madagascar", T0, 35, "Merry Madagascar", 2009)
        epg.store(conn, settings, "cufo", [slot], T0)
        pid = conn.execute("SELECT id FROM epg_programmes").fetchone()[0]
        r = client.post(f"/guide/{pid}/kind", data={"kind": "movie"}, follow_redirects=False)
        assert r.status_code in (302, 303)
        assert kind_of(conn, "Merry Madagascar") == "movie"


def test_telegram_chunks():
    from aircheck.telegram import LIMIT, _chunks

    text = "\n".join("x" * 100 for _ in range(100))
    parts = _chunks(text)
    assert len(parts) > 1 and all(len(p) <= LIMIT for p in parts)
    assert "".join(parts) == text
