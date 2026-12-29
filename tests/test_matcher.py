from dataclasses import replace

import pytest

from aircheck import db
from aircheck.matcher import Matcher, Query
from aircheck.normalize import normalize
from aircheck.tmdb import TmdbMovie

LION_KING = TmdbMovie(
    8587,
    "The Lion King",
    "The Lion King",
    1994,
    [16, 10751],
    "/lk.jpg",
    90.0,
    alt_titles=["Le Roi lion", "Der König der Löwen"],
    title_sq="Mbreti Luan",
)
LION_KING_2019 = TmdbMovie(
    420818,
    "The Lion King",
    "The Lion King",
    2019,
    [12, 18],
    "/lk19.jpg",
    80.0,
    alt_titles=[],
    title_sq="Mbreti Luan",
)
SHREK = TmdbMovie(808, "Shrek", "Shrek", 2001, [16, 35], "/s.jpg", 70.0, alt_titles=["Šrek"])
BEAUTY = TmdbMovie(
    10020,
    "Beauty and the Beast",
    "Beauty and the Beast",
    1991,
    [16],
    "/b.jpg",
    60.0,
    alt_titles=["Bukuroshja dhe Bisha", "La Belle et la Bête"],
)
MOVIES = [LION_KING, LION_KING_2019, SHREK, BEAUTY]


class FakeTmdb:
    """Search hits when every query word appears in the display title for that language
    (or the original title), roughly like TMDB's own search."""

    def __init__(self, movies=MOVIES):
        self.movies = {m.tmdb_id: m for m in movies}
        self.searches: list[tuple[str, str]] = []
        self.details_calls: list[int] = []

    def search_movie(self, query, language="en-US", year=None):
        self.searches.append((query, language))
        out = []
        for m in self.movies.values():
            if year and m.year != year:
                continue
            shown = m.title_sq if language.startswith("sq") and m.title_sq else m.title
            words = set(normalize(query).split())
            if words <= set(normalize(shown).split()) or words <= set(
                normalize(m.original_title).split()
            ):
                # Search results don't carry alt titles.
                out.append(replace(m, title=shown, alt_titles=[], title_sq=None))
        return out

    def movie_details(self, tmdb_id):
        self.details_calls.append(tmdb_id)
        return self.movies[tmdb_id]


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    db.migrate(c)
    yield c
    c.close()


def title(conn, title_id):
    return dict(conn.execute("SELECT * FROM titles WHERE id = ?", (title_id,)).fetchone())


def test_original_title_and_year_is_confident(conn):
    tmdb = FakeTmdb()
    r = Matcher(conn, tmdb).match(
        Query(title_sq="Mbreti Luan", original_title="The Lion King", year=1994, source="epg:xmltv")
    )
    assert r.status == "matched" and r.method == "tmdb_original"
    t = title(conn, r.title_id)
    assert (t["tmdb_id"], t["title_sq"], t["animated"], t["year"]) == (8587, "Mbreti Luan", 1, 1994)
    assert t["poster_url"].endswith("/lk.jpg")


def test_year_picks_between_remakes(conn):
    r = Matcher(conn, FakeTmdb()).match(Query(original_title="The Lion King", year=2019))
    assert r.status == "matched"
    assert title(conn, r.title_id)["tmdb_id"] == 420818


def test_no_year_goes_to_review(conn):
    r = Matcher(conn, FakeTmdb()).match(Query(title_en="The Lion King"))
    assert r.status == "review"
    assert {c.tmdb_id for c in r.candidates} == {8587, 420818}


def test_albanian_title_search(conn):
    # Only the Albanian title is known.
    r = Matcher(conn, FakeTmdb()).match(
        Query(title_sq="Mbreti Luan (1994) - Aircheck në Shqip", year=1994)
    )
    assert r.status == "matched" and r.method == "tmdb_sq"
    assert title(conn, r.title_id)["tmdb_id"] == 8587


def test_fuzzy_on_alternative_titles(conn):
    tmdb = FakeTmdb()
    # TMDB search finds Beauty and the Beast from the English half; the Albanian
    # title only appears in its alternative titles.
    r = Matcher(conn, tmdb).match(
        Query(title_sq="Bukuroshja dhe Bisha", title_en="Beauty and Beast", year=1992)
    )
    assert r.status == "matched" and r.method == "fuzzy"
    assert title(conn, r.title_id)["tmdb_id"] == 10020


def test_alias_hit_skips_tmdb_second_time(conn):
    tmdb = FakeTmdb()
    m = Matcher(conn, tmdb)
    first = m.match(Query(title_sq="Mbreti Luan", original_title="The Lion King", year=1994))
    n_searches = len(tmdb.searches)
    # Same film from a site that only has the Albanian title, written differently.
    second = m.match(Query(title_sq="MBRETI LUAN - Aircheck ne shqip", year=1995))
    assert second.status == "matched" and second.method == "alias"
    assert second.title_id == first.title_id
    assert len(tmdb.searches) == n_searches


def test_alias_year_conflict_falls_through(conn):
    m = Matcher(conn, FakeTmdb())
    old = m.match(Query(original_title="The Lion King", year=1994))
    new = m.match(Query(original_title="The Lion King", year=2019))
    assert new.method == "tmdb_original"
    assert new.title_id != old.title_id
    # Now both exist under the same alias; the year chooses.
    again = m.match(Query(title_en="The Lion King", year=2019))
    assert again.method == "alias" and again.title_id == new.title_id


def test_confirm_records_user_alias(conn):
    m = Matcher(conn, FakeTmdb())
    q = Query(title_sq="Luani i Vogël", source="plugin:demo")
    assert m.match(q).status == "none"
    tid = m.confirm(q, tmdb_id=8587)
    rows = conn.execute("SELECT source FROM aliases WHERE alias_norm = 'luani i vogel'").fetchall()
    assert [r["source"] for r in rows] == ["user"]
    assert m.match(q).title_id == tid


def test_create_local_title(conn):
    m = Matcher(conn, FakeTmdb())
    q = Query(title_sq="Aventurat e Çufos", year=2005)
    tid = m.create_local(q)
    t = title(conn, tid)
    assert t["tmdb_id"] is None and t["local_id"] == "aventurat-e-cufos-2005"
    assert m.create_local(q) == tid
    assert m.match(q).method == "alias"


def test_no_tmdb_configured(conn):
    assert Matcher(conn, None).match(Query(title_en="Shrek", year=2001)).status == "review"


def test_tmdb_error_is_not_fatal(conn):
    class Broken(FakeTmdb):
        def search_movie(self, query, language="en-US"):
            raise RuntimeError("down")

    assert Matcher(conn, Broken()).match(Query(title_en="Shrek", year=2001)).status == "none"


def test_parse_tmdb_ref():
    from aircheck.tmdb import parse_tmdb_ref

    assert parse_tmdb_ref("10681") == 10681
    assert parse_tmdb_ref(" 10681-wall-e ") == 10681
    assert parse_tmdb_ref("https://www.themoviedb.org/movie/10681-wall-e?language=sq") == 10681
    assert parse_tmdb_ref("themoviedb.org/movie/10681") == 10681
    assert parse_tmdb_ref("wall-e") is None
    assert parse_tmdb_ref("Toy Story 2") is None
    assert parse_tmdb_ref("") is None
    # TV IDs are another numbering: tv/888 is Spider-Man, movie 888 The Flintstones.
    assert parse_tmdb_ref("https://www.themoviedb.org/tv/888-spider-man") is None


def test_search_tries_the_year_first(conn):
    class Buried(FakeTmdb):
        # Like TMDB with "wall-e": without the year, the film isn't in the results.
        def search_movie(self, query, language="en-US", year=None):
            return super().search_movie(query, language, year) if year else []

    r = Matcher(conn, Buried()).match(Query(title_en="Shrek", year=2001))
    assert r.status == "matched"


MINES = "King Solomon's Mines"
MINES_1985 = TmdbMovie(9838, MINES, MINES, 1985, [28, 12, 35], None, 2.9)
MINES_1986 = TmdbMovie(272271, MINES, MINES, 1986, [16], None, 0.4)


def test_animation_picks_between_films_of_one_name(conn):
    def match(movies, year, animated):
        q = Query(title_en=MINES, year=year, animated=animated, source="watch")
        return Matcher(conn, FakeTmdb(movies)).match(q)

    both = [MINES_1985, MINES_1986]
    # Nobody saw the picture: a year of tolerance leaves both, so a person decides.
    assert match(both, 1986, None).status == "review"
    # Without a year the cartoon is at least the first candidate.
    assert match(both, None, True).candidates[0].tmdb_id == 272271
    # Off by one towards the live-action film, still the cartoon.
    assert title(conn, match(both, 1985, True).title_id)["tmdb_id"] == 272271
    # Its alias doesn't stand in the way of the live-action film's.
    assert title(conn, match(both, 1985, False).title_id)["tmdb_id"] == 9838


def test_a_cartoon_is_never_a_live_action_film(conn):
    q = Query(title_en=MINES, year=1985, source="watch")
    live = Matcher(conn, FakeTmdb([MINES_1985])).match(q)
    assert live.status == "matched"
    q.animated = True  # the alias just learned must not decide it either
    assert Matcher(conn, FakeTmdb([MINES_1985])).match(q).status == "none"
    no_genres = replace(MINES_1986, genre_ids=[])
    res = Matcher(conn, FakeTmdb([MINES_1985, no_genres])).match(q)
    assert title(conn, res.title_id)["tmdb_id"] == 272271
