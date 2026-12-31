"""Wanted, Shows and Archive: groups, search, sort and pages, with the filters kept by what
the page's forms do."""

import re

import pytest

from aircheck.matcher import Matcher
from tests.test_catalog import add_film
from tests.test_matcher import FakeTmdb
from tests.test_tv_pages import main, section
from tests.test_web import add_post, web  # noqa: F401


def names(page: str) -> list[str]:
    return re.findall(r'<strong lang="sq">(.*?)</strong>|<a class="name"[^>]*>(.*?)</a>', page)


def shown(page: str) -> list[str]:
    return [a or b for a, b in names(page)]


# ---- missing ---------------------------------------------------------------


def test_missing_searches_sorts_and_pages(web):  # noqa: F811
    client, conn = web
    for n in range(32):
        add_post(conn, f"m{n}", f"Filmi {n:02d}", year=2000 - n, status="missing")
    add_post(conn, "x", "Çufo", year=1950, status="missing")
    first = main(client.get("/missing"))
    assert shown(first)[:2] == ["Çufo", "Filmi 00"] and "1–30 of 33 films" in first
    assert len(shown(main(client.get("/missing?page=2")))) == 3
    assert "<h2>Not owned</h2>" in first
    assert shown(main(client.get("/missing?q=cufo"))) == ["Çufo"]
    assert shown(main(client.get("/missing?sort=year")))[1] == "Filmi 31"
    assert "No films in this group." in main(client.get("/missing?group=other"))
    item = re.search(r'action="/site/(\d+)/retry"', first).group(1)
    r = client.post(f"/site/{item}/retry", data={"back_to": "/missing?sort=year&page=2"},
                    follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith("/missing?sort=year&page=2&msg=")


# ---- shows -----------------------------------------------------------------


@pytest.fixture
def show(web):  # noqa: F811
    """A followed show with 45 episodes in its first season, two in the second, one special."""
    _, conn = web
    sid, _ = add_film(conn, "Inspektori", title_en="Inspector", kind="show")
    with conn:
        conn.execute("INSERT INTO series_follow (title_id) VALUES (?)", (sid,))
    for season, count in ((0, 1), (1, 45), (2, 2)):
        for n in range(1, count + 1):
            copies = [("unknown", "bad" if n == 2 else "ok", 480)] if season == 1 and n < 4 else []
            name = f"Pjesa {season}-{n:02d}"
            eid, _ = add_film(conn, name, *copies, kind="episode", parent_id=sid)
            with conn:
                conn.execute("UPDATE titles SET season = ?, episode = ? WHERE id = ?",
                             (season, n, eid))  # fmt: skip
                conn.execute(
                    """INSERT INTO copy_episodes (copy_id, title_id)
                       SELECT id, title_id FROM copies WHERE title_id = ?""",
                    (eid,),
                )
    return sid


def test_show_opens_on_its_first_season(web, show):  # noqa: F811
    client, _ = web
    page = main(client.get(f"/shows/{show}"))
    assert "1–40 of 45 episodes" in page and "Pjesa 1-01" in page and "Pjesa 0-01" not in page
    assert "Pjesa 1-41" in main(client.get(f"/shows/{show}?page=2"))
    assert shown(main(client.get(f"/shows/{show}?season=0"))) == ["Pjesa 0-01"]
    assert "of 48 episodes" in main(client.get(f"/shows/{show}?season=all"))
    owned = main(client.get(f"/shows/{show}?have=yes&season=all"))
    assert shown(owned) == ["Pjesa 1-01", "Pjesa 1-02", "Pjesa 1-03"]
    assert owned.count("</svg>Bad</span>") == 1  # a broken file stays, with its health
    assert "2 of 47 episodes owned" in owned  # neither the broken one nor the special
    r = client.post(f"/shows/{show}/per-day",
                    data={"per_day": "0", "back_to": f"/shows/{show}?season=2"},
                    follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith(f"/shows/{show}?season=2&msg=")


def test_shows_page_searches_both_lists(web, show):  # noqa: F811
    client, conn = web
    with conn:
        for n in range(30):
            conn.execute(
                """INSERT INTO shows (key, title, year, animated, resolved, channel)
                   VALUES (?, ?, ?, 1, 1, 'cufo')""",
                (f"k{n}", f"Seriali {n:02d}", 1990 + n % 5),
            )
    page = main(client.get("/shows"))
    assert shown(section(page, "Following")) == ["Inspektori"]
    assert "1–24 of 30 shows" in section(page, "In the guide")
    page = main(client.get("/shows?q=seriali 07&all=1"))
    assert "No results for “seriali 07”." in section(page, "Following")
    assert "1–1 of 1 show" in section(page, "In the guide")
    assert '<input type="hidden" name="all" value="1">' in page
    r = client.post("/shows/follow", data={"key": "k1", "tmdb": "what", "back_to": "/shows?all=1"})
    assert "Enter a TMDB TV ID or link." in r.text and "all=1" in str(r.url)


# ---- archive ---------------------------------------------------------------


@pytest.fixture
def archive(web):  # noqa: F811
    """43 films with one voice in all of them; one is ours."""
    _, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(10020)
    with conn:
        pid = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('a', 'p', 'Ervin')"
        ).lastrowid
        for n in range(43):
            rid = conn.execute(
                """INSERT INTO ref_titles (source, page, url, kind, title_sq, year, match, title_id)
                   VALUES ('a', ?, 'https://x/', 'movie', ?, ?, ?, ?)""",
                (f"p{n}", f"Përralla {n:02d}", 1950 + n, "none" if n else "matched",
                 None if n else tid),
            ).lastrowid  # fmt: skip
            did = conn.execute(
                "INSERT INTO ref_dubs (ref_title_id, position, studio) VALUES (?, 0, 'Studio A')",
                (rid,),
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_credits (dub_id, position, kind, person_id, name, role)
                   VALUES (?, 0, ?, ?, 'Ervin', ?)""",
                (did, "crew" if n == 5 else "cast", pid, f"Roli {n:02d}"),
            )
    return pid


def test_archive_filters_and_keeps_the_way_back(web, archive):  # noqa: F811
    client, _ = web
    page = main(client.get("/archive?show=all"))
    assert "1–40 of 43 films" in page and "All films · 43" in page and "No match · 42" in page
    assert shown(main(client.get("/archive?show=all&q=perralla 42"))) == ["Përralla 42"]
    assert shown(main(client.get("/archive?show=all&page=2")))[0] == "Përralla 40"
    page = main(client.get("/archive?show=unmatched&page=2"))
    link = re.search(r'href="(/archive/\d+\?back_to=[^"]*)"', page).group(1)
    detail = main(client.get(link))
    assert 'href="/archive?show=unmatched&page=2"' in detail and "Find film" in detail
    assert "No voice cast listed" not in detail and "/archive/person/" in detail


def test_person_roles_filter_and_page(web, archive):  # noqa: F811
    client, _ = web
    url = f"/archive/person/{archive}"
    page = main(client.get(url))
    assert "1–40 of 43 credits" in page and "No sample available." in page
    assert shown(main(client.get(f"{url}?kind=crew"))) == ["Përralla 05"]
    assert shown(main(client.get(f"{url}?q=roli 07"))) == ["Përralla 07"]
    page = main(client.get(f"{url}?back_to=/voice/actors&page=2"))
    assert 'href="/voice/actors"' in page and "41–43 of 43" in page
    assert '<input type="hidden" name="back_to" value="/voice/actors">' in page
