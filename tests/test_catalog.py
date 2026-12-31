import re
from urllib.parse import parse_qs, unquote_plus, urlsplit

import pytest

from tests.test_web import web  # noqa: F401


def add_film(conn, title_sq, *copies, title_en=None, year=1990, kind="movie", parent_id=None):
    """A film and its copies, each (dub label, health, height)."""
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, title_sq, title_en, original_title, year, parent_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (kind, title_sq, title_en, title_en or title_sq, year, parent_id),
        ).lastrowid
        cids = [
            conn.execute(
                """INSERT INTO copies (title_id, dub_label, path, source_kind, health, height)
                   VALUES (?, ?, ?, 'site', ?, ?)""",
                (tid, label, f"/nowhere/{tid}-{n}.mkv", health, height),
            ).lastrowid
            for n, (label, health, height) in enumerate(copies)
        ]
    return tid, cids


def rows(page) -> list[str]:
    return re.findall(r'<a class="name"[^>]*>([^<]*)</a>', page.text)


@pytest.fixture
def films(web):  # noqa: F811
    client, conn = web
    add_film(conn, "Çufo", ("Studio A", "ok", 1080), title_en="Chuffy", year=1991)
    add_film(conn, "Ëndrra", ("Studio C", "suspect", 480), title_en="The Dream", year=1970)
    add_film(conn, "Zogu", ("Studio A", "ok", 720), ("unknown", "bad", 480), year=None)
    return client, conn


def test_row_shows_the_copy_it_opens(films):
    client, conn = films
    page = client.get("/catalog?q=chuffy")
    cid = conn.execute("SELECT id FROM copies WHERE dub_label = 'Studio A'").fetchone()[0]
    row = page.text.split("<tbody>")[1].split("</tbody>")[0]
    link = re.search(r'<a class="name" href="([^"]+)"', row)[1]
    assert urlsplit(link).path == f"/copies/{cid}"
    assert "Studio A" in row and "1080p" in row and "1991" in row
    # The film page leads back to the list as it was, and so do its forms.
    film = client.get(link).text
    assert 'href="/catalog?q=chuffy"' in film
    assert f'name="next" value="/copies/{cid}?back_to=%2Fcatalog%3Fq%3Dchuffy"' in film


@pytest.mark.parametrize(
    ("q", "found"),
    [("cufo", ["Çufo"]), ("ÇUFO", ["Çufo"]), ("çufo", ["Çufo"]), ("endrra", ["Ëndrra"]),
     ("ËNDRRA", ["Ëndrra"]), ("dream", ["Ëndrra"]), ("  zogu ", ["Zogu"]), ("%", []),
     ("nothing", []), ("", ["Çufo", "Ëndrra", "Zogu"])],
)  # fmt: skip
def test_search_ignores_case_and_accents(films, q, found):
    client, _ = films
    assert rows(client.get("/catalog", params={"q": q})) == found


def test_filters_must_fit_one_copy(films):
    client, _ = films
    assert rows(client.get("/catalog?health=ok")) == ["Çufo", "Zogu"]
    assert rows(client.get("/catalog?health=suspect")) == ["Ëndrra"]
    assert rows(client.get("/catalog?studio=Studio%20A&health=ok")) == ["Çufo", "Zogu"]
    # Zogu has a Studio A copy and a bad copy, but not a bad Studio A copy.
    none = client.get("/catalog?studio=Studio%20A&health=bad")
    assert rows(none) == [] and "No films match these filters." in none.text
    # The row opens the copy that fits.
    bad = client.get("/catalog?health=bad").text
    assert "Unknown studio" in bad and "480p" in bad.split("<tbody>")[1]
    # A choice that doesn't exist is no filter.
    assert len(rows(client.get("/catalog?health=x&studio=Nobody&sort=x"))) == 3


def test_sorts(films):
    client, conn = films
    with conn:
        conn.execute("UPDATE copies SET added_at = 1000 + id")
    assert rows(client.get("/catalog")) == ["Çufo", "Ëndrra", "Zogu"]
    assert rows(client.get("/catalog?sort=newest")) == ["Zogu", "Ëndrra", "Çufo"]
    assert rows(client.get("/catalog?sort=year")) == ["Ëndrra", "Çufo", "Zogu"]  # no year: last


def test_paging(web):  # noqa: F811
    client, conn = web
    for n in range(41):
        add_film(conn, f"Filmi {n:02d}", ("Studio A", "ok", 480))
    first = client.get("/catalog?q=filmi")
    assert len(rows(first)) == 40 and "1–40 of 41 films" in first.text
    link = re.search(r'rel="next" href="([^"]+)"', first.text)[1].replace("&amp;", "&")
    assert parse_qs(urlsplit(link).query) == {"q": ["filmi"], "page": ["2"]}
    second = client.get(link)
    assert rows(second) == ["Filmi 40"] and "41–41 of 41 films" in second.text
    assert rows(client.get("/catalog?page=99")) == ["Filmi 40"]
    assert rows(client.get("/catalog?page=zero")) == rows(client.get("/catalog?page=0"))
    # The links between pages don't repeat an old message.
    assert "msg=" not in client.get("/catalog?page=2&msg=Saved").text


@pytest.mark.parametrize(
    ("old", "new"),
    [("/?q=fox", "/catalog?q=fox"), ("/?q=", "/catalog?q="),
     ("/?q=%C3%A7ufo&x=1", "/catalog?q=%C3%A7ufo&x=1")],
)  # fmt: skip
def test_old_catalog_searches_move(web, old, new):  # noqa: F811
    client, _ = web
    r = client.get(old, follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == new


def test_film_page_other_copies_and_unsafe_origin(films):
    client, conn = films
    a, b = (r[0] for r in conn.execute(
        """SELECT c.id FROM copies c JOIN titles t ON t.id = c.title_id
           WHERE t.title_sq = 'Zogu' ORDER BY c.id"""))  # fmt: skip
    page = client.get(f"/copies/{a}?back_to=https://evil.example/").text
    assert 'href="https://evil' not in page and 'class="eyebrow"><a href="/catalog"' in page
    assert f"/copies/{b}?back_to=" in page
    r = client.post(
        f"/copies/{a}/delete", data={"back_to": "//evil.example"}, follow_redirects=False
    )
    assert r.headers["location"].startswith("/catalog?msg=Deleted")


def test_delete_returns_to_the_list(films):
    client, conn = films
    cid = conn.execute("SELECT min(id) FROM copies").fetchone()[0]
    r = client.post(
        f"/copies/{cid}/delete", data={"back_to": "/catalog?page=2"}, follow_redirects=False
    )
    assert r.headers["location"].startswith("/catalog?page=2&msg=Deleted")


def test_episode_page_has_no_label_form(web):  # noqa: F811
    client, conn = web
    show, _ = add_film(conn, "Miushi", kind="show")
    _, (cid,) = add_film(conn, "Pjesa", ("unknown", "ok", 480), kind="episode", parent_id=show)
    page = client.get(f"/copies/{cid}").text
    assert f"/copies/{cid}/label" not in page and f'href="/shows/{show}"' in page


def test_failure_is_shown_as_an_error(films):
    client, conn = films
    cid = conn.execute("SELECT id FROM copies WHERE dub_label = 'unknown'").fetchone()[0]
    # The film already has a copy labelled Studio A.
    with conn:
        conn.execute(
            """UPDATE copies SET path = '/nowhere/Zogu - Studio A.mkv'
               WHERE dub_label = 'Studio A'
                 AND title_id = (SELECT title_id FROM copies WHERE id = ?)""",
            (cid,),
        )
        conn.execute("UPDATE copies SET path = '/nowhere/Zogu - unknown.mkv' WHERE id = ?", (cid,))
    r = client.post(f"/copies/{cid}/label", data={"label": "Studio A"})
    assert (
        "already has a copy" in unquote_plus(str(r.url))
        and 'class="flash bad" role="alert"' in r.text
    )
    # A message without a level, as in links from before, is good news.
    assert 'class="flash ok" role="status"' in client.get("/catalog?msg=Saved").text
