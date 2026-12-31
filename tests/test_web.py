import json
from urllib.parse import unquote_plus

import pytest
from fastapi.testclient import TestClient

from aircheck import db, jobs, sources
from aircheck.app import create_app
from aircheck.matcher import Matcher
from tests.test_matcher import FakeTmdb


@pytest.fixture
def web(settings, monkeypatch):
    monkeypatch.setattr(sources, "SITES", ("demo",))
    monkeypatch.setattr(sources, "ALL_SITES", ("demo",))
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.tmdb = FakeTmdb()
        app.state.refresh = None
        conn = db.connect(settings.db_path)
        yield client, conn
        conn.close()


def add_post(conn, ext, title_sq, title_en=None, year=1991, status="new", title_id=None):
    with conn:
        return conn.execute(
            """INSERT INTO site_items (site, external_id, url, title_sq, title_en, year,
                   status, title_id) VALUES ('demo', ?, ?, ?, ?, ?, ?, ?)""",
            (ext, f"https://example.test/{ext}.html", title_sq, title_en, year, status, title_id),
        ).lastrowid


def test_pages_render_empty(web):
    client, _ = web
    for path in ("/", "/catalog", "/review", "/downloads", "/missing"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "Aircheck" in r.text


def test_catalog_lists_films_and_search(web, tmp_path):
    client, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(10020)
    with conn:
        conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health, height)
               VALUES (?, 'Jess', ?, 'site', 'ok', 1080)""",
            (tid, str(tmp_path / "b.mkv")),
        )
    r = client.get("/catalog")
    assert "Beauty and the Beast" in r.text and "Jess" in r.text and "1080p" in r.text
    assert "Beauty" not in client.get("/catalog?q=shrek").text.split("<main>")[1]
    assert "Beauty and the Beast" in client.get("/catalog?q=beauty").text


def test_match_site_post_queues_wanted_film(web):
    client, conn = web
    pid = add_post(conn, "9", "Bukuroshja dhe Bisha", "Beauty and the Beast")
    page = client.get("/review")
    assert "Bukuroshja dhe Bisha" in page.text
    found = client.get(f"/match/site/{pid}")
    assert "Use this film" in found.text and "Beauty and the Beast" in found.text
    r = client.post(f"/match/site/{pid}", data={"tmdb_id": 10020})
    assert r.status_code == 200 and "queued" in r.text
    row = conn.execute("SELECT status, title_id FROM site_items WHERE id = ?", (pid,)).fetchone()
    assert row["status"] == "queued" and row["title_id"] is not None
    assert jobs.pending(conn, "fetch", "item_id", pid)
    # Its alias is learned: the next post with that title matches by itself.
    alias = conn.execute(
        "SELECT source FROM aliases WHERE alias_norm = 'bukuroshja dhe bisha'"
    ).fetchone()
    assert alias["source"] == "user"


def test_match_not_wanted_is_not_queued(web):
    client, conn = web
    pid = add_post(conn, "5", "Mbreti Luan", "The Lion King", 2019)
    r = client.post(f"/match/site/{pid}", data={"tmdb_id": 420818})
    assert "Not downloading it: not animated" in r.text
    assert conn.execute("SELECT status FROM site_items").fetchone()[0] == "new"


def test_skip_post(web):
    client, conn = web
    pid = add_post(conn, "1", "Diçka")
    client.post(f"/site/{pid}/skip")
    assert conn.execute("SELECT status FROM site_items").fetchone()[0] == "skipped"
    assert "Diçka" not in client.get("/review").text


def test_unsorted_copy_pick_enqueues_refile(web, tmp_path):
    client, conn = web
    review = {
        "hints": {"title_en": "beauty beast"},
        "candidates": [
            {"tmdb_id": 10020, "title": "Beauty and the Beast", "year": 1991, "score": 80}
        ],
    }
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (dub_label, path, source_kind, health, review)
               VALUES ('unknown', ?, 'manual', 'ok', ?)""",
            (str(tmp_path / "u.mkv"), json.dumps(review)),
        ).lastrowid
    page = client.get("/review")
    assert "u.mkv" in page.text and "Beauty and the Beast (1991)" in page.text
    client.post(f"/match/copy/{cid}", data={"tmdb_id": 10020})
    job = conn.execute("SELECT type, payload FROM jobs").fetchone()
    assert job["type"] == "refile"
    assert json.loads(job["payload"]) == {"copy_id": cid, "tmdb_id": 10020}
    assert "Filing" in client.get("/review").text


def test_job_actions(web):
    client, conn = web
    pid = add_post(conn, "7", "Uolli", status="queued")
    jid = jobs.enqueue(conn, "fetch", {"site": "demo", "item_id": pid, "now": False})
    with conn:
        conn.execute("UPDATE jobs SET run_after = 2000000000")
    assert "Uolli (1991)" in client.get("/downloads").text
    client.post(f"/jobs/{jid}/now")
    j = conn.execute("SELECT payload, run_after FROM jobs WHERE id = ?", (jid,)).fetchone()
    assert json.loads(j["payload"])["now"] is True and j["run_after"] < 2_000_000_000
    client.post(f"/jobs/{jid}/cancel")
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "cancelled"
    assert conn.execute("SELECT status FROM site_items").fetchone()[0] == "new"
    assert client.post(f"/jobs/{jid}/now").status_code == 400

    with conn:
        conn.execute("UPDATE jobs SET status = 'failed', last_error = 'boom' WHERE id = ?", (jid,))
    assert "boom" in client.get("/downloads").text
    client.post(f"/jobs/{jid}/retry")
    row = conn.execute("SELECT status, attempts FROM jobs").fetchone()
    assert (row["status"], row["attempts"]) == ("queued", 0)


def test_other_dub_toggle_and_copy_page(web, tmp_path):
    client, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(808)
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health)
               VALUES (?, 'unknown', ?, 'site', 'ok')""",
            (tid, str(tmp_path / "s.mkv")),
        ).lastrowid
    page = client.get(f"/copies/{cid}")
    assert page.status_code == 200 and "Shrek" in page.text and "File missing" in page.text
    client.post(f"/titles/{tid}/other-dub", data={"want": "1", "next": f"/copies/{cid}"})
    assert conn.execute("SELECT count(*) FROM want_other_dub").fetchone()[0] == 1
    assert "Stop requesting another dub" in client.get(f"/copies/{cid}").text
    client.post(f"/titles/{tid}/other-dub", data={"next": "https://evil.example/"})
    assert conn.execute("SELECT count(*) FROM want_other_dub").fetchone()[0] == 0


def test_missing_page_and_retry(web):
    client, conn = web
    pid = add_post(conn, "3", "Hirushja", status="missing")
    assert "Hirushja" in client.get("/missing").text
    client.post(f"/site/{pid}/retry")
    assert conn.execute("SELECT status FROM site_items").fetchone()[0] == "queued"


@pytest.mark.parametrize(
    "ref",
    ["10020", "10020-beauty-and-the-beast", "https://www.themoviedb.org/movie/10020-beauty"],
)
def test_tmdb_id_slug_or_link(web, ref):
    client, conn = web
    pid = add_post(conn, "9", "Bisha", None, 1991)
    page = client.get(f"/match/site/{pid}", params={"q": ref})
    assert "Beauty and the Beast" in page.text and "Use this film" in page.text
    client.post(f"/match/site/{pid}", data={"tmdb_id": ref})
    assert conn.execute("SELECT title_id FROM site_items").fetchone()[0] is not None


def test_bad_tmdb_id_is_a_message_not_an_error(web):
    client, conn = web
    pid = add_post(conn, "9", "Bisha")
    r = client.post(f"/match/site/{pid}", data={"tmdb_id": "wall-e"})
    assert r.status_code == 200 and "isn&#39;t a TMDB ID" in r.text


def test_search_uses_year_box(web):
    client, conn = web
    pid = add_post(conn, "5", "Mbreti", "The Lion King", 2019)
    page = client.get(f"/match/site/{pid}", params={"q": "The Lion King", "year": "2019"})
    body = page.text.split("<main>")[1]
    assert body.index("(2019)") < body.index("(1994)")  # the post's year first
    page = client.get(f"/match/site/{pid}", params={"q": "The Lion King", "year": ""})
    assert 'name="year" value=""' in page.text


def test_tv_link_is_explained_not_matched(web):
    client, conn = web
    pid = add_post(conn, "16", "Njeriu-Merimangë", "Spider-Man: The Animated Series", 1994)
    link = "https://www.themoviedb.org/tv/888-spider-man"
    page = client.get(f"/match/site/{pid}", params={"q": link})
    assert "TV series" in page.text and "This one" not in page.text
    r = client.post(f"/match/site/{pid}", data={"tmdb_id": link})
    assert "TV series" in r.text
    assert conn.execute("SELECT title_id FROM site_items").fetchone()[0] is None
    assert conn.execute("SELECT count(*) FROM aliases WHERE source = 'user'").fetchone()[0] == 0


def test_id_field_previews_before_picking(web):
    client, conn = web
    pid = add_post(conn, "9", "Bisha")
    page = client.get(f"/match/site/{pid}")
    form = page.text.split("Look up by ID")[1].split("</form>")[0]
    assert 'method="get"' in form and 'name="q"' in form and "Look it up" in form


def test_review_archive_row_links_its_source_page(web):
    client, conn = web
    with conn:
        conn.execute(
            """INSERT INTO ref_titles (source, page, url, kind, animated, title_sq, title_en,
                   match, candidates)
               VALUES ('refcat', 'Monster Island', 'https://example.test/Monster_Island',
                       'movie', 1, 'Ishulli i Përbindëshave', 'Monster Island', 'review', '[]')"""
        )
    page = client.get("/review").text.split("Archive films")[-1]
    assert 'href="https://example.test/Monster_Island"' in page
    assert "refcat" in page


def test_missing_page_groups_by_what_you_own(web, settings):
    client, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(10020)
    folder = settings.media_root / "movies" / "Beauty and the Beast (1991) [tmdbid-10020]"
    folder.mkdir(parents=True)
    f = folder / "Beauty and the Beast (1991) [tmdbid-10020] - unknown.mkv"
    f.write_bytes(b"x")
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health)
               VALUES (?, 'unknown', ?, 'manual', 'ok')""",
            (tid, str(f)),
        ).lastrowid
        conn.execute(
            """INSERT INTO site_items (site, external_id, url, title_sq, year, status,
                   title_id, dub_label)
               VALUES ('catalog_only', 'b1', 'https://example.test/b1', 'E Bukura dhe Bisha', 1991,
                       'missing', ?, 'Jess Discographic')""",
            (tid,),
        )
    add_post(conn, "n1", "Diçka e re", status="missing")
    page = client.get("/missing").text
    none, rest = page.split("<h2>Unknown dub</h2>")
    assert "Diçka e re" in none and "E Bukura dhe Bisha" not in none
    assert "E Bukura dhe Bisha" in rest and "My copy is this dub" in rest
    r = client.post(f"/copies/{cid}/label", data={"label": "Jess Discographic", "next": "/missing"})
    assert r.url.path == "/missing" and "Label saved" in r.text
    assert conn.execute("SELECT dub_label FROM copies").fetchone()[0] == "Jess Discographic"
    assert "E Bukura dhe Bisha" not in client.get("/missing").text


def test_jobs_page_runs_a_job_now(web):
    client, conn = web
    r = client.get("/jobs")
    assert r.status_code == 200
    assert "TV guide" in r.text and "Nothing queued" in r.text

    # A queued repeat is brought forward, not doubled.
    jid = jobs.enqueue(conn, "epg", {"repeat": True}, delay_s=6 * 3600)
    assert "in 6 h 00 min" in client.get("/jobs").text
    r = client.post("/jobs/run", data={"type": "epg"})
    assert r.status_code == 200 and "TV guide is starting" in r.text
    q = "SELECT id, run_after - unixepoch() FROM jobs WHERE type = 'epg'"
    rows = conn.execute(q).fetchall()
    assert len(rows) == 1 and rows[0][0] == jid and rows[0][1] <= 1

    # With nothing queued, a run is queued.
    client.post("/jobs/run", data={"type": "cleanup"})
    row = conn.execute("SELECT payload, status FROM jobs WHERE type = 'cleanup'").fetchone()
    assert json.loads(row["payload"]) == {"repeat": True} and row["status"] == "queued"

    # A running job isn't started twice.
    with conn:
        conn.execute("UPDATE jobs SET status = 'running', started_at = unixepoch() WHERE id = ?",
                     (jid,))  # fmt: skip
    r = client.post("/jobs/run", data={"type": "epg"})
    assert "TV guide is running right now" in r.text
    assert conn.execute("SELECT count(*) FROM jobs WHERE type = 'epg'").fetchone()[0] == 1
    assert "<button disabled>Running</button>" in client.get("/jobs").text
    assert client.post("/jobs/run", data={"type": "fetch"}).status_code == 404


def test_delete_copy_moves_file_to_trash(web, settings):
    client, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(808)
    folder = settings.media_root / "movies" / "Shrek (2001) [tmdbid-808]"
    folder.mkdir(parents=True)
    film = folder / "Shrek (2001) [tmdbid-808] - unknown.mkv"
    for p in (film, film.with_suffix(".nfo"), folder / "poster.jpg"):
        p.write_bytes(b"x")
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health)
               VALUES (?, 'unknown', ?, 'iptv', 'ok')""",
            (tid, str(film)),
        ).lastrowid
    jid = jobs.enqueue(conn, "trim", {"copy_id": cid})

    assert "Move to trash" in client.get(f"/copies/{cid}").text
    r = client.post(f"/copies/{cid}/delete", follow_redirects=False)
    assert r.status_code == 303 and "Deleted" in unquote_plus(r.headers["location"])

    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 0
    assert conn.execute("SELECT status FROM jobs WHERE id = ?", (jid,)).fetchone()[0] == "cancelled"
    assert not folder.exists()  # only artwork was left, so the folder went too
    trash = settings.media_root / "trash"
    names = {p.name for p in trash.rglob("*") if p.is_file()}
    assert any(n.endswith(film.name) for n in names)
    assert any(n.endswith(".nfo") for n in names) and any(n.endswith("poster.jpg") for n in names)
    again = client.post(f"/copies/{cid}/delete", follow_redirects=False)
    assert "Already deleted" in unquote_plus(again.headers["location"])


def test_delete_copy_keeps_folder_with_another_copy(web, settings):
    client, conn = web
    tid = Matcher(conn, FakeTmdb()).from_tmdb(808)
    folder = settings.media_root / "movies" / "Shrek (2001) [tmdbid-808]"
    folder.mkdir(parents=True)
    a, b = folder / "Shrek - A.mkv", folder / "Shrek - B.mkv"
    for p in (a, b, folder / "poster.jpg"):
        p.write_bytes(b"x")
    with conn:
        ids = [
            conn.execute(
                """INSERT INTO copies (title_id, dub_label, path, source_kind, health)
                   VALUES (?, ?, ?, 'site', 'ok')""",
                (tid, label, str(p)),
            ).lastrowid
            for label, p in (("A", a), ("B", b))
        ]
    jid = jobs.enqueue(conn, "trim", {"copy_id": ids[0]})
    with conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (jid,))
    r = client.post(f"/copies/{ids[0]}/delete", follow_redirects=False)  # refused while busy
    assert "job is working" in unquote_plus(r.headers["location"]) and a.exists()

    client.post(f"/copies/{ids[1]}/delete")
    assert not b.exists() and a.exists() and (folder / "poster.jpg").exists()
    assert [r[0] for r in conn.execute("SELECT id FROM copies")] == [ids[0]]
