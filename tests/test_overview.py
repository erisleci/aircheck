import re
import time

import pytest

from aircheck import nav
from tests.test_catalog import add_film
from tests.test_web import web  # noqa: F401


def add_slot(conn, status, title, start, minutes=60, channel="cufo"):
    with conn:
        pid = conn.execute(
            """INSERT INTO epg_programmes (channel, provider, start, end, title, kind)
               VALUES (?, 'x', ?, ?, ?, 'movie')""",
            (channel, start, start + minutes * 60, title),
        ).lastrowid
        conn.execute(
            """INSERT INTO recordings (programme_id, status, decided_by, rec_start, rec_end)
               VALUES (?, ?, 'rule', ?, ?)""",
            (pid, status, start, start + minutes * 60),
        )


def add_watch(conn, name, status):
    with conn:
        sid = conn.execute(
            "INSERT INTO iptv_sources (name, kind, m3u_url) VALUES (?, 'm3u', 'http://x/')", (name,)
        ).lastrowid
        return conn.execute(
            """INSERT INTO stream_watches (source_id, channel_key, stream_name, stream_url, status)
               VALUES (?, ?, ?, 'http://user:secret@x/1', ?)""",
            (sid, name, name, status),
        ).lastrowid


def section(page, area):
    return page.text.split(f'class="area-{area}"')[1].split("</section>")[0]


def test_idle(web):  # noqa: F811
    client, _ = web
    page = client.get("/")
    assert "No recordings in progress." in section(page, "now")
    assert "Nothing needs a decision." in section(page, "decisions")
    assert "No recordings scheduled." in section(page, "coming")
    assert "Nothing queued" in section(page, "process")
    assert "No channels are watched." in section(page, "channels")
    assert "area-issues" not in page.text  # nothing wrong takes no room


def test_recording_in_progress_and_next(web, settings):  # noqa: F811
    client, conn = web
    now = int(time.time())
    add_slot(conn, "recording", "Çufo", now - 1800)
    add_slot(conn, "scheduled", "Mbreti", now + 7200)
    folder = settings.captures_dir / "cufo"
    folder.mkdir(parents=True)
    (folder / f"{now - 600}.ts").write_bytes(b"x" * 2_000_000)
    (folder / f"{now - 9000}.ts").write_bytes(b"x" * 1_000_000)  # an earlier recording's
    page = client.get("/")
    live = section(page, "now")
    assert "Çufo" in live and 'value="50"' in live and "2 MB so far" in live
    assert "Mbreti" in section(page, "coming")
    assert "recording now" in page.text


def test_problems(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    with conn:
        conn.execute("INSERT INTO jobs (type, status) VALUES ('fetch', 'failed')")
        conn.execute("INSERT INTO jobs (type, status) VALUES ('publish', 'failed')")
        conn.execute("INSERT INTO jobs (type, status) VALUES ('publish_upload', 'failed')")
    add_watch(conn, "Kids 1", "error")
    add_watch(conn, "Kids 2", "streaming")
    add_slot(conn, "failed", "Humbur", now - 7200)
    page = client.get("/")
    issues = section(page, "issues")
    assert "2 publishing · 1 download" in issues
    assert "Channel offline" in issues and "Kids 1" in issues and "Kids 2" not in issues
    assert "Humbur" in issues
    assert "1 streaming" in section(page, "channels")
    assert "secret" not in page.text
    # The same numbers stand in the navigation.
    assert '3<span class="aloud"> failed jobs' in page.text
    # A failed recording is news for two days.
    with conn:
        conn.execute("UPDATE recordings SET updated_at = ?", (now - 3 * 86400,))
    assert "Humbur" not in client.get("/").text


def test_decisions_leave_out_what_is_done(web):  # noqa: F811
    client, conn = web
    _, (cid,) = add_film(conn, "Zogu", ("Studio A", "ok", 720))
    with conn:
        conn.execute("UPDATE copies SET needs_trim = 1 WHERE id = ?", (cid,))
        conn.execute(
            """INSERT INTO copies (path, source_kind) VALUES ('/nowhere/x.mkv', 'manual')"""
        )
    watch = add_watch(conn, "Kids 1", "streaming")
    now = int(time.time())
    with conn:
        conn.executemany(
            "INSERT INTO watch_unknowns (watch_id, started_at, ended_at) VALUES (?, ?, ?)",
            # The second one's recording is deleted already (kept 6 hours).
            [(watch, now - 3600, now), (watch, now - 7 * 3600, now - 6 * 3600)],
        )
    decisions = section(client.get("/"), "decisions")
    names = re.findall(r"<strong>([^<]+)</strong>", decisions)
    assert names == ["Name unidentified films", "Match films", "Trim recordings"]
    assert "First one is gone at" in decisions and "1 file" in decisions
    assert re.findall(r'class="number">(\d+)<', decisions) == ["1", "1", "1"]


@pytest.mark.parametrize("cookie", [None, "dark", "", "Light", 'light"><script>'])
def test_dark_unless_light_was_chosen(web, cookie):  # noqa: F811
    client, _ = web
    headers = {} if cookie is None else {"cookie": f"theme={cookie}"}
    page = client.get("/catalog", headers=headers).text
    assert "data-theme" not in page and 'name="color-scheme" content="dark"' in page
    assert "Light mode" in page and "Dark mode" not in page


def test_theme_switch(web):  # noqa: F811
    client, _ = web
    page = client.post("/theme", data={"theme": "light", "next": "/catalog?page=2"})
    assert str(page.url).endswith("/catalog?page=2")
    assert '<html lang="en" data-theme="light">' in page.text
    assert 'name="color-scheme" content="light"' in page.text and "Dark mode" in page.text
    assert "data-theme" not in client.post("/theme", data={"theme": "dark"}).text
    r = client.post("/theme", data={"theme": "x", "next": "//evil.example"}, follow_redirects=False)
    assert r.headers["location"] == "/" and "theme=dark" in r.headers["set-cookie"]


def test_static_files_are_versioned(web):  # noqa: F811
    client, _ = web
    page = client.get("/").text
    for name, kind in (("app.css", "text/css"), ("app.js", "javascript")):
        url = re.search(rf'"(/static/{name}\?v=[0-9a-f]{{10}})"', page)[1]
        r = client.get(url)
        assert r.status_code == 200 and kind in r.headers["content-type"]
        for font in re.findall(r'url\("?([^")]+\.woff2)', r.text):
            assert client.get(f"/static/{font}").status_code == 200, font
        assert "prefers-color-scheme" not in r.text


def test_every_navigation_entry_opens(web):  # noqa: F811
    client, _ = web
    for group in nav.GROUPS:
        for item in group.items:
            page = client.get(item.url)
            assert page.status_code == 200, item.url
            assert nav.find(item.url) == (group, item)
            assert f'href="{item.url}" aria-current="page"' in page.text, item.url
    assert nav.find("/copies/3")[1].label == "Catalog" and nav.find("/voices") == (None, None)
