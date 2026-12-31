"""Sources: a full address is on the page only when it was asked for, and an edit keeps what
it doesn't mention."""

import html
import re

import pytest
from fastapi.testclient import TestClient

from aircheck import db, streams
from aircheck.app import create_app

LINK = "http://u1:hunter2@h.example:8080/user1/list.m3u?password=hunter2"


@pytest.fixture
def web(settings, monkeypatch):
    def test(src, client=None, play=True):
        return streams.TestResult(ok=False, lines=[f"login failed: {src['m3u_url']}"])

    monkeypatch.setattr(streams, "test", test)
    with TestClient(create_app(settings)) as client:
        conn = db.connect(settings.db_path)
        with conn:
            conn.execute(
                """INSERT INTO iptv_sources (name, m3u_url, kind, max_connections, priority,
                       enabled, watch_only, backup_urls, checked_at, check_ok, check_note)
                   VALUES ('one', ?, 'm3u', 2, 1, 1, 1,
                           'http://u:hunter2@b1.example' || char(10) || 'http://b2.example',
                           1, 0, ?)""",
                (LINK, f"GET {LINK} failed"),
            )
            conn.execute(
                """INSERT INTO iptv_sources (name, m3u_url, kind, max_connections, priority)
                   VALUES ('two', '/lists/tuner.m3u', 'm3u', 1, 2)"""
            )
        yield client, conn
        conn.close()


def row(conn, name="one"):
    return conn.execute("SELECT * FROM iptv_sources WHERE name = ?", (name,)).fetchone()


def edit(client, **data):
    return client.post("/sources/1/edit", data={"name": "one", "priority": "1", **data})


def test_full_addresses_only_when_asked_for(web):
    client, _ = web
    for url in ("/sources", "/sources?open=1", "/sources?show=0", "/sources?state=failed",
                "/jobs", "/downloads"):  # fmt: skip
        r = client.get(url)
        assert r.status_code == 200
        assert "hunter2" not in r.text and "user1" not in r.text, url
    assert "http://h.example:8080/…" in client.get("/sources").text
    assert "/lists/tuner.m3u" in client.get("/sources").text  # a local path has no login
    r = client.get("/sources?show=1&sort=name")
    assert LINK in html.unescape(r.text)
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["referrer-policy"] == "no-referrer"
    # nothing on that page brings the addresses back by itself
    assert "show=1" not in html.unescape(r.text)
    assert 'name="back_to" value="/sources?sort=name"' in r.text
    assert "hunter2" not in client.post("/sources/1/test", follow_redirects=True).text


def test_edit_keeps_what_it_leaves_out(web):
    client, conn = web
    page = client.get("/sources").text
    shown = html.unescape(re.search(r"<textarea.*?>(.*?)</textarea>",
                                    page.split('id="source-1"')[1], re.S).group(1))  # fmt: skip
    assert shown == "http://b1.example\nhttp://b2.example"
    edit(client, enabled="1", watch_only="1", backups=shown)
    s = row(conn)
    assert s["m3u_url"] == LINK and s["enabled"] == s["watch_only"] == 1
    assert s["backup_urls"] == "http://u:hunter2@b1.example\nhttp://b2.example"
    edit(client, backups="http://b2.example")  # both boxes left empty
    s = row(conn)
    assert s["enabled"] == s["watch_only"] == 0 and s["backup_urls"] == "http://b2.example"
    edit(client, url="http://new.example/list.m3u")
    assert row(conn)["m3u_url"] == "http://new.example/list.m3u"


def test_a_refused_form_opens_again_without_its_address(web):
    client, conn = web
    r = client.post("/sources", data={
        "name": "one", "playlist": "http://s.example/hunter2/list.m3u", "max_connections": "3",
        "back_to": "/sources?sort=name",
    })  # fmt: skip
    url = str(r.url)
    assert "already a source called one" in r.text and "hunter2" not in url + r.text
    assert "s.example" not in url
    form = r.text.split('id="add"')[1].split("</form>")[0]
    assert form.startswith(" open") and 'value="one"' in form and 'value="3"' in form
    r = edit(client, backups="ftp://u:hunter2@h.example", back_to="/sources?sort=name")
    assert "Not saved" in r.text and "hunter2" not in str(r.url) + r.text
    assert '<details class="more" open><summary>Edit one' in r.text
    # a message, an open form or a revealed page isn't carried further
    assert "Not saved" not in client.get("/sources").text
    r = client.post("/sources/1/test", data={"back_to": "/sources?sort=name"},
                    follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith("/sources?sort=name&msg=")
    r = client.post("/sources/1/test", data={"back_to": "https://evil.example/"},
                    follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith("/sources?msg=")


def test_remove_asks_and_lists_filter(web):
    client, conn = web
    page = client.get("/sources").text
    assert "Remove one? Its streams will no longer be available for recording." in page
    assert "<strong>two</strong>" not in client.get("/sources?state=failed").text
    assert "<strong>one</strong>" not in client.get("/sources?q=TWO").text
    with conn:
        conn.execute("UPDATE iptv_sources SET enabled = 0 WHERE id = 1")
    page = client.get("/sources?state=off").text
    assert "</svg>Off</span>" in page and "<strong>two</strong>" not in page
