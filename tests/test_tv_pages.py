"""The Guide, Watch, Aired and Publish pages: paging, filters, and what they may never hide."""

import html
import json
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from aircheck import jobs, publish, streams
from tests.test_catalog import add_film
from tests.test_overview import add_slot, add_watch
from tests.test_web import web  # noqa: F401

LOGIN = "http://tv.example:8080/feed/demo-user/demo-pass/77.ts"
API = "http://tv.example:8080/list.m3u?username=demo-user&password=demo-pass"


def main(page) -> str:
    assert page.status_code == 200
    return html.unescape(page.text.split("<main>")[1].split("</main>")[0])


def section(text: str, head: str) -> str:
    return text.split(f"<h2>{head}</h2>")[1].split("</section>")[0]


# ---- addresses with a login ------------------------------------------------


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        (f"Client error '401' for url '{LOGIN}'\nMore", "'http://tv.example:8080/…'\nMore"),
        (f"{API}: refused", "http://tv.example:8080/…"),
        ("open rtmp://demo-user:demo-pass@tv.example/x failed", "rtmp://tv.example/… failed"),
        ("…me=x&password=demo-pass&action=get", "password=…&action=get"),
        ("ed/demo-user/demo-pass/77.ts: 403", "…/77.ts: 403"),
        ("/feed/demo-user/demo-pass/77.ts: 403", "…/77.ts: 403"),
        ("backup addresses: http://mirror.example:8080, ok", "http://mirror.example:8080, ok"),
    ],
)
def test_scrub(text, shown):
    out = streams.scrub(text)
    assert shown in out and "demo-pass" not in out and "demo-user" not in out
    assert streams.scrub(None) == ""


def test_no_page_shows_a_stream_login(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    wid = add_watch(conn, "Kids 1", "error")
    error = f"Kids 1 won't open: Client error '401 Unauthorized' for url '{LOGIN}' and {API}"
    add_slot(conn, "failed", "Humbur", now - 7200)
    add_slot(conn, "scheduled", "Mbreti", now + 7200)
    _, (cid,) = add_film(conn, "Zogu", ("Studio A", "ok", 720))
    with conn:
        conn.execute("UPDATE stream_watches SET note = ?, stream_url = ?", (error, LOGIN))
        conn.execute("UPDATE recordings SET note = ?", (error,))
        conn.execute(
            """INSERT INTO recording_tests (recording_id, channel, status, note)
               SELECT id, 'cufo', 'failed', ? FROM recordings WHERE status = 'scheduled'""",
            (error,),
        )
        conn.execute(
            """INSERT INTO watch_airings (watch_id, status, detected_title, started_at,
                   last_seen_at, note) VALUES (?, 'failed', 'Film', ?, ?, ?)""",
            (wid, now, now, error),
        )
        for type_, payload in (("publish", {"copy_id": cid}), ("fetch", {}), ("epg", {})):
            conn.execute(
                "INSERT INTO jobs (type, payload, status, last_error) VALUES (?, ?, 'failed', ?)",
                (type_, json.dumps(payload), error),
            )
    for url in ("/", "/watch", "/guide", "/publish", "/downloads", "/tracker", "/jobs"):
        page = client.get(url)
        assert page.status_code == 200 and "demo-" not in page.text, url
    assert "401 Unauthorized" in client.get("/watch").text  # the reason itself stays


def test_search_error_has_no_login(web, monkeypatch):  # noqa: F811
    client, conn = web
    add_watch(conn, "Kids 1", "streaming")

    def fail(*a, **k):
        raise RuntimeError(f"401 for url '{API}'")

    monkeypatch.setattr(streams, "search_live_streams", fail)
    r = client.get("/watch/search?source_id=1&q=kids")
    assert r.status_code == 502 and "demo-" not in r.text and "tv.example" in r.text


# ---- guide -----------------------------------------------------------------


def test_guide_never_hides_running_or_failed_recordings(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    for n in range(12):
        add_slot(conn, "recording", f"Live {n:02d}", now - 600 - n * 60)
        add_slot(conn, "failed", f"Lost {n:02d}", now - 90000 - n * 60)
        add_slot(conn, "scheduled", f"Next {n:02d}", now + 90000 + n * 60)
        add_slot(conn, "done", f"Done {n:02d}", now - 180000 - n * 60)
    for url in ("/guide", "/guide?q=zzz&ch=bang-bang&page=9&day=3&rec_page=2&scheduled_page=2"):
        recs = section(main(client.get(url)), "Recordings")
        always = recs.split("<details")[0]
        for n in range(12):
            assert f"Live {n:02d}" in always and f"Lost {n:02d}" in always
        assert re.findall(r"Next \d\d(?=</strong>)", always) == ["Next 00", "Next 01", "Next 02"]
    first = section(main(client.get("/guide")), "Recordings")
    assert "Later recordings · 9" in first and "Next 11" in first
    assert "Earlier recordings · 12" in first and "Done 02" in first and "Done 01" not in first
    second = client.get("/guide?rec_page=2").text
    assert "Done 01" in second and re.search(r'id="earlier" open', second)


def test_guide_pages_and_searches_the_schedule(web):  # noqa: F811
    client, conn = web
    tz = ZoneInfo(client.app.state.settings.tz)
    # Tomorrow at noon in the app's configured timezone, whatever the host TZ is.
    tomorrow = datetime.now(tz).replace(hour=12, minute=0, second=0, microsecond=0) + timedelta(
        days=1
    )
    start = int(tomorrow.timestamp())
    with conn:
        conn.executemany(
            """INSERT INTO epg_programmes (channel, provider, start, end, title, kind)
               VALUES ('cufo', 'xmltv', ?, ?, ?, 'movie')""",
            [(start + n * 60, start + n * 60 + 3600, f"Filmi {n:02d}") for n in range(31)]
            + [(start + 9000, start + 12600, "Çufo në det")],
        )
    first = main(client.get("/guide?day=1"))
    assert "1–30 of 32 programmes" in first and "Filmi 29" in first and "Filmi 30" not in first
    assert "Filmi 30" in main(client.get("/guide?day=1&page=2"))
    found = section(main(client.get("/guide?day=1&q=CUFO")), "Schedule")
    assert "Çufo në det" in found and "Filmi" not in found
    assert "No programmes match." in main(client.get("/guide?day=1&q=zzz"))
    # The buttons come back to this page of the list.
    assert 'name="back_to" value="/guide?day=1&page=2"' in main(client.get("/guide?day=1&page=2"))


def test_cancel_does_not_stop_a_recording_that_has_begun(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    add_slot(conn, "scheduled", "Mbreti", now + 7200)
    rid = conn.execute("SELECT id FROM recordings").fetchone()[0]
    page = main(client.get("/guide"))
    assert "It won’t be scheduled again automatically." in page
    assert 'name="was" value="scheduled"' in page
    with conn:
        conn.execute("UPDATE recordings SET status = 'recording', rec_start = ?", (now - 60,))
    r = client.post(f"/recordings/{rid}/cancel", data={"was": "scheduled"})
    assert "it has started recording" in r.text and 'role="alert"' in r.text
    assert conn.execute("SELECT note FROM recordings").fetchone()[0] is None
    # Stop, and the form as it was before, still stop it.
    assert "The part recorded so far will be filed." in main(client.get("/guide"))
    client.post(f"/recordings/{rid}/cancel", data={"was": "recording"})
    assert conn.execute("SELECT note FROM recordings").fetchone()[0] == "stopped by hand"


# ---- watch -----------------------------------------------------------------


def add_airing(conn, wid, title, start, status="skipped", **more):
    cols = {"watch_id": wid, "detected_title": title, "started_at": start, "status": status,
            "last_seen_at": start + 600, "kind": "movie", **more}  # fmt: skip
    with conn:
        return conn.execute(
            f"INSERT INTO watch_airings ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            list(cols.values()),
        ).lastrowid


def test_watch_errors_and_saves_stay_in_view(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    wids = [add_watch(conn, f"Kids {n:02d}", "streaming") for n in range(12)]
    with conn:
        conn.execute("UPDATE stream_watches SET status = 'error' WHERE id = ?", (wids[11],))
        conn.execute("UPDATE stream_watches SET auto_record = 0 WHERE id = ?", (wids[1],))
    kept = add_airing(conn, wids[11], "Asked", now - 900, "watching", keep_requested=1)
    ending = add_airing(conn, wids[10], "Ending", now - 800, "watching", ended_at=now)
    add_airing(conn, wids[0], "By itself", now - 700, "watching", wanted=1)
    add_airing(conn, wids[1], "Only seen", now - 600, "watching", wanted=1)
    for url in ("/watch", "/watch?q=zzz&state=paused", f"/watch?watch_id={wids[2]}&airing_page=9"):
        page = main(client.get(url))
        assert "Stream unavailable:</strong> Kids 11" in page, url
        saving = section(page, "Films being saved")
        assert all(t in saving for t in ("Asked", "Ending", "By itself")), url
        assert "Only seen" not in saving
        assert f"/watch/airings/{kept}/unsave" in saving
        assert f"/watch/airings/{ending}/" not in saving  # too late to change, as before
    first = main(client.get("/watch"))
    assert "1–10 of 12 channels" in first and 'id="watch-11"' not in first
    assert 'id="watch-11"' in main(client.get("/watch?page=2"))
    assert re.findall(r'<article class="channel" id="watch-(\d+)"', main(client.get("/watch?q=03")))
    assert "1 watch" not in first
    # Pausing asks first only when a film would be cut short.
    assert "Pause Kids 00? This can interrupt the film being saved." in first
    assert "Pause Kids 02?" not in first
    assert "Remove the watch for Kids 02? Monitoring will stop." in first


def test_paused_watch_is_not_called_streaming(web):  # noqa: F811
    client, conn = web
    add_watch(conn, "Kids 1", "streaming")
    with conn:
        conn.execute("UPDATE stream_watches SET enabled = 0")
    assert "Paused" in main(client.get("/watch?state=paused"))
    assert "No channels match" in main(client.get("/watch?state=streaming"))


def test_first_deadline_stands_above_the_channels(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    wid = add_watch(conn, "Kids 1", "streaming")
    with conn:  # kept 6 hours: these go in 1 to 5 hours, the last is gone
        for hours in (1, 5, 3, 7):
            conn.execute(
                "INSERT INTO watch_unknowns (watch_id, started_at, ended_at) VALUES (?, ?, ?)",
                (wid, now - hours * 3600, now),
            )
    page = main(client.get("/watch"))
    above = page.split('id="channels"')[0]
    first = conn.execute("SELECT id, started_at FROM watch_unknowns WHERE id = 2").fetchone()
    until = time.strftime("%H:%M", time.localtime(first["started_at"] + 6 * 3600))
    assert "3 unidentified films." in above and "The first can be saved until" in above
    assert until[3:] in above.split("until")[1]
    assert re.findall(r"/watch/unknown/(\d+)/save", page) == ["2", "3", "1"]


def test_watch_history_pages_and_scope(web):  # noqa: F811
    client, conn = web
    a, b = add_watch(conn, "Kids 1", "streaming"), add_watch(conn, "Kids 2", "streaming")
    for n in range(21):
        add_airing(conn, a, f"Filmi {n:02d}", 1000 * n)
    aid = add_airing(conn, b, "Other one", 500)
    page = main(client.get("/watch"))
    assert "Detected films · 22" in page and "Filmi 20" in page and "Filmi 00" not in page
    last = main(client.get("/watch?airing_page=2"))
    assert "Filmi 00" in last and "Other one" in last and "Filmi 20" not in last
    scoped = main(client.get(f"/watch?watch_id={b}"))
    assert "Detected films · 1<" in scoped and "Filmi" not in section(scoped, "History · Kids 2")
    # A form returns to the same place, and nowhere else.
    r = client.post(
        f"/watch/airings/{aid}/unsave", data={"next": "/watch?airing_page=2"},
        follow_redirects=False,
    )  # fmt: skip
    assert r.headers["location"].startswith("/watch?airing_page=2&msg=")
    r = client.post(
        f"/watch/{a}/toggle", data={"next": "https://evil.example/"}, follow_redirects=False
    )
    assert r.headers["location"].startswith("/watch?msg=Paused")


def test_vision_settings_open_when_needed(web, monkeypatch):  # noqa: F811
    from aircheck import openai_auth

    client, _ = web
    assert re.search(r'id="vision" open', client.get("/watch").text)
    status = {
        "connected": True, "email": "a@example.org", "model": "m1", "mode": "all",
        "available_models": ["m1", "m2"], "pending": None,
    }  # fmt: skip
    monkeypatch.setattr(openai_auth.OpenAIAuthStore, "status", lambda self: status)
    page = main(client.get("/watch"))
    assert "/watch/openai/config" in page and "Sign out of ChatGPT?" in page
    assert "/watch/openai/start" not in page
    status |= {"connected": False, "pending": {"auth_url": "https://auth.example/x"}}
    page = main(client.get("/watch"))
    assert "https://auth.example/x" in page and 'name="callback_url"' in page


# ---- aired -----------------------------------------------------------------


def test_aired_pages_filters_and_search(web):  # noqa: F811
    client, conn = web
    now = int(time.time())
    raw = json.dumps({"genres": ["animacion"]})
    with conn:
        conn.executemany(
            """INSERT INTO epg_programmes (channel, provider, start, end, title, year, kind,
                   show_key, raw) VALUES ('cufo', 'xmltv', ?, ?, ?, 1990, 'movie', ?, ?)""",
            [(now - n * 7200, now - n * 7200 + 3600, f"Filmi {n:02d}", f"f{n}", raw)
             for n in range(1, 42)]
            + [(now + 9000, now + 12600, "Çufo", "cufo", raw)],
        )  # fmt: skip
    first = main(client.get("/aired"))
    assert "1–40 of 42 titles" in first and "Filmi 40" in first and "Filmi 41" not in first
    second = main(client.get("/aired?page=2"))
    assert "Filmi 41" in second and "Çufo" in second and "Not aired yet" in second
    assert "1–1 of 1 title<" in main(client.get("/aired?q=cufo"))
    assert "No titles match these filters." in main(client.get("/aired?state=owned"))
    assert "42 titles" in main(client.get("/aired?state=unmatched&kind=film"))
    assert "Filmi 41" in main(client.get("/aired?sort=quiet"))


# ---- publish ---------------------------------------------------------------


def test_publish_pages_and_sorts(web):  # noqa: F811
    client, conn = web
    for n in range(41):
        add_film(conn, f"Filmi {n:02d}", ("Studio A", "ok", 480), year=2000 - n)
    add_film(conn, "Çufo", ("Studio Çela", "ok", 480), year=None)
    first = main(client.get("/publish?sort=title"))
    assert "1–40 of 42 copies" in first and "Çufo" in first and "Filmi 40" not in first
    assert "Filmi 40" in main(client.get("/publish?sort=title&page=2"))
    by_year = main(client.get("/publish?sort=year"))
    assert by_year.index("Filmi 40") < by_year.index("Filmi 39") and "Çufo" not in by_year
    assert "1–1 of 1 copy<" in main(client.get("/publish?q=cela"))
    assert 'name="next" value="/publish?sort=title&page=2"' in main(
        client.get("/publish?sort=title&page=2")
    )
    r = client.post(
        "/publish/batch", data={"count": "1", "next": "/publish?page=2"}, follow_redirects=False
    )
    assert r.headers["location"].startswith("/publish?page=2&msg=Queued+1")


def test_publish_asks_before_what_is_hard_to_undo(web):  # noqa: F811
    client, conn = web
    _, (a,) = add_film(conn, "Zogu", ("Studio A", "ok", 480))
    _, (b,) = add_film(conn, "Kali", ("Studio A", "ok", 480))
    with conn:
        conn.execute(
            """INSERT INTO published_copies (copy_id, r2_key, source_size, source_mtime_ns,
                   strategy, output_sha256, output_size) VALUES (?, 'v/1.mp4', 1, 1, 'c', '', 1)""",
            (a,),
        )
    page = main(client.get("/publish"))
    assert "Publish Zogu again? This replaces its published version." in page
    assert "Publish Kali again?" not in page
    options = re.findall(r'<option value="(1|5|10)"([^>]*)>', page)
    assert [(n, "data-confirm" in more) for n, more in options] == [
        ("1", False), ("5", True), ("10", True),
    ]  # fmt: skip
    clear = page.split('action="/publish/clear-queue"')[1].split("</form>")[0]
    assert "disabled" in clear
    publish.queue_copy(conn, b)
    clear = main(client.get("/publish")).split('action="/publish/clear-queue"')[1]
    assert "Cancel all 1 queued" in clear and "disabled" not in clear.split("</form>")[0]


def test_failed_publish_shows_beside_its_copy(web):  # noqa: F811
    client, conn = web
    _, (cid,) = add_film(conn, "Zogu", ("Studio A", "ok", 480))
    jid = jobs.enqueue(conn, "publish", {"copy_id": cid})
    with conn:
        conn.execute(
            "UPDATE jobs SET status = 'failed', last_error = 'bad <pix_fmt>' WHERE id = ?", (jid,)
        )
    page = client.get("/publish").text
    assert "1 failed job<" in page and "bad &lt;pix_fmt&gt;" in page
