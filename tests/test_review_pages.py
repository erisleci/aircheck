"""The review queues (Matches, Trim, Episodes, Voices): a decision opens the next item that
still waits, with the filters kept, and nothing is skipped or shown twice."""

import html
import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from aircheck import jobs, trim, voice
from aircheck.listing import Queue, query_of, with_query
from tests.test_catalog import add_film
from tests.test_tv_pages import main
from tests.test_web import add_post, web  # noqa: F401

# ---- the queue itself ------------------------------------------------------


def test_queue_goes_on_from_an_item_that_left():
    q = Queue([("a", True), ("b", False), ("c", False), ("d", True)], "b")
    assert (q.left, q.previous, q.next) == (2, "a", "d")
    assert q.rest() == ["c", "d"] and q.page_of(2) == 1
    # gone altogether: from the one that came after it, that one included
    q = Queue([("a", True), ("c", False), ("d", True)], "b")
    assert q.next is None and q.rest("c") == ["c", "d"] and q.first(q.rest("c")) == "d"
    assert q.rest("x") == [] and q.first() == "a"


def test_addresses_repeat_a_field():
    url = with_query("/episodes/3?at=1", episode=[4, 5], at=None)
    assert url == "/episodes/3?episode=4&episode=5"
    assert query_of("/voice?tab=actors&q=") == {"tab": "actors", "q": ""}


# ---- helpers ---------------------------------------------------------------


def fields(text: str, action: str) -> dict:
    """The hidden fields of the form with this action."""
    form = re.search(rf'<form[^>]*action="{re.escape(action)}".*?</form>', text, re.S)
    assert form, f"no form for {action}"
    tags = re.findall(r"<input[^>]*type=\"hidden\"[^>]*>", form.group())
    return {
        re.search(r'name="([^"]*)"', t).group(1): html.unescape(
            re.search(r'value="([^"]*)"', t).group(1)
        )
        for t in tags
    }


def send(client, page: str, action: str, **more):
    """Press a form's button on a page that may be old by now; where it leads."""
    r = client.post(action, data={**fields(page, action), **more}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return r.headers["location"]


def said(url: str) -> str:
    return parse_qs(urlsplit(url).query)["msg"][0]


def opened(url: str) -> str | None:
    return parse_qs(urlsplit(url).query).get("open", [None])[0]


def left(text: str) -> int:
    return int(re.search(r"(\d+) left", text).group(1))


# ---- voices ----------------------------------------------------------------


@pytest.fixture
def voices(web):  # noqa: F811
    """add(name, prob): a voice to review; its id."""
    client, conn = web
    _, (cid,) = add_film(conn, "Mbreti", ("Studio A", "ok", 720), title_en="The King")

    def add(name: str, prob: float, copy=cid) -> str:
        with conn:
            pid = conn.execute(
                "INSERT INTO ref_people (source, page, name) VALUES ('x', ?, ?)", (name, name)
            ).lastrowid
            n = conn.execute(
                """INSERT INTO voice_predictions (copy_id, person_id, model, cluster_idx,
                       raw_score, asnorm, margin, speech_s, intra_cos, prob, status)
                   VALUES (?, ?, 'ensemble', ?, .7, 4, .1, 40, .7, ?, 'suggested')""",
                (copy, pid, pid, prob),
            ).lastrowid
        return str(n)

    return client, conn, add


def actor(text: str) -> str:
    return re.search(r'href="/archive/person/\d+">([^<]+)</a><small>', text).group(1)


def test_voices_one_after_the_other_in_order_with_equal_scores(voices):
    client, _, add = voices
    ids = [add(f"A{n:02}", 0.9 if n % 3 else 0.8) for n in range(45)]  # more than two pages
    for sort in ("desc", "asc"):
        order = sorted(range(45), key=lambda n: ((n % 3 == 0) == (sort == "desc"), n))
        url, seen = f"/voice?tab=actors&sort={sort}", []
        while True:
            page = main(client.get(url))
            now = actor(page)
            assert left(page) == 45 - len(seen)
            n = int(now[1:])
            seen.append(n)
            url = send(client, page, f"/voice/predictions/{ids[n]}/accept")
            assert query_of(url)["sort"] == sort and f"Confirmed A{n:02} in" in said(url)
            if opened(url) is None:
                break
        assert seen == order
        assert "Nothing else is waiting." in said(url)
        assert "No voices to review." in main(client.get(url))
        for i in ids:
            client.post(f"/voice/predictions/{i}/reset")


def test_voices_every_one_can_be_reached(voices):
    client, _, add = voices
    for n in range(205):
        add(f"A{n:03}", 0.5 + n / 1000)
    first = main(client.get("/voice?tab=actors"))
    assert left(first) == 205 and first.count("<audio") <= 2
    names = set()
    for n in range(1, 12):
        page = main(client.get(f"/voice?tab=actors&view=list&page={n}"))
        names |= set(re.findall(r">(A\d{3})</a>", page))
        assert "<audio" not in page
    assert len(names) == 205
    last = main(client.get("/voice?tab=actors&view=list&page=11"))
    assert "201–205 of 205 voices" in last


def test_voices_last_one_with_others_passed_over(voices):
    client, _, add = voices
    ids = [add(f"A{n}", 0.9 - n / 10) for n in range(3)]
    page = main(client.get(f"/voice?tab=actors&open={ids[2]}"))
    assert 'rel="next"' not in page and f"open={ids[1]}" in page
    url = send(client, page, f"/voice/predictions/{ids[2]}/reject")
    assert "2 you passed over still wait" in said(url) and query_of(url)["view"] == "list"
    page = main(client.get(url))
    assert "A0" in page and "A1" in page and "A2</a>" not in page


def test_voices_two_tabs_on_the_same_queue(voices):
    client, conn, add = voices
    ids = [add(f"A{n}", 0.9 - n / 10) for n in range(5)]
    status = lambda i: conn.execute(  # noqa: E731
        "SELECT status FROM voice_predictions WHERE id = ?", (i,)
    ).fetchone()[0]
    page = other = main(client.get("/voice?tab=actors"))
    url = send(client, page, f"/voice/predictions/{ids[0]}/accept")
    assert opened(url) == ids[1]
    url = send(client, main(client.get(url)), f"/voice/predictions/{ids[1]}/accept")
    assert opened(url) == ids[2]
    # The other tab still shows the first: its answer changes nothing, and it catches up.
    url = send(client, other, f"/voice/predictions/{ids[0]}/reject")
    assert "nothing changed" in said(url) and opened(url) == ids[2]
    assert status(ids[0]) == "accepted"
    # A link to one decided meanwhile opens the next, and says so.
    page = main(client.get(f"/voice?tab=actors&open={ids[1]}"))
    assert actor(page) == "A2" and "already been reviewed" in page
    # A suggestion that new scores took away: on to the one that came after it.
    page = main(client.get(f"/voice?tab=actors&open={ids[3]}"))
    with conn:
        conn.execute("DELETE FROM voice_predictions WHERE id = ?", (ids[3],))
    url = send(client, page, f"/voice/predictions/{ids[3]}/accept")
    assert "nothing changed" in said(url) and opened(url) == ids[4]


def test_voices_filter_is_kept(voices):
    client, conn, add = voices
    _, (other,) = add_film(conn, "Dhelpra", ("Studio A", "ok", 720))
    a, b = add("Çela", 0.9), add("Bora", 0.8)
    c = add("Cela", 0.7, other)
    page = main(client.get("/voice?tab=actors&q=CELA"))
    assert left(page) == 2 and actor(page) == "Çela"
    url = send(client, page, f"/voice/predictions/{a}/accept")
    assert opened(url) == c and query_of(url)["q"] == "CELA"
    # one film's voices, from its page
    page = main(client.get(f"/voice?tab=actors&copy_id={other}"))
    assert left(page) == 1 and actor(page) == "Cela" and f'href="/copies/{other}"' in page
    assert f"/voice/predictions/{b}/" not in page


def test_voices_history_stays_on_its_page(voices):
    client, _, add = voices
    ids = [add(f"A{n:02}", 0.9 - n / 100) for n in range(25)]
    for i in ids:
        client.post(f"/voice/predictions/{i}/accept")
    page = main(client.get("/voice?tab=applied&page=2"))
    url = send(client, page, f"/voice/predictions/{ids[22]}/reset")
    assert query_of(url)["page"] == "2" and query_of(url)["tab"] == "applied"


def add_check(conn, cid, studio, prob) -> str:
    with conn:
        rt = conn.execute(
            """INSERT INTO ref_titles (source, page, kind, animated, title_en, match)
               VALUES ('x', ?, 'movie', 1, 'F', 'matched')""",
            (f"{cid}-{studio}",),
        ).lastrowid
        dub = conn.execute(
            "INSERT INTO ref_dubs (ref_title_id, position, studio) VALUES (?, 0, ?)", (rt, studio)
        ).lastrowid
        return str(
            conn.execute(
                """INSERT INTO voice_dub_checks (copy_id, dub_id, studio, score, matched_n,
                       enrolled_n, cast_n, prob, status) VALUES (?, ?, ?, .8, 3, 4, 6, ?,
                       'suggested')""",
                (cid, dub, studio, prob),
            ).lastrowid
        )


def test_dub_checks_that_leave_by_themselves_are_not_opened(web):  # noqa: F811
    client, conn = web
    _, (one,) = add_film(conn, "Një", ("unknown", "ok", 720))
    _, (two,) = add_film(conn, "Dy", ("unknown", "ok", 720))
    a = add_check(conn, one, "Studio A", 0.9)
    b = add_check(conn, one, "Studio B", 0.8)  # turned down when a is confirmed
    c = add_check(conn, two, "Studio A", 0.7)
    page = main(client.get("/voice"))
    assert left(page) == 3 and "Label now" in page and f"open={b}" in page
    url = send(client, page, f"/voice/dubs/{a}/accept")
    assert opened(url) == c and left(main(client.get(url))) == 1
    url = send(client, main(client.get(url)), f"/voice/dubs/{c}/reject")
    assert "No dub checks left." in main(client.get(url))


# ---- trim ------------------------------------------------------------------


@pytest.fixture
def recordings(web, tmp_path):  # noqa: F811
    """Copy ids of three recordings that wait for a trim, the newest first."""
    client, conn = web
    ids = []
    for n in range(3):
        path = tmp_path / f"Film {n}.mkv"
        path.touch()
        with conn:
            ids.append(
                conn.execute(
                    """INSERT INTO copies (path, duration_s, source_kind, health, needs_trim,
                           added_at) VALUES (?, 4000, 'iptv', 'ok', 1, 1000)""",  # added together
                    (str(path),),
                ).lastrowid
            )
    return client, conn, ids[::-1]


def test_trim_goes_on_and_keeps_the_sort(recordings):
    client, conn, (c, b, a) = recordings
    page = main(client.get("/trim?sort=oldest"))
    assert page.index("Film 0") < page.index("Film 2") and "3 left" in page
    url = html.unescape(re.search(r'href="([^"]*)">Start review', page).group(1))
    assert urlsplit(url).path == f"/trim/{a}"
    page = main(client.get(url))
    url = send(client, page, f"/trim/{a}", start="0:01:00", end="1:00:00")
    assert urlsplit(url).path == f"/trim/{b}" and query_of(url)["back_to"] == "/trim?sort=oldest"
    assert said(url) == "Trim queued: keep 0:01:00 to 1:00:00 of Film 0."
    # a wrong time stays on the item, with what was typed
    page = main(client.get(url))
    assert left(page) == 2
    url = send(client, page, f"/trim/{b}", start="0:01:00", end="abc")
    assert urlsplit(url).path == f"/trim/{b}"
    page = main(client.get(url))
    assert 'value="abc"' in page and 'aria-invalid="true"' in page and left(page) == 2
    url = send(client, page, f"/trim/{b}/skip")
    assert urlsplit(url).path == f"/trim/{c}"
    # the last one: back to the list, which still shows the queued cut
    url = send(client, main(client.get(url)), f"/trim/{c}/skip")
    assert url.startswith("/trim?sort=oldest&msg=") and "Nothing else is waiting." in said(url)
    page = main(client.get(url))
    assert "Trim queued" in page and "Start review" not in page
    assert conn.execute("SELECT count(*) FROM copies WHERE needs_trim = 1").fetchone()[0] == 1


def test_trim_by_a_job_meanwhile_is_not_cut_again(recordings):
    client, conn, (c, b, _) = recordings
    for origin in ("/trim", f"/copies/{c}"):
        with conn:
            conn.execute("UPDATE copies SET needs_trim = 1 WHERE id = ?", (c,))
        page = main(client.get(f"/trim/{c}", params={"back_to": origin}))
        with conn:  # auto-trim cut it while the page was open
            conn.execute("UPDATE copies SET needs_trim = 0 WHERE id = ?", (c,))
        url = send(client, page, f"/trim/{c}", start="0:01:00", end="1:00:00")
        assert "nothing changed" in said(url) and not trim.pending(conn)
        assert urlsplit(url).path == (f"/trim/{b}" if origin == "/trim" else origin)


def test_trim_moves_the_frames_and_keeps_typed_times(recordings):
    client, _, (c, *_) = recordings
    ask = {"start": "0:10:00", "end": "50:00", "sc": 600, "ss": 30, "ec": 3000, "es": 60}
    page = lambda **more: main(client.get(f"/trim/{c}", params={**ask, **more}))  # noqa: E731
    centre = lambda text, k: float(re.search(rf'name="{k}" value="([^"]*)"', text).group(1))  # noqa: E731
    for how, sc, ss in (
        ("start-earlier", 360, 30), ("start-later", 840, 30), ("start-in", 600, 6),
        ("start-out", 600, 120), ("end-later", 600, 30),
    ):  # fmt: skip
        text = page(move=how)
        assert (centre(text, "sc"), centre(text, "ss")) == (sc, ss), how
        assert 'value="0:10:00"' in text and 'value="50:00"' in text
    text = page(move="show", start="0:20:00")
    assert centre(text, "sc") == 1200 and centre(text, "ec") == 3000
    # at either end of the file the first press already shows other frames
    assert centre(page(sc=0, move="start-later"), "sc") == 480
    assert centre(page(ec=4000, move="end-earlier"), "ec") == 3040
    assert centre(page(sc=0, move="start-earlier"), "sc") == 240  # nothing before it
    # a frame picked without a script
    assert 'name="start" value="0:07:30"' in page(pick="start-450.0")
    # Enter in a time presses the form's first button, which must not queue a cut
    form = text[text.index('id="trim"') :]
    assert 'formmethod="get"' in re.search(r"<button[^>]*>", form).group()


def test_trim_from_the_film_page_returns_there(web, tmp_path):  # noqa: F811
    client, conn = web
    _, (cid,) = add_film(conn, "Zogu", ("Studio A", "ok", 720))
    with conn:
        conn.execute("UPDATE copies SET needs_trim = 1, duration_s = 4000 WHERE id = ?", (cid,))
    film = f"/copies/{cid}?back_to=/catalog?q%3Dzogu"
    page = main(client.get(film))
    for path in (f"/trim/{cid}", f"/match/copy/{cid}"):
        url = html.unescape(re.search(rf'href="({path}\?[^"]*)"', page).group(1))
        there = main(client.get(url))
        assert "Film details" in there and " left<" not in there
        assert query_of(url)["back_to"].startswith(f"/copies/{cid}?back_to=")
    url = send(client, main(client.get(f"/trim/{cid}", params={"back_to": film})),
               f"/trim/{cid}/skip")  # fmt: skip
    assert url.startswith(f"/copies/{cid}?back_to=%2Fcatalog%3Fq%3Dzogu&msg=")
    # and never to another site
    url = client.post(f"/trim/{cid}/skip", data={"back_to": "https://evil.example/"},
                      follow_redirects=False).headers["location"]  # fmt: skip
    assert url.startswith("/trim?msg=")


def test_trim_list_filters(recordings):
    client, conn, (c, b, a) = recordings
    trim.queue(conn, a, 60, 3000)
    jid = trim.queue(conn, b, 60, 3000)
    with conn:
        conn.execute("UPDATE jobs SET status = 'failed', last_error = 'boom' WHERE id = ?", (jid,))
    for state, names in (("ready", [2]), ("queued", [0]), ("failed", [1]), ("bogus", [2, 1, 0])):
        page = main(client.get(f"/trim?state={state}"))
        assert [n for n in (2, 1, 0) if f"Film {n}</a>" in page] == names, state
    assert "2 left" in main(client.get("/trim"))  # a failed cut waits for a decision again


# ---- episodes --------------------------------------------------------------


@pytest.fixture
def airings(web, settings):  # noqa: F811
    client, conn = web
    settings.media_root.mkdir(parents=True, exist_ok=True)
    with conn:
        show = conn.execute(
            "INSERT INTO titles (kind, title_en, year) VALUES ('show', 'Toy Garage', 2002)"
        ).lastrowid
        eps = [
            conn.execute(
                """INSERT INTO titles (kind, parent_id, season, episode, title_en)
                   VALUES ('episode', ?, 1, ?, ?)""",
                (show, n, f"Part {n}"),
            ).lastrowid
            for n in (1, 2, 3)
        ]
        ids = []
        for n in range(3):
            path = settings.media_root / "unsorted" / "shows" / f"2026-12-2{n} 0810.mkv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            ids.append(
                conn.execute(
                    """INSERT INTO copies (title_id, path, duration_s, source_kind, health,
                           needs_episode, added_at) VALUES (?, ?, 700, 'iptv', 'ok', 1, ?)""",
                    (show, str(path), 1000 + n),
                ).lastrowid
            )
    return client, conn, eps, ids[::-1]


def test_episodes_file_discard_and_go_on(airings):
    client, conn, eps, (c, b, a) = airings
    origin = {"back_to": "/episodes?sort=newest"}
    page = other = main(client.get(f"/episodes/{c}", params=origin))
    assert left(page) == 3
    # nothing ticked, or episodes that don't follow each other: the item stays, ticks too
    url = send(client, page, f"/episodes/{c}", episode=[str(eps[0]), str(eps[2])])
    assert urlsplit(url).path == f"/episodes/{c}"
    page = main(client.get(url))
    assert page.count(" checked>") == 2 and "follow each other" in page
    url = send(client, page, f"/episodes/{c}", episode=[str(eps[0])])
    assert urlsplit(url).path == f"/episodes/{b}" and "Filed as" in said(url)
    # discarding removes the copy; the other tab, still on it, moves on all the same
    page = main(client.get(f"/episodes/{b}", params=origin))
    url = send(client, page, f"/episodes/{b}/discard", why="other")
    assert urlsplit(url).path == f"/episodes/{a}"
    assert conn.execute("SELECT 1 FROM copies WHERE id = ?", (b,)).fetchone() is None
    url = send(client, page, f"/episodes/{b}", episode=[str(eps[1])])
    assert urlsplit(url).path == f"/episodes/{a}" and "nothing changed" in said(url)
    url = send(client, other, f"/episodes/{c}", episode=[str(eps[1])])
    assert urlsplit(url).path == f"/episodes/{a}" and "nothing changed" in said(url)
    # an old link to it leads back to the list
    r = client.get(f"/episodes/{b}", params=origin, follow_redirects=False)
    assert r.headers["location"].startswith("/episodes?sort=newest&msg=")
    assert client.get(f"/episodes/{b}").status_code == 404


def test_episodes_ticks_survive_another_frame(airings):
    client, _, eps, (c, *_) = airings
    q = {"at": "300.0", "ticked": "1", "episode": [str(eps[0]), str(eps[1])]}
    page = main(client.get(f"/episodes/{c}", params=q))
    assert re.findall(r'value="(\d+)" checked', page) == [str(e) for e in eps[:2]]
    assert 'name="at" value="300.0"' in page and "2 selected" in page
    # Enter on a tick presses the form's first button: a frame, not "File"
    form = page[page.index('id="identify"') :]
    assert 'formmethod="get"' in re.search(r"<button (?!type=\"button\")[^>]*>", form).group()


# ---- matches ---------------------------------------------------------------


def test_matches_go_on_across_groups_and_leave_out_what_is_being_filed(web, tmp_path):  # noqa: F811
    client, conn = web
    review = json.dumps({"candidates": [{"tmdb_id": 10020, "title": "Beauty", "year": 1991}]})
    with conn:
        copies = [
            conn.execute(
                """INSERT INTO copies (dub_label, path, source_kind, health, review)
                   VALUES ('unknown', ?, 'manual', 'ok', ?)""",
                (str(tmp_path / f"u{n}.mkv"), review),
            ).lastrowid
            for n in (1, 2)
        ]
        ref = conn.execute(
            """INSERT INTO ref_titles (source, page, kind, animated, title_en, match, candidates)
               VALUES ('x', 'p', 'movie', 1, 'Zog', 'review', '[]')"""
        ).lastrowid
    post = add_post(conn, "9", "Bisha", "Beauty and the Beast")
    page = main(client.get("/review"))
    assert "4 left" in page and page.index("u1.mkv") < page.index("Bisha") < page.index("Zog")
    page = other = main(client.get(f"/match/copy/{copies[0]}?back_to=/review"))
    url = send(client, page, f"/match/copy/{copies[0]}", tmdb_id="10020")
    assert urlsplit(url).path == f"/match/copy/{copies[1]}"
    assert "3 left" in main(client.get("/review"))
    # a TMDB failure keeps the item
    page = main(client.get(url))
    url = send(client, page, f"/match/copy/{copies[1]}", tmdb_id="999999")
    assert urlsplit(url).path == f"/match/copy/{copies[1]}" and "Could not load" in said(url)
    url = send(client, page, f"/match/copy/{copies[1]}", tmdb_id="10020")
    assert urlsplit(url).path == f"/match/site/{post}"
    # the first file is on its way: a second pick from an old tab doesn't file it again
    url = send(client, other, f"/match/copy/{copies[0]}", tmdb_id="808")
    assert "nothing changed" in said(url) and urlsplit(url).path == f"/match/site/{post}"
    assert conn.execute("SELECT count(*) FROM jobs WHERE type = 'refile'").fetchone()[0] == 2
    page = main(client.get(url))
    assert 'data-confirm="Skip Bisha?' in page
    url = send(client, page, f"/site/{post}/skip")
    assert urlsplit(url).path == f"/match/ref/{ref}"
    url = send(client, main(client.get(url)), f"/ref/{ref}/skip")
    assert url.startswith("/review?msg=") and "Nothing else is waiting." in said(url)


def test_match_filters_paging_and_a_list_decision_stays(web):  # noqa: F811
    client, conn = web
    ids = [add_post(conn, str(n), f"Film {n:02}", year=1990 - n) for n in range(25)]
    assert "1–20 of 25 items" in main(client.get("/review"))
    page = main(client.get("/review?sort=title&page=2"))
    assert "Film 20" in page and "Film 19" not in page
    url = send(client, page, f"/site/{ids[20]}/skip")
    assert query_of(url)["page"] == "2" and query_of(url)["sort"] == "title"
    # over the edge of a page
    page = main(client.get(f"/match/site/{ids[19]}?back_to=/review?sort%3Dtitle"))
    url = send(client, page, f"/site/{ids[19]}/skip")
    assert urlsplit(url).path == f"/match/site/{ids[21]}"
    assert f"/review?sort=title#item-site-{ids[21]}" in html.unescape(main(client.get(url)))
    url = f"/match/site/{ids[22]}?back_to=/review?sort%3Dtitle"  # first of the second page now
    assert f"/review?sort=title&page=2#item-site-{ids[22]}" in html.unescape(main(client.get(url)))
    assert "No results for “zzz”" in main(client.get("/review?q=zzz"))


def test_match_without_an_answer_from_tmdb(web):  # noqa: F811
    client, conn = web
    pid = add_post(conn, "9", "Bisha", "Beauty and the Beast")
    tmdb = client.app.state.tmdb

    def down(*_a, **_k):
        raise OSError("unreachable")

    tmdb.search_movie = down
    page = main(client.get(f"/match/site/{pid}"))
    assert "TMDB didn't answer" in page and "No films found" not in page
    client.app.state.tmdb = None
    page = main(client.get(f"/match/site/{pid}"))
    assert "can't be looked up" in page and "Look up by ID" not in page


# ---- what asks first -------------------------------------------------------


def test_only_what_is_hard_to_undo_asks(airings, recordings):
    client, conn, _, (ep, *_) = airings
    _, _, (tr, *_) = recordings
    page = main(client.get(f"/episodes/{ep}"))
    assert page.count("data-confirm=") == 2 and 'value="have"' in page
    page = main(client.get(f"/trim/{tr}"))
    assert "data-confirm" not in page and "The original goes to trash" in page
    with conn:
        conn.execute("UPDATE copies SET needs_trim = 0 WHERE id = ?", (tr,))
        conn.execute(
            """INSERT INTO auto_trims (copy_id, status, start_s, end_s, detail)
               VALUES (?, 'applied', 30, 200, 'x')""",
            (tr,),
        )
    page = main(client.get("/trim?tab=automatic"))
    assert "Replace the cut of Film 2 with the original?" in page


def test_a_running_cut_cannot_be_changed(recordings):
    client, conn, (c, *_) = recordings
    jid = trim.queue(conn, c, 60, 3000)
    with conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (jid,))
    page = main(client.get(f"/trim/{c}"))
    assert "being trimmed right now" in page
    assert re.search(r'<button class="primary"[^>]* disabled>Queue trim', page)
    assert jobs.pending(conn, "trim", "copy_id", c)


def test_voice_actors_pages(voices):
    client, conn, add = voices
    for n in range(35):
        add(f"A{n:02}", 0.9)
    with conn:
        conn.execute(
            """INSERT INTO voice_actors (person_id, model, n_films, speech_s, quality, embedding,
                   asnorm_mu, asnorm_sd)
               SELECT id, 'ensemble', id % 4, 100, .8, x'00', .2, .1 FROM ref_people"""
        )
    page = main(client.get("/voice/actors?sort=name&page=2"))
    assert "31–35 of 35 actors" in page and "A30" in page and "A29" not in page
    assert voice.count_actors(conn, "a3") == 5
