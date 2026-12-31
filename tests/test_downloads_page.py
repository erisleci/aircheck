"""Downloads and Jobs: every job is reachable by its state, one part renews itself, and only
what stops a transfer or runs everything asks first."""

import json
import re

from aircheck import jobs
from tests.test_tracker import add_fetch
from tests.test_tv_pages import main
from tests.test_web import web  # noqa: F401


def job(conn, type, status, error=None, **payload):  # noqa: A002
    with conn:
        return conn.execute(
            """INSERT INTO jobs (type, payload, status, last_error, attempts, started_at,
                   updated_at) VALUES (?, ?, ?, ?, 1, 1000, 1060)""",
            (type, json.dumps(payload), status, error),
        ).lastrowid


def listed(client, **params) -> list[int]:
    page = client.get("/downloads", params=params).text
    return [int(x) for x in re.findall(r'id="job-(\d+)"', page)]


def test_every_state_has_its_filter(web):  # noqa: F811
    client, conn = web
    failed = job(conn, "trim", "failed", "boom", copy_id=1)
    queued = add_fetch(conn, 1, status="queued")
    running = add_fetch(conn, 2, status="running")
    encoding = job(conn, "publish", "running", copy_id=1)
    done = job(conn, "nfo", "done", copy_id=1)
    cancelled = job(conn, "publish_upload", "cancelled", copy_id=1)
    job(conn, "epg", "done", repeat=True)
    assert listed(client, status="failed") == [failed]
    assert listed(client, status="queued") == [queued]
    assert sorted(listed(client, status="running")) == [running, encoding]
    assert sorted(listed(client, status="finished")) == [done, cancelled]  # not the guide's
    assert listed(client) == [encoding, failed, queued]  # the download stands under Now
    assert listed(client, status="nonsense") == listed(client)
    assert listed(client, type="publish", status="finished") == [cancelled]
    assert listed(client, q="film 1") == [queued] and listed(client, q="zzz") == []


def test_long_queue_has_pages(web):  # noqa: F811
    client, conn = web
    for n in range(35):
        add_fetch(conn, n, status="queued")
    first, second = listed(client, status="queued"), listed(client, status="queued", page=2)
    assert len(first) == 30 and len(second) == 5 and not set(first) & set(second)
    page = client.get("/downloads?status=queued").text
    assert "/downloads?status=queued&amp;page=2" in page


def test_overview_and_publish_lead_to_the_failed_jobs(web):  # noqa: F811
    client, conn = web
    job(conn, "publish", "failed", "no", copy_id=1)
    for path in ("/", "/publish"):
        assert 'href="/downloads?status=failed#queue"' in client.get(path).text


def test_job_buttons_fit_the_job(web):  # noqa: F811
    client, conn = web
    failed = job(conn, "trim", "failed", "boom", copy_id=1)
    queued = add_fetch(conn, 1, status="queued")
    repeats = jobs.enqueue(conn, "epg", {"repeat": True}, delay_s=3600)
    page = client.get("/downloads").text
    actions = set(re.findall(r'action="/jobs/(\d+)/(\w+)"', page))
    assert actions == {(str(failed), "retry"), (str(failed), "cancel"), (str(queued), "now"),
                       (str(queued), "cancel")}  # fmt: skip
    assert f'id="job-{repeats}"' in page
    # cancelling doesn't ask, and goes back to the same list
    form = re.search(rf'<form[^>]*"/jobs/{queued}/cancel".*?</form>', page, re.S).group()
    assert "data-confirm" not in form
    r = client.post(f"/jobs/{queued}/cancel", data={"back_to": "/downloads?status=queued&q=film"},
                    follow_redirects=False)  # fmt: skip
    assert r.headers["location"].startswith("/downloads?status=queued&q=film&msg=")


def test_pause_asks_only_while_something_downloads(web):  # noqa: F811
    client, conn = web
    page = client.get("/downloads").text
    assert "Pause downloads?" not in page
    assert re.search(r"<button disabled>Download all now</button>", page)
    add_fetch(conn, 1, status="running")
    add_fetch(conn, 2, status="queued")
    page = client.get("/downloads").text
    assert "Pause downloads? The current transfer will stop." in page
    assert "Start all 1 queued downloads now, outside the usual schedule?" in page
    client.post("/downloads/pause")
    with conn:
        conn.execute("DELETE FROM jobs WHERE status = 'running'")
    assert "Resume downloads" in client.get("/downloads").text
    assert "Downloads are paused" in client.get("/tracker/live").text


def test_errors_are_whole_but_without_a_login(web):  # noqa: F811
    client, conn = web
    error = "first line\n" + "x" * 900 + "\nGET http://h.example/live/user1/hunter2/5.ts"
    job(conn, "trim", "failed", error, copy_id=1)
    with conn:
        jid = add_fetch(conn, 1, status="failed")
        conn.execute("UPDATE jobs SET last_error = ? WHERE id = ?", (error, jid))
    page = client.get("/downloads").text
    assert "x" * 900 in page and "http://h.example/…" in page
    assert "hunter2" not in page and "user1" not in page
    assert page.count("x" * 900) == 3  # both jobs, and the download in the history


def test_one_part_renews_itself(web):  # noqa: F811
    client, conn = web
    progress = {"stage": "downloading", "done": 3e9, "total": 2e9, "rate": 1e6}
    add_fetch(conn, 1, status="running", progress=progress)
    r = client.get("/tracker?status=failed", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "/downloads?status=failed#now"
    page = client.get("/downloads").text
    assert page.count("'/tracker/live'") == 1 and "setInterval" not in page
    live = client.get("/tracker/live").text
    assert not re.search(r"<(html|main|nav|form|button|script)", live)
    assert 'value="100.0"' in live  # never past the end
    # whatever can be open or in focus is found again by its id
    for tag in re.findall(r"<(?:a|summary|details)\b[^>]*>", live):
        assert 'id="live-' in tag, tag
    stage = re.search(r'data-stage="([^"]*)"', live).group(1)
    assert f'data-stage="{stage}"' in page
    add_fetch(conn, 2, status="queued")
    assert f'data-stage="{stage}"' not in client.get("/tracker/live").text


def test_download_history_is_complete(web):  # noqa: F811
    client, conn = web
    for n in range(45):
        add_fetch(conn, n, status="done", updated=1000 + n,
                  progress={"result": "missing" if n % 9 == 0 else "downloaded", "bytes": n * 1e6},
                  )  # fmt: skip
    page = main(client.get("/downloads"))
    assert "1–40 of 45 downloads" in page and '<details class="more" id="history">' in page
    page = main(client.get("/downloads?history_page=2&status=failed"))
    assert "41–45 of 45" in page and 'id="history" open' in page
    assert '<input type="hidden" name="status" value="failed">' in page
    page = main(client.get("/downloads?result=missing"))
    assert "1–5 of 5 downloads" in page and page.count("</svg>No direct video</span>") == 5
    assert "No results for “zzz”." in main(client.get("/downloads?history_q=zzz"))


def test_recent_runs_by_job_and_result(web):  # noqa: F811
    client, conn = web
    for _ in range(31):
        job(conn, "cleanup", "done", repeat=True)
    job(conn, "epg", "failed", "guide http://u:hunter2@h.example/x is down", repeat=True)
    page = main(client.get("/jobs"))
    assert "1–30 of 32 runs" in page and "hunter2" not in page and "Last run failed" in page
    assert '<details class="more" id="runs">' in page
    page = main(client.get("/jobs?type=epg&status=failed"))
    assert "1–1 of 1 run" in page and 'id="runs" open' in page
