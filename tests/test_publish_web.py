from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aircheck import db, jobs, publish
from aircheck.app import create_app


@pytest.fixture
def pub_web(settings, tmp_path):
    settings.publish_out_dir = tmp_path / "static_out"
    app = create_app(settings)
    with TestClient(app) as client:
        conn = db.connect(settings.db_path)
        yield client, conn, settings
        conn.close()


def _add_movie_copy(
    conn,
    tmp_path: Path,
    *,
    title_sq: str,
    title_en: str,
    year: int,
    studio: str = "Studio Alpha",
    height: int = 1080,
    size_bytes: int = 1_500_000_000,
    published: bool = False,
    output_size: int = 900_000_000,
    r2_key: str = "v/abcdef123456.mp4",
) -> tuple[int, int]:
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, title_sq, title_en, original_title, year, animated)
               VALUES ('movie', ?, ?, ?, ?, 1)""",
            (title_sq, title_en, title_en, year),
        ).lastrowid
        f = tmp_path / f"{title_en.lower().replace(' ', '_')}_{tid}.mkv"
        f.write_bytes(b"0" * 64)
        cid = conn.execute(
            """INSERT INTO copies
                   (title_id, dub_label, path, width, height, size_bytes,
                    source_kind, health, needs_trim)
               VALUES (?, ?, ?, 1920, ?, ?, 'manual', 'ok', 0)""",
            (tid, studio, str(f), height, size_bytes),
        ).lastrowid
        if published:
            st = f.stat()
            conn.execute(
                """INSERT INTO published_copies
                       (copy_id, r2_key, source_size, source_mtime_ns, strategy,
                        output_sha256, output_size, output_width, output_height,
                        output_duration_s)
                   VALUES (?, ?, ?, ?, 'c', 'abcdef123456', ?, 1920, ?, 5400.0)""",
                (cid, r2_key, st.st_size, st.st_mtime_ns, output_size, height),
            )
    return tid, cid


def test_publish_page_renders_empty_and_nav(pub_web):
    client, _, _ = pub_web
    r = client.get("/publish")
    assert r.status_code == 200
    assert "Publish" in r.text
    assert "750 GB" in r.text
    assert "$0.0185/GB" in r.text
    assert "Export catalog" in r.text


def test_publish_page_lists_filters_search_and_progress(pub_web, tmp_path):
    client, conn, settings = pub_web
    _, cid1 = _add_movie_copy(
        conn,
        tmp_path,
        title_sq="Rebelja",
        title_en="Brave",
        year=2012,
        studio="Studio Alpha",
        published=True,
        output_size=2_000_000_000,
        r2_key="v/112233445566.mp4",
    )
    _, cid2 = _add_movie_copy(
        conn,
        tmp_path,
        title_sq="Bota e Lodrave",
        title_en="Toy Story",
        year=1995,
        studio="Studio Beta",
        published=False,
    )
    # Simulate an active running job on cid2 with live progress
    jid = jobs.enqueue(conn, "publish", {"copy_id": cid2, "strategy": "c", "now": True})
    with conn:
        conn.execute(
            """UPDATE jobs SET status = 'running', started_at = unixepoch(), progress = ?
               WHERE id = ?""",
            (json.dumps({"stage": "uploading", "pct": 45, "done": 450, "total": 1000}), jid),
        )

    page = client.get("/publish").text
    assert "Rebelja" in page
    assert "Brave" in page
    assert "Bota e Lodrave" in page
    assert "v/112233445566.mp4" in page
    assert f"{settings.publish_site_url}/movie/rebelja-2012/" in page
    assert "Uploading 45%" in page
    assert "2.00" in page  # 2.00 GB used

    # Filter: published only
    pub_only = client.get("/publish?filter=published").text.split("<main>")[1]
    assert "Rebelja" in pub_only
    assert "Studio Beta" not in pub_only

    # Filter: unpublished only
    unpub_only = client.get("/publish?filter=unpublished").text.split("<main>")[1]
    assert "Bota e Lodrave" in unpub_only
    assert "v/112233445566.mp4" not in unpub_only

    # Search filter
    searched = client.get("/publish?q=toy").text.split("<main>")[1]
    assert "Bota e Lodrave" in searched
    assert "Rebelja" not in searched


def test_publish_pause_resume_auto_and_settings_endpoints(pub_web, tmp_path):
    client, conn, _ = pub_web
    _, cid = _add_movie_copy(
        conn, tmp_path, title_sq="Filmi Test", title_en="Test Film", year=2005
    )
    jid = publish.queue_copy(conn, cid, now=True)
    with conn:
        conn.execute("UPDATE jobs SET run_after = unixepoch() + 86400 WHERE id = ?", (jid,))

    # Pause
    r = client.post("/publish/pause", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"].startswith("/publish")
    assert publish.is_paused(conn) is True
    assert "Resume publishing" in client.get("/publish").text

    # Resume wakes deferred publish job
    r = client.post("/publish/resume", follow_redirects=False)
    assert r.status_code == 303
    assert publish.is_paused(conn) is False
    wait = conn.execute(
        "SELECT run_after - unixepoch() FROM jobs WHERE id = ?", (jid,)
    ).fetchone()[0]
    assert wait <= 1

    # Overnight auto-publish toggle
    r = client.post("/publish/auto", data={"enabled": "1"}, follow_redirects=False)
    assert r.status_code == 303
    assert publish.is_auto(conn) is True
    r = client.post("/publish/auto", follow_redirects=False)  # toggles off
    assert r.status_code == 303
    assert publish.is_auto(conn) is False

    # Settings update
    r = client.post(
        "/publish/settings",
        data={"strategy": "e", "max_gb": "500.5"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert publish.get_strategy(conn) == "e"
    assert publish.get_max_gb(conn) == 500.5

    # Invalid settings handled cleanly without crashing
    r = client.post(
        "/publish/settings",
        data={"strategy": "z", "max_gb": "-5"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert publish.get_strategy(conn) == "e"
    assert publish.get_max_gb(conn) == 500.5


def test_publish_copy_batch_clear_queue_and_export(pub_web, tmp_path):
    client, conn, settings = pub_web
    cids = []
    for i in range(4):
        _, cid = _add_movie_copy(
            conn,
            tmp_path,
            title_sq=f"Filmi {i}",
            title_en=f"Film {i}",
            year=2000 + i,
            published=(i == 0),
        )
        cids.append(cid)

    # Single copy publish
    r = client.post(f"/publish/copy/{cids[1]}", follow_redirects=False)
    assert r.status_code == 303
    assert jobs.pending(conn, "publish", "copy_id", cids[1])
    # Missing copy returns 404
    assert client.post("/publish/copy/99999").status_code == 404

    # Batch publish (+5) queues the remaining 2 unpublished copies (cids[2], cids[3])
    r = client.post("/publish/batch", data={"count": "5"}, follow_redirects=False)
    assert r.status_code == 303
    queued = conn.execute(
        "SELECT payload FROM jobs WHERE type = 'publish' AND status = 'queued' ORDER BY id"
    ).fetchall()
    queued_cids = [json.loads(row["payload"])["copy_id"] for row in queued]
    assert queued_cids == [cids[1], cids[2], cids[3]]
    assert all(json.loads(row["payload"])["now"] is True for row in queued)

    # Mark first job running; clear-queue cancels only queued jobs
    first_id = conn.execute(
        "SELECT id FROM jobs WHERE type = 'publish' ORDER BY id LIMIT 1"
    ).fetchone()[0]
    with conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (first_id,))

    r = client.post("/publish/clear-queue", follow_redirects=False)
    assert r.status_code == 303
    statuses = [
        row["status"]
        for row in conn.execute("SELECT status FROM jobs WHERE type = 'publish' ORDER BY id")
    ]
    assert statuses == ["running", "cancelled", "cancelled"]

    # Export catalog.json
    r = client.post("/publish/export", follow_redirects=False)
    assert r.status_code == 303
    catalog_file = settings.publish_out_dir / "catalog.json"
    assert catalog_file.is_file()
    cat = json.loads(catalog_file.read_text(encoding="utf-8"))
    assert len(cat["movies"]) == 1
    assert cat["movies"][0]["titleSq"] == "Filmi 0"

    # Export when publish_out_dir is unset redirects cleanly with message
    settings.publish_out_dir = None
    r = client.post("/publish/export", follow_redirects=False)
    assert r.status_code == 303
    assert "PUBLISH_OUT_DIR" in r.headers["location"]


def test_publish_dashboard_shows_both_stages_and_clears_queued_uploads(pub_web, tmp_path):
    client, conn, _ = pub_web
    _, cid1 = _add_movie_copy(
        conn, tmp_path, title_sq="Filmi Upload", title_en="Upload Movie", year=2001
    )
    _, cid2 = _add_movie_copy(
        conn, tmp_path, title_sq="Filmi Encode", title_en="Encode Movie", year=2002
    )
    _, cid3 = _add_movie_copy(
        conn, tmp_path, title_sq="Filmi Ready", title_en="Ready Movie", year=2003
    )
    _, cid4 = _add_movie_copy(
        conn, tmp_path, title_sq="Filmi Queued", title_en="Queued Movie", year=2004
    )

    # cid1 actively uploading, cid2 actively encoding ahead
    j_up = jobs.enqueue(
        conn,
        "publish_upload",
        {"copy_id": cid1, "strategy": "c", "tmp_path": str(tmp_path / "u1.mp4"), "now": True},
    )
    j_enc = jobs.enqueue(conn, "publish", {"copy_id": cid2, "strategy": "c", "now": True})
    with conn:
        conn.execute(
            """UPDATE jobs SET status = 'running', started_at = unixepoch(), progress = ?
               WHERE id = ?""",
            (json.dumps({"stage": "uploading", "pct": 45}), j_up),
        )
        conn.execute(
            """UPDATE jobs SET status = 'running', started_at = unixepoch(), progress = ?
               WHERE id = ?""",
            (json.dumps({"stage": "encoding", "pct": 62}), j_enc),
        )

    # cid3 queued in publish_upload (with a temp file on disk), cid4 queued in publish
    queued_tmp = tmp_path / "queued_ready.mp4"
    queued_tmp.write_bytes(b"prepared-mp4-data")
    jobs.enqueue(
        conn,
        "publish_upload",
        {"copy_id": cid3, "strategy": "c", "tmp_path": str(queued_tmp), "now": True},
    )
    jobs.enqueue(conn, "publish", {"copy_id": cid4, "strategy": "c", "now": True})

    page = client.get("/publish").text
    assert 'aria-label="Uploading" max="100" value="45"' in page
    assert "Filmi Upload" in page
    assert "Uploading 45%" in page
    assert 'aria-label="Encoding" max="100" value="62"' in page
    assert "Filmi Encode" in page
    assert "Encoding 62%" in page
    assert "2 queued" in page
    assert "ready to upload" in page

    # clear-queue cancels both queued publish and publish_upload jobs and unlinks queued_tmp
    r = client.post("/publish/clear-queue", follow_redirects=False)
    assert r.status_code == 303
    assert not queued_tmp.exists()
    remaining_queued = conn.execute(
        "SELECT count(*) FROM jobs WHERE type IN ('publish', 'publish_upload')"
        " AND status = 'queued'"
    ).fetchone()[0]
    assert remaining_queued == 0
    still_running = conn.execute(
        "SELECT count(*) FROM jobs WHERE type IN ('publish', 'publish_upload')"
        " AND status = 'running'"
    ).fetchone()[0]
    assert still_running == 2
