"""Tests for the voice recognition web UI, job handlers, and CLI."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote_plus

import pytest
from fastapi.testclient import TestClient

from aircheck import db, jobs, services, voice
from aircheck.__main__ import voice_cmd
from aircheck.app import create_app
from aircheck.matcher import Matcher
from tests.test_matcher import FakeTmdb

_EMB = struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)


@pytest.fixture
def web(settings):
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.tmdb = FakeTmdb()
        app.state.refresh = None
        conn = db.connect(settings.db_path)
        yield client, conn
        conn.close()


def _seed_voice_data(conn, settings, *, create_file: bool = True):
    """Create two films, one actor, one dub check, and one prediction."""
    tid1 = Matcher(conn, FakeTmdb()).from_tmdb(10020)
    tid2 = Matcher(conn, FakeTmdb()).from_tmdb(808)

    folder1 = settings.media_root / "movies" / "Beauty and the Beast (1991) [tmdbid-10020]"
    folder1.mkdir(parents=True, exist_ok=True)
    path1 = folder1 / "Beauty and the Beast (1991) [tmdbid-10020] - unknown.mkv"
    if create_file:
        path1.write_bytes(b"fake-mkv-1")

    folder2 = settings.media_root / "movies" / "Shrek (2001) [tmdbid-808]"
    folder2.mkdir(parents=True, exist_ok=True)
    path2 = folder2 / "Shrek (2001) [tmdbid-808] - Jess Discographic.mkv"
    if create_file:
        path2.write_bytes(b"fake-mkv-2")

    with conn:
        cid1 = conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health, height)
               VALUES (?, 'unknown', ?, 'site', 'ok', 1080)""",
            (tid1, str(path1)),
        ).lastrowid
        cid2 = conn.execute(
            """INSERT INTO copies (title_id, dub_label, path, source_kind, health, height)
               VALUES (?, 'Jess Discographic', ?, 'site', 'ok', 1080)""",
            (tid2, str(path2)),
        ).lastrowid
        pid = conn.execute(
            """INSERT INTO ref_people (source, page, name, photo)
               VALUES ('archive', 'genci-fuga', 'Genci Fuga', 'archive/genci.jpg')"""
        ).lastrowid
        rtid = conn.execute(
            """INSERT INTO ref_titles (source, page, kind, animated, title_sq, title_en, year,
                   title_id, match)
               VALUES ('archive', 'beauty', 'movie', 1, 'E Bukura dhe Bisha',
                       'Beauty and the Beast', 1991, ?, 'matched')""",
            (tid1,),
        ).lastrowid
        dub_id = conn.execute(
            """INSERT INTO ref_dubs (ref_title_id, position, studio, studio_source)
               VALUES (?, 0, 'Jess Discographic', 'archive')""",
            (rtid,),
        ).lastrowid
        conn.execute(
            """INSERT INTO ref_credits (dub_id, position, kind, person_id, name, role)
               VALUES (?, 0, 'cast', ?, 'Genci Fuga', 'Bisha')""",
            (dub_id, pid),
        )
        conn.execute(
            """INSERT INTO voice_clusters
               (copy_id, model, cluster_idx, speech_s, turn_count, mean_vad, intra_cos,
                embedding, clips_json)
               VALUES (?, 'r34', 0, 42.5, 12, 0.9, 0.78, ?, ?)""",
            (cid1, _EMB, json.dumps([[120.0, 126.0], [340.5, 346.5]])),
        )
        conn.execute(
            """INSERT INTO voice_clusters
               (copy_id, model, cluster_idx, speech_s, turn_count, mean_vad, intra_cos,
                embedding, clips_json)
               VALUES (?, 'r34', 0, 55.0, 15, 0.92, 0.81, ?, ?)""",
            (cid2, _EMB, json.dumps([[60.0, 66.0]])),
        )
        conn.execute(
            """INSERT INTO voice_actors
               (person_id, model, n_films, speech_s, quality, embedding, asnorm_mu, asnorm_sd,
                sample_copy_id, sample_start_s, sample_end_s)
               VALUES (?, 'ensemble', 4, 180.0, 0.85, ?, 0.2, 0.1, ?, 60.0, 66.0)""",
            (pid, _EMB, cid2),
        )
        pred_id = conn.execute(
            """INSERT INTO voice_predictions
               (copy_id, person_id, model, cluster_idx, raw_score, asnorm, margin,
                speech_s, intra_cos, prob, status)
               VALUES (?, ?, 'ensemble', 0, 0.72, 4.3, 0.18, 42.5, 0.78, 0.86, 'suggested')""",
            (cid1, pid),
        ).lastrowid
        check_id = conn.execute(
            """INSERT INTO voice_dub_checks
               (copy_id, dub_id, studio, score, matched_n, enrolled_n, cast_n, prob, status)
               VALUES (?, ?, 'Jess Discographic', 0.88, 3, 4, 6, 0.94, 'suggested')""",
            (cid1, dub_id),
        ).lastrowid
    return {
        "tid1": tid1,
        "tid2": tid2,
        "cid1": cid1,
        "cid2": cid2,
        "path1": path1,
        "path2": path2,
        "person_id": pid,
        "dub_id": dub_id,
        "pred_id": pred_id,
        "check_id": check_id,
    }


def test_voice_page_empty_and_tabs(web):
    client, _ = web
    for tab in (None, "actors", "dubs", "applied", "rejected", "bogus"):
        r = client.get("/voice", params={"tab": tab} if tab else None)
        assert r.status_code == 200
        assert "Voices" in r.text
        assert "Analyze missing films" in r.text
        assert "Re-enroll and score" in r.text
        # Models are missing in fresh tmp_path -> warning banner shown.
        assert "Voice models not downloaded yet" in r.text


def test_voice_page_renders_actors_dubs_and_nav_count(web, settings, monkeypatch):
    client, conn = web
    data = _seed_voice_data(conn, settings)
    monkeypatch.setattr(voice, "missing_models", lambda _d: [])

    # Default tab switches to dubs when dub_pending > 0.
    r_default = client.get("/voice")
    assert r_default.status_code == 200
    assert "Jess Discographic" in r_default.text
    assert "3 of 4 known voices matched, out of 6 in the cast" in r_default.text
    assert "Voice models not downloaded yet" not in r_default.text

    # Actor review tab shows actor, confidence, clips, and reference clip.
    r_actors = client.get("/voice?tab=actors")
    assert r_actors.status_code == 200
    assert "Genci Fuga" in r_actors.text
    assert "86%" in r_actors.text
    assert f"/voice/clip/{data['cid1']}?start=120.00&amp;end=126.00" in r_actors.text
    assert f"/voice/clip/{data['cid2']}?start=60.00&amp;end=66.00" in r_actors.text
    assert "Shrek" in r_actors.text


def test_prediction_accept_reject_reset(web, settings):
    client, conn = web
    data = _seed_voice_data(conn, settings)
    pid = data["pred_id"]

    r = client.post(
        f"/voice/predictions/{pid}/accept",
        data={"next": "/voice?tab=actors"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "tab=actors" in r.headers["location"]
    assert (
        conn.execute("SELECT status FROM voice_predictions WHERE id = ?", (pid,)).fetchone()[0]
        == "accepted"
    )
    assert "Genci Fuga" in client.get("/voice?tab=applied").text

    r = client.post(
        f"/voice/predictions/{pid}/reject",
        data={"next": "/voice?tab=applied"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert (
        conn.execute("SELECT status FROM voice_predictions WHERE id = ?", (pid,)).fetchone()[0]
        == "rejected"
    )
    assert "Genci Fuga" in client.get("/voice?tab=rejected").text

    r = client.post(
        f"/voice/predictions/{pid}/reset",
        data={"next": "/voice?tab=rejected"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert (
        conn.execute("SELECT status FROM voice_predictions WHERE id = ?", (pid,)).fetchone()[0]
        == "suggested"
    )

    assert client.post("/voice/predictions/99999/accept").status_code == 404
    assert client.post(f"/voice/predictions/{pid}/nope").status_code == 404


def test_dub_check_accept_relabels_copy_and_reject(web, settings):
    client, conn = web
    data = _seed_voice_data(conn, settings, create_file=True)
    cid1 = data["cid1"]
    check_id = data["check_id"]

    # First test reject on a second dub check.
    with conn:
        dub2 = conn.execute(
            """INSERT INTO ref_dubs (ref_title_id, position, studio, studio_source)
               VALUES ((SELECT ref_title_id FROM ref_dubs WHERE id = ?), 1,
                       'Other Studio', 'archive')""",
            (data["dub_id"],),
        ).lastrowid
        check2 = conn.execute(
            """INSERT INTO voice_dub_checks
               (copy_id, dub_id, studio, score, matched_n, enrolled_n, cast_n, prob, status)
               VALUES (?, ?, 'Other Studio', 0.4, 1, 3, 5, 0.56, 'suggested')""",
            (cid1, dub2),
        ).lastrowid

    r_rej = client.post(f"/voice/dubs/{check2}/reject", follow_redirects=False)
    assert r_rej.status_code == 303
    assert (
        conn.execute("SELECT status FROM voice_dub_checks WHERE id = ?", (check2,)).fetchone()[0]
        == "rejected"
    )

    # Accepting the primary dub check updates status, renames file, and writes NFO.
    r_acc = client.post(
        f"/voice/dubs/{check_id}/accept",
        data={"next": "/voice?tab=dubs"},
        follow_redirects=False,
    )
    assert r_acc.status_code == 303
    assert "relabeled" in unquote_plus(r_acc.headers["location"]).lower()
    assert (
        conn.execute("SELECT status FROM voice_dub_checks WHERE id = ?", (check_id,)).fetchone()[0]
        == "accepted"
    )
    copy_row = conn.execute("SELECT dub_label, path FROM copies WHERE id = ?", (cid1,)).fetchone()
    assert copy_row["dub_label"] == "Jess Discographic"
    new_path = Path(copy_row["path"])
    assert new_path.is_file() and "Jess Discographic" in new_path.name
    assert new_path.with_suffix(".nfo").is_file()
    assert not data["path1"].exists()

    assert client.post("/voice/dubs/99999/accept").status_code == 404
    assert client.post(f"/voice/dubs/{check_id}/nope").status_code == 404


def test_voice_clip_validation_clamping_and_serving(web, settings, monkeypatch):
    client, conn = web
    data = _seed_voice_data(conn, settings, create_file=True)
    cid1 = data["cid1"]

    # Missing copy -> 404
    assert client.get("/voice/clip/99999?start=1&end=5").status_code == 404
    # Invalid ranges -> 400
    assert client.get(f"/voice/clip/{cid1}?start=10&end=10").status_code == 400
    assert client.get(f"/voice/clip/{cid1}?start=10&end=5").status_code == 400
    assert client.get(f"/voice/clip/{cid1}?start=-1&end=5").status_code == 400

    seen: list[tuple[Path, int, float, float, Path]] = []

    def fake_render(copy_path: Path, copy_id: int, start_s: float, end_s: float, clips_dir: Path):
        seen.append((copy_path, copy_id, start_s, end_s, clips_dir))
        clips_dir.mkdir(parents=True, exist_ok=True)
        out = clips_dir / f"{copy_id}_{start_s:.2f}_{end_s:.2f}.mp3"
        out.write_bytes(b"ID3fake-mp3-bytes")
        return out

    monkeypatch.setattr(voice, "render_clip", fake_render)

    # Request 40s window -> must be clamped to <= 15s (start + 15.0).
    r = client.get(f"/voice/clip/{cid1}?start=100&end=140")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/mpeg")
    assert r.content == b"ID3fake-mp3-bytes"
    assert len(seen) == 1
    assert seen[0][1] == cid1
    assert seen[0][2] == 100.0
    assert seen[0][3] == 115.0
    assert seen[0][4] == settings.voice_clips_dir

    # Missing file on disk -> 404
    data["path1"].unlink()
    assert client.get(f"/voice/clip/{cid1}?start=10&end=15").status_code == 404


def test_voice_run_backfill_enroll_and_jobs_page(web):
    client, conn = web
    r_jobs = client.get("/jobs")
    assert r_jobs.status_code == 200
    assert "Voice enrollment" in r_jobs.text
    assert "Voice analysis" in r_jobs.text

    # Backfill queues once, deduplicates while queued.
    r1 = client.post("/voice/run/backfill", follow_redirects=False)
    assert r1.status_code == 303
    n_bf = conn.execute("SELECT count(*) FROM jobs WHERE type = 'voice_backfill'").fetchone()[0]
    assert n_bf == 1

    r2 = client.post("/voice/run/backfill", follow_redirects=False)
    assert r2.status_code == 303
    assert "already" in unquote_plus(r2.headers["location"]).lower()
    n_bf = conn.execute("SELECT count(*) FROM jobs WHERE type = 'voice_backfill'").fetchone()[0]
    assert n_bf == 1

    # /voice disables backfill button while queued.
    assert "Analysis queued" in client.get("/voice").text

    # Enroll queues when none pending, or brings forward a delayed repeat.
    r3 = client.post("/voice/run/enroll", follow_redirects=False)
    assert r3.status_code == 303
    assert conn.execute("SELECT count(*) FROM jobs WHERE type = 'voice_enroll'").fetchone()[0] == 1

    assert client.post("/voice/run/unknown").status_code == 404


def test_voice_analyze_copy_and_copy_page_section(web, settings):
    client, conn = web
    data = _seed_voice_data(conn, settings, create_file=True)
    cid1 = data["cid1"]

    page = client.get(f"/copies/{cid1}")
    assert page.status_code == 200
    assert "Voices" in page.text
    assert "<strong>1 speaker</strong>" in page.text
    assert "Genci Fuga" in page.text
    assert "Jess Discographic" in page.text
    assert "Analyze again" in page.text

    r = client.post(
        f"/voice/analyze/{cid1}",
        data={"force": "1", "next": f"/copies/{cid1}"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    row = conn.execute("SELECT payload FROM jobs WHERE type = 'voice_analyze'").fetchone()
    assert json.loads(row["payload"]) == {"copy_id": cid1, "force": True}

    # Deduplicates while queued.
    client.post(f"/voice/analyze/{cid1}", data={"force": "1"})
    assert conn.execute("SELECT count(*) FROM jobs WHERE type = 'voice_analyze'").fetchone()[0] == 1

    assert client.post("/voice/analyze/99999").status_code == 404


def test_voice_cli_status_and_analyze(settings, capsys, monkeypatch):
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    data = _seed_voice_data(conn, settings, create_file=True)
    conn.close()

    monkeypatch.setattr(voice, "missing_models", lambda _d: ["silero_vad.onnx"])
    voice_cmd(settings, argparse.Namespace(action="status"))
    out = capsys.readouterr().out
    assert "missing (silero_vad.onnx)" in out
    assert "2/2 analyzed" in out
    assert "1 enrolled" in out
    assert "1 dub checks, 1 actor suggestions" in out

    called: list[tuple[int, bool, int]] = []
    monkeypatch.setattr(
        voice,
        "analyze_copy",
        lambda _conn, cid, _models, force=False, threads=2: (
            called.append((cid, force, threads)) or 5
        ),
    )
    voice_cmd(
        settings,
        argparse.Namespace(
            action="analyze", copy=[data["cid1"]], all=False, limit=None, force=True, threads=4
        ),
    )
    out2 = capsys.readouterr().out
    assert f"copy #{data['cid1']}: 5 speaker clusters" in out2
    assert called == [(data["cid1"], True, 4)]


def test_voice_job_handlers(settings, monkeypatch):
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    data = _seed_voice_data(conn, settings, create_file=True)

    events: list[str] = []
    monkeypatch.setattr(
        voice,
        "analyze_copy",
        lambda _c, cid, _m, force=False: (events.append(f"a:{cid}:{force}") or 3),
    )
    monkeypatch.setattr(
        voice, "score_copy", lambda _c, cid: (events.append(f"s:{cid}") or {"suggested": 1})
    )
    monkeypatch.setattr(
        voice,
        "enroll_and_score",
        lambda _c, progress=None: (
            events.append("enroll")
            or SimpleNamespace(
                known_films=2,
                enrolled_actors=1,
                scored_copies=2,
                auto_applied=0,
                suggested=1,
                dub_checks=1,
            )
        ),
    )
    monkeypatch.setattr(
        voice,
        "backfill",
        lambda _c, _m, limit=None, detect=None, progress=None: (
            events.append(f"bf:{limit}") or {"analyzed": 1, "failed": 0, "remaining": 0}
        ),
    )

    left = [4, 0]
    monkeypatch.setattr(
        voice,
        "check_languages",
        lambda _c, _d, copy_id=None, budget_s=None, progress=None: (
            events.append(f"l:{copy_id}")
            or {"checked": 1, "songs": 0, "remaining": 0 if copy_id else left.pop(0)}
        ),
    )

    handlers = services.job_handlers(settings)(conn)
    handlers["voice_analyze"]({"copy_id": data["cid1"], "force": True})
    assert events == [f"a:{data['cid1']}:True", f"l:{data['cid1']}", f"s:{data['cid1']}"]

    # goes on in another job while voices are left, then enrols without the songs
    handlers["voice_language"]({"repeat": True})
    assert jobs.pending(conn, "voice_language", "repeat", True)
    conn.execute("DELETE FROM jobs")
    conn.commit()
    handlers["voice_language"]({"repeat": True})
    assert not jobs.pending(conn, "voice_language", "repeat", True)
    assert jobs.pending(conn, "voice_enroll", "repeat", False)

    events.clear()
    handlers["voice_enroll"]({"repeat": True})
    assert events == ["enroll"]
    assert jobs.pending(conn, "voice_enroll", "repeat", True)

    events.clear()
    handlers["voice_backfill"]({"limit": 5})
    assert events == ["bf:5", "enroll"]
    conn.close()


def test_voice_actors_page_and_person_sample(web, settings):
    client, conn = web
    data = _seed_voice_data(conn, settings)

    r = client.get("/voice/actors")
    assert r.status_code == 200
    assert "Genci Fuga" in r.text
    assert "data-clip" in r.text or "<audio" in r.text
    assert f"/voice/clip/{data['cid2']}?start=60.00&amp;end=66.00" in r.text

    r_miss = client.get("/voice/actors", params={"q": "nobody"})
    assert r_miss.status_code == 200
    assert "Genci Fuga" not in r_miss.text

    r_person = client.get(f"/archive/person/{data['person_id']}")
    assert r_person.status_code == 200
    assert "Voice sample" in r_person.text
    assert f"/voice/clip/{data['cid2']}?start=60.00&amp;end=66.00" in r_person.text


def test_person_page_joins_two_spellings_of_one_actor(web, settings):
    client, conn = web
    data = _seed_voice_data(conn, settings)
    with conn:
        main = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('a', 'x', 'Esmeralda Kame')"
        ).lastrowid
        other = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('b', 'y', 'Esi Kame')"
        ).lastrowid
        for pos, (pid, role) in enumerate(((main, "Role One"), (other, "Role Two")), 5):
            conn.execute(
                """INSERT INTO ref_credits (dub_id, position, kind, person_id, name, role)
                   VALUES (?, ?, 'cast', ?, 'x', ?)""",
                (data["dub_id"], pos, pid, role),
            )
    for pid in (main, other):
        page = client.get(f"/archive/person/{pid}").text
        assert "Role One" in page and "Role Two" in page
    assert "Role One" not in client.get(f"/archive/person/{data['person_id']}").text
    assert voice._people(conn).canon[other] == voice._people(conn).canon[main]


@pytest.mark.parametrize(
    ("health", "needs_trim", "queued"),
    [("ok", 0, ["voice_analyze"]), ("ok", 1, ["autotrim"]), ("suspect", 0, [])],
)
def test_command_line_ingest_queues_what_follows(
    web, settings, monkeypatch, tmp_path, health, needs_trim, queued
):
    from aircheck.__main__ import ingest

    _, conn = web
    cid = _seed_voice_data(conn, settings)["cid1"]
    with conn:
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM voice_clusters")
        conn.execute(
            "UPDATE copies SET health = ?, needs_trim = ? WHERE id = ?", (health, needs_trim, cid)
        )
    settings.voice_enabled = settings.autotrim = True
    monkeypatch.setattr(voice, "missing_models", lambda _d: [])
    result = SimpleNamespace(
        status="filed", path="x", health=health, audio_lang="sq", title_id=1, copy_id=cid, notes=[]
    )
    monkeypatch.setattr(
        services, "ingester", lambda *_: SimpleNamespace(ingest=lambda _p, _h: result)
    )
    args = argparse.Namespace(
        path=str(tmp_path / "film.mkv"), tmdb=None, label=None, sq=None, year=None, lang=None,
        source=None, check_lang=False,
    )  # fmt: skip
    ingest(settings, args)
    ingest(settings, args)  # a second run doesn't queue it twice
    assert [r["type"] for r in conn.execute("SELECT type FROM jobs")] == queued
