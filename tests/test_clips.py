"""Tests for the Clip Studio core engine (`aircheck.clips`) and migration 030."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from aircheck import clips, db, jobs, publish, storage
from aircheck.tmdb import TmdbMovie

_CLIPS_MEDIA_TMP = tempfile.TemporaryDirectory(prefix="aircheck-test-clips-")
atexit.register(_CLIPS_MEDIA_TMP.cleanup)
_CLIPS_MEDIA_CACHE: dict[tuple, Path] = {}


def _make_synthetic_movie(
    path: Path,
    *,
    duration_s: float = 6.0,
    size: str = "640x360",
    sar: str | None = None,
    interlaced: bool = False,
    full_range: bool = False,
    two_audio: bool = False,
    with_scene_cut_and_silence: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (
        path.suffix.lower(),
        duration_s,
        size,
        sar,
        interlaced,
        full_range,
        two_audio,
        with_scene_cut_and_silence,
    )
    cached = _CLIPS_MEDIA_CACHE.get(key)
    if cached is not None:
        shutil.copy2(cached, path)
        return path
    target = Path(_CLIPS_MEDIA_TMP.name) / f"movie_{len(_CLIPS_MEDIA_CACHE)}{path.suffix}"
    if with_scene_cut_and_silence:
        # 2s red + 440Hz tone, 1s silence + black, 3s blue + 880Hz tone
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=red:s={size}:d=2:r=25",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s={size}:d=4:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=2:r=44100",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=f=880:d=3:r=44100",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v];[2:a][3:a][4:a]concat=n=3:v=0:a=1[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(target),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        _CLIPS_MEDIA_CACHE[key] = target
        shutil.copy2(target, path)
        return path

    vfilters = []
    if sar:
        vfilters.append(f"setsar={sar}")
    if interlaced:
        vfilters.append("setfield=tff")
    if full_range:
        vfilters.append("scale=out_range=pc,format=yuvj420p")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={size}:rate=25:duration={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
    ]
    if two_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=880:sample_rate=48000:duration={duration_s}",
            ]
        )
    if vfilters:
        cmd.extend(["-vf", ",".join(vfilters)])
    cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    if two_audio:
        cmd.extend(["-map", "2:a:0"])
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast"])
    if interlaced:
        cmd.extend(["-flags", "+ilme+ildct", "-x264-params", "tff=1"])
    if full_range:
        cmd.extend(["-color_range", "pc", "-pix_fmt", "yuvj420p"])
    else:
        cmd.extend(["-pix_fmt", "yuv420p"])
    cmd.extend(["-c:a", "aac", "-shortest", str(target)])
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    _CLIPS_MEDIA_CACHE[key] = target
    shutil.copy2(target, path)
    return path


def _seed_movie(
    conn: sqlite3.Connection,
    settings,
    *,
    title_sq: str = "Mbreti Luan",
    title_en: str = "The Lion King",
    year: int = 1994,
    tmdb_id: int = 8587,
    dub_label: str = "Jess",
    filename: str = "lion.mp4",
    duration_s: float = 6.0,
    health: str = "ok",
    needs_trim: int = 0,
    make_file: bool = True,
    **movie_kwargs,
) -> tuple[int, int, Path]:
    movie_path = settings.media_root / "movies" / filename
    if make_file:
        _make_synthetic_movie(movie_path, duration_s=duration_s, **movie_kwargs)
    else:
        movie_path.parent.mkdir(parents=True, exist_ok=True)
        movie_path.write_bytes(b"fake")
    st = movie_path.stat()
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, tmdb_id, title_sq, title_en, original_title, year)
               VALUES ('movie', ?, ?, ?, ?, ?) RETURNING id""",
            (tmdb_id, title_sq, title_en, title_en, year),
        ).fetchone()["id"]
        cid = conn.execute(
            """INSERT INTO copies (title_id, path, dub_label, duration_s, width, height,
                                   size_bytes, source_kind, health, needs_trim)
               VALUES (?, ?, ?, ?, 640, 360, ?, 'manual', ?, ?) RETURNING id""",
            (tid, str(movie_path), dub_label, duration_s, st.st_size, health, needs_trim),
        ).fetchone()["id"]
    return int(tid), int(cid), movie_path


def test_migration_029_to_030_and_fk_cascades(tmp_path: Path):
    # Apply 001..029 first, then upgrade to 030.
    conn = db.connect(tmp_path / "upgrade.db")
    try:
        migs = db._migrations()
        m029 = [m for m in migs if m[0] <= 29]
        assert m029[-1][0] == 29
        for ver, sql in m029:
            conn.executescript(sql)
            conn.execute(f"PRAGMA user_version = {ver}")
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 29

        latest = db.migrate(conn)
        assert latest >= 30
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"clip_chat_sessions", "clip_chat_messages", "clips"} <= tables

        # Check FK cascade & SET NULL behavior.
        with conn:
            tid = conn.execute(
                "INSERT INTO titles (kind, title_en) VALUES ('movie', 'Test') RETURNING id"
            ).fetchone()["id"]
            cid = conn.execute(
                """INSERT INTO copies (title_id, path, source_kind)
                   VALUES (?, '/srv/media/movies/a.mkv', 'manual') RETURNING id""",
                (tid,),
            ).fetchone()["id"]
            sid = conn.execute(
                "INSERT INTO clip_chat_sessions (title) VALUES ('Chat 1') RETURNING id"
            ).fetchone()["id"]
            conn.execute(
                """INSERT INTO clip_chat_messages (session_id, role, content)
                   VALUES (?, 'user', 'hi')""",
                (sid,),
            )
            clip_id = conn.execute(
                """INSERT INTO clips (copy_id, session_id, source_title, source_size,
                                      source_mtime_ns, name, start_ms, end_ms)
                   VALUES (?, ?, 'Test', 100, 1000, 'Intro', 0, 5000) RETURNING id""",
                (cid, sid),
            ).fetchone()["id"]

        with conn:
            conn.execute("DELETE FROM clip_chat_sessions WHERE id = ?", (sid,))
        assert (
            conn.execute(
                "SELECT count(*) FROM clip_chat_messages WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            == 0
        )
        clip_row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        assert clip_row is not None
        assert clip_row["session_id"] is None

        with conn:
            conn.execute("DELETE FROM copies WHERE id = ?", (cid,))
        clip_row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        assert clip_row is not None
        assert clip_row["copy_id"] is None
    finally:
        conn.close()


def test_validation_aspects_framings_durations_audio_and_captions():
    for aspect in ("9:16", "4:5", "1:1", "16:9"):
        for framing in ("blur", "crop", "cinema"):
            spec = clips.validate_clip_params(
                copy_id=1,
                start_ms=1_000,
                end_ms=15_000,
                audio_pos=0,
                aspect=aspect,
                framing=framing,
                crop_x=0.5,
                fade_ms=150,
                source_duration_ms=60_000,
                audio_count=2,
            )
            assert spec.aspect == aspect
            assert spec.framing == framing

    # Duration bounds & reversed/invalid types
    for bad in (
        {"start_ms": 0, "end_ms": 500},
        {"start_ms": 0, "end_ms": 121_000},
        {"start_ms": 5_000, "end_ms": 5_000},
        {"start_ms": 5_000, "end_ms": 2_000},
        {"start_ms": -100, "end_ms": 5_000},
        {"start_ms": 0, "end_ms": 5_000, "aspect": "21:9"},
        {"start_ms": 0, "end_ms": 5_000, "framing": "stretch"},
        {"start_ms": 0, "end_ms": 5_000, "crop_x": float("nan")},
        {"start_ms": 0, "end_ms": 5_000, "crop_x": 1.5},
        {"start_ms": 0, "end_ms": 5_000, "fade_ms": 1500},
        {"start_ms": 0, "end_ms": 5_000, "audio_pos": 2, "audio_count": 2},
        {"start_ms": 0, "end_ms": 70_000, "source_duration_ms": 60_000},
        {"start_ms": True, "end_ms": 5_000},
    ):
        with pytest.raises(clips.ClipValidationError):
            clips.validate_clip_params(copy_id=1, **bad)

    # Overlapping captions rejected
    with pytest.raises(clips.ClipValidationError):
        clips.validate_clip_params(
            copy_id=1,
            start_ms=0,
            end_ms=10_000,
            captions=[
                {"start_ms": 0, "end_ms": 3_000, "text": "First"},
                {"start_ms": 2_500, "end_ms": 5_000, "text": "Overlap"},
            ],
        )


def test_ass_escaping_srt_and_caption_shifting():
    escaped = clips.escape_ass_text("Ç'kemi ëngjëll!\x07\n{bold} \\path\\")
    assert "Ç'kemi ëngjëll!" in escaped
    assert "\x07" not in escaped
    assert r"\{bold\}" in escaped
    assert r"\\path\\" in escaped
    assert r"\N" in escaped

    ass = clips.build_ass(
        "9:16",
        duration_ms=10_000,
        title_overlay="Mbreti Luan · Ëndrra",
        captions=[clips.Caption(500, 2_500, "Çfarë mrekullie!")],
        burn_captions=True,
    )
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert ",40,140,270,1" in ass  # 9:16 top safe margin
    assert ",40,140,430,1" in ass  # 9:16 bottom safe margin
    assert "Çfarë mrekullie!" in ass

    srt = clips.build_srt([clips.Caption(1_250, 3_750, "Përshëndetje")])
    assert "00:00:01,250 --> 00:00:03,750" in srt
    assert "Përshëndetje" in srt

    # Shift captions when window moves from [10s..20s] to [12s..18s]
    shifted = clips.shift_captions(
        [
            clips.Caption(0, 1_500, "Dropped before new start"),
            clips.Caption(1_000, 4_000, "Trimmed at start"),
            clips.Caption(5_000, 9_000, "Trimmed at end"),
        ],
        old_start_ms=10_000,
        new_start_ms=12_000,
        new_duration_ms=6_000,
    )
    assert len(shifted) == 2
    assert shifted[0] == clips.Caption(0, 2_000, "Trimmed at start")
    assert shifted[1] == clips.Caption(3_000, 6_000, "Trimmed at end")


def test_path_safety_symlink_traversal_and_low_disk(settings, tmp_path: Path):
    storage.ensure_layout(settings)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"secret")

    with pytest.raises(clips.SourceUnavailableError):
        clips.resolve_media_path(settings, outside)

    with pytest.raises(clips.SourceUnavailableError):
        clips.resolve_media_path(
            settings, settings.media_root / "movies" / ".." / ".." / "outside.mp4"
        )

    sym = settings.media_root / "movies" / "link.mp4"
    sym.parent.mkdir(parents=True, exist_ok=True)
    sym.symlink_to(outside)
    with pytest.raises(clips.SourceUnavailableError):
        clips.resolve_media_path(settings, sym)

    # Low disk space rejection
    tight = settings.model_copy(update={"min_free_gb": 10_000_000})
    with pytest.raises(clips.ClipError, match="disk space"):
        clips.ensure_disk_space(tight, tight.clips_dir)


def test_revision_concurrency_dedup_and_social_no_bump(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(conn, settings)
        row = clips.create_clip(conn, settings, copy_id=copy_id, start_ms=0, end_ms=4_000)
        clip_id = int(row["id"])
        assert row["revision"] == 1

        # Social-only update does NOT bump revision.
        row = clips.update_clip_social(
            conn,
            clip_id,
            name="New title",
            social_sq="Shqip",
            social_en="English",
            hashtags="#film",
        )
        assert row["revision"] == 1
        assert row["name"] == "New title"

        # Media edit bumps revision 1 -> 2.
        row = clips.update_clip(
            conn, settings, clip_id, expected_revision=1, aspect="4:5", framing="crop", crop_x=0.3
        )
        assert row["revision"] == 2

        # Stale revision raises RevisionConflict.
        with pytest.raises(clips.RevisionConflict):
            clips.update_clip(conn, settings, clip_id, expected_revision=1, aspect="1:1")
        with pytest.raises(clips.RevisionConflict):
            clips.queue_render(conn, settings, clip_id, expected_revision=1)

        # Queue render twice deduplicates to the same job.
        _, j1 = clips.queue_render(conn, settings, clip_id, expected_revision=2)
        _, j2 = clips.queue_render(conn, settings, clip_id, expected_revision=2)
        assert j1 == j2

        # Cannot delete while render job is queued.
        with pytest.raises(clips.ClipBusyError):
            clips.delete_clip(conn, settings, clip_id)
    finally:
        conn.close()


def test_popularity_ratings_tmdb_fallback_and_published_url(settings, tmp_path: Path):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        t1, c1, _ = _seed_movie(
            conn,
            settings,
            title_sq="Mbreti Luan",
            title_en="The Lion King",
            tmdb_id=8587,
            filename="a.mp4",
            make_file=False,
        )
        t2, c2, _ = _seed_movie(
            conn,
            settings,
            title_sq="Shrek",
            title_en="Shrek",
            year=2001,
            tmdb_id=808,
            filename="b.mp4",
            make_file=False,
        )
        # Ineligible copy (needs_trim=1) should be excluded.
        _seed_movie(
            conn,
            settings,
            title_sq="Untrimmed",
            title_en="Untrimmed",
            tmdb_id=999,
            filename="c.mp4",
            needs_trim=1,
            make_file=False,
        )
        # Publish t1 only & add ref dub studio/cast for t1.
        with conn:
            conn.execute(
                """INSERT INTO published_copies (copy_id, r2_key, source_size, source_mtime_ns,
                                                 strategy, output_sha256, output_size)
                   VALUES (?, 'k', 4, 1, 'c', 'abc', 4)""",
                (c1,),
            )
            rt_id = conn.execute(
                """INSERT INTO ref_titles (source, page, kind, title_id, match)
                   VALUES ('s', 'p', 'movie', ?, 'matched') RETURNING id""",
                (t1,),
            ).fetchone()["id"]
            rd_id = conn.execute(
                """INSERT INTO ref_dubs (ref_title_id, position, studio)
                   VALUES (?, 1, 'Jess Discographic') RETURNING id""",
                (rt_id,),
            ).fetchone()["id"]
            conn.execute(
                """INSERT INTO ref_credits (dub_id, position, kind, name, role)
                   VALUES (?, 1, 'cast', 'Genti Deçka', 'Simba')""",
                (rd_id,),
            )

        # 1. Unavailable popularity fallback
        res = clips.list_eligible_movies(conn, settings, sort="popular")
        assert res["popularity_signal"] == "unavailable"
        assert {m["copy_id"] for m in res["movies"]} == {c1, c2}
        by_copy = {m["copy_id"]: m for m in res["movies"]}
        assert by_copy[c1]["published_url"] and "/movie/" in by_copy[c1]["published_url"]
        assert by_copy[c2]["published_url"] is None
        assert by_copy[c1]["studio"] == "Jess Discographic"
        assert by_copy[c1]["cast"][0]["actor"] == "Genti Deçka"

        # 2. TMDB popular fallback
        class FakeTmdb:
            def popular_movies(self, page: int = 1):
                if page == 1:
                    return [TmdbMovie(808, "Shrek", "Shrek", 2001, popularity=120.0)]
                return []

        res_tmdb = clips.list_eligible_movies(conn, settings, sort="popular", tmdb=FakeTmdb())
        assert res_tmdb["popularity_signal"] == "tmdb_popular"
        assert res_tmdb["movies"][0]["copy_id"] == c2

        # 3. Local ratings snapshot overrides TMDB popular
        ratings_file = tmp_path / "ratings.json"
        ratings_file.write_text(
            json.dumps(
                {"updatedAt": 1700000000, "ratings": {"8587": [8.3, 18000], "808": [7.7, 15000]}}
            ),
            encoding="utf-8",
        )
        s_rated = settings.model_copy(update={"clip_ratings_path": ratings_file})
        res_rated = clips.list_eligible_movies(conn, s_rated, sort="popular")
        assert res_rated["popularity_signal"] == "ratings_snapshot"
        assert res_rated["movies"][0]["copy_id"] == c1
        assert res_rated["movies"][0]["vote_count"] == 18000
    finally:
        conn.close()


def test_real_ffmpeg_render_blur_crop_cinema_and_overlays(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(conn, settings, duration_s=5.0, filename="main.mp4")

        for aspect, framing, crop_x in (
            ("9:16", "blur", 0.5),
            ("4:5", "crop", 0.25),
            ("1:1", "cinema", 0.5),
        ):
            row = clips.create_clip(
                conn,
                settings,
                copy_id=copy_id,
                start_ms=500,
                end_ms=2_500,
                aspect=aspect,
                framing=framing,
                crop_x=crop_x,
                title_overlay="Mbreti Luan · Ëndrra",
                captions=[clips.Caption(200, 1_800, "Ç'kemi shqipe!")],
                burn_captions=True,
                queue_render_job=True,
            )
            clip_id = int(row["id"])
            clips.run_render_job(conn, settings, {"clip_id": clip_id, "revision": 1})

            after = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            assert after["rendered_rev"] == 1
            assert after["output_size"] > 0
            mp4 = clips.clip_video_path(settings, clip_id, 1)
            cover = clips.clip_cover_path(settings, clip_id, 1)
            srt = clips.clip_srt_path(settings, clip_id, 1)
            assert mp4.is_file()
            assert cover.is_file() and cover.stat().st_size > 100
            assert srt.is_file() and "Ç'kemi shqipe!" in srt.read_text(encoding="utf-8")

            p = clips.probe_source(mp4)
            assert (p.width, p.height) == clips.ASPECTS[aspect]
            assert p.video_codec == "h264"
            assert p.pix_fmt == "yuv420p"
            assert len(p.audio) == 1
            assert p.audio[0].codec == "aac"
            assert p.audio[0].sample_rate == 48_000
            assert abs(p.duration_ms - 2_000) <= 600
            assert publish.check_mp4_faststart(mp4)
    finally:
        conn.close()


def test_real_ffmpeg_anamorphic_interlaced_fullrange_multiaudio(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(
            conn,
            settings,
            duration_s=4.0,
            filename="tricky.mp4",
            size="720x576",
            sar="64:45",
            interlaced=True,
            full_range=True,
            two_audio=True,
        )
        row = clips.create_clip(
            conn,
            settings,
            copy_id=copy_id,
            start_ms=500,
            end_ms=2_500,
            audio_pos=1,
            aspect="16:9",
            framing="blur",
        )
        clip_id = int(row["id"])
        clips.run_render_job(conn, settings, {"clip_id": clip_id, "revision": 1})

        mp4 = clips.clip_video_path(settings, clip_id, 1)
        p = clips.probe_source(mp4)
        assert (p.width, p.height) == (1920, 1080)
        assert p.pix_fmt == "yuv420p"
        assert not p.is_interlaced
        assert not p.is_full_range
        assert len(p.audio) == 1 and p.audio[0].codec == "aac"
        assert publish.check_mp4_faststart(mp4)
    finally:
        conn.close()


def test_quiet_hours_defers_and_reaps_ffmpeg(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(conn, settings, duration_s=5.0, filename="quiet.mp4")
        row = clips.create_clip(conn, settings, copy_id=copy_id, start_ms=0, end_ms=3_000)
        clip_id = int(row["id"])

        def always_quiet():
            raise jobs.Defer(int(time.time()) + 3600, "quiet hours")

        with pytest.raises(jobs.Defer):
            clips.run_render_job(
                conn, settings, {"clip_id": clip_id, "revision": 1}, check_quiet=always_quiet
            )
        assert not clips.clip_video_path(settings, clip_id, 1).exists()
    finally:
        conn.close()


def test_inspect_scene_frames_and_boundaries_and_scratch_sweep(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(
            conn, settings, filename="cuts.mp4", with_scene_cut_and_silence=True
        )
        frames_res = clips.inspect_scene(conn, settings, copy_id, 0, 5_500, "frames", samples=4)
        assert frames_res["mode"] == "frames"
        assert len(frames_res["frames"]) == 4
        assert len(frames_res["contact_sheet_b64"]) > 100

        snap_res = clips.inspect_scene(conn, settings, copy_id, 1_800, 4_500, "boundaries")
        assert snap_res["mode"] == "boundaries"
        assert snap_res["events"]["silences"] or snap_res["events"]["scene_cuts"]

        # Scratch sweep skips active jobs and preserves saved exports.
        saved = clips.clip_video_path(settings, 99, 1)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(b"saved-mp4")

        old_dir = settings.clips_scratch_dir / "job-500-deadbeef"
        old_dir.mkdir(parents=True, exist_ok=True)
        old_t = time.time() - 100_000
        os.utime(old_dir, (old_t, old_t))

        active_jid = jobs.enqueue(conn, "clip_render", {"clip_id": 99, "revision": 1})
        active_dir = settings.clips_scratch_dir / f"job-{active_jid}-cafebabe"
        active_dir.mkdir(parents=True, exist_ok=True)
        os.utime(active_dir, (old_t, old_t))

        removed = clips.sweep_scratch(settings, conn)
        assert removed == 1
        assert not old_dir.exists()
        assert active_dir.exists()
        assert saved.is_file()
    finally:
        conn.close()


def test_whisper_grouping_and_transcribe_chaining(settings, monkeypatch):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    try:
        _, copy_id, _ = _seed_movie(conn, settings, duration_s=4.0, filename="talk.mp4")
        row = clips.create_clip(
            conn,
            settings,
            copy_id=copy_id,
            start_ms=0,
            end_ms=3_000,
            queue_transcribe_job=True,
            queue_render_job=True,
        )
        clip_id = int(row["id"])

        class FakeModel:
            def transcribe(self, wav_path, **kwargs):
                assert kwargs["language"] == "sq"
                assert kwargs["word_timestamps"] is True
                seg = SimpleNamespace(
                    start=0.1,
                    end=2.4,
                    text="Mirëdita! Si jeni sot?",
                    words=[
                        SimpleNamespace(start=0.1, end=0.7, word="Mirëdita!"),
                        SimpleNamespace(start=1.3, end=1.6, word="Si"),
                        SimpleNamespace(start=1.65, end=2.0, word="jeni"),
                        SimpleNamespace(start=2.05, end=2.4, word="sot?"),
                    ],
                )
                return iter([seg]), SimpleNamespace(language="sq")

        monkeypatch.setattr(clips, "_get_whisper_model", lambda _s: FakeModel())
        clips.run_transcribe_job(
            conn, settings, {"clip_id": clip_id, "revision": 1, "then_render": True}
        )

        after = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        assert after["revision"] == 2
        assert after["burn_captions"] == 1
        cues = json.loads(after["captions"])
        assert len(cues) == 2
        assert cues[0]["text"] == "Mirëdita!"
        assert cues[1]["text"] == "Si jeni sot?"
        assert after["render_job_id"] is not None
        rjob = conn.execute("SELECT * FROM jobs WHERE id = ?", (after["render_job_id"],)).fetchone()
        assert rjob["type"] == "clip_render"
        assert json.loads(rjob["payload"])["revision"] == 2
    finally:
        conn.close()


def test_transcribe_window_passes_float32_array_not_path(settings, tmp_path, monkeypatch):
    """Regression test: avoid faster-whisper's PyAV decode_audio (`metadata_errors`)."""
    import numpy as np

    storage.ensure_layout(settings)
    src = settings.media_root / "movies" / "audio_sample.mkv"
    _make_synthetic_movie(src, duration_s=4.0)

    captured: dict[str, object] = {}

    class _FakeWord:
        def __init__(self, start: float, end: float, word: str):
            self.start = start
            self.end = end
            self.word = word

    class _FakeSeg:
        def __init__(self, words):
            self.words = words

    class _FakeWhisper:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return iter([_FakeSeg([_FakeWord(0.1, 0.8, "Përshëndetje")])]), object()

    monkeypatch.setattr(clips, "_get_whisper_model", lambda _settings: _FakeWhisper())
    cues = clips.transcribe_window(
        settings, src, 0, 2_500, audio_pos=0, work_dir=tmp_path / "whisper-work"
    )
    assert isinstance(captured["audio"], np.ndarray)
    assert captured["audio"].dtype == np.float32
    assert captured["audio"].ndim == 1
    assert len(captured["audio"]) > 16_000
    assert len(cues) == 1
    assert cues[0].text == "Përshëndetje"
