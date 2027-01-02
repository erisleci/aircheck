import atexit
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from aircheck import db, storage
from aircheck.ingest import Hints, Ingester, IngestError, hints_from_filename, sidecar_path
from aircheck.langcheck import Clip, LangResult, decide
from aircheck.matcher import Matcher
from aircheck.media import ProbeError
from tests.test_matcher import FakeTmdb

_CLIP_CACHE_TMP = tempfile.TemporaryDirectory(prefix="aircheck-test-ingest-")
atexit.register(_CLIP_CACHE_TMP.cleanup)
_CLIP_CACHE: dict[tuple[str, float, str, bool, bool], Path] = {}


def make_clip(path: Path, *, seconds=4, size="320x240", black=False, audio=True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (path.suffix.lower(), seconds, size, black, audio)
    cached = _CLIP_CACHE.get(key)
    if cached is None:
        cached = Path(_CLIP_CACHE_TMP.name) / f"clip_{len(_CLIP_CACHE)}{path.suffix}"
        src = f"color=c=black:s={size}:d={seconds}" if black else f"testsrc2=s={size}:d={seconds}"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-g", "5", "-pix_fmt", "yuv420p"]
        if audio:
            cmd += ["-c:a", "aac", "-shortest"]
        subprocess.run([*cmd, str(cached)], check=True)
        _CLIP_CACHE[key] = cached
    shutil.copy2(cached, path)
    return path


class FakeDetector:
    def __init__(self, result: LangResult):
        self.result = result
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        return self.result


SQ = LangResult("sq", "sq", [Clip(10, 20, {"sq": 0.9})] * 3)
EN = LangResult("other", "en", [Clip(10, 20, {"en": 0.95, "sq": 0.0})] * 3)
UNSURE = LangResult("unsure", None, [])


@pytest.fixture
def env(settings):
    storage.ensure_layout(settings)
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    refreshed = []

    def build(detector=None):
        detector = detector or FakeDetector(SQ)
        return Ingester(
            settings,
            conn,
            Matcher(conn, FakeTmdb()),
            detector,
            refresh=lambda: refreshed.append(1),
            health_gap_s=1.0,
        )

    yield settings, conn, build, refreshed
    conn.close()


def inbox(settings) -> Path:
    return settings.scratch_root / "inbox"


def audio_language(path: Path) -> str | None:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream_tags=language",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return out or None


def test_filed_with_tmdb_hint(env):
    s, conn, build, refreshed = env
    src = make_clip(inbox(s) / "lion.mp4")
    sidecar_path(src).write_text(
        json.dumps(
            {
                "tmdb_id": 8587,
                "dub_label": "Jess",
                "source_kind": "site",
                "source_ref": "x/1",
                "audio_lang": "sq",
            }
        )
    )
    det = FakeDetector(SQ)
    r = build(det).ingest(src)

    folder = "The Lion King (1994) [tmdbid-8587]"
    assert r.status == "filed" and r.health == "ok"
    assert r.path == s.media_root / "movies" / folder / f"{folder} - Jess.mkv"
    assert r.path.is_file() and not src.exists() and not sidecar_path(src).exists()
    assert det.calls == 0  # the source guarantees Albanian
    assert audio_language(r.path) == "alb"
    nfo = ET.parse(r.path.with_suffix(".nfo")).getroot()
    assert nfo.findtext("title") == "Mbreti Luan"  # TMDB's Albanian title
    assert nfo.findtext("originaltitle") == "The Lion King"
    assert nfo.findtext("uniqueid") == "8587"
    assert nfo.findtext("lockedfields") == "Name"
    row = conn.execute("SELECT * FROM copies").fetchone()
    assert (row["title_id"], row["dub_label"], row["audio_lang"], row["height"]) == (
        r.title_id,
        "Jess",
        "sq",
        240,
    )
    assert row["source_kind"] == "site" and row["needs_trim"] == 0
    assert refreshed == [1]


def test_filename_only_from_inbox(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "Shrek (2001) - Jess.mkv")
    r = build().ingest(src)
    assert r.status == "filed"
    assert r.path.name == "Shrek (2001) [tmdbid-808] - Jess.mkv"
    assert conn.execute("SELECT audio_lang FROM copies").fetchone()[0] == "sq"


def test_unmatched_goes_to_unsorted_and_is_kept(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "random home video.mp4")
    r = build().ingest(src)
    assert r.status == "unsorted"
    assert r.path == s.media_root / "unsorted" / "random home video.mkv"
    row = conn.execute("SELECT title_id, review FROM copies").fetchone()
    assert row["title_id"] is None
    assert json.loads(row["review"])["hints"]["title_en"] == "random home video"
    # A second file with the same name doesn't overwrite the first.
    r2 = build().ingest(make_clip(inbox(s) / "random home video.mp4"))
    assert r2.path.name == "random home video (2).mkv"


def test_other_language_deleted(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "Shrek (2001).mkv")
    sidecar = sidecar_path(src)
    sidecar.write_text(json.dumps({"tmdb_id": 808, "check_language": True}))
    r = build(FakeDetector(EN)).ingest(src)
    assert r.status == "other_language"
    assert r.path is None and r.copy_id is None and r.audio_lang == "en"
    assert not src.exists() and not sidecar.exists()
    assert not (s.media_root / "unsorted" / "other-language").exists()
    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 0


def test_unsure_language_is_suspect(env):
    s, _, build, _ = env
    src = make_clip(inbox(s) / "Shrek (2001).mkv")
    sidecar_path(src).write_text(json.dumps({"tmdb_id": 808, "check_language": True}))
    r = build(FakeDetector(UNSURE)).ingest(src)
    assert r.status == "filed" and r.health == "suspect"
    assert "language unsure" in r.notes


def test_iptv_recording_needs_trim(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "rec.ts")
    sidecar_path(src).write_text(json.dumps({"tmdb_id": 808, "source_kind": "iptv"}))
    r = build().ingest(src)
    assert r.status == "filed"
    assert conn.execute("SELECT needs_trim FROM copies").fetchone()[0] == 1


def test_downloaded_recording_needs_trim(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "rec.mp4")
    hints = {"tmdb_id": 808, "source_kind": "site", "needs_trim": True}
    sidecar_path(src).write_text(json.dumps(hints))
    r = build().ingest(src)
    assert r.status == "filed"
    assert conn.execute("SELECT needs_trim FROM copies").fetchone()[0] == 1


def test_upgrade_moves_old_copy_to_trash(env):
    s, conn, build, _ = env
    first = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv", size="320x240"))
    second = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv", size="640x480"))
    assert second.status == "upgraded" and second.path == first.path
    rows = conn.execute("SELECT height FROM copies").fetchall()
    assert [r["height"] for r in rows] == [480]
    trashed = sorted(p.name for p in (s.media_root / "trash").iterdir())
    assert any(n.endswith("Jess.mkv") for n in trashed)
    assert any(n.endswith("Jess.nfo") for n in trashed)


def test_lower_quality_duplicate_goes_to_trash(env):
    s, conn, build, _ = env
    build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv", size="640x480"))
    r = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv", size="320x240"))
    assert r.status == "duplicate"
    assert r.path.parent == s.media_root / "trash"
    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 1


def test_different_dub_is_a_second_version(env):
    s, conn, build, _ = env
    build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv"))
    r = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Studio Suprem.mkv"))
    assert r.status == "filed"
    assert sorted(p.name for p in r.path.parent.glob("*.mkv")) == [
        "Shrek (2001) [tmdbid-808] - Jess.mkv",
        "Shrek (2001) [tmdbid-808] - Studio Suprem.mkv",
    ]


def test_health_black_and_expected_duration(env):
    s, _, build, _ = env
    r = build().ingest(make_clip(inbox(s) / "Shrek (2001).mkv", black=True, seconds=4))
    assert r.health == "suspect" and any("black" in n for n in r.notes)

    src = make_clip(inbox(s) / "short.mkv", seconds=3)
    sidecar_path(src).write_text(json.dumps({"tmdb_id": 10020, "expected_duration_s": 60}))
    r = build().ingest(src)
    assert r.health == "bad" and any("expected length" in n for n in r.notes)
    assert r.status == "filed"  # a bad copy is still kept until a good one replaces it


def test_no_audio_is_bad(env):
    s, _, build, _ = env
    r = build().ingest(make_clip(inbox(s) / "Shrek (2001).mkv", audio=False))
    assert r.health == "bad" and "no audio stream" in r.notes


def test_missing_marker_refuses_and_keeps_source(env):
    s, conn, build, _ = env
    src = make_clip(inbox(s) / "Shrek (2001).mkv")
    for m in s.marker_paths:
        m.unlink()
    with pytest.raises(storage.MediaUnavailable):
        build().ingest(src)
    assert src.exists()
    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 0


def test_not_a_video_raises_and_keeps_source(env):
    s, _, build, _ = env
    src = inbox(s) / "notes.mkv"
    src.write_text("hello")
    with pytest.raises(ProbeError):
        build().ingest(src)
    assert src.exists()


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "Monsters vs Aliens (2009) [tmdbid-15512] - unknown.mkv",
            Hints(title_en="Monsters vs Aliens", year=2009, tmdb_id=15512),
        ),
        ("Shrek (2001) - Jess.mkv", Hints(title_en="Shrek", year=2001, dub_label="Jess")),
        ("Bambi.1942.mkv", Hints(title_en="Bambi 1942")),
        ("film [tmdbid-12].mp4", Hints(title_en="film", tmdb_id=12)),
    ],
)
def test_hints_from_filename(name, expected):
    assert hints_from_filename(Path(name)) == expected


def test_language_decision():
    def c(speech, **probs):
        return Clip(0, speech, probs)

    # Monsters vs Aliens, small model, real numbers: short noisy clips, long sq ones.
    monsters = [
        c(13, hu=0.20, sq=0.03),
        c(27, sq=0.58),
        c(11, ru=0.65, sq=0.0),
        c(26, sq=0.91),
        c(20, sq=0.81),
    ]
    r = decide(monsters)
    assert r.verdict == "sq" and 0.5 < r.scores["sq"] < 0.65
    # Age of the Great Dinosaurs: English.
    dinos = [c(20, cy=0.514, en=0.456, sq=0.0), c(20, en=0.957, sq=0.0), c(25, en=0.997, sq=0.0)]
    assert decide(dinos).lang == "en"
    # Mixed and weak: unsure.
    assert decide([c(20, en=0.5, sq=0.3), c(20, de=0.6, sq=0.2), c(20, sq=0.3)]).verdict == "unsure"
    # Too few usable clips: unsure even if they agree.
    assert decide([c(20, sq=0.9), c(20, sq=0.9)]).verdict == "unsure"
    assert decide([]).verdict == "unsure"


def test_stale_copy_row_is_replaced(env):
    s, conn, build, _ = env
    first = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv"))
    first.path.unlink()  # deleted by hand
    r = build().ingest(make_clip(inbox(s) / "Shrek (2001) - Jess.mkv"))
    assert r.status == "filed"
    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 1


def test_no_language_check_unless_asked(env):
    s, conn, build, _ = env
    det = FakeDetector(EN)
    r = build(det).ingest(make_clip(inbox(s) / "Shrek (2001).mkv"))
    assert det.calls == 0
    assert r.status == "filed" and r.audio_lang == "sq"
    assert audio_language(r.path) == "alb"


def test_refile_unsorted_copy_under_the_picked_film(env):
    s, conn, build, refreshed = env
    ing = build()
    r = ing.ingest(make_clip(inbox(s) / "random home video.mp4"))
    assert r.status == "unsorted"
    out = ing.refile(r.copy_id, tmdb_id=10020)
    assert out.status == "filed"
    folder = s.media_root / "movies" / "Beauty and the Beast (1991) [tmdbid-10020]"
    assert out.path == folder / f"{folder.name} - unknown.mkv"
    assert out.path.exists() and out.path.with_suffix(".nfo").exists()
    assert not r.path.exists()
    rows = conn.execute("SELECT id, title_id, path FROM copies").fetchall()
    assert len(rows) == 1 and rows[0]["title_id"] is not None and rows[0]["id"] != r.copy_id


def test_refile_wrong_film_cleans_old_folder(env):
    s, conn, build, _ = env
    ing = build()
    r = ing.ingest(make_clip(inbox(s) / "x.mp4"), Hints(tmdb_id=808, dub_label="Jess"))
    old_folder = r.path.parent
    out = ing.refile(r.copy_id, tmdb_id=10020)
    assert out.path.name == "Beauty and the Beast (1991) [tmdbid-10020] - Jess.mkv"
    assert not old_folder.exists()
    # Refiling under the film it already has is a no-op, not a "duplicate" to trash.
    again = ing.refile(out.copy_id, tmdb_id=10020)
    assert again.path == out.path and out.path.exists()


def test_relabel_renames_file_and_nfo(env):
    s, conn, build, _ = env
    ing = build()
    r = ing.ingest(make_clip(inbox(s) / "x.mp4"), Hints(tmdb_id=808))
    assert r.path.name.endswith(" - unknown.mkv")
    new = ing.relabel(r.copy_id, "Jess Discographic")
    assert new.name == "Shrek (2001) [tmdbid-808] - Jess Discographic.mkv"
    assert new.exists() and not r.path.exists() and not r.path.with_suffix(".nfo").exists()
    tags = [e.text for e in ET.parse(new.with_suffix(".nfo")).getroot().iter("tag")]
    assert "Dub: Jess Discographic" in tags
    row = conn.execute("SELECT dub_label, path FROM copies").fetchone()
    assert (row["dub_label"], row["path"]) == ("Jess Discographic", str(new))
    # The film's default dub is kept by label, so it follows a new one.
    conn.execute("UPDATE titles SET default_dub = 'Jess Discographic'")
    ing.relabel(r.copy_id, "Jess Discographic (1st dub)")
    assert conn.execute("SELECT default_dub FROM titles").fetchone()[0].endswith("(1st dub)")
    ing.relabel(r.copy_id, "Jess Discographic")
    # A second copy can't take a label the film already has.
    r2 = ing.ingest(make_clip(inbox(s) / "y.mp4"), Hints(tmdb_id=808, dub_label="Other"))
    with pytest.raises(IngestError):
        ing.relabel(r2.copy_id, "Jess Discographic")


def test_relabel_job_ends_when_the_label_is_taken(env):
    from aircheck import jobs
    from aircheck.services import job_handlers

    s, conn, build, _ = env
    ing = build()
    ing.ingest(make_clip(inbox(s) / "x.mp4"), Hints(tmdb_id=808, dub_label="Jess"))
    r = ing.ingest(make_clip(inbox(s) / "y.mp4"), Hints(tmdb_id=808, dub_label="Other"))
    job_id = jobs.enqueue(conn, "relabel", {"copy_id": r.copy_id, "label": "Jess"})
    assert jobs.run_one(conn, {"relabel": job_handlers(s)(conn)["relabel"]})
    status = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
    label = conn.execute("SELECT dub_label FROM copies WHERE id = ?", (r.copy_id,)).fetchone()[0]
    assert (status, label) == ("done", "Other") and r.path.exists()


def test_folder_names_keep_colons_slashes_and_dots_readable():
    from aircheck.ingest import folder_name, safe_name

    def row(title, year=2000, tmdb=1):
        return {
            "title_en": title,
            "original_title": None,
            "title_sq": None,
            "year": year,
            "tmdb_id": tmdb,
        }

    assert folder_name(row("Ice Age: Continental Drift")) == (
        "Ice Age - Continental Drift (2000) [tmdbid-1]"
    )
    assert folder_name(row("The Bugs Bunny/Road Runner Movie")).startswith(
        "The Bugs Bunny-Road Runner Movie ("
    )
    assert folder_name(row("Titan A.E.")).startswith("Titan A.E. (")
    assert folder_name(row("Who Killed Cock Robin?")).startswith("Who Killed Cock Robin (")
    assert folder_name(row("Titanic: The Legend Goes On...")).startswith(
        "Titanic - The Legend Goes On... ("
    )
    # A name that ends the file keeps no trailing dot.
    assert safe_name("Studio Inc.") == "Studio Inc"
    assert safe_name("Dub: Studio") == "Dub - Studio"


def test_rename_folders_moves_films_named_the_old_way(env):
    s, conn, build, refreshed = env
    ing = build()
    r = ing.ingest(make_clip(inbox(s) / "x.mp4"), Hints(tmdb_id=808, dub_label="Jess"))
    good = r.path.parent.name
    # File it the way the old naming did, poster and all.
    old = r.path.parent.with_name("Shrek Old Name (2001) [tmdbid-808]")
    r.path.parent.rename(old)
    for f in old.iterdir():
        f.rename(old / f.name.replace(good, old.name))
    (old / "poster.jpg").write_bytes(b"x")
    old_mkv = old / f"{old.name} - Jess.mkv"
    with conn:
        conn.execute("UPDATE copies SET path = ?", (str(old_mkv),))
    refreshed.clear()

    assert ing.rename_folders() == 1
    new = s.media_root / "movies" / good
    assert not old.exists()
    assert sorted(f.name for f in new.iterdir()) == sorted(
        ["poster.jpg", f"{good} - Jess.mkv", f"{good} - Jess.nfo"]
    )
    assert conn.execute("SELECT path FROM copies").fetchone()["path"] == str(
        new / f"{good} - Jess.mkv"
    )
    assert refreshed
    assert ing.rename_folders() == 0  # nothing left to do


def test_remux_retries_with_setts_on_unknown_timestamp(tmp_path, monkeypatch):
    from aircheck import media
    from aircheck.ingest import _remux

    src = make_clip(tmp_path / "rec.ts")
    dest = tmp_path / "out.mkv"
    probe = media.probe(src)

    real_run = subprocess.run
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                cmd,
                234,
                stdout="",
                stderr="[matroska] Can't write packet with unknown timestamp\n",
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("aircheck.ingest.subprocess.run", fake_run)
    out = _remux(src, dest, probe, "Test", "sq")
    assert out.is_file()
    assert len(calls) == 2
    assert "-bsf:v" in calls[1] and "-bsf:a:0" in calls[1]
    assert media.probe(out).duration_s > 0


def _chop_adts_header(ts: Path, nth_pes: int) -> None:
    """Overwrite the ADTS header at the start of the nth audio PES with frame data, so
    the frame's tail stands alone, like the stub of a frame a dropout cut short."""
    d = bytearray(ts.read_bytes())
    seen = 0
    for i in range(0, len(d), 188):
        pk = d[i : i + 188]
        if pk[0] != 0x47 or not pk[1] & 0x40:
            continue
        o = 4 + (1 + pk[4] if pk[3] >> 4 & 2 else 0)
        if pk[o : o + 4] != b"\x00\x00\x01\xc0":
            continue
        seen += 1
        if seen == nth_pes:
            h = i + o + 9 + pk[o + 8]
            d[h : h + 7] = b"\x21\x0a\x55\x55\x55\x55\x55"
            ts.write_bytes(d)
            return
    raise AssertionError("not that many audio PES")


def test_remux_drops_a_broken_aac_frame(tmp_path):
    """A dropout cut an AAC frame short and the recording carried on from the backup:
    MKV refuses the stub, so it is dropped and everything else is copied."""
    from aircheck import media
    from aircheck.ingest import _broken_adts, _remux

    src = make_clip(tmp_path / "rec.ts")
    _chop_adts_header(src, 5)
    probe = media.probe(src)
    plain = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0", "-c", "copy",
         "-f", "matroska", str(tmp_path / "plain.mkv")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert "ADTS" in plain.stderr  # what the failed ingest hit
    assert len(_broken_adts(src, 0)) == 1
    out = _remux(src, tmp_path / "out.mkv", probe, "Test", "sq")
    got = media.probe(out)
    assert got.audio and got.duration_s == pytest.approx(probe.duration_s, abs=0.2)


def test_source_stays_when_the_remux_is_short(env, tmp_path):
    """A download cut short still claims its full length in its header; ffmpeg copies
    what is there and reports success."""
    s, conn, build, _ = env
    d = make_clip(tmp_path / "whole.mkv", seconds=30).read_bytes()
    src = inbox(s) / "film.mkv"
    src.write_bytes(d[: len(d) // 3])
    with pytest.raises(IngestError, match="the source stays"):
        build().ingest(src)
    assert src.is_file()
    assert not list(s.media_root.rglob("*.mkv"))
    assert conn.execute("SELECT count(*) FROM copies").fetchone()[0] == 0


def test_a_file_the_catalog_does_not_know_goes_to_trash(env, tmp_path):
    s, conn, build, _ = env
    dest = s.media_root / "movies" / "x.mkv"
    dest.write_bytes(b"put here by hand")
    build()._make_way(dest, tmp_path / "src.mkv")
    assert not dest.exists()
    assert [p.read_bytes() for p in (s.media_root / "trash").iterdir()] == [b"put here by hand"]


def test_broken_adts_finds_nothing_in_a_clean_recording(tmp_path):
    from aircheck.ingest import _broken_adts

    assert _broken_adts(make_clip(tmp_path / "rec.ts"), 0) == []


def test_language_check_skips_damaged_packets():
    import av

    from aircheck.langcheck import _frames

    class Packet:
        def __init__(self, frames):
            self.frames = frames

        def decode(self):
            if self.frames is None:
                raise av.error.InvalidDataError(1094995529, "damaged")
            return self.frames

    class Container:
        def demux(self, stream):
            return [Packet([1]), Packet(None), Packet([2])]

    assert list(_frames(Container(), None)) == [1, 2]
