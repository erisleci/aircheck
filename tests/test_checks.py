"""Checks (docs/DESIGN.md "Checks"): replays and holes in the sound, and swapping in a
cleaner airing of the same episode."""

import json
import shutil
import subprocess

import pytest

from aircheck import checks, db
from tests.test_autotrim import ENC, piece


def cut_together(src, out, spans, audio_filter=None):
    """out = the given (start, end) spans of src one after the other."""
    n = len(spans)
    parts = "".join(
        f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[v{i}];[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS[a{i}];"
        for i, (a, b) in enumerate(spans)
    )
    joined = "".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a0]"
    af = f";[a0]{audio_filter}[a]" if audio_filter else ";[a0]anull[a]"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
         "-filter_complex", parts + joined + af, "-map", "[v]", "-map", "[a]", *ENC, str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    return piece(tmp_path_factory.mktemp("ep") / "episode.ts", 300, 90)


@pytest.fixture(scope="module")
def bad_episode(episode, tmp_path_factory):
    return cut_together(
        episode, tmp_path_factory.mktemp("bad") / "bad.mkv", [(0, 50), (40, 50), (58, 90)]
    )


@pytest.fixture(scope="module")
def clean_episode(episode, tmp_path_factory):
    return cut_together(episode, tmp_path_factory.mktemp("clean") / "ok.mkv", [(0, 90)])


def test_a_replay_is_found_in_sound_and_picture(bad_episode, clean_episode):
    found = checks.replays(bad_episode)
    assert len(found) == 1, found
    r = found[0]
    assert 48 <= r["at_s"] <= 51 and 9 <= r["lag_s"] <= 11, r
    assert checks.replays(clean_episode) == []


def test_a_hole_in_the_sound(episode, tmp_path):
    gap = cut_together(
        episode,
        tmp_path / "gap.mkv",
        [(0, 60)],
        audio_filter="asetpts='if(gte(T,20),PTS+3/TB,PTS)'",
    )
    (h,) = checks.holes(gap)
    assert h["kind"] == "hole" and 19.5 <= h["at_s"] <= 20.5 and 2.5 <= h["length_s"] <= 3.5, h
    assert "drops out for 3 s" in checks.describe(h)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    db.migrate(c)
    yield c
    c.close()


def test_a_clean_repeat_is_swapped_in(episode, bad_episode, conn, tmp_path):
    # The first airing replayed 10 s and lost 8 s after them; the repeat aired whole,
    # between other programmes.
    lib = tmp_path / "lib"
    lib.mkdir()
    first = lib / "Show S01E01.mkv"
    shutil.copy2(bad_episode, first)
    ads = [piece(tmp_path / f"ad{i}.ts", 400 + i, 30) for i in range(2)]
    lst = tmp_path / "rep.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in (ads[0], episode, ads[1])))
    repeat = tmp_path / "repeat.ts"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(repeat)],
        check=True,
    )  # fmt: skip
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (path, duration_s, source_kind, health, needs_trim)
               VALUES (?, 82, 'iptv', 'ok', 0)""",
            (str(first),),
        ).lastrowid
        conn.execute("INSERT INTO copy_backups (copy_id, path) VALUES (?, ?)", (cid, str(repeat)))
    trash = tmp_path / "trash"
    trash.mkdir()

    def to_trash(p):
        return shutil.move(str(p), trash / p.name)

    problems = checks.check(conn, cid, to_trash=to_trash)
    assert problems == [], problems
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (cid,)).fetchone()
    assert 88 <= c["duration_s"] <= 92, c["duration_s"]
    assert c["health"] == "ok"
    assert any("swapped in repeat.ts" in n for n in json.loads(c["health_notes"]))
    assert (trash / "Show S01E01.mkv").exists()
    assert conn.execute("SELECT count(*) FROM copy_backups").fetchone()[0] == 0


def test_a_replay_counts_as_long_as_its_jump(episode, tmp_path):
    # The stream jumped 6 s back and carried on, so 6 s play twice; the scan may have
    # confirmed only 2 of them. The repeat lacks nothing of the copy.
    first = cut_together(episode, tmp_path / "first.mkv", [(0, 50), (44, 90)])
    replay = {"kind": "replay", "at_s": 50.0, "lag_s": 6.0, "length_s": 2.0}
    lu = checks.line_up(first, episode, [replay])
    assert lu is not None
    assert lu.missing_in_other_s < checks.SWAP_MAX_LOSS_S, lu


def test_the_next_episodes_opening_doesnt_hide_the_copy():
    # The repeat also holds the opening titles of the next episode, the same sound as
    # the copy's first 68 s; the copy itself sits 244 s in, with a jump at 900 s.
    p = checks.PER_S
    runs = [(0, 15 * p, 244 * p), (0, 68 * p, 1570 * p), (0, 867 * p, 244 * p),
            (912 * p, 1311 * p, 258 * p)]  # fmt: skip
    assert checks._chain(runs) == [(0, 867 * p, 244 * p), (912 * p, 1311 * p, 258 * p)]


def test_a_copy_without_faults_keeps_its_file(episode, clean_episode, conn, tmp_path):
    good = tmp_path / "good.mkv"
    shutil.copy2(clean_episode, good)
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (path, duration_s, source_kind, health, needs_trim)
               VALUES (?, 90, 'iptv', 'ok', 0)""",
            (str(good),),
        ).lastrowid
        conn.execute("INSERT INTO copy_backups (copy_id, path) VALUES (?, ?)", (cid, str(episode)))
    assert checks.check(conn, cid, to_trash=lambda p: p) == []
    assert good.exists()
    c = conn.execute("SELECT health, health_notes FROM copies WHERE id = ?", (cid,)).fetchone()
    assert c["health"] == "ok" and c["health_notes"] is None
