"""Auto-trim (docs/DESIGN.md "Auto-trim"), on made-up recordings: a channel's idents
around films that differ, learned from three trims made by hand."""

import subprocess

import pytest

from aircheck import autotrim, db

ENC = ["-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-c:a", "aac", "-ar", "48000"]


def tune(seed: int) -> str:
    """Two voices stepping through notes picked by seed: a fingerprint tells seeds apart
    (noise all sounds alike to it)."""
    a, b = 1 + seed * 0.0137, 1 + seed * 0.0291
    return (
        f"aevalsrc=0.5*sin(2*PI*t*220*pow(2\\,floor(12*abs(sin(floor(t*4)*{a}*12.9898)))/12))"
        f"+0.3*sin(2*PI*t*330*pow(2\\,floor(12*abs(sin(floor(t*3)*{b}*7.233)))/12)):s=16000"
    )


def piece(path, seed: int, seconds: float, rule: int = 30):
    """A picture that never repeats (a new generation each half second, as a real picture
    changes slowly next to a fifth of a second) and a tune, both set by seed."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"cellauto=s=80x45:rule={rule}:r=2:seed={seed},fps=25,"
                              "scale=160:90:flags=neighbor",
         "-f", "lavfi", "-i", tune(seed),
         "-t", str(seconds), *ENC, "-f", "mpegts", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    d = tmp_path_factory.mktemp("parts")
    return {
        "before": piece(d / "before.ts", 901, 20),  # the channel's ident before a film
        "after": piece(d / "after.ts", 902, 20, rule=110),  # ... and after it
        **{f"ad{i}": piece(d / f"ad{i}.ts", 100 + i, 30) for i in range(12)},
        **{f"film{i}": piece(d / f"film{i}.ts", 200 + i, 90) for i in range(6)},
    }


def recording(parts, out, i: int, sound_late_s: float = 0.0):
    """ads, ident, film i (90 s), ident, ads: the film runs 50-140 s."""
    seq = [parts[f"ad{2 * i}"], parts["before"], parts[f"film{i}"], parts["after"],
           parts[f"ad{2 * i + 1}"]]  # fmt: skip
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in seq))
    joined = out.with_suffix(".ts")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(joined)],
        check=True,
    )  # fmt: skip
    shift = ["-itsoffset", str(sound_late_s)] if sound_late_s else []
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(joined), *shift,
         "-i", str(joined), "-map", "0:v", "-map", "1:a", "-c", "copy", str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def learned_db(parts, tmp_path_factory):
    """Three hand-trimmed recordings learned once per module, cloned into each test's DB."""
    d = tmp_path_factory.mktemp("learned")
    c = db.connect(d / "learned.db")
    db.migrate(c)
    for i in range(3):  # three trims by hand teach it
        rec = recording(parts, d / f"r{i}.mkv", i)
        cid = add_copy(c, rec, i)
        assert autotrim.learn(c, copy(c, cid), rec, 50.0, 140.0) == 2
    yield c
    c.close()


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    db.migrate(c)
    yield c
    c.close()


@pytest.fixture
def trained_conn(learned_db, tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    learned_db.backup(c)
    yield c
    c.close()


def add_copy(conn, path, i):
    with conn:
        return conn.execute(
            """INSERT INTO copies (path, duration_s, source_kind, source_ref, health, needs_trim)
               VALUES (?, 190, 'iptv', ?, 'ok', 1)""",
            (str(path), f"testchannel:{1000 + i}"),
        ).lastrowid


def copy(conn, cid):
    return conn.execute("SELECT * FROM copies WHERE id = ?", (cid,)).fetchone()


def test_a_film_is_cut_where_the_channels_idents_play(parts, trained_conn, tmp_path):
    conn = trained_conn
    cid = add_copy(conn, recording(parts, tmp_path / "new.mkv", 3), 3)
    p = autotrim.plan(conn, copy(conn, cid))
    assert p.sure, p.why
    # Wide rather than into the film: never late at the start, never early at the end.
    assert 47.0 <= p.start_s <= 50.0, p
    assert 140.0 <= p.end_s <= 143.0, p

    # Queued as an automatic trim (which doesn't teach), and only once.
    assert autotrim.run(conn, cid).sure
    job = conn.execute("SELECT payload FROM jobs WHERE type = 'trim'").fetchone()
    assert '"auto": true' in job[0]
    assert autotrim.run(conn, cid) is None


def test_sound_out_of_step_with_the_picture_is_not_trimmed_around(parts, trained_conn, tmp_path):
    conn = trained_conn
    cid = add_copy(conn, recording(parts, tmp_path / "late.mkv", 4, sound_late_s=6), 4)
    p = autotrim.plan(conn, copy(conn, cid))
    assert not p.sure and "out of step" in p.why
    assert p.av_offset_s is not None and abs(p.av_offset_s + 6) < 1, p


def test_too_few_trims_to_learn_from(parts, conn, tmp_path):
    cid = add_copy(conn, recording(parts, tmp_path / "r0.mkv", 0), 0)
    autotrim.learn(conn, copy(conn, cid), tmp_path / "r0.mkv", 50.0, 140.0)
    other = add_copy(conn, recording(parts, tmp_path / "r1.mkv", 1), 1)
    p = autotrim.plan(conn, copy(conn, other))
    assert not p.sure and "only 1 trims" in p.why


def test_unknown_channel_recording_tries_learned_channels(parts, trained_conn, tmp_path):
    conn = trained_conn
    rec_path = recording(parts, tmp_path / "external.mkv", 5)
    with conn:
        cid = conn.execute(
            """INSERT INTO copies (path, duration_s, source_kind, source_ref, health, needs_trim)
               VALUES (?, 190, 'site', 'files:deadbeef', 'ok', 1)""",
            (str(rec_path),),
        ).lastrowid

    p = autotrim.plan(conn, copy(conn, cid))
    assert p.sure, p.why
    assert any("matched testchannel" in note for note in p.notes), p.notes
    assert 47.0 <= p.start_s <= 50.0, p
    assert 140.0 <= p.end_s <= 143.0, p
    # Unknown-channel copies must not teach channel edges.
    assert autotrim.learn(conn, copy(conn, cid), rec_path, 50.0, 140.0) == 0
