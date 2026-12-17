"""Checks: faults a recording can leave in a copy (docs/DESIGN.md "Checks").

After every trim a copy is checked for:

- replays: the provider lost its feed and sent again what it had already sent, so a
  stretch of the episode plays twice (often with the bit after it missing). Heard as
  the sound repeating itself seconds to minutes later, then seen: the pictures repeat
  too (music under rolling credits repeats its sound, not its picture).
- holes in the sound: the audio has no packets for a while (silence when played).

A fault marks the copy suspect, with a note saying where. When the episode aired again
(ingest keeps the repeat in trash/repeats/ and lists it in copy_backups), the repeat is
lined up with the copy by its sound; if the copy has a fault or a gap the repeat
doesn't, the matching stretch of the repeat replaces it (the old file goes to trash).
Sound out of step with the picture is caught by auto-trim, which sees the idents.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import fingerprint, media
from .recorder import picture_repeats

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
PER_S = fingerprint.ITEMS_PER_S
REPLAY_LAG_S = (3, 600)  # how far back a replay can jump
REPLAY_MIN_S = 4
REPLAY_MAX_BITS = 2.5
HOLE_MIN_S = 2.0  # a hole in the sound this long is a fault
HOLES_TOTAL_S = 10.0  # ... and so are this many seconds of short ones
NOTE = "check: "  # prefix of the notes a check writes, so the next one can replace them
SWAP_MIN_GAIN_S = 3.0  # the repeat has to hold at least this much the copy lacks...
SWAP_MAX_LOSS_S = 3.0  # ... and lack at most this much of it (stretches blur by ~2 s)


def clock(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


# ---- replays --------------------------------------------------------------------------


def _self_matches(fp: list[int]) -> list[tuple[float, float, float]]:
    """(at, lag, length) in seconds: stretches of the sound that repeat what it played
    lag seconds before. Silence and steady tones match themselves anywhere, so a
    stretch needs varied values to count."""
    where: dict[int, list[int]] = {}
    for j, v in enumerate(fp):
        where.setdefault(v, []).append(j)
    bucket = int(4 * PER_S)
    lo, hi = int(REPLAY_LAG_S[0] * PER_S), int(REPLAY_LAG_S[1] * PER_S)
    votes: Counter[tuple[int, int]] = Counter()
    for i, v in enumerate(fp):
        ps = where[v]
        if len(ps) > 40:  # a value heard everywhere: silence
            continue
        for j in ps:
            if j >= i:
                break
            if lo <= i - j <= hi:
                votes[(i - j, i // bucket)] += 1
    w = int(REPLAY_MIN_S * PER_S)

    def err(i: int, lag: int) -> int:
        return sum((fp[i + k] ^ fp[i + k - lag]).bit_count() for k in range(w))

    hits = []
    for (lag, b), n in votes.most_common():
        if n < 3:
            break
        done = False
        for lg in (lag - 1, lag, lag + 1):
            for i in range(max(lg, b * bucket - w), min(len(fp) - w, (b + 1) * bucket)):
                if err(i, lg) <= REPLAY_MAX_BITS * w and len(set(fp[i : i + w])) > w // 2:
                    e = i + w
                    while e < len(fp) - w and err(e - w + 1, lg) <= REPLAY_MAX_BITS * w:
                        e += 1
                    hits.append((i / PER_S, lg / PER_S, (e - i) / PER_S))
                    done = True
                    break
            if done:
                break
    hits.sort()
    out: list[tuple[float, float, float]] = []
    for h in hits:
        if out and h[0] <= out[-1][0] + out[-1][2] + 2:
            continue  # the same jump heard at another lag
        out.append(h)
    return out


def replays(path: Path, start_s: float = 0.0, duration_s: float | None = None) -> list[dict]:
    """Stretches between start_s and start_s + duration_s that play again what came
    lag seconds before, in the sound and the picture."""
    fp = fingerprint.compute(path, start_s, duration_s, timeline=True)
    found = []
    for at, lag, length in _self_matches(fp):
        t = start_s + at
        if picture_repeats(path, t, lag):
            found.append({"kind": "replay", "at_s": round(t, 1), "lag_s": round(lag, 1),
                          "length_s": round(length, 1)})  # fmt: skip
    return found


def holes(path: Path) -> list[dict]:
    """Holes in the sound worth a note: each one HOLE_MIN_S or longer, or all the short
    ones together when they add up to HOLES_TOTAL_S."""
    hs = fingerprint.audio_holes(path)
    big = [{"kind": "hole", "at_s": round(at, 1), "length_s": round(g, 1)} for at, g in hs
           if g >= HOLE_MIN_S]  # fmt: skip
    small = [(at, g) for at, g in hs if g < HOLE_MIN_S]
    total = sum(g for _, g in small)
    if total >= HOLES_TOTAL_S:
        big.append({"kind": "holes", "at_s": round(small[0][0], 1),
                    "until_s": round(small[-1][0], 1), "count": len(small),
                    "length_s": round(total, 1)})  # fmt: skip
    return big


def describe(p: dict) -> str:
    if p["kind"] == "replay":
        return (
            f"at {clock(p['at_s'])} the picture and sound jump {p['lag_s']:.0f} s back for"
            f" {p['length_s']:.0f} s (the provider replayed its buffer)"
        )
    if p["kind"] == "hole":
        return f"the sound drops out for {p['length_s']:.0f} s at {clock(p['at_s'])}"
    if p["kind"] == "holes":
        return (
            f"the sound keeps dropping out between {clock(p['at_s'])} and"
            f" {clock(p['until_s'])} ({p['count']} gaps, {p['length_s']:.0f} s in all)"
        )
    if p["kind"] == "av":
        side = "ahead of" if p["offset_s"] > 0 else "behind"
        return f"the sound runs {abs(p['offset_s']):.0f} s {side} the picture"
    return p["kind"]


def scan(path: Path) -> list[dict]:
    return replays(path) + holes(path)


# ---- the copy -------------------------------------------------------------------------


def _set_problems(conn: sqlite3.Connection, c: sqlite3.Row, problems: list[dict]) -> None:
    """Store the check and mark the copy: suspect with notes while it has faults, back
    to its health from before once a later check finds none."""
    notes = [n for n in json.loads(c["health_notes"] or "[]") if not n.startswith(NOTE)]
    prev = conn.execute("SELECT * FROM copy_checks WHERE copy_id = ?", (c["id"],)).fetchone()
    flagged = prev["flagged_health"] if prev else None
    health = c["health"]
    if problems:
        notes += [NOTE + describe(p) for p in problems]
        if health != "suspect":
            flagged, health = health, "suspect"
    elif flagged is not None:
        health, flagged = flagged, None
    with conn:
        conn.execute(
            """INSERT OR REPLACE INTO copy_checks (copy_id, checked_at, problems, flagged_health)
               VALUES (?, unixepoch(), ?, ?)""",
            (c["id"], json.dumps(problems), flagged),
        )
        conn.execute(
            "UPDATE copies SET health = ?, health_notes = ? WHERE id = ?",
            (health, json.dumps(notes, ensure_ascii=False) if notes else None, c["id"]),
        )


def add_problem(conn: sqlite3.Connection, copy_id: int, problem: dict) -> None:
    """Record a fault found elsewhere (auto-trim's sound out of step) with the rest."""
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        return
    prev = conn.execute("SELECT problems FROM copy_checks WHERE copy_id = ?", (copy_id,)).fetchone()
    old = json.loads(prev["problems"] or "[]") if prev else []
    _set_problems(conn, c, [p for p in old if p["kind"] != problem["kind"]] + [problem])


def check(
    conn: sqlite3.Connection, copy_id: int, *, to_trash: Callable[[Path], Path] | None = None
) -> list[dict] | None:
    """Check a copy; swap in a cleaner airing when one is kept. Returns its faults
    (after any swap), or None when there's no such file."""
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None or not Path(c["path"]).exists():
        return None
    path = Path(c["path"])
    problems = scan(path)
    prev = conn.execute("SELECT problems FROM copy_checks WHERE copy_id = ?", (copy_id,)).fetchone()
    kept = [p for p in json.loads(prev["problems"] or "[]") if p["kind"] == "av"] if prev else []
    _set_problems(conn, c, problems + kept)
    log.info("check: copy %s, %s", copy_id, "; ".join(map(describe, problems)) or "clean")
    if to_trash is not None and not c["needs_trim"]:
        for b in conn.execute(
            "SELECT * FROM copy_backups WHERE copy_id = ? ORDER BY added_at", (copy_id,)
        ).fetchall():
            bp = Path(b["path"])
            if not bp.exists():
                with conn:
                    conn.execute(
                        "DELETE FROM copy_backups WHERE copy_id = ? AND path = ?",
                        (copy_id, b["path"]),
                    )
                continue
            done = swap_if_better(conn, c, bp, problems, to_trash)
            with conn:
                conn.execute(
                    "DELETE FROM copy_backups WHERE copy_id = ? AND path = ?", (copy_id, b["path"])
                )
            if done:
                return check(conn, copy_id, to_trash=None)
    return problems + kept


# ---- swapping in a repeat -------------------------------------------------------------


@dataclass
class Lineup:
    b_start: float  # where the copy's content starts and ends in the other airing
    b_end: float
    missing_in_copy_s: float  # sound in that stretch of the other airing the copy lacks
    missing_in_other_s: float  # sound in the copy the other airing lacks


def _chain(runs: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """The copy's shared stretches (start, end, offset into the other airing), merged
    where they are one stretch, and in the other airing's order: a stretch that goes
    back in it is the copy playing something twice (a replay), and is left out.
    A stretch mostly inside a longer one at another offset is the same sound heard
    elsewhere in the other airing (a show's opening titles, at the start of the next
    episode), and is left out too."""
    runs = sorted(r for r in runs if r[1] - r[0] >= 5 * PER_S)
    merged: list[list[int]] = []
    for s, e, off in runs:
        m = next(
            (m for m in reversed(merged) if abs(off - m[2]) <= 0.6 * PER_S and s <= m[1] + PER_S),
            None,
        )
        if m:
            if e - s > m[1] - m[0]:
                m[2] = off
            m[1] = max(m[1], e)
        else:
            merged.append([s, e, off])

    def shadowed(r: list[int]) -> bool:
        return any(
            o is not r
            and o[1] - o[0] > r[1] - r[0]
            and min(o[1], r[1]) - max(o[0], r[0]) >= 0.5 * (r[1] - r[0])
            for o in merged
        )

    merged = sorted((m for m in merged if not shadowed(m)), key=lambda m: (m[0], m[1]))
    chain: list[tuple[int, int, int]] = []
    lag = REPLAY_LAG_S[0] * PER_S
    for s, e, off in merged:
        if chain:
            _, pe, poff = chain[-1]
            if s + off < pe + poff - lag and e + off < pe + poff + lag:
                continue  # back in the other airing: the copy playing something twice
            s += max(0, pe - s, (pe + poff) - (s + off))  # where they overlap, keep one
            if e - s < 3 * PER_S:
                continue
        chain.append((s, e, off))
    return chain


def line_up(a: Path, b: Path, problems: list[dict] | None = None) -> Lineup | None:
    """Where copy a's content sits in recording b, and what each lacks of the other.
    Between two stretches that follow each other in both, the other airing holding
    more than the copy means the copy lost sound there (a dropout, the bit after a
    replay); holding less means the other airing lost it. The copy's own replays and
    holes in its sound (problems) are no content of its own there."""
    fa = fingerprint.compute(a, timeline=True)
    fb = fingerprint.compute(b, timeline=True)
    runs = []
    for off in fingerprint.offsets(fa, fb, top=12, min_votes=5):
        runs += [(s, e, off) for s, e in fingerprint.covered(fa, fb, off, min_run_s=3)]
    chain = _chain(runs)
    if not chain or chain[0][0] > 30 * PER_S or chain[-1][1] < len(fa) - 30 * PER_S:
        return None  # b doesn't hold all of a
    b0 = (0 + chain[0][2]) / PER_S
    b1 = (len(fa) + chain[-1][2]) / PER_S
    if not 0.9 * len(fa) / PER_S <= b1 - b0 <= 1.2 * len(fa) / PER_S:
        return None
    # A stream that jumps back and carries on plays all it jumped over again, however
    # little of that the replay scan could confirm.
    junk = [(p["at_s"], p["at_s"] + max(p["length_s"], p.get("lag_s", 0))) for p in problems or []
            if p["kind"] in ("replay", "hole")]  # fmt: skip
    junk += [(t, t + g) for t, g in fingerprint.audio_holes(a)]
    more_in_b = more_in_a = 0.0
    for (_, e1, o1), (s2, _, o2) in zip(chain, chain[1:], strict=False):
        lo, hi = e1 / PER_S, s2 / PER_S
        no_content = sum(max(0.0, min(hi, j1) - max(lo, j0)) for j0, j1 in junk)
        a_gap = max(0.0, hi - lo - no_content)
        b_gap = ((s2 + o2) - (e1 + o1)) / PER_S
        if b_gap > a_gap:
            more_in_b += b_gap - a_gap
        else:
            more_in_a += a_gap - b_gap
    return Lineup(b0, b1, more_in_b, more_in_a)


def _cut_from(b: Path, a: Path, start: float, end: float) -> Path:
    """Stream-copy b's start-end next to a, with a's title and audio language."""
    info = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams",
             str(a)], capture_output=True, text=True,
        ).stdout or "{}"
    )  # fmt: skip
    meta = []
    title = (info.get("format", {}).get("tags") or {}).get("title")
    if title:
        meta += ["-metadata", f"title={title}"]
    lang = next(
        ((s.get("tags") or {}).get("language") for s in info.get("streams", [])
         if s.get("codec_type") == "audio"), None,
    )  # fmt: skip
    if lang:
        meta += ["-metadata:s:a:0", f"language={lang}"]
    tmp = a.with_name(f".{a.stem}.swap.mkv")
    subprocess.run(
        [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-fflags", "+genpts",
         "-ss", f"{max(0.0, start):.3f}", "-i", str(b), "-t", f"{end - start:.3f}",
         "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-map_metadata", "-1", *meta,
         "-avoid_negative_ts", "make_zero", str(tmp)],
        capture_output=True, timeout=1800, check=True,
    )  # fmt: skip
    return tmp


def swap_if_better(
    conn: sqlite3.Connection,
    c: sqlite3.Row,
    other: Path,
    problems: list[dict],
    to_trash: Callable[[Path], Path],
) -> bool:
    """Replace copy c's file with the same stretch of `other` (another airing) when c
    has a replay or lacks sound `other` has, and `other` has neither fault there."""
    a = Path(c["path"])
    try:
        lu = line_up(a, other, problems)
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("check: lining up copy %s with %s failed: %s", c["id"], other.name, e)
        return False
    if lu is None:
        log.info("check: %s doesn't hold all of copy %s", other.name, c["id"])
        return False
    replayed = any(p["kind"] == "replay" for p in problems)
    if not (replayed or lu.missing_in_copy_s >= SWAP_MIN_GAIN_S):
        return False
    if lu.missing_in_other_s > SWAP_MAX_LOSS_S:
        log.info("check: %s lacks %.0f s of copy %s", other.name, lu.missing_in_other_s, c["id"])
        return False
    if replays(other, lu.b_start, lu.b_end - lu.b_start):
        log.info("check: %s has a replay of its own", other.name)
        return False
    if any(p["kind"] == "hole" and lu.b_start <= p["at_s"] <= lu.b_end for p in holes(other)):
        log.info("check: %s has holes in its sound", other.name)
        return False
    try:
        tmp = _cut_from(other, a, lu.b_start - 0.3, lu.b_end + 0.3)
        p = media.probe(tmp)
    except (subprocess.SubprocessError, OSError, media.ProbeError) as e:
        log.warning("check: cutting %s failed: %s", other.name, e)
        a.with_name(f".{a.stem}.swap.mkv").unlink(missing_ok=True)
        return False
    want = lu.b_end - lu.b_start
    if not want - 5 <= p.duration_s <= want + 5:
        tmp.unlink(missing_ok=True)
        return False
    old = to_trash(a)
    os.replace(tmp, a)
    why = (
        "the first airing replayed part of itself"
        if replayed
        else f"the first airing lacked {lu.missing_in_copy_s:.0f} s"
    )
    notes = json.loads(c["health_notes"] or "[]") + [f"swapped in {other.name}: {why}"]
    with conn:
        conn.execute(
            "UPDATE copies SET duration_s = ?, size_bytes = ?, health_notes = ? WHERE id = ?",
            (p.duration_s, a.stat().st_size, json.dumps(notes, ensure_ascii=False), c["id"]),
        )
    log.info("check: copy %s now from %s (%s); the old file is %s", c["id"], other.name, why, old)
    return True
