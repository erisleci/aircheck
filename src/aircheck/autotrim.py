"""Auto-trim: cut a recording where its channel's idents play (docs/DESIGN.md "Auto-trim").

A channel wraps every film in the same idents (Çufo's "FILM" sign before it and its
map after it, Bang Bang's monkey on both sides), and every episode of a show opens
with the same titles and closes with the same credits. Each trim made by hand keeps
the sound (a timeline chromaprint) and small grey pictures around both of its cuts:
an *edge*. A new recording is searched for the sound of the edges of its channel
(films) or of its show (episodes):

- films: the film starts where the sound of the idents before it stops matching,
  and ends where the sound of the idents after it starts. What sits between a film
  and its idents varies (credits cut short, a few seconds of black), so the cut goes
  by the idents themselves, not by where the cut was on the trim made by hand.
- episodes: the opening titles and the credits belong to the episode and always
  run as long, so an edge says where the cut falls, as it did on its own trim. A
  recording often holds the end of one episode and the start of the next one; the
  start and the end one episode-length apart are the complete one.

A cut needs several edges to agree. Then the picture is checked: the idents' frames
have to show up where their sound plays. When they show up seconds away, the
recording's sound and picture are out of step, which is a fault to fix rather than to
trim around. Only when all of it agrees is the trim queued; otherwise the Trim page
shows the guess and why it was left. An automatic trim can be undone there.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fingerprint, trim

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
PER_S = fingerprint.ITEMS_PER_S
FPS, SIZE = 5, (32, 18)
AUDIO_S = 60  # sound kept each side of a cut
VIDEO_S = 45  # pictures kept each side of a cut
MIN_EDGES = 3  # trims of the channel or show needed before trying
AGREE = 0.4  # share of the edges that have to agree on a cut (at least 2)
CLUSTER_S = 2.0  # cuts this close are the same cut
EPISODE_CLUSTER_S = 6.0  # hand cuts after the credits vary more than the idents do
MIN_RUN_S = 3.0  # shared sound shorter than this proves nothing
SEARCH_START_S, SEARCH_END_S = 600, 900  # around the guide's start and end
SEARCH_UNKNOWN_S = 1800  # without a guide slot, search up to 30 min from each end
FILM_START_WINDOW = (-8.0, 3.5)  # an ident's sound has to end this near the hand cut
FILM_END_WINDOW = (-3.5, 40.0)  # ... or start this near it
EPISODE_LEN_TOL = 0.05
MAX_AV_S = 1.0  # sound and picture further apart than this: out of step
SHIFT_S = 25.0  # how far to look for the picture around the sound
FRAME_MATCH = 12.0  # mean grey difference of one picture in two recordings
FRAME_MIN_DETAIL = 6.0  # a flatter picture (black, a fade) matches anything
MARGIN_S = 1.0  # cut this much wider than the idents...
END_MARGIN_S = 2.0  # ... more at the end: a fingerprint item hears ~2 s ahead of its time


# ---- media ----------------------------------------------------------------------------


def sound(path: Path, start_s: float = 0.0, duration_s: float | None = None) -> list[int]:
    return fingerprint.compute(path, max(0.0, start_s), duration_s, timeline=True)


def pictures(path: Path, start_s: float, seconds: float) -> np.ndarray:
    """Grey SIZE pictures, FPS a second, from start_s: shape (n, w * h)."""
    w, h = SIZE
    try:
        out = subprocess.run(
            [FFMPEG, "-nostdin", "-v", "quiet", "-ss", f"{max(0.0, start_s):.2f}", "-i", str(path),
             "-t", f"{seconds:.2f}", "-map", "0:v:0",
             "-vf", f"fps={FPS},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=600,
        ).stdout  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        out = b""
    n = w * h
    return np.frombuffer(out[: len(out) - len(out) % n], dtype=np.uint8).reshape(-1, n)


def _detailed(fr: np.ndarray) -> np.ndarray:
    return fr.astype(np.float32).std(axis=1) >= FRAME_MIN_DETAIL


def picture_shift(
    f: np.ndarray, f_from: float, e: np.ndarray, e_from: float, at: tuple[float, float]
) -> tuple[float, float] | None:
    """How much later (s) the pictures of `e` between times at[0]-at[1] (on e's clock)
    show up in `f`, whose pictures start at f_from on the same clock (e's at e_from);
    with the mean grey difference there. None without enough detailed pictures."""
    j0 = max(0, round((at[0] - e_from) * FPS))
    j1 = min(len(e), round((at[1] - e_from) * FPS))
    js = np.arange(j0, j1)
    js = js[_detailed(e[js])] if len(js) else js
    if len(js) < FPS:  # under a second of picture worth comparing
        return None
    ej = e[js].astype(np.int16)
    base = np.round((e_from + js / FPS - f_from) * FPS).astype(int)
    best = None
    for d in range(-round(SHIFT_S * FPS), round(SHIFT_S * FPS) + 1):
        k = base + d
        ok = (k >= 0) & (k < len(f))
        if ok.sum() < 0.8 * len(js):
            continue
        diff = float(np.abs(f[k[ok]].astype(np.int16) - ej[ok]).mean())
        if best is None or diff < best[1]:
            best = (d / FPS, diff)
    return best


# ---- edges ----------------------------------------------------------------------------


@dataclass
class Edge:
    id: int
    copy_id: int | None
    kind: str
    cut_s: float
    fp: list[int]
    fp_from: float
    frames: np.ndarray
    frames_from: float


def group(conn: sqlite3.Connection, c: sqlite3.Row) -> tuple[str, int | None] | None:
    """(channel, show) whose trims teach this copy's: the show for an episode, None for
    a film. None when the copy isn't a recording."""
    from .ingest import show_of_copy

    channel, _, start = (c["source_ref"] or "").partition(":")
    if not channel or not start.isdigit():
        return None
    return channel, show_of_copy(conn, c)


def film_channels(conn: sqlite3.Connection) -> list[str]:
    """Channels with enough learned film trims to try when a recording's channel isn't known."""
    rows = conn.execute(
        """SELECT channel FROM trim_edges WHERE show_id IS NULL
           GROUP BY channel
           HAVING sum(kind = 'start') >= ? AND sum(kind = 'end') >= ?
           ORDER BY count(*) DESC, channel""",
        (MIN_EDGES, MIN_EDGES),
    ).fetchall()
    return [r["channel"] for r in rows]


def edges(
    conn: sqlite3.Connection, channel: str, show_id: int | None, kind: str, *, but: int | None
) -> list[Edge]:
    if show_id is None:
        rows = conn.execute(
            "SELECT * FROM trim_edges WHERE channel = ? AND show_id IS NULL AND kind = ?",
            (channel, kind),
        ).fetchall()
    else:  # a show's titles look the same on any channel
        rows = conn.execute(
            "SELECT * FROM trim_edges WHERE show_id = ? AND kind = ?", (show_id, kind)
        ).fetchall()
    n = SIZE[0] * SIZE[1]
    return [
        Edge(
            r["id"],
            r["copy_id"],
            r["kind"],
            r["cut_s"],
            fingerprint.from_blob(r["fp"]),
            r["fp_from"],
            np.frombuffer(r["frames"], dtype=np.uint8).reshape(-1, n),
            r["frames_from"],
        )  # fmt: skip
        for r in rows
        if but is None or r["copy_id"] != but
    ]


def learn(
    conn: sqlite3.Connection, c: sqlite3.Row, path: Path, start_s: float, end_s: float
) -> int:
    """Keep the edges of a trim made by hand (path: the untrimmed file). Returns how
    many were stored: none for a copy that isn't a recording."""
    g = group(conn, c)
    if g is None:
        return 0
    rows = []
    for kind, cut in (("start", start_s), ("end", end_s)):
        a0, v0 = max(0.0, cut - AUDIO_S), max(0.0, cut - VIDEO_S)
        fp = sound(path, a0, cut + AUDIO_S - a0)
        fr = pictures(path, v0, cut + VIDEO_S - v0)
        if len(fp) < MIN_RUN_S * PER_S or not len(fr):
            continue
        rows.append(
            (c["id"], g[0], g[1], kind, cut, fingerprint.to_blob(fp), a0 - cut,
             fr.tobytes(), v0 - cut)
        )  # fmt: skip
    with conn:
        conn.execute("DELETE FROM trim_edges WHERE copy_id = ?", (c["id"],))
        conn.executemany(
            """INSERT INTO trim_edges (copy_id, channel, show_id, kind, cut_s, fp, fp_from,
                   frames, frames_from) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
    return len(rows)


# ---- finding the cuts -----------------------------------------------------------------


@dataclass
class Hit:
    t: float  # the cut this says, in the file
    edge: Edge
    f_run: tuple[float, float]  # the shared sound, in the file
    e_run: tuple[float, float]  # ... and on the edge, from its cut


@dataclass
class Cut:
    t: float
    hits: list[Hit]

    @property
    def support(self) -> int:
        return len({h.edge.id for h in self.hits})

    @property
    def matched_s(self) -> float:
        return sum(h.f_run[1] - h.f_run[0] for h in self.hits)


def _hits(fp: list[int], f0: float, es: list[Edge], kind: str, episode: bool) -> list[Hit]:
    """fp is the file's sound from f0 (s)."""
    hits = []
    for e in es:
        for off in fingerprint.offsets(fp, e.fp, top=6, min_votes=4):
            for rs, re_ in fingerprint.covered(fp, e.fp, off, min_run_s=MIN_RUN_S):
                f_run = (f0 + rs / PER_S, f0 + re_ / PER_S)
                e_run = (e.fp_from + (rs + off) / PER_S, e.fp_from + (re_ + off) / PER_S)
                if episode:
                    t = f_run[0] - e_run[0]
                elif kind == "start":
                    if not FILM_START_WINDOW[0] <= e_run[1] <= FILM_START_WINDOW[1]:
                        continue
                    t = f_run[1]
                else:
                    if not FILM_END_WINDOW[0] <= e_run[0] <= FILM_END_WINDOW[1]:
                        continue
                    t = f_run[0]
                hits.append(Hit(t, e, f_run, e_run))
    return hits


def _cuts(hits: list[Hit], kind: str, need: float, episode: bool = False) -> list[Cut]:
    """Hits grouped into cuts; each edge counts once (its longest hit). A film's start
    is placed at the earliest of them, its end at the latest: wide rather than into it.
    An episode's cuts say where hands cut on other airings, which varies by a few
    seconds after the credits: the cut goes a quarter of the way out from the middle."""
    hits = sorted(hits, key=lambda h: h.t)
    tol = EPISODE_CLUSTER_S if episode else CLUSTER_S
    groups: list[list[Hit]] = []
    for h in hits:
        if groups and h.t - groups[-1][-1].t <= tol:
            groups[-1].append(h)
        else:
            groups.append([h])
    out = []
    for g in groups:
        best: dict[int, Hit] = {}
        for h in g:
            cur = best.get(h.edge.id)
            if cur is None or h.f_run[1] - h.f_run[0] > cur.f_run[1] - cur.f_run[0]:
                best[h.edge.id] = h
        ts = sorted(h.t for h in best.values())
        if episode:
            t = ts[len(ts) // 4] if kind == "start" else ts[(3 * len(ts)) // 4]
        else:
            t = ts[0] if kind == "start" else ts[-1]
        cut = Cut(t, list(best.values()))
        if cut.support >= need:
            out.append(cut)
    return out


def av_offset(path: Path, cut: Cut) -> float | None:
    """How much later the picture of the file runs than its sound, from where the
    pictures of the agreeing edges show up; None when they don't."""
    shifts = []
    for h in sorted(cut.hits, key=lambda h: h.f_run[0] - h.f_run[1])[:4]:
        e = h.edge
        lag = h.f_run[0] - h.e_run[0]  # the file's time of the edge's cut, by the sound
        # Pictures taken in step with the edge's (a fifth of a second apart, at the same
        # instants), so a fast-moving picture compares like with like.
        k = math.floor((h.f_run[0] - SHIFT_S - 1 - lag - e.frames_from) * FPS)
        k = max(k, math.ceil((-lag - e.frames_from) * FPS))
        start = lag + e.frames_from + k / FPS
        f = pictures(path, start, h.f_run[1] - start + SHIFT_S + 1)
        if not len(f):
            continue
        got = picture_shift(f, start - lag, e.frames, e.frames_from, h.e_run)
        if got is not None and got[1] <= FRAME_MATCH:
            shifts.append(got[0])
    if not shifts:
        return None
    return float(np.median(shifts))


@dataclass
class Plan:
    start_s: float | None = None
    end_s: float | None = None
    sure: bool = False
    why: str = ""
    av_offset_s: float | None = None
    notes: list[str] = field(default_factory=list)


TRIES = 3  # candidates tried per cut before giving up


def _place(path: Path, cuts: list[Cut], what: str, plan: Plan) -> float | None:
    """The first of cuts (best first) whose idents' pictures show up with their sound,
    on the picture's clock; None (with plan.why) when none does, or when the pictures
    show up but seconds away: then the recording is out of step."""
    for cut in cuts[:TRIES]:
        d = av_offset(path, cut)
        if d is None:
            continue
        if abs(d) > MAX_AV_S:
            plan.av_offset_s = d
            plan.why = (
                f"the sound runs {abs(d):.0f} s {'ahead of' if d > 0 else 'behind'} the"
                f" picture ({what}): the recording is out of step"
            )
            return None
        plan.notes.append(
            f"{what} at {trim_clock(cut.t)}: {cut.support} trims agree, picture {d:+.1f} s"
        )
        return cut.t + d
    plan.why = f"the idents' pictures weren't found where their sound is ({what})"
    return None


def trim_clock(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def _plan_film(
    conn: sqlite3.Connection,
    c: sqlite3.Row,
    path: Path,
    fp: list[int],
    dur: float,
    channel: str,
    *,
    show_channel: bool = False,
) -> Plan:
    starts = edges(conn, channel, None, "start", but=c["id"])
    ends = edges(conn, channel, None, "end", but=c["id"])
    n = min(len(starts), len(ends))
    if n < MIN_EDGES:
        return Plan(why=f"only {n} trims of films on {channel} to learn from (needs {MIN_EDGES})")
    need = max(2.0, AGREE * n)
    p = Plan()
    rec = trim.recording_for(conn, c)
    file_dur = dur or len(fp) / PER_S
    if rec is not None:
        gs, ge = trim.suggest(conn, c)
        s_lo, s_hi = max(0.0, gs - SEARCH_START_S), gs + SEARCH_START_S
        e_lo, e_hi = max(0.0, ge - SEARCH_END_S), ge + SEARCH_END_S
    else:
        span = min(file_dur / 2, SEARCH_UNKNOWN_S) if file_dur else SEARCH_UNKNOWN_S
        s_lo, s_hi = 0.0, span
        e_lo, e_hi = max(0.0, file_dur - span), file_dur
    cs = _cuts(
        _hits(fp[int(s_lo * PER_S) : int(s_hi * PER_S)], s_lo, starts, "start", False),
        "start",
        need,
    )
    ce = _cuts(
        _hits(fp[int(e_lo * PER_S) : int(e_hi * PER_S)], e_lo, ends, "end", False),
        "end",
        need,
    )
    starts_by = sorted(cs, key=lambda x: (x.support, x.matched_s), reverse=True)
    ends_by = sorted(ce, key=lambda x: (x.support, x.matched_s), reverse=True)
    if not starts_by or not ends_by:
        p.start_s = starts_by[0].t if starts_by else None
        p.end_s = ends_by[0].t if ends_by else None
        p.why = f"the idents {'before' if not starts_by else 'after'} the film weren't heard"
        return p
    p.start_s, p.end_s = starts_by[0].t, ends_by[0].t

    a = _place(path, starts_by, "start", p)
    if a is None:
        return p
    b = _place(path, ends_by, "end", p)
    if b is None:
        return p
    if b - a < 60:
        p.start_s, p.end_s = a, b
        p.why = "the cuts came out less than a minute apart"
        return p
    if rec is not None and b - a < 0.5 * (ge - gs):
        p.start_s, p.end_s = a, b
        p.why = "the film would come out under half the guide's slot"
        return p
    if rec is None and file_dur and b - a < 0.4 * file_dur:
        p.start_s, p.end_s = a, b
        p.why = "the cut would leave under 40% of the file"
        return p
    if show_channel:
        p.notes.insert(0, f"matched {channel}")
    p.start_s = max(0.0, a - MARGIN_S)
    p.end_s = min(file_dur or b + END_MARGIN_S, b + END_MARGIN_S)
    p.sure = True
    return p


def plan(conn: sqlite3.Connection, c: sqlite3.Row) -> Plan:
    """Where to cut copy c, and whether that's sure enough to do unasked."""
    g = group(conn, c)
    path = Path(c["path"])
    dur = float(c["duration_s"] or 0)
    if g is None:
        if not c["needs_trim"]:
            return Plan(why="not a recording")
        channels = film_channels(conn)
        if not channels:
            return Plan(why=f"no channel has {MIN_EDGES} trims to learn from yet")
        if not path.exists():
            return Plan(why="the file isn't on disk")
        fp = sound(path)
        av_fault: Plan | None = None
        partial: tuple[str, Plan] | None = None
        for ch in channels:
            p = _plan_film(conn, c, path, fp, dur, ch, show_channel=True)
            if p.sure:
                return p
            if p.av_offset_s is not None and av_fault is None:
                av_fault = p
            elif (p.start_s is not None or p.end_s is not None) and partial is None:
                partial = (ch, p)
        if av_fault is not None:
            return av_fault
        if partial is not None:
            ch, p = partial
            p.why = f"{ch}: {p.why}"
            return p
        return Plan(why=f"no channel's idents were heard ({', '.join(channels)})")

    channel, show_id = g
    episode = show_id is not None
    if not episode:
        starts = edges(conn, channel, None, "start", but=c["id"])
        ends = edges(conn, channel, None, "end", but=c["id"])
        n = min(len(starts), len(ends))
        if n < MIN_EDGES:
            return Plan(
                why=f"only {n} trims of films on {channel} to learn from (needs {MIN_EDGES})"
            )
        if not path.exists():
            return Plan(why="the file isn't on disk")
        return _plan_film(conn, c, path, sound(path), dur, channel)

    starts = edges(conn, channel, show_id, "start", but=c["id"])
    ends = edges(conn, channel, show_id, "end", but=c["id"])
    n = min(len(starts), len(ends))
    if n < MIN_EDGES:
        return Plan(why=f"only {n} trims of this show to learn from (needs {MIN_EDGES})")
    if not path.exists():
        return Plan(why="the file isn't on disk")
    need = max(2.0, AGREE * n)
    fp = sound(path)
    p = Plan()

    cs = _cuts(_hits(fp, 0.0, starts, "start", True), "start", need, True)
    ce = _cuts(_hits(fp, 0.0, ends, "end", True), "end", need, True)
    lens = _episode_lengths(conn, show_id, but=c["id"])
    if not lens:
        return Plan(why="no earlier episode of this show was trimmed")
    length = float(np.median(lens))
    pairs = [
        (s, e)
        for s in cs
        for e in ce
        if (1 - EPISODE_LEN_TOL) * length <= e.t - s.t <= (1 + EPISODE_LEN_TOL) * length
    ]
    if not pairs:
        p.start_s = cs[0].t if cs else None
        p.why = (
            "no complete episode in it: "
            f"{len(cs)} opening(s) and {len(ce)} ending(s) heard, none an episode apart"
        )
        return p
    pairs.sort(key=lambda x: (x[0].support + x[1].support, x[0].matched_s + x[1].matched_s))
    s, e = pairs[-1]
    if any(abs(o.t - s.t) > length / 2 for o, _ in pairs[:-1]):
        p.start_s, p.end_s = s.t, e.t
        p.why = "more than one complete episode in it"
        return p
    starts_by, ends_by = [s], [e]

    a = _place(path, starts_by, "start", p)
    if a is None:
        return p
    b = _place(path, ends_by, "end", p)
    if b is None:
        return p
    p.start_s = max(0.0, a - MARGIN_S)
    p.end_s = min(dur or b + END_MARGIN_S, b + END_MARGIN_S)
    p.sure = True
    return p


def _episode_lengths(conn: sqlite3.Connection, show_id: int, *, but: int | None) -> list[float]:
    rows = conn.execute(
        """SELECT s.cut_s AS a, e.cut_s AS b FROM trim_edges s
           JOIN trim_edges e ON e.copy_id = s.copy_id AND e.kind = 'end'
           WHERE s.kind = 'start' AND s.show_id = ? AND s.copy_id IS NOT ?""",
        (show_id, but),
    ).fetchall()
    return [r["b"] - r["a"] for r in rows if r["b"] > r["a"]]


# ---- the job --------------------------------------------------------------------------


def run(conn: sqlite3.Connection, copy_id: int) -> Plan | None:
    """Plan copy_id's trim; queue it when sure. Leaves a copy alone that has a trim
    queued, was trimmed already, or whose automatic trim was undone."""
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None or not c["needs_trim"] or copy_id in trim.pending(conn):
        return None
    prev = conn.execute("SELECT status FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
    if prev is not None and prev["status"] in ("applied", "undone"):
        return None
    p = plan(conn, c)
    detail = p.why if not p.sure else "; ".join(p.notes)
    with conn:
        conn.execute(
            """INSERT OR REPLACE INTO auto_trims (copy_id, status, start_s, end_s,
                   av_offset_s, detail) VALUES (?, ?, ?, ?, ?, ?)""",
            (copy_id, "applied" if p.sure else "unsure", p.start_s, p.end_s, p.av_offset_s,
             detail),
        )  # fmt: skip
    if p.sure:
        trim.queue(conn, copy_id, p.start_s, p.end_s, auto=True)
        log.info("auto-trim: copy %s, %s to %s (%s)", copy_id, trim_clock(p.start_s),
                 trim_clock(p.end_s), detail)  # fmt: skip
    else:
        log.info("auto-trim: copy %s left for you: %s", copy_id, p.why)
    return p


def guess(conn: sqlite3.Connection, copy_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
