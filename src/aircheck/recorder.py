"""The recorder (docs/DESIGN.md, "Recorder").

A channel is captured, not a programme: while any recording's window (programme plus
padding) is open on a channel, ffmpeg stream-copies that channel into one-minute
segments named by their Unix start time, under scratch/captures/<channel>/. When a
recording's window closes, the segments it covers are joined into one .ts with a
sidecar, and an ingest job files it. So two films back to back on one channel share
one stream and both keep their padding, and a restart or a dropped stream only loses
the minutes it was down.

Streams: a channel's channel_streams rows from every enabled provider, best provider
first (its priority on the Sources page), then the provider's own order (FEMIJË before
GOLD, VIP, SAT). A stream that won't open, or dies within 30 s, is passed over at
once; one that drops after playing for a while is retried twice with a short backoff
first. A stream is only opened on a provider with a free connection, so with two
providers (or one that allows two) two channels record at once. When fewer
connections are free than channels need one, the channel with the oldest film goes
first.

A backup: when a connection is still free after every channel has one, a second
capture records the same channel from another provider, into <channel>/backup/. It
gives way to any channel that needs a first connection and to test clips. When the
window closes, the capture that covered more of it is used, and every hole in it longer
than MIN_FILL_S is filled with a cut of the other one: the holes come from the segments'
real lengths, the cut is lined up by the delay between the two providers (measured on
the audio), and it is re-encoded to the main capture's format so the join stays
clean. With no holes the backup is just dropped. A segment in which the provider
replays its buffer (the sound and the picture jump seconds back, often just before the
stream drops) counts as ending where the replay starts, so the other capture fills it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import fingerprint, jobs, media, streams
from .channels import BY_KEY
from .config import Settings
from .epg import connections
from .ingest import safe_name, sidecar_path

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
SEGMENT_S = 60
KEEP_SEGMENTS_S = 2 * 86400  # a finished recording's segments are kept this long
RETRIES_PER_STREAM = 3  # for a stream that played for a while, then dropped
HARD_FAIL_S = 30  # dying sooner than this means the stream is broken: try the next
HEALTHY_RUN_S = 120  # a stream that played this long was fine: old failures are forgiven
CHOPPY_RUN = 2  # this many broken-up segments in a row: do something about the stream
CHOPPY_RETRY_S = 600  # how long until a stream that was tried is worth trying again
CHOPPY = "the picture and sound break up (the source's feed is bad)"
STALL_S = 90  # no new bytes for this long: the stream is dead even if ffmpeg isn't


def recording_now(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM recordings WHERE status = 'recording' LIMIT 1").fetchone()
        is not None
    )


def segments(folder: Path) -> list[tuple[int, Path]]:
    out = []
    if folder.is_dir():
        for p in folder.glob("*.ts"):
            if p.stem.isdigit():
                out.append((int(p.stem), p))
    return sorted(out)


MIN_FILL_S = 2  # a hole longer than this is filled from the other capture


def coverage(
    segs: list[int],
    start: int,
    end: int,
    lengths: list[float | None] | None = None,
    min_gap: float = 60,
) -> tuple[int, list[tuple[float, float]]]:
    """Seconds of [start, end) the segments cover, and the gaps longer than min_gap.
    A segment lasts its length when it is known (probed); otherwise it is taken to last
    until the next one starts, at most SEGMENT_S + 30 s. The guess can't see a stream
    that dropped for under a minute: the segment before the drop seems to run on."""
    gaps: list[tuple[float, float]] = []
    covered = 0.0
    cursor: float = start
    for i, s in enumerate(segs):
        length = lengths[i] if lengths else None
        if length is None:
            nxt = segs[i + 1] if i + 1 < len(segs) else None
            length = min((nxt if nxt else s + SEGMENT_S) - s, SEGMENT_S + 30)
        a, b = max(s, start), min(s + length, end)
        if b <= a:
            continue
        if a - cursor > min_gap:
            gaps.append((cursor, a))
        covered += max(0.0, b - max(a, cursor))
        cursor = max(cursor, b)
    if end - cursor > min_gap:
        gaps.append((cursor, end))
    return round(covered), gaps


@dataclass
class Part:
    """A piece of the joined recording: a whole segment, or a cut of the other
    capture's segment (from inpoint to outpoint, seconds into the file) filling a hole."""

    start: float  # the wall-clock time its content begins
    path: Path
    inpoint: float | None = None
    outpoint: float | None = None

    @property
    def fill(self) -> bool:
        return self.inpoint is not None


Seg = tuple[int, Path, float | None]  # start (its name), path, length (None: unknown)


def pick_segments(
    main: list[Seg], backup: list[Seg], start: int, end: int, shift: float = 0.0
) -> tuple[list[Part], str, list[tuple[float, float]]]:
    """The capture that covered more of [start, end), with every hole longer than
    MIN_FILL_S filled by a cut of the other one; what was taken from the backup (empty
    when nothing was); and the holes neither capture covers.

    `shift`: how far the other capture runs behind the base one (the same moment of the
    programme arrives that many seconds later on its provider), so a cut matches the
    picture on both sides of the hole."""

    def cov(segs: list[Seg], min_gap: float = MIN_FILL_S):
        return coverage([s for s, _, _ in segs], start, end, [n for _, _, n in segs], min_gap)

    cov_m, gaps_m = cov(main)
    if not backup or not gaps_m:
        return [Part(s, p) for s, p, _ in main], "", gaps_m
    cov_b, _ = cov(backup)
    # The main provider is the preferred one: the backup only takes over when it has
    # clearly more of the window, not because the main one lost a few seconds.
    if cov_b - cov_m > max(60, (end - start) / 10):
        base, other, why, shift = backup, main, "used the backup", -shift
    else:
        base, other, why = main, backup, "gaps filled from the backup"
    _, gaps = cov(base)
    parts = [Part(s, p) for s, p, _ in base]
    filled = []
    for g0, g1 in gaps:
        for i, (s, p, n) in enumerate(other):
            if n is None:  # unknown length: until the next segment
                nxt = other[i + 1][0] if i + 1 < len(other) else s + SEGMENT_S
                n = min(nxt - s, SEGMENT_S + 30)
            a, b = max(g0 + shift, s), min(g1 + shift, s + n)
            if b - a > 0.5:
                parts.append(Part(a - shift, p, a - s, b - s))
                filled.append((a - shift, b - shift))
    parts.sort(key=lambda x: x.start)
    if base is main and not filled:
        return parts, "", gaps
    left = [(g0, g1) for g0, g1 in gaps]
    for a, b in filled:  # what the fill didn't cover is still lost
        left = [x for g0, g1 in left for x in ((g0, min(g1, a)), (max(g0, b), g1)) if x[1] > x[0]]
    left = [(a, b) for a, b in left if b - a > MIN_FILL_S]
    if filled:
        secs = round(sum(b - a for a, b in filled))
        why = f"{why} ({secs} s)" if base is main else why
    return parts, why, left


def segment_length(path: Path) -> float | None:
    """Seconds of programme a segment holds, from its timestamps; None if unreadable."""
    try:
        p = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
             str(path)],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        return float(p.stdout.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def segment_bounds(path: Path) -> tuple[float, float] | None:
    """(start_time, duration) in seconds from a segment's MPEG-TS timestamps, or None."""
    try:
        p = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=start_time,duration",
             "-of", "default=noprint_wrappers=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        vals = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
        start, dur = float(vals["start_time"]), float(vals["duration"])
        return (start, dur) if dur > 0 else None
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return None


def _best_offset(a: list[int], b: list[int], max_items: int) -> int | None:
    """The shift (in fingerprint items) at which b matches a best (a[i] ~ b[i + k]), or
    None when nothing matches: the mean bit difference stays near random (16 of 32)."""
    errs: list[tuple[float, int]] = []
    for k in range(-max_items, max_items + 1):
        lo, hi = max(0, -k), min(len(a), len(b) - k)
        if hi - lo < 100:
            continue
        errs.append((sum((a[i] ^ b[i + k]).bit_count() for i in range(lo, hi)) / (hi - lo), k))
    if not errs:
        return None
    best = min(errs)
    typical = sorted(e for e, _ in errs)[len(errs) // 2]
    # a clear winner: a steady tone or silence matches at every shift alike
    return best[1] if best[0] <= 10 and best[0] < typical - 4 else None


def provider_shift(main: list[Seg], backup: list[Seg], near: float) -> float:
    """How many seconds the backup runs behind the main capture: providers relay a
    channel with different delays, so the same wall-clock second holds different
    moments of the programme. Measured on the audio of a minute both recorded, as close
    to `near` as there is; 0 when no such minute matches."""
    pairs = []
    for s, p, n in main:
        for s2, p2, n2 in backup:
            if n and n2 and min(s + n, s2 + n2) - max(s, s2) >= 40:
                pairs.append((abs(s - near), s, p, s2, p2))
    for _, s, p, s2, p2 in sorted(pairs)[:3]:
        try:
            a, b = fingerprint.compute(p), fingerprint.compute(p2)
        except (subprocess.SubprocessError, OSError):
            continue
        k = _best_offset(a, b, int(20 * fingerprint.ITEMS_PER_S))
        if k is not None:
            return s2 - s + k / fingerprint.ITEMS_PER_S
    return 0.0


ALIGN_Q_S = 8  # seconds of sound matched on each side of a join
ALIGN_MAX_BITS = 9.0  # mean bit errors (of 32) for a match; elsewhere is ~15
ALIGN_SEARCH_S = 90  # how far from the clock's guess the match may lie
ALIGN_SLACK_S = 0.5  # a join off by less than this is left as it is


@dataclass
class Timeline:
    """One capture's segments' audio end to end, to find a moment of the programme in it."""

    fp: list[int]
    pieces: list[tuple[int, Path, int, int]]  # wall start, path, first item, items

    def guess(self, wall: float) -> int:
        """The item the clock says holds `wall` (the nearest piece's edge if none does)."""
        best, dist = 0, float("inf")
        for s, _, first, n in self.pieces:
            at = (wall - s) * fingerprint.ITEMS_PER_S
            d = 0 if 0 <= at < n else min(abs(at), abs(at - n))
            if d < dist:
                best, dist = first + int(min(max(at, 0), n)), d
        return best

    def parts(self, a: int, b: int, wall: float) -> list[Part]:
        """Items [a, b) as cuts of this capture's segments, the first starting at `wall`."""
        out = []
        for _, path, first, n in self.pieces:
            i0, i1 = max(a, first), min(b, first + n)
            if i1 > i0:
                per_s = fingerprint.ITEMS_PER_S
                out.append(Part(wall + (i0 - a) / per_s, path, (i0 - first) / per_s,
                                (i1 - first) / per_s))  # fmt: skip
        return out


def _timeline(segs: list[Seg], fps: Callable[[Path], list[int] | None]) -> Timeline:
    fp: list[int] = []
    pieces = []
    for s, p, n in sorted(segs, key=lambda x: x[0]):
        f = fps(p)
        if not f:
            continue
        # A fingerprint stops ~2 s before the sound does (each value needs the sound
        # after it): pad it to the segment's real length with values that match
        # nothing, so the next segment's items sit where its sound does.
        items = int(n * fingerprint.ITEMS_PER_S) if n is not None else len(f)
        f = f[:items] + [
            (i * 2654435761) & 0xFFFFFFFF for i in range(len(fp), len(fp) + items - len(f))
        ]
        pieces.append((s, p, len(fp), items))
        fp.extend(f)
    return Timeline(fp, pieces)


def _locate(q: list[int], tl: Timeline, guess: int) -> int | None:
    """Where in the timeline the sound `q` is, searched near `guess`; None unless one
    place matches clearly (silence and steady tones match everywhere alike)."""
    per_s = fingerprint.ITEMS_PER_S
    if len(q) < ALIGN_Q_S * per_s / 2 or len(set(q)) <= len(q) // 2:
        return None
    span = int(ALIGN_SEARCH_S * per_s)
    lo, hi = max(0, guess - span), min(len(tl.fp) - len(q), guess + span)
    errs = []
    for g in range(lo, hi + 1):
        errs.append((sum((q[i] ^ tl.fp[g + i]).bit_count() for i in range(len(q))) / len(q), g))
    if len(errs) < 20:
        return None
    best = min(errs)
    typical = sorted(e for e, _ in errs)[len(errs) // 2]
    return best[1] if best[0] <= ALIGN_MAX_BITS and best[0] < typical - 5 else None


def plan_join(
    main: list[Seg],
    backup: list[Seg],
    start: int,
    end: int,
    shift: float,
    fps: Callable[[Path], list[int] | None],
    replayed: dict[Path, float] | None = None,
) -> tuple[list[Part], str, list[tuple[float, float]], int]:
    """pick_segments' plan, with every join between two segments of the base capture
    lined up by the sound against the other capture instead of by the clock.

    The clock is a poor guide: a provider that stalls and carries on leaves a hole on
    the clock with nothing missing from the programme (a fill there repeats seconds),
    and one that reconnects can skip or resend seconds with no hole to see. So the end
    of each segment and the start of the next are found in the other capture's sound:
    what lies between them there is what was lost (it is cut from there), and when the
    next segment starts before the last one ended, the seconds it resends are cut off
    it. A segment that replays its buffer (`replayed`: path -> seconds in) is cut where
    the replay starts. Joins whose sound can't be placed keep the clock's fill. Also
    returns how many joins the sound changed."""
    replayed = replayed or {}
    parts, why, left = pick_segments(main, backup, start, end, shift)
    if not backup or not main:
        return parts, why, left, 0
    backup_paths = {p for _, p, _ in backup}
    base_parts = [x for x in parts if not x.fill]
    on_backup = bool(base_parts) and base_parts[0].path in backup_paths
    base, other = (backup, main) if on_backup else (main, backup)
    sh = -shift if on_backup else shift
    per_s = fingerprint.ITEMS_PER_S
    tl = _timeline(other, fps)
    q_items = int(ALIGN_Q_S * per_s)
    slack = int(ALIGN_SLACK_S * per_s)

    segs = sorted(base, key=lambda x: x[0])
    inpoint = {p: 0.0 for _, p, _ in segs}  # seconds cut off a segment's head
    fills: list[Part] = []
    aligned: list[tuple[float, float]] = []  # wall spans whose clock fills were replaced
    changed = 0
    for (s, p, n), (s2, p2, n2) in zip(segs, segs[1:], strict=False):
        fp_a, fp_b = fps(p), fps(p2)
        if not fp_a or not fp_b or not tl.fp:
            continue
        end_a = int((n if n is not None else len(fp_a) / per_s) * per_s)  # its sound's end
        # matched a little before the end: the last values hear past it (a replay, a drop)
        t0 = max(0, min(end_a - int(2 * per_s), len(fp_a)) - q_items)
        tail = fp_a[t0 : t0 + q_items]
        head0 = int(inpoint[p2] * per_s)
        head = fp_b[head0 : head0 + q_items]
        g_tail = _locate(tail, tl, tl.guess(s + t0 / per_s + sh))
        g_head = _locate(head, tl, tl.guess(s2 + inpoint[p2] + sh))
        if g_tail is None or g_head is None:
            continue
        e = g_tail + (end_a - t0)  # the other capture's item just after this segment ends
        aligned.append((s, s2 + 1))
        d = g_head - e
        log.debug("join %s -> %s: %+.1f s by the sound", p.name, p2.name, d / per_s)
        if d > slack:  # lost between them: take it from the other capture
            fills += tl.parts(e, g_head, s + end_a / per_s)
            changed += 1
        elif d < -slack:  # the next one resends what this one had: cut it off
            inpoint[p2] = min(inpoint[p2] - d / per_s, (n2 or len(fp_b) / per_s) - 0.5)
            changed += 1

    def in_aligned(t: float) -> bool:
        return any(a < t < b for a, b in aligned)

    out: list[Part] = []
    for s, p, n in segs:
        cut_in, cut_out = inpoint[p], replayed.get(p)
        if cut_in > 0 or cut_out is not None:
            out.append(Part(s + cut_in, p, cut_in, cut_out if cut_out is not None else n))
        else:
            out.append(Part(s, p))
    # the clock's fills stay where the sound didn't place the join (and at the ends)
    out += [x for x in parts if x.fill and not in_aligned(x.start)] + fills
    out.sort(key=lambda x: x.start)
    left = [(a, b) for a, b in left if not in_aligned((a + b) / 2)]
    taken = [x for x in out if x.fill and x.path not in {q for _, q, _ in base}]
    secs = round(sum((x.outpoint or 0) - (x.inpoint or 0) for x in taken))
    if on_backup:
        why = "used the backup"
    elif taken:
        why = f"gaps filled from the backup ({secs} s)"
    else:
        why = ""
    return out, why, left, changed


def stream_format(path: Path) -> dict | None:
    """The first video and audio stream of a file, as ffprobe reports them."""
    try:
        p = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries",
             "stream=codec_type,codec_name,width,height,sample_aspect_ratio,r_frame_rate,"
             "field_order,sample_rate,channels", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        streams = json.loads(p.stdout or "{}").get("streams", [])
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"video": v, "audio": a} if v else None


VIDEO_ENCODERS = {"h264": "libx264", "hevc": "libx265", "mpeg2video": "mpeg2video"}
AUDIO_ENCODERS = {"mp2": "mp2", "aac": "aac", "ac3": "ac3", "mp3": "libmp3lame"}


def same_format(a: dict | None, b: dict | None) -> bool:
    """Whether two stream_format()s can be joined by stream copy: the same video codec
    and size, the same sound codec, rate and channels."""

    def key(f: dict) -> tuple:
        v, au = f["video"], f["audio"] or {}
        return (v.get("codec_name"), v.get("width"), v.get("height"),
                au.get("codec_name"), str(au.get("sample_rate")), au.get("channels"))  # fmt: skip

    return a is not None and b is not None and key(a) == key(b)


def fill_clip(part: Part, like: dict, out: Path) -> bool:
    """Re-encode a part to the recording's format: a cut of the other capture's segment
    filling a hole, or a whole segment that came in another format (a provider can switch
    feeds on a reconnect). Joined by stream copy, a segment in another format (say AAC
    sound where the rest is MP2, or 1046x576 where the rest is 720x576) would come out as
    noise and a picture that changes size, and the ingest can't remux it."""
    v, a = like["video"], like["audio"]
    vf = [
        "bwdif=mode=send_frame:deint=interlaced",
        f"scale={v['width']}:{v['height']}",
        f"setsar={(v.get('sample_aspect_ratio') or '1:1').replace(':', '/')}",
        f"fps={v.get('r_frame_rate') or '25/1'}",
    ]
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           # decoded from the segment's start, then cut: seeking in MPEG-TS lands
           # wherever the bytes say, often between keyframes, and loses the picture
           "-i", str(part.path), "-ss", f"{part.inpoint or 0:.3f}",
           *(["-to", f"{part.outpoint:.3f}"] if part.outpoint is not None else []),
           "-map", "0:v:0", "-vf", ",".join(vf),
           "-c:v", VIDEO_ENCODERS.get(v["codec_name"], "libx264")]  # fmt: skip
    if v["codec_name"] == "h264":
        cmd += ["-preset", "veryfast", "-crf", "18"]
        if v.get("field_order") in ("tt", "bb"):
            field = "tff=1" if v["field_order"] == "tt" else "bff=1"
            cmd += ["-flags", "+ildct+ilme", "-x264opts", field]
    if a:
        rate, channels = str(a.get("sample_rate") or 48000), str(a.get("channels") or 2)
        cmd += ["-map", "0:a:0?", "-c:a", AUDIO_ENCODERS.get(a["codec_name"], "aac"),
                "-ar", rate, "-ac", channels]  # fmt: skip
    cmd += ["-f", "mpegts", str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("could not re-encode %s from %.0f s: %s",
                    part.path.name, part.inpoint or 0, e)  # fmt: skip
        return False
    return out.exists() and out.stat().st_size > 0


BURST_S = 30  # a segment holding this much more than the time until the next one is a stand-in


def drop_stand_ins(segs: list[tuple[int, Path]]) -> tuple[list[tuple[int, Path]], int]:
    """The segments without the provider's stand-in picture, and how many were dropped.

    A live channel can't deliver more than it has aired, so a segment holding far more
    video than the time until the next segment started was downloaded, not recorded: the
    stand-in served as a file. Joined, it adds minutes of black and pushes the picture
    that follows behind the sound. Only segments cut short by a restart (the next one
    started early) are looked at; the black-and-silent check catches a short stand-in."""
    keep, dropped = [], 0
    for i, (s, p) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else None
        if nxt is not None and nxt - s < SEGMENT_S - 5:
            info = probe_clip(p)
            held = info["duration"] if info else 0.0
            if held - (nxt - s) > BURST_S or blank(p, seconds=8):
                log.warning("dropping %s: the provider's stand-in (%.0f s in %d s)",
                            p.name, held, nxt - s)  # fmt: skip
                dropped += 1
                continue
        keep.append((s, p))
    return keep, dropped


REPLAY_MIN_S = 4  # this long of a segment heard again, seconds later: a replay
REPLAY_MAX_BITS = 2.5  # mean bit errors (of 32): the very same audio, not a reprise
REPLAY_LAG_S = (3, 60)  # how far back a provider jumps when it replays
PICTURE_FPS, PICTURE_SIZE = 5, (32, 18)
PICTURE_MAX_DIFF = 4.0  # mean grey-level difference: the same frames
PICTURE_MIN_MOTION = 3.0  # a still picture matches itself at any lag, so it proves nothing


def audio_replay(fp: list[int]) -> tuple[float, float] | None:
    """Where (seconds in) the audio starts repeating what it played `lag` seconds
    before, and that lag; None when it never does. Silence and steady tones match
    themselves at every lag, so a stretch needs varied values to count."""
    per_s, w = fingerprint.ITEMS_PER_S, int(REPLAY_MIN_S * fingerprint.ITEMS_PER_S)
    best: tuple[int, int] | None = None
    for lag in range(int(REPLAY_LAG_S[0] * per_s), min(int(REPLAY_LAG_S[1] * per_s), len(fp) - w)):
        d = [(fp[i] ^ fp[i - lag]).bit_count() for i in range(lag, len(fp))]
        err = sum(d[:w])
        for k in range(w, len(d) + 1):
            i = lag + k - w
            if best is not None and i >= best[0]:
                break
            if err <= REPLAY_MAX_BITS * w and len(set(fp[i : i + w])) > w // 2:
                best = (i, lag)
                break
            if k < len(d):
                err += d[k] - d[k - w]
    return (best[0] / per_s, best[1] / per_s) if best else None


def _frames(path: Path, start: float, seconds: float) -> list[bytes]:
    w, h = PICTURE_SIZE
    try:
        out = subprocess.run(
            [FFMPEG, "-nostdin", "-v", "quiet", "-ss", f"{max(0.0, start):.2f}", "-i", str(path),
             "-t", f"{seconds:.2f}", "-map", "0:v:0",
             "-vf", f"fps={PICTURE_FPS},scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=120,
        ).stdout  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        return []
    n = w * h
    return [out[i : i + n] for i in range(0, len(out) - n + 1, n)]


def _diff(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def picture_repeats(path: Path, at: float, lag: float) -> bool:
    """Whether the picture near `at` repeats frames from `lag` seconds (give or take
    1.5 s) before it, in a stretch that moves. Looped music under rolling credits or a
    new scene repeats the sound but not the picture; a provider's replay repeats both."""
    lo = max(0.0, at - lag - 5)
    fr = _frames(path, lo, lag + 25)
    win, fps = 2 * PICTURE_FPS, PICTURE_FPS
    for i in range(max(1, round((at - 5 - lo) * fps)), len(fr) - win):
        if sum(_diff(fr[i + k], fr[i + k - 1]) for k in range(win)) / win < PICTURE_MIN_MOTION:
            continue
        for lg in range(round((lag - 1.5) * fps), round((lag + 1.5) * fps) + 1):
            if i - lg < 0:
                continue
            if sum(_diff(fr[i + k], fr[i + k - lg]) for k in range(win)) / win <= PICTURE_MAX_DIFF:
                return True
    return False


def replay_at(path: Path) -> float | None:
    """Seconds into a segment where the provider started sending again what it had
    already sent (it lost its own feed and replayed its buffer, often just before the
    stream drops); None when it didn't. Heard on the audio, then seen on the picture."""
    try:
        hit = audio_replay(fingerprint.compute(path))
    except (subprocess.SubprocessError, OSError):
        return None
    if hit is None or not picture_repeats(path, *hit):
        return None
    return hit[0]


def lost_notes(gaps: list[tuple[int, int]], rec_start: int, start: int, end: int) -> list[str]:
    """One line per gap that cuts into the programme itself: what was lost and where
    the joined file jumps over it. The joined file has no hole, so without this a
    recording that lost the middle of a film looks whole."""
    notes = []
    skipped = 0
    for a, b in gaps:
        lo, hi = max(a, start), min(b, end)
        if hi - lo > 60:
            at = a - rec_start - skipped
            hm = lambda t: time.strftime("%H:%M", time.localtime(t))  # noqa: E731
            notes.append(
                f"the recording lost {(hi - lo) // 60} min of the programme"
                f" ({hm(lo)}-{hm(hi)}); the file jumps at"
                f" {at // 3600}:{at // 60 % 60:02d}:{at % 60:02d}"
            )
        skipped += b - a
    return notes


def _stream_urls(st) -> list[str]:
    """The stream on its listed address, then on the source's other addresses."""
    if "provider_url" not in st.keys():
        return [st["stream_url"]]
    return streams.stream_urls(st["stream_url"], st["provider_url"], st["provider_backups"])


class Capture:
    """ffmpeg recording one channel into segments, with retry and failover.

    `load()` gives the channel's streams (re-read before each start, so a provider
    added or switched off on the Sources page counts); `has_slot(source_id)` says
    whether that provider has a free connection for this capture."""

    def __init__(
        self,
        settings: Settings,
        channel: str,
        load: Callable[[], list[sqlite3.Row]],
        has_slot: Callable[[int, Capture], bool],
        folder: Path | None = None,
        label: str = "",
    ):
        self.s = settings
        self.channel = channel
        self.label = label or channel
        self.dir = folder or settings.captures_dir / channel
        self.dir.mkdir(parents=True, exist_ok=True)
        self._load = load
        self._has_slot = has_slot
        self.streams: list[sqlite3.Row] = []
        self.idx = 0
        self.fails = 0
        self.proc: subprocess.Popen | None = None
        self.next_try = 0.0
        self.started = 0.0
        self.last_bytes = -1
        self.last_growth = 0.0
        self.error = ""
        self.source_id: int | None = None  # the provider of the running stream
        self.played = False  # the running stream has delivered data
        self.checked: set[int] = set()  # segments already checked for the placeholder
        self.heard: set[int] = set()  # segments already checked for breaking up
        self.choppy_run = 0  # broken-up segments in a row
        self.tried: dict[object, float] = {}  # stream -> when it was last started

    @property
    def stream(self) -> sqlite3.Row | None:
        return self.streams[self.idx] if self.streams else None

    def _reload(self) -> None:
        current = self.stream["id"] if self.stream else None
        self.streams = self._load()
        ids = [r["id"] for r in self.streams]
        self.idx = ids.index(current) if current in ids else 0

    def _launch(self, now: float) -> None:
        self._reload()
        if not self.streams:
            self.error = "no stream for this channel: add a provider on the Sources page"
            self.next_try = now + 60
            return
        n = len(self.streams)
        pick = next(
            (i % n for i in range(self.idx, self.idx + n)
             if self._has_slot(self.streams[i % n]["source_id"], self)),
            None,
        )  # fmt: skip
        if pick is None:
            self.error = "waiting for a free IPTV connection"
            self.next_try = now + 10
            return
        if pick != self.idx:
            self.idx, self.fails = pick, 0
        st = self.stream
        self.source_id = st["source_id"]
        try:
            url = streams.resolve_any(_stream_urls(st))
        except Exception as e:  # noqa: BLE001
            self.source_id = None
            self._failed(now, f"{st['name']} ({st['provider']}) won't open: {e}", hard=True)
            return
        cmd = [
            FFMPEG,
            "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-user_agent", streams.UA["User-Agent"],
            "-rw_timeout", "20000000",
            "-i", url,
            "-map", "0:v?", "-map", "0:a?", "-c", "copy",
            "-f", "segment", "-segment_time", str(SEGMENT_S), "-segment_format", "mpegts",
            "-strftime", "1", str(self.dir / "%s.ts"),
        ]  # fmt: skip
        logf = open(self.dir / "ffmpeg.log", "ab")  # noqa: SIM115
        logf.write(f"\n--- {time.ctime(now)} {st['name']} ({st['provider']})\n".encode())
        logf.flush()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=logf)
        logf.close()
        self.started = self.last_growth = self.tried[st["id"]] = now
        self.last_bytes = self._bytes()
        self.played = False
        log.info("capture %s: started %s (%s)", self.label, st["name"], st["provider"])

    def _failed(self, now: float, why: str, hard: bool = False) -> None:
        self.error = why
        self.fails += 1
        log.warning("capture %s: %s (try %d)", self.label, why, self.fails)
        if (hard or self.fails >= RETRIES_PER_STREAM) and len(self.streams) > 1:
            self.idx = (self.idx + 1) % len(self.streams)
            self.fails = 0
            nxt = self.stream
            log.info("capture %s: moving to %s (%s)", self.label, nxt["name"], nxt["provider"])
            self.next_try = now + 2
        else:
            self.next_try = now + min(60, 5 * max(self.fails, 1))

    def _placeholder_segment(self) -> Path | None:
        """Check each segment once it is complete (a newer one exists); the first one
        after a start is checked after 15 s, so a dead stream is dropped quickly."""
        segs = [(t, p) for t, p in segments(self.dir) if t >= self.started - 2]
        done = segs[:-1]
        if segs and not done and time.time() - self.started > 15:
            done = segs[-1:]  # still being written; its first seconds are enough
        for t, p in done:
            if t in self.checked:
                continue
            self.checked.add(t)
            if blank(p, seconds=8):
                return p
        return None

    def _breaks_up(self) -> bool:
        """Listen to each segment once it is complete; True once CHOPPY_RUN in a row
        break up. They are kept: broken minutes still show which film was on."""
        for t, p in segments(self.dir)[:-1]:
            if t < self.started - 2 or t in self.heard:
                continue
            self.heard.add(t)
            self.choppy_run = self.choppy_run + 1 if media.choppy_minutes(p)[0] else 0
        return self.choppy_run >= CHOPPY_RUN

    def _leave_choppy(self, now: float) -> bool:
        """Move to the next stream that wasn't tried lately, or else reconnect to this one
        when it has been on for CHOPPY_RETRY_S. False when there is nothing to try yet:
        a source's feed can stay broken for hours, and each move costs a few seconds."""
        st = self.stream
        self._reload()
        n = len(self.streams)
        nxt = next(
            (i % n for i in range(self.idx + 1, self.idx + n + 1)
             if now - self.tried.get(self.streams[i % n]["id"], float("-inf")) >= CHOPPY_RETRY_S
             and self._has_slot(self.streams[i % n]["source_id"], self)),
            None,
        )  # fmt: skip
        if nxt is None:
            return False
        self.stop()
        self.idx, self.fails, self.choppy_run = nxt, 0, 0
        to = self.streams[nxt]
        log.warning("capture %s: %s (%s): %s; trying %s (%s)", self.label, st["name"],
                    st["provider"], CHOPPY, to["name"], to["provider"])  # fmt: skip
        self.next_try = now + 2
        return True

    def _drop_leftover_placeholders(self) -> int:
        """Once ffmpeg has stopped, check every segment this run wrote that wasn't checked
        yet, and delete the stand-in ones. Some feeds serve a placeholder as a file, at
        download speed: a run then writes a minute or more of black in a few seconds and
        ends by itself, before any of it was checked (leaving minutes of black that push
        the picture behind the sound)."""
        dropped = 0
        for t, p in segments(self.dir):
            if t < self.started - 2 or t in self.checked:
                continue
            self.checked.add(t)
            if blank(p, seconds=8):
                p.unlink(missing_ok=True)
                dropped += 1
        return dropped

    def _bytes(self) -> int:
        segs = segments(self.dir)
        return sum(p.stat().st_size for _, p in segs[-2:]) + len(segs) if segs else 0

    def poll(self, now: float) -> None:
        if self.proc is None:
            if now >= self.next_try:
                self._launch(now)
            return
        code = self.proc.poll()
        st = self.stream
        if code is not None:
            self.proc = self.source_id = None
            ran = now - self.started
            if self._drop_leftover_placeholders():
                self._failed(now, f"{st['name']} ({st['provider']}): {PLACEHOLDER}", hard=True)
                self.next_try = now + PLACEHOLDER_WAIT_S
                return
            self._failed(
                now,
                f"{st['name']} ({st['provider']}): ffmpeg exited with {code} after {ran:.0f} s",
                hard=ran < HARD_FAIL_S or not self.played,
            )
            if self.played and ran > HEALTHY_RUN_S and self.fails == 1:
                self._launch(now)  # it dropped after a healthy run: every second counts
            return
        bad = self._placeholder_segment()
        if bad is not None:
            self.stop()
            bad.unlink(missing_ok=True)  # a minute of black is no use; it shows as a gap
            self._drop_leftover_placeholders()  # the segment it was writing, too
            self._failed(now, f"{st['name']} ({st['provider']}): {PLACEHOLDER}", hard=True)
            self.next_try = now + PLACEHOLDER_WAIT_S
            return
        broken = self._breaks_up()
        if broken and self._leave_choppy(now):
            self.error = CHOPPY
            return
        b = self._bytes()
        if b != self.last_bytes:
            self.last_bytes, self.last_growth = b, now
            self.played = True
            if now - self.started > HEALTHY_RUN_S:  # it has been running fine: forgive old failures
                self.fails = 0
                self.error = CHOPPY if broken else ""
        elif now - self.last_growth > STALL_S:
            self.stop()
            self._failed(now, f"{st['name']} ({st['provider']}): no data for {STALL_S} s",
                         hard=not self.played)  # fmt: skip

    def stop(self) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        self.source_id = None


TEST_S = 20  # length of a test clip
TEST_TIMEOUT_S = 75  # a test ffmpeg still running after this is stuck
TEST_GIVE_UP_S = 3600  # a test still waiting for a connection after this is dropped
FFPROBE = "ffprobe"


def probe_clip(path: Path) -> dict | None:
    """Streams and length of a test clip, or None if it holds no video."""
    try:
        p = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,codec_name,width,height", "-of", "json",
             str(path)],
            capture_output=True, text=True, timeout=30,
        )  # fmt: skip
        info = json.loads(p.stdout or "{}")
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        return None
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {
        "width": video.get("width"),
        "height": video.get("height"),
        "video": video.get("codec_name"),
        "audio": audio.get("codec_name") if audio else None,
        "duration": float((info.get("format") or {}).get("duration") or 0),
    }


def thumbnail(clip: Path, out: Path, at_s: float) -> bool:
    try:
        subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at_s:.1f}",
             "-i", str(clip), "-frames:v", "1", "-vf", "scale=480:-2", str(out)],
            capture_output=True, timeout=30, check=True,
        )  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        return False
    return out.exists()


PLACEHOLDER_WAIT_S = 10  # the provider may still count the last connection for a few seconds
PLACEHOLDER = (
    "black and silent: the provider's stand-in picture (the stream is down, or the"
    " connection limit was hit)"
)


def blank(path: Path, seconds: float = 10) -> bool:
    """Is this video black with silent audio? Some feeds send a low-bitrate black/silent
    placeholder when a channel is down or a tuner limit is hit (e.g. luma 16, -91 dB),
    so bytes arriving doesn't guarantee a live picture."""


    def run(*args: str) -> str:
        p = subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-t", str(seconds), "-i", str(path),
             *args, "-f", "null", "-"],
            capture_output=True, text=True, timeout=60,
        )  # fmt: skip
        return p.stdout + p.stderr

    # The sound first: it costs a fiftieth of the picture, and a channel that is on is
    # almost never silent. This runs on every segment of every channel, all day.
    try:
        vol = re.search(r"mean_volume: (-?[\d.]+) dB", run("-vn", "-af", "volumedetect"))
        if vol is not None and float(vol.group(1)) > -70:
            return False
        out = run("-an", "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-")
    except (subprocess.SubprocessError, OSError):
        return False
    lumas = [float(x) for x in re.findall(r"YAVG=([\d.]+)", out)]
    return bool(lumas) and sum(v <= 18 for v in lumas) / len(lumas) >= 0.95


class TestRun:
    """A 20 s clip of a channel, trying its streams in order until one works."""

    def __init__(self, settings: Settings, row: sqlite3.Row, streams: list[sqlite3.Row]):
        self.s = settings
        self.id = row["id"]
        self.channel = row["channel"]
        self.streams = streams
        self.idx = -1
        self.proc: subprocess.Popen | None = None
        self.source_id: int | None = None
        self.started = 0.0
        self.failures: list[str] = []
        self.resume_at = 0.0  # wait before the next stream (after the placeholder)
        self.dir = settings.tests_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def clip(self) -> Path:
        return self.dir / f"{self.id}.ts"

    def next_stream(self, has_slot: Callable[[int, object], bool], now: float) -> bool:
        """Start the next stream with a free connection. False when none is left."""
        while self.idx + 1 < len(self.streams):
            self.idx += 1
            st = self.streams[self.idx]
            if not has_slot(st["source_id"], self):
                self.failures.append(f"{st['name']} ({st['provider']}): no free connection")
                continue
            try:
                url = streams.resolve_any(_stream_urls(st))
            except Exception as e:  # noqa: BLE001
                self.failures.append(f"{st['name']} ({st['provider']}): won't open: {e}"[:200])
                continue
            self.clip.unlink(missing_ok=True)
            self.proc = subprocess.Popen(
                [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-user_agent", streams.UA["User-Agent"], "-rw_timeout", "15000000", "-i", url,
                 "-t", str(TEST_S), "-map", "0:v?", "-map", "0:a?", "-c", "copy",
                 "-f", "mpegts", str(self.clip)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )  # fmt: skip
            self.source_id = st["source_id"]
            self.started = now
            return True
        return False

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None
        self.source_id = None


FINISH_RETRY_S = 300


class Recorder(threading.Thread):
    def __init__(
        self,
        settings: Settings,
        connect: Callable[[], sqlite3.Connection],
        tick_s: float = 5.0,
    ):
        super().__init__(name="aircheck-recorder", daemon=True)
        self.s = settings
        self._connect = connect
        self.tick_s = tick_s
        self.captures: dict[str, Capture] = {}
        self.backups: dict[str, Capture] = {}  # channel -> a second capture, another provider
        self.tests: dict[int, TestRun] = {}
        self.last_error: dict[str, str] = {}  # channel -> why its last capture had trouble
        self.finish_after: dict[int, float] = {}  # recording -> when to try joining it again
        self.stop_event = threading.Event()

    def run(self) -> None:
        conn = self._connect()
        try:
            while not self.stop_event.is_set():
                try:
                    self.tick(conn, time.time())
                except Exception:  # noqa: BLE001
                    log.exception("recorder loop error")
                self.stop_event.wait(self.tick_s)
        finally:
            for c in [*self.captures.values(), *self.backups.values()]:
                c.stop()
            for t in self.tests.values():
                t.stop()
            conn.close()

    # ---- one pass ------------------------------------------------------------------

    def tick(self, conn: sqlite3.Connection, now: float) -> None:
        recs = conn.execute(
            """SELECT r.*, p.channel, p.title, t.year AS t_year FROM recordings r
               JOIN epg_programmes p ON p.id = r.programme_id
               LEFT JOIN titles t ON t.id = r.title_id
               WHERE r.status IN ('scheduled', 'recording') ORDER BY r.rec_start"""
        ).fetchall()
        want: dict[str, int] = {}  # channel -> oldest film year among its open recordings
        ended = []
        for r in recs:
            if now >= r["rec_end"]:
                ended.append(r)
            elif now >= r["rec_start"]:
                year = r["t_year"] or 9999
                want[r["channel"]] = min(want.get(r["channel"], 9999), year)
                if r["status"] == "scheduled":
                    with conn:
                        conn.execute(
                            "UPDATE recordings SET status = 'recording', updated_at = ?"
                            " WHERE id = ?",
                            (int(now), r["id"]),
                        )

        for ch in list(self.captures):
            if ch not in want:
                cap = self.captures.pop(ch)
                cap.stop()
                self.last_error[ch] = cap.error
                log.info("capture %s: stopped", ch)
        for ch in list(self.backups):
            if ch not in want:
                self.backups.pop(ch).stop()
                log.info("capture %s backup: stopped", ch)

        total = connections(conn)
        need = sum(1 for ch in want if ch not in self.captures)
        while self.backups and need > total - len(self.captures) - len(self.backups):
            self._drop_backup(want, "a channel needs the connection")
        free = total - len(self.captures) - len(self.backups)
        for ch in sorted(want, key=lambda c: want[c]):
            if ch in self.captures:
                continue
            if free <= 0:
                self._note_open(conn, ch, "waiting for a free IPTV connection")
                continue
            self.captures[ch] = Capture(
                self.s, ch, lambda ch=ch: self._streams(conn, ch), self._slot_checker(conn)
            )
            free -= 1

        for ch in sorted(self.captures, key=lambda c: want.get(c, 9999)):
            cap = self.captures[ch]
            cap.poll(now)
            back = self.backups.get(ch)
            note = cap.error or None
            if note and back is not None and back.played and back.proc is not None:
                note += f"; the backup on {back.stream['provider']} is recording"
            self._note_open(conn, ch, note)

        self._start_backups(conn, want)
        for b in list(self.backups.values()):
            b.poll(now)

        # Joining takes a minute, and can fail (a full disk): after the captures, and one
        # that fails is tried again later without holding up the others.
        for r in ended:
            if now < self.finish_after.get(r["id"], 0):
                continue
            try:
                self.finish(conn, r)
                self.finish_after.pop(r["id"], None)
            except Exception:  # noqa: BLE001
                log.exception("recording %s: joining failed, trying again later", r["id"])
                self.finish_after[r["id"]] = now + FINISH_RETRY_S

        self.run_tests(conn, now)
        self.cleanup(conn, now)

    def _start_backups(self, conn: sqlite3.Connection, want: dict[str, int]) -> None:
        """A second capture per recording channel, oldest film first, while connections
        are free and no test clip is waiting for one."""
        waiting = conn.execute(
            "SELECT 1 FROM recording_tests WHERE status = 'queued' AND run_after <= ? LIMIT 1",
            (int(time.time()),),
        ).fetchone()
        free = connections(conn) - len(self.captures) - len(self.backups) - len(self.tests)
        if waiting or free <= 0:
            return
        base = self._slot_checker(conn)
        for ch in sorted(want, key=lambda c: want[c]):
            if free <= 0:
                break
            main = self.captures.get(ch)
            if main is None or main.proc is None or ch in self.backups:
                continue  # only next to a running main capture: a failing one fails over first

            def has_slot(sid: int, me: Capture, main: Capture = main) -> bool:
                return sid != main.source_id and base(sid, me)

            streams = self._streams(conn, ch)
            if not any(st["source_id"] != main.source_id and base(st["source_id"], main)
                       for st in streams):  # fmt: skip
                continue  # no other provider is free
            self.backups[ch] = Capture(
                self.s, ch, lambda ch=ch: self._streams(conn, ch), has_slot,
                folder=self.s.captures_dir / ch / "backup", label=f"{ch} backup",
            )  # fmt: skip
            free -= 1

    def _drop_backup(self, want: dict[str, int], why: str) -> None:
        """Stop the backup of the newest film."""
        ch = max(self.backups, key=lambda c: want.get(c, 9999))
        self.backups.pop(ch).stop()
        log.info("capture %s backup: stopped, %s", ch, why)

    @staticmethod
    def _streams(conn: sqlite3.Connection, channel: str) -> list[sqlite3.Row]:
        return conn.execute(
            """SELECT cs.*, s.name AS provider, s.m3u_url AS provider_url,
                      s.backup_urls AS provider_backups
               FROM channel_streams cs JOIN iptv_sources s
               ON s.id = cs.source_id AND s.enabled = 1 AND s.watch_only = 0
               WHERE cs.channel = ? ORDER BY s.priority, s.id, cs.priority, cs.id""",
            (channel,),
        ).fetchall()

    def _slot_checker(self, conn: sqlite3.Connection) -> Callable[[int, Capture], bool]:
        def has_slot(source_id: int, me: Capture) -> bool:
            row = conn.execute(
                """SELECT max_connections FROM iptv_sources
                   WHERE id = ? AND enabled = 1 AND watch_only = 0""",
                (source_id,),
            ).fetchone()
            if row is None:
                return False
            used = sum(
                1
                for c in [*self.captures.values(), *self.backups.values(), *self.tests.values()]
                if c is not me and c.source_id == source_id
            )
            return used < row["max_connections"]

        return has_slot

    def in_use(self) -> dict[int, int]:
        """Connections each provider has open for recordings right now."""
        out: dict[int, int] = {}
        for c in [*self.captures.values(), *self.backups.values(), *self.tests.values()]:
            if c.source_id is not None:
                out[c.source_id] = out.get(c.source_id, 0) + 1
        return out

    # ---- test clips -------------------------------------------------------------------

    def run_tests(self, conn: sqlite3.Connection, now: float) -> None:
        """Queue the automatic test of each upcoming recording, run tests while
        connections are free, and give way to recordings: a capture waiting for a
        connection stops any test, which runs again a minute later."""
        before = self.s.record_test_before_s
        if before > 0:
            with conn:
                conn.execute(
                    """INSERT INTO recording_tests (recording_id, channel, run_after)
                       SELECT r.id, p.channel, max(r.rec_start - ?, ?) FROM recordings r
                       JOIN epg_programmes p ON p.id = r.programme_id
                       WHERE r.status = 'scheduled' AND r.rec_start - ? <= ? AND r.rec_start > ?
                       AND NOT EXISTS (SELECT 1 FROM recording_tests t
                                       WHERE t.recording_id = r.id AND t.requested_by = 'rule')""",
                    (before, int(now), before, int(now), int(now) + 60),
                )
        if any(c.error == "waiting for a free IPTV connection" for c in self.captures.values()):
            for tid in list(self.tests):
                self.tests.pop(tid).stop()
                self._test_update(conn, tid, status="queued", run_after=int(now) + 60,
                                  note="paused: a recording needed the connection")  # fmt: skip

        for t in list(self.tests.values()):
            self._poll_test(conn, t, now)

        for row in conn.execute(
            """SELECT * FROM recording_tests WHERE status IN ('queued', 'running')
               AND run_after <= ? ORDER BY run_after, id""",
            (int(now),),
        ).fetchall():
            if row["id"] in self.tests:
                continue
            if row["requested_by"] == "rule":
                rec = conn.execute(
                    "SELECT status FROM recordings WHERE id = ?", (row["recording_id"],)
                ).fetchone()
                if rec is None or rec["status"] != "scheduled":  # cancelled, or under way
                    with conn:
                        conn.execute("DELETE FROM recording_tests WHERE id = ?", (row["id"],))
                    continue
            cap = self.captures.get(row["channel"])
            if cap is not None and cap.played and cap.proc is not None:
                st = cap.stream
                self._test_update(
                    conn, row["id"], status="ok", finished_at=int(now),
                    stream=f"{st['name']} ({st['provider']})",
                    note="the channel is recording right now and receiving data",
                )  # fmt: skip
                continue
            run = TestRun(self.s, row, self._streams(conn, row["channel"]))
            if not run.streams:
                why = "no stream for this channel: add a provider on Sources"
                self._test_update(conn, row["id"], status="failed", finished_at=int(now), note=why)
                continue
            if self.backups and len(self.captures) + len(self.backups) + len(
                self.tests
            ) >= connections(conn):
                self._drop_backup({}, "a test clip needs the connection")
            if run.next_stream(self._slot_checker(conn), now):
                self.tests[row["id"]] = run
                self._test_update(conn, row["id"], status="running", started_at=int(now),
                                  note=None)  # fmt: skip
            elif all("no free connection" in f for f in run.failures):
                if now - row["created_at"] > TEST_GIVE_UP_S:
                    self._test_update(conn, row["id"], status="failed", finished_at=int(now),
                                      note="no free IPTV connection for an hour")  # fmt: skip
                elif row["note"] != "waiting for a free IPTV connection":
                    self._test_update(conn, row["id"], note="waiting for a free IPTV connection")
            else:
                self._test_update(conn, row["id"], status="failed", finished_at=int(now),
                                  note="; ".join(run.failures))  # fmt: skip

    def _poll_test(self, conn: sqlite3.Connection, t: TestRun, now: float) -> None:
        if t.proc is None and t.resume_at:
            if now < t.resume_at:
                return
            t.resume_at = 0
            if not t.next_stream(self._slot_checker(conn), now):
                self._test_failed(conn, t, now)
            return
        code = t.proc.poll() if t.proc else 1
        if code is None and now - t.started < TEST_TIMEOUT_S:
            return
        st = t.streams[t.idx]
        label = f"{st['name']} ({st['provider']})"
        err = ""
        if code is None:
            err = "stuck, stopped"
        elif t.proc is not None:
            err = (t.proc.stderr.read() or b"").decode(errors="replace").strip()
        t.stop()
        info = probe_clip(t.clip) if t.clip.exists() and t.clip.stat().st_size > 50_000 else None
        if info and blank(t.clip):
            info, err = None, PLACEHOLDER
        if info and info["duration"] >= TEST_S / 2:
            thumb = t.dir / f"{t.id}.jpg"
            has_thumb = thumbnail(t.clip, thumb, min(info["duration"] / 2, 8))
            rate = t.clip.stat().st_size / max(info["duration"], 1) * 60 / 1e6
            note = (
                f"{info['width']}×{info['height']} {info['video']}"
                + (f", {info['audio']} audio" if info["audio"] else ", NO AUDIO")
                + f", {info['duration']:.0f} s, {rate:.1f} MB/min"
            )
            if t.failures:
                note += "; first tried: " + "; ".join(t.failures)
            self.tests.pop(t.id, None)
            self._test_update(
                conn, t.id, status="ok" if info["audio"] else "failed", finished_at=int(now),
                stream=label, note=note, clip_path=str(t.clip),
                thumb_path=str(thumb) if has_thumb else None,
            )  # fmt: skip
            return
        last = err.splitlines()[-1][:160] if err else "no video in the clip"
        t.failures.append(f"{label}: {last}")
        if err == PLACEHOLDER and t.idx + 1 < len(t.streams):
            t.resume_at = now + PLACEHOLDER_WAIT_S
            return
        if t.next_stream(self._slot_checker(conn), now):
            return
        self._test_failed(conn, t, now)

    def _test_failed(self, conn: sqlite3.Connection, t: TestRun, now: float) -> None:
        self.tests.pop(t.id, None)
        t.clip.unlink(missing_ok=True)
        note = "; ".join(t.failures)
        if t.failures and all(PLACEHOLDER in f for f in t.failures):
            note = "every stream was black and silent: the channel may be off air. " + note
        self._test_update(conn, t.id, status="failed", finished_at=int(now), note=note)

    @staticmethod
    def _test_update(conn: sqlite3.Connection, tid: int, **cols: object) -> None:
        sets = ", ".join(f"{k} = ?" for k in cols)
        with conn:
            conn.execute(f"UPDATE recording_tests SET {sets} WHERE id = ?", (*cols.values(), tid))

    def _note_open(self, conn: sqlite3.Connection, channel: str, note: str | None) -> None:
        with conn:
            conn.execute(
                """UPDATE recordings SET note = ? WHERE status = 'recording'
                   AND coalesce(note, '') <> coalesce(?, '')
                   AND coalesce(note, '') <> 'stopped by hand'
                   AND programme_id IN (SELECT id FROM epg_programmes WHERE channel = ?)""",
                (note, note, channel),
            )

    # ---- a recording's window has closed -----------------------------------------

    def finish(self, conn: sqlite3.Connection, r: sqlite3.Row) -> None:
        p = conn.execute(
            "SELECT * FROM epg_programmes WHERE id = ?", (r["programme_id"],)
        ).fetchone()
        folder = self.s.captures_dir / p["channel"]
        main, backup, stand_ins = [], [], 0
        for f, into in ((folder, main), (folder / "backup", backup)):
            found = [(s, path) for s, path in segments(f)
                     if r["rec_start"] - SEGMENT_S - 30 <= s < r["rec_end"]]  # fmt: skip
            found, dropped = drop_stand_ins(found)
            stand_ins += dropped
            into.extend((s, path, segment_length(path)) for s, path in found)
        replayed: dict[Path, float] = {}
        if main and backup:  # a replay ends a segment where it starts; the other fills it
            for into in (main, backup):
                for i, (s, path, n) in enumerate(into):
                    at = replay_at(path)
                    if at is not None:
                        log.warning("%s replays what it sent before, from %.0f s in",
                                    path.name, at)  # fmt: skip
                        into[i] = (s, path, at if n is None else min(n, at))
                        replayed[path] = into[i][2]
        replays = len(replayed)
        joins = 0
        segs, used_backup, gaps = pick_segments(main, backup, r["rec_start"], r["rec_end"])
        if main and backup:  # line every join up by the sound against the other capture
            first = next((x.start for x in segs if x.fill), r["rec_start"])
            shift = provider_shift(main, backup, first)
            if shift:
                log.info("recording %s: the backup runs %.1f s behind", r["id"], shift)
            cache: dict[Path, list[int] | None] = {}

            def fps(path: Path) -> list[int] | None:
                if path not in cache:
                    try:
                        cache[path] = fingerprint.compute(path)
                    except (subprocess.SubprocessError, OSError):
                        cache[path] = None
                return cache[path]

            segs, used_backup, gaps, joins = plan_join(
                main, backup, r["rec_start"], r["rec_end"], shift, fps, replayed
            )
        now = int(time.time())
        if not segs:
            why = "nothing was recorded"
            cap = self.captures.get(p["channel"])
            error = cap.error if cap else self.last_error.get(p["channel"])
            if r["status"] == "scheduled":
                why = "the app wasn't running during the slot"
            elif error:
                why += f": {error}"
            elif r["note"]:
                why += f": {r['note']}"
            with conn:
                conn.execute(
                    "UPDATE recordings SET status = 'failed', note = ?, updated_at = ?"
                    " WHERE id = ?",
                    (why, now, r["id"]),
                )
            log.warning("recording %s (%s) failed: %s", r["id"], p["title"], why)
            return

        span = r["rec_end"] - r["rec_start"]
        covered = round(span - sum(min(b, r["rec_end"]) - max(a, r["rec_start"]) for a, b in gaps))
        t = (
            conn.execute("SELECT * FROM titles WHERE id = ?", (r["title_id"],)).fetchone()
            if r["title_id"]
            else None
        )
        folder = self.s.recordings_dir / str(r["id"])
        folder.mkdir(parents=True, exist_ok=True)
        when = time.strftime("%Y-%m-%d %H%M", time.localtime(p["start"]))
        name = safe_name(
            f"{p['title']} ({p['year'] or 'pa vit'}) - {BY_KEY[p['channel']].name} {when}"
        )
        out = folder / f"{name}.ts"
        converted = self._join(segs, out)

        sidecar = {
            "title_sq": p["title"],
            "original_title": p["original_title"],
            "year": (t["year"] if t else None) or p["year"],
            "tmdb_id": t["tmdb_id"] if t else None,
            "source_kind": "iptv",
            "source_ref": f"{p['channel']}:{p['start']}",
            "expected_duration_s": p["end"] - p["start"],
            "recording_gaps": lost_notes(
                [(int(a), int(b)) for a, b in gaps], r["rec_start"], p["start"], p["end"]
            ),
        }
        if p["kind"] == "episode":
            # An episode of a followed show: filed under the show (docs/DESIGN.md, "Series").
            from . import series

            show = conn.execute(
                """SELECT t.tmdb_id FROM shows s JOIN titles t ON t.id = s.title_id
                   WHERE s.key = ? AND t.kind = 'show'""",
                (p["show_key"],),
            ).fetchone()
            if show and show["tmdb_id"]:
                ref = series.numbered(p["title"])
                sidecar.update(
                    show_tmdb_id=show["tmdb_id"],
                    season=ref.season if ref else None,
                    episodes=ref.episodes if ref else [],
                    slot_start_s=max(0, p["start"] - segs[0].start),
                    slot_duration_s=p["end"] - p["start"],
                    year=None,
                    tmdb_id=None,
                )
        sidecar_path(out).write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), "utf-8")
        note = f"recorded {covered // 60} of {span // 60} min"
        long_gaps = [(a, b) for a, b in gaps if b - a > 60]
        if long_gaps:
            hm = lambda t: time.strftime("%H:%M", time.localtime(t))  # noqa: E731
            note += "; gaps: " + ", ".join(f"{hm(a)}-{hm(b)}" for a, b in long_gaps)
        short = [b - a for a, b in gaps if b - a <= 60]
        if short:
            note += (
                f"; {len(short)} short dropout{'s' if len(short) > 1 else ''} ({sum(short):.0f} s)"
            )
        if replays:
            note += f"; cut {replays} replay{'s' if replays > 1 else ''} of the provider's buffer"
        if joins:
            note += f"; lined up {joins} join{'s' if joins > 1 else ''} by the sound"
        if used_backup:
            note += f"; {used_backup}"
        if stand_ins:
            s = "s" if stand_ins > 1 else ""
            note += f"; dropped {stand_ins} segment{s} of the provider's stand-in picture"
        if converted:
            s = "s" if converted > 1 else ""
            note += f"; re-encoded {converted} segment{s} that came in another format"
        if r["note"] == "stopped by hand":
            note = "stopped by hand; " + note
        with conn:
            conn.execute(
                """UPDATE recordings SET status = 'done', output_path = ?, segments = ?,
                       note = ?, updated_at = ? WHERE id = ?""",
                (str(out), json.dumps({"count": len(segs), "covered_s": covered,
                                       "gaps": [(round(a), round(b)) for a, b in gaps]}),
                 note, now, r["id"]),
            )  # fmt: skip
        jobs.enqueue(conn, "ingest", {"path": str(out)})
        log.info("recording %s (%s) done: %s", r["id"], p["title"], note)

    def _join(self, segs: list[Part], out: Path) -> int:
        return join_segments(segs, out)

    # ---- old segments ---------------------------------------------------------------

    def cleanup(self, conn: sqlite3.Connection, now: float) -> None:
        """Delete segments no open or upcoming recording needs, once KEEP_SEGMENTS_S old
        (kept that long so a recording that came out wrong can be joined again)."""
        root = self.s.captures_dir
        if not root.is_dir():
            return
        for folder in root.iterdir():
            if not folder.is_dir() or folder.name == "watch":
                continue
            row = conn.execute(
                """SELECT min(r.rec_start) FROM recordings r JOIN epg_programmes p
                   ON p.id = r.programme_id WHERE p.channel = ?
                   AND r.status IN ('scheduled', 'recording')""",
                (folder.name,),
            ).fetchone()
            keep_from = (row[0] if row[0] is not None else now) - SEGMENT_S - 60
            for s, path in [*segments(folder), *segments(folder / "backup")]:
                if s < keep_from and s < now - KEEP_SEGMENTS_S:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass


def join_segments(segs: list[Part], out: Path) -> int:
    """ffmpeg's concat demuxer evens out the timestamps across a reconnect; plain
    byte concatenation (MPEG-TS allows it) is the fallback.

    The recording takes the format most of its own segments came in: a provider can
    hand out a different feed on a reconnect (AAC at 1046x576 one time, MP2 at
    720x576 the next), so one capture isn't always one format. Fill parts, and whole
    segments in another format, are re-encoded to it first; one that can't be is
    left out. Returns how many whole segments had to be re-encoded.

    ffmpeg stops at the first file it can't open and still reports success, so the
    result's length is checked: a short one is joined again without the files that
    can't be read, and byte by byte if that is short too."""
    formats: dict[Path, dict | None] = {}
    for x in segs:
        if x.path not in formats:
            formats[x.path] = stream_format(x.path)
    weight: list[tuple[dict, float]] = []
    for x in segs:
        f = formats[x.path]
        if x.fill or f is None:
            continue
        secs = segment_length(x.path) or SEGMENT_S
        for k, (g, w) in enumerate(weight):
            if same_format(f, g):
                weight[k] = (g, w + secs)
                break
        else:
            weight.append((f, secs))
    like = (
        max(weight, key=lambda gw: gw[1])[0]
        if weight
        else (formats[segs[0].path] if segs else None)
    )
    parts: list[Path] = []
    temps: list[Path] = []
    converted = 0
    for i, x in enumerate(segs):
        f = formats[x.path]
        if not x.fill and (f is None or like is None or same_format(f, like)):
            parts.append(x.path)
            continue
        clip = out.with_name(f".fill-{i}.ts")
        temps.append(clip)
        if not x.fill:
            converted += 1
        if like and fill_clip(x, like, clip):
            parts.append(clip)
    try:
        lengths = {p: segment_length(p) for p in dict.fromkeys(parts)}
        # A jump in a segment's timestamps can make it look hours long: capped.
        want = sum(min(lengths[p] or 0, SEGMENT_S + 30) for p in parts)
        readable = [p for p in parts if lengths[p] is not None]
        if not (_concat(parts, out, want) or (
            readable and len(readable) < len(parts) and _concat(readable, out, want)
        )):  # fmt: skip
            log.warning("joining %s byte by byte instead", out.name)
            with open(out, "wb") as f:
                for p in parts:
                    try:
                        with open(p, "rb") as src:
                            shutil.copyfileobj(src, f)
                    except FileNotFoundError:
                        log.warning("joining %s: %s is gone", out.name, p.name)
    finally:
        for clip in temps:
            clip.unlink(missing_ok=True)
    return converted


JOIN_SLACK_S = 30  # a join may come out this much shorter than its parts (or 1% of them)


def _concat(parts: list[Path], out: Path, want: float) -> bool:
    """Join by stream copy with ffmpeg's concat demuxer. False when it failed, or came out
    shorter than the `want` seconds its parts hold."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts), "utf-8")
    try:
        subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "concat", "-safe", "0", "-i", str(lst),
             "-map", "0", "-c", "copy", "-f", "mpegts", str(out)],
            check=True, capture_output=True, timeout=3600,
        )  # fmt: skip
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("concat of %s failed: %s", out.name, e)
        return False
    finally:
        lst.unlink(missing_ok=True)
    got = segment_length(out) or 0
    if got < want - max(JOIN_SLACK_S, want * 0.01):
        log.warning("concat of %s holds %.0f s of %.0f s", out.name, got, want)
        return False
    return True
