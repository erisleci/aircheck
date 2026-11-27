"""Audio fingerprints, to tell a rerun of an episode from a new one.

The guide rarely says which episode airs, and kids channels repeat a lot. ffmpeg's
chromaprint muxer turns the audio of the guide slot into a list of 32-bit values,
about 8 a second. Two recordings of the same episode share long stretches of values
(a few bits may differ); two episodes of one show share only the theme song and the
odd shared clip. So a recording is a repeat when long matching stretches with the
fingerprints we already have cover most of it.
"""

from __future__ import annotations

import logging
import random
import subprocess
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
ITEMS_PER_S = 11025 / 1365  # chromaprint's default: 4096-sample frames, 1/3 overlap
MAX_BIT_ERRORS = 8  # of 32: still the same moment of audio
WINDOW = 16  # items smoothed together (~2 s)
MIN_RUN_S = 20  # a shorter shared stretch is a theme song or a clip
REPEAT_COVERAGE = 0.7  # this much of the recording found elsewhere: a repeat
TOP_OFFSETS = 3


def compute(
    path: Path, start_s: float = 0.0, duration_s: float | None = None, *, timeline: bool = False
) -> list[int]:
    """The fingerprint of the first audio track, from start_s for duration_s.

    timeline: item i is the sound at start_s + i / ITEMS_PER_S. A recording's audio has
    holes (packets the provider never sent, frames the decoder threw away), and a plain
    fingerprint closes them up, so deep into a film it can run minutes ahead of the
    clock. With timeline it is made a minute at a time, each minute from its own place
    in the file, with the holes the packets' timestamps show put back as items that
    match nothing."""
    if timeline:
        return _timeline(path, start_s, duration_s)
    cmd = [FFMPEG, "-v", "error", "-nostdin"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.2f}"]
    if duration_s:
        cmd += ["-t", f"{duration_s:.2f}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-f", "chromaprint", "-fp_format", "raw", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True, timeout=600).stdout
    a = array("I")
    a.frombytes(out[: len(out) - len(out) % 4])
    return a.tolist()


CHUNK_S = 60
WARMUP_S = 3  # sound read each side of a minute: the items near a seek or an end differ


def _filler(n: int) -> list[int]:
    """Items that match neither real sound nor filler anywhere else."""
    return [random.getrandbits(32) for _ in range(n)]


def _timeline(path: Path, start_s: float, duration_s: float | None) -> list[int]:
    from concurrent.futures import ThreadPoolExecutor

    start_s = max(0.0, start_s)
    if duration_s is None:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0",
             str(path)], capture_output=True, text=True, timeout=60,
        ).stdout  # fmt: skip
        try:
            duration_s = float(out.strip()) - start_s
        except ValueError:
            duration_s = 0.0
    end_s = start_s + max(0.0, duration_s)
    holes = audio_holes(path, start_s, duration_s)
    chunks = []
    t = start_s
    while t < end_s - 0.5:
        chunks.append((t, min(end_s, t + CHUNK_S)))
        t += CHUNK_S

    def one(chunk: tuple[float, float]) -> list[int]:
        a, b = chunk
        w = min(WARMUP_S, a)
        try:
            fp = compute(path, a - w, b - a + w + WARMUP_S)
        except subprocess.SubprocessError:
            fp = []
        inside = []
        for at, gap in holes:  # a hole the seek lands in starts the minute
            if at + gap > a - w and at < b:
                inside.append((max(at, a - w), at + gap - max(at, a - w)))
        fp = _with_holes(fp, inside, a - w)[round(w * ITEMS_PER_S) :]
        i0, i1 = round((a - start_s) * ITEMS_PER_S), round((b - start_s) * ITEMS_PER_S)
        fp = fp[: i1 - i0]
        return fp + _filler(i1 - i0 - len(fp))

    with ThreadPoolExecutor(4) as pool:
        return [v for part in pool.map(one, chunks) for v in part]


MAX_HOLE_S = 600  # a jump longer than this is a broken timestamp, not lost sound


def audio_holes(
    path: Path, start_s: float = 0.0, duration_s: float | None = None
) -> list[tuple[float, float]]:
    """Where the first audio track has no packets: (file time, seconds missing), from
    the packets' timestamps. A timestamp that jumps back, or ahead by more than
    MAX_HOLE_S, is taken as broken and the sound as continuous there."""
    # Times in the file count from its start time (a .ts starts at 1.4 s), as -ss does.
    zero = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=start_time", "-of", "csv=p=0",
         str(path)], capture_output=True, text=True, timeout=60,
    ).stdout.strip()  # fmt: skip
    try:
        t0 = float(zero)
    except ValueError:
        t0 = 0.0
    cmd = ["ffprobe", "-v", "quiet", "-select_streams", "a:0",
           "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0"]  # fmt: skip
    if start_s > 0 or duration_s:
        lo = max(0.0, t0 + start_s - 1)
        cmd += ["-read_intervals", f"{lo:.2f}%+{(duration_s or 1e7) + 2:.2f}"]
    out = subprocess.run(cmd + [str(path)], capture_output=True, text=True, timeout=600).stdout
    holes: list[tuple[float, float]] = []
    expected = prev = None
    typical = 0.024  # a packet's length when the file doesn't say (mp2 at 48 kHz)
    end = start_s + duration_s if duration_s else None
    for line in out.splitlines():
        pts, _, dur = line.partition(",")
        try:
            t = float(pts) - t0
        except ValueError:
            continue
        try:
            d = float(dur)
        except ValueError:
            d = None
        if t < start_s - 0.05 or (end is not None and t > end):
            continue
        if prev is not None and 0 < t - prev < 0.1:
            typical = t - prev
        prev = t
        if expected is None and t > start_s + 0.05:
            expected = start_s  # the sound starts late
        if expected is not None:
            gap = t - expected
            if 0.05 < gap <= MAX_HOLE_S:
                holes.append((expected, gap))
            elif gap < -0.05 or gap > MAX_HOLE_S:
                t = expected  # a broken timestamp
        expected = t + (d if d is not None else typical)
    return holes


def _with_holes(fp: list[int], holes: list[tuple[float, float]], start_s: float) -> list[int]:
    """fp (decoded sound, holes closed up) laid out on the file's clock from start_s."""
    out: list[int] = []
    taken = 0  # fp items used
    clock = start_s  # file time reached
    for at, gap in holes:
        n = int(round((at - clock) * ITEMS_PER_S))
        out += fp[taken : taken + max(0, n)]
        taken += max(0, n)
        out += _filler(int(round(gap * ITEMS_PER_S)))
        clock = at + gap
    out += fp[taken:]
    return out


def to_blob(fp: list[int]) -> bytes:
    return array("I", fp).tobytes()


def from_blob(b: bytes) -> list[int]:
    a = array("I")
    a.frombytes(b)
    return a.tolist()


def covered(
    a: list[int], b: list[int], offset: int, min_run_s: float = MIN_RUN_S
) -> list[tuple[int, int]]:
    """Stretches of `a` (start, end item) that match `b` shifted by `offset`
    (a[i] ~ b[i + offset]), at least min_run_s long."""
    lo, hi = max(0, -offset), min(len(a), len(b) - offset)
    if hi - lo < WINDOW:
        return []
    good = [(a[i] ^ b[i + offset]).bit_count() <= MAX_BIT_ERRORS for i in range(lo, hi)]
    min_run = int(min_run_s * ITEMS_PER_S)
    runs, start, w = [], None, 0
    for k in range(len(good)):
        w += good[k] - (good[k - WINDOW] if k >= WINDOW else 0)
        ok = k >= WINDOW - 1 and 2 * w >= WINDOW
        if ok and start is None:
            start = k - WINDOW + 1
        elif not ok and start is not None:
            if k - start >= min_run:
                runs.append((lo + start, lo + k))
            start = None
    if start is not None and len(good) - start >= min_run:
        runs.append((lo + start, hi))
    return runs


def offsets(a: list[int], b: list[int], top: int = TOP_OFFSETS, min_votes: int = 5) -> list[int]:
    """The likeliest alignments of a with b (b index minus a index), from exactly
    equal values."""
    where: dict[int, list[int]] = {}
    for j, v in enumerate(b):
        where.setdefault(v, []).append(j)
    votes: Counter[int] = Counter()
    for i, v in enumerate(a):
        for j in where.get(v, ())[:8]:
            votes[j - i] += 1
    return [off for off, n in votes.most_common(top) if n >= min_votes]


@dataclass
class Overlap:
    other: int  # the stored fingerprint's key
    items: int  # items of the new fingerprint it covers


def compare(new: list[int], others: dict[int, list[int]]) -> tuple[float, list[Overlap]]:
    """How much of `new` the others cover between them (0-1), and how much each one
    covers on its own, best first."""
    if not new:
        return 0.0, []
    cover = bytearray(len(new))
    per: list[Overlap] = []
    for key, other in others.items():
        mine = bytearray(len(new))
        for off in offsets(new, other):
            for s, e in covered(new, other, off):
                mine[s:e] = b"\x01" * (e - s)
        n = sum(mine)
        if n:
            per.append(Overlap(key, n))
            for i in range(len(new)):
                cover[i] |= mine[i]
    per.sort(key=lambda o: o.items, reverse=True)
    return sum(cover) / len(new), per
