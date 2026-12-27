"""Trim queue: cut the padding off IPTV recordings.

A recording runs from a few minutes before the programme to well after it (see
Settings.record_pad_*), so the file holds the end of the last programme, ads and the
start of the next one. The Trim page shows frames around where the film should start
and end; you pick the two points and a `trim` job cuts the file without re-encoding.

The cut is a stream copy, so it starts on the keyframe at or before the chosen start:
up to a few seconds early, never late. The untrimmed file goes to trash/, like an
upgraded copy, until you empty it.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from . import jobs, media

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FRAMES = 17  # frames in one strip
_frame_slots = threading.Semaphore(3)  # ffmpeg runs for thumbnails at once


class TrimError(RuntimeError):
    pass


def recording_for(conn: sqlite3.Connection, copy: sqlite3.Row) -> sqlite3.Row | None:
    """The recording a copy came from. The recorder's sidecar names the programme as
    "<channel>:<start>"."""
    ref = copy["source_ref"] or ""
    channel, _, start = ref.partition(":")
    if not start.isdigit():
        return None
    return conn.execute(
        """SELECT r.rec_start, r.rec_end, p.start, p.end, p.channel, p.title
           FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           WHERE p.channel = ? AND p.start = ? ORDER BY r.id DESC LIMIT 1""",
        (channel, int(start)),
    ).fetchone()


def suggest(conn: sqlite3.Connection, copy: sqlite3.Row) -> tuple[float, float]:
    """Where the film probably starts and ends in the file, from the guide's slot.
    The file starts about at rec_start (the first one-minute segment may begin a
    little earlier). Without a recording row, the whole file."""
    dur = float(copy["duration_s"] or 0)
    r = recording_for(conn, copy)
    if r is None:
        return 0.0, dur
    start = max(0.0, min(float(r["start"] - r["rec_start"]), dur))
    end = max(start, min(float(r["end"] - r["rec_start"]), dur))
    return start, end


def strip(centre: float, step: float, duration: float) -> list[float]:
    """FRAMES times `step` apart around `centre`, kept inside the file."""
    step = max(1.0, step)
    half = FRAMES // 2
    first = centre - half * step
    first = max(0.0, min(first, duration - (FRAMES - 1) * step))
    return [round(first + i * step, 1) for i in range(FRAMES) if first + i * step <= duration]


def frame(path: Path, at_s: float, cache: Path) -> Path | None:
    """One small JPEG at `at_s`, cached."""
    out = cache / f"{int(at_s * 10)}.jpg"
    if out.exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.jpg")
    with _frame_slots:
        try:
            subprocess.run(
                [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", f"{at_s:.1f}", "-i", str(path), "-frames:v", "1",
                 "-vf", "scale=320:-2", "-q:v", "5", str(tmp)],
                capture_output=True, timeout=30, check=True,
            )  # fmt: skip
        except (subprocess.SubprocessError, OSError):
            tmp.unlink(missing_ok=True)
            return None
    if not tmp.exists():
        return None
    os.replace(tmp, out)
    return out


def queue(
    conn: sqlite3.Connection, copy_id: int, start_s: float, end_s: float, *, auto: bool = False
) -> int:
    """Queue a trim job. auto: auto-trim chose the cuts (docs/DESIGN.md "Auto-trim"), so
    they don't teach it; a trim made by hand does."""
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        raise TrimError("no such copy")
    dur = float(c["duration_s"] or 0)
    if not 0 <= start_s < end_s:
        raise TrimError("the end has to come after the start")
    if end_s - start_s < 60:
        raise TrimError("that leaves less than a minute")
    if dur and start_s >= dur:
        raise TrimError("the start is past the end of the file")
    with conn:
        conn.execute(
            """DELETE FROM jobs WHERE type = 'trim' AND status IN ('queued', 'failed')
               AND json_extract(payload, '$.copy_id') = ?""",
            (copy_id,),
        )
    payload = {"copy_id": copy_id, "start_s": start_s, "end_s": min(end_s, dur or end_s)}
    if auto:
        payload["auto"] = True
    return jobs.enqueue(conn, "trim", payload)


def pending(conn: sqlite3.Connection) -> dict[int, sqlite3.Row]:
    rows = conn.execute(
        """SELECT * FROM jobs WHERE type = 'trim' AND status IN ('queued', 'running', 'failed')
           ORDER BY id"""
    ).fetchall()
    return {json.loads(j["payload"])["copy_id"]: j for j in rows}


def cut(
    conn: sqlite3.Connection,
    copy_id: int,
    start_s: float,
    end_s: float,
    *,
    to_trash: Callable[[Path], Path],
    frames_dir: Path | None = None,
) -> Path:
    """Cut a copy to [start_s, end_s] in place. The old file goes to trash."""
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        raise TrimError(f"copy {copy_id} is gone")
    src = Path(c["path"])
    if not src.exists():
        raise TrimError(f"{src} isn't on disk")
    size = src.stat().st_size
    if shutil.disk_usage(src.parent).free < size * 1.1:
        raise TrimError("not enough free space to write the trimmed copy")
    tmp = src.with_name(f".{src.stem}.trimming{src.suffix}")
    want = end_s - start_s

    def write(length: float) -> media.Probe:
        subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", f"{start_s:.3f}", "-i", str(src), "-t", f"{length:.3f}",
             "-map", "0", "-c", "copy", "-map_metadata", "0", "-map_chapters", "-1",
             "-avoid_negative_ts", "make_zero", str(tmp)],
            capture_output=True, timeout=3600, check=True,
        )  # fmt: skip
        return media.probe(tmp)

    try:
        p = write(want)
        if p.duration_s > want + 30:
            # The end is right at a hole in the file. ffmpeg stops by decode time, so a
            # frame shown after the hole but decoded before it comes along and stretches
            # the cut across the hole. Stop a second before it.
            p = write(want - 1)
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        raise TrimError(f"ffmpeg failed: {e.stderr.decode(errors='replace').strip()[:300]}") from e
    except (subprocess.SubprocessError, OSError, media.ProbeError) as e:
        tmp.unlink(missing_ok=True)
        raise TrimError(f"trim failed: {e}") from e
    # Keyframes can make it a few seconds longer; much shorter means the cut went wrong.
    if not want - 30 <= p.duration_s <= want + 30:
        tmp.unlink(missing_ok=True)
        raise TrimError(f"the cut came out {p.duration_s:.0f} s long, not {want:.0f} s")

    old = to_trash(src)
    os.replace(tmp, src)
    with conn:
        conn.execute(
            "UPDATE copies SET needs_trim = 0, duration_s = ?, size_bytes = ? WHERE id = ?",
            (p.duration_s, src.stat().st_size, copy_id),
        )
    if frames_dir is not None:
        shutil.rmtree(frames_dir, ignore_errors=True)
    log.info("trimmed copy %s to %.0f-%.0f s; untrimmed file in %s", copy_id, start_s, end_s, old)
    return src
