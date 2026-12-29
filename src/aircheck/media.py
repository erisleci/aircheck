"""ffprobe and the health check (docs/DESIGN.md, "Ingest", steps 1-2)."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Health = Literal["ok", "suspect", "bad"]
HEALTH_RANK = {"bad": 0, "suspect": 1, "ok": 2}

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".m4v", ".ts", ".m2ts", ".avi", ".mov", ".webm", ".mpg"}


class ProbeError(RuntimeError):
    pass


@dataclass
class AudioTrack:
    index: int
    codec: str | None
    language: str | None
    channels: int | None


@dataclass
class Probe:
    duration_s: float
    width: int | None
    height: int | None
    video_codec: str | None
    audio: list[AudioTrack] = field(default_factory=list)
    subtitles: int = 0
    format_name: str | None = None

    @property
    def has_video(self) -> bool:
        return self.video_codec is not None


def probe(path: Path) -> Probe:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise ProbeError(f"ffprobe failed: {r.stderr.strip()[:300]}")
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    audio = [
        AudioTrack(
            index=s["index"],
            codec=s.get("codec_name"),
            language=(s.get("tags") or {}).get("language"),
            channels=s.get("channels"),
        )
        for s in streams
        if s.get("codec_type") == "audio"
    ]
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    if video is None and not audio:
        raise ProbeError("no audio or video streams")
    return Probe(
        duration_s=duration,
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        video_codec=video.get("codec_name") if video else None,
        audio=audio,
        subtitles=sum(1 for s in streams if s.get("codec_type") == "subtitle"),
        format_name=(data.get("format") or {}).get("format_name"),
    )


@dataclass
class HealthResult:
    status: Health
    reasons: list[str]
    longest_black_s: float = 0.0
    longest_silence_s: float = 0.0


_BLACK_RE = re.compile(r"black_duration:\s*([\d.]+)")
_SILENCE_RE = re.compile(r"silence_duration:\s*([\d.]+)")


def _longest(cmd: list[str], pattern: re.Pattern[str]) -> float:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return max((float(m) for m in pattern.findall(r.stderr)), default=0.0)


def longest_black(path: Path, min_s: float) -> float:
    # Keyframes only: fast, and plenty to find a 2-minute black stretch.
    return _longest(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-skip_frame",
            "nokey",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            f"blackdetect=d={min_s}:pix_th=0.10",
            "-an",
            "-f",
            "null",
            "-",
        ],
        _BLACK_RE,
    )


def longest_silence(path: Path, min_s: float) -> float:
    return _longest(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            f"silencedetect=n=-50dB:d={min_s}",
            "-vn",
            "-f",
            "null",
            "-",
        ],
        _SILENCE_RE,
    )


CHOPPY_MIN_HOLE_S = 0.1  # a silence this long between two scraps of sound counts
CHOPPY_PER_S = 1.0  # at least this many holes a second...
CHOPPY_SILENT = 0.4  # ... taking up this share of the time...
CHOPPY_STEADY = 0.8  # ... with this share of them evenly spaced
CHOPPY_BAD = 0.2  # a recording broken up for this share of its length is no use
_SILENCE_AT_RE = re.compile(r"silence_end:\s*(-?[\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)")


def choppy_minutes(path: Path) -> tuple[list[int], float]:
    """The minutes in which the feed breaks up, and the file's length in minutes.

    A provider's encoder can fall behind and send one frame in nine with a scrap of
    sound, in a steady beat, for hours. The file is flawless to a decoder (the frames in
    between are repeats, the sound between is digital silence), but nothing in it can be
    watched or heard. Speech and music never fall silent several times a second, evenly,
    for a minute, so the sound alone settles it and the picture needn't be decoded."""
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0", "-vn",
         "-af", f"silencedetect=n=-60dB:d={CHOPPY_MIN_HOLE_S}", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace",
    )  # fmt: skip
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    length = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    holes: dict[int, list[tuple[float, float]]] = {}
    for end, dur in _SILENCE_AT_RE.findall(r.stderr):
        holes.setdefault(max(0, int(float(end) // 60)), []).append((float(end), float(dur)))
    out = []
    for minute, hs in sorted(holes.items()):
        span = min(60.0, length - 60 * minute)
        if span < 10 or len(hs) < CHOPPY_PER_S * span:
            continue
        if sum(d for _, d in hs) < CHOPPY_SILENT * span:
            continue
        beats = [b[0] - a[0] for a, b in zip(hs, hs[1:], strict=False)]
        beat = sorted(beats)[len(beats) // 2]
        if sum(abs(b - beat) <= 0.15 * beat for b in beats) >= CHOPPY_STEADY * len(beats):
            out.append(minute)
    return out, length / 60


def health_check(
    path: Path,
    p: Probe,
    expected_duration_s: float | None = None,
    *,
    gap_s: float = 120.0,
    scan: bool = True,
) -> HealthResult:
    """ok / suspect / bad. Never decides to delete anything: it only labels."""
    reasons: list[str] = []
    bad = False
    if not p.has_video:
        reasons.append("no video stream")
        bad = True
    if not p.audio:
        reasons.append("no audio stream")
        bad = True
    if expected_duration_s and p.duration_s:
        ratio = p.duration_s / expected_duration_s
        if ratio < 0.5:
            reasons.append(f"only {ratio:.0%} of the expected length")
            bad = True
        elif ratio < 0.9:
            reasons.append(f"{ratio:.0%} of the expected length")

    black = silence = 0.0
    if scan and not bad:
        black = longest_black(path, gap_s)
        if black >= gap_s:
            reasons.append(f"black for {black:.0f}s")
        silence = longest_silence(path, gap_s)
        if silence >= gap_s:
            reasons.append(f"silent for {silence:.0f}s")
        choppy, minutes = choppy_minutes(path)
        if choppy:
            reasons.append(
                f"the picture and sound break up for {len(choppy)} of {minutes:.0f} min"
                f" (from {choppy[0] // 60}:{choppy[0] % 60:02d}:00)"
            )
            bad = len(choppy) >= CHOPPY_BAD * minutes

    status: Health = "bad" if bad else ("suspect" if reasons else "ok")
    return HealthResult(status, reasons, round(black, 1), round(silence, 1))
