"""Clip Studio core engine: catalog queries, validation, ASS/SRT, FFmpeg rendering,
Whisper captions, scene inspection, boundary snapping, and job handlers."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from . import jobs, publish, storage, trim
from .config import Settings
from .normalize import fold

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

ASPECTS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}
FRAMINGS: tuple[str, ...] = ("blur", "crop", "cinema")

MIN_DURATION_MS = 1_000
MAX_DURATION_MS = 120_000
DEFAULT_DURATION_MS = 30_000
MIN_FADE_MS = 0
MAX_FADE_MS = 1_000
DEFAULT_FADE_MS = 150
MAX_TITLE_CHARS = 120
MAX_NAME_CHARS = 120
MAX_SOCIAL_CHARS = 2_000
MAX_HASHTAGS_CHARS = 400
MAX_CAPTION_ROWS = 120
MAX_CAPTION_TEXT = 180

INTERLACED_FIELD_ORDERS = frozenset({"tt", "bb", "tb", "bt"})
FULL_COLOR_RANGES = frozenset({"pc", "jpeg"})

MEDIA_FIELDS = (
    "copy_id",
    "start_ms",
    "end_ms",
    "audio_pos",
    "aspect",
    "framing",
    "crop_x",
    "fade_ms",
    "title_overlay",
    "captions",
    "burn_captions",
)

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE_RE = re.compile(r"[ \t]+")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)")
_SCDET_TIME_RE = re.compile(r"lavfi\.scd\.time[:=]\s*([\d.]+)")

_RATINGS_CACHE: dict[Path, tuple[int, int, RatingsSnapshot]] = {}
_RATINGS_LOCK = threading.Lock()
_TMDB_POPULAR_TTL_S = 6 * 3600
_TMDB_POPULAR_CACHE: dict[int, tuple[float, dict[int, tuple[int, float]]]] = {}
_TMDB_POPULAR_LOCK = threading.Lock()
_WHISPER_MODELS: dict[tuple[str, str], Any] = {}
_WHISPER_LOCK = threading.Lock()
_WHISPER_RUN_LOCK = threading.Lock()


class ClipError(RuntimeError):
    """Base error for clip operations."""


class ClipValidationError(ClipError):
    """Invalid user or tool parameters."""

    final = True


class RevisionConflict(ClipError):
    """Stale expected_revision on an edit or queue request."""


class SourceUnavailableError(ClipError):
    """The source movie copy is missing, ineligible, or modified on disk."""

    final = True


class ClipBusyError(ClipError):
    """Operation cannot proceed while a clip job is queued or running."""


@dataclass(frozen=True)
class Caption:
    start_ms: int
    end_ms: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"start_ms": self.start_ms, "end_ms": self.end_ms, "text": self.text}


@dataclass(frozen=True)
class ClipSpec:
    copy_id: int
    start_ms: int
    end_ms: int
    audio_pos: int = 0
    aspect: str = "9:16"
    framing: str = "blur"
    crop_x: float = 0.5
    fade_ms: int = DEFAULT_FADE_MS
    title_overlay: str = ""
    captions: tuple[Caption, ...] = ()
    burn_captions: bool = False
    name: str = ""
    social_sq: str = ""
    social_en: str = ""
    hashtags: str = ""

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class AudioStream:
    pos: int
    index: int
    codec: str | None
    language: str | None
    channels: int | None
    sample_rate: int | None = None
    title: str | None = None

    def label(self) -> str:
        parts = [f"Track {self.pos + 1}"]
        if self.language:
            parts.append(self.language.upper())
        if self.title:
            parts.append(self.title)
        if self.channels:
            parts.append(f"{self.channels}ch")
        if self.codec:
            parts.append(self.codec)
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": self.pos,
            "index": self.index,
            "codec": self.codec,
            "language": self.language,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "title": self.title,
            "label": self.label(),
        }


@dataclass(frozen=True)
class SourceProbe:
    duration_ms: int
    width: int | None
    height: int | None
    sar_num: int = 1
    sar_den: int = 1
    video_codec: str | None = None
    pix_fmt: str | None = None
    color_range: str | None = None
    field_order: str | None = None
    format_name: str | None = None
    audio: tuple[AudioStream, ...] = ()

    @property
    def is_interlaced(self) -> bool:
        return (self.field_order or "").lower() in INTERLACED_FIELD_ORDERS

    @property
    def is_full_range(self) -> bool:
        return (self.color_range or "").lower() in FULL_COLOR_RANGES or (
            self.pix_fmt or ""
        ).lower().startswith("yuvj")

    @property
    def has_nonsquare_sar(self) -> bool:
        return self.sar_num > 0 and self.sar_den > 0 and self.sar_num != self.sar_den


@dataclass(frozen=True)
class RatingsSnapshot:
    ratings: dict[int, tuple[float, int]]
    updated_at: int | None
    path: Path | None


# ---- time formatting & parsing ------------------------------------------------


def format_ms(ms: int) -> str:
    """Format milliseconds as HH:MM:SS.mmm."""
    ms = max(0, int(ms))
    total_s, rem_ms = divmod(ms, 1000)
    h, rem_s = divmod(total_s, 3600)
    m, s = divmod(rem_s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{rem_ms:03d}"


def format_clock_short(ms: int) -> str:
    """Format milliseconds as MM:SS or H:MM:SS for display."""
    total_s = max(0, int(ms)) // 1000
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_timestamp_ms(value: str | int | float) -> int:
    """Parse 'HH:MM:SS.mmm', 'MM:SS.mmm', 'SS.mmm', or numeric seconds to integer ms."""
    if isinstance(value, bool):
        raise ClipValidationError("timestamp must be a number or clock string")
    if isinstance(value, int):
        if value < 0:
            raise ClipValidationError("timestamp must be >= 0")
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            raise ClipValidationError("timestamp must be a finite non-negative number")
        return int(round(value * 1000))
    raw = (value or "").strip()
    if not raw:
        raise ClipValidationError("timestamp is empty")
    parts = raw.split(":")
    if len(parts) > 3:
        raise ClipValidationError(f"invalid timestamp: {raw!r}")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ClipValidationError(f"invalid timestamp: {raw!r}") from exc
    if any(not math.isfinite(n) or n < 0 for n in nums):
        raise ClipValidationError(f"invalid timestamp: {raw!r}")
    if len(parts) > 1 and any(n >= 60 for n in nums[1:]):
        raise ClipValidationError(f"minutes/seconds must be < 60 in {raw!r}")
    total_s = 0.0
    for n in nums:
        total_s = total_s * 60.0 + n
    return int(round(total_s * 1000))


def sanitize_text(text: str | None, *, max_len: int, multiline: bool = False) -> str:
    raw = str(text or "")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = _CTRL_RE.sub("", raw)
    if multiline:
        lines = [_SPACE_RE.sub(" ", line).strip() for line in raw.split("\n")]
        cleaned = "\n".join(line for line in lines if line)
    else:
        cleaned = _SPACE_RE.sub(" ", raw.replace("\n", " ")).strip()
    return cleaned[:max_len]


def slugify_filename(name: str, clip_id: int) -> str:
    base = _NON_SLUG_RE.sub("-", fold(name or "")).strip("-")
    if not base:
        base = f"clip-{clip_id}"
    return f"{base[:64]}-{clip_id}.mp4"


# ---- path safety & storage ----------------------------------------------------


def _has_symlink_relative(root: Path, path: Path) -> bool:
    """Return True if `path` or any component under `root` is a symlink."""
    cur = path
    root_resolved = root.resolve()
    while True:
        if cur.is_symlink():
            return True
        try:
            if cur.resolve() == root_resolved:
                return False
        except OSError:
            return True
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def resolve_media_path(settings: Settings, raw_path: str | Path) -> Path:
    """Validate that a copy's path is a regular non-symlink file inside `media_root`."""
    raw = str(raw_path or "").strip()
    if not raw:
        raise SourceUnavailableError("source file path is empty")
    path = Path(raw)
    if not path.is_absolute():
        raise SourceUnavailableError("source file path must be absolute")
    root = settings.media_root.resolve()
    if _has_symlink_relative(root, path):
        raise SourceUnavailableError("symlinked source files are not allowed")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise SourceUnavailableError("source file does not exist") from exc
    if not resolved.is_relative_to(root):
        raise SourceUnavailableError("source file is outside media root")
    if not resolved.is_file():
        raise SourceUnavailableError("source path is not a regular file")
    return resolved


def clip_dir(settings: Settings, clip_id: int) -> Path:
    return settings.clips_dir / str(int(clip_id))


def clip_video_path(settings: Settings, clip_id: int, rev: int) -> Path:
    return clip_dir(settings, clip_id) / f"r{int(rev)}.mp4"


def clip_cover_path(settings: Settings, clip_id: int, rev: int) -> Path:
    return clip_dir(settings, clip_id) / f"r{int(rev)}.jpg"


def clip_srt_path(settings: Settings, clip_id: int, rev: int) -> Path:
    return clip_dir(settings, clip_id) / f"r{int(rev)}.srt"


def ensure_disk_space(settings: Settings, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    status = storage.disk_status(target_dir, settings.min_free_gb)
    if status.low:
        raise ClipError(
            f"Not enough free disk space on {target_dir} ({status.free_gb:.1f} GB free,"
            f" need at least {settings.min_free_gb} GB)"
        )


def sweep_scratch(
    settings: Settings,
    conn: sqlite3.Connection | None = None,
    *,
    max_age_s: int = 86_400,
    now: float | None = None,
) -> int:
    """Remove abandoned clip scratch directories older than `max_age_s`.

    Active clip jobs are skipped, and saved clip exports in `settings.clips_dir` are
    never touched.
    """
    root = settings.clips_scratch_dir
    if not root.is_dir():
        return 0
    active_ids: set[int] = set()
    if conn is not None:
        rows = conn.execute(
            """SELECT id FROM jobs
               WHERE type IN ('clip_render', 'clip_transcribe', 'clip_inspect')
                 AND status IN ('queued', 'running')"""
        ).fetchall()
        active_ids = {int(r["id"]) for r in rows}
    cutoff = (now if now is not None else time.time()) - max_age_s
    removed = 0
    for entry in root.iterdir():
        name = entry.name
        m = re.match(r"^job-(\d+)-", name)
        if m and int(m.group(1)) in active_ids:
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if mtime >= cutoff:
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
        removed += 1
    return removed


# ---- validation & caption helpers ---------------------------------------------


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ClipValidationError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ClipValidationError(f"{name} must be an integer")
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise ClipValidationError(f"{name} must be an integer")


def _require_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ClipValidationError(f"{name} must be a number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ClipValidationError(f"{name} must be a number") from exc
    if not math.isfinite(out):
        raise ClipValidationError(f"{name} must be finite")
    return out


def parse_captions(
    raw: Any,
    *,
    duration_ms: int,
    allow_clamp: bool = False,
) -> list[Caption]:
    """Validate and normalize caption cues (clip-relative integer ms, non-overlapping)."""
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ClipValidationError("captions must be valid JSON") from exc
    if not isinstance(raw, (list, tuple)):
        raise ClipValidationError("captions must be a list")
    if len(raw) > MAX_CAPTION_ROWS:
        raise ClipValidationError(f"too many caption rows (max {MAX_CAPTION_ROWS})")
    out: list[Caption] = []
    for item in raw:
        if isinstance(item, Caption):
            s_ms, e_ms, txt = item.start_ms, item.end_ms, item.text
        elif isinstance(item, dict):
            s_ms = _require_int(item.get("start_ms"), "caption.start_ms")
            e_ms = _require_int(item.get("end_ms"), "caption.end_ms")
            txt = str(item.get("text") or "")
        else:
            raise ClipValidationError("each caption must be an object")
        text = sanitize_text(txt, max_len=MAX_CAPTION_TEXT, multiline=True)
        if not text:
            continue
        if allow_clamp:
            s_ms = max(0, min(s_ms, duration_ms))
            e_ms = max(0, min(e_ms, duration_ms))
            if e_ms <= s_ms:
                continue
        else:
            if s_ms < 0 or e_ms <= s_ms or e_ms > duration_ms:
                raise ClipValidationError(
                    f"caption range [{s_ms}, {e_ms}] outside clip duration {duration_ms} ms"
                )
        out.append(Caption(start_ms=s_ms, end_ms=e_ms, text=text))
    out.sort(key=lambda c: (c.start_ms, c.end_ms))
    for prev, cur in zip(out, out[1:], strict=False):
        if prev.end_ms > cur.start_ms:
            raise ClipValidationError(
                f"overlapping captions: [{prev.start_ms}, {prev.end_ms}] and"
                f" [{cur.start_ms}, {cur.end_ms}]"
            )
    return out


def captions_to_json(captions: Sequence[Caption]) -> str:
    return json.dumps([c.to_dict() for c in captions], ensure_ascii=False)


def shift_captions(
    captions: Sequence[Caption],
    old_start_ms: int,
    new_start_ms: int,
    new_duration_ms: int,
) -> list[Caption]:
    """Re-anchor captions when a clip's [start_ms, end_ms] window moves or resizes."""
    shifted: list[Caption] = []
    for c in captions:
        abs_s = old_start_ms + c.start_ms
        abs_e = old_start_ms + c.end_ms
        rel_s = max(0, abs_s - new_start_ms)
        rel_e = min(new_duration_ms, abs_e - new_start_ms)
        if rel_e - rel_s < 100:
            continue
        shifted.append(Caption(start_ms=rel_s, end_ms=rel_e, text=c.text))
    shifted.sort(key=lambda c: (c.start_ms, c.end_ms))
    # Prevent accidental overlap after rounding/clamping.
    clean: list[Caption] = []
    for c in shifted:
        s = c.start_ms
        if clean and s < clean[-1].end_ms:
            s = clean[-1].end_ms
        if c.end_ms - s >= 100:
            clean.append(Caption(start_ms=s, end_ms=c.end_ms, text=c.text))
    return clean


def validate_clip_params(
    *,
    copy_id: int,
    start_ms: Any,
    end_ms: Any,
    audio_pos: Any = 0,
    aspect: str = "9:16",
    framing: str = "blur",
    crop_x: Any = 0.5,
    fade_ms: Any = DEFAULT_FADE_MS,
    title_overlay: str = "",
    captions: Any = (),
    burn_captions: bool | int = False,
    name: str = "",
    social_sq: str = "",
    social_en: str = "",
    hashtags: str = "",
    source_duration_ms: int | None = None,
    audio_count: int | None = None,
) -> ClipSpec:
    cid = _require_int(copy_id, "copy_id")
    if cid <= 0:
        raise ClipValidationError("copy_id must be positive")
    s_ms = _require_int(start_ms, "start_ms")
    e_ms = _require_int(end_ms, "end_ms")
    if s_ms < 0:
        raise ClipValidationError("start_ms must be >= 0")
    if e_ms <= s_ms:
        raise ClipValidationError("end_ms must be greater than start_ms")
    dur_ms = e_ms - s_ms
    if dur_ms < MIN_DURATION_MS or dur_ms > MAX_DURATION_MS:
        raise ClipValidationError(
            f"clip duration must be between {MIN_DURATION_MS // 1000}s and"
            f" {MAX_DURATION_MS // 1000}s (got {dur_ms / 1000:.1f}s)"
        )
    if source_duration_ms is not None and source_duration_ms > 0:
        if s_ms >= source_duration_ms:
            raise ClipValidationError("start_ms is past the end of the source movie")
        if e_ms > source_duration_ms:
            raise ClipValidationError(
                f"end_ms ({e_ms}) exceeds source movie duration ({source_duration_ms} ms)"
            )
    a_pos = _require_int(audio_pos, "audio_pos")
    if a_pos < 0:
        raise ClipValidationError("audio_pos must be >= 0")
    if audio_count is not None:
        if audio_count == 0:
            raise ClipValidationError("source movie has no audio streams")
        if a_pos >= audio_count:
            raise ClipValidationError(
                f"audio_pos {a_pos} out of range (source has {audio_count} audio stream(s))"
            )
    aspect_clean = str(aspect or "").strip()
    if aspect_clean not in ASPECTS:
        raise ClipValidationError(f"unsupported aspect {aspect_clean!r}")
    framing_clean = str(framing or "").strip()
    if framing_clean not in FRAMINGS:
        raise ClipValidationError(f"unsupported framing {framing_clean!r}")
    cx = _require_float(crop_x, "crop_x")
    if not 0.0 <= cx <= 1.0:
        raise ClipValidationError("crop_x must be between 0 and 1")
    f_ms = _require_int(fade_ms, "fade_ms")
    if not MIN_FADE_MS <= f_ms <= MAX_FADE_MS:
        raise ClipValidationError(f"fade_ms must be between {MIN_FADE_MS} and {MAX_FADE_MS}")
    parsed_captions = parse_captions(captions, duration_ms=dur_ms)
    return ClipSpec(
        copy_id=cid,
        start_ms=s_ms,
        end_ms=e_ms,
        audio_pos=a_pos,
        aspect=aspect_clean,
        framing=framing_clean,
        crop_x=round(cx, 4),
        fade_ms=f_ms,
        title_overlay=sanitize_text(title_overlay, max_len=MAX_TITLE_CHARS, multiline=True),
        captions=tuple(parsed_captions),
        burn_captions=bool(burn_captions),
        name=sanitize_text(name, max_len=MAX_NAME_CHARS),
        social_sq=sanitize_text(social_sq, max_len=MAX_SOCIAL_CHARS, multiline=True),
        social_en=sanitize_text(social_en, max_len=MAX_SOCIAL_CHARS, multiline=True),
        hashtags=sanitize_text(hashtags, max_len=MAX_HASHTAGS_CHARS),
    )


# ---- ffprobe & source inspection ----------------------------------------------


def _parse_ratio(raw: str | None) -> tuple[int, int]:
    if not raw or ":" not in raw:
        return 1, 1
    a, _, b = raw.partition(":")
    try:
        num, den = int(a), int(b)
    except ValueError:
        return 1, 1
    if num <= 0 or den <= 0:
        return 1, 1
    return num, den


def probe_source(path: Path) -> SourceProbe:
    """Run ffprobe on a movie or rendered clip to get exact stream properties."""
    resolved = path.resolve()
    proc = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise ClipError(f"ffprobe failed on {path.name}: {proc.stderr.strip()[:240]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    audio: list[AudioStream] = []
    for s in streams:
        if s.get("codec_type") != "audio":
            continue
        tags = s.get("tags") or {}
        sr_raw = s.get("sample_rate")
        sr = int(sr_raw) if sr_raw and str(sr_raw).isdigit() else None
        ch_raw = s.get("channels")
        ch = int(ch_raw) if isinstance(ch_raw, int) else None
        audio.append(
            AudioStream(
                pos=len(audio),
                index=int(s["index"]),
                codec=(s.get("codec_name") or "").lower() or None,
                language=tags.get("language") or tags.get("LANGUAGE"),
                channels=ch,
                sample_rate=sr,
                title=tags.get("title") or tags.get("TITLE"),
            )
        )
    if video is None:
        raise ClipError(f"{path.name} has no video stream")
    dur_s = float(fmt.get("duration") or video.get("duration") or 0.0)
    sar_num, sar_den = _parse_ratio(video.get("sample_aspect_ratio"))
    return SourceProbe(
        duration_ms=max(0, int(round(dur_s * 1000))),
        width=int(video["width"]) if video.get("width") else None,
        height=int(video["height"]) if video.get("height") else None,
        sar_num=sar_num,
        sar_den=sar_den,
        video_codec=(video.get("codec_name") or "").lower() or None,
        pix_fmt=(video.get("pix_fmt") or "").lower() or None,
        color_range=(video.get("color_range") or "").lower() or None,
        field_order=(video.get("field_order") or "").lower() or None,
        format_name=fmt.get("format_name"),
        audio=tuple(audio),
    )


# ---- font, ASS, and SRT helpers -----------------------------------------------


def resolve_font_path(settings: Settings) -> Path | None:
    candidates: list[Path] = []
    if settings.clip_font_path is not None:
        candidates.append(settings.clip_font_path)
    candidates.extend(
        [
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    fonts_root = Path("/usr/share/fonts")
    if fonts_root.is_dir():
        for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
            found = next(fonts_root.rglob(name), None)
            if found and found.is_file():
                return found
    return None


@cache
def ffmpeg_supports_ass() -> bool:
    try:
        r = subprocess.run(
            [FFMPEG, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError:
        return False
    return bool(re.search(r"\bass\b", r.stdout))


def text_overlays_available(settings: Settings) -> bool:
    return resolve_font_path(settings) is not None and ffmpeg_supports_ass()


def escape_ass_text(text: str) -> str:
    """Escape ASS override characters and normalize line breaks/control chars."""
    cleaned = sanitize_text(text, max_len=MAX_CAPTION_TEXT, multiline=True)
    cleaned = cleaned.replace("\\", r"\\")
    cleaned = cleaned.replace("{", r"\{")
    cleaned = cleaned.replace("}", r"\}")
    cleaned = cleaned.replace("\n", r"\N")
    return cleaned


def format_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs = ms // 10
    total_s, rem_cs = divmod(cs, 100)
    h, rem_s = divmod(total_s, 3600)
    m, s = divmod(rem_s, 60)
    return f"{h}:{m:02d}:{s:02d}.{rem_cs:02d}"


def format_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    total_s, rem_ms = divmod(ms, 1000)
    h, rem_s = divmod(total_s, 3600)
    m, s = divmod(rem_s, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{rem_ms:03d}"


def build_srt(captions: Sequence[Caption]) -> str:
    blocks: list[str] = []
    for idx, cue in enumerate(captions, start=1):
        ts = f"{format_srt_time(cue.start_ms)} --> {format_srt_time(cue.end_ms)}"
        blocks.append(f"{idx}\n{ts}\n{cue.text}\n")
    return "\n".join(blocks)


def safe_margins_for_aspect(aspect: str) -> tuple[int, int, int, int]:
    """Return (left, right, top, bottom) safe margins in output pixels."""
    if aspect == "9:16":
        return (40, 140, 270, 430)
    w, h = ASPECTS[aspect]
    return (int(w * 0.05), int(w * 0.05), int(h * 0.09), int(h * 0.12))


def build_ass(
    aspect: str,
    *,
    duration_ms: int,
    title_overlay: str = "",
    captions: Sequence[Caption] = (),
    burn_captions: bool = False,
    font_name: str = "DejaVu Sans",
) -> str:
    """Build a single UTF-8 ASS script for both title overlay and burned captions."""
    w, h = ASPECTS[aspect]
    margin_l, margin_r, margin_t, margin_b = safe_margins_for_aspect(aspect)
    title_size = max(36, int(min(w, h) * 0.052))
    cap_size = max(34, int(min(w, h) * 0.046))

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour,"
        " BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle,"
        " BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Title,{font_name},{title_size},&H00FFFFFF,&H000000FF,&H00121218,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,4,2,8,{margin_l},{margin_r},{margin_t},1",
        f"Style: Caption,{font_name},{cap_size},&H00FFFFFF,&H000000FF,&H00101014,&HA0000000,"
        f"-1,0,0,0,100,100,0,0,1,4,2,2,{margin_l},{margin_r},{margin_b},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if title_overlay.strip():
        escaped_title = escape_ass_text(title_overlay)
        if escaped_title:
            lines.append(
                f"Dialogue: 1,{format_ass_time(0)},{format_ass_time(duration_ms)},"
                f"Title,,0,0,0,,{escaped_title}"
            )
    if burn_captions and captions:
        for cue in captions:
            escaped = escape_ass_text(cue.text)
            if not escaped:
                continue
            lines.append(
                f"Dialogue: 2,{format_ass_time(cue.start_ms)},{format_ass_time(cue.end_ms)},"
                f"Caption,,0,0,0,,{escaped}"
            )
    return "\n".join(lines) + "\n"


# ---- FFmpeg filtergraph & render command builder ------------------------------


def build_filtergraph(
    spec: ClipSpec,
    probe: SourceProbe,
    *,
    has_ass: bool = False,
) -> str:
    """Build the FFmpeg `-filter_complex` video graph for a clip."""
    w, h = ASPECTS[spec.aspect]
    base_parts: list[str] = ["setpts=PTS-STARTPTS"]
    if probe.is_interlaced:
        base_parts.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if probe.is_full_range:
        base_parts.append("scale=in_range=pc:out_range=tv")
    if probe.has_nonsquare_sar:
        base_parts.append("scale=trunc(iw*sar/2)*2:trunc(ih/2)*2")
    base_parts.append("setsar=1")
    base_chain = f"[0:v:0]{','.join(base_parts)}[base]"

    fit = f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
    fill = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase:force_divisible_by=2,"
        f"pad=max(iw\\,{w}):max(ih\\,{h}):(ow-iw)/2:(oh-ih)/2,setsar=1"
    )

    if spec.framing == "blur":
        frame_chain = (
            f"[base]split=2[bg][fg];"
            f"[bg]{fill},crop={w}:{h},gblur=sigma=28,eq=brightness=-0.16[b];"
            f"[fg]{fit}[f];"
            f"[b][f]overlay=(W-w)/2:(H-h)/2:shortest=1[framed]"
        )
    elif spec.framing == "crop":
        p = max(0.0, min(1.0, float(spec.crop_x)))
        frame_chain = (
            f"[base]{fill},crop={w}:{h}:2*floor((iw-{w})*{p:.4f}/2):2*floor((ih-{h})/4)[framed]"
        )
    elif spec.framing == "cinema":
        inner_h = max(2, (int(h * 0.65) // 2) * 2)
        fit_cinema = (
            f"scale={w}:{inner_h}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"setsar=1"
        )
        frame_chain = f"[base]{fit_cinema},pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x141318[framed]"
    else:
        raise ClipValidationError(f"unsupported framing {spec.framing!r}")

    tail_parts: list[str] = ["fps=30", "setsar=1"]
    if has_ass:
        tail_parts.append("ass=overlay.ass:fontsdir=fonts")
    dur_s = spec.duration_ms / 1000.0
    eff_fade_ms = min(spec.fade_ms, spec.duration_ms // 3)
    if eff_fade_ms > 0:
        fade_s = eff_fade_ms / 1000.0
        out_st = max(0.0, dur_s - fade_s)
        tail_parts.append(f"fade=t=in:st=0:d={fade_s:.3f}")
        tail_parts.append(f"fade=t=out:st={out_st:.3f}:d={fade_s:.3f}")
    tail_parts.append("format=yuv420p")
    tail_chain = f"[framed]{','.join(tail_parts)}[v]"

    return f"{base_chain};{frame_chain};{tail_chain}"


def build_audio_filter(spec: ClipSpec) -> str:
    dur_s = spec.duration_ms / 1000.0
    parts = ["loudnorm=I=-14:TP=-1.5:LRA=11", "aresample=48000"]
    eff_fade_ms = min(spec.fade_ms, spec.duration_ms // 3)
    if eff_fade_ms > 0:
        fade_s = eff_fade_ms / 1000.0
        out_st = max(0.0, dur_s - fade_s)
        parts.append(f"afade=t=in:st=0:d={fade_s:.3f}")
        parts.append(f"afade=t=out:st={out_st:.3f}:d={fade_s:.3f}")
    return ",".join(parts)


def build_ffmpeg_cmd(
    source_path: Path,
    output_path: Path,
    spec: ClipSpec,
    probe: SourceProbe,
    *,
    has_ass: bool = False,
) -> list[str]:
    """Build the shell=False FFmpeg argument list for rendering a shareable MP4 clip."""
    start_s = spec.start_ms / 1000.0
    dur_s = spec.duration_ms / 1000.0
    vgraph = build_filtergraph(spec, probe, has_ass=has_ass)
    afilter = build_audio_filter(spec)
    return [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{dur_s:.3f}",
        "-filter_complex",
        vgraph,
        "-map",
        "[v]",
        "-map",
        f"0:a:{spec.audio_pos}",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-profile:v",
        "high",
        "-level:v",
        "4.0",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-maxrate",
        "12M",
        "-bufsize",
        "24M",
        "-g",
        "60",
        "-bf",
        "2",
        "-x264-params",
        "open-gop=0",
        "-threads",
        "2",
        "-c:a",
        "aac",
        "-profile:a",
        "aac_low",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-af",
        afilter,
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def verify_rendered_mp4(output_path: Path, spec: ClipSpec) -> SourceProbe:
    """Probe a finished clip MP4 and verify social-shareable H.264/AAC/faststart compliance."""
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise ClipError("rendered clip MP4 is missing or empty")
    out_probe = probe_source(output_path)
    want_w, want_h = ASPECTS[spec.aspect]
    errors: list[str] = []
    if out_probe.video_codec != "h264":
        errors.append(f"video codec is {out_probe.video_codec!r}, expected h264")
    if out_probe.pix_fmt != "yuv420p":
        errors.append(f"pix_fmt is {out_probe.pix_fmt!r}, expected yuv420p")
    if (out_probe.width, out_probe.height) != (want_w, want_h):
        errors.append(
            f"dimensions {out_probe.width}x{out_probe.height}, expected {want_w}x{want_h}"
        )
    if out_probe.is_interlaced:
        errors.append(f"output is interlaced ({out_probe.field_order})")
    if len(out_probe.audio) != 1:
        errors.append(f"expected 1 audio stream, got {len(out_probe.audio)}")
    else:
        a = out_probe.audio[0]
        if a.codec != "aac":
            errors.append(f"audio codec is {a.codec!r}, expected aac")
        if a.sample_rate != 48_000:
            errors.append(f"audio sample rate is {a.sample_rate}, expected 48000")
    tol_ms = max(1_500, int(spec.duration_ms * 0.15))
    if abs(out_probe.duration_ms - spec.duration_ms) > tol_ms:
        errors.append(
            f"duration {out_probe.duration_ms}ms differs from requested {spec.duration_ms}ms"
        )
    if not publish.check_mp4_faststart(output_path):
        errors.append("MP4 is not faststart (moov atom not before mdat)")
    if errors:
        raise ClipError("rendered clip failed verification: " + "; ".join(errors))
    return out_probe


def extract_cover(mp4_path: Path, cover_path: Path, duration_ms: int) -> Path:
    """Extract a JPEG cover thumbnail at ~40% into the finished clip."""
    at_s = max(0.0, (duration_ms / 1000.0) * 0.4)
    tmp = cover_path.with_suffix(".part.jpg")
    for seek in (at_s, 0.0):
        r = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{seek:.3f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(tmp),
            ],
            capture_output=True,
            timeout=30,
        )
        if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, cover_path)
            return cover_path
    tmp.unlink(missing_ok=True)
    raise ClipError("could not extract cover thumbnail from rendered clip")


def _run_ffmpeg_interruptible(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check_quiet: Callable[[], None] | None = None,
    timeout_s: int = 600,
) -> None:
    """Run FFmpeg while periodically checking quiet hours, reaping cleanly on defer."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            if check_quiet is not None:
                check_quiet()
            rc = proc.poll()
            if rc is not None:
                break
            if time.monotonic() > deadline:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise ClipError("ffmpeg timed out while rendering clip")
            time.sleep(0.2)
        stderr = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise ClipError(f"ffmpeg failed (exit {proc.returncode}): {stderr.strip()[:400]}")
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        raise
    finally:
        if proc.stderr is not None:
            proc.stderr.close()


def render_clip_file(
    settings: Settings,
    source_path: Path,
    spec: ClipSpec,
    dest_mp4: Path,
    dest_cover: Path,
    dest_srt: Path | None = None,
    *,
    work_dir: Path,
    check_quiet: Callable[[], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[SourceProbe, int]:
    """Render `spec` from `source_path` into `dest_mp4` + `dest_cover` (+ optional `.srt`)."""
    if progress_cb:
        progress_cb({"stage": "probing"})
    src_probe = probe_source(source_path)
    validate_clip_params(
        copy_id=spec.copy_id,
        start_ms=spec.start_ms,
        end_ms=spec.end_ms,
        audio_pos=spec.audio_pos,
        aspect=spec.aspect,
        framing=spec.framing,
        crop_x=spec.crop_x,
        fade_ms=spec.fade_ms,
        title_overlay=spec.title_overlay,
        captions=list(spec.captions),
        burn_captions=spec.burn_captions,
        name=spec.name,
        source_duration_ms=src_probe.duration_ms,
        audio_count=len(src_probe.audio),
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)

    needs_ass = bool(spec.title_overlay.strip()) or (spec.burn_captions and len(spec.captions) > 0)
    has_ass = False
    if needs_ass:
        font = resolve_font_path(settings)
        if font is not None and ffmpeg_supports_ass():
            fonts_dir = work_dir / "fonts"
            fonts_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(font, fonts_dir / font.name)
            ass_text = build_ass(
                spec.aspect,
                duration_ms=spec.duration_ms,
                title_overlay=spec.title_overlay,
                captions=spec.captions,
                burn_captions=spec.burn_captions,
            )
            (work_dir / "overlay.ass").write_text(ass_text, encoding="utf-8")
            has_ass = True
        else:
            log.warning(
                "clips: font or libass unavailable, rendering clip without burned text overlay"
            )

    part_mp4 = dest_mp4.parent / f".{dest_mp4.stem}.{secrets.token_hex(4)}.part.mp4"
    cmd = build_ffmpeg_cmd(source_path, part_mp4, spec, src_probe, has_ass=has_ass)
    if progress_cb:
        progress_cb({"stage": "encoding"})
    try:
        _run_ffmpeg_interruptible(cmd, cwd=work_dir, check_quiet=check_quiet)
        if progress_cb:
            progress_cb({"stage": "verifying"})
        out_probe = verify_rendered_mp4(part_mp4, spec)
        part_cover = dest_cover.parent / f".{dest_cover.stem}.{secrets.token_hex(4)}.part.jpg"
        extract_cover(part_mp4, part_cover, out_probe.duration_ms)
        os.replace(part_mp4, dest_mp4)
        os.replace(part_cover, dest_cover)
        if dest_srt is not None and spec.captions:
            part_srt = dest_srt.parent / f".{dest_srt.stem}.{secrets.token_hex(4)}.part.srt"
            part_srt.write_text(build_srt(spec.captions), encoding="utf-8")
            os.replace(part_srt, dest_srt)
        return out_probe, dest_mp4.stat().st_size
    except BaseException:
        part_mp4.unlink(missing_ok=True)
        raise


# ---- Whisper transcription ----------------------------------------------------


def _get_whisper_model(settings: Settings):
    key = (settings.whisper_model, str(settings.models_dir))
    with _WHISPER_LOCK:
        model = _WHISPER_MODELS.get(key)
        if model is None:
            from faster_whisper import WhisperModel

            settings.models_dir.mkdir(parents=True, exist_ok=True)
            model = WhisperModel(
                settings.whisper_model,
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                download_root=str(settings.models_dir),
            )
            _WHISPER_MODELS[key] = model
        return model


def group_whisper_words(
    segments: Sequence[Any],
    duration_ms: int,
    *,
    pause_ms: int = 450,
    max_chars: int = 32,
    max_cue_ms: int = 3_500,
) -> list[Caption]:
    """Group Whisper word-level (or segment-level) timestamps into readable caption cues."""
    words: list[tuple[int, int, str]] = []
    for seg in segments:
        seg_words = getattr(seg, "words", None)
        if seg_words:
            for w in seg_words:
                txt = sanitize_text(getattr(w, "word", ""), max_len=80)
                if not txt:
                    continue
                s = max(0, min(duration_ms, int(round(float(w.start) * 1000))))
                e = max(s + 40, min(duration_ms, int(round(float(w.end) * 1000))))
                words.append((s, e, txt))
        else:
            txt = sanitize_text(getattr(seg, "text", ""), max_len=MAX_CAPTION_TEXT)
            if not txt:
                continue
            s = max(0, min(duration_ms, int(round(float(seg.start) * 1000))))
            e = max(s + 100, min(duration_ms, int(round(float(seg.end) * 1000))))
            words.append((s, e, txt))

    cues: list[Caption] = []
    cur_words: list[str] = []
    cur_start = 0
    cur_end = 0

    def flush() -> None:
        nonlocal cur_words, cur_start, cur_end
        if not cur_words:
            return
        text = " ".join(cur_words).strip()
        if text:
            s = max(0, min(cur_start, duration_ms))
            e = max(s + 100, min(cur_end, duration_ms))
            if cues and s < cues[-1].end_ms:
                s = cues[-1].end_ms
            if e > s:
                cues.append(Caption(start_ms=s, end_ms=e, text=text[:MAX_CAPTION_TEXT]))
        cur_words = []

    for s, e, txt in words:
        if not cur_words:
            cur_words = [txt]
            cur_start = s
            cur_end = e
        else:
            joined = " ".join([*cur_words, txt])
            gap = s - cur_end
            span = e - cur_start
            ends_sentence = bool(cur_words[-1] and cur_words[-1][-1] in ".!?;")
            if ends_sentence or gap >= pause_ms or len(joined) > max_chars or span > max_cue_ms:
                flush()
                cur_words = [txt]
                cur_start = s
                cur_end = e
            else:
                cur_words.append(txt)
                cur_end = max(cur_end, e)
    flush()
    return cues


def _read_wav_float32(wav_path: Path):
    """Read a 16-bit PCM mono WAV file directly into float32 samples in [-1, 1].

    Avoids faster-whisper's internal PyAV `av.open(..., metadata_errors=...)` helper,
    which breaks on PyAV >= 19 where `metadata_errors` was removed.
    """
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_window(
    settings: Settings,
    source_path: Path,
    start_ms: int,
    end_ms: int,
    *,
    audio_pos: int = 0,
    work_dir: Path,
    language: str = "sq",
    check_quiet: Callable[[], None] | None = None,
) -> list[Caption]:
    """Extract a clip audio window to 16kHz mono PCM WAV and run Whisper transcription."""
    dur_ms = end_ms - start_ms
    if dur_ms < MIN_DURATION_MS or dur_ms > MAX_DURATION_MS:
        raise ClipValidationError("transcription window must be between 1s and 120s")
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / "audio.wav"
    cmd = [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_ms / 1000.0:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{dur_ms / 1000.0:.3f}",
        "-map",
        f"0:a:{audio_pos}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    _run_ffmpeg_interruptible(cmd, cwd=work_dir, check_quiet=check_quiet, timeout_s=120)
    if check_quiet is not None:
        check_quiet()
    audio = _read_wav_float32(wav_path)
    if len(audio) == 0:
        return []
    model = _get_whisper_model(settings)
    with _WHISPER_RUN_LOCK:
        seg_iter, _info = model.transcribe(
            audio,
            language=language,
            vad_filter=True,
            condition_on_previous_text=False,
            word_timestamps=True,
        )
        segments = list(seg_iter)
    return group_whisper_words(segments, dur_ms)


# ---- popularity, catalog eligibility & metadata -------------------------------


def _ratings_candidates(settings: Settings) -> list[Path]:
    out: list[Path] = []
    if settings.clip_ratings_path is not None:
        out.append(settings.clip_ratings_path)
    if settings.publish_out_dir is not None:
        out.append(settings.publish_out_dir / "ratings.json")
    out.append(settings.db_path.parent / "publish-out" / "ratings.json")
    return out


def load_ratings_snapshot(settings: Settings) -> RatingsSnapshot:
    """Load and cache the optional TMDB ratings.json snapshot by mtime."""
    for cand in _ratings_candidates(settings):
        if not cand.is_file():
            continue
        try:
            st = cand.stat()
        except OSError:
            continue
        with _RATINGS_LOCK:
            cached = _RATINGS_CACHE.get(cand)
            if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return cached[2]
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get("ratings"), dict):
            continue
        parsed: dict[int, tuple[float, int]] = {}
        for k, v in raw["ratings"].items():
            if not str(k).isdigit() or not isinstance(v, list) or len(v) < 2:
                continue
            try:
                avg = float(v[0])
                votes = int(v[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(avg) and votes >= 0:
                parsed[int(k)] = (round(avg, 1), votes)
        updated = raw.get("updatedAt")
        snap = RatingsSnapshot(
            ratings=parsed,
            updated_at=int(updated) if isinstance(updated, int | float) and updated > 0 else None,
            path=cand,
        )
        with _RATINGS_LOCK:
            _RATINGS_CACHE[cand] = (st.st_mtime_ns, st.st_size, snap)
        return snap
    return RatingsSnapshot(ratings={}, updated_at=None, path=None)


def _tmdb_popular_map(tmdb: Any | None) -> dict[int, tuple[int, float]]:
    """Return {tmdb_id: (rank, popularity)} from up to 5 pages of TMDB popular movies."""
    if tmdb is None or not hasattr(tmdb, "popular_movies"):
        return {}
    key = id(tmdb)
    now = time.monotonic()
    with _TMDB_POPULAR_LOCK:
        cached = _TMDB_POPULAR_CACHE.get(key)
        if cached and now - cached[0] < _TMDB_POPULAR_TTL_S:
            return cached[1]
    ranks: dict[int, tuple[int, float]] = {}
    rank = 1
    for page in range(1, 6):
        try:
            items = tmdb.popular_movies(page=page)
        except Exception:  # noqa: BLE001
            break
        if not items:
            break
        for m in items:
            tid = getattr(m, "tmdb_id", None)
            if isinstance(tid, int) and tid not in ranks:
                ranks[tid] = (rank, float(getattr(m, "popularity", 0.0) or 0.0))
                rank += 1
    with _TMDB_POPULAR_LOCK:
        _TMDB_POPULAR_CACHE[key] = (now, ranks)
    return ranks


def _published_urls_by_title(conn: sqlite3.Connection, settings: Settings) -> dict[int, str]:
    rows = conn.execute(
        """SELECT DISTINCT t.id, t.title_sq, t.title_en, t.original_title, t.year
           FROM published_copies pc
           JOIN copies c ON c.id = pc.copy_id
           JOIN titles t ON t.id = c.title_id
           WHERE t.kind = 'movie'
           ORDER BY t.id"""
    ).fetchall()
    site_base = settings.publish_site_url.rstrip("/")
    used: set[str] = set()
    urls: dict[int, str] = {}
    for r in rows:
        tid = int(r["id"])
        slug = publish.make_slug(
            r["title_sq"] or r["title_en"] or r["original_title"],
            r["year"],
            tid,
        )
        if slug in used:
            slug = f"{slug}-{tid}"
        used.add(slug)
        urls[tid] = f"{site_base}/movie/{slug}/"
    return urls


def _dub_metadata_by_title(conn: sqlite3.Connection, title_ids: Sequence[int]) -> dict[int, dict]:
    if not title_ids:
        return {}
    placeholders = ",".join("?" * len(title_ids))
    dubs = conn.execute(
        f"""SELECT rt.title_id, rd.id AS dub_id, rd.name AS dub_name, rd.studio
            FROM ref_titles rt
            JOIN ref_dubs rd ON rd.ref_title_id = rt.id
            WHERE rt.title_id IN ({placeholders})
            ORDER BY rd.position, rd.id""",
        tuple(title_ids),
    ).fetchall()
    dub_ids = [int(d["dub_id"]) for d in dubs]
    cast_by_dub: dict[int, list[dict[str, str]]] = {}
    if dub_ids:
        cph = ",".join("?" * len(dub_ids))
        credits = conn.execute(
            f"""SELECT rc.dub_id, COALESCE(rp.name, rc.name) AS actor, rc.role
                FROM ref_credits rc
                LEFT JOIN ref_people rp ON rp.id = rc.person_id
                WHERE rc.dub_id IN ({cph}) AND rc.kind = 'cast'
                ORDER BY rc.position, rc.id""",
            tuple(dub_ids),
        ).fetchall()
        for cr in credits:
            lst = cast_by_dub.setdefault(int(cr["dub_id"]), [])
            if len(lst) < 8:
                lst.append({"actor": cr["actor"], "role": cr["role"] or ""})
    by_title: dict[int, dict[str, Any]] = {}
    for d in dubs:
        tid = int(d["title_id"])
        entry = by_title.setdefault(tid, {"studios": [], "cast": []})
        if d["studio"] and d["studio"] not in entry["studios"]:
            entry["studios"].append(d["studio"])
        if not entry["cast"]:
            entry["cast"] = cast_by_dub.get(int(d["dub_id"]), [])
    return by_title


def eligible_copy_row(
    conn: sqlite3.Connection, settings: Settings, copy_id: int
) -> tuple[sqlite3.Row, Path]:
    """Fetch an eligible movie copy row and its verified regular path under `media_root`."""
    row = conn.execute(
        """SELECT c.*, t.tmdb_id, t.title_sq, t.title_en, t.original_title,
                  t.year, t.poster_url
           FROM copies c
           JOIN titles t ON t.id = c.title_id
           WHERE c.id = ? AND t.kind = 'movie' AND c.health <> 'bad' AND c.needs_trim = 0""",
        (copy_id,),
    ).fetchone()
    if row is None:
        raise SourceUnavailableError(f"movie copy {copy_id} is not available for clipping")
    path = resolve_media_path(settings, row["path"])
    return row, path


def display_title_for_row(row: sqlite3.Row | dict[str, Any]) -> str:
    base = row["title_sq"] or row["title_en"] or row["original_title"] or f"Movie #{row['id']}"
    year = row["year"]
    return f"{base} ({year})" if year else str(base)


def list_eligible_movies(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    query: str | None = None,
    sort: str = "popular",
    limit: int = 24,
    tmdb: Any | None = None,
) -> dict[str, Any]:
    """Search and rank eligible owned movies for Clip Studio and the AI assistant."""
    limit = max(1, min(int(limit), 100))
    sort_mode = sort if sort in ("relevance", "popular", "votes") else "popular"
    rows = conn.execute(
        """SELECT c.id AS copy_id, c.title_id, c.path, c.dub_label, c.duration_s,
                  c.width, c.height, c.health, c.size_bytes,
                  t.tmdb_id, t.title_sq, t.title_en, t.original_title, t.year, t.poster_url
           FROM copies c
           JOIN titles t ON t.id = c.title_id
           WHERE t.kind = 'movie' AND c.health <> 'bad' AND c.needs_trim = 0
           ORDER BY COALESCE(t.title_sq, t.title_en, t.original_title), c.id"""
    ).fetchall()

    valid_rows: list[sqlite3.Row] = []
    for r in rows:
        try:
            resolve_media_path(settings, r["path"])
        except SourceUnavailableError:
            continue
        valid_rows.append(r)

    title_ids = list({int(r["title_id"]) for r in valid_rows})
    pub_urls = _published_urls_by_title(conn, settings)
    dub_meta = _dub_metadata_by_title(conn, title_ids)

    aliases_by_title: dict[int, list[str]] = {}
    if title_ids:
        ph = ",".join("?" * len(title_ids))
        for ar in conn.execute(
            f"SELECT title_id, alias_norm FROM aliases WHERE title_id IN ({ph})",
            tuple(title_ids),
        ):
            aliases_by_title.setdefault(int(ar["title_id"]), []).append(ar["alias_norm"])

    snap = load_ratings_snapshot(settings)
    tmdb_pop: dict[int, tuple[int, float]] = {}
    popularity_signal = "unavailable"
    has_snap_match = any(
        r["tmdb_id"] in snap.ratings and snap.ratings[r["tmdb_id"]][1] >= 10 for r in valid_rows
    )
    if has_snap_match:
        popularity_signal = "ratings_snapshot"
    elif sort_mode in ("popular", "votes"):
        tmdb_pop = _tmdb_popular_map(tmdb)
        if any(r["tmdb_id"] in tmdb_pop for r in valid_rows):
            popularity_signal = "tmdb_popular"

    q_fold = fold((query or "").strip())
    items: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for r in valid_rows:
        tid = int(r["title_id"])
        tmdb_id = r["tmdb_id"]
        meta = dub_meta.get(tid, {})
        studios = meta.get("studios") or []
        names = [
            r["title_sq"] or "",
            r["title_en"] or "",
            r["original_title"] or "",
            r["dub_label"] or "",
            str(r["year"] or ""),
            *studios,
            *aliases_by_title.get(tid, []),
        ]
        folded_hay = fold(" \n ".join(n for n in names if n))
        rel_score = 0
        if q_fold:
            if q_fold not in folded_hay:
                continue
            primary = fold(r["title_sq"] or r["title_en"] or r["original_title"] or "")
            if primary == q_fold:
                rel_score = 3
            elif primary.startswith(q_fold):
                rel_score = 2
            else:
                rel_score = 1

        rating = snap.ratings.get(tmdb_id) if tmdb_id else None
        vote_avg = rating[0] if rating else None
        vote_cnt = rating[1] if rating else None
        pop_entry = tmdb_pop.get(tmdb_id) if tmdb_id else None
        pop_rank = pop_entry[0] if pop_entry else 999_999
        pop_val = pop_entry[1] if pop_entry else 0.0

        has_votes = 1 if (vote_cnt is not None and vote_cnt >= 10) else 0
        dur_s = float(r["duration_s"] or 0.0)
        item = {
            "copy_id": int(r["copy_id"]),
            "title_id": tid,
            "tmdb_id": tmdb_id,
            "title_sq": r["title_sq"] or "",
            "title_en": r["title_en"] or "",
            "original_title": r["original_title"] or "",
            "display_title": display_title_for_row(r),
            "year": r["year"],
            "dub_label": r["dub_label"] or "",
            "duration_s": round(dur_s, 1),
            "duration_ms": int(round(dur_s * 1000)),
            "width": r["width"],
            "height": r["height"],
            "vote_average": vote_avg,
            "vote_count": vote_cnt,
            "tmdb_popularity": round(pop_val, 1) if pop_val else None,
            "published_url": pub_urls.get(tid),
            "studio": ", ".join(studios),
            "cast": meta.get("cast") or [],
            "poster_url": r["poster_url"],
        }

        if sort_mode == "relevance" and q_fold:
            sort_key = (
                -rel_score,
                -has_votes,
                -(vote_cnt or 0),
                -(vote_avg or 0.0),
                pop_rank,
                item["display_title"].lower(),
            )
        elif popularity_signal == "ratings_snapshot":
            sort_key = (
                -has_votes,
                -(vote_cnt or 0),
                -(vote_avg or 0.0),
                item["display_title"].lower(),
            )
        elif popularity_signal == "tmdb_popular":
            sort_key = (
                pop_rank,
                -pop_val,
                item["display_title"].lower(),
            )
        else:
            sort_key = (
                -(r["year"] or 0),
                item["display_title"].lower(),
            )
        items.append((sort_key, item))

    items.sort(key=lambda pair: pair[0])
    total = len(items)
    return {
        "movies": [it for _, it in items[:limit]],
        "total": total,
        "popularity_signal": popularity_signal,
        "ratings_updated_at": snap.updated_at,
        "popularity_note": (
            "Ranked by TMDB vote count and rating from the local ratings snapshot."
            if popularity_signal == "ratings_snapshot"
            else (
                "Ranked by TMDB popular movies list."
                if popularity_signal == "tmdb_popular"
                else "Popularity ratings data is unavailable; showing available library movies."
            )
        ),
    }


def get_movie_details(
    conn: sqlite3.Connection,
    settings: Settings,
    copy_id: int,
    *,
    probe_file: bool = True,
) -> dict[str, Any]:
    """Return full details for one eligible movie copy, including probed audio streams."""
    row, path = eligible_copy_row(conn, settings, copy_id)
    tid = int(row["title_id"])
    st = path.stat()
    snap = load_ratings_snapshot(settings)
    rating = snap.ratings.get(row["tmdb_id"]) if row["tmdb_id"] else None
    pub_urls = _published_urls_by_title(conn, settings)
    dub_meta = _dub_metadata_by_title(conn, [tid]).get(tid, {})

    audio_list: list[dict[str, Any]] = []
    duration_ms = int(round(float(row["duration_s"] or 0.0) * 1000))
    width = row["width"]
    height = row["height"]
    if probe_file:
        p = probe_source(path)
        duration_ms = p.duration_ms or duration_ms
        width = p.width or width
        height = p.height or height
        audio_list = [a.to_dict() for a in p.audio]

    return {
        "copy_id": int(row["id"]),
        "title_id": tid,
        "tmdb_id": row["tmdb_id"],
        "title_sq": row["title_sq"] or "",
        "title_en": row["title_en"] or "",
        "original_title": row["original_title"] or "",
        "display_title": display_title_for_row(row),
        "year": row["year"],
        "dub_label": row["dub_label"] or "",
        "duration_ms": duration_ms,
        "duration_s": round(duration_ms / 1000.0, 1),
        "width": width,
        "height": height,
        "size_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "audio_streams": audio_list,
        "vote_average": rating[0] if rating else None,
        "vote_count": rating[1] if rating else None,
        "published_url": pub_urls.get(tid),
        "studio": ", ".join(dub_meta.get("studios") or []),
        "cast": dub_meta.get("cast") or [],
        "poster_url": row["poster_url"],
    }


# ---- scene inspection & boundary snapping -------------------------------------


def _build_contact_sheet(
    frame_paths: Sequence[Path],
    out_path: Path,
    *,
    cols: int = 3,
) -> Path | None:
    if not frame_paths:
        return None
    rows = max(1, math.ceil(len(frame_paths) / cols))
    work = out_path.parent
    list_dir = work / f"seq-{secrets.token_hex(4)}"
    list_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, fp in enumerate(frame_paths):
            shutil.copy2(fp, list_dir / f"f{i:03d}.jpg")
        r = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "1",
                "-i",
                str(list_dir / "f%03d.jpg"),
                "-vf",
                f"scale=320:-2,tile={cols}x{rows}:padding=4:margin=4:color=0x141318",
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_path),
            ],
            capture_output=True,
            timeout=30,
        )
        if r.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return out_path
        return None
    finally:
        shutil.rmtree(list_dir, ignore_errors=True)


def snap_boundaries(
    source_path: Path,
    start_ms: int,
    end_ms: int,
    *,
    duration_ms: int,
    audio_pos: int = 0,
    window_ms: int = 3_000,
    snap_radius_ms: int = 1_500,
) -> dict[str, Any]:
    """Detect silence midpoints and scene cuts near start_ms & end_ms and propose snapped times."""
    start_ms = max(0, min(int(start_ms), duration_ms))
    end_ms = max(start_ms, min(int(end_ms), duration_ms))
    silences: list[dict[str, int]] = []
    cuts: list[int] = []

    def scan_around(center_ms: int) -> None:
        win_s = max(0, center_ms - window_ms)
        win_e = min(duration_ms, center_ms + window_ms)
        span_ms = win_e - win_s
        if span_ms < 400:
            return
        # Audio silence detection
        r_aud = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-hide_banner",
                "-ss",
                f"{win_s / 1000.0:.3f}",
                "-i",
                str(source_path),
                "-t",
                f"{span_ms / 1000.0:.3f}",
                "-map",
                f"0:a:{audio_pos}",
                "-vn",
                "-af",
                "silencedetect=noise=-35dB:d=0.25",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        for end_s, dur_s in _SILENCE_END_RE.findall(r_aud.stderr):
            e_rel = float(end_s)
            d_rel = float(dur_s)
            s_rel = max(0.0, e_rel - d_rel)
            abs_s = win_s + int(round(s_rel * 1000))
            abs_e = win_s + int(round(e_rel * 1000))
            mid = (abs_s + abs_e) // 2
            silences.append({"start_ms": abs_s, "end_ms": abs_e, "midpoint_ms": mid})

        # Video scene change detection
        r_vid = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-hide_banner",
                "-ss",
                f"{win_s / 1000.0:.3f}",
                "-i",
                str(source_path),
                "-t",
                f"{span_ms / 1000.0:.3f}",
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                "scdet=threshold=10,metadata=print:key=lavfi.scd.time",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        for t_str in _SCDET_TIME_RE.findall(r_vid.stderr):
            abs_t = win_s + int(round(float(t_str) * 1000))
            cuts.append(abs_t)

    scan_around(start_ms)
    scan_around(end_ms)

    def pick_best(target_ms: int) -> tuple[int, str]:
        candidates: list[tuple[int, int, str]] = []
        for c in cuts:
            dist = abs(c - target_ms)
            if dist <= snap_radius_ms:
                candidates.append((dist, 0, f"scene cut at {format_ms(c)}"))
        for s in silences:
            mid = s["midpoint_ms"]
            dist = abs(mid - target_ms)
            if dist <= snap_radius_ms:
                candidates.append((dist, 1, f"silence midpoint at {format_ms(mid)}"))
        if not candidates:
            return target_ms, "unchanged (no nearby cut or silence)"
        candidates.sort(key=lambda x: (x[0], x[1]))
        best_dist, kind, reason = candidates[0]
        if kind == 0:
            best_t = min(cuts, key=lambda c: abs(c - target_ms))
        else:
            best_t = min((s["midpoint_ms"] for s in silences), key=lambda m: abs(m - target_ms))
        return best_t, f"snapped {best_dist}ms to {reason}"

    prop_start, start_reason = pick_best(start_ms)
    prop_end, end_reason = pick_best(end_ms)
    if not (MIN_DURATION_MS <= prop_end - prop_start <= MAX_DURATION_MS):
        prop_start, start_reason = start_ms, "kept original (snapped span outside 1s-120s)"
        prop_end, end_reason = end_ms, "kept original (snapped span outside 1s-120s)"

    return {
        "original_start_ms": start_ms,
        "original_end_ms": end_ms,
        "proposed_start_ms": prop_start,
        "proposed_end_ms": prop_end,
        "start_reason": start_reason,
        "end_reason": end_reason,
        "events": {
            "silences": silences,
            "scene_cuts": sorted(set(cuts)),
        },
    }


def inspect_scene(
    conn: sqlite3.Connection,
    settings: Settings,
    copy_id: int,
    start_ms: int,
    end_ms: int,
    mode: str = "frames",
    *,
    samples: int = 6,
    audio_pos: int = 0,
) -> dict[str, Any]:
    """Inspect a scene interval by sampled frames, targeted dialogue, or cut boundaries."""
    if mode not in ("frames", "dialogue", "boundaries"):
        raise ClipValidationError(f"unsupported inspect mode: {mode!r}")
    row, path = eligible_copy_row(conn, settings, copy_id)
    p = probe_source(path)
    dur_ms = p.duration_ms
    if dur_ms <= 0:
        raise ClipError("could not determine movie duration")
    s_ms = max(0, min(int(start_ms), dur_ms - 1_000))
    e_ms = max(s_ms + 1_000, min(int(end_ms), dur_ms))

    if mode == "frames":
        n = max(3, min(int(samples), 12))
        st = path.stat()
        cache_dir = settings.frames_dir / f"{copy_id}-{st.st_size}-{st.st_mtime_ns}"
        if n == 1:
            times = [s_ms]
        else:
            step = (e_ms - s_ms) / (n - 1)
            times = [int(round(s_ms + i * step)) for i in range(n)]
        extracted: list[Path] = []
        frames_meta: list[dict[str, Any]] = []
        for t_ms in times:
            fp = trim.frame(path, t_ms / 1000.0, cache_dir)
            if fp is not None:
                extracted.append(fp)
            frames_meta.append(
                {
                    "at_ms": t_ms,
                    "label": format_ms(t_ms),
                    "frame_url": f"/copies/{copy_id}/frame?t={t_ms / 1000.0:.1f}",
                }
            )
        work = settings.clips_scratch_dir / f"inspect-{copy_id}-{secrets.token_hex(4)}"
        work.mkdir(parents=True, exist_ok=True)
        sheet_b64 = ""
        try:
            sheet_path = _build_contact_sheet(extracted, work / "sheet.jpg", cols=3)
            if sheet_path is not None:
                sheet_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
            elif extracted:
                sheet_b64 = base64.b64encode(extracted[0].read_bytes()).decode("ascii")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return {
            "mode": "frames",
            "copy_id": copy_id,
            "movie": display_title_for_row(row),
            "start_ms": s_ms,
            "end_ms": e_ms,
            "duration_ms": dur_ms,
            "frames": frames_meta,
            "contact_sheet_b64": sheet_b64,
        }

    if mode == "dialogue":
        if e_ms - s_ms > MAX_DURATION_MS:
            e_ms = s_ms + MAX_DURATION_MS
        work = settings.clips_scratch_dir / f"dialogue-{copy_id}-{secrets.token_hex(4)}"
        try:
            cues = transcribe_window(
                settings,
                path,
                s_ms,
                e_ms,
                audio_pos=min(audio_pos, max(0, len(p.audio) - 1)),
                work_dir=work,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return {
            "mode": "dialogue",
            "copy_id": copy_id,
            "movie": display_title_for_row(row),
            "start_ms": s_ms,
            "end_ms": e_ms,
            "cues": [
                {
                    "start_ms": c.start_ms,
                    "end_ms": c.end_ms,
                    "abs_start_ms": s_ms + c.start_ms,
                    "abs_end_ms": s_ms + c.end_ms,
                    "text": c.text,
                }
                for c in cues
            ],
        }

    snap = snap_boundaries(
        path,
        s_ms,
        e_ms,
        duration_ms=dur_ms,
        audio_pos=min(audio_pos, max(0, len(p.audio) - 1)),
    )
    return {
        "mode": "boundaries",
        "copy_id": copy_id,
        "movie": display_title_for_row(row),
        **snap,
    }


# ---- clip CRUD, lifecycle, and atomic job queuing -----------------------------


def source_available(conn: sqlite3.Connection, settings: Settings, clip_row: sqlite3.Row) -> bool:
    """Return True if the clip's source copy still exists unchanged on disk."""
    cid = clip_row["copy_id"]
    if cid is None:
        return False
    c = conn.execute(
        """SELECT c.path, c.health, c.needs_trim FROM copies c
           JOIN titles t ON t.id = c.title_id
           WHERE c.id = ? AND t.kind = 'movie'""",
        (cid,),
    ).fetchone()
    if c is None or c["health"] == "bad" or c["needs_trim"] != 0:
        return False
    try:
        path = resolve_media_path(settings, c["path"])
        st = path.stat()
    except (SourceUnavailableError, OSError):
        return False
    return st.st_size == int(clip_row["source_size"]) and st.st_mtime_ns == int(
        clip_row["source_mtime_ns"]
    )


def _job_row(conn: sqlite3.Connection, job_id: int | None) -> sqlite3.Row | None:
    if not job_id:
        return None
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def clip_state(conn: sqlite3.Connection, settings: Settings, row: sqlite3.Row) -> dict[str, Any]:
    """Build a JSON- and template-friendly status dict for a clip row."""
    rjob = _job_row(conn, row["render_job_id"])
    sjob = _job_row(conn, row["speech_job_id"])
    rendered_rev = row["rendered_rev"]
    revision = int(row["revision"])
    video_exists = (
        rendered_rev is not None and clip_video_path(settings, row["id"], rendered_rev).is_file()
    )
    cover_exists = (
        rendered_rev is not None and clip_cover_path(settings, row["id"], rendered_rev).is_file()
    )
    stale = bool(video_exists and rendered_rev != revision)

    status = "draft"
    error_text = ""
    progress: dict[str, Any] = {}
    if sjob and sjob["status"] in ("queued", "running"):
        status = "transcribing" if sjob["status"] == "running" else "queued"
        if sjob["progress"]:
            try:
                progress = json.loads(sjob["progress"])
            except ValueError:
                pass
    elif rjob and rjob["status"] in ("queued", "running"):
        status = "rendering" if rjob["status"] == "running" else "queued"
        if rjob["progress"]:
            try:
                progress = json.loads(rjob["progress"])
            except ValueError:
                pass
    elif rjob and rjob["status"] == "failed" and (rendered_rev is None or stale):
        status = "failed"
        error_text = str(rjob["last_error"] or "")[:240]
    elif sjob and sjob["status"] == "failed" and not video_exists:
        status = "failed"
        error_text = str(sjob["last_error"] or "")[:240]
    elif video_exists:
        status = "stale" if stale else "ready"

    caps = []
    try:
        caps = json.loads(row["captions"] or "[]")
    except ValueError:
        caps = []

    return {
        "id": int(row["id"]),
        "copy_id": row["copy_id"],
        "session_id": row["session_id"],
        "source_title": row["source_title"],
        "source_available": source_available(conn, settings, row),
        "name": row["name"],
        "start_ms": int(row["start_ms"]),
        "end_ms": int(row["end_ms"]),
        "duration_ms": int(row["end_ms"]) - int(row["start_ms"]),
        "start_clock": format_ms(int(row["start_ms"])),
        "end_clock": format_ms(int(row["end_ms"])),
        "audio_pos": int(row["audio_pos"]),
        "aspect": row["aspect"],
        "framing": row["framing"],
        "crop_x": float(row["crop_x"]),
        "fade_ms": int(row["fade_ms"]),
        "title_overlay": row["title_overlay"],
        "captions": caps,
        "burn_captions": bool(row["burn_captions"]),
        "social_sq": row["social_sq"],
        "social_en": row["social_en"],
        "hashtags": row["hashtags"],
        "revision": revision,
        "rendered_rev": rendered_rev,
        "output_size": row["output_size"],
        "status": status,
        "stale": stale,
        "has_video": video_exists,
        "has_cover": cover_exists,
        "video_url": f"/clips/{row['id']}/video?r={rendered_rev}" if video_exists else None,
        "download_url": f"/clips/{row['id']}/download?r={rendered_rev}" if video_exists else None,
        "cover_url": f"/clips/{row['id']}/cover?r={rendered_rev}" if cover_exists else None,
        "srt_url": f"/clips/{row['id']}/captions.srt" if caps else None,
        "render_job_status": rjob["status"] if rjob else None,
        "speech_job_status": sjob["status"] if sjob else None,
        "progress": progress,
        "error": error_text,
        "created_at": int(row["created_at"]),
        "updated_at": int(row["updated_at"]),
    }


def _enqueue_in_tx(
    conn: sqlite3.Connection,
    type_: str,
    payload: dict[str, Any],
    *,
    dedup_clip_id: int | None = None,
    dedup_revision: int | None = None,
) -> int:
    """Insert a job inside the caller's open SQLite transaction, deduplicating if queued/running."""
    if dedup_clip_id is not None:
        if dedup_revision is not None:
            existing = conn.execute(
                """SELECT id FROM jobs
                   WHERE type = ? AND status IN ('queued', 'running')
                     AND json_extract(payload, '$.clip_id') = ?
                     AND json_extract(payload, '$.revision') = ?
                   LIMIT 1""",
                (type_, dedup_clip_id, dedup_revision),
            ).fetchone()
        else:
            existing = conn.execute(
                """SELECT id FROM jobs
                   WHERE type = ? AND status IN ('queued', 'running')
                     AND json_extract(payload, '$.clip_id') = ?
                   LIMIT 1""",
                (type_, dedup_clip_id),
            ).fetchone()
        if existing is not None:
            return int(existing["id"])
    row = conn.execute(
        "INSERT INTO jobs (type, payload, run_after) VALUES (?, ?, unixepoch()) RETURNING id",
        (type_, json.dumps(payload, ensure_ascii=False)),
    ).fetchone()
    return int(row["id"])


def create_clip(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    copy_id: int,
    start_ms: int | None = None,
    end_ms: int | None = None,
    audio_pos: int = 0,
    aspect: str = "9:16",
    framing: str = "blur",
    crop_x: float = 0.5,
    fade_ms: int = DEFAULT_FADE_MS,
    title_overlay: str = "",
    captions: Any = (),
    burn_captions: bool = False,
    name: str = "",
    social_sq: str = "",
    social_en: str = "",
    hashtags: str = "",
    session_id: int | None = None,
    queue_transcribe_job: bool = False,
    queue_render_job: bool = False,
    probe_source_file: bool = True,
) -> sqlite3.Row:
    """Create a clip draft and optionally queue transcription / rendering atomically."""
    copy_row, path = eligible_copy_row(conn, settings, copy_id)
    st = path.stat()
    dur_ms = int(round(float(copy_row["duration_s"] or 0.0) * 1000))
    audio_count: int | None = None
    if probe_source_file:
        p = probe_source(path)
        dur_ms = p.duration_ms or dur_ms
        audio_count = len(p.audio)

    if start_ms is None:
        start_ms = min(60_000, max(0, dur_ms // 5)) if dur_ms > 10_000 else 0
    if end_ms is None:
        span = (
            min(DEFAULT_DURATION_MS, max(MIN_DURATION_MS, dur_ms - start_ms))
            if dur_ms
            else DEFAULT_DURATION_MS
        )
        end_ms = start_ms + span
    if dur_ms > 0 and end_ms > dur_ms:
        end_ms = dur_ms

    source_title = display_title_for_row(copy_row)
    clip_name = name.strip() if name and name.strip() else f"{source_title} clip"
    spec = validate_clip_params(
        copy_id=copy_id,
        start_ms=start_ms,
        end_ms=end_ms,
        audio_pos=audio_pos,
        aspect=aspect,
        framing=framing,
        crop_x=crop_x,
        fade_ms=fade_ms,
        title_overlay=title_overlay,
        captions=captions,
        burn_captions=burn_captions,
        name=clip_name,
        social_sq=social_sq,
        social_en=social_en,
        hashtags=hashtags,
        source_duration_ms=dur_ms or None,
        audio_count=audio_count,
    )

    with conn:
        cur = conn.execute(
            """INSERT INTO clips (
                   copy_id, session_id, source_title, source_size, source_mtime_ns,
                   name, start_ms, end_ms, audio_pos, aspect, framing, crop_x,
                   fade_ms, title_overlay, captions, burn_captions,
                   social_sq, social_en, hashtags, revision
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
               RETURNING id""",
            (
                spec.copy_id,
                session_id,
                source_title,
                st.st_size,
                st.st_mtime_ns,
                spec.name,
                spec.start_ms,
                spec.end_ms,
                spec.audio_pos,
                spec.aspect,
                spec.framing,
                spec.crop_x,
                spec.fade_ms,
                spec.title_overlay,
                captions_to_json(spec.captions),
                1 if spec.burn_captions else 0,
                spec.social_sq,
                spec.social_en,
                spec.hashtags,
            ),
        )
        clip_id = int(cur.fetchone()["id"])
        if queue_transcribe_job:
            s_id = _enqueue_in_tx(
                conn,
                "clip_transcribe",
                {"clip_id": clip_id, "revision": 1, "then_render": bool(queue_render_job)},
                dedup_clip_id=clip_id,
                dedup_revision=1,
            )
            conn.execute("UPDATE clips SET speech_job_id = ? WHERE id = ?", (s_id, clip_id))
        elif queue_render_job:
            r_id = _enqueue_in_tx(
                conn,
                "clip_render",
                {"clip_id": clip_id, "revision": 1},
                dedup_clip_id=clip_id,
                dedup_revision=1,
            )
            conn.execute("UPDATE clips SET render_job_id = ? WHERE id = ?", (r_id, clip_id))
    return conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()


def update_clip(
    conn: sqlite3.Connection,
    settings: Settings,
    clip_id: int,
    *,
    expected_revision: int,
    copy_id: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
    audio_pos: int | None = None,
    aspect: str | None = None,
    framing: str | None = None,
    crop_x: float | None = None,
    fade_ms: int | None = None,
    title_overlay: str | None = None,
    captions: Any = None,
    burn_captions: bool | None = None,
    name: str | None = None,
    social_sq: str | None = None,
    social_en: str | None = None,
    hashtags: str | None = None,
    queue_transcribe_job: bool = False,
    queue_render_job: bool = False,
    probe_source_file: bool = True,
) -> sqlite3.Row:
    """Update a clip with optimistic concurrency (`expected_revision`).

    Only increments `revision` when media-affecting fields change. Shifts/trims
    existing captions automatically when start/end changes without explicit captions.
    """
    existing = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if existing is None:
        raise ClipError(f"clip {clip_id} not found")
    cur_rev = int(existing["revision"])
    if int(expected_revision) != cur_rev:
        raise RevisionConflict(
            f"clip {clip_id} was modified (expected revision {expected_revision},"
            f" current {cur_rev})"
        )

    new_copy_id = int(copy_id) if copy_id is not None else existing["copy_id"]
    if new_copy_id is None:
        raise SourceUnavailableError("clip has no linked source copy")
    new_start = int(start_ms) if start_ms is not None else int(existing["start_ms"])
    new_end = int(end_ms) if end_ms is not None else int(existing["end_ms"])
    new_audio = int(audio_pos) if audio_pos is not None else int(existing["audio_pos"])
    new_aspect = aspect if aspect is not None else str(existing["aspect"])
    new_framing = framing if framing is not None else str(existing["framing"])
    new_crop_x = float(crop_x) if crop_x is not None else float(existing["crop_x"])
    new_fade = int(fade_ms) if fade_ms is not None else int(existing["fade_ms"])
    new_title = title_overlay if title_overlay is not None else str(existing["title_overlay"])
    new_burn = bool(burn_captions) if burn_captions is not None else bool(existing["burn_captions"])
    new_name = name if name is not None else str(existing["name"])
    new_social_sq = social_sq if social_sq is not None else str(existing["social_sq"])
    new_social_en = social_en if social_en is not None else str(existing["social_en"])
    new_hashtags = hashtags if hashtags is not None else str(existing["hashtags"])

    old_captions = parse_captions(
        existing["captions"],
        duration_ms=int(existing["end_ms"]) - int(existing["start_ms"]),
        allow_clamp=True,
    )
    if captions is None:
        if new_start != int(existing["start_ms"]) or new_end != int(existing["end_ms"]):
            new_captions_input: Any = shift_captions(
                old_captions,
                int(existing["start_ms"]),
                new_start,
                max(1, new_end - new_start),
            )
        else:
            new_captions_input = old_captions
    else:
        new_captions_input = captions

    # Validate against source only when media fields change or queuing jobs.
    source_title = str(existing["source_title"])
    source_size = int(existing["source_size"])
    source_mtime_ns = int(existing["source_mtime_ns"])
    dur_ms: int | None = None
    audio_count: int | None = None

    changing_source = new_copy_id != existing["copy_id"]
    tentative_media_changed = (
        changing_source
        or new_start != int(existing["start_ms"])
        or new_end != int(existing["end_ms"])
        or new_audio != int(existing["audio_pos"])
        or new_aspect != str(existing["aspect"])
        or new_framing != str(existing["framing"])
        or round(new_crop_x, 4) != round(float(existing["crop_x"]), 4)
        or new_fade != int(existing["fade_ms"])
        or sanitize_text(new_title, max_len=MAX_TITLE_CHARS, multiline=True)
        != str(existing["title_overlay"])
        or new_burn != bool(existing["burn_captions"])
        or captions is not None
    )

    if tentative_media_changed or queue_render_job or queue_transcribe_job:
        copy_row, path = eligible_copy_row(conn, settings, new_copy_id)
        st = path.stat()
        source_title = display_title_for_row(copy_row)
        source_size = st.st_size
        source_mtime_ns = st.st_mtime_ns
        dur_ms = int(round(float(copy_row["duration_s"] or 0.0) * 1000)) or None
        if probe_source_file:
            p = probe_source(path)
            dur_ms = p.duration_ms or dur_ms
            audio_count = len(p.audio)

    spec = validate_clip_params(
        copy_id=new_copy_id,
        start_ms=new_start,
        end_ms=new_end,
        audio_pos=new_audio,
        aspect=new_aspect,
        framing=new_framing,
        crop_x=new_crop_x,
        fade_ms=new_fade,
        title_overlay=new_title,
        captions=new_captions_input,
        burn_captions=new_burn,
        name=new_name or source_title,
        social_sq=new_social_sq,
        social_en=new_social_en,
        hashtags=new_hashtags,
        source_duration_ms=dur_ms,
        audio_count=audio_count,
    )

    caps_json = captions_to_json(spec.captions)
    media_changed = (
        spec.copy_id != existing["copy_id"]
        or spec.start_ms != int(existing["start_ms"])
        or spec.end_ms != int(existing["end_ms"])
        or spec.audio_pos != int(existing["audio_pos"])
        or spec.aspect != str(existing["aspect"])
        or spec.framing != str(existing["framing"])
        or spec.crop_x != round(float(existing["crop_x"]), 4)
        or spec.fade_ms != int(existing["fade_ms"])
        or spec.title_overlay != str(existing["title_overlay"])
        or caps_json != str(existing["captions"])
        or (1 if spec.burn_captions else 0) != int(existing["burn_captions"])
    )
    next_rev = cur_rev + 1 if media_changed else cur_rev

    with conn:
        updated = conn.execute(
            """UPDATE clips
               SET copy_id = ?, source_title = ?, source_size = ?, source_mtime_ns = ?,
                   name = ?, start_ms = ?, end_ms = ?, audio_pos = ?, aspect = ?, framing = ?,
                   crop_x = ?, fade_ms = ?, title_overlay = ?, captions = ?, burn_captions = ?,
                   social_sq = ?, social_en = ?, hashtags = ?, revision = ?,
                   updated_at = unixepoch()
               WHERE id = ? AND revision = ?""",
            (
                spec.copy_id,
                source_title,
                source_size,
                source_mtime_ns,
                spec.name,
                spec.start_ms,
                spec.end_ms,
                spec.audio_pos,
                spec.aspect,
                spec.framing,
                spec.crop_x,
                spec.fade_ms,
                spec.title_overlay,
                caps_json,
                1 if spec.burn_captions else 0,
                spec.social_sq,
                spec.social_en,
                spec.hashtags,
                next_rev,
                clip_id,
                cur_rev,
            ),
        ).rowcount
        if updated != 1:
            raise RevisionConflict(f"clip {clip_id} changed concurrently")

        if queue_transcribe_job:
            s_id = _enqueue_in_tx(
                conn,
                "clip_transcribe",
                {"clip_id": clip_id, "revision": next_rev, "then_render": bool(queue_render_job)},
                dedup_clip_id=clip_id,
                dedup_revision=next_rev,
            )
            conn.execute("UPDATE clips SET speech_job_id = ? WHERE id = ?", (s_id, clip_id))
        elif queue_render_job:
            r_id = _enqueue_in_tx(
                conn,
                "clip_render",
                {"clip_id": clip_id, "revision": next_rev},
                dedup_clip_id=clip_id,
                dedup_revision=next_rev,
            )
            conn.execute("UPDATE clips SET render_job_id = ? WHERE id = ?", (r_id, clip_id))
    return conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()


def update_clip_social(
    conn: sqlite3.Connection,
    clip_id: int,
    *,
    name: str | None = None,
    social_sq: str | None = None,
    social_en: str | None = None,
    hashtags: str | None = None,
) -> sqlite3.Row:
    """Update non-media metadata (name, captions, hashtags) without bumping revision."""
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise ClipError(f"clip {clip_id} not found")
    new_name = sanitize_text(name, max_len=MAX_NAME_CHARS) if name is not None else str(row["name"])
    if not new_name:
        new_name = str(row["name"])
    new_sq = (
        sanitize_text(social_sq, max_len=MAX_SOCIAL_CHARS, multiline=True)
        if social_sq is not None
        else str(row["social_sq"])
    )
    new_en = (
        sanitize_text(social_en, max_len=MAX_SOCIAL_CHARS, multiline=True)
        if social_en is not None
        else str(row["social_en"])
    )
    new_tags = (
        sanitize_text(hashtags, max_len=MAX_HASHTAGS_CHARS)
        if hashtags is not None
        else str(row["hashtags"])
    )
    with conn:
        conn.execute(
            """UPDATE clips
               SET name = ?, social_sq = ?, social_en = ?, hashtags = ?, updated_at = unixepoch()
               WHERE id = ?""",
            (new_name, new_sq, new_en, new_tags, clip_id),
        )
    return conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()


def queue_render(
    conn: sqlite3.Connection,
    settings: Settings,
    clip_id: int,
    *,
    expected_revision: int,
) -> tuple[sqlite3.Row, int]:
    """Queue a `clip_render` job atomically after verifying revision and source availability."""
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise ClipError(f"clip {clip_id} not found")
    cur_rev = int(row["revision"])
    if int(expected_revision) != cur_rev:
        raise RevisionConflict(f"clip {clip_id} is at revision {cur_rev}, not {expected_revision}")
    if not source_available(conn, settings, row):
        raise SourceUnavailableError("source movie is missing or changed; cannot render")
    with conn:
        jid = _enqueue_in_tx(
            conn,
            "clip_render",
            {"clip_id": clip_id, "revision": cur_rev},
            dedup_clip_id=clip_id,
            dedup_revision=cur_rev,
        )
        conn.execute(
            """UPDATE clips SET render_job_id = ?, updated_at = unixepoch()
               WHERE id = ? AND revision = ?""",
            (jid, clip_id, cur_rev),
        )
    return conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone(), jid


def queue_transcribe(
    conn: sqlite3.Connection,
    settings: Settings,
    clip_id: int,
    *,
    expected_revision: int,
    then_render: bool = False,
) -> tuple[sqlite3.Row, int]:
    """Queue a `clip_transcribe` job atomically."""
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise ClipError(f"clip {clip_id} not found")
    cur_rev = int(row["revision"])
    if int(expected_revision) != cur_rev:
        raise RevisionConflict(f"clip {clip_id} is at revision {cur_rev}, not {expected_revision}")
    if not source_available(conn, settings, row):
        raise SourceUnavailableError("source movie is missing or changed; cannot transcribe")
    with conn:
        jid = _enqueue_in_tx(
            conn,
            "clip_transcribe",
            {"clip_id": clip_id, "revision": cur_rev, "then_render": bool(then_render)},
            dedup_clip_id=clip_id,
            dedup_revision=cur_rev,
        )
        conn.execute(
            """UPDATE clips SET speech_job_id = ?, updated_at = unixepoch()
               WHERE id = ? AND revision = ?""",
            (jid, clip_id, cur_rev),
        )
    return conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone(), jid


def delete_clip(conn: sqlite3.Connection, settings: Settings, clip_id: int) -> None:
    """Delete a clip and its saved files, refusing if a clip job is active."""
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise ClipError(f"clip {clip_id} not found")
    for col in ("render_job_id", "speech_job_id"):
        j = _job_row(conn, row[col])
        if j is not None and j["status"] in ("queued", "running"):
            raise ClipBusyError("cannot delete a clip while a render or transcription is active")
    active_any = conn.execute(
        """SELECT 1 FROM jobs
           WHERE type IN ('clip_render', 'clip_transcribe')
             AND status IN ('queued', 'running')
             AND json_extract(payload, '$.clip_id') = ?
           LIMIT 1""",
        (clip_id,),
    ).fetchone()
    if active_any is not None:
        raise ClipBusyError("cannot delete a clip while a render or transcription is active")
    with conn:
        conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
    shutil.rmtree(clip_dir(settings, clip_id), ignore_errors=True)


def list_clips(conn: sqlite3.Connection, settings: Settings, *, limit: int = 100) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM clips ORDER BY updated_at DESC, id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [clip_state(conn, settings, r) for r in rows]


# ---- job handlers -------------------------------------------------------------


def _spec_from_row(row: sqlite3.Row) -> ClipSpec:
    dur_ms = int(row["end_ms"]) - int(row["start_ms"])
    caps = tuple(parse_captions(row["captions"], duration_ms=dur_ms, allow_clamp=True))
    return ClipSpec(
        copy_id=int(row["copy_id"]),
        start_ms=int(row["start_ms"]),
        end_ms=int(row["end_ms"]),
        audio_pos=int(row["audio_pos"]),
        aspect=str(row["aspect"]),
        framing=str(row["framing"]),
        crop_x=float(row["crop_x"]),
        fade_ms=int(row["fade_ms"]),
        title_overlay=str(row["title_overlay"]),
        captions=caps,
        burn_captions=bool(row["burn_captions"]),
        name=str(row["name"]),
        social_sq=str(row["social_sq"]),
        social_en=str(row["social_en"]),
        hashtags=str(row["hashtags"]),
    )


def run_render_job(
    conn: sqlite3.Connection,
    settings: Settings,
    payload: dict[str, Any],
    *,
    check_quiet: Callable[[], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Worker handler for `clip_render` jobs."""
    clip_id = int(payload["clip_id"])
    target_rev = int(payload.get("revision") or 0)
    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        return  # clip deleted before job ran
    cur_rev = int(row["revision"])
    if target_rev and target_rev != cur_rev:
        log.info(
            "clips: skipping stale render job for clip %d (rev %d != %d)",
            clip_id,
            target_rev,
            cur_rev,
        )
        return
    if not source_available(conn, settings, row):
        raise SourceUnavailableError("source movie is missing or changed on disk")
    copy_row, src_path = eligible_copy_row(conn, settings, int(row["copy_id"]))
    del copy_row

    ensure_disk_space(settings, settings.clips_dir)
    ensure_disk_space(settings, settings.clips_scratch_dir)

    spec = _spec_from_row(row)
    job_id = jobs.current_job() or 0
    work_dir = settings.clips_scratch_dir / f"job-{job_id}-{secrets.token_hex(4)}"
    dest_mp4 = clip_video_path(settings, clip_id, cur_rev)
    dest_cover = clip_cover_path(settings, clip_id, cur_rev)
    dest_srt = clip_srt_path(settings, clip_id, cur_rev)
    old_rev = row["rendered_rev"]

    try:
        _out_probe, size_bytes = render_clip_file(
            settings,
            src_path,
            spec,
            dest_mp4,
            dest_cover,
            dest_srt,
            work_dir=work_dir,
            check_quiet=check_quiet,
            progress_cb=progress_cb,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    with conn:
        updated = conn.execute(
            """UPDATE clips
               SET rendered_rev = ?, output_size = ?, updated_at = unixepoch()
               WHERE id = ? AND revision = ?""",
            (cur_rev, size_bytes, clip_id, cur_rev),
        ).rowcount
    if updated == 0:
        # Clip was edited or deleted while rendering: drop our orphaned revision files.
        dest_mp4.unlink(missing_ok=True)
        dest_cover.unlink(missing_ok=True)
        dest_srt.unlink(missing_ok=True)
        return

    # Clean up any superseded revision files now that the new revision is committed.
    if old_rev is not None and int(old_rev) != cur_rev:
        for p in (
            clip_video_path(settings, clip_id, int(old_rev)),
            clip_cover_path(settings, clip_id, int(old_rev)),
            clip_srt_path(settings, clip_id, int(old_rev)),
        ):
            p.unlink(missing_ok=True)
    if progress_cb:
        progress_cb({"stage": "done", "revision": cur_rev, "bytes": size_bytes})


def run_transcribe_job(
    conn: sqlite3.Connection,
    settings: Settings,
    payload: dict[str, Any],
    *,
    check_quiet: Callable[[], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Worker handler for `clip_transcribe` jobs (optionally chaining into `clip_render`)."""
    clip_id = int(payload["clip_id"])
    target_rev = int(payload.get("revision") or 0)
    then_render = bool(payload.get("then_render"))

    row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        return
    cur_rev = int(row["revision"])
    if target_rev and target_rev != cur_rev:
        log.info(
            "clips: skipping stale transcribe job for clip %d (rev %d != %d)",
            clip_id,
            target_rev,
            cur_rev,
        )
        return
    if not source_available(conn, settings, row):
        raise SourceUnavailableError("source movie is missing or changed on disk")
    _, src_path = eligible_copy_row(conn, settings, int(row["copy_id"]))

    if progress_cb:
        progress_cb({"stage": "transcribing"})
    job_id = jobs.current_job() or 0
    work_dir = settings.clips_scratch_dir / f"job-{job_id}-{secrets.token_hex(4)}"
    try:
        cues = transcribe_window(
            settings,
            src_path,
            int(row["start_ms"]),
            int(row["end_ms"]),
            audio_pos=int(row["audio_pos"]),
            work_dir=work_dir,
            check_quiet=check_quiet,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    caps_json = captions_to_json(cues)
    next_rev = cur_rev + 1
    with conn:
        updated = conn.execute(
            """UPDATE clips
               SET captions = ?, burn_captions = CASE WHEN ? > 0 THEN 1 ELSE burn_captions END,
                   revision = ?, updated_at = unixepoch()
               WHERE id = ? AND revision = ?""",
            (caps_json, len(cues), next_rev, clip_id, cur_rev),
        ).rowcount
        if updated != 1:
            return
        if then_render:
            r_id = _enqueue_in_tx(
                conn,
                "clip_render",
                {"clip_id": clip_id, "revision": next_rev},
                dedup_clip_id=clip_id,
                dedup_revision=next_rev,
            )
            conn.execute("UPDATE clips SET render_job_id = ? WHERE id = ?", (r_id, clip_id))
    if progress_cb:
        progress_cb({"stage": "done", "cues": len(cues), "revision": next_rev})


def run_inspect_job(
    conn: sqlite3.Connection,
    settings: Settings,
    payload: dict[str, Any],
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Worker handler for optional background `clip_inspect` jobs."""
    res = inspect_scene(
        conn,
        settings,
        int(payload["copy_id"]),
        int(payload["start_ms"]),
        int(payload["end_ms"]),
        str(payload.get("mode") or "boundaries"),
        samples=int(payload.get("samples") or 6),
        audio_pos=int(payload.get("audio_pos") or 0),
    )
    if progress_cb:
        progress_cb({"stage": "done", "mode": res["mode"]})
    return res
