"""Static catalog & R2 publishing pipeline.

Probes library copies, plans remux / audio-transcode / H.264 re-encode under
Strategy C or Strategy E, verifies MP4 compliance (including pure-Python moov-before-mdat
faststart check), uploads content-hashed objects to S3-compatible R2 via SigV4 +
multipart upload over httpx, and exports a sanitized catalog.json + WebP posters.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import sqlite3
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from xml.etree import ElementTree as ET

import httpx

from . import jobs
from .config import Settings
from .normalize import fold, strip_diacritics

log = logging.getLogger(__name__)

Strategy = Literal["c", "e"]
Action = Literal["remux", "audio_transcode", "reencode", "skip"]

INTERLACED_FIELD_ORDERS = frozenset({"tt", "bb", "tb", "bt"})
AUDIO_BITRATE_K = 128
AUDIO_BITRATE_BPS = AUDIO_BITRATE_K * 1000
# A film a browser can play is uploaded as it is up to this bitrate (chosen 2026-12-29: at
# 2 Mbps most films were re-encoded, a third of them to something larger than the source).
STRATEGY_C_REMUX_MAX_BPS = 3_000_000
STRATEGY_C_AUDIO_COPY_VIDEO_MAX_BPS = 2_900_000
# A re-encode made only to save space must come out smaller than this share of the source.
REENCODE_KEEP_RATIO = 0.9
MAX_STREAM_GAP_S = 120  # sound and picture ending further apart than this: one broke off
STRATEGY_TARGETS_K: dict[Strategy, tuple[int, int, int]] = {
    "c": (1600, 1200, 800),
    "e": (1500, 1000, 700),
}
MULTIPART_PART_SIZE = 32 * 1024 * 1024  # 32 MiB
CACHE_CONTROL_IMMUTABLE = "public, max-age=31536000, immutable"

PAUSED_KEY = "publish_paused"
AUTO_KEY = "publish_auto"
STRATEGY_KEY = "publish_strategy"
MAX_GB_KEY = "publish_max_gb"
HIDDEN_KEY = "publish_hidden_titles"  # comma-separated title ids
DEFAULT_MAX_GB = 750.0
R2_PRICE_PER_GB_MONTH = 0.0185

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_R2_ACCOUNT_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_POSTER_NAMES = ("poster.jpg", "poster.jpeg", "poster.png", "poster.webp")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class PublishError(RuntimeError):
    """Raised when media processing, verification, or publishing fails."""


class OutputRejected(PublishError):
    """The encoded file failed its checks. The same source gives the same result, so the
    job isn't tried again by itself (jobs.run_one)."""

    final = True


class R2Error(PublishError):
    """Raised on S3/R2 HTTP or protocol errors."""


# ---- media probing & planning ---------------------------------------------------


@dataclass(frozen=True)
class AudioStreamInfo:
    index: int
    stream_pos: int
    codec: str | None
    language: str | None
    channels: int | None
    bit_rate: int | None
    duration_s: float = 0.0  # 0: the container doesn't say


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    width: int | None
    height: int | None
    video_codec: str | None
    pix_fmt: str | None
    field_order: str | None
    video_bitrate: int | None
    total_bitrate: int
    size_bytes: int
    format_name: str | None
    audio: list[AudioStreamInfo] = field(default_factory=list)
    video_duration_s: float = 0.0  # 0: the container doesn't say

    @property
    def plays_as_is(self) -> bool:
        """Whether browsers play this picture without re-encoding it."""
        return (
            (self.video_codec or "").lower() == "h264"
            and (self.pix_fmt or "").lower() == "yuv420p"
            and (self.field_order or "").lower() not in INTERLACED_FIELD_ORDERS
        )


@dataclass(frozen=True)
class CopyPlan:
    copy_id: int
    title_id: int | None
    path: Path
    strategy: Strategy
    action: Action
    reason: str
    media: MediaInfo | None = None
    audio_stream_pos: int = 0
    deinterlace: bool = False
    video_bitrate_k: int | None = None
    maxrate_k: int | None = None
    bufsize_k: int | None = None
    estimated_size_bytes: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    errors: list[str]
    media: MediaInfo | None = None
    faststart: bool = False


def _opt_int(value: Any) -> int | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _opt_float(value: Any) -> float:
    if value in (None, "", "N/A"):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def probe_media(path: Path) -> MediaInfo:
    """Run ffprobe and extract video, audio, bitrate, and container details."""
    resolved = path.resolve()
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            f"file:{resolved}",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise PublishError(f"ffprobe failed on {path}: {proc.stderr.strip()[:300]}")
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
    audio: list[AudioStreamInfo] = []
    for s in streams:
        if s.get("codec_type") != "audio":
            continue
        tags = s.get("tags") or {}
        audio.append(
            AudioStreamInfo(
                index=int(s["index"]),
                stream_pos=len(audio),
                codec=(s.get("codec_name") or "").lower() or None,
                language=tags.get("language") or tags.get("LANGUAGE"),
                channels=_opt_int(s.get("channels")),
                bit_rate=_opt_int(s.get("bit_rate")),
                duration_s=_opt_float(s.get("duration")),
            )
        )

    duration_s = _opt_float(fmt.get("duration"))
    if duration_s <= 0 and video is not None:
        duration_s = _opt_float(video.get("duration"))

    size_bytes = path.stat().st_size if path.is_file() else (_opt_int(fmt.get("size")) or 0)
    total_bitrate = _opt_int(fmt.get("bit_rate")) or 0
    if total_bitrate <= 0 and duration_s > 0 and size_bytes > 0:
        total_bitrate = int((size_bytes * 8) / duration_s)

    return MediaInfo(
        duration_s=duration_s,
        width=_opt_int(video.get("width")) if video else None,
        height=_opt_int(video.get("height")) if video else None,
        video_codec=((video.get("codec_name") or "").lower() or None) if video else None,
        pix_fmt=((video.get("pix_fmt") or "").lower() or None) if video else None,
        field_order=((video.get("field_order") or "").lower() or None) if video else None,
        video_bitrate=_opt_int(video.get("bit_rate")) if video else None,
        total_bitrate=total_bitrate,
        size_bytes=size_bytes,
        format_name=fmt.get("format_name"),
        audio=audio,
        video_duration_s=_opt_float(video.get("duration")) if video else 0.0,
    )


def _is_albanian_lang(lang: str | None) -> bool:
    if not lang:
        return False
    code = lang.strip().lower()
    return code in {"sq", "sqi", "alb", "albanian"} or code.startswith(("sq-", "sq_"))


def _select_audio_stream(audio: list[AudioStreamInfo], label: str) -> tuple[int, list[str]]:
    if len(audio) <= 1:
        return 0, []
    chosen = next((a.stream_pos for a in audio if _is_albanian_lang(a.language)), 0)
    desc = ", ".join(
        f"a:{a.stream_pos}({a.codec or '?'}/{a.language or 'und'})" for a in audio
    )
    msg = (
        f"multi-audio file ({len(audio)} streams: {desc}) in {label}; "
        f"selecting audio stream a:{chosen}"
    )
    log.warning("%s", msg)
    return chosen, [msg]


def _target_bitrate_k(height: int | None, strategy: Strategy) -> tuple[int, int, int]:
    hi, mid, lo = STRATEGY_TARGETS_K[strategy]
    h = height or 0
    target = hi if h >= 1000 else (mid if h >= 680 else lo)
    maxrate = int(round(target * 1.5))
    bufsize = target * 2
    return target, maxrate, bufsize


def _estimate_video_bitrate(media: MediaInfo) -> int:
    if media.video_bitrate and media.video_bitrate > 0:
        return media.video_bitrate
    audio_bps = sum((a.bit_rate or AUDIO_BITRATE_BPS) for a in media.audio)
    return max(0, media.total_bitrate - audio_bps)


def _estimate_size_bytes(bitrate_bps: int, duration_s: float, fallback: int) -> int:
    if duration_s > 0 and bitrate_bps > 0:
        return int((bitrate_bps * duration_s) / 8)
    return fallback


def _field(row: Mapping[str, Any] | sqlite3.Row, key: str, default: Any = None) -> Any:
    if isinstance(row, sqlite3.Row):
        return row[key] if key in row.keys() else default
    return row.get(key, default)


def plan_copy(
    copy: Mapping[str, Any] | sqlite3.Row,
    *,
    strategy: str = "c",
    media: MediaInfo | None = None,
    prober: Callable[[Path], MediaInfo] = probe_media,
) -> CopyPlan:
    """Inspect a copy and decide whether to skip, remux, transcode audio, or re-encode."""
    strat_lower = strategy.lower()
    if strat_lower not in ("c", "e"):
        raise ValueError(f"unsupported strategy {strategy!r}; expected 'c' or 'e'")
    strat: Strategy = "c" if strat_lower == "c" else "e"

    copy_id = int(copy["id"])
    raw_tid = _field(copy, "title_id")
    title_id = int(raw_tid) if raw_tid is not None else None
    path = Path(copy["path"])

    if _field(copy, "health") == "bad":
        return CopyPlan(copy_id, title_id, path, strat, "skip", "health is bad")
    if _field(copy, "needs_trim"):
        return CopyPlan(copy_id, title_id, path, strat, "skip", "needs trim")

    if media is None:
        if not path.is_file():
            return CopyPlan(copy_id, title_id, path, strat, "skip", "file missing")
        if path.stat().st_size == 0:
            return CopyPlan(copy_id, title_id, path, strat, "skip", "file empty")
        try:
            media = prober(path)
        except (PublishError, OSError) as exc:
            return CopyPlan(copy_id, title_id, path, strat, "skip", f"probe failed: {exc}")

    if media.size_bytes <= 0:
        return CopyPlan(copy_id, title_id, path, strat, "skip", "file empty", media=media)
    if not media.video_codec:
        return CopyPlan(copy_id, title_id, path, strat, "skip", "no video stream", media=media)
    if not media.audio:
        return CopyPlan(copy_id, title_id, path, strat, "skip", "no audio stream", media=media)

    audio_pos, warnings = _select_audio_stream(media.audio, f"copy #{copy_id} ({path.name})")
    selected_audio = media.audio[audio_pos]
    selected_aac = (selected_audio.codec or "").lower() == "aac"

    is_interlaced = (media.field_order or "").lower() in INTERLACED_FIELD_ORDERS
    is_h264_8bit_progressive = media.plays_as_is

    target_k, maxrate_k, bufsize_k = _target_bitrate_k(media.height, strat)
    est_video_bps = _estimate_video_bitrate(media)

    if strat == "c":
        remux_cap = STRATEGY_C_REMUX_MAX_BPS
        audio_copy_video_cap = STRATEGY_C_AUDIO_COPY_VIDEO_MAX_BPS
    else:
        audio_copy_video_cap = target_k * 1000
        remux_cap = audio_copy_video_cap + AUDIO_BITRATE_BPS

    if is_h264_8bit_progressive and selected_aac and media.total_bitrate <= remux_cap:
        est_size = (
            media.size_bytes
            if len(media.audio) == 1
            else _estimate_size_bytes(
                est_video_bps + (selected_audio.bit_rate or AUDIO_BITRATE_BPS),
                media.duration_s,
                media.size_bytes,
            )
        )
        return CopyPlan(
            copy_id=copy_id,
            title_id=title_id,
            path=path,
            strategy=strat,
            action="remux",
            reason=f"compliant h264/aac ({media.total_bitrate // 1000}k <= {remux_cap // 1000}k)",
            media=media,
            audio_stream_pos=audio_pos,
            estimated_size_bytes=est_size,
            warnings=tuple(warnings),
        )

    if (
        is_h264_8bit_progressive
        and not selected_aac
        and est_video_bps <= audio_copy_video_cap
    ):
        est_size = _estimate_size_bytes(
            est_video_bps + AUDIO_BITRATE_BPS, media.duration_s, media.size_bytes
        )
        return CopyPlan(
            copy_id=copy_id,
            title_id=title_id,
            path=path,
            strategy=strat,
            action="audio_transcode",
            reason=(
                f"compliant h264 ({est_video_bps // 1000}k <= {audio_copy_video_cap // 1000}k), "
                f"transcode {selected_audio.codec or 'audio'} -> aac"
            ),
            media=media,
            audio_stream_pos=audio_pos,
            estimated_size_bytes=est_size,
            warnings=tuple(warnings),
        )

    reasons: list[str] = []
    if is_interlaced:
        reasons.append(f"interlaced ({media.field_order})")
    if media.video_codec.lower() != "h264":
        reasons.append(f"codec={media.video_codec}")
    if (media.pix_fmt or "").lower() != "yuv420p":
        reasons.append(f"pix_fmt={media.pix_fmt or 'unknown'}")
    if not reasons:
        reasons.append(f"bitrate {media.total_bitrate // 1000}k > {remux_cap // 1000}k")

    est_size = _estimate_size_bytes(
        target_k * 1000 + AUDIO_BITRATE_BPS, media.duration_s, media.size_bytes
    )
    return CopyPlan(
        copy_id=copy_id,
        title_id=title_id,
        path=path,
        strategy=strat,
        action="reencode",
        reason=f"re-encode to {target_k}k ({', '.join(reasons)})",
        media=media,
        audio_stream_pos=audio_pos,
        deinterlace=is_interlaced,
        video_bitrate_k=target_k,
        maxrate_k=maxrate_k,
        bufsize_k=bufsize_k,
        estimated_size_bytes=est_size,
        warnings=tuple(warnings),
    )


VAAPI_DEVICE = "/dev/dri/renderD128"


def vaapi_available() -> bool:
    """Return True when the Intel QuickSync / VAAPI render node is accessible."""
    if os.environ.get("PUBLISH_HWACCEL", "auto").strip().lower() == "cpu":
        return False
    return os.path.exists(VAAPI_DEVICE) and os.access(VAAPI_DEVICE, os.R_OK | os.W_OK)


def build_ffmpeg_cmd(
    plan: CopyPlan,
    src: Path,
    dst: Path,
    *,
    use_vaapi: bool = False,
    hw_decode: bool = False,
) -> list[str]:
    """Build the ffmpeg command line for executing a CopyPlan. With `hw_decode` (and
    `use_vaapi`) the GPU decodes too, and the frames never pass through the CPU."""
    if plan.action == "skip":
        raise ValueError(f"cannot build ffmpeg command for skipped copy #{plan.copy_id}")

    src_resolved = src.resolve()
    dst_resolved = dst.resolve()
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    if use_vaapi and plan.action == "reencode":
        cmd.extend(["-vaapi_device", VAAPI_DEVICE])
        if hw_decode:
            cmd.extend(["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi"])
    cmd.extend(
        [
            "-protocol_whitelist",
            "file",
            "-i",
            f"file:{src_resolved}",
            "-map",
            "0:v:0",
            "-map",
            f"0:a:{plan.audio_stream_pos}",
            "-sn",
            "-dn",
        ]
    )
    if plan.action == "remux":
        cmd.extend(["-c", "copy", "-movflags", "+faststart", str(dst_resolved)])
        return cmd

    if plan.action == "audio_transcode":
        cmd.extend(
            [
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                f"{AUDIO_BITRATE_K}k",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(dst_resolved),
            ]
        )
        return cmd

    filters = []
    if plan.deinterlace:
        filters.append("bwdif=mode=0:parity=-1:deint=1")
    if plan.media and (plan.media.pix_fmt or "").lower().startswith("yuvj"):
        # Full-range colours (camera footage): browsers expect the TV range.
        filters.append("scale=in_range=pc:out_range=tv")

    if use_vaapi:
        # Frames already on the GPU stay there; ones ffmpeg had to decode itself go up.
        vf = ",".join([*filters, "format=nv12|vaapi" if hw_decode else "format=nv12", "hwupload"])
        # Debian's free intel-media-va-driver supports CQP rate control (and CQP is
        # ideal for animation: ~1.5-1.7 Mbps at 1080p for qp=26, ~27 for Strategy E).
        is_1080p = bool(plan.media and plan.media.height >= 1000)
        qp = 27 if plan.video_bitrate_k <= 1500 and is_1080p else 26
        cmd.extend(
            [
                "-vf",
                vf,
                "-c:v",
                "h264_vaapi",
                "-rc_mode",
                "CQP",
                "-qp",
                str(qp),
                "-profile:v",
                "high",
                "-c:a",
                "aac",
                "-b:a",
                f"{AUDIO_BITRATE_K}k",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(dst_resolved),
            ]
        )
        return cmd

    if filters:
        cmd.extend(["-vf", ",".join(filters)])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-threads",
            "4",
            "-tune",
            "animation",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            f"{plan.video_bitrate_k}k",
            "-maxrate",
            f"{plan.maxrate_k}k",
            "-bufsize",
            f"{plan.bufsize_k}k",
            "-c:a",
            "aac",
            "-b:a",
            f"{AUDIO_BITRATE_K}k",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(dst_resolved),
        ]
    )
    return cmd


# ---- post-output verification & pure-Python MP4 faststart check -----------------


def list_mp4_boxes(path: Path) -> list[str]:
    """Scan top-level ISO BMFF / MP4 box types in order using pure Python seeks."""
    boxes: list[str] = []
    file_size = path.stat().st_size
    offset = 0
    with path.open("rb") as f:
        while offset + 8 <= file_size:
            f.seek(offset)
            header = f.read(8)
            if len(header) < 8:
                break
            size, raw_type = struct.unpack(">I4s", header)
            box_type = raw_type.decode("latin1")
            if size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                size = struct.unpack(">Q", ext)[0]
                if size < 16:
                    break
            elif size == 0:
                boxes.append(box_type)
                break
            elif size < 8:
                break
            boxes.append(box_type)
            next_offset = offset + size
            if next_offset <= offset or next_offset > file_size:
                break
            offset = next_offset
    return boxes


def check_mp4_faststart(path: Path) -> bool:
    """Return True if the MP4 has a top-level 'moov' atom before 'mdat'."""
    if not path.is_file() or path.stat().st_size < 16:
        return False
    boxes = list_mp4_boxes(path)
    try:
        moov_idx = boxes.index("moov")
        mdat_idx = boxes.index("mdat")
    except ValueError:
        return False
    return moov_idx < mdat_idx


def verify_output(
    output_path: Path,
    source_duration_s: float,
    *,
    prober: Callable[[Path], MediaInfo] = probe_media,
) -> VerifyResult:
    """Verify an encoded/remuxed MP4 is browser-playable and matches source duration."""
    errors: list[str] = []
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return VerifyResult(ok=False, errors=["output file is missing or empty"])

    try:
        media = prober(output_path)
    except (PublishError, OSError) as exc:
        return VerifyResult(ok=False, errors=[f"ffprobe failed: {exc}"])

    formats = {f.strip().lower() for f in (media.format_name or "").split(",") if f.strip()}
    if "mp4" not in formats:
        errors.append(f"format is not mp4 (got {media.format_name!r})")

    if (media.video_codec or "").lower() != "h264":
        errors.append(f"video codec is not h264 (got {media.video_codec!r})")
    if (media.pix_fmt or "").lower() != "yuv420p":
        errors.append(f"pix_fmt is not yuv420p (got {media.pix_fmt!r})")
    if (media.field_order or "").lower() in INTERLACED_FIELD_ORDERS:
        errors.append(f"video is still interlaced ({media.field_order})")

    if len(media.audio) != 1:
        errors.append(f"expected exactly 1 audio stream, got {len(media.audio)}")
    elif (media.audio[0].codec or "").lower() != "aac":
        errors.append(f"audio codec is not aac (got {media.audio[0].codec!r})")

    if media.duration_s <= 0:
        errors.append("output duration is zero")
    elif source_duration_s > 0:
        diff = abs(media.duration_s - source_duration_s)
        tol = max(5.0, source_duration_s * 0.02)
        if diff > tol:
            errors.append(
                f"duration mismatch: output={media.duration_s:.1f}s vs "
                f"source={source_duration_s:.1f}s (diff={diff:.1f}s > {tol:.1f}s)"
            )

    # The container is as long as its longest stream: a picture that stops early hides there.
    sound = media.audio[0].duration_s if media.audio else 0.0
    if media.video_duration_s > 0 and sound > 0:
        apart = abs(media.video_duration_s - sound)
        if apart > MAX_STREAM_GAP_S:
            errors.append(
                f"the picture lasts {media.video_duration_s:.0f}s and the sound {sound:.0f}s"
            )

    faststart = check_mp4_faststart(output_path)
    if not faststart:
        errors.append("mp4 is not faststart (moov atom not before mdat)")

    return VerifyResult(ok=not errors, errors=errors, media=media, faststart=faststart)


# ---- Pure-Python S3 SigV4 & R2 Uploader -----------------------------------------


def _hmac_sha256(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def _s3_quote(value: str, *, safe: str = "-_.~") -> str:
    return quote(value, safe=safe)


def sign_s3_request(
    *,
    method: str,
    host: str,
    bucket: str,
    key: str,
    access_key_id: str,
    secret_access_key: str,
    region: str = "auto",
    query: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    payload: bytes = b"",
    now: datetime | None = None,
) -> tuple[str, dict[str, str]]:
    """Sign an S3/R2 path-style HTTP request with AWS Signature Version 4.

    Returns (full_url, request_headers) ready to pass to httpx.
    """
    ts = (now or datetime.now(UTC)).astimezone(UTC)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = ts.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest() if payload else _EMPTY_SHA256

    clean_key = key.lstrip("/")
    canonical_uri = f"/{_s3_quote(bucket)}/{_s3_quote(clean_key, safe='/-_.~')}"

    query_pairs = sorted(
        (_s3_quote(str(k)), _s3_quote(str(v))) for k, v in (query or {}).items()
    )
    canonical_query = "&".join(f"{k}={v}" for k, v in query_pairs)

    merged_headers: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    for k, v in (headers or {}).items():
        merged_headers[k.lower().strip()] = " ".join(str(v).strip().split())

    sorted_headers = sorted(merged_headers.items())
    canonical_headers = "".join(f"{k}:{v}\n" for k, v in sorted_headers)
    signed_headers = ";".join(k for k, _ in sorted_headers)

    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )

    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )

    k_date = _hmac_sha256(f"AWS4{secret_access_key}".encode(), date_stamp.encode())
    k_region = _hmac_sha256(k_date, region.encode())
    k_service = _hmac_sha256(k_region, b"s3")
    k_signing = _hmac_sha256(k_service, b"aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()

    auth_header = (
        f"AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    out_headers = dict(merged_headers)
    out_headers["authorization"] = auth_header
    url = f"https://{host}{canonical_uri}"
    if canonical_query:
        url = f"{url}?{canonical_query}"
    return url, out_headers


class R2Client:
    """Minimal pure-Python S3/Cloudflare R2 client over httpx with SigV4 + multipart upload."""

    def __init__(
        self,
        *,
        account_id: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
        region: str = "auto",
        part_size: int = MULTIPART_PART_SIZE,
        max_retries: int = 4,
        retry_delay_s: float = 1.0,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not (account_id and access_key_id and secret_access_key and bucket):
            raise ValueError(
                "R2 credentials incomplete: require account_id, access_key_id, "
                "secret_access_key, and bucket"
            )
        if not _R2_ACCOUNT_ID_RE.fullmatch(account_id):
            raise ValueError("R2 account_id must be a 32-character lowercase hex string")
        self.account_id = account_id
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key
        self.bucket = bucket
        self.region = region
        self.host = f"{account_id}.r2.cloudflarestorage.com"
        self.part_size = part_size
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    @classmethod
    def from_settings(cls, settings: Settings) -> R2Client:
        return cls(
            account_id=settings.r2_account_id,
            access_key_id=settings.r2_access_key_id,
            secret_access_key=(
                settings.r2_secret_access_key.get_secret_value()
                if settings.r2_secret_access_key
                else ""
            ),
            bucket=settings.r2_bucket,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> R2Client:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        key: str,
        *,
        query: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        payload: bytes = b"",
        retry: bool = True,
    ) -> httpx.Response:
        attempts = self.max_retries if retry else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            url, signed_headers = sign_s3_request(
                method=method,
                host=self.host,
                bucket=self.bucket,
                key=key,
                access_key_id=self.access_key_id,
                secret_access_key=self.secret_access_key,
                region=self.region,
                query=query,
                headers=headers,
                payload=payload,
            )
            try:
                resp = self._client.request(
                    method,
                    url,
                    headers=signed_headers,
                    content=payload if payload else None,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise R2Error(f"{method} {key} failed: {exc}") from exc
                time.sleep(self.retry_delay_s * (2**attempt))
                continue

            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                time.sleep(self.retry_delay_s * (2**attempt))
                continue
            return resp
        raise R2Error(f"{method} {key} failed after {attempts} attempts: {last_exc}")

    def head_object(self, key: str) -> int | None:
        """Return the remote object's byte length if it exists, else None."""
        resp = self._request("HEAD", key)
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise R2Error(f"HEAD {key} returned HTTP {resp.status_code}: {resp.text[:200]}")
        return int(resp.headers.get("content-length") or 0)

    def put_object(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        *,
        cache_control: str | None = None,
    ) -> str:
        """Upload a small object in a single PUT request. Returns the ETag."""
        extra_headers: dict[str, str] = {"content-type": content_type}
        if cache_control:
            extra_headers["cache-control"] = cache_control
        resp = self._request("PUT", key, headers=extra_headers, payload=data)
        if resp.status_code not in (200, 201):
            raise R2Error(f"PUT {key} returned HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.headers.get("etag", "")

    def _create_multipart(
        self,
        key: str,
        content_type: str,
        cache_control: str | None = None,
    ) -> str:
        extra_headers: dict[str, str] = {"content-type": content_type}
        if cache_control:
            extra_headers["cache-control"] = cache_control
        resp = self._request("POST", key, query={"uploads": ""}, headers=extra_headers)
        if resp.status_code != 200:
            raise R2Error(
                f"CreateMultipartUpload {key} returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as exc:
            raise R2Error(f"invalid CreateMultipartUpload XML: {exc}") from exc
        upload_id = next(
            (el.text.strip() for el in root.iter() if el.tag.endswith("UploadId") and el.text),
            None,
        )
        if not upload_id:
            raise R2Error(f"CreateMultipartUpload response missing UploadId: {resp.text[:300]}")
        return upload_id

    def _upload_part(self, key: str, upload_id: str, part_number: int, chunk: bytes) -> str:
        resp = self._request(
            "PUT",
            key,
            query={"partNumber": str(part_number), "uploadId": upload_id},
            payload=chunk,
        )
        if resp.status_code != 200:
            raise R2Error(
                f"UploadPart {key} part {part_number} returned HTTP {resp.status_code}: "
                f"{resp.text[:300]}"
            )
        etag = resp.headers.get("etag")
        if not etag:
            raise R2Error(f"UploadPart {key} part {part_number} missing ETag header")
        return etag

    def _complete_multipart(
        self, key: str, upload_id: str, parts: list[tuple[int, str]]
    ) -> None:
        root = ET.Element("CompleteMultipartUpload")
        for num, etag in parts:
            part_el = ET.SubElement(root, "Part")
            ET.SubElement(part_el, "PartNumber").text = str(num)
            ET.SubElement(part_el, "ETag").text = etag
        body = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        resp = self._request(
            "POST",
            key,
            query={"uploadId": upload_id},
            headers={"content-type": "application/xml"},
            payload=body,
        )
        if resp.status_code != 200:
            raise R2Error(
                f"CompleteMultipartUpload {key} returned HTTP {resp.status_code}: "
                f"{resp.text[:300]}"
            )
        if "<Error>" in resp.text:
            raise R2Error(f"CompleteMultipartUpload {key} returned error: {resp.text[:300]}")

    def _abort_multipart(self, key: str, upload_id: str) -> None:
        try:
            self._request("DELETE", key, query={"uploadId": upload_id}, retry=False)
        except Exception as exc:  # noqa: BLE001
            log.warning("AbortMultipartUpload %s (%s) failed: %s", key, upload_id, exc)

    def upload_file(
        self,
        key: str,
        path: Path,
        *,
        content_type: str = "video/mp4",
        cache_control: str | None = CACHE_CONTROL_IMMUTABLE,
        skip_existing: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
        check_paused: Callable[[], None] | None = None,
    ) -> bool:
        """Upload a local file to R2. Returns True if uploaded, False if already present."""
        if check_paused is not None:
            check_paused()
        size = path.stat().st_size
        if skip_existing:
            existing = self.head_object(key)
            if existing is not None and existing == size:
                log.info("R2 object %s already exists (%d bytes), skipping upload", key, size)
                if progress_cb is not None:
                    progress_cb(size, size)
                return False

        if size <= self.part_size:
            if check_paused is not None:
                check_paused()
            if progress_cb is not None:
                progress_cb(0, size)
            self.put_object(
                key,
                path.read_bytes(),
                content_type=content_type,
                cache_control=cache_control,
            )
            if progress_cb is not None:
                progress_cb(size, size)
            return True

        if check_paused is not None:
            check_paused()
        upload_id = self._create_multipart(key, content_type, cache_control=cache_control)
        parts: list[tuple[int, str]] = []
        uploaded_bytes = 0
        if progress_cb is not None:
            progress_cb(0, size)
        try:
            with path.open("rb") as f:
                part_num = 1
                while True:
                    if check_paused is not None:
                        check_paused()
                    chunk = f.read(self.part_size)
                    if not chunk:
                        break
                    etag = self._upload_part(key, upload_id, part_num, chunk)
                    parts.append((part_num, etag))
                    uploaded_bytes += len(chunk)
                    if progress_cb is not None:
                        progress_cb(uploaded_bytes, size)
                    part_num += 1
            if check_paused is not None:
                check_paused()
            self._complete_multipart(key, upload_id, parts)
        except Exception:
            self._abort_multipart(key, upload_id)
            raise
        return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def video_object_key(sha256_hex: str) -> str:
    return f"v/{sha256_hex[:12]}.mp4"


# ---- Catalog & Poster Exporter --------------------------------------------------


def make_slug(title: str | None, year: int | None, title_id: int) -> str:
    base = strip_diacritics(title or "").lower()
    base = _NON_SLUG_RE.sub("-", base).strip("-")
    if not base:
        base = f"movie-{title_id}"
    return f"{base}-{year}" if year else base


def _studio_norm(label: str | None) -> str | None:
    if not label:
        return None
    cleaned = label.strip()
    if not cleaned or cleaned.lower() == "unknown":
        return None
    cleaned = re.sub(r"\s+dub$", "", cleaned, flags=re.IGNORECASE)
    key = _NON_ALNUM_RE.sub("", strip_diacritics(cleaned).lower())
    return key or None


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return _ZERO_WIDTH_RE.sub("", text).strip()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _genres_for_title(conn: sqlite3.Connection, title_id: int, animated: bool) -> list[str]:
    genres: list[str] = []
    seen: set[str] = set()
    if _table_exists(conn, "ref_titles"):
        for row in conn.execute(
            "SELECT genres FROM ref_titles WHERE title_id = ? AND genres IS NOT NULL ORDER BY id",
            (title_id,),
        ):
            for part in str(row["genres"]).split(","):
                g = _clean_text(part)
                if g and g.lower() not in seen:
                    seen.add(g.lower())
                    genres.append(g)
    if not genres and animated:
        genres.append("Animacion")
    return genres


def _cast_for_copy(
    conn: sqlite3.Connection, title_id: int, copy_id: int, studio_label: str | None
) -> list[dict[str, str]]:
    """Return sanitized cast entries [{name, role}] matching a copy's dub studio."""
    cast: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    want = _studio_norm(studio_label)

    if _table_exists(conn, "ref_titles") and _table_exists(conn, "ref_dubs"):
        dub_rows = conn.execute(
            """SELECT rd.id, rd.studio
               FROM ref_dubs rd
               JOIN ref_titles rt ON rt.id = rd.ref_title_id
               WHERE rt.title_id = ?
                 AND EXISTS (
                     SELECT 1 FROM ref_credits rc WHERE rc.dub_id = rd.id AND rc.kind = 'cast'
                 )
               ORDER BY rt.id, rd.position""",
            (title_id,),
        ).fetchall()

        if want:
            matched_dubs = [d for d in dub_rows if _studio_norm(d["studio"]) == want]
        else:
            distinct_studios = {_studio_norm(d["studio"]) for d in dub_rows}
            matched_dubs = dub_rows if len(distinct_studios) == 1 else []

        for d in matched_dubs:
            for c in conn.execute(
                """SELECT name, role FROM ref_credits
                   WHERE dub_id = ? AND kind = 'cast' ORDER BY position""",
                (d["id"],),
            ):
                name = _clean_text(c["name"])
                role = _clean_text(c["role"])
                if not name:
                    continue
                dedup_key = (name.casefold(), role.casefold())
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    cast.append({"name": name, "role": role})

    if not cast and _table_exists(conn, "voice_predictions") and _table_exists(conn, "ref_people"):
        for r in conn.execute(
            """SELECT rp.name
               FROM voice_predictions vp
               JOIN ref_people rp ON rp.id = vp.person_id
               WHERE vp.copy_id = ? AND vp.status IN ('auto', 'accepted')
               ORDER BY vp.prob DESC, vp.id""",
            (copy_id,),
        ):
            name = _clean_text(r["name"])
            if name and (name.casefold(), "") not in seen:
                seen.add((name.casefold(), ""))
                cast.append({"name": name, "role": ""})

    return cast


def _sanitize_poster_url(url: str) -> str:
    if (url.startswith("/posters/") and ".." not in url) or url.startswith(
        "https://image.tmdb.org/"
    ):
        return url
    return ""


def _find_local_poster(
    conn: sqlite3.Connection,
    title_id: int,
    copy_paths: list[Path],
    archive_root: Path | None,
) -> Path | None:
    for cp in copy_paths:
        parent = cp.parent
        for name in _POSTER_NAMES:
            candidate = parent / name
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
    if archive_root and _table_exists(conn, "ref_titles"):
        root = archive_root.resolve()
        for row in conn.execute(
            "SELECT poster FROM ref_titles WHERE title_id = ? AND poster IS NOT NULL ORDER BY id",
            (title_id,),
        ):
            raw = str(row["poster"]).strip()
            if not raw or Path(raw).is_absolute():
                continue
            try:
                candidate = (root / raw).resolve()
            except OSError:
                continue
            if not candidate.is_relative_to(root):
                continue
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
    return None


def _convert_poster_webp(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        if dst.stat().st_mtime >= src.stat().st_mtime:
            return True
    src_resolved = src.resolve()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.stem}.",
            suffix=".webp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-protocol_whitelist",
                "file",
                "-i",
                f"file:{src_resolved}",
                "-vf",
                "scale='min(500,iw)':-2",
                "-c:v",
                "libwebp",
                "-quality",
                "82",
                str(tmp_path.resolve()),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            log.warning(
                "poster webp conversion failed for %s: %s", src, proc.stderr.strip()[:200]
            )
            return False
        tmp_path.replace(dst)
        return True
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def export_catalog(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    out_dir: Path | None = None,
    include_unpublished: bool = False,
    generate_posters: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build (and optionally write) a sanitized static catalog.json matching the web schema."""
    has_published = _table_exists(conn, "published_copies")
    if include_unpublished:
        if has_published:
            sql = """
                SELECT c.id AS copy_id, c.title_id, c.dub_label, c.path,
                       c.width AS src_width, c.height AS src_height,
                       c.duration_s AS src_duration_s, c.size_bytes AS src_size_bytes,
                       c.added_at,
                       pc.r2_key, pc.output_size, pc.output_width, pc.output_height,
                       pc.output_duration_s,
                       t.tmdb_id, t.title_sq, t.title_en, t.original_title, t.year,
                       t.animated, t.poster_url, t.overview, t.created_at, t.default_dub
                FROM copies c
                JOIN titles t ON t.id = c.title_id
                LEFT JOIN published_copies pc ON pc.copy_id = c.id
                WHERE t.kind = 'movie' AND c.health <> 'bad' AND c.needs_trim = 0
                ORDER BY t.id, c.id
            """
        else:
            sql = """
                SELECT c.id AS copy_id, c.title_id, c.dub_label, c.path,
                       c.width AS src_width, c.height AS src_height,
                       c.duration_s AS src_duration_s, c.size_bytes AS src_size_bytes,
                       c.added_at,
                       NULL AS r2_key, NULL AS output_size, NULL AS output_width,
                       NULL AS output_height, NULL AS output_duration_s,
                       t.tmdb_id, t.title_sq, t.title_en, t.original_title, t.year,
                       t.animated, t.poster_url, t.overview, t.created_at, t.default_dub
                FROM copies c
                JOIN titles t ON t.id = c.title_id
                WHERE t.kind = 'movie' AND c.health <> 'bad' AND c.needs_trim = 0
                ORDER BY t.id, c.id
            """
    else:
        if not has_published:
            rows: list[sqlite3.Row] = []
        else:
            sql = """
                SELECT c.id AS copy_id, c.title_id, c.dub_label, c.path,
                       c.width AS src_width, c.height AS src_height,
                       c.duration_s AS src_duration_s, c.size_bytes AS src_size_bytes,
                       c.added_at,
                       pc.r2_key, pc.output_size, pc.output_width, pc.output_height,
                       pc.output_duration_s,
                       t.tmdb_id, t.title_sq, t.title_en, t.original_title, t.year,
                       t.animated, t.poster_url, t.overview, t.created_at, t.default_dub
                FROM published_copies pc
                JOIN copies c ON c.id = pc.copy_id
                JOIN titles t ON t.id = c.title_id
                WHERE t.kind = 'movie' AND c.health <> 'bad'
                ORDER BY t.id, c.id
            """
    if include_unpublished or has_published:
        hidden = get_hidden_titles(conn)
        rows = [r for r in conn.execute(sql) if int(r["title_id"]) not in hidden]

    grouped: dict[int, list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(int(row["title_id"]), []).append(row)

    movies: list[dict[str, Any]] = []
    used_slugs: set[str] = set()

    for title_id, title_rows in grouped.items():
        first = title_rows[0]
        title_sq = _clean_text(first["title_sq"])
        title_en = _clean_text(first["title_en"])
        original_title = _clean_text(first["original_title"]) or title_en
        year = first["year"]
        animated = bool(first["animated"])

        slug = make_slug(title_sq or title_en or original_title, year, title_id)
        if slug in used_slugs:
            slug = f"{slug}-{title_id}"
        used_slugs.add(slug)

        poster = _clean_text(first["poster_url"])
        if out_dir is not None and generate_posters:
            copy_paths = [Path(r["path"]) for r in title_rows if r["path"]]
            local_poster = _find_local_poster(conn, title_id, copy_paths, settings.archive_root)
            if local_poster is not None:
                poster_dst = out_dir / "posters" / f"{title_id}.webp"
                if _convert_poster_webp(local_poster, poster_dst):
                    poster = f"/posters/{title_id}.webp"
        poster = _sanitize_poster_url(poster)

        added_candidates = [int(r["added_at"]) for r in title_rows if r["added_at"] is not None]
        added_at = (
            min(added_candidates)
            if added_candidates
            else int(first["created_at"] or 0)
        )

        dubs: list[dict[str, Any]] = []
        for r in title_rows:
            cid = int(r["copy_id"])
            studio = _clean_text(r["dub_label"]) or "unknown"
            r2_key = r["r2_key"]
            if not r2_key:
                placeholder = hashlib.sha256(f"copy:{cid}".encode()).hexdigest()
                r2_key = video_object_key(placeholder)
            duration_val = r["output_duration_s"]
            if duration_val is None:
                duration_val = r["src_duration_s"]
            width_val = r["output_width"] if r["output_width"] is not None else r["src_width"]
            height_val = r["output_height"] if r["output_height"] is not None else r["src_height"]
            size_val = r["output_size"] if r["output_size"] is not None else r["src_size_bytes"]
            dubs.append(
                {
                    "id": cid,
                    "studio": studio,
                    "key": str(r2_key),
                    "durationS": int(round(float(duration_val or 0.0))),
                    "width": int(width_val) if width_val is not None else None,
                    "height": int(height_val) if height_val is not None else None,
                    "sizeBytes": int(size_val or 0),
                    "cast": _cast_for_copy(conn, title_id, cid, studio),
                    **({"default": True} if r["dub_label"] == first["default_dub"] else {}),
                }
            )

        movies.append(
            {
                "id": title_id,
                "slug": slug,
                "tmdbId": int(first["tmdb_id"]) if first["tmdb_id"] is not None else None,
                "titleSq": title_sq,
                "titleEn": title_en,
                "originalTitle": original_title,
                "year": int(year) if year is not None else None,
                "animated": animated,
                "overview": _clean_text(first["overview"]),
                "genres": _genres_for_title(conn, title_id, animated),
                "poster": poster,
                "addedAt": added_at,
                "dubs": dubs,
            }
        )

    movies.sort(key=lambda m: (-len(m["dubs"]), -(m["year"] or 0), m["id"]))

    generated_at = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    catalog: dict[str, Any] = {
        "version": 1,
        "generatedAt": generated_at,
        "siteUrl": settings.publish_site_url.rstrip("/"),
        "streamBaseUrl": settings.publish_stream_url.rstrip("/"),
        "movies": movies,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "catalog.json"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=out_dir,
                prefix=".catalog.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
            tmp_path.replace(target)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    return catalog


# ---- End-to-End Orchestration ---------------------------------------------------


@dataclass
class PreparedCopy:
    copy_id: int
    title_id: int | None
    title_label: str
    year: int | None
    studio: str
    strategy: Strategy
    tmp_path: Path
    source_size: int
    source_mtime_ns: int
    output_sha256: str
    r2_key: str
    output_size: int
    output_width: int | None
    output_height: int | None
    output_duration_s: float
    plan: CopyPlan | None = None

    def to_payload(self, *, now: bool = False) -> dict[str, Any]:
        return {
            "copy_id": self.copy_id,
            "title_id": self.title_id,
            "title_label": self.title_label,
            "year": self.year,
            "studio": self.studio,
            "strategy": self.strategy,
            "tmp_path": str(self.tmp_path),
            "source_size": self.source_size,
            "source_mtime_ns": self.source_mtime_ns,
            "output_sha256": self.output_sha256,
            "r2_key": self.r2_key,
            "output_size": self.output_size,
            "output_width": self.output_width,
            "output_height": self.output_height,
            "output_duration_s": self.output_duration_s,
            "now": bool(now),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PreparedCopy:
        raw_strat = str(payload.get("strategy") or "c").strip().lower()
        strategy: Strategy = "e" if raw_strat == "e" else "c"
        raw_tid = payload.get("title_id")
        raw_year = payload.get("year")
        raw_w = payload.get("output_width")
        raw_h = payload.get("output_height")
        return cls(
            copy_id=int(payload["copy_id"]),
            title_id=int(raw_tid) if raw_tid is not None else None,
            title_label=str(payload.get("title_label") or f"copy #{payload['copy_id']}"),
            year=int(raw_year) if raw_year is not None else None,
            studio=str(payload.get("studio") or "unknown"),
            strategy=strategy,
            tmp_path=Path(str(payload["tmp_path"])),
            source_size=int(payload["source_size"]),
            source_mtime_ns=int(payload["source_mtime_ns"]),
            output_sha256=str(payload["output_sha256"]),
            r2_key=str(payload["r2_key"]),
            output_size=int(payload["output_size"]),
            output_width=int(raw_w) if raw_w is not None else None,
            output_height=int(raw_h) if raw_h is not None else None,
            output_duration_s=float(payload.get("output_duration_s") or 0.0),
        )


@dataclass
class PublishResult:
    plan: CopyPlan | None
    title_label: str
    year: int | None
    studio: str
    status: Literal["planned", "published", "reused", "skipped", "failed"]
    r2_key: str | None = None
    output_size: int | None = None
    error: str | None = None


def _is_already_published(row: sqlite3.Row, strategy: Strategy) -> bool:
    if row["pub_copy_id"] is None:
        return False
    if row["pub_strategy"] != strategy:
        return False
    path = Path(row["path"])
    if not path.is_file():
        return False
    st = path.stat()
    return (
        int(row["pub_source_size"]) == st.st_size
        and int(row["pub_source_mtime_ns"]) == st.st_mtime_ns
    )


def select_copies(
    conn: sqlite3.Connection,
    *,
    strategy: Strategy = "c",
    title_id: int | None = None,
    limit: int | None = None,
) -> list[sqlite3.Row]:
    """Select unpublished (or changed) movie copies, limiting by distinct movie count."""
    has_pub = _table_exists(conn, "published_copies")
    pub_select = (
        "pc.copy_id AS pub_copy_id, pc.source_size AS pub_source_size, "
        "pc.source_mtime_ns AS pub_source_mtime_ns, pc.strategy AS pub_strategy"
        if has_pub
        else "NULL AS pub_copy_id, NULL AS pub_source_size, "
        "NULL AS pub_source_mtime_ns, NULL AS pub_strategy"
    )
    pub_join = "LEFT JOIN published_copies pc ON pc.copy_id = c.id" if has_pub else ""

    where = ["t.kind = 'movie'"]
    params: list[Any] = []
    if title_id is not None:
        where.append("t.id = ?")
        params.append(title_id)
    else:
        # A copy with a known fault waits for a person to publish it.
        where.append("c.health = 'ok'")
        where.append("c.needs_trim = 0")

    rows = conn.execute(
        f"""SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year,
                   {pub_select}
            FROM copies c
            JOIN titles t ON t.id = c.title_id
            {pub_join}
            WHERE {' AND '.join(where)}
            ORDER BY t.id, c.id""",
        params,
    ).fetchall()

    selected: list[sqlite3.Row] = []
    selected_titles: set[int] = set()
    hidden = get_hidden_titles(conn) if title_id is None else set()
    for row in rows:
        if int(row["title_id"]) in hidden or _is_already_published(row, strategy):
            continue
        tid = int(row["title_id"])
        if limit is not None and tid not in selected_titles and len(selected_titles) >= limit:
            continue
        selected_titles.add(tid)
        selected.append(row)
    return selected


def _run_ffmpeg(
    cmd: list[str],
    *,
    check_paused: Callable[[], None] | None = None,
    duration_s: float = 0.0,
    on_pct: Callable[[int], None] | None = None,
) -> tuple[int, str]:
    if check_paused is None and on_pct is None:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode, proc.stderr or ""

    if check_paused is not None:
        check_paused()

    run_cmd = list(cmd)
    if on_pct is not None and duration_s > 0 and run_cmd and run_cmd[0] == "ffmpeg":
        run_cmd = [run_cmd[0], "-progress", "pipe:1", "-nostats", *run_cmd[1:]]

    import select

    # Errors go to a file: a damaged film prints more than a pipe holds, and ffmpeg would
    # stop and wait for someone to read it.
    errors = tempfile.TemporaryFile()  # noqa: SIM115
    proc = subprocess.Popen(run_cmd, stdout=subprocess.PIPE, stderr=errors, text=True)
    last_pct = -1
    try:
        assert proc.stdout is not None
        while True:
            if check_paused is not None:
                check_paused()
            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    break
                if on_pct is not None and duration_s > 0:
                    key, _, val = line.strip().partition("=")
                    if key in ("out_time_us", "out_time_ms") and val.isdigit():
                        sec = int(val) / 1_000_000.0
                        pct = max(0, min(99, int(round((sec / duration_s) * 100))))
                        if pct > last_pct:
                            last_pct = pct
                            on_pct(pct)
            elif proc.poll() is not None:
                break
        proc.communicate()
        size = errors.seek(0, os.SEEK_END)
        errors.seek(max(0, size - 4096))
        return proc.returncode, errors.read().decode("utf-8", "replace")
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    finally:
        errors.close()


def _report_progress(
    progress_cb: Callable[[dict[str, Any]], None] | None,
    stage: str,
    pct: int | None = None,
    **extra: Any,
) -> None:
    if progress_cb is None:
        return
    payload: dict[str, Any] = {"stage": stage, **extra}
    if pct is not None:
        payload["pct"] = pct
    progress_cb(payload)


def _copy_labels(copy_row: Mapping[str, Any] | sqlite3.Row) -> tuple[str, int | None, str]:
    title_label = (
        _clean_text(_field(copy_row, "title_sq"))
        or _clean_text(_field(copy_row, "title_en"))
        or _clean_text(_field(copy_row, "original_title"))
        or f"title #{_field(copy_row, 'title_id')}"
    )
    year = _field(copy_row, "year")
    studio = _clean_text(_field(copy_row, "dub_label")) or "unknown"
    return title_label, year, studio


def _without_reencode(plan: CopyPlan) -> CopyPlan | None:
    """The same plan with the picture copied as it is; None when it has to be re-encoded."""
    if plan.action != "reencode" or plan.media is None or not plan.media.plays_as_is:
        return None
    codec = (plan.media.audio[plan.audio_stream_pos].codec or "").lower()
    return replace(plan, action="remux" if codec == "aac" else "audio_transcode")


def sweep_tmp(conn: sqlite3.Connection, settings: Settings) -> int:
    """Delete half-made and forgotten encodes: files no upload job is waiting to send.
    One written to in the last ten minutes may belong to a running `aircheck publish`."""
    waiting = {
        r[0]
        for r in conn.execute(
            """SELECT json_extract(payload, '$.tmp_path') FROM jobs
               WHERE type = 'publish_upload' AND status <> 'done' AND status <> 'cancelled'"""
        )
    }
    n = 0
    for f in settings.publish_tmp_dir.glob("copy-*.mp4"):
        if str(f) not in waiting and time.time() - f.stat().st_mtime > 600:
            f.unlink(missing_ok=True)
            n += 1
    if n:
        log.info("publish: removed %d leftover encodes", n)
    return n


def prepare_copy(
    conn: sqlite3.Connection,
    settings: Settings,
    copy_row: Mapping[str, Any] | sqlite3.Row,
    *,
    strategy: Strategy = "c",
    plan: CopyPlan | None = None,
    prober: Callable[[Path], MediaInfo] = probe_media,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    check_paused: Callable[[], None] | None = None,
) -> PreparedCopy | None:
    """Plan, run ffmpeg into publish_tmp_dir, verify MP4, hash, and return PreparedCopy.

    Leaves the verified .mp4 on disk at ``PreparedCopy.tmp_path`` for ``upload_prepared``.
    Returns ``None`` if the copy should be skipped; unlinks the temp file on any error.
    """
    del conn  # kept in signature for symmetry with upload_prepared / publish_copy
    title_label, year, studio = _copy_labels(copy_row)

    if check_paused is not None:
        check_paused()

    copy_plan = plan if plan is not None else plan_copy(copy_row, strategy=strategy, prober=prober)
    if copy_plan.action == "skip":
        return None

    work_dir = settings.publish_tmp_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=work_dir,
        prefix=f"copy-{copy_plan.copy_id}-",
        suffix=".mp4",
        delete=False,
    ) as fh:
        tmp_out = Path(fh.name)

    try:
        src_stat = copy_plan.path.stat()
        if check_paused is not None:
            check_paused()
        stage_name = (
            "remuxing"
            if copy_plan.action == "remux"
            else ("transcoding audio" if copy_plan.action == "audio_transcode" else "encoding")
        )
        _report_progress(progress_cb, stage_name, pct=0)
        src_duration_for_pct = copy_plan.media.duration_s if copy_plan.media else 0.0
        on_pct = (
            (lambda pct: _report_progress(progress_cb, stage_name, pct=pct))
            if progress_cb is not None
            else None
        )
        # The GPU for all of it, then for the encoding only, then the CPU.
        ways = [(False, False)]
        if copy_plan.action == "reencode" and vaapi_available():
            ways.insert(0, (True, False))
            if copy_plan.media is not None and copy_plan.media.plays_as_is:
                ways.insert(0, (True, True))
        for vaapi, hw_decode in ways:
            way = " (vaapi, gpu decode)" if hw_decode else " (vaapi)" if vaapi else ""
            log.info(
                "copy #%d (%s): running %s%s",
                copy_plan.copy_id, title_label, copy_plan.action, way,
            )  # fmt: skip
            rc, stderr = _run_ffmpeg(
                build_ffmpeg_cmd(
                    copy_plan, copy_plan.path, tmp_out, use_vaapi=vaapi, hw_decode=hw_decode
                ),
                check_paused=check_paused,
                duration_s=src_duration_for_pct,
                on_pct=on_pct,
            )
            if rc == 0 or not vaapi:
                break
            log.warning(
                "copy #%d (%s): encode%s failed (rc=%d), trying the next way: %s",
                copy_plan.copy_id, title_label, way, rc, stderr.strip()[-200:],
            )  # fmt: skip
            tmp_out.unlink(missing_ok=True)
            _report_progress(progress_cb, stage_name, pct=0)
        if rc != 0:
            raise PublishError(f"ffmpeg failed (rc={rc}): {stderr.strip()[-400:]}")

        as_is = _without_reencode(copy_plan)
        size = tmp_out.stat().st_size if tmp_out.exists() else 0
        if as_is is not None and size >= src_stat.st_size * REENCODE_KEEP_RATIO:
            log.info(
                "copy #%d (%s): re-encoded to %.0f MB of %.0f MB, keeping the original picture",
                copy_plan.copy_id, title_label, size / 1e6, src_stat.st_size / 1e6,
            )  # fmt: skip
            copy_plan = as_is
            rc, stderr = _run_ffmpeg(
                build_ffmpeg_cmd(copy_plan, copy_plan.path, tmp_out),
                check_paused=check_paused,
                duration_s=src_duration_for_pct,
                on_pct=on_pct,
            )
            if rc != 0:
                raise PublishError(f"ffmpeg failed (rc={rc}): {stderr.strip()[-400:]}")

        if check_paused is not None:
            check_paused()
        _report_progress(progress_cb, "verifying")
        src_duration = copy_plan.media.duration_s if copy_plan.media else 0.0
        check = verify_output(tmp_out, src_duration, prober=prober)
        if not check.ok or check.media is None:
            raise OutputRejected(f"output verification failed: {'; '.join(check.errors)}")

        if check_paused is not None:
            check_paused()
        digest = sha256_file(tmp_out)
        r2_key = video_object_key(digest)
        out_size = tmp_out.stat().st_size
        _report_progress(progress_cb, "prepared", pct=100, total=out_size)
        return PreparedCopy(
            copy_id=copy_plan.copy_id,
            title_id=copy_plan.title_id,
            title_label=title_label,
            year=year,
            studio=studio,
            strategy=strategy,
            tmp_path=tmp_out,
            source_size=src_stat.st_size,
            source_mtime_ns=src_stat.st_mtime_ns,
            output_sha256=digest,
            r2_key=r2_key,
            output_size=out_size,
            output_width=check.media.width,
            output_height=check.media.height,
            output_duration_s=check.media.duration_s,
            plan=copy_plan,
        )
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise


def upload_prepared(
    conn: sqlite3.Connection,
    settings: Settings,
    prepared: PreparedCopy,
    *,
    r2: R2Client | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    check_paused: Callable[[], None] | None = None,
) -> PublishResult:
    """Upload a prepared MP4 to R2, record published_copies, and clean up tmp_path.

    ``prepared.tmp_path`` stays on disk when the upload was paused (``jobs.Defer``) or
    failed, so the next try uploads it without encoding the film again.
    """
    owns_r2 = False
    done = False
    try:
        if check_paused is not None:
            check_paused()
        if r2 is None:
            try:
                r2 = R2Client.from_settings(settings)
                owns_r2 = True
            except ValueError as exc:
                raise PublishError(str(exc)) from exc

        out_size = prepared.output_size

        def _upload_progress(done: int, total: int) -> None:
            pct = int(round((done / total) * 100)) if total > 0 else 100
            _report_progress(progress_cb, "uploading", pct=pct, done=done, total=total)

        _report_progress(progress_cb, "uploading", pct=0, done=0, total=out_size)
        uploaded = r2.upload_file(
            prepared.r2_key,
            prepared.tmp_path,
            content_type="video/mp4",
            cache_control=CACHE_CONTROL_IMMUTABLE,
            progress_cb=_upload_progress,
            check_paused=check_paused,
        )

        with conn:
            conn.execute(
                """INSERT INTO published_copies (
                       copy_id, r2_key, source_size, source_mtime_ns, strategy,
                       output_sha256, output_size, output_width, output_height,
                       output_duration_s, uploaded_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, unixepoch())
                   ON CONFLICT (copy_id) DO UPDATE SET
                       r2_key = excluded.r2_key,
                       source_size = excluded.source_size,
                       source_mtime_ns = excluded.source_mtime_ns,
                       strategy = excluded.strategy,
                       output_sha256 = excluded.output_sha256,
                       output_size = excluded.output_size,
                       output_width = excluded.output_width,
                       output_height = excluded.output_height,
                       output_duration_s = excluded.output_duration_s,
                       uploaded_at = unixepoch()""",
                (
                    prepared.copy_id,
                    prepared.r2_key,
                    prepared.source_size,
                    prepared.source_mtime_ns,
                    prepared.strategy,
                    prepared.output_sha256,
                    out_size,
                    prepared.output_width,
                    prepared.output_height,
                    prepared.output_duration_s,
                ),
            )

        done = True
        _report_progress(progress_cb, "done", pct=100, done=out_size, total=out_size)
        return PublishResult(
            plan=prepared.plan,
            title_label=prepared.title_label,
            year=prepared.year,
            studio=prepared.studio,
            status="published" if uploaded else "reused",
            r2_key=prepared.r2_key,
            output_size=out_size,
        )
    except jobs.Defer:
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("publish upload failed for copy #%d: %s", prepared.copy_id, exc)
        return PublishResult(
            plan=prepared.plan,
            title_label=prepared.title_label,
            year=prepared.year,
            studio=prepared.studio,
            status="failed",
            error=str(exc),
        )
    finally:
        if owns_r2 and r2 is not None:
            r2.close()
        if done:
            prepared.tmp_path.unlink(missing_ok=True)


def publish_copy(
    conn: sqlite3.Connection,
    settings: Settings,
    copy_row: Mapping[str, Any] | sqlite3.Row,
    *,
    r2: R2Client | None = None,
    strategy: Strategy = "c",
    dry_run: bool = False,
    prober: Callable[[Path], MediaInfo] = probe_media,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    check_paused: Callable[[], None] | None = None,
) -> PublishResult:
    """Plan, and (unless dry_run) transcode/remux, verify, upload, and record one copy."""
    title_label, year, studio = _copy_labels(copy_row)

    if check_paused is not None:
        check_paused()

    plan = plan_copy(copy_row, strategy=strategy, prober=prober)
    if plan.action == "skip":
        return PublishResult(
            plan=plan,
            title_label=title_label,
            year=year,
            studio=studio,
            status="skipped",
        )
    if dry_run:
        return PublishResult(
            plan=plan,
            title_label=title_label,
            year=year,
            studio=studio,
            status="planned",
        )

    owns_r2 = False
    if r2 is None:
        try:
            r2 = R2Client.from_settings(settings)
            owns_r2 = True
        except ValueError as exc:
            raise PublishError(str(exc)) from exc

    prepared: PreparedCopy | None = None
    try:
        prepared = prepare_copy(
            conn,
            settings,
            copy_row,
            strategy=strategy,
            plan=plan,
            prober=prober,
            progress_cb=progress_cb,
            check_paused=check_paused,
        )
        if prepared is None:
            return PublishResult(
                plan=plan,
                title_label=title_label,
                year=year,
                studio=studio,
                status="skipped",
            )
        return upload_prepared(
            conn,
            settings,
            prepared,
            r2=r2,
            progress_cb=progress_cb,
            check_paused=check_paused,
        )
    except Exception as exc:  # noqa: BLE001
        log.error("publish failed for copy #%d: %s", plan.copy_id, exc)
        return PublishResult(
            plan=plan,
            title_label=title_label,
            year=year,
            studio=studio,
            status="failed",
            error=str(exc),
        )
    finally:
        if prepared is not None:  # nothing comes back for it here
            prepared.tmp_path.unlink(missing_ok=True)
        if owns_r2 and r2 is not None:
            r2.close()


# ---- Runtime State, Storage Cap & Scheduling ------------------------------------


def _get_state(conn: sqlite3.Connection, key: str) -> str | None:
    try:
        row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:  # before migration 007
        return None
    return str(row[0]) if row and row[0] is not None else None


def _set_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute(
            """INSERT INTO app_state (key, value) VALUES (?, ?)
               ON CONFLICT (key) DO UPDATE SET value = excluded.value,
                   updated_at = unixepoch()""",
            (key, value),
        )


def is_paused(conn: sqlite3.Connection) -> bool:
    return _get_state(conn, PAUSED_KEY) == "1"


def pause(conn: sqlite3.Connection) -> None:
    _set_state(conn, PAUSED_KEY, "1")


def wake_deferred(conn: sqlite3.Connection) -> int:
    with conn:
        return conn.execute(
            """UPDATE jobs SET run_after = unixepoch(), updated_at = unixepoch()
               WHERE type IN ('publish', 'publish_upload')
                 AND status = 'queued' AND run_after > unixepoch()"""
        ).rowcount


def resume(conn: sqlite3.Connection) -> int:
    """Clear the publish pause flag and wake any deferred publish jobs."""
    with conn:
        conn.execute(
            """INSERT INTO app_state (key, value) VALUES (?, '0')
               ON CONFLICT (key) DO UPDATE SET value = '0', updated_at = unixepoch()""",
            (PAUSED_KEY,),
        )
        return conn.execute(
            """UPDATE jobs SET run_after = unixepoch(), updated_at = unixepoch()
               WHERE type IN ('publish', 'publish_upload')
                 AND status = 'queued' AND run_after > unixepoch()"""
        ).rowcount


def is_auto(conn: sqlite3.Connection) -> bool:
    return _get_state(conn, AUTO_KEY) == "1"


def set_auto(conn: sqlite3.Connection, enabled: bool) -> bool:
    _set_state(conn, AUTO_KEY, "1" if enabled else "0")
    return bool(enabled)


def get_hidden_titles(conn: sqlite3.Connection) -> set[int]:
    """Title ids kept off the site; their uploads stay in storage."""
    raw = _get_state(conn, HIDDEN_KEY) or ""
    return {int(part) for part in raw.split(",") if part.strip()}


def set_hidden_titles(conn: sqlite3.Connection, title_ids: set[int]) -> None:
    _set_state(conn, HIDDEN_KEY, ",".join(str(i) for i in sorted(title_ids)))


def get_strategy(conn: sqlite3.Connection) -> Strategy:
    val = (_get_state(conn, STRATEGY_KEY) or "c").strip().lower()
    return "e" if val == "e" else "c"


def set_strategy(conn: sqlite3.Connection, strategy: str) -> Strategy:
    val = strategy.strip().lower()
    if val not in ("c", "e"):
        raise ValueError(f"unsupported strategy {strategy!r}; expected 'c' or 'e'")
    strat: Strategy = "e" if val == "e" else "c"
    _set_state(conn, STRATEGY_KEY, strat)
    return strat


def get_max_gb(conn: sqlite3.Connection) -> float:
    raw = _get_state(conn, MAX_GB_KEY)
    if raw is None or not raw.strip():
        return DEFAULT_MAX_GB
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_MAX_GB
    return val if math.isfinite(val) and val >= 0 else DEFAULT_MAX_GB


def set_max_gb(conn: sqlite3.Connection, max_gb: float) -> float:
    val = float(max_gb)
    if not math.isfinite(val) or val < 0:
        raise ValueError("max storage GB must be a non-negative number")
    prev = get_max_gb(conn)
    formatted = f"{val:.3f}".rstrip("0").rstrip(".") or "0"
    _set_state(conn, MAX_GB_KEY, formatted)
    if val > prev and not is_paused(conn):
        wake_deferred(conn)
    return val


def total_published_bytes(conn: sqlite3.Connection) -> int:
    if not _table_exists(conn, "published_copies"):
        return 0
    row = conn.execute("SELECT coalesce(SUM(output_size), 0) FROM published_copies").fetchone()
    return int(row[0]) if row else 0


def max_bytes(max_gb: float) -> int:
    return int(round(max(0.0, float(max_gb)) * 1_000_000_000))


def over_storage_cap(conn: sqlite3.Connection, max_gb: float | None = None) -> bool:
    cap = get_max_gb(conn) if max_gb is None else float(max_gb)
    if cap <= 0:
        return True
    return total_published_bytes(conn) >= max_bytes(cap)


def format_progress(progress: Mapping[str, Any] | None) -> str:
    if not progress:
        return ""
    stage = str(progress.get("stage") or "").strip()
    pct = progress.get("pct")
    reason = str(progress.get("reason") or "").strip()
    if stage == "uploading" and pct is not None:
        return f"uploading {int(pct)}%"
    if stage and pct is not None and stage not in ("done", "capped", "skipped"):
        return f"{stage} {int(pct)}%"
    if reason:
        return f"{stage}: {reason}" if stage else reason
    return stage


def queue_copy(
    conn: sqlite3.Connection,
    copy_id: int,
    *,
    strategy: Strategy | None = None,
    now: bool = True,
) -> int | None:
    """Enqueue a single copy for publishing unless already queued/running."""
    cid = int(copy_id)
    if jobs.pending(conn, "publish", "copy_id", cid) or jobs.pending(
        conn, "publish_upload", "copy_id", cid
    ):
        return None
    strat = strategy or get_strategy(conn)
    return jobs.enqueue(
        conn,
        "publish",
        {"copy_id": cid, "strategy": strat, "now": bool(now)},
    )


def queue_batch(
    conn: sqlite3.Connection,
    count: int,
    *,
    strategy: Strategy | None = None,
    now: bool = True,
) -> list[int]:
    """Enqueue up to `count` unpublished eligible movie copies."""
    if count <= 0:
        return []
    strat = strategy or get_strategy(conn)
    candidates = select_copies(conn, strategy=strat)
    queued_ids: list[int] = []
    for row in candidates:
        if len(queued_ids) >= count:
            break
        cid = int(row["id"])
        jid = queue_copy(conn, cid, strategy=strat, now=now)
        if jid is not None:
            queued_ids.append(jid)
    return queued_ids


def clear_queue(conn: sqlite3.Connection) -> int:
    """Cancel all queued publish & publish_upload jobs and clean up queued temp files."""
    upload_rows = conn.execute(
        "SELECT payload FROM jobs WHERE type = 'publish_upload' AND status = 'queued'"
    ).fetchall()
    with conn:
        cancelled = conn.execute(
            """UPDATE jobs SET status = 'cancelled', updated_at = unixepoch()
               WHERE type IN ('publish', 'publish_upload') AND status = 'queued'"""
        ).rowcount
    for row in upload_rows:
        try:
            payload = json.loads(row["payload"] or "{}")
            tmp_raw = payload.get("tmp_path")
            if tmp_raw:
                Path(str(tmp_raw)).unlink(missing_ok=True)
        except (ValueError, OSError):
            pass
    return cancelled


def maybe_enqueue_auto(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> int | None:
    """Enqueue one unpublished movie copy (now=False) when overnight auto-publish is active."""
    if not is_auto(conn) or is_paused(conn):
        return None

    from .services import next_publish_start

    if next_publish_start(settings, now=now) is not None:
        return None

    if over_storage_cap(conn):
        return None

    busy = conn.execute(
        """SELECT 1 FROM jobs
           WHERE ((type = 'publish' AND status IN ('queued', 'running'))
                  OR (type = 'publish_upload' AND status = 'queued'))
             AND id IS NOT ?
           LIMIT 1""",
        (jobs.current_job(),),
    ).fetchone()
    if busy is not None:
        return None

    strategy = get_strategy(conn)
    skip_copies = {
        int(r[0])
        for r in conn.execute(
            """SELECT DISTINCT json_extract(payload, '$.copy_id')
               FROM jobs
               WHERE ((type IN ('publish', 'publish_upload') AND status = 'failed')
                      OR (type = 'publish_upload' AND status IN ('queued', 'running')))
                 AND json_extract(payload, '$.copy_id') IS NOT NULL
                 AND id IS NOT ?""",
            (jobs.current_job(),),
        )
    }
    for row in select_copies(conn, strategy=strategy):
        cid = int(row["id"])
        if cid in skip_copies:
            continue
        return jobs.enqueue(
            conn,
            "publish",
            {"copy_id": cid, "strategy": strategy, "now": False},
        )
    return None


def summary(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    """The overview's few numbers and running jobs, without dashboard()'s row per copy."""
    from .services import next_publish_start

    films, published = conn.execute(
        """SELECT count(DISTINCT c.title_id),
                  count(DISTINCT CASE WHEN pc.copy_id IS NOT NULL THEN c.title_id END)
           FROM copies c JOIN titles t ON t.id = c.title_id
           LEFT JOIN published_copies pc ON pc.copy_id = c.id
           WHERE t.kind = 'movie'
             AND ((c.health <> 'bad' AND c.needs_trim = 0) OR pc.copy_id IS NOT NULL)"""
    ).fetchone()
    running = []
    for j in conn.execute(
        """SELECT j.type, j.progress, j.started_at, c.id AS copy_id,
                  t.title_sq, t.title_en, t.original_title
           FROM jobs j LEFT JOIN copies c ON c.id = json_extract(j.payload, '$.copy_id')
           LEFT JOIN titles t ON t.id = c.title_id
           WHERE j.status = 'running' AND j.type IN ('publish', 'publish_upload')
           ORDER BY j.type, j.id"""
    ):
        try:
            pct = json.loads(j["progress"] or "{}").get("pct")
        except ValueError:
            pct = None
        running.append(
            {
                "copy_id": j["copy_id"],
                "title": j["title_sq"] or j["title_en"] or j["original_title"] or "A deleted copy",
                "stage": "Uploading" if j["type"] == "publish_upload" else "Encoding",
                "pct": None if pct is None else max(0, min(100, int(pct))),
                "started_at": j["started_at"],
            }
        )
    queued = conn.execute(
        """SELECT count(*) FROM jobs
           WHERE status = 'queued' AND type IN ('publish', 'publish_upload')"""
    ).fetchone()[0]
    max_gb = get_max_gb(conn)
    return {
        "films": films,
        "published": published,
        "running": running,
        "queued": queued,
        "used_gb": total_published_bytes(conn) / 1e9,
        "max_gb": max_gb,
        "over_cap": over_storage_cap(conn, max_gb),
        "paused": is_paused(conn),
        "auto": is_auto(conn),
        "next_window": next_publish_start(settings),
    }


def dashboard(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    filter_mode: str = "all",
    q: str = "",
    sort: str = "status",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build summary metrics and filterable movie-copy rows for the /publish UI."""
    from .services import next_publish_start

    mode = filter_mode if filter_mode in ("all", "unpublished", "published") else "all"
    has_pub = _table_exists(conn, "published_copies")

    pub_cols = (
        "pc.r2_key, pc.output_size, pc.output_width, pc.output_height, "
        "pc.strategy AS pub_strategy, pc.uploaded_at"
        if has_pub
        else "NULL AS r2_key, NULL AS output_size, NULL AS output_width, "
        "NULL AS output_height, NULL AS pub_strategy, NULL AS uploaded_at"
    )
    pub_join = "LEFT JOIN published_copies pc ON pc.copy_id = c.id" if has_pub else ""

    raw_rows = conn.execute(
        f"""SELECT c.id AS copy_id, c.title_id, c.dub_label, c.width, c.height,
                   c.size_bytes, c.health, c.needs_trim, c.path,
                   t.title_sq, t.title_en, t.original_title, t.year,
                   {pub_cols}
            FROM copies c
            JOIN titles t ON t.id = c.title_id
            {pub_join}
            WHERE t.kind = 'movie'
              AND ((c.health <> 'bad' AND c.needs_trim = 0)
                   OR {'pc.copy_id IS NOT NULL' if has_pub else '0'})
            ORDER BY t.id, c.id"""
    ).fetchall()

    # Deterministic slugs matching export_catalog.
    slug_by_title: dict[int, str] = {}
    used_slugs: set[str] = set()
    for r in raw_rows:
        tid = int(r["title_id"])
        if tid in slug_by_title:
            continue
        title_sq = _clean_text(r["title_sq"])
        title_en = _clean_text(r["title_en"])
        original_title = _clean_text(r["original_title"])
        slug = make_slug(title_sq or title_en or original_title, r["year"], tid)
        if slug in used_slugs:
            slug = f"{slug}-{tid}"
        used_slugs.add(slug)
        slug_by_title[tid] = slug

    # Active & recent failed publish/publish_upload jobs keyed by copy_id.
    jobs_by_copy: dict[int, dict[str, Any]] = {}
    running_encode: dict[str, Any] | None = None
    running_upload: dict[str, Any] | None = None
    queued_encode_count = 0
    queued_upload_count = 0
    failed_count = 0
    job_rows = conn.execute(
        """SELECT id, type, status, payload, progress, run_after, started_at, last_error
           FROM jobs
           WHERE type IN ('publish', 'publish_upload')
             AND status IN ('running', 'queued', 'failed')
           ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END,
                    CASE type WHEN 'publish_upload' THEN 0 ELSE 1 END,
                    id DESC"""
    ).fetchall()
    copy_titles = {
        int(r["copy_id"]): (
            _clean_text(r["title_sq"])
            or _clean_text(r["title_en"])
            or _clean_text(r["original_title"])
            or f"Copy #{r['copy_id']}"
        )
        for r in raw_rows
    }
    for j in job_rows:
        jtype = str(j["type"])
        if j["status"] == "queued":
            if jtype == "publish_upload":
                queued_upload_count += 1
            else:
                queued_encode_count += 1
        elif j["status"] == "failed":
            failed_count += 1
        try:
            payload = json.loads(j["payload"] or "{}")
        except ValueError:
            payload = {}
        try:
            prog = json.loads(j["progress"]) if j["progress"] else None
        except ValueError:
            prog = None
        cid = payload.get("copy_id")
        progress_text = format_progress(prog)
        if not progress_text and j["status"] == "queued" and jtype == "publish_upload":
            progress_text = "ready to upload"
        info = {
            "id": int(j["id"]),
            "type": jtype,
            "copy_id": int(cid) if cid is not None else None,
            "status": str(j["status"]),
            "run_after": int(j["run_after"] or 0),
            "started_at": int(j["started_at"]) if j["started_at"] else None,
            "progress": prog,
            "progress_text": progress_text,
            "last_error": j["last_error"],
        }
        if j["status"] == "running":
            title = copy_titles.get(int(cid), f"Copy #{cid}") if cid is not None else ""
            if jtype == "publish_upload" and running_upload is None:
                running_upload = {**info, "title": title, "stage_label": "Uploading now"}
            elif jtype == "publish" and running_encode is None:
                running_encode = {**info, "title": title, "stage_label": "Encoding now"}
        if cid is not None and int(cid) not in jobs_by_copy:
            jobs_by_copy[int(cid)] = info

    running_jobs = [rj for rj in (running_upload, running_encode) if rj is not None]
    running_job = running_upload or running_encode
    queued_count = queued_encode_count + queued_upload_count

    site_base = settings.publish_site_url.rstrip("/")
    needle = fold(q.strip())

    published_movie_ids: set[int] = set()
    published_copy_count = 0
    all_movie_ids: set[int] = set()
    items: list[dict[str, Any]] = []

    for r in raw_rows:
        cid = int(r["copy_id"])
        tid = int(r["title_id"])
        all_movie_ids.add(tid)
        is_pub = r["r2_key"] is not None
        if is_pub:
            published_movie_ids.add(tid)
            published_copy_count += 1

        title_sq = _clean_text(r["title_sq"])
        title_en = _clean_text(r["title_en"])
        original_title = _clean_text(r["original_title"])
        studio = _clean_text(r["dub_label"]) or "unknown"
        year = r["year"]
        slug = slug_by_title[tid]
        jinfo = jobs_by_copy.get(cid)

        if jinfo and jinfo["status"] == "running":
            status = "running"
        elif jinfo and jinfo["status"] == "queued":
            status = "queued"
        elif is_pub:
            status = "published"
        elif jinfo and jinfo["status"] == "failed":
            status = "failed"
        else:
            status = "unpublished"

        if mode == "published" and not is_pub:
            continue
        if mode == "unpublished" and is_pub:
            continue

        if needle:
            haystack = fold(
                " ".join(str(x) for x in (title_sq, title_en, original_title, studio, year or ""))
            )
            if needle not in haystack:
                continue

        height = r["output_height"] if is_pub and r["output_height"] else r["height"]
        width = r["output_width"] if is_pub and r["output_width"] else r["width"]
        resolution = f"{int(height)}p" if height else (f"{int(width)}w" if width else "")

        items.append(
            {
                "copy_id": cid,
                "title_id": tid,
                "title_sq": title_sq,
                "title_en": title_en,
                "display_title": title_sq or title_en or original_title or f"Movie #{tid}",
                "year": year,
                "studio": studio,
                "resolution": resolution,
                "size_bytes": int(r["size_bytes"] or 0),
                "published": is_pub,
                "r2_key": r["r2_key"],
                "output_size": int(r["output_size"]) if r["output_size"] is not None else None,
                "pub_strategy": r["pub_strategy"],
                "uploaded_at": r["uploaded_at"],
                "slug": slug,
                "public_url": f"{site_base}/movie/{slug}/",
                "status": status,
                "job": jinfo,
            }
        )

    status_rank = {"running": 0, "queued": 1, "failed": 2, "unpublished": 3, "published": 4}
    first = {
        "title": lambda x: 0,
        "year": lambda x: x["year"] or 9999,
        "size": lambda x: -x["size_bytes"],
    }.get(sort, lambda x: status_rank.get(x["status"], 9))
    items.sort(key=lambda x: (first(x), fold(x["display_title"]), x["copy_id"]))

    total_bytes = total_published_bytes(conn)
    used_gb = total_bytes / 1e9
    max_gb = get_max_gb(conn)
    cap_pct = min(100.0, (used_gb / max_gb) * 100.0) if max_gb > 0 else 100.0
    next_win = next_publish_start(settings, now=now)
    window_text = f"{settings.publish_window_start:02d}:00–{settings.publish_window_end:02d}:00"

    return {
        "stats": {
            "published_movies": len(published_movie_ids),
            "published_copies": published_copy_count,
            "total_movies": len(all_movie_ids),
            "total_copies": len(raw_rows),
            "unpublished_copies": len(raw_rows) - published_copy_count,
            "total_bytes": total_bytes,
            "used_gb": used_gb,
            "max_gb": max_gb,
            "cap_pct": cap_pct,
            "est_monthly_usd": used_gb * R2_PRICE_PER_GB_MONTH,
            "max_monthly_usd": max_gb * R2_PRICE_PER_GB_MONTH,
            "over_cap": over_storage_cap(conn, max_gb),
            "paused": is_paused(conn),
            "auto": is_auto(conn),
            "strategy": get_strategy(conn),
            "running_job": running_job,
            "running_encode": running_encode,
            "running_upload": running_upload,
            "running_jobs": running_jobs,
            "queued_count": queued_count,
            "queued_encode_count": queued_encode_count,
            "queued_upload_count": queued_upload_count,
            "failed_count": failed_count,
            "window_open": next_win is None,
            "window_text": window_text,
            "next_window_ts": next_win,
            "out_dir": str(settings.publish_out_dir) if settings.publish_out_dir else None,
        },
        "items": items,
        "filter": mode,
        "q": q,
    }
