"""Continuous channel watch: stream a channel 24/7 on a dedicated source and detect
movies visually without relying on an EPG.

How it works:
1. Capture: each enabled watch runs `recorder.Capture` on its source into 60 s `.ts`
   segments under `scratch/watch/<watch_id>/segments/`, keeping a rolling buffer.
   The source is marked `watch_only = 1` so scheduled EPG recordings leave its tuner
   connection untouched.
2. Probe: every `probe_interval_s` (default 5 min), up to 6 diverse, detailed frames
   from the latest completed segments are stitched into a 3x2 JPEG contact sheet and
   sent to a multimodal vision model (Gemini). Visual recognition works regardless of
   dubbing language and ignores channel watermarks.
3. State machine: each probe is resolved against TMDB (`matcher.py`) and checked with
   `wanted.py`. Single-probe glitches and commercial breaks (up to `MAX_AD_BREAK_S`)
   do not split a film. When a film finishes (either after a confirmed switch to
   another programme or a long gap), boundary segments are scanned for black frames to
   refine the cut. If the film ran at least `MIN_MOVIE_S`, was not joined mid-stream,
   and is wanted, its segments (with padding) are joined and queued for ingest.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from . import jobs, openai_auth, recorder, streams
from .channels import same_channel
from .config import Settings
from .ingest import safe_name, sidecar_path
from .matcher import Matcher, Query
from .normalize import normalize
from .tmdb import Tmdb, client_from_settings
from .wanted import why_not_wanted

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

MIN_MOVIE_S = 45 * 60  # continuous run required to auto-record as a film
MIN_SEEN_S = 15 * 60  # measured run needed before `possible_run_s` may stand in for it
MAX_AD_BREAK_S = 15 * 60  # promo/unknown gap tolerated inside one movie
PAD_BEFORE_S = 180  # padding added before detected start when exporting
PAD_AFTER_S = 180  # padding added after detected end when exporting
WIDEN_S = 35 * 60  # how far an export may reach past a guessed boundary (see export_span)
REACH_BACK_S = 50 * 60  # the same before a start: some films are recognised only then
SAME_PICTURES = 3  # continuity matches that make up for a title read with medium confidence
# A film that seems over is saved only once it can no longer be reopened (WIDEN_S after its
# end), plus the time a late probe may take.
EXPORT_AFTER_S = WIDEN_S + 10 * 60
EXPORT_RETRY_S = 10 * 60  # wait after an export that failed
EXPORT_TRIES = 3
SERIES_MAX_S = 110 * 60  # how long "an episode of X" still counts as the saved film "X: …"
JOINED_MID_WINDOW_S = 6 * 60  # airing starting this soon after capture boot = mid-stream
SHEET_KEEP_S = 48 * 3600  # keep contact-sheet JPEGs for inspection
FRAME_MIN_DETAIL = 8.0  # std below this is flat (black/fade)
TILE_W, TILE_H = 320, 180  # 3x2 grid ~968x368 (~45 KB); token budget is set by mediaResolution
# Stuck-unknown verification looks back over every buffered segment since the last
# identified programme: regular probes only see the latest 1-2 minutes of each 3-10 min
# interval, so a short title card usually airs unseen between two probes.
UNKNOWN_LOOKBACK_SEGS = 10  # cap; keeps the start of the stretch (title cards) + the latest
UNKNOWN_VERIFY_FRAMES = 16  # 4x4 sheet for the stronger verifier
UNKNOWN_VERIFY_TEXT_SLOTS = 6  # tiles reserved for title-card / credits-like frames
UNKNOWN_VERIFY_PER_SEG = 12  # candidate frames per 60 s segment (one every ~5 s)
TEXT_MIN_SCORE = 0.15  # share of rows dense with sharp edges (on-screen text)
TEXT_DUP_DIST = 0.03  # edge maps closer than this show the same card
UNKNOWN_STRETCH_NOTE = (
    "Note: these frames are sampled from the last several minutes of the channel, in "
    "chronological order, covering a stretch the regular check could not identify. The "
    "earliest frames may still belong to the previous programme; identify the programme "
    "shown in the LATER frames. A title card or credits among them is the strongest "
    "evidence: use the names in the credits (writers, voices, studio) to tell which "
    "production of a well-known story this is."
)
CRUISE_WANTED_S = 20 * 60  # probe spacing while cruising inside a confirmed wanted film
CRUISE_SKIP_S = 25 * 60  # probe spacing inside a confirmed unwanted or mid-stream film
CONFIRM_S = 180  # fast follow-up when confirming a possible switch or ad break
TIGHTEN_AFTER_S = 75 * 60  # tighten back to base interval near a wanted film's end
CONTINUITY_WINDOW_S = 65 * 60  # supply active-film context during first 65 min of a film
IDLE_BACKOFF_S = 10 * 60  # relax slightly during long non-movie stretches
# An "unknown" probe inside an open film is compared with the film's last identifying
# sheet ("same programme?"). A confident yes keeps the film open without counting as an
# identification. Capped so a sequel with the same characters can't merge into it.
CONTINUITY_MAX_RUN_S = 150 * 60
CONTINUITY_SHEET_W = 968  # both halves are scaled to this width before stacking
# A stretch nobody identified is listed on /watch for a look by hand when a whole film
# could have aired in it (see flag_unknown).
UNKNOWN_MIN_SEEN_S = 20 * 60  # from its first unidentified probe to its last
UNKNOWN_MIN_RUN_S = 40 * 60  # between the programmes identified before and after it
UNKNOWN_MAX_RUN_S = 3 * 3600  # list it by then, while its start is still buffered
VALID_KINDS = ("movie", "episode", "promo", "blank", "unknown")
VALID_CONF = ("high", "medium", "low")

PROMPT = """\
These are chronological frames sampled from a single live TV broadcast channel.
The audio may be dubbed into another language; ignore any channel logo or
watermark in the corners (e.g. kids channel bugs, HD badges).

Identify what is currently airing and return JSON matching the schema:
- kind:
  - "movie" for a feature film (including animated films)
  - "episode" for a TV series / cartoon show episode
  - "promo" for commercials, channel idents, bumpers, trailers, or "coming up next" slates
  - "blank" for black screens, color bars, or "no signal" stand-in cards
  - "unknown" if the frames do not give enough visual evidence
- title: the ORIGINAL English title (or original international title if non-English) of the
  movie or TV series, or null for promo/blank/unknown.
- year: integer release year of that specific movie (or series start year), or null if unsure.
  Be careful to distinguish original films from sequels, prequels, and remakes using
  the specific characters, costumes, scenes, and 2D vs 3D animation style.
- animated: true if the picture itself is drawn, stop-motion or fully computer-animated;
  false for live action, also when animated characters appear among real people.
- confidence: "high", "medium", or "low".
  ONLY use "high" when unmistakable character designs, art style, or on-screen title/credits
  clearly identify a specific known film or show. These channels frequently air European,
  Russian, and Asian 2D animated films as well as obscure direct-to-video cartoons—do NOT
  guess famous Disney or DreamWorks features when the character designs do not truly match;
  use "low" or kind "unknown" instead. Read any visible title card or credits text carefully.
- is_credits: true if any frame shows an opening title card or closing credits.
- reasoning: 1-2 short sentences describing the visual cues (characters, setting, art style,
  or visible text) that identify it.
"""

CONTINUITY_PROMPT = """\
These frames come from one live TV broadcast channel. Ignore any channel logo or
watermark in the corners.
- The TOP half (above the white bar) shows frames the channel aired a few minutes ago,
  from a programme identified then.
- The BOTTOM half shows frames airing now.

Decide whether the BOTTOM frames are still the SAME programme as the TOP frames: the same
production, with the same characters, character designs and art style, possibly in a
later scene. Answer same=false if the bottom shows a different film or show (even a
similar-looking one), commercials, channel idents or bumpers, a blank screen, or the
opening title card of a new programme. Closing credits of the top programme count as the
same programme.

Return JSON matching the schema:
- same: true or false.
- confidence: "high", "medium", or "low".
- reasoning: 1 short sentence naming the cues you compared.
"""

CONTINUITY_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "same": {"type": "BOOLEAN"},
        "confidence": {"type": "STRING", "enum": list(VALID_CONF)},
        "reasoning": {"type": "STRING"},
    },
    "required": ["same", "confidence", "reasoning"],
}

OPENAI_CONTINUITY_SCHEMA = {
    "type": "object",
    "properties": {
        "same": {"type": "boolean"},
        "confidence": {"type": "string", "enum": list(VALID_CONF)},
        "reasoning": {"type": "string"},
    },
    "required": ["same", "confidence", "reasoning"],
    "additionalProperties": False,
}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "kind": {"type": "STRING", "enum": list(VALID_KINDS)},
        "title": {"type": "STRING", "nullable": True},
        "year": {"type": "INTEGER", "nullable": True},
        "animated": {"type": "BOOLEAN", "nullable": True},
        "confidence": {"type": "STRING", "enum": list(VALID_CONF)},
        "is_credits": {"type": "BOOLEAN"},
        "reasoning": {"type": "STRING"},
    },
    "required": ["kind", "confidence", "is_credits", "reasoning"],
}

OPENAI_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": list(VALID_KINDS)},
        "title": {"type": ["string", "null"]},
        "year": {"type": ["integer", "null"]},
        "animated": {"type": ["boolean", "null"]},
        "confidence": {"type": "string", "enum": list(VALID_CONF)},
        "is_credits": {"type": "boolean"},
        "reasoning": {"type": "string"},
    },
    "required": [
        "kind", "title", "year", "animated", "confidence", "is_credits", "reasoning",
    ],  # fmt: skip
    "additionalProperties": False,
}


@dataclass
class ProbeResult:
    kind: str  # movie | episode | promo | blank | unknown
    title: str | None = None
    year: int | None = None
    confidence: str = "low"
    is_credits: bool = False
    reasoning: str = ""
    tmdb_id: int | None = None
    title_id: int | None = None
    resolved_title: str | None = None
    resolved_year: int | None = None
    wanted: bool | None = None
    wanted_reason: str | None = None
    sheet_path: Path | None = None
    raw_json: str = ""
    animated: bool | None = None  # what the model saw, to tell films of one name apart
    continues: bool = False  # the continuity check matched these frames to the open film
    renames: bool = False  # the same, but this reading knows the film's title better


@dataclass
class ContinuityResult:
    same: bool
    confidence: str = "low"
    reasoning: str = ""


def parse_continuity_json(raw: str) -> ContinuityResult:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    data = json.loads(cleaned)
    conf = str(data.get("confidence") or "low").casefold().strip()
    return ContinuityResult(
        same=data.get("same") is True,
        confidence=conf if conf in VALID_CONF else "low",
        reasoning=str(data.get("reasoning") or "").strip(),
    )


FrameDetector = Callable[[Path], ProbeResult]


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return slug[:48] or "watch"


# ---- keyframes & contact sheet --------------------------------------------------------


def _thumb_vec(path: Path) -> np.ndarray | None:
    """Tiny 64x36 greyscale vector for detail + diversity scoring."""
    try:
        out = subprocess.run(
            [FFMPEG, "-nostdin", "-v", "quiet", "-i", str(path),
             "-vf", "scale=64:36,format=gray", "-frames:v", "1", "-f", "rawvideo", "-"],
            capture_output=True, timeout=15,
        ).stdout  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        return None
    if len(out) < 64 * 36:
        return None
    return np.frombuffer(out[: 64 * 36], dtype=np.uint8).astype(np.float32)


def _text_features(path: Path) -> tuple[float, np.ndarray] | None:
    """(text score, coarse edge map) for one frame. On-screen text — title cards and
    credits — gives many rows packed with sharp vertical strokes; the edge map tells two
    different cards over the same background apart, which the 64x36 thumbnail cannot."""
    try:
        out = subprocess.run(
            [FFMPEG, "-nostdin", "-v", "quiet", "-i", str(path),
             "-vf", "scale=320:180,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"],
            capture_output=True, timeout=15,
        ).stdout  # fmt: skip
    except (subprocess.SubprocessError, OSError):
        return None
    n = 320 * 180 * 3
    if len(out) < n:
        return None
    a = np.frombuffer(out[:n], dtype=np.uint8).astype(np.float32).reshape(180, 320, 3)
    a = a[18:-18, 32:-32]  # drop the borders, where channel logos sit
    # Strongest step in any colour channel: yellow credits over a pale sky barely differ
    # in grey but differ sharply in blue.
    grad = np.abs(np.diff(a, axis=1)).max(axis=2)
    edges = (grad > 60).astype(np.float32)[:, :255]
    score = float((edges.sum(axis=1) > 25).mean())
    return score, edges.reshape(36, 4, 51, 5).mean(axis=(1, 3))


def _select_text(paths: list[Path], k: int) -> list[Path]:
    """Up to k text-like frames, highest score first, skipping repeats of the same card."""
    feats = [(p, f) for p in paths if (f := _text_features(p)) is not None]
    feats = [(p, f) for p, f in feats if f[0] >= TEXT_MIN_SCORE]
    feats.sort(key=lambda x: x[1][0], reverse=True)
    picked: list[tuple[Path, np.ndarray]] = []
    for p, (_, emap) in feats:
        if len(picked) >= k:
            break
        if all(float(np.abs(emap - q).mean()) >= TEXT_DUP_DIST for _, q in picked):
            picked.append((p, emap))
    return [p for p, _ in picked]


def _select_diverse(cands: list[tuple[Path, np.ndarray]], k: int) -> list[Path]:
    """Pick up to k detailed, visually distinct frames, preserving chronological order."""
    if k <= 0:
        return []
    if len(cands) <= k:
        return [p for p, _ in cands]
    stds = [float(v.std()) for _, v in cands]
    detailed = [i for i, s in enumerate(stds) if s >= FRAME_MIN_DETAIL]
    pool = detailed if len(detailed) >= min(k, 2) else list(range(len(cands)))
    if len(pool) <= k:
        return [cands[i][0] for i in sorted(pool)]

    chosen = [max(pool, key=lambda i: stds[i])]
    while len(chosen) < k:
        best_i, best_score = None, -1.0
        for i in pool:
            if i in chosen:
                continue
            dist = min(float(np.abs(cands[i][1] - cands[j][1]).mean()) for j in chosen)
            score = dist + 0.15 * stds[i]
            if score > best_score:
                best_i, best_score = i, score
        if best_i is None:
            break
        chosen.append(best_i)
    chosen.sort()
    return [cands[i][0] for i in chosen]


def build_contact_sheet(
    seg_paths: list[Path],
    out_path: Path,
    *,
    max_frames: int = 6,
    per_seg: int | None = None,
    text_slots: int = 0,
) -> tuple[Path, int] | None:
    """Sample diverse frames across `seg_paths` and tile them into one JPEG at `out_path`.
    `per_seg` fixes the candidates sampled per segment; `text_slots` reserves up to that
    many tiles for title-card / credits-like frames. Returns `(out_path, frame_count)`,
    or None when no frames could be decoded."""
    existing = [p for p in seg_paths if p.exists() and p.stat().st_size > 10_000]
    if not existing:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="watch-frames-") as tmp:
        tmp_dir = Path(tmp)
        cands: list[tuple[Path, np.ndarray]] = []
        if per_seg is None:
            per_seg = max(3, min(12, 18 // len(existing)))
        idx = 0
        for seg in existing:
            dur = recorder.segment_length(seg) or 60.0
            step = max(1.5, dur / (per_seg + 1))
            pattern = str(tmp_dir / f"s{idx}_%03d.jpg")
            vf = (
                f"fps=1/{step:.2f},"
                f"scale={TILE_W}:{TILE_H}:force_original_aspect_ratio=decrease,"
                f"pad={TILE_W}:{TILE_H}:(ow-iw)/2:(oh-ih)/2"
            )
            try:
                subprocess.run(
                    [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                     "-i", str(seg), "-vf", vf, "-frames:v", str(per_seg),
                     "-q:v", "4", pattern],
                    capture_output=True, timeout=60,
                )  # fmt: skip
            except (subprocess.SubprocessError, OSError):
                continue
            for img in sorted(tmp_dir.glob(f"s{idx}_*.jpg")):
                vec = _thumb_vec(img)
                if vec is not None:
                    cands.append((img, vec))
            idx += 1

        if not cands:
            return None
        order = {p: i for i, (p, _) in enumerate(cands)}
        texts = (
            _select_text([p for p, _ in cands], min(text_slots, max_frames))
            if text_slots > 0
            else []
        )
        rest = [c for c in cands if c[0] not in set(texts)]
        chosen = sorted(
            texts + _select_diverse(rest, max_frames - len(texts)), key=order.__getitem__
        )
        cols = 4 if len(chosen) > 9 else 3 if len(chosen) > 4 else (2 if len(chosen) > 1 else 1)
        rows = (len(chosen) + cols - 1) // cols
        seq_dir = tmp_dir / "chosen"
        seq_dir.mkdir()
        for n, p in enumerate(chosen, 1):
            os.link(p, seq_dir / f"f_{n:02d}.jpg")
        try:
            subprocess.run(
                [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-framerate", "1", "-i", str(seq_dir / "f_%02d.jpg"),
                 "-vf", f"tile={cols}x{rows}:padding=4:color=black",
                 "-frames:v", "1", "-q:v", "3", str(out_path)],
                capture_output=True, check=True, timeout=60,
            )  # fmt: skip
        except (subprocess.SubprocessError, OSError) as e:
            log.warning("watch: failed to build contact sheet %s: %s", out_path.name, e)
            return None
        if not out_path.exists():
            return None
        return out_path, len(chosen)


# ---- Gemini Vision detector -----------------------------------------------------------


class GeminiDetector:
    """Identifies what is airing on a contact-sheet JPEG via Gemini's REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-lite",
        *,
        media_resolution: str = "MEDIA_RESOLUTION_MEDIUM",
        thinking_level: str | None = None,
        timeout: float = 45.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.media_resolution = media_resolution
        self.thinking_level = thinking_level
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self._client = client

    def __call__(self, sheet: Path, *, context: str | None = None) -> ProbeResult:
        prompt = f"{PROMPT}\n\n{context}" if context else PROMPT
        res = parse_detection_json(self._generate(sheet, prompt, RESPONSE_SCHEMA))
        res.sheet_path = sheet
        return res

    def same_programme(self, sheet: Path) -> ContinuityResult:
        return parse_continuity_json(self._generate(sheet, CONTINUITY_PROMPT, CONTINUITY_SCHEMA))

    def _generate(self, sheet: Path, prompt: str, schema: dict) -> str:
        b64 = base64.b64encode(sheet.read_bytes()).decode("ascii")
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        gen_cfg: dict = {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        }
        if self.media_resolution:
            gen_cfg["mediaResolution"] = self.media_resolution
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }
        own = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            last_err: Exception | None = None
            for attempt in range(self.max_retries):
                r = client.post(
                    url,
                    headers={"x-goog-api-key": self.api_key},
                    json=body,
                    timeout=self.timeout,
                )
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    last_err = httpx.HTTPStatusError(
                        f"HTTP {r.status_code}", request=r.request, response=r
                    )
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                payload = r.json()
                break
            else:
                assert last_err is not None
                raise last_err
        finally:
            if own:
                client.close()
        return _extract_gemini_text(payload)


def _extract_gemini_text(payload: dict) -> str:
    cands = payload.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini returned no candidates: {str(payload)[:200]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
    if not texts:
        raise RuntimeError(f"Gemini returned empty content: {str(payload)[:200]}")
    return "\n".join(texts).strip()


def parse_detection_json(raw: str) -> ProbeResult:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    data = json.loads(cleaned)
    kind = str(data.get("kind") or "unknown").casefold().strip()
    if kind not in VALID_KINDS:
        kind = "unknown"
    conf = str(data.get("confidence") or "low").casefold().strip()
    if conf not in VALID_CONF:
        conf = "low"
    title = data.get("title")
    if isinstance(title, str):
        title = title.strip() or None
    else:
        title = None
    year = data.get("year")
    if isinstance(year, int) and 1900 <= year <= 2100:
        pass
    elif isinstance(year, str) and year.strip().isdigit():
        y = int(year.strip())
        year = y if 1900 <= y <= 2100 else None
    else:
        year = None
    animated = data.get("animated")
    return ProbeResult(
        kind=kind,
        title=title,
        year=year,
        animated=animated if isinstance(animated, bool) else None,
        confidence=conf,
        is_credits=bool(data.get("is_credits")),
        reasoning=str(data.get("reasoning") or "").strip(),
        raw_json=cleaned,
    )


class OpenAIDetector:
    """Identifies what is airing on a contact-sheet JPEG via OpenAI's Responses API,
    authenticated either with a 'Sign in with ChatGPT' OAuth token (`OpenAIAuthStore`)
    or a standard `OPENAI_API_KEY`."""

    def __init__(
        self,
        *,
        store: openai_auth.OpenAIAuthStore | None = None,
        api_key: str | None = None,
        model: str = openai_auth.DEFAULT_MODEL,
        timeout: float = 35.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ):
        if store is None and not api_key:
            raise ValueError("OpenAIDetector requires either store or api_key")
        self.store = store
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self._client = client

    def _bearer(self, http: httpx.Client) -> str:
        if self.store is not None:
            return self.store.get_access_token(client=http)
        assert self.api_key is not None
        return self.api_key

    def __call__(self, sheet: Path, *, context: str | None = None) -> ProbeResult:
        prompt = f"{PROMPT}\n\n{context}" if context else PROMPT
        text = self._respond(sheet, prompt, "channel_probe", OPENAI_RESPONSE_SCHEMA)
        res = parse_detection_json(text)
        res.sheet_path = sheet
        return res

    def same_programme(self, sheet: Path) -> ContinuityResult:
        text = self._respond(
            sheet, CONTINUITY_PROMPT, "channel_continuity", OPENAI_CONTINUITY_SCHEMA
        )
        return parse_continuity_json(text)

    def _respond(self, sheet: Path, prompt: str, schema_name: str, schema: dict) -> str:
        b64 = base64.b64encode(sheet.read_bytes()).decode("ascii")
        use_stream = self.store is not None
        body: dict = {
            "model": self.model,
            "store": False,
            "stream": use_stream,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                        },
                    ],
                }
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        if self.model.startswith(("gpt-5", "gpt-6", "gpt-reserve", "o1", "o3", "o4")):
            body["reasoning"] = {"effort": "low"}
        else:
            body["temperature"] = 0.1

        own = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            last_err: Exception | None = None
            text = ""
            for attempt in range(self.max_retries):
                token = self._bearer(client)
                headers = {"Authorization": f"Bearer {token}"}
                if use_stream:
                    headers["Accept"] = "text/event-stream"
                r = client.post(
                    openai_auth.RESPONSES_URL,
                    headers=headers,
                    json=body,
                    timeout=self.timeout,
                )
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    last_err = httpx.HTTPStatusError(
                        f"HTTP {r.status_code}", request=r.request, response=r
                    )
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "").lower()
                if "text/event-stream" in ctype or r.text.lstrip().startswith("event:"):
                    text = _extract_openai_sse_text(r.text)
                else:
                    text = _extract_openai_text(r.json())
                break
            else:
                assert last_err is not None
                raise last_err
        finally:
            if own:
                client.close()
        return text


def _extract_openai_sse_text(sse: str) -> str:
    deltas: list[str] = []
    completed: dict | None = None
    for line in sse.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        et = ev.get("type")
        if et == "response.output_text.delta" and isinstance(ev.get("delta"), str):
            deltas.append(ev["delta"])
        elif et == "response.completed" and isinstance(ev.get("response"), dict):
            completed = ev["response"]
    joined = "".join(deltas).strip()
    if joined:
        return joined
    if completed is not None:
        return _extract_openai_text(completed)
    raise RuntimeError(f"OpenAI SSE returned empty content: {sse[:200]}")


def _extract_openai_text(payload: dict) -> str:
    top = payload.get("output_text")
    if isinstance(top, str) and top.strip():
        return top.strip()
    texts: list[str] = []
    for item in payload.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                texts.append(part["text"])
    if not texts:
        raise RuntimeError(f"OpenAI returned empty content: {str(payload)[:200]}")
    return "\n".join(texts).strip()


class FallbackDetector:
    """Tries a chain of vision detectors in order, temporarily cooling down any model
    that hits 429 (quota) or 503/timeout so probes stay fast and resilient."""

    def __init__(self, detectors: list[GeminiDetector | OpenAIDetector]):
        self.detectors = detectors
        self._cooldown: dict[str, float] = {}
        self._lock = threading.Lock()

    def __call__(self, sheet: Path, *, context: str | None = None) -> ProbeResult:
        return self._chain(lambda det: det(sheet, context=context))

    def same_programme(self, sheet: Path) -> ContinuityResult:
        return self._chain(lambda det: det.same_programme(sheet))

    def _chain(self, call: Callable[[GeminiDetector | OpenAIDetector], Any]) -> Any:
        now = time.time()
        last_err: Exception | None = None
        with self._lock:
            ready = [d for d in self.detectors if self._cooldown.get(d.model, 0.0) <= now]
            ordered = ready or sorted(
                self.detectors, key=lambda d: self._cooldown.get(d.model, 0.0)
            )
        for det in ordered:
            try:
                res = call(det)
                with self._lock:
                    self._cooldown.pop(det.model, None)
                return res
            except Exception as e:  # noqa: BLE001
                last_err = e
                code = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                wait_s = 30 * 60 if code == 429 else 5 * 60
                with self._lock:
                    self._cooldown[det.model] = time.time() + wait_s
                log.warning(
                    "watch: detector %s failed (%s), cooling down %d min",
                    det.model,
                    f"HTTP {code}" if code else type(e).__name__,
                    wait_s // 60,
                )
        assert last_err is not None
        raise last_err


def openai_detector_from_settings(settings: Settings) -> tuple[OpenAIDetector | None, str]:
    """Return `(OpenAIDetector, mode)` if ChatGPT OAuth or `OPENAI_API_KEY` is configured."""
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    st = store.status()
    if st["connected"]:
        return OpenAIDetector(store=store, model=st["model"], max_retries=1), st["mode"]
    if settings.openai_api_key is not None:
        return (
            OpenAIDetector(
                api_key=settings.openai_api_key.get_secret_value(),
                model=settings.openai_model,
                max_retries=2,
            ),
            "all",
        )
    return None, "all"


def vision_ready(settings: Settings) -> bool:
    """True when either Gemini or ChatGPT/OpenAI vision detection is configured."""
    if settings.gemini_api_key is not None or settings.openai_api_key is not None:
        return True
    return openai_auth.OpenAIAuthStore(settings.openai_auth_path).status()["connected"]


def detector_from_settings(settings: Settings) -> FrameDetector | None:
    oai, mode = openai_detector_from_settings(settings)
    gem = (
        GeminiDetector(settings.gemini_api_key.get_secret_value(), settings.gemini_model)
        if settings.gemini_api_key is not None
        else None
    )
    if oai is not None and mode == "all":
        return FallbackDetector([oai, gem]) if gem is not None else oai
    if gem is not None:
        return gem
    return oai


OPENAI_VERIFIER_TIERS: dict[str, tuple[str, ...]] = {
    "gpt-6-luna": ("gpt-6.1-terra", "gpt-6.2-sol"),
    "gpt-5.6-luna": ("gpt-6.1-terra", "gpt-6.2-sol"),
    "gpt-6.1-terra": ("gpt-6.2-sol",),
    "gpt-5.6-terra": ("gpt-6.2-sol", "gpt-6.1-terra"),
}


def verifier_from_settings(settings: Settings) -> FrameDetector | None:
    """Stronger secondary model chain used only to verify wanted, uncertain, bouncing,
    or stuck-unknown probes. In ChatGPT `all` mode, lightweight models (`terra`/`luna`)
    escalate sparingly to `gpt-6.2-sol` (never burning flagship `astra`); in `verifier`
    mode, ChatGPT sits first ahead of Gemini's fallback chain."""
    oai, mode = openai_detector_from_settings(settings)
    dets: list[GeminiDetector | OpenAIDetector] = []
    if oai is not None and mode == "all":
        if oai.store is not None:
            avail = set(oai.store.status()["available_models"])
            for cand in OPENAI_VERIFIER_TIERS.get(oai.model, ()):
                if not avail or cand in avail:
                    dets.append(
                        OpenAIDetector(store=oai.store, model=cand, timeout=25.0, max_retries=1)
                    )
                    break
        if not dets:
            return None
        return dets[0]
    if oai is not None and mode == "verifier":
        dets.append(oai)
    if settings.gemini_api_key is not None:
        raw = (settings.gemini_verify_model or "").strip()
        key = settings.gemini_api_key.get_secret_value()
        for m in (x.strip() for x in raw.split(",") if x.strip()):
            if m != settings.gemini_model:
                dets.append(
                    GeminiDetector(
                        key,
                        m,
                        media_resolution="MEDIA_RESOLUTION_MEDIUM",
                        thinking_level="low" if m.startswith("gemini-3") else None,
                        timeout=20.0,
                        max_retries=1,
                    )
                )
    if not dets:
        return None
    return dets[0] if len(dets) == 1 else FallbackDetector(dets)


# ---- TMDB resolution + wanted rule ----------------------------------------------------


def resolve_probe(
    conn: sqlite3.Connection,
    settings: Settings,
    probe: ProbeResult,
    *,
    matcher: Matcher | None = None,
    tmdb: Tmdb | None = None,
) -> ProbeResult:
    """Resolve a detected movie against TMDB and evaluate the wanted rule."""
    if probe.kind != "movie" or not probe.title:
        return probe
    if matcher is None:
        matcher = Matcher(conn, tmdb if tmdb is not None else client_from_settings(settings))
    res = matcher.match(
        Query(
            title_en=probe.title,
            original_title=probe.title,
            year=probe.year,
            animated=probe.animated,
            source="watch",
        )
    )
    if res.status == "matched" and res.title_id is not None:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (res.title_id,)).fetchone()
        if t is not None:
            probe.title_id = t["id"]
            probe.tmdb_id = t["tmdb_id"]
            probe.resolved_title = t["title_en"] or t["original_title"] or t["title_sq"]
            probe.resolved_year = t["year"]
            reason = why_not_wanted(
                conn,
                t["id"],
                year_cutoff=settings.year_cutoff,
                source_animated=bool(probe.animated),
            )
            probe.wanted = reason is None
            probe.wanted_reason = reason
            return probe
    if res.candidates:
        top = res.candidates[0]
        year_ok = (
            probe.year is None or top.year is None or abs(probe.year - top.year) <= 1
        )
        if top.score >= 95.0 and year_ok:
            probe.tmdb_id = top.tmdb_id
            probe.resolved_title = top.title
            probe.resolved_year = top.year
            existing = conn.execute(
                "SELECT id FROM titles WHERE tmdb_id = ?", (top.tmdb_id,)
            ).fetchone()
            if existing is not None:
                probe.title_id = existing["id"]
                reason = why_not_wanted(
                    conn,
                    existing["id"],
                    year_cutoff=settings.year_cutoff,
                    source_animated=bool(probe.animated),
                )
                probe.wanted = reason is None
                probe.wanted_reason = reason
            elif top.year is not None and top.year >= settings.year_cutoff:
                probe.wanted = False
                probe.wanted_reason = f"from {top.year}"
            elif not (top.animated or probe.animated):
                probe.wanted = False
                probe.wanted_reason = "not animated"
            else:
                probe.wanted = True
                probe.wanted_reason = None
    return probe


# ---- boundary refinement --------------------------------------------------------------


_BLACK_RE = re.compile(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)")


def find_boundary(seg_dir: Path, after_ts: int, before_ts: int) -> int:
    """Refine the cut timestamp between `after_ts` (old movie) and `before_ts` (new
    programme) by scanning segments in that span for the strongest black gap."""
    if before_ts <= after_ts:
        return before_ts
    segs = [
        (s, p)
        for s, p in recorder.segments(seg_dir)
        if after_ts - recorder.SEGMENT_S <= s <= before_ts
    ]

    def scan_one(item: tuple[int, Path]) -> list[tuple[float, int]]:
        s, p = item
        try:
            r = subprocess.run(
                [FFMPEG, "-nostdin", "-hide_banner", "-threads", "1", "-i", str(p),
                 "-vf", "blackdetect=d=0.4:pix_th=0.12", "-an", "-f", "null", "-"],
                capture_output=True, text=True, timeout=300,
            )  # fmt: skip
        except (subprocess.SubprocessError, OSError):
            return []
        hits: list[tuple[float, int]] = []
        for m in _BLACK_RE.finditer(r.stderr):
            b0, b1, bdur = float(m.group(1)), float(m.group(2)), float(m.group(3))
            mid = round(s + (b0 + b1) / 2)
            if after_ts <= mid <= before_ts:
                hits.append((bdur, mid))
        return hits

    best: tuple[float, int] | None = None
    # Two at a time, one thread each: a scan on every core is heard from the fans.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for hits in pool.map(scan_one, segs):
            for h in hits:
                if best is None or h[0] > best[0]:
                    best = h
    if best is not None:
        return best[1]
    return (after_ts + before_ts) // 2


def next_probe_interval_s(
    conn: sqlite3.Connection, watch: sqlite3.Row, now: float
) -> tuple[int, str]:
    """Adaptive delay (seconds, reason) before the next vision probe for `watch`.

    Cruises at 20-25 min once a film is confirmed, tightens back to the base interval
    near a wanted film's expected end, and drops to 3 min when confirming a transition
    or ad break—keeping ~5 channels under ~400 requests/day while preserving accuracy."""
    base = max(60, int(watch["probe_interval_s"]))
    wid = watch["id"]
    cur = (
        conn.execute(
            "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
            (watch["current_airing_id"],),
        ).fetchone()
        if watch["current_airing_id"]
        else None
    )
    if cur is None:
        recent = conn.execute(
            "SELECT kind FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 3",
            (wid,),
        ).fetchall()
        if len(recent) == 3 and all(r["kind"] != "movie" for r in recent):
            return max(base, IDLE_BACKOFF_S), "idle"
        return base, "scanning"

    last = conn.execute(
        "SELECT airing_id FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
        (wid,),
    ).fetchone()
    if last is not None and last["airing_id"] != cur["id"]:
        return min(base, CONFIRM_S), "confirming switch"
    if cur["probes"] < 2:
        return base, "confirming"
    if cur["wanted"] == 0 or cur["joined_mid"]:
        return max(base, CRUISE_SKIP_S), "cruising (skip)"
    elapsed = max(0, int(now) - cur["started_at"])
    if elapsed >= TIGHTEN_AFTER_S:
        return base, "near end"
    wait = min(max(base, CRUISE_WANTED_S), max(base, TIGHTEN_AFTER_S - elapsed))
    return wait, "cruising"


# ---- state machine --------------------------------------------------------------------


def _years_compatible(y1: int | None, y2: int | None) -> bool:
    return y1 is None or y2 is None or abs(int(y1) - int(y2)) <= 1


def _same_programme(airing: sqlite3.Row, probe: ProbeResult) -> bool:
    if probe.kind != airing["kind"]:
        return False
    if airing["tmdb_id"] and probe.tmdb_id:
        return int(airing["tmdb_id"]) == int(probe.tmdb_id)
    a = normalize(airing["detected_title"] or "")
    b = normalize(probe.resolved_title or probe.title or "")
    if not (a and b and a == b):
        return False
    return _years_compatible(airing["detected_year"], probe.resolved_year or probe.year)


def _names_its_series(airing: sqlite3.Row, probe: ProbeResult) -> bool:
    """Whether `probe` calls the film an episode of the series it belongs to: "Lucky Luke"
    during "Lucky Luke: The Ballad of the Daltons"."""
    film = normalize(airing["detected_title"] or "")
    show = normalize(probe.resolved_title or probe.title or "")
    return probe.kind == "episode" and len(show) >= 4 and f" {show} " in f" {film} "


def is_ending(airing: sqlite3.Row) -> bool:
    """Over as far as we can tell and to be saved, but it may still turn out to be on."""
    return airing["status"] == "watching" and airing["ended_at"] is not None


def broadcast_counts(conn: sqlite3.Connection) -> dict[int, list[tuple[str, int]]]:
    """How often each confirmed film has been on, per watched channel, most often first:
    {tmdb_id: [(channel, times), ...]}. One broadcast can be several airings (a misread or
    a long ad break splits it), so those less than WIDEN_S apart count once. A broadcast is
    confirmed when it was saved, or surely identified and seen twice or for a film's length."""
    counts: dict[int, dict[int, int]] = {}
    names: dict[int, str] = {}
    last: tuple[int, int] | None = None
    end = 0
    counted = False
    for a in conn.execute(
        """SELECT a.*, w.stream_name FROM watch_airings a
           JOIN stream_watches w ON w.id = a.watch_id
           WHERE a.kind = 'movie' AND a.tmdb_id IS NOT NULL
             AND COALESCE(a.note, '') NOT LIKE 'misread:%'
             AND COALESCE(a.note, '') NOT LIKE 'false positive%'
           ORDER BY a.watch_id, a.tmdb_id, a.started_at, a.id"""
    ):
        film = (a["watch_id"], a["tmdb_id"])
        a_end = a["ended_at"] or a["last_seen_at"]
        if film != last or a["started_at"] - end > WIDEN_S:
            counted, end = False, a_end
        last, end = film, max(end, a_end)
        confirmed = a["status"] == "recorded" or (
            a["confidence"] == "high"
            and (a["probes"] >= 2 or a_end - a["started_at"] >= MIN_MOVIE_S)
        )
        if confirmed and not counted:
            counted = True
            names[a["watch_id"]] = a["stream_name"]
            per = counts.setdefault(a["tmdb_id"], {})
            per[a["watch_id"]] = per.get(a["watch_id"], 0) + 1
    return {
        tmdb_id: sorted(((names[w], n) for w, n in per.items()), key=lambda c: (-c[1], c[0]))
        for tmdb_id, per in counts.items()
    }


def _same_probe(row: sqlite3.Row, probe: ProbeResult) -> bool:
    if row["kind"] != probe.kind:
        return False
    if row["tmdb_id"] and probe.tmdb_id:
        return int(row["tmdb_id"]) == int(probe.tmdb_id)
    a = normalize(row["title"] or "")
    b = normalize(probe.resolved_title or probe.title or "")
    if not (a and b and a == b):
        return False
    return _years_compatible(row["year"], probe.resolved_year or probe.year)


def _repeats_reading(row: sqlite3.Row | None, probe: ProbeResult) -> bool:
    """Whether the model gave this same title in the probe `row` too, even if the
    continuity check set it aside there (its answer is still in raw_json)."""
    if row is None:
        return False
    if _same_probe(row, probe):
        return True
    try:
        before = normalize(str(json.loads(row["raw_json"] or "{}").get("title") or ""))
    except (ValueError, AttributeError):
        return False
    return bool(before) and before == normalize(probe.title or "")


def _conf_rank(c: str | None) -> int:
    return {"low": 1, "medium": 2, "high": 3}.get(c or "low", 0)


def _send_telegram(
    settings: Settings, text: str, send: Callable[[str], bool] | None = None
) -> bool:
    try:
        if send is not None:
            return bool(send(text))
        from . import telegram

        return telegram.send(settings, text)
    except Exception as e:  # noqa: BLE001
        log.warning("watch: telegram notification failed: %s", e)
        return False


def _notify_wanted(
    conn: sqlite3.Connection,
    settings: Settings,
    watch: sqlite3.Row,
    airing: sqlite3.Row,
    send: Callable[[str], bool] | None = None,
) -> bool:
    """Send one Telegram alert once a wanted film is confirmed (probes >= 2)."""
    if airing["wanted"] != 1 or airing["probes"] < 2 or airing["notified"]:
        return False
    title = airing["detected_title"] or "Unknown"
    yr = f" ({airing['detected_year']})" if airing["detected_year"] else ""
    started = time.strftime("%H:%M", time.localtime(airing["started_at"]))
    if airing["joined_mid"]:
        action = "started mid-stream — tap Save on /watch if you want it"
    elif watch["auto_record"]:
        action = "auto-recording"
    else:
        action = "detect-only — tap Save on /watch if you want it"
    lines = [
        f"Watch: wanted film on {watch['stream_name']}",
        "",
        f"{title}{yr} — {airing['confidence']} confidence",
        f"Started {started} · {action}",
    ]
    if airing["tmdb_id"]:
        lines.append(f"https://www.themoviedb.org/movie/{airing['tmdb_id']}")
    base = (settings.public_url or "").rstrip("/")
    if base:
        lines.append(f"{base}/watch")
    if _send_telegram(settings, "\n".join(lines), send):
        with conn:
            conn.execute("UPDATE watch_airings SET notified = 1 WHERE id = ?", (airing["id"],))
        return True
    return False


def _notify_saved(
    settings: Settings,
    watch: sqlite3.Row,
    airing: sqlite3.Row,
    duration_s: int,
    send: Callable[[str], bool] | None = None,
) -> bool:
    title = airing["detected_title"] or "Unknown"
    yr = f" ({airing['detected_year']})" if airing["detected_year"] else ""
    lines = [
        f"Watch: saved {title}{yr} from {watch['stream_name']}",
        f"{duration_s // 60} min · queued for ingest",
    ]
    base = (settings.public_url or "").rstrip("/")
    if base:
        lines.append(f"{base}/watch")
    return _send_telegram(settings, "\n".join(lines), send)


def continuity_hint(conn: sqlite3.Connection, watch: sqlite3.Row, now: int) -> str | None:
    """Short unbiased context naming the currently confirmed film during its first
    `CONTINUITY_WINDOW_S` (e.g. 65 min), so sequels/spin-offs that share characters
    or revisit scenes don't falsely jump to another entry. Dropped past 65 min so
    back-to-back franchise marathons switch cleanly."""
    if not watch["current_airing_id"]:
        return None
    cur = conn.execute(
        "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
        (watch["current_airing_id"],),
    ).fetchone()
    if cur is None or cur["probes"] < 2 or not cur["detected_title"]:
        return None
    if now - cur["started_at"] >= CONTINUITY_WINDOW_S:
        return None
    mins = max(1, round((now - cur["last_seen_at"]) / 60))
    yr = f" ({cur['detected_year']})" if cur["detected_year"] else ""
    return (
        f"Note: About {mins} minute{'s' if mins != 1 else ''} ago this channel was playing "
        f'"{cur["detected_title"]}"{yr}. Do NOT assume it is still that film — channels '
        "switch programmes without warning. Identify ONLY what you actually see in these "
        "frames; only use this note to keep a sequel or spin-off from jumping to another "
        "entry of the exact same franchise when the exact same characters are unmistakably "
        "on screen."
    )


def apply_probe(
    conn: sqlite3.Connection,
    settings: Settings,
    watch: sqlite3.Row,
    probe: ProbeResult,
    *,
    seg_ts: int,
    seg_end_ts: int,
    now: int,
    watch_started_at: int = 0,
    seg_dir: Path | None = None,
    notify: Callable[[str], bool] | None = None,
) -> sqlite3.Row | None:
    """Record `probe` into `watch_probes` and advance `watch_airings` for `watch`.
    Returns the active airing row (or None if nothing is currently tracked)."""
    wid = watch["id"]
    cur = (
        conn.execute(
            "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
            (watch["current_airing_id"],),
        ).fetchone()
        if watch["current_airing_id"]
        else None
    )
    prev_probe = conn.execute(
        "SELECT * FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
        (wid,),
    ).fetchone()

    def record_probe(airing_id: int | None) -> int:
        with conn:
            pid = conn.execute(
                """INSERT INTO watch_probes
                       (watch_id, airing_id, probed_at, segment_ts, kind, title, year,
                        tmdb_id, confidence, is_credits, reasoning, sheet_path, raw_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    wid,
                    airing_id,
                    now,
                    seg_ts,
                    probe.kind,
                    probe.resolved_title or probe.title,
                    probe.resolved_year or probe.year,
                    probe.tmdb_id,
                    probe.confidence,
                    int(probe.is_credits),
                    probe.reasoning,
                    str(probe.sheet_path) if probe.sheet_path else None,
                    probe.raw_json,
                ),
            ).lastrowid
            conn.execute("UPDATE stream_watches SET last_probe_at = ? WHERE id = ?", (now, wid))
        return int(pid)

    def start_airing(
        started_at: int, *, joined_mid: bool, initial_probes: int = 1
    ) -> sqlite3.Row:
        wanted_int = None if probe.wanted is None else int(probe.wanted)
        with conn:
            aid = conn.execute(
                """INSERT INTO watch_airings
                       (watch_id, status, tmdb_id, title_id, detected_title, detected_year,
                        kind, confidence, started_at, last_seen_at, probes, joined_mid,
                        wanted, wanted_reason, note)
                   VALUES (?, 'watching', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    wid,
                    probe.tmdb_id,
                    probe.title_id,
                    probe.resolved_title or probe.title,
                    probe.resolved_year or probe.year,
                    probe.kind,
                    probe.confidence,
                    started_at,
                    seg_end_ts,
                    initial_probes,
                    int(joined_mid),
                    wanted_int,
                    probe.wanted_reason,
                    "started mid-stream" if joined_mid else None,
                ),
            ).lastrowid
            conn.execute(
                "UPDATE stream_watches SET current_airing_id = ? WHERE id = ?", (aid, wid)
            )
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()

    def resume_airing(first_ts: int) -> sqlite3.Row | None:
        """Reopen this film if it was on just before and was closed too early: a misread
        in the middle ("Klaus" during a Christmas Carol) splits a film into halves that
        are each too short. Not one that was saved already: its first half is filed."""
        rows = conn.execute(
            """SELECT * FROM watch_airings
               WHERE watch_id = ? AND started_at > ? AND ended_at IS NOT NULL
               ORDER BY started_at DESC, id DESC""",
            (wid, seg_ts - CONTINUITY_MAX_RUN_S),
        ).fetchall()
        between: list[sqlite3.Row] = []
        for row in rows:
            ending = is_ending(row)
            if not ending and (row["status"] != "skipped" or row["keep_requested"]):
                return None
            if _same_programme(row, probe):
                break
            if ending:
                return None  # a film of its own came after it
            between.append(row)
        else:
            return None
        if first_ts - row["ended_at"] > WIDEN_S:
            return None
        title = row["detected_title"]
        with conn:
            conn.execute(
                """UPDATE watch_airings
                   SET status = 'watching', ended_at = NULL, note = NULL,
                       last_seen_at = ?, probes = probes + 1
                   WHERE id = ?""",
                (seg_end_ts, row["id"]),
            )
            for b in between:
                conn.execute(
                    "UPDATE watch_airings SET note = ? WHERE id = ?",
                    (f"misread: {title} was still on", b["id"]),
                )
            conn.execute(
                "UPDATE stream_watches SET current_airing_id = ? WHERE id = ?", (row["id"], wid)
            )
        log.info("watch %s: %r is still on, reopened", watch["stream_name"], title)
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (row["id"],)).fetchone()

    def close_airing(airing: sqlite3.Row, ended_at: int) -> None:
        finalize_airing(
            conn,
            settings,
            watch,
            airing,
            ended_at=ended_at,
            next_ts=seg_ts,
            wait=True,
        )
        with conn:
            conn.execute(
                "UPDATE stream_watches SET current_airing_id = NULL WHERE id = ?", (wid,)
            )

    if cur is None:
        if probe.kind == "movie" and probe.title and probe.confidence in ("high", "medium"):
            joined_mid = (
                prev_probe is None
                and watch_started_at > 0
                and seg_ts - watch_started_at <= JOINED_MID_WINDOW_S
            )
            cur = resume_airing(seg_ts) or start_airing(seg_ts, joined_mid=joined_mid)
            record_probe(cur["id"])
            return cur
        record_probe(None)
        return None

    if _same_programme(cur, probe):
        new_conf = (
            probe.confidence
            if _conf_rank(probe.confidence) > _conf_rank(cur["confidence"])
            else cur["confidence"]
        )
        tmdb_id = cur["tmdb_id"] or probe.tmdb_id
        title_id = cur["title_id"] or probe.title_id
        title = probe.resolved_title or cur["detected_title"] or probe.title
        year = probe.resolved_year or cur["detected_year"] or probe.year
        wanted = cur["wanted"] if cur["wanted"] is not None else (
            None if probe.wanted is None else int(probe.wanted)
        )
        wanted_reason = cur["wanted_reason"] or probe.wanted_reason
        with conn:
            conn.execute(
                """UPDATE watch_airings
                   SET last_seen_at = ?, probes = probes + 1, confidence = ?,
                       tmdb_id = ?, title_id = ?, detected_title = ?, detected_year = ?,
                       wanted = ?, wanted_reason = ?
                   WHERE id = ?""",
                (
                    max(cur["last_seen_at"], seg_end_ts),
                    new_conf,
                    tmdb_id,
                    title_id,
                    title,
                    year,
                    wanted,
                    wanted_reason,
                    cur["id"],
                ),
            )
        record_probe(cur["id"])
        updated = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()
        _notify_wanted(conn, settings, watch, updated, notify)
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()

    def miss_span_s() -> int:
        last_hit = conn.execute(
            "SELECT MAX(id) FROM watch_probes WHERE watch_id = ? AND airing_id = ?",
            (wid, cur["id"]),
        ).fetchone()[0]
        first_miss = conn.execute(
            """SELECT MIN(segment_ts) FROM watch_probes
               WHERE watch_id = ? AND id > ? AND (airing_id IS NULL OR airing_id != ?)""",
            (wid, last_hit or 0, cur["id"]),
        ).fetchone()[0]
        if first_miss is None:
            return 0
        return max(0, seg_ts - int(first_miss))

    # ---- Case 2b: same film, and this reading knows its title better ----
    if probe.renames:
        log.info(
            "watch %s: %r is really %r",
            watch["stream_name"],
            cur["detected_title"],
            probe.resolved_title or probe.title,
        )
        with conn:
            conn.execute(
                """UPDATE watch_airings
                   SET last_seen_at = ?, probes = probes + 1, confidence = ?, tmdb_id = ?,
                       title_id = ?, detected_title = ?, detected_year = ?, wanted = ?,
                       wanted_reason = ?
                   WHERE id = ?""",
                (
                    max(cur["last_seen_at"], seg_end_ts),
                    probe.confidence,
                    probe.tmdb_id,
                    probe.title_id,
                    probe.resolved_title or probe.title,
                    probe.resolved_year or probe.year,
                    None if probe.wanted is None else int(probe.wanted),
                    probe.wanted_reason,
                    cur["id"],
                ),
            )
        record_probe(cur["id"])
        renamed = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()
        _notify_wanted(conn, settings, watch, renamed, notify)
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()

    # ---- Case 3: promo / blank / unknown (possible ad break or end of movie) ----
    # Somebody pressed Save on this film, so its own series' name is no reason to end it.
    in_series = (
        cur["keep_requested"]
        and _names_its_series(cur, probe)
        and seg_ts - cur["started_at"] < SERIES_MAX_S
    )
    if in_series or probe.kind in ("promo", "blank", "unknown") or not probe.title:
        if in_series or probe.continues:
            # These frames were matched to the open film: keep it open, but don't count an
            # identification (probes/confidence stay as they are).
            with conn:
                conn.execute(
                    "UPDATE watch_airings SET last_seen_at = ? WHERE id = ?",
                    (max(cur["last_seen_at"], seg_end_ts), cur["id"]),
                )
            record_probe(cur["id"])
            return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (cur["id"],)).fetchone()
        span = miss_span_s()
        record_probe(None)
        if span >= MAX_AD_BREAK_S:
            end_ts = (
                find_boundary(seg_dir, cur["last_seen_at"], seg_ts)
                if seg_dir
                else cur["last_seen_at"] + recorder.SEGMENT_S
            )
            close_airing(cur, end_ts)
            return None
        return cur

    title_card = (
        probe.kind == "movie"
        and probe.is_credits
        and probe.confidence == "high"
        and bool(probe.title)
    )
    agreed = prev_probe is not None and _same_probe(prev_probe, probe)
    # Films rarely end this soon, and closing one we want loses the rest of it: a single
    # reading of another title (even a "title card") is not enough.
    guarded = (
        cur["wanted"] == 1 or cur["keep_requested"]
    ) and seg_ts - cur["started_at"] < MIN_MOVIE_S
    # Nor does a guess outweigh a title we are surer of, however often it is repeated: "Five
    # Weeks in a Balloon" (medium) replaced a film whose credits had been read (high). Only
    # MAX_AD_BREAK_S without a sign of the film ends it then.
    weaker = (
        _conf_rank(probe.confidence) < _conf_rank(cur["confidence"])
        and seg_ts - cur["started_at"] < MIN_MOVIE_S
    )
    prev_confirmed = not weaker and (agreed if guarded else title_card or (
        prev_probe is not None
        and (
            _same_probe(prev_probe, probe)
            or (
                prev_probe["kind"] in ("promo", "blank", "unknown")
                # An unknown the continuity check matched to `cur` is no gap.
                and prev_probe["airing_id"] != cur["id"]
            )
        )
    ))
    if (guarded or weaker or cur["probes"] >= 2) and not prev_confirmed:
        if miss_span_s() < MAX_AD_BREAK_S:
            record_probe(None)
            return cur
        end_ts = (
            find_boundary(seg_dir, cur["last_seen_at"], seg_ts)
            if seg_dir
            else cur["last_seen_at"] + recorder.SEGMENT_S
        )
        close_airing(cur, end_ts)
        if probe.kind == "movie" and probe.title and probe.confidence in ("high", "medium"):
            new_cur = resume_airing(seg_ts) or start_airing(
                end_ts, joined_mid=False, initial_probes=1
            )
            record_probe(new_cur["id"])
            return new_cur
        record_probe(None)
        return None

    confirmed_on_switch = title_card or (prev_probe is not None and _same_probe(prev_probe, probe))
    first_new_ts = (
        prev_probe["segment_ts"]
        if (not title_card and prev_probe is not None and _same_probe(prev_probe, probe))
        else seg_ts
    )
    boundary = (
        find_boundary(seg_dir, cur["last_seen_at"], first_new_ts)
        if seg_dir
        else (cur["last_seen_at"] + first_new_ts) // 2
    )
    close_airing(cur, boundary)
    if probe.kind == "movie" and probe.confidence in ("high", "medium"):
        new_cur = resume_airing(first_new_ts) or start_airing(
            boundary, joined_mid=False, initial_probes=2 if confirmed_on_switch else 1
        )
        record_probe(new_cur["id"])
        _notify_wanted(conn, settings, watch, new_cur, notify)
        return conn.execute("SELECT * FROM watch_airings WHERE id = ?", (new_cur["id"],)).fetchone()
    record_probe(None)
    return None


def finalize_airing(
    conn: sqlite3.Connection,
    settings: Settings,
    watch: sqlite3.Row,
    airing: sqlite3.Row,
    *,
    ended_at: int,
    next_ts: int | None = None,
    wait: bool = False,
    exporter: Callable[[sqlite3.Connection, Settings, sqlite3.Row, sqlite3.Row], Path | None]
    | None = None,
) -> str:
    """Close a watching airing: export & queue ingest if it qualifies, else mark skipped.
    `next_ts` is when the probe that closed it was taken. With `wait`, one that qualifies
    is left ending (see `is_ending`) for the watcher to export after EXPORT_AFTER_S."""
    duration_s = max(0, ended_at - airing["started_at"])
    with conn:
        conn.execute("UPDATE watch_airings SET ended_at = ? WHERE id = ?", (ended_at, airing["id"]))
    airing = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (airing["id"],)).fetchone()

    skip_reason: str | None = None
    if airing["keep_requested"]:
        pass  # saved by hand: none of the rules below apply
    elif airing["kind"] != "movie":
        skip_reason = f"not a film ({airing['kind']})"
    elif duration_s < MIN_MOVIE_S and not (
        airing["wanted"] == 1
        and (airing["confidence"] == "high" or _pictures_agree(conn, airing))
        and duration_s >= MIN_SEEN_S
        and possible_run_s(conn, airing, next_ts) >= MIN_MOVIE_S
    ):
        skip_reason = f"too short ({duration_s // 60} min)"
    elif airing["joined_mid"]:
        skip_reason = "started mid-stream"
    elif airing["wanted"] == 0:
        skip_reason = f"not wanted: {airing['wanted_reason'] or 'filtered'}"
    elif airing["wanted"] is None and (airing["detected_year"] or 0) >= settings.year_cutoff:
        # No TMDB match, so the wanted rule never ran: go by the year the model saw.
        skip_reason = f"not wanted: from {airing['detected_year']}"
    elif not watch["auto_record"]:
        skip_reason = "auto-record off"

    if skip_reason is not None:
        if airing["probes"] <= 1 and duration_s < 15 * 60:
            with conn:
                conn.execute("DELETE FROM watch_airings WHERE id = ?", (airing["id"],))
            log.info(
                "watch %s: dropped unconfirmed %r (%d min: %s)",
                watch["stream_name"],
                airing["detected_title"],
                duration_s // 60,
                skip_reason,
            )
            return "dropped"
        with conn:
            conn.execute(
                "UPDATE watch_airings SET status = 'skipped', note = ? WHERE id = ?",
                (skip_reason, airing["id"]),
            )
        log.info(
            "watch %s: finished %r (%d min) -> skipped (%s)",
            watch["stream_name"],
            airing["detected_title"],
            duration_s // 60,
            skip_reason,
        )
        return "skipped"

    if wait:
        log.info("watch %s: %r seems over", watch["stream_name"], airing["detected_title"])
        return "ending"
    export_fn = exporter or export_airing
    out = export_fn(conn, settings, watch, airing)
    if out is None:
        with conn:
            conn.execute(
                "UPDATE watch_airings SET status = 'failed', note = ? WHERE id = ?",
                ("no captured segments found in range", airing["id"]),
            )
        return "failed"
    return "recorded"


def due_exports(conn: sqlite3.Connection, now: float) -> list[sqlite3.Row]:
    """Ended films that can no longer be reopened, oldest first."""
    return conn.execute(
        """SELECT * FROM watch_airings WHERE status = 'watching' AND ended_at <= ?
           ORDER BY ended_at""",
        (int(now) - EXPORT_AFTER_S,),
    ).fetchall()


def _unidentified(p: sqlite3.Row) -> bool:
    """Whether a probe (joined with its airing) leaves open what was on. A film reading
    counts as open too when nothing came of it: its airing was dropped, or was skipped as
    too short without being a film we don't want."""
    if p["airing_status"] is not None:
        return (
            p["airing_status"] == "skipped"
            and p["airing_wanted"] != 0
            and (p["airing_note"] or "").startswith("too short")
        )
    return not (p["kind"] == "episode" and p["title"] and p["confidence"] in ("high", "medium"))


def flag_unknown(
    conn: sqlite3.Connection,
    settings: Settings,
    watch: sqlite3.Row,
    *,
    notify: Callable[[str], bool] | None = None,
) -> int | None:
    """List the latest unidentified stretch for a look by hand if a whole film could have
    aired in it. Called after every probe; a stretch is listed once, when the programme
    after it is identified. Returns the new watch_unknowns id."""
    wid = watch["id"]
    flagged = conn.execute(
        "SELECT MAX(ended_at) FROM watch_unknowns WHERE watch_id = ?", (wid,)
    ).fetchone()[0]
    newest = conn.execute(
        "SELECT MAX(segment_ts) FROM watch_probes WHERE watch_id = ?", (wid,)
    ).fetchone()[0]
    if newest is None:
        return None
    probes = conn.execute(
        """SELECT p.*, a.status AS airing_status, a.wanted AS airing_wanted,
                  a.note AS airing_note, a.probes AS airing_probes
           FROM watch_probes p LEFT JOIN watch_airings a ON a.id = p.airing_id
           WHERE p.watch_id = ? AND p.segment_ts >= ?
           ORDER BY p.segment_ts DESC, p.id DESC""",
        (wid, max(flagged or 0, newest - 2 * UNKNOWN_MAX_RUN_S)),
    ).fetchall()
    if probes[:1] and probes[0]["airing_status"] == "watching" and probes[0]["airing_probes"] < 2:
        return None  # one reading: it may still be dropped, and belong to the stretch
    i = 0
    while i < len(probes) and not _unidentified(probes[i]):
        i += 1
    j = i
    while j < len(probes) and _unidentified(probes[j]):
        j += 1
    run = probes[i:j]
    while run and run[0]["kind"] in ("promo", "blank"):
        run.pop(0)
    while run and run[-1]["kind"] in ("promo", "blank"):
        run.pop()
    if len(run) < 2:
        return None
    # A probe covers its first segment and the one after it.
    first, last = run[-1]["segment_ts"], run[0]["segment_ts"] + 2 * recorder.SEGMENT_S
    if i == 0 and last - first < UNKNOWN_MAX_RUN_S:
        return None  # still going
    start, end = first, last
    if j < len(probes):
        start = max(probes[j]["segment_ts"] + 2 * recorder.SEGMENT_S, first - WIDEN_S)
        start = min(start, first)
    if i > 0:
        end = max(last, min(probes[i - 1]["segment_ts"], last + WIDEN_S))
    if last - first < UNKNOWN_MIN_SEEN_S or end - start < UNKNOWN_MIN_RUN_S:
        return None
    with conn:
        uid = conn.execute(
            "INSERT INTO watch_unknowns (watch_id, started_at, ended_at) VALUES (?, ?, ?)",
            (wid, start, end),
        ).lastrowid
    log.info("watch %s: %d min unidentified, listed", watch["stream_name"], (end - start) // 60)
    t0, t1 = (time.strftime("%H:%M", time.localtime(t)) for t in (start, end))
    until = time.strftime("%H:%M", time.localtime(start + watch["keep_hours"] * 3600))
    lines = [
        f"Watch: couldn't identify what was on {watch['stream_name']}",
        f"{t0} to {t1} ({(end - start) // 60} min). It can be saved until {until}.",
    ]
    base = (settings.public_url or "").rstrip("/")
    if base:
        lines.append(f"{base}/watch#unknown")
    _send_telegram(settings, "\n".join(lines), notify)
    return int(uid)


def save_unknown(
    conn: sqlite3.Connection,
    settings: Settings,
    unknown: sqlite3.Row,
    *,
    tmdb_id: int,
    title: str,
    year: int | None,
) -> Path | None:
    """Export a listed stretch as the film it turned out to be. None (and still listed)
    when its segments are no longer buffered."""
    watch = conn.execute(
        "SELECT * FROM stream_watches WHERE id = ?", (unknown["watch_id"],)
    ).fetchone()
    start, end = unknown["started_at"], unknown["ended_at"]
    with conn:
        # 'skipped', so the live loop leaves it alone until the export marks it recorded.
        aid = conn.execute(
            """INSERT INTO watch_airings
                   (watch_id, status, tmdb_id, detected_title, detected_year, kind,
                    confidence, started_at, ended_at, last_seen_at, wanted, wanted_reason)
               VALUES (?, 'skipped', ?, ?, ?, 'movie', 'high', ?, ?, ?, 1, 'named by hand')""",
            (watch["id"], tmdb_id, title, year, start, end, end),
        ).lastrowid
    airing = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    out = export_airing(conn, settings, watch, airing)
    with conn:
        if out is None:
            conn.execute("DELETE FROM watch_airings WHERE id = ?", (aid,))
        else:
            conn.execute(
                "UPDATE watch_unknowns SET status = 'saved', airing_id = ? WHERE id = ?",
                (aid, unknown["id"]),
            )
    return out


def request_save(conn: sqlite3.Connection, watch: sqlite3.Row, airing: sqlite3.Row) -> bool:
    """Save was pressed on `airing`. True when it is still on air: it is marked and
    finalize_airing exports it once it ends. False when it is over: export it now."""
    with conn:
        if airing["title_id"]:
            # Asked for by hand, so a repeat is wanted too until we own a healthy copy.
            conn.execute(
                "INSERT OR IGNORE INTO want_anyway (title_id) VALUES (?)", (airing["title_id"],)
            )
        on_air = (
            airing["status"] == "watching"
            and airing["ended_at"] is None
            and watch["current_airing_id"] == airing["id"]
            and bool(watch["enabled"])
        ) or is_ending(airing)
        if on_air:
            conn.execute(
                "UPDATE watch_airings SET keep_requested = 1 WHERE id = ?", (airing["id"],)
            )
    return on_air


def cancel_save(conn: sqlite3.Connection, airing: sqlite3.Row) -> None:
    with conn:
        conn.execute("UPDATE watch_airings SET keep_requested = 0 WHERE id = ?", (airing["id"],))
        if airing["title_id"]:
            conn.execute("DELETE FROM want_anyway WHERE title_id = ?", (airing["title_id"],))


def export_span(conn: sqlite3.Connection, airing: sqlite3.Row) -> tuple[int, int]:
    """The stretch to export, padding included. Where one programme ends and the next
    starts is a guess (the longest black gap between two probes up to 25 min apart), and
    a wrong one loses part of the film. So reach back to when the previous programme was
    last seen, and on to when the next one was first seen. Trimming removes the rest."""
    end = airing["ended_at"] or airing["last_seen_at"] or int(time.time())
    # A film can be split over two airings: its own other half isn't a boundary.
    other = "(tmdb_id IS NULL OR tmdb_id IS NOT ?)"
    prev = conn.execute(
        f"""SELECT MAX(last_seen_at) FROM watch_airings
            WHERE watch_id = ? AND id != ? AND started_at < ? AND {other}""",
        (airing["watch_id"], airing["id"], airing["started_at"], airing["tmdb_id"]),
    ).fetchone()[0]
    start = airing["started_at"]
    if prev is not None:
        start = max(min(start, prev), start - REACH_BACK_S)
    following = conn.execute(
        f"""SELECT MIN(segment_ts) FROM watch_probes
            WHERE watch_id = ? AND segment_ts > ? AND airing_id IS NOT ?
              AND kind IN ('movie', 'episode') AND {other}""",
        (airing["watch_id"], airing["last_seen_at"], airing["id"], airing["tmdb_id"]),
    ).fetchone()[0]
    limit = end + WIDEN_S
    end = max(end, limit if following is None else min(following, limit))
    return start - PAD_BEFORE_S, end + PAD_AFTER_S


def _pictures_agree(conn: sqlite3.Connection, airing: sqlite3.Row) -> bool:
    """Whether a film named with medium confidence was then matched by its pictures
    (`check_continuity`) often enough to trust that one film was on."""
    n = conn.execute(
        "SELECT COUNT(*) FROM watch_probes WHERE airing_id = ? AND kind = 'unknown'",
        (airing["id"],),
    ).fetchone()[0]
    return airing["confidence"] == "medium" and n >= SAME_PICTURES


def possible_run_s(
    conn: sqlite3.Connection, airing: sqlite3.Row, next_ts: int | None = None
) -> int:
    """The longest a closed airing can have run: from the last time another programme was
    identified before it to the first time one was after it. The measured run starts at
    the first probe that recognised the film, which can be half an hour in. A series named
    by one probe only, right after an unidentified one, is no boundary: that is how a
    misread scene of the film itself looks ("Mummies Alive!" in Hercules and Xena)."""
    other = "(a.tmdb_id IS NULL OR a.tmdb_id IS NOT :tmdb)"
    ids = {
        "watch": airing["watch_id"],
        "id": airing["id"],
        "tmdb": airing["tmdb_id"],
        "start": airing["started_at"],
        "seen": airing["last_seen_at"],
    }
    start, end = airing["started_at"], airing["ended_at"]
    prev = conn.execute(
        f"""SELECT MAX(t) FROM (
                SELECT a.last_seen_at AS t FROM watch_airings a
                WHERE a.watch_id = :watch AND a.id != :id AND a.started_at < :start AND {other}
                UNION ALL
                SELECT a.segment_ts + {2 * recorder.SEGMENT_S} FROM watch_probes a
                WHERE a.watch_id = :watch AND a.airing_id IS NULL AND a.segment_ts < :start
                  AND a.kind IN ('movie', 'episode') AND {other}
                  AND NOT (
                      a.kind = 'episode'
                      AND (SELECT b.kind FROM watch_probes b
                           WHERE b.watch_id = a.watch_id AND b.segment_ts < a.segment_ts
                           ORDER BY b.segment_ts DESC LIMIT 1) IS 'unknown'
                      AND NOT EXISTS (
                          SELECT 1 FROM watch_probes b
                          WHERE b.watch_id = a.watch_id AND b.id != a.id
                            AND b.title = a.title
                            AND ABS(b.segment_ts - a.segment_ts) <= {REACH_BACK_S})))""",
        ids,
    ).fetchone()[0]
    if prev is not None:
        start = max(min(start, prev), start - REACH_BACK_S)
    following = conn.execute(
        f"""SELECT MIN(a.segment_ts) FROM watch_probes a
            WHERE a.watch_id = :watch AND a.segment_ts > :seen AND a.airing_id IS NOT :id
              AND a.kind IN ('movie', 'episode') AND {other}""",
        ids,
    ).fetchone()[0]
    after = [t for t in (following, next_ts) if t is not None]
    if after:
        end = max(end, min(*after, end + WIDEN_S))
    return end - start


def export_airing(
    conn: sqlite3.Connection,
    settings: Settings,
    watch: sqlite3.Row,
    airing: sqlite3.Row,
    *,
    notify: Callable[[str], bool] | None = None,
) -> Path | None:
    """Join the rolling segments covering `airing` (with padding), write its sidecar,
    and enqueue an ingest job. Can also be triggered manually from the UI."""
    seg_dir = watch_segments_dir(settings, watch["id"])
    start_ts, end_ts = export_span(conn, airing)
    found = [
        (s, p)
        for s, p in recorder.segments(seg_dir)
        if start_ts - recorder.SEGMENT_S - 30 <= s < end_ts
    ]
    found, dropped = recorder.drop_stand_ins(found)
    if not found:
        return None
    parts = [recorder.Part(s, p) for s, p in found]
    # What the stream lost: joined, the file has no hole to see, so ingest is told.
    first = min(start_ts, found[0][0])
    ended = airing["ended_at"] or airing["last_seen_at"]
    _, gaps = recorder.coverage(
        [s for s, _ in found], first, ended,
        [recorder.segment_length(p) or 0.0 for _, p in found], recorder.MIN_FILL_S,
    )  # fmt: skip
    gaps = [(max(a, airing["started_at"]), b) for a, b in gaps if b > airing["started_at"]]
    out_dir = settings.recordings_dir / f"watch-{airing['id']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    when = time.strftime("%Y-%m-%d %H%M", time.localtime(airing["started_at"]))
    title = airing["detected_title"] or "Unknown"
    year = airing["detected_year"] or "no-year"
    name = safe_name(f"{title} ({year}) - {watch['stream_name']} {when}")
    out = out_dir / f"{name}.ts"
    converted = recorder.join_segments(parts, out)

    t = (
        conn.execute("SELECT * FROM titles WHERE id = ?", (airing["title_id"],)).fetchone()
        if airing["title_id"]
        else None
    )
    duration_s = max(0, ended - airing["started_at"])
    sidecar = {
        "title_sq": (t["title_sq"] if t else None),
        "title_en": (t["title_en"] if t else None) or airing["detected_title"],
        "original_title": (t["original_title"] if t else None) or airing["detected_title"],
        "year": (t["year"] if t else None) or airing["detected_year"],
        "tmdb_id": (t["tmdb_id"] if t else None) or airing["tmdb_id"],
        "source_kind": "iptv",
        "source_ref": f"watch:{watch['channel_key']}:{airing['started_at']}",
        "expected_duration_s": duration_s,
        "check_language": True,
        "recording_gaps": recorder.lost_notes(
            [(int(a), int(b)) for a, b in gaps], first, airing["started_at"], ended
        ),
    }
    sidecar_path(out).write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), "utf-8")

    note = f"saved {len(parts)} segments ({duration_s // 60} min)"
    if dropped:
        note += f"; dropped {dropped} stand-in segment{'s' if dropped > 1 else ''}"
    if converted:
        note += f"; re-encoded {converted} segment{'s' if converted > 1 else ''}"
    if gaps:
        lost = sum(b - a for a, b in gaps)
        note += f"; {len(gaps)} gap{'s' if len(gaps) > 1 else ''} ({lost:.0f} s lost)"
    with conn:
        conn.execute(
            "UPDATE watch_airings SET status = 'recorded', output_path = ?, note = ? WHERE id = ?",
            (str(out), note, airing["id"]),
        )
    jobs.enqueue(conn, "ingest", {"path": str(out)})
    _notify_saved(settings, watch, airing, duration_s, notify)
    log.info("watch %s: exported %s -> %s", watch["stream_name"], title, out.name)
    return out


# ---- directory helpers ----------------------------------------------------------------


def watch_segments_dir(settings: Settings, watch_id: int) -> Path:
    return settings.watch_dir / str(watch_id) / "segments"


def watch_sheets_dir(settings: Settings, watch_id: int) -> Path:
    return settings.watch_dir / str(watch_id) / "sheets"


# ---- live view ------------------------------------------------------------------------
# The capture already writes the channel as 60 s MPEG-TS segments, which is what HLS
# plays. Serving the finished ones as a sliding live playlist lets a browser watch the
# channel a minute or two behind, without opening a second connection to the source.

ALTERNATES_S = 6 * 3600  # how long a list of a channel's other feeds is good for
LIVE_WINDOW = 5  # finished segments in the live playlist
LIVE_PTS_GAP_S = 2.0  # MPEG-TS timestamp jump that marks a capture restart / discontinuity
LIVE_WALL_MAX_DRIFT_S = 90  # wall-clock jump that marks a restart even if PTS happens to align
LIVE_STALE_S = 5 * 60  # stop serving a playlist once the newest file is this old
LIVE_MIN_TARGET_DURATION = 65  # steady TARGETDURATION floor (avoids bouncing 60->61->64)

_live_lock = threading.Lock()
_live_bounds: dict[tuple[str, int], tuple[float, float]] = {}
# watch id -> segment start -> (media sequence, discontinuity sequence, pts_start, duration).
# Sequence numbers must stay put across playlist reloads; segment names (epoch starts) aren't
# consecutive.
_live_seq: dict[int, dict[int, tuple[int, int, float, float]]] = {}
_live_target_dur: dict[int, int] = {}


def _live_probe(path: Path) -> tuple[float, float] | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None
    key = (str(path), size)
    with _live_lock:
        hit = _live_bounds.get(key)
    if hit is not None:
        return hit
    bounds = recorder.segment_bounds(path)
    if bounds is None:
        return None
    with _live_lock:
        if len(_live_bounds) > 2000:
            _live_bounds.clear()
        _live_bounds[key] = bounds
    return bounds


def live_playlist(
    seg_dir: Path,
    watch_id: int,
    *,
    window: int = LIVE_WINDOW,
    now: float | None = None,
) -> str | None:
    """An HLS live playlist of the newest finished segments, or None if there are none.
    The newest file is still being written, so it is left out."""
    all_segs = recorder.segments(seg_dir)
    if len(all_segs) < 2:
        return None
    try:
        newest_mtime = all_segs[-1][1].stat().st_mtime
    except OSError:
        return None
    if (now if now is not None else time.time()) - newest_mtime > LIVE_STALE_S:
        return None

    parts: list[tuple[int, Path, float, float]] = []
    for ts, p in all_segs[:-1][-(window + 2) :]:
        b = _live_probe(p)
        if b is not None and b[1] >= 0.5:
            parts.append((ts, p, b[0], b[1]))
    parts = parts[-window:]
    if not parts:
        return None

    with _live_lock:
        seqs = _live_seq.setdefault(watch_id, {})
        last = max(seqs.items(), default=None)
        for ts, _, start, dur in parts:
            if ts in seqs:
                last = (ts, seqs[ts])
                continue
            if last is None:
                seqs[ts] = (0, 0, start, dur)
            else:
                prev_ts, (seq, cc, prev_start, prev_dur) = last
                pts_diff = start - (prev_start + prev_dur)
                pts_jump = pts_diff < -0.5 or pts_diff > LIVE_PTS_GAP_S
                wall_jump = ts - prev_ts > prev_dur + LIVE_WALL_MAX_DRIFT_S or ts < prev_ts
                seqs[ts] = (seq + 1, cc + int(pts_jump or wall_jump), start, dur)
            last = (ts, seqs[ts])

        # If a previously served segment disappeared from the middle of the window, keep only
        # the contiguous tail after the hole so media sequence numbers stay consecutive.
        cut = 0
        for i in range(1, len(parts)):
            if seqs[parts[i][0]][0] != seqs[parts[i - 1][0]][0] + 1:
                cut = i
        if cut:
            parts = parts[cut:]

        for ts in [t for t in seqs if t < parts[0][0]]:
            del seqs[ts]

        seq0, cc0 = seqs[parts[0][0]][:2]
        needed = max(LIVE_MIN_TARGET_DURATION, *(math.ceil(dur) for _, _, _, dur in parts))
        target_dur = max(_live_target_dur.get(watch_id, LIVE_MIN_TARGET_DURATION), needed)
        _live_target_dur[watch_id] = target_dur
        entries = [(p.name, dur, seqs[ts][1]) for ts, p, _, dur in parts]

    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{target_dur}",
        f"#EXT-X-MEDIA-SEQUENCE:{seq0}",
        f"#EXT-X-DISCONTINUITY-SEQUENCE:{cc0}",
    ]
    prev_cc = cc0
    for name, dur, cc in entries:
        if cc != prev_cc:
            lines.append("#EXT-X-DISCONTINUITY")
            prev_cc = cc
        lines.append(f"#EXTINF:{dur:.3f},")
        lines.append(f"live/{name}")
    return "\n".join(lines) + "\n"


# ---- CRUD helpers ---------------------------------------------------------------------


def create_watch(
    conn: sqlite3.Connection,
    *,
    source_id: int,
    stream_name: str,
    stream_url: str,
    reserve_provider: bool = True,
    auto_record: bool = True,
    probe_interval_s: int = 300,
    keep_hours: int = 12,
) -> int:
    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (source_id,)).fetchone()
    if src is None:
        raise ValueError(f"no stream source #{source_id}")
    stream_name = stream_name.strip()
    stream_url = stream_url.strip()
    if not stream_name or not stream_url:
        raise ValueError("stream_name and stream_url are required")
    channel_key = slugify(stream_name)
    with conn:
        wid = conn.execute(
            """INSERT INTO stream_watches
                   (source_id, channel_key, stream_name, stream_url, enabled, auto_record,
                    probe_interval_s, keep_hours)
               VALUES (?, ?, ?, ?, 1, ?, ?, ?)""",
            (
                source_id,
                channel_key,
                stream_name,
                stream_url,
                int(auto_record),
                max(60, int(probe_interval_s)),
                max(2, int(keep_hours)),
            ),
        ).lastrowid
        if reserve_provider:
            conn.execute("UPDATE iptv_sources SET watch_only = 1 WHERE id = ?", (source_id,))
    return int(wid)


# ---- one-shot live probe (for CLI testing) --------------------------------------------


def probe_stream_once(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    source: sqlite3.Row,
    stream_url: str,
    seconds: int = 20,
    sheet_path: Path | None = None,
    detector: FrameDetector | None = None,
) -> ProbeResult:
    """Grab a short live clip from `stream_url`, build a contact sheet, run vision
    detection, and resolve the result against TMDB + wanted rules."""
    det = detector or detector_from_settings(settings)
    if det is None:
        raise RuntimeError("GEMINI_API_KEY is not set")
    urls = streams.stream_urls(stream_url, source["m3u_url"], streams.backups_of(source))
    resolved = streams.resolve_any(urls)
    if sheet_path is None:
        settings.watch_dir.mkdir(parents=True, exist_ok=True)
        sheet_path = settings.watch_dir / f"probe-{int(time.time())}.jpg"
    with tempfile.TemporaryDirectory(prefix="watch-once-") as tmp:
        clip = Path(tmp) / "clip.ts"
        p = subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-user_agent", streams.UA["User-Agent"], "-rw_timeout", "15000000",
             "-i", resolved, "-t", str(max(8, seconds)),
             "-map", "0:v?", "-map", "0:a?", "-c", "copy", "-f", "mpegts", str(clip)],
            capture_output=True, text=True, timeout=max(45, seconds + 30),
        )  # fmt: skip
        if p.returncode != 0 or not clip.exists() or clip.stat().st_size < 50_000:
            err = (p.stderr or "").strip().splitlines()
            raise RuntimeError(f"failed to capture stream: {err[-1] if err else 'no data'}")
        if recorder.blank(clip, seconds=min(8, seconds)):
            return ProbeResult(
                kind="blank",
                confidence="high",
                reasoning="stream is black and silent (stand-in or off-air)",
            )
        built = build_contact_sheet([clip], sheet_path)
        if built is None:
            return ProbeResult(kind="unknown", confidence="low", reasoning="no frames decoded")
        result = det(built[0])
        return resolve_probe(conn, settings, result)


# ---- continuous background Watcher thread ---------------------------------------------


def should_verify_probe(
    conn: sqlite3.Connection, watch: sqlite3.Row, probe: ProbeResult
) -> str | None:
    """Return a short reason if `probe` should be double-checked blindly by the
    stronger verifier model, or None when the primary detection can be trusted."""
    if probe.kind == "unknown":
        prev2 = conn.execute(
            "SELECT kind FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 2",
            (watch["id"],),
        ).fetchall()
        if (
            prev2
            and prev2[0]["kind"] == "unknown"
            and (len(prev2) < 2 or prev2[1]["kind"] != "unknown")
        ):
            return "stuck unknown"
        return None
    if probe.kind != "movie":
        return None
    if probe.wanted is True:
        return "wanted"
    if probe.confidence != "high":
        return f"{probe.confidence} confidence"
    cur = (
        conn.execute(
            "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
            (watch["current_airing_id"],),
        ).fetchone()
        if watch["current_airing_id"]
        else None
    )
    if cur is not None and cur["probes"] >= 2 and not _same_programme(cur, probe):
        return "switch"
    prev = conn.execute(
        "SELECT * FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
        (watch["id"],),
    ).fetchone()
    if prev is not None and prev["kind"] == "movie" and not _same_probe(prev, probe):
        return "bouncing"
    return None


def _opening_verify_segments(
    seg_dir: Path,
    segs: list[tuple[int, Path]],
    cur: sqlite3.Row | None,
) -> list[Path] | None:
    """When verifying a wanted airing whose opening was captured earlier, combine up to
    2 opening segments (which often hold the title card) with the latest segment."""
    if cur is None or cur["joined_mid"]:
        return None
    start = int(cur["started_at"])
    first_cur = segs[0][0]
    if first_cur - start < 90:
        return None
    opening = [
        p
        for s, p in recorder.segments(seg_dir)
        if start - 30 <= s <= start + 180 and s < first_cur
    ]
    if not opening:
        return None
    return opening[:2] + [segs[-1][1]]


def _unknown_stretch_segments(
    conn: sqlite3.Connection,
    seg_dir: Path,
    watch_id: int,
    segs: list[tuple[int, Path]],
) -> list[Path] | None:
    """Every buffered segment since the last identified programme, up to the probe's
    newest segment, so the verifier also sees the minutes that aired between probes
    (where the new programme's title card usually is). Past `UNKNOWN_LOOKBACK_SEGS`,
    keep the start of the stretch plus the latest 2 segments. None when the stretch adds
    nothing beyond the probe's own segments."""
    last_known = conn.execute(
        """SELECT segment_ts FROM watch_probes
           WHERE watch_id = ? AND kind IN ('movie', 'episode') AND title IS NOT NULL
           ORDER BY id DESC LIMIT 1""",
        (watch_id,),
    ).fetchone()
    end = segs[-1][0]
    # A probe covers its first segment and the one after it; start right after both.
    after = last_known["segment_ts"] + recorder.SEGMENT_S + 5 if last_known else 0
    stretch = [(s, p) for s, p in recorder.segments(seg_dir) if after < s <= end]
    if len(stretch) > UNKNOWN_LOOKBACK_SEGS:
        stretch = stretch[: UNKNOWN_LOOKBACK_SEGS - 2] + stretch[-2:]
    if len(stretch) <= len(segs):
        return None
    return [p for _, p in stretch]


def _detect(det: FrameDetector, sheet: Path, context: str | None) -> ProbeResult:
    if context and isinstance(det, (GeminiDetector, OpenAIDetector, FallbackDetector)):
        return det(sheet, context=context)
    return det(sheet)


def stack_sheets(top: Path, bottom: Path, out: Path) -> Path | None:
    """Stack two contact sheets vertically (same width, white bar between them)."""
    w = CONTINUITY_SHEET_W
    try:
        subprocess.run(
            [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(top), "-i", str(bottom),
             "-filter_complex",
             f"[0]scale={w}:-2,pad=iw:ih+16:0:0:color=white[a];[1]scale={w}:-2[b];[a][b]vstack",
             "-frames:v", "1", "-q:v", "3", str(out)],
            capture_output=True, check=True, timeout=60,
        )  # fmt: skip
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("watch: failed to stack sheets %s: %s", out.name, e)
        return None
    return out if out.exists() else None


def _continuity_reference_segments(
    conn: sqlite3.Connection, seg_dir: Path, airing: sqlite3.Row
) -> list[Path] | None:
    """The buffered segments of the open airing's latest identifying probe."""
    row = conn.execute(
        """SELECT segment_ts FROM watch_probes
           WHERE airing_id = ? AND kind IN ('movie', 'episode') AND title IS NOT NULL
           ORDER BY id DESC LIMIT 1""",
        (airing["id"],),
    ).fetchone()
    if row is None:
        return None
    ts = int(row["segment_ts"])
    # A probe covers its first segment and the one after it.
    found = [p for s, p in recorder.segments(seg_dir) if ts <= s < ts + 2 * recorder.SEGMENT_S]
    return found or None


def _title_in_doubt(
    conn: sqlite3.Connection, cur: sqlite3.Row, probe: ProbeResult, now: int
) -> bool:
    """Whether `probe`, which names a title, may be a misreading of the open film `cur`, or
    show that `cur` was one. Two sure readings are left to the hysteresis in `apply_probe`:
    a sequel looks the same to the continuity check."""
    if _same_programme(cur, probe):
        return False
    young = now - cur["started_at"] < MIN_MOVIE_S
    if probe.confidence == "high":
        return (
            probe.kind == "movie"
            and cur["confidence"] != "high"
            and young
            and not cur["keep_requested"]
        )
    if _conf_rank(probe.confidence) > _conf_rank(cur["confidence"]):
        return False
    last = conn.execute(
        "SELECT * FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
        (cur["watch_id"],),
    ).fetchone()
    # A film can end after 45 min, and its sequel may follow: believe a repeated guess then.
    return young or not _repeats_reading(last, probe)


def check_continuity(
    conn: sqlite3.Connection,
    watch: sqlite3.Row,
    probe: ProbeResult,
    sheet: Path,
    seg_dir: Path,
    det: FrameDetector,
    now: int,
) -> ProbeResult:
    """For a probe that doesn't name the open film, ask `det` whether the frames are the
    same programme as that film's last identified frames (top/bottom on one sheet). It
    compares pictures, not titles, so a wrong title on the film is not reinforced. A
    confident yes sets `probe.continues`, which keeps the film open in `apply_probe`.
    Long unidentifiable stretches (obscure 2D films with no title card in view) would
    otherwise close the film as an ad break and skip it as too short.

    A probe that names another title is asked about too when one reading is surer than the
    other, and only a high-confidence yes counts (at medium it mixed up lookalikes). The
    surer title then stands: a guess is set aside, or a guessed film gets its real name."""
    same_fn = getattr(det, "same_programme", None)
    named = probe.kind in ("movie", "episode") and bool(probe.title)
    if not (named or probe.kind == "unknown") or same_fn is None or not watch["current_airing_id"]:
        return probe
    cur = conn.execute(
        "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
        (watch["current_airing_id"],),
    ).fetchone()
    if cur is None or cur["kind"] != "movie" or now - cur["started_at"] > CONTINUITY_MAX_RUN_S:
        return probe
    if named and not _title_in_doubt(conn, cur, probe, now):
        return probe
    ref_segs = _continuity_reference_segments(conn, seg_dir, cur)
    if not ref_segs:
        return probe
    ref = build_contact_sheet(ref_segs, sheet.with_name(f"{now}-ref.jpg"))
    if ref is None:
        return probe
    stacked = stack_sheets(ref[0], sheet, sheet.with_name(f"{now}-continuity.jpg"))
    if stacked is None:
        return probe
    try:
        res = same_fn(stacked)
    except Exception as e:  # noqa: BLE001
        log.warning("watch %s: continuity check failed: %s", watch["stream_name"], e)
        return probe
    title = cur["detected_title"] or "the open film"
    log.info(
        "watch %s: continuity vs %r -> same=%s (%s)",
        watch["stream_name"],
        title,
        res.same,
        res.confidence,
    )
    verdict = "same as" if res.same else "not"
    note = f"[continuity: {verdict} {title} ({res.confidence}): {res.reasoning}]"
    probe.reasoning = f"{probe.reasoning} {note}".strip()
    if not named:
        probe.continues = res.same and res.confidence in ("high", "medium")
    elif res.same and res.confidence == "high":
        if probe.confidence == "high":
            probe.renames = True
        else:
            guess = probe.resolved_title or probe.title
            return ProbeResult(
                kind="unknown",
                confidence="low",
                is_credits=probe.is_credits,
                reasoning=f"Set aside {guess!r} ({probe.confidence}). {probe.reasoning}",
                sheet_path=probe.sheet_path,
                raw_json=probe.raw_json,
                continues=True,
            )
    return probe


def other_feeds(conn: sqlite3.Connection, watch_id: int) -> list[dict]:
    """The watched channel's other feeds: on its own provider, and on providers kept for
    watching that watch nothing now (the rest are left to recordings)."""
    w = conn.execute(
        "SELECT * FROM stream_watches WHERE id = ? AND enabled = 1", (watch_id,)
    ).fetchone()
    if w is None:
        return []
    out = []
    for src in conn.execute(
        """SELECT * FROM iptv_sources
           WHERE enabled = 1 AND (id = :own OR (watch_only = 1 AND id NOT IN
                 (SELECT source_id FROM stream_watches WHERE enabled = 1)))
           ORDER BY id = :own DESC, priority""",
        {"own": w["source_id"]},
    ).fetchall():
        try:
            found = streams.search_live_streams(src, "", limit=10**6)
        except Exception as e:  # noqa: BLE001
            log.warning("watch %s: no channel list from %s: %s", w["stream_name"], src["name"], e)
            continue
        out += [
            {
                "id": f"{src['id']}:{s.url}",
                "source_id": src["id"],
                "name": s.name,
                "stream_url": s.url,
                "provider": src["name"],
                "provider_url": src["m3u_url"],
                "provider_backups": src["backup_urls"],
            }
            for s in found
            if s.url != w["stream_url"] and same_channel(w["stream_name"], s.name, s.group)
        ]
    log.info("watch %s: other feeds: %s", w["stream_name"],
             ", ".join(f"{s['name']} ({s['provider']})" for s in out) or "none")  # fmt: skip
    return out


class Watcher(threading.Thread):
    """Continuously streams every enabled `stream_watches` row and runs periodic vision
    probes to detect and optionally record movies."""

    def __init__(
        self,
        settings: Settings,
        connect: Callable[[], sqlite3.Connection],
        *,
        detector: FrameDetector | None = None,
        verifier: FrameDetector | None = None,
        tick_s: float = 5.0,
    ):
        super().__init__(name="aircheck-watcher", daemon=True)
        self.s = settings
        self._connect = connect
        self._detector = detector
        self._verifier = verifier
        self._default_detector: FrameDetector | None = None
        self._default_verifier: FrameDetector | None = None
        self._auth_mtime: float = -1.0
        self.tick_s = tick_s
        self.captures: dict[int, recorder.Capture] = {}
        self.started_at: dict[int, int] = {}
        self.inflight: dict[int, Future] = {}
        self._force_probe: set[int] = set()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="watch-probe")
        # Films being saved, by watch: one at a time, and never beside a probe of the same
        # watch, which could reopen the film.
        self.exporting: dict[int, tuple[int, Future]] = {}
        self._export_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="watch-export")
        self._export_failed: dict[int, tuple[int, float]] = {}  # airing -> tries, retry at
        # Other feeds of a channel whose own breaks up, by watch: (looked up at, feeds).
        self.alternates: dict[int, tuple[float, list[dict]]] = {}
        self._feed_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="watch-feeds")
        self.stop_event = threading.Event()

    def trigger_probe(self, watch_id: int) -> None:
        with self._lock:
            self._force_probe.add(watch_id)

    def in_use(self) -> dict[int, int]:
        """Connections currently open for continuous channel watching, by source_id."""
        out: dict[int, int] = {}
        for c in self.captures.values():
            if c.source_id is not None:
                out[c.source_id] = out.get(c.source_id, 0) + 1
        return out

    def run(self) -> None:
        conn = self._connect()
        try:
            while not self.stop_event.is_set():
                try:
                    self.tick(conn, time.time())
                except Exception:  # noqa: BLE001
                    log.exception("watcher loop error")
                self.stop_event.wait(self.tick_s)
        finally:
            for c in self.captures.values():
                c.stop()
            self._pool.shutdown(wait=False)
            self._export_pool.shutdown(wait=False, cancel_futures=True)
            self._feed_pool.shutdown(wait=False, cancel_futures=True)
            conn.close()

    def _slot_checker(self, conn: sqlite3.Connection) -> Callable[[int, recorder.Capture], bool]:
        def has_slot(source_id: int, me: recorder.Capture) -> bool:
            row = conn.execute(
                "SELECT max_connections FROM iptv_sources WHERE id = ? AND enabled = 1",
                (source_id,),
            ).fetchone()
            if row is None:
                return False
            used = sum(
                1 for c in self.captures.values() if c is not me and c.source_id == source_id
            )
            return used < row["max_connections"]

        return has_slot

    def _find_alternates(self, watch_id: int) -> None:
        conn = self._connect()
        try:
            self.alternates[watch_id] = (time.time(), other_feeds(conn, watch_id))
        except Exception:  # noqa: BLE001
            log.exception("watch #%d: looking for other feeds failed", watch_id)
        finally:
            conn.close()

    def _watch_streams(self, conn: sqlite3.Connection, watch_id: int) -> list[dict]:
        """The watched stream, then the channel's other feeds once they were needed."""
        own = self._watch_stream_row(conn, watch_id)
        return own + self.alternates.get(watch_id, (0.0, []))[1] if own else []

    @staticmethod
    def _watch_stream_row(conn: sqlite3.Connection, watch_id: int) -> list[dict]:
        r = conn.execute(
            """SELECT w.id, w.source_id, w.stream_name AS name, w.stream_url,
                      s.name AS provider, s.m3u_url AS provider_url,
                      s.backup_urls AS provider_backups
               FROM stream_watches w JOIN iptv_sources s ON s.id = w.source_id
               WHERE w.id = ? AND w.enabled = 1 AND s.enabled = 1""",
            (watch_id,),
        ).fetchone()
        return [dict(r)] if r is not None else []

    def tick(self, conn: sqlite3.Connection, now: float) -> None:
        watches = conn.execute(
            """SELECT w.*, s.name AS provider_name, s.enabled AS provider_enabled
               FROM stream_watches w JOIN iptv_sources s ON s.id = w.source_id
               ORDER BY w.id"""
        ).fetchall()
        active_ids = {w["id"] for w in watches if w["enabled"] and w["provider_enabled"]}

        for wid in list(self.captures):
            if wid not in active_ids:
                self.captures.pop(wid).stop()
                self.alternates.pop(wid, None)
                self.started_at.pop(wid, None)
                self._save_requested(conn, wid)
                with conn:
                    conn.execute(
                        "UPDATE stream_watches SET status = 'idle', note = NULL WHERE id = ?",
                        (wid,),
                    )
                log.info("watch #%d: stopped", wid)

        for w in watches:
            wid = w["id"]
            if wid not in active_ids:
                if w["status"] != "idle":
                    with conn:
                        conn.execute(
                            "UPDATE stream_watches SET status = 'idle' WHERE id = ?", (wid,)
                        )
                continue
            cap = self.captures.get(wid)
            if cap is None:
                seg_dir = watch_segments_dir(self.s, wid)
                cap = recorder.Capture(
                    self.s,
                    f"watch-{wid}",
                    lambda wid=wid: self._watch_streams(conn, wid),
                    self._slot_checker(conn),
                    folder=seg_dir,
                    label=f"watch:{w['stream_name']}",
                )
                self.captures[wid] = cap
                self.started_at[wid] = int(now)
            cap.poll(now)
            if cap.choppy_run and now - self.alternates.get(wid, (0.0, []))[0] > ALTERNATES_S:
                self.alternates[wid] = (now, [])  # one look-up at a time
                self._feed_pool.submit(self._find_alternates, wid)
            status = (
                "streaming"
                if (cap.proc is not None and cap.played)
                else ("error" if cap.error else "idle")
            )
            note = cap.error or None
            if status != w["status"] or (note or "") != (w["note"] or ""):
                with conn:
                    conn.execute(
                        "UPDATE stream_watches SET status = ?, note = ? WHERE id = ?",
                        (status, note, wid),
                    )
            self._maybe_probe(conn, w, now)
            self._cleanup(conn, w, now)

        for wid, fut in list(self.inflight.items()):
            if fut.done():
                self.inflight.pop(wid, None)
                try:
                    fut.result()
                except Exception:  # noqa: BLE001
                    log.exception("watch #%d: probe failed", wid)
        self._export_ended(conn, now)

    def _export_ended(self, conn: sqlite3.Connection, now: float) -> None:
        """Save the films that are certainly over. They wait in the catalog, so a restart
        in between (or halfway through one) only delays them."""
        for wid, (aid, fut) in list(self.exporting.items()):
            if not fut.done():
                continue
            del self.exporting[wid]
            err = fut.exception()
            if err is None:
                self._export_failed.pop(aid, None)
                continue
            tries = self._export_failed.get(aid, (0, 0.0))[0] + 1
            log.error("watch #%d: saving airing %d failed (try %d)", wid, aid, tries, exc_info=err)
            self._export_failed[aid] = (tries, now + EXPORT_RETRY_S)
            if tries >= EXPORT_TRIES:
                self._export_failed.pop(aid)
                with conn:
                    conn.execute(
                        "UPDATE watch_airings SET status = 'failed', note = ? WHERE id = ?",
                        (f"could not be saved: {err}"[:300], aid),
                    )
        for air in due_exports(conn, now):
            wid = air["watch_id"]
            retry_at = self._export_failed.get(air["id"], (0, 0.0))[1]
            if wid in self.inflight or wid in self.exporting or now < retry_at:
                continue
            fut = self._export_pool.submit(self._run_export, air["id"], int(now))
            self.exporting[wid] = (air["id"], fut)

    def _run_export(self, airing_id: int, now: int) -> None:
        conn = self._connect()
        try:
            air = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (airing_id,)).fetchone()
            if air is None or not is_ending(air):
                return
            w = conn.execute(
                "SELECT * FROM stream_watches WHERE id = ?", (air["watch_id"],)
            ).fetchone()
            finalize_airing(conn, self.s, w, air, ended_at=air["ended_at"], next_ts=now)
        finally:
            conn.close()

    def _maybe_probe(self, conn: sqlite3.Connection, w: sqlite3.Row, now: float) -> None:
        wid = w["id"]
        if wid in self.inflight or wid in self.exporting:
            return
        with self._lock:
            forced = wid in self._force_probe
            if forced:
                self._force_probe.discard(wid)
        last = w["last_probe_at"] or 0
        interval, _ = next_probe_interval_s(conn, w, now)
        if not forced and now - last < interval:
            return
        seg_dir = watch_segments_dir(self.s, wid)
        segs = recorder.segments(seg_dir)
        done = segs[:-1] if len(segs) >= 2 else []
        if not done and segs and now - segs[-1][0] >= 45:
            done = segs[-1:]
        if not done:
            return
        recent = done[-2:]
        if not forced:
            if now - recent[-1][0] > max(300, recorder.SEGMENT_S * 5):
                return
            prev = conn.execute(
                "SELECT segment_ts FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
                (wid,),
            ).fetchone()
            if prev is not None and recent[-1][0] <= prev["segment_ts"]:
                return
        if self._detector is not None:
            det: FrameDetector | None = self._detector
            ver: FrameDetector | None = self._verifier
        else:
            auth_mtime = openai_auth.OpenAIAuthStore(self.s.openai_auth_path).mtime()
            if auth_mtime != self._auth_mtime:
                self._default_detector = detector_from_settings(self.s)
                self._default_verifier = (
                    self._verifier
                    if self._verifier is not None
                    else verifier_from_settings(self.s)
                )
                self._auth_mtime = auth_mtime
            det = self._default_detector
            ver = self._default_verifier
        if det is None:
            return
        started_at = self.started_at.get(wid, 0)
        self.inflight[wid] = self._pool.submit(
            self._run_probe, wid, recent, det, ver, int(now), started_at
        )

    def _run_probe(
        self,
        watch_id: int,
        segs: list[tuple[int, Path]],
        det: FrameDetector,
        verifier: FrameDetector | None,
        now: int,
        watch_started_at: int,
    ) -> None:
        conn = self._connect()
        try:
            watch = conn.execute(
                "SELECT * FROM stream_watches WHERE id = ?", (watch_id,)
            ).fetchone()
            if watch is None:
                return
            seg_ts = segs[0][0]
            last_dur = recorder.segment_length(segs[-1][1]) or recorder.SEGMENT_S
            seg_end_ts = round(segs[-1][0] + last_dur)
            seg_dir = watch_segments_dir(self.s, watch_id)
            sheet_dir = watch_sheets_dir(self.s, watch_id)
            sheet = sheet_dir / f"{now}.jpg"
            built = build_contact_sheet([p for _, p in segs], sheet)
            if built is None:
                probe = ProbeResult(
                    kind="blank", confidence="medium", reasoning="no decodable video frames"
                )
            else:
                ctx = continuity_hint(conn, watch, now)
                probe = (
                    det(built[0], context=ctx)
                    if isinstance(det, (GeminiDetector, OpenAIDetector, FallbackDetector))
                    else det(built[0])
                )
                probe = resolve_probe(conn, self.s, probe)
                probe = self._verify_if_needed(
                    conn, watch, probe, built[0], segs, seg_dir, now, det, verifier, bool(ctx)
                )
                probe.sheet_path = built[0]  # what is on now, not the verifier's older frames
                probe = check_continuity(conn, watch, probe, built[0], seg_dir, det, now)
            apply_probe(
                conn,
                self.s,
                watch,
                probe,
                seg_ts=seg_ts,
                seg_end_ts=seg_end_ts,
                now=now,
                watch_started_at=watch_started_at,
                seg_dir=seg_dir,
            )
            flag_unknown(conn, self.s, watch)
            log.info(
                "watch %s: probe -> %s %r (%s, %s)",
                watch["stream_name"],
                probe.kind,
                probe.resolved_title or probe.title,
                probe.resolved_year or probe.year,
                probe.confidence,
            )
        finally:
            conn.close()

    def _verify_if_needed(
        self,
        conn: sqlite3.Connection,
        watch: sqlite3.Row,
        probe: ProbeResult,
        sheet: Path,
        segs: list[tuple[int, Path]],
        seg_dir: Path,
        now: int,
        primary: FrameDetector,
        verifier: FrameDetector | None,
        had_context: bool,
    ) -> ProbeResult:
        """Double-check wanted, uncertain, or bouncing movie detections blindly (without
        continuity bias) using the stronger verifier model—and opening title-card frames
        when available. A stuck unknown is re-checked on a denser sheet covering every
        segment since the last identified programme, favouring title cards and credits."""
        reason = should_verify_probe(conn, watch, probe)
        if reason is None:
            return probe
        verify_sheet = sheet
        if probe.wanted is True:
            cur = (
                conn.execute(
                    "SELECT * FROM watch_airings WHERE id = ? AND status = 'watching'",
                    (watch["current_airing_id"],),
                ).fetchone()
                if watch["current_airing_id"]
                else None
            )
            # Another film's opening would only talk the model out of a correct reading.
            open_segs = (
                _opening_verify_segments(seg_dir, segs, cur)
                if cur is not None and _same_programme(cur, probe)
                else None
            )
            if open_segs:
                vpath = sheet.with_name(f"{now}-verify.jpg")
                vbuilt = build_contact_sheet(open_segs, vpath)
                if vbuilt is not None:
                    verify_sheet = vbuilt[0]
        verify_ctx: str | None = None
        if reason == "stuck unknown":
            stretch = _unknown_stretch_segments(conn, seg_dir, watch["id"], segs)
            if stretch:
                vpath = sheet.with_name(f"{now}-verify.jpg")
                vbuilt = build_contact_sheet(
                    stretch,
                    vpath,
                    max_frames=UNKNOWN_VERIFY_FRAMES,
                    per_seg=UNKNOWN_VERIFY_PER_SEG,
                    text_slots=UNKNOWN_VERIFY_TEXT_SLOTS,
                )
                if vbuilt is not None:
                    verify_sheet = vbuilt[0]
                    verify_ctx = UNKNOWN_STRETCH_NOTE

        if verifier is not None:
            try:
                vprobe = _detect(verifier, verify_sheet, verify_ctx)
                vprobe = resolve_probe(conn, self.s, vprobe)
                log.info(
                    "watch %s: verified (%s) %r -> %s %r (%s, %s)",
                    watch["stream_name"],
                    reason,
                    probe.resolved_title or probe.title,
                    vprobe.kind,
                    vprobe.resolved_title or vprobe.title,
                    vprobe.resolved_year or vprobe.year,
                    vprobe.confidence,
                )
                return vprobe
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "watch %s: verifier failed (%s), falling back: %s",
                    watch["stream_name"],
                    reason,
                    e,
                )

        if probe.wanted is True and (verify_sheet != sheet or had_context):
            try:
                vprobe = primary(verify_sheet)
                return resolve_probe(conn, self.s, vprobe)
            except Exception as e:  # noqa: BLE001
                log.warning("watch %s: blind fallback failed: %s", watch["stream_name"], e)
        return probe

    def _save_requested(self, conn: sqlite3.Connection, wid: int) -> None:
        """The watch was stopped: nothing will close its airing any more, so export what
        there is of one that was to be saved."""
        w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
        air = w and conn.execute(
            """SELECT * FROM watch_airings
               WHERE id = ? AND status = 'watching' AND keep_requested = 1""",
            (w["current_airing_id"],),
        ).fetchone()
        if not air:
            return
        finalize_airing(conn, self.s, w, air, ended_at=air["last_seen_at"])
        with conn:
            conn.execute("UPDATE stream_watches SET current_airing_id = NULL WHERE id = ?", (wid,))

    def _cleanup(self, conn: sqlite3.Connection, w: sqlite3.Row, now: float) -> None:
        wid = w["id"]
        keep_from = now - w["keep_hours"] * 3600
        if w["current_airing_id"]:
            air = conn.execute(
                "SELECT started_at FROM watch_airings WHERE id = ?", (w["current_airing_id"],)
            ).fetchone()
            if air is not None:
                keep_from = min(keep_from, air["started_at"] - PAD_BEFORE_S - 120)
        ending = conn.execute(
            """SELECT MIN(started_at) FROM watch_airings
               WHERE watch_id = ? AND status = 'watching' AND ended_at IS NOT NULL""",
            (wid,),
        ).fetchone()[0]
        if ending is not None:  # not saved yet
            keep_from = min(keep_from, ending - REACH_BACK_S - PAD_BEFORE_S - 120)
        seg_dir = watch_segments_dir(self.s, wid)
        for s, p in recorder.segments(seg_dir):
            if s < keep_from:
                p.unlink(missing_ok=True)
        sheet_dir = watch_sheets_dir(self.s, wid)
        if sheet_dir.is_dir():
            cutoff = now - SHEET_KEEP_S
            for p in sheet_dir.glob("*.jpg"):
                head = p.stem.split("-", 1)[0]
                if head.isdigit() and int(head) < cutoff:
                    p.unlink(missing_ok=True)
