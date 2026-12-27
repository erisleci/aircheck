"""Spoken-language check with faster-whisper (docs/DESIGN.md, "Ingest", step 3).

Up to 5 clips of 30 seconds from spread-out positions. Only clips with at least
10 seconds of speech count: on less, Whisper's guesses are close to random
(measured on real dubbed films, 2026-11-07). The decision averages each
language's probability over the clips, weighted by seconds of speech, so one
English song or a short noisy clip can't outvote the dialogue.

Each clip is opened separately, and the check confirms the seek landed.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

log = logging.getLogger(__name__)

POSITIONS = (0.2, 0.45, 0.7, 0.3, 0.55, 0.8, 0.12, 0.62, 0.38, 0.88)
CLIP_S = 30
CLIPS = 5
MIN_CLIPS = 3
MIN_SPEECH_S = 10
SQ_MIN = 0.4  # weighted mean sq probability to call it Albanian
OTHER_MIN = 0.6  # weighted mean of one other language to call it that language
SQ_MAX_FOR_OTHER = 0.15  # ...as long as sq stays this low


@dataclass
class Clip:
    at_s: int
    speech_s: int
    probs: dict[str, float]  # the top languages, plus sq always

    @property
    def top(self) -> list[tuple[str, float]]:
        return sorted(self.probs.items(), key=lambda x: -x[1])[:3]


@dataclass
class LangResult:
    verdict: Literal["sq", "other", "unsure"]
    lang: str | None  # 'sq', the other language, or None when unsure
    clips: list[Clip] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "verdict": self.verdict,
            "lang": self.lang,
            "scores": self.scores,
            "clips": [{"at_s": c.at_s, "speech_s": c.speech_s, "top": c.top} for c in self.clips],
        }


class LanguageDetector(Protocol):
    def __call__(self, path: Path) -> LangResult: ...


def weighted_scores(clips: list[Clip]) -> dict[str, float]:
    total = sum(c.speech_s for c in clips)
    if not total:
        return {}
    langs = {lang for c in clips for lang in c.probs}
    scores = {
        lang: sum(c.probs.get(lang, 0.0) * c.speech_s for c in clips) / total for lang in langs
    }
    return {k: round(v, 3) for k, v in sorted(scores.items(), key=lambda x: -x[1])[:4]}


def decide(clips: list[Clip]) -> LangResult:
    scores = weighted_scores(clips)
    if len(clips) < MIN_CLIPS:
        return LangResult("unsure", None, clips, scores)
    sq = scores.get("sq", 0.0)
    if sq >= SQ_MIN:
        return LangResult("sq", "sq", clips, scores)
    best = max((k for k in scores if k != "sq"), key=scores.get, default=None)
    if best and scores[best] >= OTHER_MIN and sq <= SQ_MAX_FOR_OTHER:
        return LangResult("other", best, clips, scores)
    return LangResult("unsure", None, clips, scores)


class WhisperDetector:
    """Loads the model on first use. One check at a time (the model isn't shared)."""

    def __init__(self, model: str = "small", download_root: Path | None = None):
        self.model_name = model
        self.download_root = download_root
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            log.info("loading whisper model %s", self.model_name)
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(self.download_root) if self.download_root else None,
            )
        return self._model

    def probs(self, audio) -> dict[str, float]:
        """Each language's probability for up to 30 s of mono 16 kHz float samples."""
        with self._lock:
            _, _, ranked = self._load().detect_language(audio)
        return dict(ranked)

    def __call__(self, path: Path) -> LangResult:
        with self._lock:
            model = self._load()
            clips: list[Clip] = []
            for frac in POSITIONS:
                if len(clips) == CLIPS:
                    break
                audio, at_s, duration = _clip(path, frac)
                if duration and abs(at_s - duration * frac) > 120:
                    raise RuntimeError(f"seek to {duration * frac:.0f}s landed at {at_s:.0f}s")
                _, info = model.transcribe(audio, language=None, vad_filter=True)
                if info.duration_after_vad < MIN_SPEECH_S:
                    continue
                ranked = sorted(info.all_language_probs, key=lambda x: -x[1])
                probs = {lang: round(p, 3) for lang, p in ranked[:5]}
                probs.setdefault("sq", round(dict(ranked).get("sq", 0.0), 3))
                clips.append(Clip(round(at_s), round(info.duration_after_vad), probs))
            result = decide(clips)
            log.info("language %s %s from %d clips", result.verdict, result.scores, len(clips))
            return result


def _frames(container, stream):
    """Decoded frames, skipping damaged packets: one must not fail the whole import."""
    import av

    for packet in container.demux(stream):
        try:
            yield from packet.decode()
        except av.error.InvalidDataError:
            continue


def _clip(path: Path, frac: float):
    import av
    import numpy as np

    c = av.open(str(path))
    try:
        duration = (c.duration or 0) / 1e6
        stream = c.streams.audio[0]
        if duration:
            c.seek(int(duration * frac * 1e6))
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks, got, start = [], 0, None
        for frame in _frames(c, stream):
            if start is None and frame.pts is not None:
                start = float(frame.pts * stream.time_base)
            for f in rs.resample(frame):
                a = f.to_ndarray().flatten()
                chunks.append(a)
                got += len(a)
            if got >= CLIP_S * 16000:
                break
        if not chunks:
            return np.zeros(16000, dtype=np.float32), start or 0.0, duration
        return np.concatenate(chunks).astype(np.float32) / 32768.0, start or 0.0, duration
    finally:
        c.close()
