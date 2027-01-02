"""Voice-actor recognition (docs/DESIGN.md, "Voice recognition").

Every analysed film copy is cut into speech turns (Silero VAD), the turns are grouped into
voices (average-linkage clustering of CAM++ turn embeddings), and each voice that speaks
long enough gets one pooled embedding from two speaker models (CAM++ and ResNet34). Films whose
cast the archive knows are the training set: every actor who appears in enough of them is
mined out of the cluster bags (EM-DD), and the prototypes score the voices of films that have no
cast (AS-Norm, then a logistic calibration fitted out of fold). Confident matches become the
copy's cast; the rest wait on the Review page. Voices that sing in English (songs the dub left
as they were) are found with Whisper and kept out of both enrolment and scoring. Copies of
unknown dub are also checked against the casts of the dubs the archive lists for the film.

Pure NumPy plus onnxruntime and ffmpeg: no scipy, scikit-learn or kaldi.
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
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import jobs
from .normalize import fold, normalize, person_key
from .reference import dub_key, other_numbered_dub

log = logging.getLogger(__name__)

MODELS: tuple[str, ...] = ("campp", "r34")
ENSEMBLE_MODEL = "ensemble"
AUTO_PROB = 0.95
SUGGEST_PROB = 0.50
DUB_SUGGEST_PROB = 0.70
MIN_ENROLL_FILMS = 3
MIN_ENROLL_SPEECH_S = 15.0
MIN_SCORE_SPEECH_S = 8.0
MAX_CLIP_S = 15.0
CALIBRATOR_KEY = "voice_calibrator"
# A voice that sounds English and not at all Albanian is a song left undubbed. Only English
# counts: short Albanian clips are now and then taken for Hungarian or the like.
SONG_EN_MIN = 0.4
SONG_SQ_MAX = 0.03

MODEL_FILES: dict[str, tuple[str, str]] = {
    "vad": (
        "silero_vad.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    ),
    "campp": (
        "wespeaker_en_voxceleb_CAM++_LM.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "wespeaker_en_voxceleb_CAM++_LM.onnx",
    ),
    "r34": (
        "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "wespeaker_en_voxceleb_resnet34_LM.onnx",
    ),
}

SR = 16000
VAD_WIN = 512  # 32 ms
MAX_TURNS = 360
TURN_MIN_S, TURN_MAX_S = 1.5, 8.0
TURN_EMB_S = 4.0
CHUNK_S, MAX_CHUNKS, MIN_CHUNK2_S = 20.0, 2, 8.0
MIN_CLUSTER_S, MIN_CLUSTER_TURNS = 8.0, 3
MAX_CLUSTERS = 26
GAP = np.zeros(int(0.05 * SR), np.float32)
FADE = int(0.01 * SR)
SENTINEL_IDX = -1  # "analysed, no usable voices": keeps the copy out of the backlog

# ---- models ----------------------------------------------------------------------------


def voice_models_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "voice"


def missing_models(models_dir: Path) -> list[str]:
    d = voice_models_dir(models_dir)
    return [k for k, (fname, _url) in MODEL_FILES.items() if not (d / fname).is_file()]


def ensure_models(models_dir: Path, *, download: bool = True) -> dict[str, Path]:
    """Paths of the ONNX files by key ('vad', 'campp', 'r34'), downloading what is missing."""
    d = voice_models_dir(models_dir)
    out: dict[str, Path] = {}
    for key, (fname, url) in MODEL_FILES.items():
        p = d / fname
        if not p.is_file():
            if not download:
                raise FileNotFoundError(f"voice model {fname} is missing from {d}")
            _download(url, p)
        out[key] = p
    return out


def _download(url: str, dest: Path) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    log.info("downloading voice model %s", url)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        if tmp.stat().st_size < 100_000:
            raise RuntimeError(f"voice model download from {url} is too small")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


_SESSIONS: dict[tuple[str, int], object] = {}
_SESSIONS_LOCK = threading.Lock()


def _session(path: Path, threads: int):
    import onnxruntime as ort

    key = (str(path), threads)
    with _SESSIONS_LOCK:
        s = _SESSIONS.get(key)
        if s is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, threads)
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            _SESSIONS[key] = s
        return s


# ---- audio front end ---------------------------------------------------------------------


@lru_cache(maxsize=4)
def _mel_bank(num_bins: int, n_fft: int, sr: int) -> np.ndarray:
    """Kaldi's triangular mel filters over the n_fft/2 lower FFT bins, 20 Hz to Nyquist."""

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    n_bins = n_fft // 2
    freq = np.arange(n_bins) * (sr / n_fft)
    m = mel(freq)
    lo, hi = mel(20.0), mel(sr / 2.0)
    delta = (hi - lo) / (num_bins + 1)
    b = np.arange(num_bins)[:, None]
    left = lo + b * delta
    center = lo + (b + 1) * delta
    right = lo + (b + 2) * delta
    up = (m[None, :] - left) / (center - left)
    down = (right - m[None, :]) / (right - center)
    return np.maximum(0.0, np.minimum(up, down))


def kaldi_fbank(
    x: np.ndarray, *, sr: int = 16000, num_bins: int = 80, scale: float = 32768.0
) -> np.ndarray:
    """(T, num_bins) log-mel features of float audio x in [-1, 1], as Kaldi's fbank with a
    Hamming window makes them (25 ms frames every 10 ms, DC removed, 0.97 pre-emphasis, no
    dither), then the per-utterance mean taken off (CMN; no variance normalisation: the
    wespeaker models were trained that way). Empty (0, num_bins) when x is under one frame."""
    fl, fs, n_fft = int(sr * 0.025), int(sr * 0.010), 512
    x = np.asarray(x, np.float32).astype(np.float64) * scale
    if len(x) < fl:
        return np.zeros((0, num_bins), np.float32)
    n = 1 + (len(x) - fl) // fs
    frames = np.lib.stride_tricks.sliding_window_view(x, fl)[::fs][:n].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre *= 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(fl) / (fl - 1))
    power = np.abs(np.fft.rfft(pre, n=n_fft, axis=1)) ** 2
    mel = power[:, : n_fft // 2] @ _mel_bank(num_bins, n_fft, sr).T
    feats = np.log(np.maximum(mel, np.finfo(np.float32).eps))
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


def _l2(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


class _Encoder:
    """One speaker-embedding ONNX model: float audio -> L2-normalised vector."""

    def __init__(self, path: Path, threads: int):
        self.sess = _session(path, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[0].name

    def embed(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if len(x) < 400:
            x = np.pad(x, (0, 400 - len(x)))
        f = kaldi_fbank(x)
        e = self.sess.run([self.out], {self.inp: f[None]})[0][0]
        return _l2(np.asarray(e, np.float32))


def _decode(path: Path) -> np.ndarray:
    """Mono 16 kHz int16 samples of the first audio stream, through one ffmpeg pipe."""
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {r.stderr.decode(errors='replace')}")
    return np.frombuffer(r.stdout, dtype=np.int16)


def _to_float(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32768.0


def _vad_probs(x16: np.ndarray, vad_path: Path) -> np.ndarray:
    """Silero v4 speech probability for each 32 ms frame."""
    s = _session(vad_path, 1)
    h = np.zeros((2, 1, 64), np.float32)
    c = np.zeros((2, 1, 64), np.float32)
    n = len(x16) // VAD_WIN
    out = np.empty(n, np.float32)
    blk = 60 * SR // VAD_WIN * VAD_WIN
    i = 0
    for a in range(0, n * VAD_WIN, blk):
        f = _to_float(x16[a : min(a + blk, n * VAD_WIN)])
        for j in range(len(f) // VAD_WIN):
            p, h, c = s.run(None, {"x": f[j * VAD_WIN : (j + 1) * VAD_WIN][None], "h": h, "c": c})
            out[i] = p[0, 0]
            i += 1
    return out


def _segments_from_probs(p, thr=0.78, neg=0.50, min_sil=0.20, min_len=0.25, pad=0.06):
    """Speech segments (start_s, end_s, mean_prob): one opens above thr, stays open while the
    probability is above neg, and closes after min_sil of quiet."""
    fr = VAD_WIN / SR
    segs = []
    i, n = 0, len(p)
    sil_frames = int(round(min_sil / fr))
    while i < n:
        if p[i] < thr:
            i += 1
            continue
        a = last = j = i
        while j < n:
            if p[j] >= neg:
                last = j
            elif j - last > sil_frames:
                break
            j += 1
        b = last + 1
        if (b - a) * fr >= min_len:
            segs.append((max(a * fr - pad, 0.0), b * fr + pad, float(p[a:b].mean())))
        i = max(j, b)
    return segs


def _split_turns(x16, segs, min_s=TURN_MIN_S, max_s=TURN_MAX_S):
    """Cut speech segments into turns of min_s..max_s, a long one at its quietest spot so no
    turn ends mid-word if it can be helped. Shorter than min_s is dropped."""
    out = []
    hop = SR // 100
    for a, b, pv in segs:
        stack = [(a, b)]
        while stack:
            s, e = stack.pop()
            d = e - s
            if d < min_s:
                continue
            if d <= max_s:
                out.append((s, e, pv))
                continue
            lo, hi = s + min_s, e - min_s
            seg = x16[int(lo * SR) : int(hi * SR)].astype(np.float32)
            nfr = len(seg) // hop
            if nfr < 5:
                out.append((s, s + max_s, pv))
                stack.append((s + max_s, e))
                continue
            en = (seg[: nfr * hop].reshape(nfr, hop) ** 2).mean(1)
            en = np.convolve(en, np.ones(5) / 5, "same")
            pos = lo + (np.arange(nfr) + 0.5) * 0.01
            score = np.log(en + 1.0) + 0.002 * np.abs((pos - s) - max_s * 0.6) * 100
            cut = float(pos[int(np.argmin(score))])
            stack.append((cut, e))
            stack.append((s, cut))
    out.sort()
    return out


# ---- clustering ---------------------------------------------------------------------------


def ahc_average(emb: np.ndarray, k_target: int, dist_thr: float = 0.45) -> np.ndarray:
    """Average-linkage (UPGMA) agglomerative clustering of unit vectors by cosine distance.

    Merges the closest pair until k_target clusters are left. With k_target <= 0 it merges
    while the closest pair is nearer than dist_thr instead. Returns 0-based labels (N,),
    numbered by first appearance. Exact Lance-Williams updates, fine up to a few hundred rows."""
    emb = np.asarray(emb, np.float64)
    n = len(emb)
    if n == 0:
        return np.zeros(0, np.int64)
    d = 1.0 - emb @ emb.T
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    active = np.ones(n, bool)
    members = [[i] for i in range(n)]
    nn = d.argmin(axis=1)
    nn_d = d[np.arange(n), nn]
    n_clusters = n
    while n_clusters > 1 and (k_target <= 0 or n_clusters > k_target):
        i = int(np.argmin(np.where(active, nn_d, np.inf)))
        j = int(nn[i])
        if k_target <= 0 and d[i, j] > dist_thr:
            break
        # merge j into i
        si, sj = size[i], size[j]
        new = (si * d[i] + sj * d[j]) / (si + sj)
        d[i, :] = new
        d[:, i] = new
        d[i, i] = np.inf
        d[j, :] = np.inf
        d[:, j] = np.inf
        size[i] = si + sj
        active[j] = False
        members[i] += members[j]
        members[j] = []
        nn_d[j] = np.inf
        n_clusters -= 1
        for r in np.flatnonzero(active):
            if r == i or nn[r] == i or nn[r] == j:
                nn[r] = int(d[r].argmin())
                nn_d[r] = d[r, nn[r]]
            elif d[r, i] < nn_d[r]:
                nn[r], nn_d[r] = i, d[r, i]
    labels = np.empty(n, np.int64)
    for lab, idx in enumerate(sorted((m for m in members if m), key=min)):
        labels[idx] = lab
    return labels


# ---- analysing a copy ---------------------------------------------------------------------


def _clip_audio(x16: np.ndarray, turns) -> np.ndarray:
    """The turns' audio joined with 50 ms of silence, each turn faded in and out."""
    parts = []
    for s, e, *_ in turns:
        a = _to_float(x16[int(s * SR) : int(e * SR)]).copy()
        if len(a) > 2 * FADE:
            a[:FADE] *= np.linspace(0, 1, FADE, dtype=np.float32)
            a[-FADE:] *= np.linspace(1, 0, FADE, dtype=np.float32)
        parts += [a, GAP]
    return np.concatenate(parts)


def _pooled(x16, turns, members, enc: _Encoder) -> np.ndarray:
    """One embedding of a cluster's cleanest turns: up to MAX_CHUNKS chunks of <= CHUNK_S
    seconds, embedded separately and averaged by length."""
    chunks: list[tuple[list, float]] = []
    cur: list = []
    tot = 0.0
    for i in members:
        s, e, _v = turns[i]
        if tot + (e - s) > CHUNK_S and cur:
            chunks.append((cur, tot))
            cur, tot = [], 0.0
            if len(chunks) == MAX_CHUNKS:
                break
        if tot + (e - s) <= CHUNK_S:
            cur.append(turns[i])
            tot += e - s
    if cur and len(chunks) < MAX_CHUNKS:
        chunks.append((cur, tot))
    if len(chunks) > 1 and chunks[-1][1] < MIN_CHUNK2_S:
        chunks.pop()
    acc = 0
    for tl, t in chunks:
        acc = acc + t * enc.embed(_clip_audio(x16, sorted(tl)))
    return _l2(np.asarray(acc, np.float32))


def _representative_clips(turns, members, order, n_clips=3) -> list[list[float]]:
    """Up to n_clips (start_s, end_s) ranges of 5-10 s that are good to listen to: the
    cleanest turns first, joined with a neighbour of the same voice when under a second
    apart, so a clip reads as speech rather than a fragment."""
    by_time = sorted(members, key=lambda i: turns[i][0])
    pos = {i: k for k, i in enumerate(by_time)}
    chosen: list[tuple[float, float]] = []
    for i in order:
        k = pos[i]
        s, e, _ = turns[i]
        lo = hi = k
        while e - s < 5.0:
            grew = False
            if hi + 1 < len(by_time):
                ns, ne, _ = turns[by_time[hi + 1]]
                if ns - e < 1.0 and ne - s <= 10.0:
                    e, hi, grew = ne, hi + 1, True
            if e - s < 5.0 and lo > 0:
                ps, pe, _ = turns[by_time[lo - 1]]
                if s - pe < 1.0 and e - ps <= 10.0:
                    s, lo, grew = ps, lo - 1, True
            if not grew:
                break
        if e - s > 10.0:
            mid = (s + e) / 2
            s, e = mid - 5.0, mid + 5.0
        if any(s < b and a < e for a, b in chosen):
            continue
        chosen.append((s, e))
        if len(chosen) == n_clips:
            break
    return [[round(a, 2), round(b, 2)] for a, b in chosen]


def _eligible_sql() -> str:
    return (
        "c.title_id IS NOT NULL AND t.kind = 'movie' AND c.health = 'ok'"
        " AND (c.audio_lang IS NULL OR c.audio_lang IN ('', 'sq'))"
    )


def analyze_copy(
    conn: sqlite3.Connection,
    copy_id: int,
    models_dir: Path,
    *,
    force: bool = False,
    threads: int = 2,
    download_models: bool = True,
) -> int:
    """Find the voices in one copy and store their embeddings. Returns the number of voice
    clusters kept (0 when nothing usable was said). Already analysed copies are left alone
    unless force is set."""
    row = conn.execute("SELECT id, path FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if row is None:
        raise LookupError(f"no copy {copy_id}")
    have = conn.execute(
        "SELECT count(*) FROM voice_clusters WHERE copy_id = ? AND cluster_idx >= 0 "
        "AND model = 'campp'",
        (copy_id,),
    ).fetchone()[0]
    done = conn.execute(
        "SELECT 1 FROM voice_clusters WHERE copy_id = ? LIMIT 1", (copy_id,)
    ).fetchone()
    if done and not force:
        return have
    paths = ensure_models(models_dir, download=download_models)
    path = Path(row["path"])
    if not path.is_file():
        raise FileNotFoundError(f"copy {copy_id}: {path} is missing")
    t0 = time.time()
    x16 = _decode(path)
    kept = _analyse_audio(x16, paths, threads)
    with conn:
        conn.execute("DELETE FROM voice_clusters WHERE copy_id = ?", (copy_id,))
        if not kept:
            conn.execute(
                """INSERT INTO voice_clusters (copy_id, model, cluster_idx, speech_s, turn_count,
                       embedding) VALUES (?, 'campp', ?, 0, 0, ?)""",
                (copy_id, SENTINEL_IDX, b""),
            )
        for idx, c in enumerate(kept):
            for model in MODELS:
                conn.execute(
                    """INSERT INTO voice_clusters (copy_id, model, cluster_idx, speech_s,
                           turn_count, mean_vad, intra_cos, embedding, clips_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        copy_id, model, idx, c["speech_s"], c["turns"], c["vad"], c["intra"],
                        c["emb"][model].astype(np.float32).tobytes(), json.dumps(c["clips"]),
                    ),
                )  # fmt: skip
    log.info("voice: copy %s: %d voices in %.0fs", copy_id, len(kept), time.time() - t0)
    return len(kept)


def _analyse_audio(x16: np.ndarray, paths: dict[str, Path], threads: int) -> list[dict]:
    p = _vad_probs(x16, paths["vad"])
    turns = _split_turns(x16, _segments_from_probs(p))
    if len(turns) < MIN_CLUSTER_TURNS:
        return []
    if len(turns) > MAX_TURNS:
        pick = np.linspace(0, len(turns) - 1, MAX_TURNS).round().astype(int)
        turns = [turns[i] for i in pick]
    enc = {m: _Encoder(paths[m], threads) for m in MODELS}
    # one embedding per turn (<= 4 s from its middle) to group the turns into voices
    E = []
    for s, e, _ in turns:
        mid, half = (s + e) / 2, min(e - s, TURN_EMB_S) / 2
        E.append(
            enc["campp"].embed(_to_float(x16[int((mid - half) * SR) : int((mid + half) * SR)]))
        )
    E = np.stack(E)
    # centring is for clustering only: the saved embeddings stay raw
    C = _l2(E - E.mean(0))
    k_target = min(max(12, min(26, len(turns) // 10)), 26)
    lab = ahc_average(C, k_target)
    dur_all = np.array([t[1] - t[0] for t in turns])
    clusters = []
    for cid in np.unique(lab):
        idx = np.flatnonzero(lab == cid)
        dur = float(dur_all[idx].sum())
        if dur < MIN_CLUSTER_S or len(idx) < MIN_CLUSTER_TURNS:
            continue
        cen = _l2(E[idx].mean(0))
        cs = E[idx] @ cen
        order = idx[np.argsort(-cs)]
        vad = float(np.average([turns[i][2] for i in idx], weights=dur_all[idx]))
        clusters.append((dur, order, idx, float(cs.mean()), vad))
    clusters.sort(key=lambda c: -c[0])
    kept = []
    for dur, order, idx, intra, vad in clusters[:MAX_CLUSTERS]:
        kept.append(
            {
                "speech_s": dur,
                "turns": len(idx),
                "intra": intra,
                "vad": vad,
                "emb": {m: _pooled(x16, turns, order, enc[m]) for m in MODELS},
                "clips": _representative_clips(turns, list(idx), list(order)),
            }
        )
    return kept


# ---- which copies, which people -------------------------------------------------------------


def _song_sql(alias: str = "v") -> str:
    """True for a voice that was checked and sings in English; false while unchecked."""
    return (
        f"(coalesce({alias}.lang_en, 0) >= {SONG_EN_MIN}"
        f" AND coalesce({alias}.lang_sq, 1) <= {SONG_SQ_MAX})"
    )


def _read_clips(path: Path, clips: list[list[float]]) -> np.ndarray:
    """The clips' audio joined, mono 16 kHz float, at most 30 s of it."""
    parts = []
    for s, e in clips:
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{s:.2f}", "-t", f"{e - s:.2f}",
            "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-",
        ]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0:
            parts.append(_to_float(np.frombuffer(r.stdout, np.int16)))
    return np.concatenate(parts)[: 30 * SR] if parts else np.zeros(0, np.float32)


def unchecked_voices(conn: sqlite3.Connection, copy_id: int | None = None) -> list[sqlite3.Row]:
    """Voices whose language is not known yet, those behind an open match first."""
    return conn.execute(
        f"""SELECT v.copy_id, v.cluster_idx, c.path,
                   (SELECT v2.clips_json FROM voice_clusters v2 WHERE v2.copy_id = v.copy_id
                      AND v2.cluster_idx = v.cluster_idx
                    ORDER BY (v2.model = 'campp') DESC LIMIT 1) AS clips_json,
                   EXISTS (SELECT 1 FROM voice_predictions p WHERE p.copy_id = v.copy_id
                      AND p.cluster_idx = v.cluster_idx
                      AND p.status IN ('auto', 'suggested')) AS open_match
            FROM voice_clusters v JOIN copies c ON c.id = v.copy_id
            JOIN titles t ON t.id = c.title_id
            WHERE v.cluster_idx >= 0 AND v.lang_sq IS NULL AND {_eligible_sql()}
              AND (? IS NULL OR v.copy_id = ?)
            GROUP BY v.copy_id, v.cluster_idx
            ORDER BY open_match DESC, v.copy_id, v.cluster_idx""",
        (copy_id, copy_id),
    ).fetchall()


def check_languages(
    conn: sqlite3.Connection,
    detect: Callable[[np.ndarray], dict[str, float]],
    *,
    copy_id: int | None = None,
    budget_s: float | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, int]:
    """Find the voices that are English songs, and score the copies that have one again without
    it. Stops after budget_s. {'checked', 'songs', 'remaining'}: remaining leaves out copies
    whose file is gone."""
    todo = unchecked_voices(conn, copy_id)
    there = {p: Path(p).is_file() for p in {r["path"] for r in todo}}
    todo = [r for r in todo if there[r["path"]]]
    t0 = time.monotonic()
    checked = 0
    songs: dict[int, int] = defaultdict(int)
    for r in todo:
        if budget_s is not None and time.monotonic() - t0 >= budget_s:
            break
        if progress:
            progress(checked, len(todo), "checking languages")
        x = _read_clips(Path(r["path"]), json.loads(r["clips_json"] or "[]"))
        probs = detect(x) if len(x) >= SR else {}  # nothing to hear: not called a song
        sq, en = float(probs.get("sq", 0.0)), float(probs.get("en", 0.0))
        with conn:
            conn.execute(
                "UPDATE voice_clusters SET lang_sq = ?, lang_en = ? "
                "WHERE copy_id = ? AND cluster_idx = ?",
                (sq, en, r["copy_id"], r["cluster_idx"]),
            )
        checked += 1
        if en >= SONG_EN_MIN and sq <= SONG_SQ_MAX:
            songs[r["copy_id"]] += 1
    for cid in songs:
        score_copy(conn, cid)
    return {
        "checked": checked,
        "songs": sum(songs.values()),
        "remaining": len(todo) - checked,
    }


def unanalyzed_copies(conn: sqlite3.Connection, *, limit: int | None = None) -> list[sqlite3.Row]:
    """Healthy Albanian-audio movie copies on disk that have no voice analysis yet."""
    rows = conn.execute(
        f"""SELECT c.id, c.id AS copy_id, c.title_id, c.path, c.dub_label, c.duration_s,
                   t.title_en, t.year
            FROM copies c JOIN titles t ON t.id = c.title_id
            WHERE {_eligible_sql()}
              AND NOT EXISTS (SELECT 1 FROM voice_clusters v WHERE v.copy_id = c.id)
            ORDER BY c.id"""
    ).fetchall()
    rows = [r for r in rows if Path(r["path"]).is_file()]
    return rows[:limit] if limit is not None else rows


_ZERO_WIDTH = re.compile("[\u200b-\u200d\ufeff]")
_JUNK_PERSON = re.compile(r"[\[\]?]|https?://|\.(?:html?|com|org|net)\b", re.IGNORECASE)


def _clean_name(name: str | None) -> str:
    return _ZERO_WIDTH.sub("", name or "").strip()


def _valid_person_name(name: str | None) -> bool:
    s = _clean_name(name)
    if not s or _JUNK_PERSON.search(s):
        return False
    k = normalize(s)
    if len(k) < 2 or not any(ch.isalpha() for ch in k):
        return False
    return k not in {"unknown", "various", "additional voices"}


def _pkey(name: str | None) -> str:
    return person_key(_clean_name(name))


@dataclass
class _People:
    canon: dict[int, int]  # any ref_people id -> the canonical one
    by_key: dict[str, int]
    name: dict[int, str]
    photo: dict[int, str | None]

    def of(self, person_id: int | None, name: str | None) -> int | None:
        if person_id is not None and person_id in self.canon:
            return self.canon[person_id]
        return self.by_key.get(_pkey(name)) if name else None


def _people(conn: sqlite3.Connection) -> _People:
    """One canonical row per person: the archives list the same actor under several pages,
    so people are told apart by normalised name, preferring the row with a photo."""
    ppl = _People({}, {}, {}, {})
    for r in conn.execute("SELECT id, name, photo FROM ref_people ORDER BY (photo IS NULL), id"):
        if not _valid_person_name(r["name"]):
            continue
        k = _pkey(r["name"]) or f"#{r['id']}"
        cid = ppl.by_key.setdefault(k, r["id"])
        ppl.canon[r["id"]] = cid
        if cid == r["id"]:
            ppl.name[cid] = _clean_name(r["name"])
            ppl.photo[cid] = r["photo"]
    return ppl


def _archive_dubs(conn: sqlite3.Connection, ppl: _People, title_id: int) -> list[dict]:
    """The archive's dubs of a film that name a cast: voice-sourced credits do not count."""
    dubs = []
    rows = conn.execute(
        """SELECT d.id, d.studio, d.name FROM ref_dubs d
           JOIN ref_titles rt ON rt.id = d.ref_title_id
           WHERE rt.title_id = ? AND rt.source <> 'voice'
             AND EXISTS (SELECT 1 FROM ref_credits c WHERE c.dub_id = d.id AND c.kind = 'cast')
           ORDER BY d.id""",
        (title_id,),
    ).fetchall()
    for d in rows:
        cast: list[int] = []
        for c in conn.execute(
            "SELECT person_id, name FROM ref_credits WHERE dub_id = ? AND kind = 'cast' "
            "ORDER BY position",
            (d["id"],),
        ):
            p = ppl.of(c["person_id"], c["name"])
            if p is not None and p not in cast:
                cast.append(p)
        dubs.append(
            {"id": d["id"], "studio": d["studio"], "name": d["name"], "key": dub_key(d["studio"]),
             "cast": cast}
        )  # fmt: skip
    return dubs


def _cast_state(
    conn: sqlite3.Connection, ppl: _People, title_id: int, label: str | None
) -> tuple[str, set[int], list[dict]]:
    """How the archive stands for this copy's dub: 'known' (a dub of the copy's studio names
    its cast), 'inferred' (the label is unknown and the film has one dub), 'ambiguous' (label
    unknown, several dubs) or 'none'. Also gives the cast and the film's archive dubs."""
    dubs = _archive_dubs(conn, ppl, title_id)
    if not dubs:
        return "none", set(), dubs
    want = dub_key(label)
    if want:
        mine = [
            d for d in dubs
            if d["key"] == want and d["cast"] and not other_numbered_dub(d["studio"], label)
        ]  # fmt: skip
        if not mine:
            return "none", set(), dubs
        return "known", set(max(mine, key=lambda d: len(d["cast"]))["cast"]), dubs
    keys = {d["key"] for d in dubs}
    if len(dubs) == 1 or (len(keys) == 1 and None not in keys):
        return "inferred", set(max(dubs, key=lambda d: len(d["cast"]))["cast"]), dubs
    return "ambiguous", set(), dubs


# ---- embeddings out of the database -----------------------------------------------------------


@dataclass
class _Voices:
    """One copy's voice clusters, ready to score or enrol."""

    copy_id: int
    title_id: int
    dub_label: str
    raw: np.ndarray  # (K, D) L2-normalised, not centred
    dur: np.ndarray  # (K,) seconds of speech
    intra: np.ndarray  # (K,)
    idx: list[int]  # cluster_idx of each row
    clips: list[list]  # per row: [[start_s, end_s], ...]
    X: np.ndarray | None = None  # globally centred, unit length
    cast: set[int] | None = None
    partial: bool = False  # True when cast comes only from partial human-accepted voices


def _load_clusters(conn: sqlite3.Connection, copy_id: int | None = None) -> dict[int, dict]:
    """copy_id -> {cluster_idx: {speech_s, intra, clips, emb: {model: vector}}} for healthy
    Albanian-audio movie copies, without the voices that are English songs."""
    sql = f"""SELECT v.copy_id, v.model, v.cluster_idx, v.speech_s, v.intra_cos, v.embedding,
                     v.clips_json
              FROM voice_clusters v JOIN copies c ON c.id = v.copy_id
              JOIN titles t ON t.id = c.title_id
              WHERE v.cluster_idx >= 0 AND NOT {_song_sql()} AND {_eligible_sql()}"""
    args: tuple = ()
    if copy_id is not None:
        sql += " AND v.copy_id = ?"
        args = (copy_id,)
    out: dict[int, dict] = defaultdict(dict)
    for r in conn.execute(sql, args):
        cl = out[r["copy_id"]].setdefault(
            r["cluster_idx"],
            {"speech_s": r["speech_s"], "intra": r["intra_cos"], "clips": [], "emb": {}},
        )
        cl["emb"][r["model"]] = np.frombuffer(r["embedding"], np.float32)
        if r["model"] == "campp" or not cl["clips"]:
            cl["clips"] = json.loads(r["clips_json"] or "[]")
    return out


def _embedding_kind(clusters: dict[int, dict]) -> str:
    """The model the stored embeddings are used as: both together when any cluster has both."""
    single = {m: 0 for m in MODELS}
    both = 0
    for per in clusters.values():
        for cl in per.values():
            have = [m for m in MODELS if m in cl["emb"]]
            if len(have) == len(MODELS):
                both += 1
            elif have:
                single[have[0]] += 1
    if both:
        return ENSEMBLE_MODEL
    return max(MODELS, key=lambda m: single[m]) if any(single.values()) else ENSEMBLE_MODEL


def _vector(cl: dict, kind: str) -> np.ndarray | None:
    if kind == ENSEMBLE_MODEL:
        if not all(m in cl["emb"] for m in MODELS):
            return None
        return _l2(np.concatenate([_l2(cl["emb"][m]) for m in MODELS]))
    return _l2(cl["emb"][kind]) if kind in cl["emb"] else None


def _voices(
    per: dict[int, dict], copy_id: int, title_id: int, label: str, kind: str
) -> _Voices | None:
    rows = []
    for idx in sorted(per):
        v = _vector(per[idx], kind)
        if v is not None:
            rows.append((idx, v, per[idx]))
    if not rows:
        return None
    return _Voices(
        copy_id, title_id, label,
        np.stack([r[1] for r in rows]),
        np.array([r[2]["speech_s"] for r in rows], np.float32),
        np.array([r[2]["intra"] for r in rows], np.float32),
        [r[0] for r in rows],
        [r[2]["clips"] for r in rows],
    )  # fmt: skip


# ---- calibration ------------------------------------------------------------------------------

FEATURES = 6  # raw score, AS-Norm, margin, log1p(speech), intra-cluster cosine, log1p(films)
_HEURISTIC = {
    "mean": [0.0] * FEATURES,
    "scale": [1.0] * FEATURES,
    "w": [0.0, 1.0, 0.5, 0.0, 0.0, 0.0],
    "b": -3.5,
}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> dict:
    """L2-regularised logistic regression on standardised features (Newton/IRLS). With too
    few positives or negatives to learn from it returns a fixed sigmoid of the AS-Norm score
    and margin instead."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    if len(y) < 20 or y.sum() < 5 or (1 - y).sum() < 5:
        return {k: list(v) if isinstance(v, list) else v for k, v in _HEURISTIC.items()}
    mean = X.mean(0)
    scale = np.maximum(X.std(0), 1e-6)
    Z = np.hstack([(X - mean) / scale, np.ones((len(X), 1))])
    reg = l2 * np.eye(Z.shape[1])
    reg[-1, -1] = 0.0  # the bias is not shrunk
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = _sigmoid(Z @ w)
        grad = Z.T @ (p - y) + reg @ w
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return {"mean": mean.tolist(), "scale": scale.tolist(), "w": w[:-1].tolist(), "b": float(w[-1])}


def _predict(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64).reshape(-1, FEATURES)
    z = ((X - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["w"])
    return _sigmoid(z + model["b"]).astype(np.float32)


# ---- enrolment ----------------------------------------------------------------------------------


@dataclass
class _Proto:
    vec: np.ndarray
    quality: float
    n_films: int
    speech_s: float
    sample: tuple[int, float, float] | None  # copy id, start_s, end_s of a clean clip


def _enroll_actors(
    bags: list[_Voices],
    min_films: int,
    min_enroll_s: float = MIN_ENROLL_SPEECH_S,
    lambda_neg: float = 0.75,
) -> dict[int, _Proto]:
    """Diverse-density mining: for each person who is in at least min_films of the bags, the
    point in voice space that the voices of their films come near and the other films' do not.

    Every sufficiently long cluster across an actor's positive films is considered as a seed
    (not only the longest protagonist clusters), ranked directly by positive-minus-negative
    discriminative score so supporting actors do not collapse onto hubs or co-stars. A second
    pass resolves colliding prototypes (cos > 0.82) by letting the stronger actor claim its
    shared-film clusters and re-mining the other."""
    films: list[tuple[_Voices, np.ndarray]] = []  # bag, rows long enough to enrol from
    for b in bags:
        rows = np.flatnonzero(b.dur >= min_enroll_s)
        if len(rows):
            films.append((b, rows))
    people: dict[int, list[int]] = defaultdict(list)
    for fi, (b, _) in enumerate(films):
        for p in b.cast or ():
            people[p].append(fi)
    enrolled = sorted(p for p, fis in people.items() if len(fis) >= min_films)
    if not enrolled:
        return {}
    all_x = np.vstack([b.X[rows] for b, rows in films])
    sizes = [len(rows) for _, rows in films]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    slices = [slice(int(s), int(s) + n) for s, n in zip(starts, sizes, strict=True)]

    def mine_one(
        pos: list[int], neg: np.ndarray, blocked: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        pos_bags: list[tuple[np.ndarray, np.ndarray]] = []
        cands_list: list[np.ndarray] = []
        cand_pos_idx: list[np.ndarray] = []
        for p_i, fi in enumerate(pos):
            sl = slices[fi]
            xf = all_x[sl]
            df = films[fi][0].dur[films[fi][1]]
            if blocked is not None:
                keep = ~blocked[sl]
                if keep.any():
                    xf, df = xf[keep], df[keep]
            pos_bags.append((xf, df))
            cands_list.append(xf)
            cand_pos_idx.append(np.full(len(xf), p_i, dtype=np.int32))
        cand = np.vstack(cands_list)
        own_pos = np.concatenate(cand_pos_idx)
        k_hard = min(len(neg), max(8, 2 * len(pos)))
        k_pos = max(min(3, len(pos)), int(math.ceil(0.6 * len(pos))))
        sims_all = cand @ all_x.T
        fmax_all = np.maximum.reduceat(sims_all, starts, axis=1)
        # Exclude each seed's own film so a single-film outlier never scores 1.0 against itself.
        pos_fmax = fmax_all[:, pos].copy()
        if len(pos) > 1:
            pos_fmax[np.arange(len(cand)), own_pos] = -9.0
            k_other = max(min(2, len(pos) - 1), int(math.ceil(0.5 * (len(pos) - 1))))
            pos_top = np.sort(pos_fmax, axis=1)[:, -k_other:].mean(axis=1)
        else:
            pos_top = pos_fmax[:, 0]
        if len(neg):
            neg_s = np.partition(fmax_all[:, neg], -k_hard, axis=1)[:, -k_hard:].mean(axis=1)
            seed_score = pos_top - 0.85 * neg_s
        else:
            seed_score = pos_top
        n_seeds = min(8, len(cand))
        T = cand[np.argsort(-seed_score)[:n_seeds]].copy()
        R = T.shape[0]
        for _ in range(10):
            f_sims = np.array([(xf @ T.T).max(axis=0) for xf, _ in pos_bags])
            # Equal weight over the top k_pos positive films so no single film can dominate.
            top_films = np.argsort(f_sims, axis=0)[-k_pos:, :]  # (k_pos, R)
            f_mask = np.zeros_like(f_sims, dtype=np.float32)
            f_mask[top_films, np.arange(R)[None, :]] = 1.0 / k_pos
            pos_vec = np.zeros_like(T)
            for fi_i, (xf, df) in enumerate(pos_bags):
                active = f_mask[fi_i] > 0
                if not active.any():
                    continue
                logits = ((xf @ T.T) + 0.02 * np.log1p(df)[:, None]) / 0.06
                logits -= logits.max(axis=0, keepdims=True)
                w = np.exp(logits)
                w /= w.sum(axis=0, keepdims=True)
                pos_vec += (w.T @ xf) * f_mask[fi_i][:, None]
            neg_vec = np.zeros_like(T)
            if len(neg):
                sims = all_x @ T.T
                fmax = np.maximum.reduceat(sims, starts, axis=0)[neg, :]
                hard = np.argpartition(fmax, -k_hard, axis=0)[-k_hard:, :]
                for r in range(R):
                    acc = np.zeros(T.shape[1], np.float32)
                    cnt = 0
                    for h in hard[:, r]:
                        if fmax[h, r] > 0.15:
                            sl = slices[int(neg[h])]
                            acc += all_x[sl.start + int(np.argmax(sims[sl, r]))]
                            cnt += 1
                    if cnt:
                        neg_vec[r] = acc / cnt
            T_new = _l2(0.65 * _l2(pos_vec - lambda_neg * neg_vec) + 0.35 * T)
            done = float(np.max(np.linalg.norm(T_new - T, axis=1))) < 1e-4
            T = T_new
            if done:
                break
        p_all = np.sort(np.array([(xf @ T.T).max(axis=0) for xf, _ in pos_bags]), axis=0)
        # Drop the single highest-scoring positive film when ranking restarts (leave-best-1-out).
        p_cross = p_all[-k_pos:-1].mean(axis=0) if k_pos >= 2 and len(pos) >= 2 else p_all[-1]
        if len(neg):
            n_max = np.maximum.reduceat(all_x @ T.T, starts, axis=0)[neg, :]
            n_hard = np.partition(n_max, -k_hard, axis=0)[-k_hard:, :].mean(axis=0)
            q = p_cross - n_hard
        else:
            q = p_cross
        best = int(np.argmax(q))
        return T[best].astype(np.float32), float(q[best])

    # Pass 1: independent discriminative EM-DD per actor (never treat partial-cast films as negs)
    full_neg_idx = np.array([fi for fi, (b, _) in enumerate(films) if not b.partial], np.int32)
    raw: dict[int, tuple[np.ndarray, float]] = {}
    pos_sets = {p: set(people[p]) for p in enrolled}
    for p in enrolled:
        pos = people[p]
        neg = np.setdiff1d(full_neg_idx, pos)
        raw[p] = mine_one(pos, neg)

    # Pass 2: resolve colliding prototypes (co-occurring actors grabbing the same voice)
    order = sorted(
        enrolled,
        key=lambda p: (len(people[p]) * max(raw[p][1], 0.01), raw[p][1]),
        reverse=True,
    )
    final: dict[int, tuple[np.ndarray, float]] = {}
    accepted: list[tuple[int, np.ndarray]] = []
    for p in order:
        vec, q = raw[p]
        colliders = [ap for ap, avec in accepted if float(np.dot(vec, avec)) > 0.82]
        if colliders:
            blocked = np.zeros(len(all_x), dtype=bool)
            for ap in colliders:
                avec = final[ap][0]
                for fi in people[p]:
                    if fi in pos_sets[ap]:
                        sl = slices[fi]
                        sims = all_x[sl] @ avec
                        blocked[sl.start + int(np.argmax(sims))] = True
                        blocked[sl] |= sims > 0.50
            pos = people[p]
            neg = np.setdiff1d(full_neg_idx, pos)
            vec2, q2 = mine_one(pos, neg, blocked=blocked)
            if q2 > 0.0 or q <= 0.0:
                vec, q = vec2, q2
        final[p] = (vec, q)
        accepted.append((p, vec))

    # Pick each actor's clearest representative sample clip (maximising sim + margin over co-stars)
    out: dict[int, _Proto] = {}
    for p in enrolled:
        vec, quality = final[p]
        pos = people[p]
        best_score, sample, speech = -9.0, None, 0.0
        for fi in pos:
            b, rows = films[fi]
            xf = b.X[rows]
            sims = xf @ vec
            k = int(np.argmax(sims))
            speech += float(b.dur[rows[k]])
            clips = b.clips[rows[k]]
            if not clips:
                continue
            rivals = [
                float(xf[k] @ final[ap][0]) for ap in (b.cast or ()) if ap != p and ap in final
            ]
            margin = float(sims[k]) - max(rivals) if rivals else float(sims[k])
            clip_score = float(sims[k]) + 0.5 * margin + 0.05 * float(b.intra[rows[k]])
            if clip_score > best_score:
                best_score = clip_score
                sample = (b.copy_id, float(clips[0][0]), float(clips[0][1]))
        out[p] = _Proto(vec, quality, len(pos), speech, sample)
    return out


def _asnorm_stats(
    protos: dict[int, _Proto], bags: list[_Voices], cohort_n: int = 150
) -> dict[int, tuple[float, float]]:
    """Each actor's impostor score distribution: the top cohort_n similarities between the
    prototype and the voices of films that do not have the actor in their cast."""
    people = sorted(protos)
    rows, film_of = [], []
    for fi, b in enumerate(bags):
        m = b.dur >= MIN_SCORE_SPEECH_S
        if m.any():
            rows.append(b.X[m])
            film_of += [fi] * int(m.sum())
    if not rows:
        return {p: (0.0, 1.0) for p in people}
    X = np.vstack(rows)
    film_of = np.array(film_of)
    sims = X @ np.stack([protos[p].vec for p in people]).T
    out = {}
    for j, p in enumerate(people):
        bad = np.array([b.partial or p in (b.cast or ()) for b in bags])
        s = sims[~bad[film_of], j]
        if not len(s):
            out[p] = (0.0, 1.0)
            continue
        top = np.partition(s, -cohort_n)[-cohort_n:] if len(s) > cohort_n else s
        out[p] = (float(top.mean()), float(max(top.std(), 0.04)))
    return out


class _Scorer:
    """Scores a copy's voices against the enrolled actors."""

    def __init__(self, kind, mean, people, P, mu, sd, n_films, calib):
        self.kind = kind
        self.mean = mean  # global centre of the training voices
        self.people = people  # canonical person id of each prototype
        self.P = P  # (A, D)
        self.mu, self.sd = mu, sd
        self.log_films = np.log1p(np.asarray(n_films, np.float32))
        self.calib = calib

    def center(self, raw: np.ndarray) -> np.ndarray:
        return _l2(raw - self.mean)

    def features(self, X, dur, intra) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A, FEATURES) per actor at their best voice, the voice's row, and the (K, A)
        normalised score matrix. AS-Norm both ways: the actor's impostor scores and the
        voice's scores against the other actors."""
        A = len(self.people)
        raw = X @ self.P.T
        z = (raw - self.mu[None, :]) / self.sd[None, :]
        if A >= 10:
            k = min(80, A)
            top = np.partition(raw, -k, axis=1)[:, -k:]
            mu_k = top.mean(axis=1, keepdims=True)
            sd_k = np.maximum(top.std(axis=1, keepdims=True), 0.04)
            s = 0.5 * (z + (raw - mu_k) / sd_k)
        else:
            s = z
        ar = np.arange(A)
        best = np.argmax(s, axis=0)
        smax = s[best, ar]
        if A >= 2:
            part = np.partition(s, -2, axis=1)
            b1, b2 = part[:, -1], part[:, -2]
            other = np.where(smax >= b1[best] - 1e-6, b2[best], b1[best])
            margin = smax - other
        else:
            margin = np.zeros(A, np.float32)
        F = np.column_stack(
            [raw[best, ar], smax, margin, np.log1p(dur[best]), intra[best], self.log_films]
        ).astype(np.float32)
        return F, best, s

    def probs(self, F: np.ndarray) -> np.ndarray:
        return _predict(self.calib, F)


def _oof_features(
    bags: list[_Voices], min_films: int, folds: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Score every training film with prototypes enrolled without it (title-grouped folds):
    the features of each (film, actor) pair and whether the actor is in the film's cast."""
    full_bags = [b for b in bags if not b.partial]
    titles = sorted({b.title_id for b in full_bags})
    order = np.random.default_rng(42).permutation(len(titles))
    fold_of = {titles[i]: int(r) % folds for r, i in enumerate(order)}
    F, Y = [], []
    for f in range(folds):
        train = [b for b in bags if b.partial or fold_of.get(b.title_id) != f]
        test = [b for b in full_bags if fold_of[b.title_id] == f]
        if not test:
            continue
        protos = _enroll_actors(train, min_films)
        if len(protos) < 2:
            continue
        stats = _asnorm_stats(protos, train)
        ids = sorted(protos)
        sc = _Scorer(
            ENSEMBLE_MODEL, 0.0, ids,
            np.stack([protos[p].vec for p in ids]),
            np.array([stats[p][0] for p in ids], np.float32),
            np.array([stats[p][1] for p in ids], np.float32),
            [protos[p].n_films for p in ids],
            _HEURISTIC,
        )  # fmt: skip
        for b in test:
            m = b.dur >= MIN_SCORE_SPEECH_S
            if not m.any():
                continue
            feats, _, _ = sc.features(b.X[m], b.dur[m], b.intra[m])
            F.append(feats)
            Y.append(np.array([p in (b.cast or ()) for p in ids], np.float32))
    if not F:
        return np.zeros((0, FEATURES), np.float32), np.zeros(0, np.float32)
    return np.vstack(F), np.concatenate(Y)


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, np.float32).tobytes()).decode()


def _unb64(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), np.float32)


@dataclass
class EnrollStats:
    known_films: int
    enrolled_actors: int
    scored_copies: int
    auto_applied: int
    suggested: int
    dub_checks: int


def _eligible_copies(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        f"""SELECT c.id, c.title_id, c.dub_label FROM copies c JOIN titles t ON t.id = c.title_id
            WHERE {_eligible_sql()} ORDER BY c.id"""
    ).fetchall()


def enroll_and_score(
    conn: sqlite3.Connection,
    *,
    min_films: int = MIN_ENROLL_FILMS,
    auto_prob: float = AUTO_PROB,
    suggest_prob: float = SUGGEST_PROB,
    progress: Callable[[int, int, str], None] | None = None,
) -> EnrollStats:
    """Enrol every actor who is in enough films of known cast, calibrate, then score the
    copies that have no cast and check the copies of unknown dub."""

    def tick(done: int, total: int, label: str) -> None:
        if progress:
            progress(done, total, label)

    ppl = _people(conn)
    clusters = _load_clusters(conn)
    kind = _embedding_kind(clusters)
    rows = {r["id"]: r for r in _eligible_copies(conn)}
    # training bags: copies whose dub's cast the archive names, plus the voices people accepted
    accepted: dict[int, set[int]] = defaultdict(set)
    for r in conn.execute(
        "SELECT copy_id, person_id FROM voice_predictions WHERE status = 'accepted'"
    ):
        accepted[r["copy_id"]].add(ppl.canon.get(r["person_id"], r["person_id"]))
    bags: list[_Voices] = []
    others: list[_Voices] = []
    for cid, per in clusters.items():
        r = rows.get(cid)
        if r is None:
            continue
        v = _voices(per, cid, r["title_id"], r["dub_label"], kind)
        if v is None:
            continue
        state, cast, _ = _cast_state(conn, ppl, r["title_id"], r["dub_label"])
        is_full = state in ("known", "inferred") and bool(cast)
        known = (cast if is_full else set()) | accepted.get(cid, set())
        if known:
            v.cast = known
            v.partial = not is_full
            bags.append(v)
        else:
            v.cast = set()
            others.append(v)
    stats = EnrollStats(len(bags), 0, 0, 0, 0, 0)
    tick(0, 1, f"{len(bags)} films with a known cast")
    if len(bags) < min_films:
        return stats

    allx = np.vstack([b.raw for b in bags])
    w = np.maximum(1.0, np.concatenate([b.dur for b in bags]))
    mean = np.average(allx, axis=0, weights=w).astype(np.float32)
    for b in bags:
        b.X = _l2(b.raw - mean)
    for b in others:
        b.X = _l2(b.raw - mean)

    tick(0, 3, "enrolling actors")
    protos = _enroll_actors(bags, min_films)
    stats.enrolled_actors = len(protos)
    if not protos:
        return stats
    ids = sorted(protos)
    asn = _asnorm_stats(protos, bags)

    tick(1, 3, "calibrating")
    calib = dict(_HEURISTIC)
    mode = "heuristic"
    if len(bags) >= 10:
        F, Y = _oof_features(bags, min_films)
        calib = _fit_logistic(F, Y)
        mode = "logistic" if calib["w"] != _HEURISTIC["w"] else "heuristic"
        log.info(
            "voice: calibration on %d out-of-fold pairs (%d positive): %s", len(Y), Y.sum(), mode
        )

    scorer = _Scorer(
        kind, mean, ids,
        np.stack([protos[p].vec for p in ids]),
        np.array([asn[p][0] for p in ids], np.float32),
        np.array([asn[p][1] for p in ids], np.float32),
        [protos[p].n_films for p in ids],
        calib,
    )  # fmt: skip
    with conn:
        conn.execute("DELETE FROM voice_actors")
        for p in ids:
            pr = protos[p]
            conn.execute(
                """INSERT INTO voice_actors (person_id, model, n_films, speech_s, quality,
                       embedding, asnorm_mu, asnorm_sd, sample_copy_id, sample_start_s,
                       sample_end_s)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    p, kind, pr.n_films, pr.speech_s, pr.quality, pr.vec.tobytes(),
                    asn[p][0], asn[p][1], *(pr.sample or (None, None, None)),
                ),
            )  # fmt: skip
        conn.execute(
            "INSERT OR REPLACE INTO app_state (key, value, updated_at) VALUES (?, ?, unixepoch())",
            (
                CALIBRATOR_KEY,
                json.dumps(
                    {
                        "kind": kind,
                        "mean": _b64(mean),
                        "calib": calib,
                        "mode": mode,
                        "films": len(bags),
                        "actors": len(ids),
                        "at": int(time.time()),
                    }
                ),  # fmt: skip
            ),
        )

    tick(2, 3, "scoring copies")
    to_score = list(others) + [v for v in bags if v.partial]
    for n, v in enumerate(to_score):
        tick(n, len(to_score), f"copy {v.copy_id}")
        res = _score_voices(conn, ppl, scorer, v, auto_prob, suggest_prob)
        stats.scored_copies += 1
        stats.auto_applied += res["auto"]
        stats.suggested += res["suggested"]
        stats.dub_checks += res["dub_checks"]
    # Full-cast copies: drop any stale machine predictions from before they got an archive cast,
    # and run closed-set dub checks on unknown-label single-dub copies.
    for v in bags:
        if v.partial:
            continue
        _clear_machine_rows(conn, v.copy_id, predictions=True)
        if dub_key(v.dub_label) is None:
            res = _score_voices(conn, ppl, scorer, v, auto_prob, suggest_prob, predictions=False)
            stats.dub_checks += res["dub_checks"]
    log.info("voice: %s", stats)
    return stats


def _load_scorer(conn: sqlite3.Connection) -> _Scorer | None:
    row = conn.execute("SELECT value FROM app_state WHERE key = ?", (CALIBRATOR_KEY,)).fetchone()
    if row is None:
        return None
    cal = json.loads(row["value"])
    actors = conn.execute(
        "SELECT * FROM voice_actors WHERE model = ? ORDER BY person_id", (cal["kind"],)
    ).fetchall()
    if not actors:
        return None
    return _Scorer(
        cal["kind"],
        _unb64(cal["mean"]),
        [a["person_id"] for a in actors],
        np.stack([np.frombuffer(a["embedding"], np.float32) for a in actors]),
        np.array([a["asnorm_mu"] for a in actors], np.float32),
        np.array([a["asnorm_sd"] for a in actors], np.float32),
        [a["n_films"] for a in actors],
        cal["calib"],
    )


def score_copy(
    conn: sqlite3.Connection,
    copy_id: int,
    *,
    auto_prob: float = AUTO_PROB,
    suggest_prob: float = SUGGEST_PROB,
) -> dict[str, int]:
    """Score one analysed copy with the stored prototypes and calibration, without enrolling
    again. {'auto', 'suggested', 'dub_checks'}: what was written."""
    zero = {"auto": 0, "suggested": 0, "dub_checks": 0}
    scorer = _load_scorer(conn)
    c = conn.execute(
        f"""SELECT c.id, c.title_id, c.dub_label FROM copies c JOIN titles t ON t.id = c.title_id
            WHERE c.id = ? AND {_eligible_sql()}""",
        (copy_id,),
    ).fetchone()
    if scorer is None or c is None:
        return zero
    per = _load_clusters(conn, copy_id).get(copy_id)
    if not per:
        _clear_machine_rows(conn, copy_id, predictions=True)
        return zero
    v = _voices(per, copy_id, c["title_id"], c["dub_label"], scorer.kind)
    if v is None:
        return zero
    v.X = scorer.center(v.raw)
    ppl = _people(conn)
    return _score_voices(conn, ppl, scorer, v, auto_prob, suggest_prob)


def _score_voices(
    conn: sqlite3.Connection,
    ppl: _People,
    sc: _Scorer,
    v: _Voices,
    auto_prob: float,
    suggest_prob: float,
    *,
    predictions: bool = True,
) -> dict[str, int]:
    res = {"auto": 0, "suggested": 0, "dub_checks": 0}
    m = v.dur >= MIN_SCORE_SPEECH_S
    if not m.any():
        _clear_machine_rows(conn, v.copy_id, predictions)
        return res
    feats, best, s = sc.features(v.X[m], v.dur[m], v.intra[m])
    state, _, dubs = _cast_state(conn, ppl, v.title_id, v.dub_label)
    if predictions and state in ("none", "ambiguous"):
        rows = np.flatnonzero(m)
        probs = sc.probs(feats)
        res.update(
            _write_predictions(conn, v, sc, feats, probs, rows[best], auto_prob, suggest_prob)
        )
    if dub_key(v.dub_label) is None and state in ("inferred", "ambiguous"):
        asnorm = feats[:, 1]
        res["dub_checks"] = _write_dub_checks(conn, v.copy_id, sc, asnorm, dubs)
    return res


def _clear_machine_rows(conn: sqlite3.Connection, copy_id: int, predictions: bool) -> None:
    before = _credit_set(conn, copy_id)
    with conn:
        if predictions:
            conn.execute(
                "DELETE FROM voice_predictions WHERE copy_id = ? "
                "AND status IN ('auto', 'suggested')",
                (copy_id,),
            )
        conn.execute(
            "DELETE FROM voice_dub_checks WHERE copy_id = ? AND status = 'suggested'", (copy_id,)
        )
    if before != _credit_set(conn, copy_id):
        sync_voice_credits(conn, copy_id)


def _credit_set(conn: sqlite3.Connection, copy_id: int) -> frozenset[int]:
    return frozenset(
        r[0]
        for r in conn.execute(
            "SELECT person_id FROM voice_predictions WHERE copy_id = ? "
            "AND status IN ('auto', 'accepted')",
            (copy_id,),
        )
    )


def _write_predictions(
    conn, v: _Voices, sc: _Scorer, feats, probs, rows, auto_prob, suggest_prob
) -> dict[str, int]:
    """Refresh a copy's machine-made predictions; what a person decided is kept as it is."""
    before = _credit_set(conn, v.copy_id)
    decided = {
        r["person_id"]
        for r in conn.execute(
            "SELECT person_id FROM voice_predictions WHERE copy_id = ? "
            "AND status IN ('accepted', 'rejected')",
            (v.copy_id,),
        )
    }
    order = [a for a in np.argsort(-probs) if probs[a] >= suggest_prob][:40]
    keep, res = [], {"auto": 0, "suggested": 0}
    with conn:
        for a in order:
            pid = sc.people[a]
            if pid in decided:
                continue
            speech = float(math.expm1(feats[a, 3]))
            status = (
                "auto" if probs[a] >= auto_prob and speech >= MIN_ENROLL_SPEECH_S else "suggested"
            )
            keep.append(pid)
            res[status] += 1
            conn.execute(
                """INSERT INTO voice_predictions (copy_id, person_id, model, cluster_idx, raw_score,
                       asnorm, margin, speech_s, intra_cos, prob, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (copy_id, person_id) DO UPDATE SET model = excluded.model,
                       cluster_idx = excluded.cluster_idx, raw_score = excluded.raw_score,
                       asnorm = excluded.asnorm, margin = excluded.margin,
                       speech_s = excluded.speech_s, intra_cos = excluded.intra_cos,
                       prob = excluded.prob, status = excluded.status
                   WHERE voice_predictions.status IN ('auto', 'suggested')""",
                (
                    v.copy_id, pid, sc.kind, v.idx[int(rows[a])], float(feats[a, 0]),
                    float(feats[a, 1]), float(feats[a, 2]), speech, float(feats[a, 4]),
                    float(probs[a]), status,
                ),
            )  # fmt: skip
        stale = [
            r["person_id"]
            for r in conn.execute(
                "SELECT person_id FROM voice_predictions WHERE copy_id = ? "
                "AND status IN ('auto', 'suggested')",
                (v.copy_id,),
            )
            if r["person_id"] not in keep
        ]
        for pid in stale:
            conn.execute(
                "DELETE FROM voice_predictions WHERE copy_id = ? AND person_id = ?",
                (v.copy_id, pid),
            )
    after = _credit_set(conn, v.copy_id)
    if before != after or after:
        sync_voice_credits(conn, v.copy_id)
    return res


def _write_dub_checks(
    conn: sqlite3.Connection, copy_id: int, sc: _Scorer, asnorm: np.ndarray, dubs: list[dict]
) -> int:
    """How strongly the copy's voices match each listed dub's enrolled cast, against the
    voices of everyone else enrolled."""
    index = {p: i for i, p in enumerate(sc.people)}
    best_per_studio: dict[str, dict] = {}
    for d in dubs:
        if not d["studio"] or not d["key"]:
            continue
        cur = best_per_studio.get(d["key"])
        if cur is None or len(d["cast"]) > len(cur["cast"]):
            best_per_studio[d["key"]] = d
    cands = []
    for d in best_per_studio.values():
        mine = [index[p] for p in d["cast"] if p in index]
        if len(mine) < 2:
            continue
        rest = np.setdiff1d(np.arange(len(sc.people)), mine)
        top = np.sort(asnorm[mine])[::-1][: math.ceil(len(mine) / 2)]
        score = float(top.mean() - (asnorm[rest].mean() if len(rest) else 0.0))
        cands.append(
            {
                "dub": d,
                "score": score,
                "enrolled": len(mine),
                "matched": int((asnorm[mine] >= 2.0).sum()),
            }  # fmt: skip
        )
    n = 0
    keep = []
    with conn:
        for c in cands:
            others = [o["score"] for o in cands if o is not c]
            gap = float(np.clip(c["score"] - max(others), -2.0, 2.0)) if others else 0.0
            prob = float(_sigmoid(1.6 * (c["score"] - 2.0) + 0.8 * gap))
            if prob < DUB_SUGGEST_PROB or c["matched"] < 2:
                continue
            d = c["dub"]
            keep.append(d["id"])
            n += 1
            conn.execute(
                """INSERT INTO voice_dub_checks (copy_id, dub_id, studio, score, matched_n,
                       enrolled_n, cast_n, prob, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'suggested')
                   ON CONFLICT (copy_id, dub_id) DO UPDATE SET studio = excluded.studio,
                       score = excluded.score, matched_n = excluded.matched_n,
                       enrolled_n = excluded.enrolled_n, cast_n = excluded.cast_n,
                       prob = excluded.prob
                   WHERE voice_dub_checks.status = 'suggested'""",
                (copy_id, d["id"], d["studio"], c["score"], c["matched"], c["enrolled"],
                 len(d["cast"]), prob),
            )  # fmt: skip
        for r in conn.execute(
            "SELECT dub_id FROM voice_dub_checks WHERE copy_id = ? AND status = 'suggested'",
            (copy_id,),
        ).fetchall():
            if r["dub_id"] not in keep:
                conn.execute(
                    "DELETE FROM voice_dub_checks WHERE copy_id = ? AND dub_id = ?",
                    (copy_id, r["dub_id"]),
                )
    return n


# ---- the voices as credits --------------------------------------------------------------------


def _nfo_once(conn: sqlite3.Connection, title_id: int | None) -> None:
    if title_id is not None and not jobs.pending(conn, "nfo", "title_id", title_id):
        jobs.enqueue(conn, "nfo", {"title_id": title_id})


def sync_voice_credits(conn: sqlite3.Connection, copy_id: int) -> int:
    """Make the copy's voice-sourced credits match its automatic and accepted predictions.
    One ref_titles row (source 'voice', page 'copy-<id>') holds them; it goes when the last
    prediction does. A cast the archive already names for the copy's dub is never replaced.
    Returns the number of credits the copy has afterwards."""
    c = conn.execute(
        "SELECT c.id, c.title_id, c.dub_label, t.animated, t.title_sq, t.title_en, "
        "t.original_title, t.year FROM copies c LEFT JOIN titles t ON t.id = c.title_id "
        "WHERE c.id = ?",
        (copy_id,),
    ).fetchone()
    if c is None or c["title_id"] is None:
        return 0
    page = f"copy-{copy_id}"
    ref = conn.execute(
        "SELECT id FROM ref_titles WHERE source = 'voice' AND page = ?", (page,)
    ).fetchone()
    ppl = _people(conn)
    state, _, _ = _cast_state(conn, ppl, c["title_id"], c["dub_label"])
    preds = conn.execute(
        """SELECT p.person_id, r.name FROM voice_predictions p
           JOIN ref_people r ON r.id = p.person_id
           WHERE p.copy_id = ? AND p.status IN ('auto', 'accepted') ORDER BY p.prob DESC""",
        (copy_id,),
    ).fetchall()
    if state in ("known", "inferred") or not preds:
        if ref is not None:
            with conn:
                conn.execute("DELETE FROM ref_titles WHERE id = ?", (ref["id"],))
            _nfo_once(conn, c["title_id"])
        return 0
    studio = c["dub_label"].removesuffix(" Dub") if dub_key(c["dub_label"]) else None
    names = [(r["person_id"], r["name"]) for r in preds]
    if ref is not None:
        have = [
            (r["person_id"], r["name"])
            for r in conn.execute(
                """SELECT cr.person_id, cr.name FROM ref_credits cr
                   JOIN ref_dubs d ON d.id = cr.dub_id
                   WHERE d.ref_title_id = ? AND cr.kind = 'cast' ORDER BY cr.position""",
                (ref["id"],),
            )
        ]
        same_studio = conn.execute(
            "SELECT 1 FROM ref_dubs WHERE ref_title_id = ? AND studio IS ?", (ref["id"], studio)
        ).fetchone()
        if have == names and same_studio:
            return len(names)
    with conn:
        if ref is None:
            ref_id = conn.execute(
                """INSERT INTO ref_titles (source, page, kind, animated, title_sq, title_en,
                       original_title, year, categories, trivia, title_id, match)
                   VALUES ('voice', ?, 'movie', ?, ?, ?, ?, ?, '[]', '[]', ?, 'user')""",
                (page, c["animated"], c["title_sq"], c["title_en"], c["original_title"],
                 c["year"], c["title_id"]),
            ).lastrowid  # fmt: skip
        else:
            ref_id = ref["id"]
            conn.execute("DELETE FROM ref_dubs WHERE ref_title_id = ?", (ref_id,))
        dub_id = conn.execute(
            """INSERT INTO ref_dubs (ref_title_id, position, name, studio, studio_source, songs)
               VALUES (?, 0, ?, ?, NULL, '[]')""",
            (ref_id, f"{studio} Dub" if studio else None, studio),
        ).lastrowid
        for i, (pid, name) in enumerate(names):
            conn.execute(
                """INSERT INTO ref_credits (dub_id, position, kind, person_id, name, role)
                   VALUES (?, ?, 'cast', ?, ?, NULL)""",
                (dub_id, i, pid, name),
            )
    _nfo_once(conn, c["title_id"])
    return len(names)


def _prediction(conn: sqlite3.Connection, pred_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM voice_predictions WHERE id = ?", (pred_id,)).fetchone()


def _decide(conn: sqlite3.Connection, pred_id: int, status: str | None) -> sqlite3.Row | None:
    p = _prediction(conn, pred_id)
    if p is None:
        return None
    if status is None:  # back to what the machine said
        status = (
            "auto"
            if p["prob"] >= AUTO_PROB and p["speech_s"] >= MIN_ENROLL_SPEECH_S
            else "suggested"
        )
        stamp = None
    else:
        stamp = int(time.time())
    with conn:
        conn.execute(
            "UPDATE voice_predictions SET status = ?, decided_at = ? WHERE id = ?",
            (status, stamp, pred_id),
        )
    sync_voice_credits(conn, p["copy_id"])
    return _prediction(conn, pred_id)


def accept_prediction(conn: sqlite3.Connection, pred_id: int) -> sqlite3.Row | None:
    return _decide(conn, pred_id, "accepted")


def reject_prediction(conn: sqlite3.Connection, pred_id: int) -> sqlite3.Row | None:
    return _decide(conn, pred_id, "rejected")


def reset_prediction(conn: sqlite3.Connection, pred_id: int) -> sqlite3.Row | None:
    return _decide(conn, pred_id, None)


def _dub_check(conn: sqlite3.Connection, check_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM voice_dub_checks WHERE id = ?", (check_id,)).fetchone()


def accept_dub_check(conn: sqlite3.Connection, check_id: int) -> sqlite3.Row | None:
    """The copy is this dub: other suggestions for the copy are dropped, and an unknown copy
    is labelled with the studio."""
    ck = _dub_check(conn, check_id)
    if ck is None:
        return None
    with conn:
        conn.execute(
            "UPDATE voice_dub_checks SET status = 'accepted', decided_at = unixepoch() "
            "WHERE id = ?",
            (check_id,),
        )
        conn.execute(
            """UPDATE voice_dub_checks SET status = 'rejected', decided_at = unixepoch()
               WHERE copy_id = ? AND id <> ? AND status = 'suggested'""",
            (ck["copy_id"], check_id),
        )
    c = conn.execute(
        "SELECT title_id, dub_label FROM copies WHERE id = ?", (ck["copy_id"],)
    ).fetchone()
    if c is not None and ck["studio"] and dub_key(c["dub_label"]) is None:
        jobs.enqueue(conn, "relabel", {"copy_id": ck["copy_id"], "label": ck["studio"]})
        _nfo_once(conn, c["title_id"])
    return _dub_check(conn, check_id)


def reject_dub_check(conn: sqlite3.Connection, check_id: int) -> sqlite3.Row | None:
    if _dub_check(conn, check_id) is None:
        return None
    with conn:
        conn.execute(
            "UPDATE voice_dub_checks SET status = 'rejected', decided_at = unixepoch() "
            "WHERE id = ?",
            (check_id,),
        )
    return _dub_check(conn, check_id)


# ---- the backlog ------------------------------------------------------------------------------


def backfill(
    conn: sqlite3.Connection,
    models_dir: Path,
    *,
    limit: int | None = None,
    threads: int = 2,
    detect: Callable[[np.ndarray], dict[str, float]] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> dict[str, int]:
    """Analyse the copies that have no voices yet, and score each with the stored enrolment
    when there is one. {'analyzed', 'failed', 'remaining'}."""
    todo = unanalyzed_copies(conn, limit=limit)
    analyzed = failed = 0
    for n, r in enumerate(todo):
        if stop and stop():
            break
        if progress:
            progress(n, len(todo), f"{r['title_en']} (copy {r['id']})")
        try:
            analyze_copy(conn, r["id"], models_dir, threads=threads)
            analyzed += 1
        except Exception as e:  # noqa: BLE001
            log.warning("voice: copy %s failed: %s", r["id"], e)
            failed += 1
            continue
        try:
            if detect:
                check_languages(conn, detect, copy_id=r["id"])
            score_copy(conn, r["id"])
        except Exception as e:  # noqa: BLE001
            log.warning("voice: scoring copy %s failed: %s", r["id"], e)
    return {"analyzed": analyzed, "failed": failed, "remaining": len(unanalyzed_copies(conn))}


# ---- listening --------------------------------------------------------------------------------


def render_clip(
    copy_path: Path, copy_id: int, start_s: float, end_s: float, clips_dir: Path
) -> Path:
    """A short mono mp3 of a stretch of the copy, cached by copy and range."""
    start_s = max(0.0, float(start_s))
    dur = min(max(float(end_s) - start_s, 1.0), MAX_CLIP_S)
    clips_dir = Path(clips_dir)
    out = clips_dir / f"c{copy_id}_{int(round(start_s * 10))}_{int(round(dur * 10))}.mp3"
    if out.is_file() and out.stat().st_size > 0:
        return out
    clips_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{start_s:.2f}", "-t",
        f"{dur:.2f}", "-i", str(copy_path), "-map", "0:a:0", "-ac", "1", "-b:a", "64k",
        "-f", "mp3", str(tmp),
    ]  # fmt: skip
    try:
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg could not cut a clip: {r.stderr.decode(errors='replace')}")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


# ---- for the pages ------------------------------------------------------------------------------


def summary(conn: sqlite3.Connection) -> dict[str, int]:
    def one(sql: str, *args) -> int:
        return conn.execute(sql, args).fetchone()[0]

    eligible = one(
        f"SELECT count(*) FROM copies c JOIN titles t ON t.id = c.title_id WHERE {_eligible_sql()}"
    )
    analyzed = one(
        f"""SELECT count(*) FROM copies c JOIN titles t ON t.id = c.title_id
            WHERE {_eligible_sql()}
              AND EXISTS (SELECT 1 FROM voice_clusters v WHERE v.copy_id = c.id)"""
    )
    by_status = dict(conn.execute("SELECT status, count(*) FROM voice_predictions GROUP BY status"))
    return {
        "eligible_copies": eligible,
        "analyzed_copies": analyzed,
        "unanalyzed_copies": eligible - analyzed,
        "enrolled_actors": one("SELECT count(*) FROM voice_actors"),
        "dub_pending": one("SELECT count(*) FROM voice_dub_checks WHERE status = 'suggested'"),
        "actor_pending": by_status.get("suggested", 0),
        "auto_applied": by_status.get("auto", 0),
        "accepted": by_status.get("accepted", 0),
        "rejected": by_status.get("rejected", 0),
    }


def _ordered(
    conn: sqlite3.Connection, rows: str, names: tuple[str, ...], statuses: tuple[str, ...],
    sort: str, q: str, copy_id: int | None, keep: set[str],
) -> list[tuple[str, bool]]:  # fmt: skip
    """The ids of a review list in its order, each with whether it's on the list by itself;
    the others are there because `keep` names them. Equal scores go by id."""
    fits, args = [f"x.status IN ({','.join('?' * len(statuses))})"], list(statuses)
    if copy_id is not None:
        fits.append("x.copy_id = ?")
        args.append(copy_id)
    if q.strip():
        fits.append("(" + " OR ".join(f"instr(fold({n}), ?)" for n in names) + ")")
        args += [fold(q.strip())] * len(names)
    kept = [int(k) for k in keep if k.isdigit()]
    return [
        (str(r["id"]), bool(r["listed"]))
        for r in conn.execute(
            f"""SELECT x.id, coalesce({" AND ".join(fits)}, 0) AS listed FROM {rows}
                WHERE listed OR x.id IN ({",".join("?" * len(kept))})
                ORDER BY x.prob {"ASC" if sort == "asc" else "DESC"}, x.id""",
            (*args, *kept),
        )
    ]


def prediction_order(
    conn: sqlite3.Connection, statuses: tuple[str, ...], *, sort: str = "desc", q: str = "",
    copy_id: int | None = None, keep: set[str] = frozenset(),
) -> list[tuple[str, bool]]:  # fmt: skip
    rows = """voice_predictions x JOIN copies c ON c.id = x.copy_id
              LEFT JOIN titles t ON t.id = c.title_id JOIN ref_people a ON a.id = x.person_id"""
    names = ("t.title_en", "t.title_sq", "t.original_title", "a.name", "c.dub_label")
    return _ordered(conn, rows, names, statuses, sort, q, copy_id, keep)


def dub_check_order(
    conn: sqlite3.Connection, statuses: tuple[str, ...], *, sort: str = "desc", q: str = "",
    copy_id: int | None = None, keep: set[str] = frozenset(),
) -> list[tuple[str, bool]]:  # fmt: skip
    rows = """voice_dub_checks x JOIN copies c ON c.id = x.copy_id
              LEFT JOIN titles t ON t.id = c.title_id"""
    names = ("t.title_en", "t.title_sq", "t.original_title", "x.studio", "c.dub_label")
    return _ordered(conn, rows, names, statuses, sort, q, copy_id, keep)


def list_predictions(
    conn: sqlite3.Connection,
    *,
    statuses: tuple[str, ...] = ("suggested",),
    copy_id: int | None = None,
    ids: list[str] | None = None,
    sort: str = "desc",
    limit: int = 150,
) -> list[dict]:
    where, args = [], []
    if ids is not None:
        where.append(f"p.id IN ({','.join('?' * len(ids))})")
        args += [int(i) for i in ids]
    if statuses:
        where.append(f"p.status IN ({','.join('?' * len(statuses))})")
        args += list(statuses)
    if copy_id is not None:
        where.append("p.copy_id = ?")
        args.append(copy_id)
    order = "p.prob ASC, p.id" if sort == "asc" else "p.prob DESC, p.id"
    rows = conn.execute(
        f"""SELECT p.*, c.title_id, c.dub_label, t.title_en, t.title_sq, t.year, t.poster_url,
                   a.name AS actor_name, a.photo AS actor_photo,
                   va.sample_copy_id AS ref_copy_id, va.sample_start_s, va.sample_end_s,
                   rt.title_en AS ref_title_en, rt.title_sq AS ref_title_sq
            FROM voice_predictions p
            JOIN copies c ON c.id = p.copy_id
            LEFT JOIN titles t ON t.id = c.title_id
            JOIN ref_people a ON a.id = p.person_id
            LEFT JOIN voice_actors va ON va.person_id = p.person_id AND va.model = p.model
            LEFT JOIN copies rc ON rc.id = va.sample_copy_id
            LEFT JOIN titles rt ON rt.id = rc.title_id
            {"WHERE " + " AND ".join(where) if where else ""}
            ORDER BY {order} LIMIT ?""",
        (*args, limit),
    ).fetchall()
    out = []
    for r in rows:
        clips = conn.execute(
            """SELECT clips_json FROM voice_clusters WHERE copy_id = ? AND cluster_idx = ?
               ORDER BY (model = 'campp') DESC LIMIT 1""",
            (r["copy_id"], r["cluster_idx"]),
        ).fetchone()
        ref_clip = (
            [r["sample_start_s"], r["sample_end_s"]]
            if r["ref_copy_id"] is not None and r["sample_start_s"] is not None
            else None
        )
        out.append(
            {
                "id": r["id"], "copy_id": r["copy_id"], "title_id": r["title_id"],
                "title": r["title_en"] or r["title_sq"] or "", "year": r["year"],
                "poster_url": r["poster_url"], "dub_label": r["dub_label"],
                "person_id": r["person_id"], "actor_name": r["actor_name"],
                "actor_photo": r["actor_photo"], "cluster_idx": r["cluster_idx"],
                "prob": r["prob"], "raw_score": r["raw_score"], "asnorm": r["asnorm"],
                "margin": r["margin"], "speech_s": r["speech_s"], "intra_cos": r["intra_cos"],
                "status": r["status"],
                "clips": json.loads(clips["clips_json"]) if clips else [],
                "ref_copy_id": r["ref_copy_id"],
                "ref_title": (r["ref_title_en"] or r["ref_title_sq"]) if r["ref_copy_id"] else None,
                "ref_clip": ref_clip,
            }
        )  # fmt: skip
    return out


def _dub_check_rows(
    conn: sqlite3.Connection,
    status: str | None,
    copy_id: int | None,
    limit: int,
    ids: list[str] | None = None,
    sort: str = "desc",
) -> list[dict]:
    where, args = [], []
    if ids is not None:
        where.append(f"k.id IN ({','.join('?' * len(ids))})")
        args += [int(i) for i in ids]
    if status and status != "all":
        where.append("k.status = ?")
        args.append(status)
    if copy_id is not None:
        where.append("k.copy_id = ?")
        args.append(copy_id)
    rows = conn.execute(
        f"""SELECT k.*, c.title_id, c.dub_label, t.title_en, t.title_sq, t.year, t.poster_url
            FROM voice_dub_checks k JOIN copies c ON c.id = k.copy_id
            LEFT JOIN titles t ON t.id = c.title_id
            {"WHERE " + " AND ".join(where) if where else ""}
            ORDER BY k.prob {"ASC" if sort == "asc" else "DESC"}, k.id LIMIT ?""",
        (*args, limit),
    ).fetchall()
    out = []
    for r in rows:
        seen_names: set[str] = set()
        names: list[str] = []
        for x in conn.execute(
            "SELECT name FROM ref_credits WHERE dub_id = ? AND kind = 'cast' ORDER BY position",
            (r["dub_id"],),
        ):
            raw = _clean_name(x["name"])
            if not _valid_person_name(raw):
                continue
            key = _pkey(raw)
            if key and key not in seen_names:
                seen_names.add(key)
                names.append(raw)
                if len(names) >= 8:
                    break
        out.append(
            {
                "id": r["id"], "copy_id": r["copy_id"], "title_id": r["title_id"],
                "title": r["title_en"] or r["title_sq"] or "", "year": r["year"],
                "poster_url": r["poster_url"], "dub_label": r["dub_label"],
                "dub_id": r["dub_id"], "studio": r["studio"], "prob": r["prob"],
                "score": r["score"], "matched_n": r["matched_n"], "enrolled_n": r["enrolled_n"],
                "cast_n": r["cast_n"], "status": r["status"], "sample_actors": names,
            }
        )  # fmt: skip
    return out


def list_dub_checks(
    conn: sqlite3.Connection,
    *,
    status: str = "suggested",
    ids: list[str] | None = None,
    sort: str = "desc",
    limit: int = 100,
) -> list[dict]:
    return _dub_check_rows(conn, "all" if ids is not None else status, None, limit, ids, sort)


ACTOR_SORTS = {
    "films": "va.n_films DESC, va.speech_s DESC, fold(rp.name)",
    "name": "fold(rp.name)",
    "speech": "va.speech_s DESC, fold(rp.name)",
}


def _actors_named(q: str) -> tuple[str, list[str]]:
    return ("WHERE instr(fold(rp.name), ?)", [fold(q.strip())]) if q.strip() else ("", [])


def count_actors(conn: sqlite3.Connection, q: str = "") -> int:
    where, args = _actors_named(q)
    return conn.execute(
        f"""SELECT count(*) FROM voice_actors va
            JOIN ref_people rp ON rp.id = va.person_id {where}""",
        args,
    ).fetchone()[0]


def list_actors(
    conn: sqlite3.Connection, *, q: str = "", sort: str = "films", limit: int = 30, offset: int = 0
) -> list[dict]:
    """The enrolled voice actors with their representative audio sample clip."""
    where, args = _actors_named(q)
    rows = conn.execute(
        f"""SELECT va.person_id, rp.name, rp.photo, va.n_films, va.speech_s, va.quality,
                   va.sample_copy_id, va.sample_start_s, va.sample_end_s,
                   t.title_en, t.title_sq, t.year
            FROM voice_actors va
            JOIN ref_people rp ON rp.id = va.person_id
            LEFT JOIN copies c ON c.id = va.sample_copy_id
            LEFT JOIN titles t ON t.id = c.title_id
            {where} ORDER BY {ACTOR_SORTS[sort]}, va.id LIMIT ? OFFSET ?""",
        (*args, limit, offset),
    ).fetchall()
    return [
        {
            "person_id": r["person_id"],
            "name": _clean_name(r["name"]),
            "photo": r["photo"],
            "n_films": r["n_films"],
            "speech_s": r["speech_s"],
            "quality": r["quality"],
            "sample_copy_id": r["sample_copy_id"],
            "sample_title": r["title_en"] or r["title_sq"] or "",
            "sample_year": r["year"],
            "sample_clip": (
                (r["sample_start_s"], r["sample_end_s"])
                if r["sample_copy_id"] is not None
                and r["sample_start_s"] is not None
                and r["sample_end_s"] is not None
                else None
            ),
        }
        for r in rows
    ]


def actor_sample(conn: sqlite3.Connection, person_id: int) -> dict | None:
    """Enrolled voice sample for a person (resolving alternate archive rows by name)."""
    ppl = _people(conn)
    cid = ppl.canon.get(person_id, person_id)
    r = conn.execute(
        """SELECT va.person_id, rp.name, rp.photo, va.n_films, va.speech_s, va.quality,
                  va.sample_copy_id, va.sample_start_s, va.sample_end_s,
                  t.title_en, t.title_sq, t.year
           FROM voice_actors va
           JOIN ref_people rp ON rp.id = va.person_id
           LEFT JOIN copies c ON c.id = va.sample_copy_id
           LEFT JOIN titles t ON t.id = c.title_id
           WHERE va.person_id = ? LIMIT 1""",
        (cid,),
    ).fetchone()
    if r is None:
        return None
    return {
        "person_id": r["person_id"],
        "name": _clean_name(r["name"]),
        "photo": r["photo"],
        "n_films": r["n_films"],
        "speech_s": r["speech_s"],
        "quality": r["quality"],
        "sample_copy_id": r["sample_copy_id"],
        "sample_title": r["title_en"] or r["title_sq"] or "",
        "sample_year": r["year"],
        "sample_clip": (
            (r["sample_start_s"], r["sample_end_s"])
            if r["sample_copy_id"] is not None
            and r["sample_start_s"] is not None
            and r["sample_end_s"] is not None
            else None
        ),
    }


def copy_voice_info(conn: sqlite3.Connection, copy_id: int) -> dict:
    n = conn.execute(
        "SELECT count(DISTINCT cluster_idx) FROM voice_clusters WHERE copy_id = ? "
        "AND cluster_idx >= 0",
        (copy_id,),
    ).fetchone()[0]
    songs = conn.execute(
        f"SELECT count(DISTINCT cluster_idx) FROM voice_clusters v WHERE copy_id = ? "
        f"AND cluster_idx >= 0 AND {_song_sql()}",
        (copy_id,),
    ).fetchone()[0]
    return {
        "clusters": n,
        "songs": songs,
        "predictions": list_predictions(conn, statuses=(), copy_id=copy_id, limit=100),
        "dub_checks": _dub_check_rows(conn, "all", copy_id, 20),
    }
