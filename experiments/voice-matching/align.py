"""Speech detection on the Albanian audio, and the subtitle timing that fits it best.

Writes work/<film>.vad.npy (10 ms speech mask) and work/<film>.align.json.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
from scipy.io import wavfile
from scipy.signal import fftconvolve

W = Path(os.environ.get("VOICE_PROTO_DIR", "/srv/scratch/voice-proto")) / "work"
M = W.parent / "models"
HOP = 0.01  # s per mask frame


def load(name):
    sr, x = wavfile.read(W / f"{name}.wav")
    assert sr == 16000
    return x.astype(np.float32) / 32768


def vad_mask(x):
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(M / "silero_vad.onnx")
    cfg.silero_vad.min_silence_duration = 0.2
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.threshold = 0.5
    cfg.sample_rate = 16000
    cfg.num_threads = 4
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
    win = cfg.silero_vad.window_size
    mask = np.zeros(int(len(x) / 16000 / HOP) + 1, dtype=np.uint8)

    def drain():
        while not vad.empty():
            s = vad.front
            a, b = s.start / 16000, (s.start + len(s.samples)) / 16000
            mask[int(a / HOP):int(b / HOP)] = 1
            vad.pop()

    for i in range(0, len(x) - win, win):
        vad.accept_waveform(x[i:i + win])
        drain()
    vad.flush()
    drain()
    return mask


TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def parse_srt(text):
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = block.strip().split("\n")
        for i, ln in enumerate(lines):
            m = TS.search(ln)
            if m:
                g = list(map(int, m.groups()))
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                cues.append({"start": a, "end": b, "text": "\n".join(lines[i + 1:]).strip()})
                break
    return cues


SCALES = [1.0, 25 / 23.976, 23.976 / 25, 24 / 23.976, 23.976 / 24, 25 / 24, 24 / 25]


def sub_mask(cues, scale, n):
    m = np.zeros(n, dtype=np.float32)
    for c in cues:
        a, b = int(c["start"] * scale / HOP), int(c["end"] * scale / HOP)
        m[max(a, 0):max(min(b, n), 0)] = 1
    return m


def best_offset(speech, subs, max_shift):
    """Offset (frames) to add to subtitle frames that best overlaps speech."""
    s = speech.astype(np.float32) * 2 - 1
    t = subs * 2 - 1
    t[subs == 0] = -0.3  # gaps in subtitles are weak evidence: music, effects, lines not subtitled
    corr = fftconvolve(s, t[::-1], mode="full")  # index k -> shift k-(len(t)-1)
    shifts = np.arange(len(corr)) - (len(t) - 1)
    ok = np.abs(shifts) <= max_shift
    k = np.argmax(np.where(ok, corr, -np.inf))
    return int(shifts[k]), float(corr[k])


def overlap(speech, cues, scale, off):
    """Share of subtitled time that is detected speech, and share of speech covered."""
    n = len(speech)
    sm = sub_mask(cues, scale, n + abs(off) + 10)
    sm = np.roll(sm, off)[:n] if off >= 0 else np.concatenate([sm[-off:], np.zeros(-off)])[:n]
    inter = (sm * speech).sum()
    return inter / max(sm.sum(), 1), inter / max(speech.sum(), 1)


def main(name):
    x = load(name)
    vf = W / f"{name}.vad.npy"
    if vf.exists():
        speech = np.load(vf)
    else:
        speech = vad_mask(x)
        np.save(vf, speech)
    print(f"{name}: audio {len(x) / 16000 / 60:.1f} min, speech {speech.mean():.0%}")
    cues = parse_srt((W / f"{name}.srt").read_text())
    print(f"  {len(cues)} cues, last ends {cues[-1]['end'] / 60:.1f} min")
    res = []
    for sc in SCALES:
        sm = sub_mask(cues, sc, len(speech))
        off, score = best_offset(speech, sm, int(600 / HOP))
        p, r = overlap(speech, cues, sc, off)
        res.append((p, sc, off, r))
        print(f"  scale {sc:.4f}: offset {off * HOP:+7.2f}s  subtitled-is-speech {p:.0%}  "
              f"speech-covered {r:.0%}")
    p, sc, off, r = max(res)
    # Local check: does each 8-minute stretch want a different offset (an ad cut, a scene)?
    local = []
    span = int(480 / HOP)
    for a in range(0, len(speech), span):
        part = [c for c in cues if a * HOP <= c["start"] * sc + off * HOP < (a + span) * HOP]
        if len(part) < 20:
            continue
        sm = sub_mask(cues, sc, len(speech))
        sm2 = np.zeros_like(sm)
        for c in part:
            i, j = int(c["start"] * sc / HOP), int(c["end"] * sc / HOP)
            sm2[i:j] = 1
        # search near the global offset only: shift the subtitle mask by it first
        sm2 = np.roll(sm2, off)
        lo, _ = best_offset(speech, sm2, int(30 / HOP))
        local.append((round(a * HOP / 60), round((off + lo) * HOP, 2), len(part)))
    print("  local offsets (min, s, cues):", local)
    out = {"scale": sc, "offset": off * HOP, "precision": float(p), "recall": float(r),
           "local": local}
    json.dump(out, open(W / f"{name}.align.json", "w"), indent=1)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
