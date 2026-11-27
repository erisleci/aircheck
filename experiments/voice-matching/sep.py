"""Voiceprints of the labelled lines after removing music and effects (Demucs vocals stem).

usage: sep.py FILM...   writes work/<film>.sep.lines.json and work/<film>.sep.<model>.emb.npy
"""

import json
import subprocess
import sys

import align
import numpy as np
import sherpa_onnx
import torch
from cast import ACTOR
from demucs.apply import apply_model
from demucs.pretrained import get_model
from emb import MODELS
from films import FILMS
from scipy.signal import resample_poly

W = align.W
torch.set_num_threads(8)
sep = get_model("htdemucs")
sep.eval()
VOC = sep.sources.index("vocals")
PAD = 1.5


def clip(path, a, b):
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{max(a, 0):.3f}", "-t",
         f"{b - a:.3f}", "-i", path, "-map", "0:a:0", "-ac", "2", "-ar", "44100", "-f", "f32le",
         "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()


def main(name):
    path = FILMS[name][0]
    lines = json.load(open(W / f"{name}.lines.json"))
    speech = np.load(W / f"{name}.vad.npy")
    ex = {m: sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(align.M / f), num_threads=8)) for m, f in MODELS.items()}
    keep, embs = [], {m: [] for m in MODELS}
    todo = [ln for ln in lines if ln["who"] in ACTOR[name]]
    for n, ln in enumerate(todo):
        a0 = max(ln["start"] - PAD, 0)
        x = clip(path, a0, ln["end"] + PAD)
        with torch.no_grad():
            out = apply_model(sep, torch.from_numpy(x)[None], device="cpu", progress=False)[0]
        v = out[VOC].mean(0).numpy()
        v16 = resample_poly(v, 160, 441).astype(np.float32)
        i, j = int(ln["start"] / 0.01), int(ln["end"] / 0.01)
        idx = np.flatnonzero(speech[max(i - 10, 0):j + 10]) + max(i - 10, 0)
        rel = [k - int(a0 / 0.01) for k in idx]
        seg = np.concatenate([v16[k * 160:(k + 1) * 160] for k in rel if k >= 0])
        if len(seg) < 12800:
            continue
        for m, e in ex.items():
            s = e.create_stream()
            s.accept_waveform(16000, seg)
            s.input_finished()
            vec = np.array(e.compute(s), dtype=np.float32)
            embs[m].append(vec / np.linalg.norm(vec))
        keep.append(ln)
        if n % 25 == 0:
            print(f"  {name} {n}/{len(todo)}", flush=True)
    json.dump(keep, open(W / f"{name}.sep.lines.json", "w"), indent=0)
    for m in MODELS:
        np.save(W / f"{name}.sep.{m}.emb.npy", np.stack(embs[m]))
    print(f"{name}: {len(keep)} labelled lines separated and embedded")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
