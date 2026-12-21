"""Phase 0, step 2: compare speaker encoders on the three prototype films.

For each film, the subtitle lines the first prototype aligned (work/<film>.lines.json) get their
speaker from `bench_common.label_of` (the fixed version: no "[NAME LAUGHS]" sound cues, no
multi-speaker cues) and their speech from the 10 ms mask (work/<film>.vad.npy). Per model:

- LOO: within a film, which character does a labelled line's voice name? (centroid of the other
  lines of each character, leave-one-out; chance = always the commonest character)
- Cross-film: each character's lines are joined into one clip (VAD speech only, 50 ms gaps, up to
  60 s) and embedded once ("concat"), or embedded line by line and averaged ("avg"). Does the
  clip find its actor among the actors of the other two films? Margin = similarity to the true
  actor minus the best wrong one (negative = wrong). No per-film centering.
- Speed and memory: seconds for 30 s of audio on THREADS threads, peak RSS above the base.

    BENCH_THREADS=3 OMP_NUM_THREADS=3 nice -n 10 uv run --no-project --with onnxruntime \
        --with kaldi-native-fbank --with numpy python bench_models.py [model ...]
"""

import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import bench_common as bc
from cast import ACTOR
from films import FILMS

W = bc.ROOT / "work"
CACHE = bc.PHASE0 / "bench_cache"
OUTD = bc.PHASE0 / "bench_models"
MAX_CLIP = 60.0
MIN_CLIP = 5.0
GAP = np.zeros(int(0.05 * bc.SR), np.float32)
MODELS = list(bc.SPECS) if "--all" in sys.argv else [
    "wespeaker_r34_cmn", "wespeaker_r34_cmvn", "wespeaker_r221", "wespeaker_campp", "campplus",
    "redimnet2_b3"]


def prep():
    """Cache each labelled line's VAD speech (int16) so the models do not each decode a film."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (path, _imdb) in FILMS.items():
        if (CACHE / f"{name}.npz").exists():
            continue
        t0 = time.time()
        x = bc.decode(path)
        mask = np.load(W / f"{name}.vad.npy")
        lines = json.load(open(W / f"{name}.lines.json"))
        segs, who, meta = [], [], []
        for ln in lines:
            w, usable = bc.label_of(ln["text"])
            if not usable or w not in ACTOR[name]:
                continue
            i, j = int(ln["start"] / 0.01), int(ln["end"] / 0.01)
            m = mask[max(i - 10, 0):j + 10]
            idx = np.flatnonzero(m) + max(i - 10, 0)
            if len(idx) < 80:
                continue
            seg = np.concatenate([x[k * 160:(k + 1) * 160] for k in idx])
            segs.append(seg)
            who.append(w)
            meta.append(ln["start"])
        np.savez_compressed(
            CACHE / f"{name}.npz",
            audio=np.concatenate(segs), lens=np.array([len(s) for s in segs]),
            who=np.array(who), start=np.array(meta))
        print(f"{name}: {len(segs)} usable labelled lines "
              f"({Counter(who).most_common(6)}) in {time.time() - t0:.0f}s", flush=True)
        del x


def load_film(name):
    z = np.load(CACHE / f"{name}.npz")
    cuts = np.concatenate([[0], np.cumsum(z["lens"])])
    segs = [bc.to_float(z["audio"][cuts[i]:cuts[i + 1]]) for i in range(len(z["lens"]))]
    return segs, [str(w) for w in z["who"]]


def clip(segs, idxs):
    """Join lines, longest first, up to MAX_CLIP seconds, 50 ms of silence between them."""
    parts, total = [], 0.0
    for i in sorted(idxs, key=lambda i: -len(segs[i])):
        if total + len(segs[i]) / bc.SR > MAX_CLIP:
            continue
        parts += [segs[i], GAP]
        total += len(segs[i]) / bc.SR
    return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), total


def norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def run(model):
    base = bc.rss_mb()
    films = {f: load_film(f) for f in FILMS}
    base = bc.rss_mb()
    t0 = time.time()
    enc = bc.Encoder(model)
    load_s = time.time() - t0

    line_emb, speech_s = {}, {}
    t0 = time.time()
    n_lines = 0
    for f, (segs, who) in films.items():
        line_emb[f] = [enc.embed(s) if len(s) >= 0.8 * bc.SR else None for s in segs]
        n_lines += sum(e is not None for e in line_emb[f])
    line_s = time.time() - t0

    # 1. within-film LOO
    loo = {}
    for f, (segs, who) in films.items():
        keep = [i for i, e in enumerate(line_emb[f]) if e is not None]
        cnt = Counter(who[i] for i in keep)
        keep = [i for i in keep if cnt[who[i]] >= 3]
        right = 0
        for i in keep:
            by = defaultdict(list)
            for j in keep:
                if j != i:
                    by[who[j]].append(line_emb[f][j])
            cents = {c: norm(np.mean(v, 0)) for c, v in by.items()}
            right += max(cents, key=lambda c: line_emb[f][i] @ cents[c]) == who[i]
        top = Counter(who[i] for i in keep).most_common(1)[0][1]
        loo[f] = {"n": len(keep), "acc": right / len(keep), "chance": top / len(keep),
                  "characters": len({who[i] for i in keep})}

    # 2. cross-film, concat vs average of line embeddings
    chars = {}  # (film, character) -> dict
    for f, (segs, who) in films.items():
        by = defaultdict(list)
        for i, w in enumerate(who):
            by[w].append(i)
        for w, idxs in by.items():
            x, secs = clip(segs, idxs)
            if secs < MIN_CLIP:
                continue
            avg = [line_emb[f][i] for i in idxs if line_emb[f][i] is not None]
            chars[(f, w)] = {
                "actor": ACTOR[f][w], "secs": secs, "concat": enc.embed(x),
                "avg": norm(np.mean(avg, 0)) if avg else None}
    cross = {}
    for mode in ("concat", "avg"):
        rows = []
        for (f, w), c in chars.items():
            protos = defaultdict(list)
            for (g, w2), c2 in chars.items():
                if g != f:
                    protos[c2["actor"]].append(c2[mode])
            if c["actor"] not in protos:
                continue
            P = {a: norm(np.mean(v, 0)) for a, v in protos.items()}
            sims = sorted(((float(c[mode] @ p), a) for a, p in P.items()), reverse=True)
            truth = float(c[mode] @ P[c["actor"]])
            wrong = max(s for s, a in sims if a != c["actor"])
            rows.append({"film": f, "character": w, "actor": c["actor"], "secs": round(c["secs"]),
                         "top": sims[0][1], "right": sims[0][1] == c["actor"],
                         "margin": round(truth - wrong, 3), "truth_sim": round(truth, 3),
                         "n_candidates": len(P)})
        cross[mode] = rows

    # 3. speed: 30 s of speech, THREADS threads
    sample = None
    for f, (segs, who) in films.items():
        for w in {w for w in who}:
            idx = [i for i, ww in enumerate(who) if ww == w]
            x, secs = clip(segs, idx)
            if secs >= 31:
                sample = x[:30 * bc.SR]
                break
        if sample is not None:
            break
    enc.embed(sample)
    ts = []
    for _ in range(4):
        t0 = time.time()
        enc.embed(sample)
        ts.append(time.time() - t0)
    three = sample[:3 * bc.SR]
    enc.embed(three)
    t0 = time.time()
    for _ in range(10):
        enc.embed(three)
    t3 = (time.time() - t0) / 10
    res = {
        "model": model, "load_s": round(load_s, 2),
        "loo": loo, "cross_concat": cross["concat"], "cross_avg": cross["avg"],
        "s_per_30s": round(float(np.median(ts)), 3), "s_per_3s": round(t3, 3),
        "rss_base_mb": round(base), "rss_peak_mb": round(bc.rss_mb("VmHWM")),
        "model_ram_mb": round(bc.rss_mb("VmHWM") - base), "line_embed_s": round(line_s, 1),
        "n_lines": n_lines, "threads": bc.THREADS,
    }
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f"{model}.json").write_text(json.dumps(res, indent=1))
    return res


def table():
    print(f"\n{'model':20} {'LOO meg/smu/yog':18} {'x-film concat':14} {'x-film avg':11} "
          f"{'margin(c)':10} {'s/30s':7} {'s/3s':7} {'RAM+MB':7}")
    for m in bc.SPECS:
        p = OUTD / f"{m}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        loo = "/".join(f"{r['loo'][f]['acc'] * 100:.0f}" for f in FILMS)
        c = r["cross_concat"]
        a = r["cross_avg"]
        mar = np.mean([x["margin"] for x in c]) if c else float("nan")
        print(f"{m:20} {loo:18} {sum(x['right'] for x in c)}/{len(c):<12} "
              f"{sum(x['right'] for x in a)}/{len(a):<9} {mar:+.3f}    "
              f"{r['s_per_30s']:<7} {r['s_per_3s']:<7} {r['model_ram_mb']}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args and args[0] == "_child":
        r = run(args[1])
        print(json.dumps({k: r[k] for k in ("model", "s_per_30s", "model_ram_mb")}), flush=True)
        return
    prep()
    for m in args or MODELS:
        t0 = time.time()
        subprocess.run([sys.executable, str(Path(__file__)), "_child", m], check=True)
        print(f"  {m} done in {time.time() - t0:.0f}s", flush=True)
    table()


if __name__ == "__main__":
    main()
