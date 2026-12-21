"""Phase 0, step 3: subtitle-free voice clusters for every film in phase0/manifest.json.

Per film (resumable: a film is skipped when every requested model already has its .npz):
 1. Decode 16 kHz mono through one ffmpeg pipe (RAM only, never a file).
 2. Silero VAD (v4, open at p >= 0.78, close below 0.5) -> clean speech segments -> turns of
    1.5-8 s, long segments split at their quietest spot, anything shorter than 1.5 s dropped.
 3. One embedding per turn with the turn model (<= 4 s from the middle of the turn), at most
    --maxt turns per film (evenly spread in time) to keep the CPU cost down.
 4. Over-clustering: average-linkage cosine on the film-mean-centred turn embeddings, cut at about
    twice the expected speakers (the centring is for clustering only; saved embeddings are raw).
    Clusters under 8 s of speech or under 3 turns are dropped.
 5. For each kept cluster: its cleanest turns (closest to the centroid) are joined with 50 ms of
    silence between them, 10 ms fades, up to 20 s per chunk and 2 chunks, and embedded again by
    each model. Chunks are averaged (weighted by seconds) and L2-normalised.
 6. clusters/<model>/<copy_id>.npz: embeddings (K, D) raw, durations_s, turn_counts, mean_vad,
    intra_cos, plus extras: pooled_s (seconds the embedding heard), est_total_s (durations_s
    scaled for the turns not sampled), cluster_id.

    uv run --no-project --with onnxruntime --with kaldi-native-fbank --with numpy --with scipy \
        python bench_extract.py --jobs 3 [--limit 3] [--models a,b] [--films 254,202]

Run under `nice -n 10`; --jobs workers each use one ONNX thread.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import bench_common as bc

MAN = bc.PHASE0 / "manifest.json"
DIAR = bc.PHASE0 / "diar"
GAP = np.zeros(int(0.05 * bc.SR), np.float32)
FADE = int(0.01 * bc.SR)
CHUNK_S, MAX_CHUNKS, MIN_CHUNK2_S = 20.0, 2, 8.0
MIN_CLUSTER_S, MIN_CLUSTER_TURNS = 8.0, 3
TURN_EMB_S = 4.0


def vad_probs(x16):
    v = bc.Silero()
    out = []
    blk = 60 * bc.SR // bc.Silero.WIN * bc.Silero.WIN
    # state must carry over, so run the whole film through one call chain, converting per block
    s = v.s
    h = np.zeros((2, 1, 64), np.float32)
    c = np.zeros((2, 1, 64), np.float32)
    W = bc.Silero.WIN
    for a in range(0, len(x16) - W + 1, blk):
        f = bc.to_float(x16[a:a + blk])
        for i in range(len(f) // W):
            p, h, c = s.run(None, {"x": f[i * W:(i + 1) * W][None], "h": h, "c": c})
            out.append(p[0, 0])
    return np.asarray(out, np.float32)


def clip_audio(x16, turns):
    """Float audio of the given turns joined with silence, each faded in and out."""
    parts = []
    for s, e, _ in turns:
        a = bc.to_float(x16[int(s * bc.SR):int(e * bc.SR)]).copy()
        if len(a) > 2 * FADE:
            a[:FADE] *= np.linspace(0, 1, FADE, dtype=np.float32)
            a[-FADE:] *= np.linspace(1, 0, FADE, dtype=np.float32)
        parts += [a, GAP]
    return np.concatenate(parts)


def diarize(x16, turn_enc, maxt, n_cast):
    from scipy.cluster.hierarchy import fcluster, linkage

    t0 = time.time()
    p = vad_probs(x16)
    t_vad = time.time() - t0
    segs = bc.segments_from_probs(p)
    turns = bc.split_turns(x16, segs)
    n_all = len(turns)
    step = max(1.0, n_all / maxt)
    if n_all > maxt:
        turns = [turns[i] for i in np.linspace(0, n_all - 1, maxt).round().astype(int)]
    t0 = time.time()
    E = []
    for s, e, _ in turns:
        mid, half = (s + e) / 2, min((e - s), TURN_EMB_S) / 2
        E.append(turn_enc.embed(bc.to_float(x16[int((mid - half) * bc.SR):int((mid + half) * bc.SR)])))
    E = np.stack(E)
    t_emb = time.time() - t0
    C = E - E.mean(0)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    k_target = int(np.clip(2 * n_cast, 16, 30))
    lab = fcluster(linkage(C, method="average", metric="cosine"), t=k_target, criterion="maxclust")
    return {"turns": turns, "E": E, "lab": lab, "k_target": k_target, "step": step, "n_all": n_all,
            "t_vad": t_vad, "t_turn_emb": t_emb}


def clusters_of(d):
    """Kept clusters: [{id, members(sorted cleanest first), dur, intra, mean_vad}]"""
    out = []
    turns, E, lab = d["turns"], d["E"], d["lab"]
    for cid in np.unique(lab):
        idx = np.flatnonzero(lab == cid)
        dur = float(sum(turns[i][1] - turns[i][0] for i in idx))
        if dur < MIN_CLUSTER_S or len(idx) < MIN_CLUSTER_TURNS:
            continue
        cen = E[idx].mean(0)
        cen /= np.linalg.norm(cen)
        cs = E[idx] @ cen
        order = idx[np.argsort(-cs)]
        w = np.array([turns[i][1] - turns[i][0] for i in idx])
        out.append({"id": int(cid), "members": order, "dur": dur, "turns": len(idx),
                    "intra": float(cs.mean()),
                    "vad": float(np.average([turns[i][2] for i in idx], weights=w))})
    out.sort(key=lambda c: -c["dur"])
    return out


def pooled(x16, turns, members, enc):
    """Embed the cleanest turns of a cluster in up to MAX_CHUNKS chunks of <= CHUNK_S seconds."""
    chunks, cur, tot = [], [], 0.0
    for i in members:
        s, e, v = turns[i]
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
    acc, secs = 0, 0.0
    for tl, t in chunks:
        acc = acc + t * enc.embed(clip_audio(x16, sorted(tl)))
        secs += t
    v = np.asarray(acc, np.float32)
    return v / (np.linalg.norm(v) + 1e-12), secs


def process(film, models, turn_model, maxt):
    cid = film["copy_id"]
    outs = {m: bc.PHASE0 / "clusters" / m / f"{cid}.npz" for m in models}
    todo = [m for m in models if not outs[m].exists()]
    if not todo:
        return None
    st = {"copy_id": cid, "title": film["title_en"], "dur_s": film["duration_s"]}
    t0 = time.time()
    x16 = bc.decode(film["path"])
    st["t_decode"] = round(time.time() - t0, 1)
    DIAR.mkdir(parents=True, exist_ok=True)
    dp = DIAR / f"{cid}.npz"
    enc = {m: None for m in todo}
    if dp.exists():
        z = np.load(dp, allow_pickle=False)
        d = {"turns": [tuple(r) for r in z["turns"]], "E": z["E"], "lab": z["lab"],
             "k_target": int(z["k_target"]), "step": float(z["step"]), "n_all": int(z["n_all"]),
             "t_vad": float(z["t_vad"]), "t_turn_emb": float(z["t_turn_emb"])}
    else:
        te = bc.Encoder(turn_model)
        d = diarize(x16, te, maxt, len(film["cast"]))
        np.savez_compressed(dp, turns=np.array(d["turns"], np.float32), E=d["E"], lab=d["lab"], k_target=d["k_target"],
                            step=d["step"], n_all=d["n_all"], t_vad=d["t_vad"],
                            t_turn_emb=d["t_turn_emb"])
        del te
    st.update(t_vad=round(d["t_vad"], 1), t_turn_emb=round(d["t_turn_emb"], 1),
              turns_all=d["n_all"], turns_used=len(d["turns"]), step=round(d["step"], 2))
    cl = clusters_of(d)
    st["clusters"] = len(cl)
    st["clusters_ge15"] = sum(c["dur"] >= 15 for c in cl)
    t0 = time.time()
    for m in todo:
        e = bc.Encoder(m)
        embs, pooled_s = [], []
        for c in cl:
            v, secs = pooled(x16, d["turns"], c["members"], e)
            embs.append(v)
            pooled_s.append(secs)
        del e
        outs[m].parent.mkdir(parents=True, exist_ok=True)
        tmp = outs[m].with_name(f".{cid}.tmp.npz")
        np.savez(
            tmp,
            embeddings=np.stack(embs).astype(np.float32),
            durations_s=np.array([c["dur"] for c in cl], np.float32),
            turn_counts=np.array([c["turns"] for c in cl], np.int32),
            mean_vad=np.array([c["vad"] for c in cl], np.float32),
            intra_cos=np.array([c["intra"] for c in cl], np.float32),
            pooled_s=np.array(pooled_s, np.float32),
            est_total_s=np.array([c["dur"] * d["step"] for c in cl], np.float32),
            cluster_id=np.array([c["id"] for c in cl], np.int32))
        os.replace(tmp, outs[m])
    st["t_pooled"] = round(time.time() - t0, 1)
    st["mean_dur"] = round(float(np.mean([c["dur"] for c in cl])), 1) if cl else 0
    st["mean_intra"] = round(float(np.mean([c["intra"] for c in cl])), 3) if cl else 0
    st["rss_peak_mb"] = round(bc.rss_mb("VmHWM"))
    st["wall_s"] = round(sum(st[k] for k in ("t_decode", "t_vad", "t_turn_emb", "t_pooled")), 1)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="wespeaker_campp,wespeaker_r34_cmn")
    ap.add_argument("--turn-model", default="wespeaker_campp")
    ap.add_argument("--maxt", type=int, default=360)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default=None, help="i/n (internal)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--films", default="", help="comma separated copy ids")
    a = ap.parse_args()
    models = a.models.split(",")
    films = json.load(open(MAN))["films"]
    if a.films:
        want = {int(x) for x in a.films.split(",")}
        films = [f for f in films if f["copy_id"] in want]
    if a.limit:
        films = films[:a.limit]
    if a.jobs > 1 and not a.shard:
        # biggest films first, each to the least loaded worker
        load = [0.0] * a.jobs
        buckets = [[] for _ in range(a.jobs)]
        for f in sorted(films, key=lambda f: -f["duration_s"]):
            i = load.index(min(load))
            buckets[i].append(f["copy_id"])
            load[i] += f["duration_s"]
        env = dict(os.environ, BENCH_THREADS="1", OMP_NUM_THREADS="1")
        procs = []
        for b in buckets:
            cmd = [sys.executable, __file__, "--models", a.models, "--turn-model", a.turn_model,
                   "--maxt", str(a.maxt), "--films", ",".join(map(str, b)), "--shard", "1/1"]
            procs.append(subprocess.Popen(cmd, env=env))
        sys.exit(max(p.wait() for p in procs))
    log = bc.PHASE0 / "extract_log.jsonl"
    for k, f in enumerate(films):
        t0 = time.time()
        try:
            st = process(f, models, a.turn_model, a.maxt)
        except Exception as e:  # noqa: BLE001
            print(f"[{f['copy_id']}] {f['title_en']}: FAILED {e!r}", flush=True)
            continue
        if st is None:
            print(f"[{f['copy_id']}] skip (done)", flush=True)
            continue
        st["models"] = models
        with open(log, "a") as fh:
            fh.write(json.dumps(st) + "\n")
        print(f"[{f['copy_id']}] {f['title_en'][:30]:30} {st['wall_s']:6.1f}s "
              f"(dec {st['t_decode']} vad {st['t_vad']} turns {st['t_turn_emb']} pool {st['t_pooled']}) "
              f"turns {st['turns_used']}/{st['turns_all']} clusters {st['clusters']} "
              f"mean {st['mean_dur']}s intra {st['mean_intra']} rss {st['rss_peak_mb']}MB "
              f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
