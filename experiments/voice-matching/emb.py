"""One voiceprint per subtitle line, on the Albanian audio, with the line's speaker label if any.

Alignment: the subtitle speed whose 8-minute sections agree best, then each section's own offset
(within 30 s of the overall one), so a different intro or a cut doesn't throw the rest off.
Writes work/<film>.lines.json and work/<film>.<model>.emb.npy.
"""

import json
import re
import sys

import align
import numpy as np
import sherpa_onnx

W = align.W
MODELS = {
    "wespeaker": "wespeaker_en_voxceleb_resnet34_LM.onnx",
    "eres2net": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
}
SFX = {
    "MUSIC", "LAUGHS", "SIGHS", "GASPS", "GASP", "SCREAMS", "GROANS", "CHUCKLES", "SINGING",
    "GRUNTS", "LAUGHING", "PANTING", "SCREAMING", "ALL", "BOTH", "MAN", "WOMAN", "TOGETHER",
    "CROWD", "CHEERING", "HUMMING", "WHISPERING", "GRUNTING", "SNORING", "BEEPING", "CRASH",
}
LAB = re.compile(r"^(?:\[([A-Z][A-Za-z .'-]{1,25})\]|([A-Z][A-Z .'-]{1,25}):)\s*")


def label_of(text):
    """(speaker, several_speakers) for a cue."""
    lines = [ln.strip() for ln in re.sub(r"<[^>]+>", "", text).split("\n") if ln.strip()]
    dashes = sum(1 for ln in lines if ln.startswith("-"))
    m = LAB.match(lines[0].lstrip("- ")) if lines else None
    who = None
    if m:
        who = (m.group(1) or m.group(2)).strip().upper()
        # "MEGAMIND GRUNTS", "[YOGI LAUGHS]": the first words are the speaker
        words = who.split()
        if who in SFX or words[0] in SFX:
            who = None
        elif len(words) > 1 and words[-1].endswith("S") and words[-1] not in {"MRS", "BOSS"}:
            who = " ".join(words[:-1]) or None
    return who, dashes >= 2


def fit(speech, cues):
    best = None
    for sc in align.SCALES:
        off, _ = align.best_offset(speech, align.sub_mask(cues, sc, len(speech)), 60000)
        scaled = [dict(q, start=q["start"] * sc, end=q["end"] * sc) for q in cues]
        loc = []
        for a in range(0, int(len(speech) * 0.01), 480):
            part = [q for q in scaled if a <= q["start"] + off * 0.01 < a + 480]
            if len(part) < 20:
                continue
            sh = [dict(q, start=q["start"] + off * 0.01, end=q["end"] + off * 0.01) for q in part]
            o, _ = align.best_offset(speech, align.sub_mask(sh, 1.0, len(speech)), 3000)
            loc.append((a, off * 0.01 + o * 0.01))
        spread = np.median([abs(lo - off * 0.01) for _, lo in loc]) if loc else 99
        if best is None or spread < best[0]:
            best = (spread, sc, off * 0.01, loc)
    return best


def main(name, model="wespeaker"):
    speech = np.load(W / f"{name}.vad.npy")
    cues = align.parse_srt((W / f"{name}.srt").read_text())
    spread, sc, off, loc = fit(speech, cues)
    print(f"{name}: speed {sc:.4f} offset {off:+.2f}s (sections within {spread:.2f}s)")

    def shift(t):
        a = t * sc + off
        near = [lo for s, lo in loc if s <= a < s + 480]
        return t * sc + (near[0] if near and abs(near[0] - off) < 30 else off)

    x = align.load(name)
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(align.M / MODELS[model]), num_threads=8)
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    lines, embs = [], []
    for q in cues:
        a, b = shift(q["start"]), shift(q["end"])
        who, multi = label_of(q["text"])
        i, j = int(a / 0.01), int(b / 0.01)
        m = speech[max(i - 10, 0):j + 10]
        # several speakers, under 0.8 s of speech, a runaway cue, or before the film starts
        if multi or len(m) == 0 or m.sum() < 80 or b - a > 20 or a < 0:
            continue
        # keep only the detected speech inside the cue (plus 0.1 s)
        idx = np.flatnonzero(m) + max(i - 10, 0)
        seg = np.concatenate([x[k * 160:(k + 1) * 160] for k in idx])
        s = ex.create_stream()
        s.accept_waveform(16000, seg)
        s.input_finished()
        e = np.array(ex.compute(s), dtype=np.float32)
        embs.append(e / np.linalg.norm(e))
        lines.append({"start": round(a, 2), "end": round(b, 2), "who": who,
                      "speech": round(float(m.sum()) * 0.01, 2), "text": q["text"][:80]})
    np.save(W / f"{name}.{model}.emb.npy", np.stack(embs))
    json.dump(lines, open(W / f"{name}.lines.json", "w"), indent=0)
    n = sum(1 for ln in lines if ln["who"])
    print(f"  {len(lines)} lines embedded, {n} labelled")


if __name__ == "__main__":
    model = sys.argv[1]
    for n in sys.argv[2:]:
        main(n, model)
