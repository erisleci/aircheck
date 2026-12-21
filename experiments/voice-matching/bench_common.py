"""Shared pieces for the Phase 0 voice benchmark: streamed audio, Silero VAD, speaker encoders.

The fixes the first prototype was missing (see README, "Audit"):
- wespeaker/CAM++ ONNX files want int16-scale samples ([-32768, 32767]) into Kaldi fbank (hamming),
  then a per-utterance mean (and, for the r34 file that has no metadata, variance) normalisation.
  sherpa-onnx fed them [-1, 1] floats and no normalisation.
- 3D-Speaker models take [-1, 1] samples (`normalize_samples=1`), povey window, mean normalisation.
- ReDimNet2 takes the raw [-1, 1] waveform; its mel front end is in the graph.

Keep the machine usable: THREADS caps ONNX Runtime, and every script here is meant to run under
`nice -n 10` with OMP_NUM_THREADS set.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
ROOT = Path(os.environ.get("VOICE_PROTO_DIR", "/srv/scratch/voice-proto"))
MODELS = ROOT / "models"
PHASE0 = ROOT / "phase0"
THREADS = int(os.environ.get("BENCH_THREADS", "3"))


def ort_session(path, threads=None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads or THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def rss_mb(key="VmRSS"):
    for ln in open("/proc/self/status"):
        if ln.startswith(key + ":"):
            return int(ln.split()[1]) / 1024
    return 0.0


# ---- audio ---------------------------------------------------------------------------------


def decode(path, start=None, duration=None):
    """Mono 16 kHz int16 samples of the first audio stream, decoded in one ffmpeg pipe.
    Nothing touches the disk. 90 minutes is about 170 MB."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int16)


def to_float(x):
    return x.astype(np.float32) / 32768.0


# ---- Silero VAD (v4 ONNX, 16 kHz) ------------------------------------------------------------


class Silero:
    WIN = 512  # 32 ms

    def __init__(self, path=None):
        self.s = ort_session(path or MODELS / "silero_vad.onnx", threads=1)

    def probs(self, x):
        """Speech probability per 32 ms frame. x float32 in [-1, 1]."""
        n = len(x) // self.WIN
        h = np.zeros((2, 1, 64), np.float32)
        c = np.zeros((2, 1, 64), np.float32)
        out = np.empty(n, np.float32)
        run = self.s.run
        for i in range(n):
            p, h, c = run(None, {"x": x[i * self.WIN:(i + 1) * self.WIN][None], "h": h, "c": c})
            out[i] = p[0, 0]
        return out


def segments_from_probs(p, thr=0.78, neg=0.5, min_sil=0.20, min_len=0.25, pad=0.06):
    """Speech segments (start_s, end_s, mean_prob) from frame probabilities, hysteresis style:
    a segment opens above `thr`, stays open while above `neg`, and closes after `min_sil` below it."""
    fr = Silero.WIN / SR
    segs = []
    i, n = 0, len(p)
    sil_frames = int(round(min_sil / fr))
    while i < n:
        if p[i] < thr:
            i += 1
            continue
        a = i
        last = i
        j = i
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


def split_turns(x16, segs, min_s=1.5, max_s=8.0):
    """Cut speech segments into turns of min_s..max_s, splitting long ones at their quietest
    spot (short-time energy) so no turn ends mid-word if it can be helped. Shorter than min_s
    is dropped. Returns [(start_s, end_s, vad_prob)]."""
    out = []
    hop = SR // 100  # 10 ms energy frames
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
            seg = x16[int(lo * SR):int(hi * SR)].astype(np.float32)
            nfr = len(seg) // hop
            if nfr < 5:
                out.append((s, s + max_s, pv))
                stack.append((s + max_s, e))
                continue
            en = (seg[:nfr * hop].reshape(nfr, hop) ** 2).mean(1)
            en = np.convolve(en, np.ones(5) / 5, "same")
            # prefer a split near the middle of what is allowed: penalise the distance from max_s/2
            pos = lo + (np.arange(nfr) + 0.5) * 0.01
            score = np.log(en + 1.0) + 0.002 * np.abs((pos - s) - max_s * 0.6) * 100
            k = int(np.argmin(score))
            cut = pos[k]
            stack.append((cut, e))
            stack.append((s, cut))
    out.sort()
    return out


# ---- speaker encoders --------------------------------------------------------------------------

# name -> (onnx file, front end, window, scale, normalisation)
SPECS = {
    "wespeaker_r34_cmn": ("wespeaker_en_voxceleb_resnet34_LM.onnx", "fbank", "hamming", 32768, "cmn"),
    "wespeaker_r34_cmvn": ("wespeaker_en_voxceleb_resnet34_LM.onnx", "fbank", "hamming", 32768, "cmvn"),
    "wespeaker_r221": ("wespeaker_en_voxceleb_resnet221_LM.onnx", "fbank", "hamming", 32768, "cmn"),
    "wespeaker_campp": ("wespeaker_en_voxceleb_CAM++_LM.onnx", "fbank", "hamming", 32768, "cmn"),
    "campplus": (
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", "fbank", "povey", 1, "cmn"),
    "redimnet2_b3": ("redimnet2-b3-vox2-lm.onnx", "wave", None, 1, None),
}


class Encoder:
    def __init__(self, name, threads=None):
        self.name = name
        f, self.front, self.window, self.scale, self.norm = SPECS[name]
        self.sess = ort_session(MODELS / f, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[-1].name if self.front == "wave" else \
            self.sess.get_outputs()[0].name
        if self.front == "fbank":
            import kaldi_native_fbank as knf

            o = knf.FbankOptions()
            o.frame_opts.dither = 0
            o.frame_opts.samp_freq = SR
            o.frame_opts.snip_edges = True
            o.frame_opts.window_type = self.window
            o.mel_opts.num_bins = 80
            o.energy_floor = 1.0
            self.knf, self.opts = knf, o

    def feats(self, x):
        """x float32 in [-1, 1] -> (T, 80) normalised fbank."""
        fb = self.knf.OnlineFbank(self.opts)
        fb.accept_waveform(SR, np.ascontiguousarray(x * self.scale, dtype=np.float32))
        fb.input_finished()
        n = fb.num_frames_ready
        f = np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)
        f -= f.mean(0, keepdims=True)
        if self.norm == "cmvn":
            f /= np.sqrt(f.var(0, keepdims=True) + 1e-8)
        return f

    def embed(self, x):
        """One L2-normalised embedding for float32 audio x in [-1, 1] (>= 0.5 s)."""
        if self.front == "wave":
            e = self.sess.run([self.out], {self.inp: x[None].astype(np.float32)})[0][0]
        else:
            e = self.sess.run([self.out], {self.inp: self.feats(x)[None]})[0][0]
        e = np.asarray(e, np.float32)
        return e / (np.linalg.norm(e) + 1e-12)


# ---- subtitles: who speaks a cue ----------------------------------------------------------------

SFX = {
    "MUSIC", "LAUGHS", "SIGHS", "GASPS", "GASP", "SCREAMS", "GROANS", "CHUCKLES", "SINGING",
    "GRUNTS", "LAUGHING", "PANTING", "SCREAMING", "ALL", "BOTH", "MAN", "WOMAN", "TOGETHER",
    "CROWD", "CHEERING", "HUMMING", "WHISPERING", "GRUNTING", "SNORING", "BEEPING", "CRASH",
    "LAUGH", "SIGH", "GROAN", "SCREAM", "SOBS", "SOBBING", "CRIES", "CRYING", "YELLS", "SHOUTS",
    "COUGHS", "COUGHING", "SNIFFS", "SNIFFLES", "WHIMPERS", "WHISTLES", "BARKS", "ROARS", "GROWLS",
    "CHUCKLING", "GIGGLES", "GIGGLING", "CLEARS", "SHRIEKS", "SQUEALS", "MUTTERS", "MUMBLES",
    "STAMMERS", "STUTTERS", "STRAINING", "EXCLAIMS", "BREATHING", "YAWNS", "HICCUPS", "BURPS",
    "SPEAKING", "CONTINUES", "SINGS", "GRUNT", "BEATBOXING", "ECHOING", "DISTORTED", "ECHOES",
    "FOREIGN", "INAUDIBLE", "CLATTERING", "BELL", "BELLS", "APPLAUSE", "GASPING", "CHATTERING",
    "VOCALIZING", "MOANS", "HOWLS", "HISSES", "WAILS", "SNARLS", "SQUEAKS", "SNORTS", "PURRS",
    "CHIRPS", "COOS", "CAWS", "TRILLS", "TRILLING", "SHUSHES", "CLICKS", "EXHALES", "INHALES",
}
LAB = re.compile(r"^(?:\[([A-Z][A-Za-z .'-]{1,25})\]|([A-Z][A-Z .'-]{1,25}):)\s*")
TAG = re.compile(r"^\s*[\[(]([^\])]{1,40})[\])]\s*")


def _clean(text):
    return [ln.strip() for ln in re.sub(r"<[^>]+>", "", text).split("\n") if ln.strip()]


def label_of(text):
    """(speaker, usable) for a subtitle cue.

    speaker is the upper-cased name before the dialogue ("[MEGAMIND] Hello", "YOGI: Hey"), or None.
    usable is False for cues that must not be used as a clean single-voice sample:
    - several speakers (two "- " lines, or two different speaker tags)
    - sound-effect cues: "[MEGAMIND LAUGHS]", "[GRUNTS]", "[MUSIC]": no words, or not the voice
      alone (the old version read "[YOGI LAUGHS]" as a Yogi line)
    """
    lines = _clean(text)
    if not lines:
        return None, False
    dashes = sum(1 for ln in lines if ln.startswith("-"))
    if dashes >= 2:
        return None, False
    first = lines[0].lstrip("- ").strip()
    m = LAB.match(first)
    who = None
    if m:
        who = (m.group(1) or m.group(2)).strip().upper()
        rest = first[m.end():].strip()
        words = who.split()
        if who in SFX or words[0] in SFX or any(w in SFX for w in words[1:]):
            # "[MEGAMIND LAUGHS]", "[ALL]": a sound cue, or a crowd, not one clean voice
            return None, False
        if not rest and len(lines) == 1:
            return None, False
    # another tag later in the cue: two speakers in one cue
    for ln in lines[1:]:
        m2 = LAB.match(ln.lstrip("- ").strip())
        if m2 and (m2.group(1) or m2.group(2)).strip().upper() != who:
            return None, False
    # a lone sound tag with no words: "[GRUNTS]", "(LAUGHING)"
    t = TAG.match(first)
    if t and not first[t.end():].strip() and len(lines) == 1:
        return None, False
    return who, True
