# Voice matching prototype (paused, 2026-11-17)

Goal: fill the voice cast for copies with no archive cast data (185 of 457 owned films have no
archive entry; 162 copies are of unknown dub). Each voice gets the Albanian actor and, where
possible, the character, with a trust score, and uncertain ones go to a review page.

This folder is a throwaway prototype, not part of the app. Its data lives outside the repo, in
`/srv/scratch/voice-proto/` (`VOICE_PROTO_DIR` to move it): `models/` (ONNX models) and `work/`
(subtitles, speech masks, per-line voiceprints). The 16 kHz `.wav` files were not kept;
`prep.py` makes them again in about a minute.

## The idea

1. English subtitles from OpenSubtitles. Hard-of-hearing versions sometimes name the speaker
   (`MEGAMIND: ...`, `[BELLE] ...`), usually only when the speaker is off screen: 2-10% of lines.
2. Line the subtitles up with the Albanian audio. The dub follows the original lip timing, so
   speech in our audio starts and stops where the English lines do.
3. One voiceprint (speaker embedding) per subtitle line.
4. Character -> Albanian actor via the archive's roles (`ref_credits.role`).
5. An actor's voiceprints from known films find them in films with no cast data.

## What we found

Coverage, from a random 30 owned films (15 with archive cast, 15 without):

- English subtitles: 28 of 30. Hard-of-hearing version: 23. Usable character labels: about 20.
- The keyless legacy API works: `https://rest.opensubtitles.org/search/imdbid-<n>/sublanguageid-eng`
  with `User-Agent: TemporaryUserAgent`, and `follow_redirects` (it answers 302 first). The
  `SubDownloadLink` of each result is a gzip file. IMDb ids come from TMDB `external_ids`.
- Transcripts (character per line, no timings) are hard to get: transcripts.fandom.com blocks
  scripts (Cloudflare, 402), and web searches found one for 1 film in 10 (Totoro, nausicaa.net).

Alignment works. Test films: Megamind (copy 254), The Smurfs (202), Hey There, It's Yogi Bear!
(25). All three line up to within 0.1 s in every 8-minute section:

| Film | Speed | Offset |
|---|---|---|
| Megamind | 1.0 | -3.97 s |
| The Smurfs | 1.0 | +0.14 s |
| Yogi Bear | 1.0427 (PAL 25 fps) | -206.5 s, a different intro |

Pick the speed by whether every section agrees on the offset, not by the best overall overlap:
the latter chose the wrong speed for Yogi. Each section then takes its own offset, searched
within 30 s of the overall one. Skip cues that land before 0 s once shifted (adverts in the
subtitle file) and cues over 20 s long, or the embedder tries to allocate several GB.

Voice recognition does not work yet, with ready-made models:

| Test | wespeaker resnet34 | eres2net (3D-Speaker) |
|---|---|---|
| Name a labelled line's character from its voice, same film (leave-one-out) | at chance | Megamind 76%, Smurfs 53%, Yogi 63% (chance 69 / 28 / 48%) |
| Recognise an actor across films (6 testable characters) | 3 of 6 (centered) | 1 of 6 |
| Half of a long line picks its own other half, among 120 lines | 13% | 24% |

- Raw wespeaker voiceprints all sit at 0.7-0.98 cosine similarity to each other. Subtracting
  the film's mean voiceprint ("centered") spreads them out but doesn't help identification much.
- Removing the music first (Demucs htdemucs vocals stem, `sep.py`) changed nothing (52% vs 54%)
  and costs about 3.5 s of CPU per line.
- Likely causes: 1-2 s of stylised cartoon voice is too little for a model trained on
  interviews; actors change their voice per character (Lorenc Kaja is both Minion and Clumsy);
  the test set is tiny (3-30 labelled lines per character).

## What to try next (about a day)

1. Bigger ready-made models from the same release
   (github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models): CAM++, NeMo
   TitaNet large, wespeaker resnet221/293. Each is a drop-in for `MODELS` in `emb.py`.
2. Train on our own labels: align subtitles for about 100 known films. That gives thousands of
   lines tagged with the Albanian actor. Fit LDA/PLDA (or a small projection) on those, test
   on held-out films. This is the most promising route.
3. Pool lines per voice: cluster each film's 700-1,700 lines into voices first, then compare
   whole clusters across films instead of a few labelled lines.

Go on only if actor recognition across films becomes clearly reliable on held-out films. The
alignment and labelling parts are worth keeping whatever happens. The trust score would come
from the similarity, the margin over the second-best actor, and the seconds of speech, each
calibrated on films whose cast we know.

## Files

| File | What it does |
|---|---|
| `films.py` | The test films: library path and IMDb id |
| `cast.py` | Subtitle character -> Albanian actor for the test films (by hand; automatic matching would fuzzy-match the archive roles, which are sometimes Albanian: "Arushi Jogi" = Yogi, "Smithi" = Ranger Smith) |
| `prep.py` | 16 kHz audio, and the hard-of-hearing subtitle with the most speaker labels |
| `align.py` | Silero speech detection, and the subtitle speed and offset that fit it |
| `emb.py` | One voiceprint per subtitle line, with the line's speaker label |
| `sep.py` | The same for labelled lines after removing music (Demucs) |
| `loo.py` | Within one film: does a line's voice name its character? |
| `analyze.py` | Within films, voice grouping, and actors across films |

## Running

No project dependencies. Run from this folder:

```bash
uv run --no-project --with sherpa-onnx --with numpy --with scipy --with httpx python prep.py
uv run --no-project --with sherpa-onnx --with numpy --with scipy python align.py megamind smurfs yogi
uv run --no-project --with sherpa-onnx --with numpy --with scipy python emb.py eres2net megamind smurfs yogi
uv run --no-project --with sherpa-onnx --with numpy --with scipy python analyze.py eres2net center
uv run --no-project --with sherpa-onnx --with numpy --with scipy python loo.py smurfs smurfs.eres2net.emb.npy
```

`sep.py` also needs `demucs`, `soundfile` and the CPU build of torch
(`--extra-index-url https://download.pytorch.org/whl/cpu`). Keep jobs under a memory cap
(`ulimit -v 8000000`): the machine has 14 GB, and the app and Jellyfin run on it.

## Phase 0 benchmark (2026-12-20): audit fixes and subtitle-free clusters

The first prototype's "at chance" result was mostly bugs, not the idea:

1. The wespeaker/CAM++ ONNX files expect int16-scale samples into Kaldi fbank (hamming window) and then
   per-utterance **mean** normalisation (CMN). sherpa-onnx did neither for the r34 file (no
   `feature_normalize_type` in its metadata). Variance normalisation (CMVN) is *wrong* for these
   models: r34 within-film LOO 84/68/88% with CMN against 72/55/62% with CMVN, and 4/4 against 0/4 across
   films. 3D-Speaker models want [-1, 1] samples instead (`normalize_samples=1`).
2. Joining a character's speech into one clip and embedding it once beats averaging 1-2 s line
   embeddings (ResNet221 and ReDimNet2: 4/4 against 2/4 across films).
3. Per-film mean centring removes the protagonist's own voice. Do not centre saved embeddings.
4. `label_of` read "[YOGI LAUGHS]" as a Yogi line. `bench_common.label_of` drops sound cues and
   multi-speaker cues.

| File | What it does |
|---|---|
| `bench_select.py` | Picks the benchmark films from the catalog (read-only) -> `phase0/manifest.json` |
| `bench_common.py` | Streamed decode, Silero VAD with probabilities, the speaker encoders, `label_of` |
| `bench_models.py` | Encoder comparison on the 3 prototype films -> `phase0/bench_models/*.json` |
| `bench_extract.py` | Subtitle-free over-clustering and pooled cluster embeddings -> `phase0/clusters/<model>/<copy_id>.npz` |
| `bench_eval.py` | Zero-leakage weakly-supervised enrollment (EM-DD, Sinkhorn EM, NAP/LDA, AS-Norm) and CV/holdout evaluation |

Run from this folder, nice'd and capped (`OMP_NUM_THREADS`, `BENCH_THREADS`); `bench_select.py` needs the
project (`uv run --project ../.. python bench_select.py`), the rest `uv run --no-project --with
onnxruntime --with kaldi-native-fbank --with numpy --with scipy`. `bench_extract.py --jobs 3` is
resumable (it skips finished films) and keeps the per-film turn clustering in `phase0/diar/`, so another
encoder can be added later with `--models name` without redoing VAD or clustering.

### 50-film subtitle-free results (956 clusters, 2026-12-20)

Enrolling purely from film-level cast lists + diarized clusters (no subtitles at train or test time),
evaluated with leave-film-out title-grouped 5-fold CV and lift over a studio + year (±3) frequency prior:

- **`wespeaker_r34_cmn` (`EM-DD`):** 5-fold CV (`>=5` enroll films) `mAP = 0.652` (+0.204 over prior `0.448`),
  `P@5 = 0.626`, `R@15 = 0.708`, `AUC = 0.801`; Cross-Studio (`jess` -> non-`jess`) `mAP = 0.519` (+0.283);
  Cross-Era (`>=2000` -> `<2000`) `mAP = 0.493` (+0.248) / `AUC = 0.785` (`Sinkhorn-EM + NAP`);
  Closed-set dub verification `ROC-AUC = 0.988` (`97.9%` pairwise acc); calibrated `P >= 0.90` precision `94–95%`,
  `ECE = 0.016`, open-set `uFPR90 = 0.000`.
- **`wespeaker_campp` (`EM-DD`):** 5-fold CV (`>=5`) `mAP = 0.650` (+0.203), `R@15 = 0.714`, `AUC = 0.796`;
  Cross-Studio `mAP = 0.459` (+0.223); Closed-set dub verification `ROC-AUC = 0.980` (`97.9%` acc).
- **`ensemble_campp_r34` (L2-concatenated 768-d):** Closed-set dub verification `ROC-AUC = 0.992`
  (`100%` pairwise acc with film centering); Cross-Studio `AUC = 0.764` (+0.112).
- **Spoken end-credits ASR sanity check:** `0 / 20` ground-truth movies had spoken dub credits in the final 210 s (NO-GO).
