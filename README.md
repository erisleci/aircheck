# Aircheck

A self-healing personal archival pipeline for capturing, verifying, trimming, and cataloging broadcast media—built originally to preserve vanishing pre-2013 Albanian-dubbed animated films and series on a single low-power home server.

Broadcast feeds drop packets, replay stale buffers, ship without episode numbers, mix dubbed and subtitled airings, and wrap programs in inconsistent station bumpers. Aircheck turns unreliable MPEG-TS streams and local inbox files into a clean, lossless, multi-version Jellyfin library using **Python, FastAPI, SQLite, HTMX, FFmpeg, Chromaprint, and Whisper**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs["User-Supplied Inputs"]
        XMLTV["XMLTV TV Guide"]
        TS["M3U / MPEG-TS Streams"]
        Inbox["Local Inbox (VHS/DVD rips)"]
    end

    subgraph Capture["Capture & Self-Healing"]
        Rec["Channel Recorder<br/>(1-min .ts segments)"]
        Stitch["Audio-Aligned Stitcher<br/>(backup fill & replay cut)"]
    end

    subgraph Pipeline["Ingest, Verification & QA"]
        Match["Multilingual Matcher<br/>(Aliases → TMDB → Fuzzy)"]
        Lang["Whisper Language Check<br/>(speech-weighted clips)"]
        Remux["Lossless MKV Remux<br/>+ NFO metadata"]
        Trim["Few-Shot Auto-Trim<br/>(audio + 32×18 frames)"]
        QA["Post-Trim QA<br/>(replay/hole scan + rerun heal)"]
    end

    subgraph Storage["Storage & Interfaces"]
        DB[("SQLite WAL<br/>Catalog + Job Queue")]
        Disk["mergerfs Media Pool<br/>(read-only to Jellyfin)"]
        UI["Web UI + Telegram Bot"]
        JF["Jellyfin"]
    end

    XMLTV --> Match --> Rec
    TS --> Rec --> Stitch --> Remux
    Inbox --> Match --> Lang --> Remux
    Remux --> Trim --> QA --> Disk
    Remux <--> DB
    QA <--> DB
    DB <--> UI
    Disk --> JF
```

---

## Engineering Problems & Design Decisions

Most of the design came directly from real broadcast failure modes rather than theory. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design document.

### 1. Timeline-Aware Audio Fingerprinting ([`src/aircheck/fingerprint.py`](src/aircheck/fingerprint.py))
* **Problem:** Standard Chromaprint collapses missing audio packets and decoder drops. On a degraded broadcast, the fingerprint drifts up to **20 minutes off the real video clock** by the end of a film.
* **Solution:** Scan audio packet timestamps with `ffprobe` to locate holes (>50 ms, ignoring broken clock jumps >10 min), compute Chromaprint in parallel 60-second chunks (with 3 s seek-warmup margins), and pad every hole with **random 32-bit filler**—preventing holes from matching real audio or each other while keeping every index locked to wall-clock time.

### 2. Audio-Aligned Broadcast Stitching & Fake-Stream Detection ([`src/aircheck/recorder.py`](src/aircheck/recorder.py))
* **Problem:** Live feeds fail in subtle ways: back-to-back programs collide when recorded per show; dead feeds send black/silent placeholder loops (sometimes at download speed, faster than real time); and wall-clock timestamps can't align a main capture with a backup capture because feeds lag by seconds, stall without losing frames, or resend duplicate buffers on reconnect.
* **Solution:**
  * Record *channels* into 1-minute `.ts` segments so back-to-back programs share one stream with full padding.
  * Drop black+silent chunks (`luma ≤ 18`, `≤ -70 dB`) and chunks whose video duration exceeds elapsed wall time by >30 s.
  * Stitch every segment boundary against a redundant backup capture by **matching 8-second audio fingerprints** instead of timestamps—cutting exact missing stretches from the backup (re-encoding *only* the patch to match the main stream's codec/resolution/interlacing) and trimming duplicated heads automatically.

### 3. Few-Shot Auto-Trim with Free A/V Desync Detection ([`src/aircheck/autotrim.py`](src/aircheck/autotrim.py))
* **Problem:** Broadcast schedules are loose, leaving 5–20 minutes of padding. Simple black-frame or silence detection misfires constantly on animated films.
* **Solution:** Each manual trim stores ±60 s of timeline audio fingerprint and ±45 s of **32×18 greyscale video frames (5 fps)** around the cuts. Once a channel (films) or show (episodes) has ≥3 manual trims, new recordings match channel bumpers / show intros by sound (requiring ≥40% consensus) and confirm them visually with the tiny frames.
  * **Films vs. episodes:** Film cuts anchor to the channel ident (ignoring variable credits/black gaps); episodes pair openings and endings separated by one median episode length (±5%).
  * **Free A/V desync detection:** If matching video frames appear >1 s away from their audio, auto-trim refuses to cut and flags the file as out of sync.
  * **No feedback drift:** Automatic trims never train new edges.
  * **Validation:** Leave-one-out testing on 38 manual trims auto-trimmed 25 cleanly and caught two 10-second A/V desyncs automatically.

### 4. Post-Trim Fault Detection & Self-Healing from Reruns ([`src/aircheck/checks.py`](src/aircheck/checks.py))
* **Problem:** Upstream feed hiccups can silently inject a 5–30 second buffer replay or drop audio packets without crashing FFmpeg.
* **Solution:** Search each trimmed file's timeline fingerprint against itself (3 s – 10 min lag) for repeated audio, then require **moving video frames to repeat too** (preventing false positives from looped credits music). When a rerun of the same episode airs later, it is aligned by audio; if the saved copy has a replay or ≥3 s gap and the rerun is clean, the clean stretch is losslessly swapped in and the damaged file moves to trash.

### 5. Unnumbered Episodes & Spoken-Language Verification ([`src/aircheck/series.py`](src/aircheck/series.py), [`src/aircheck/langcheck.py`](src/aircheck/langcheck.py))
* **Rerun deduplication:** Only ~12% of TV guide listings carry episode numbers. Unnumbered recordings are fingerprinted and compared against prior recordings of the same show, ignoring shared stretches under 20 seconds (opening/closing theme songs). Matches covering ≥70% drop automatically; genuinely new airings go to a frame-strip human tagging UI.
* **Dub vs. subtitled check:** `faster-whisper` (`small`, int8 on CPU) checks up to 5 distributed 30-second clips, discarding clips with <10 s of speech (where guesses approach random) and weighting language probabilities by speech duration so untranslated songs can't outvote dialogue.

### 6. Boring, Resilient Operations ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md))
* **Single process + SQLite WAL:** Catalog and persistent job queue in one database—survives crashes and power cuts without Redis, Celery, or Postgres.
* **USB storage guardrails:** External drives carry a `.aircheck-media` sentinel file checked before every write so an unmounted disk never silently fills the boot SSD; `mergerfs` (`epmfs`) keeps multi-version dubs grouped on one drive while allowing 1-line drive expansion.
* **Archive-first safety:** Lossless remux-only ingest, Jellyfin mounts media strictly read-only, bad matches route to `unsorted/` (never deleted), and encrypted `restic` backups include an automated monthly random-file restore test.

---

## R&D Experiment: Subtitle-Aligned Voice Matching ([`experiments/voice-matching/`](experiments/voice-matching/README.md))

An exploratory prototype testing whether uncredited voice actors could be identified by aligning English hard-of-hearing subtitles to Albanian dub audio via Silero VAD + automatic PAL 25 fps speed estimation (`1.0427×`), then clustering speaker embeddings (`wespeaker`, `eres2net`, with and without Demucs vocal separation).

* **What worked:** Cross-language lip-timing alignment locked within **0.1 s** across every 8-minute block (even with PAL speedup and a 206-second alternate intro).
* **What didn't:** Off-the-shelf speaker-embedding models scored near chance on 1–2 s stylized cartoon lines where one actor voices multiple characters. Documented with full leave-one-out benchmarks and paused rather than shipping an unreliable feature.

---

## Quickstart

No tuner or TV guide is required to run the pipeline locally:

```bash
cp .env.example .env       # optionally add TMDB_API_KEY, XMLTV_URL, STREAM_1_M3U_URL
uv sync
uv run pytest
uv run aircheck            # starts Web UI on :8080 and watches scratch/inbox/
```

Common CLI commands:

```bash
uv run aircheck ingest FILE --check-lang    # ingest a local file now
uv run aircheck match --sq "Mbreti Luan" --year 1994
uv run aircheck epg refresh                 # read XMLTV guide and schedule recordings
uv run aircheck autotrim plan               # preview automatic ident-based cuts
uv run aircheck check --all --swap          # scan trimmed recordings for replays/holes
```

To run with Jellyfin in Docker:

```bash
./aircheckctl start
./aircheckctl status
```

---

## License

MIT
