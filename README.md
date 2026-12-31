# Aircheck

[![CI](https://github.com/erisleci/aircheck/actions/workflows/ci.yml/badge.svg)](https://github.com/erisleci/aircheck/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Self-healing broadcast archival pipeline that records live TV, repairs broken captures, and files films and episodes into a Jellyfin library. I built it to archive pre-2013 Albanian-dubbed animated films and series on a single home server.

It runs as one Python process backed by SQLite, FastAPI, Jinja2, FFmpeg, Chromaprint, `faster-whisper`, and Gemini/OpenAI vision models. It reads a standard XMLTV guide and M3U playlists, watches guide-less channels with AI vision, monitors a local inbox, and gives Jellyfin read-only access to the media disk.

## Key capabilities

- **Channel-level DVR with audio-aligned gap fill** — records active channels in 1-minute `.ts` segments, drops silent/black feeds, and patches dropouts from a backup stream aligned by audio.
- **AI continuous channel watch** — watches guide-less channels via 3x2 frame contact sheets sent to Gemini or OpenAI vision models with blind secondary verification and adaptive probe intervals.
- **Learned auto-trim with A/V sync guard** — learns channel idents and show intros from manual trims using audio fingerprints and 32x18 video frames, holding copies that drift out of sync.
- **Post-trim verification & lossless rerun swaps** — spots buffer replays and audio holes after trimming and patches damaged stretches from clean reruns automatically.
- **Unnumbered episode deduplication & language checks** — drops repeat TV airings by audio and verifies spoken language on CPU with `faster-whisper`.
- **Crash-safe single-node operations** — one SQLite WAL database for catalog and job queue, mount-marker guards (`/health` returns `503` if a disk disappears), lossless MKV remuxing, and encrypted `restic` backups.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        XMLTV["XMLTV guide"]
        TS["M3U / MPEG-TS streams"]
        Inbox["Local inbox"]
    end

    subgraph Capture
        Rec["Channel recorder<br/>1-minute .ts segments"]
        Watch["AI channel watch<br/>3x2 contact sheets & vision LLM"]
        Stitch["Audio-aligned join<br/>backup fill and replay cut"]
    end

    subgraph Ingest
        Match["Title matcher<br/>aliases, TMDB, fuzzy"]
        Lang["Whisper language check"]
        Remux["Lossless MKV remux<br/>and NFO metadata"]
        Trim["Auto-trim<br/>audio and 32x18 frames"]
        Check["Post-trim checks<br/>replays, holes, rerun swap"]
    end

    subgraph Storage
        DB[("SQLite WAL<br/>catalog and job queue")]
        Disk["mergerfs media pool<br/>read-only to Jellyfin"]
        UI["Web UI and Telegram"]
        JF["Jellyfin"]
    end

    XMLTV --> Match --> Rec
    TS --> Rec --> Stitch --> Remux
    TS --> Watch --> Match
    Watch --> Remux
    Inbox --> Match --> Lang --> Remux
    Remux --> Trim --> Check --> Disk
    Remux <--> DB
    Check <--> DB
    DB <--> UI
    Disk --> JF
```

## How it works

Full architecture notes and table definitions live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The main pieces exist to handle specific problems in real broadcast captures.

### Timeline audio fingerprints

[`src/aircheck/fingerprint.py`](src/aircheck/fingerprint.py)

Plain Chromaprint decodes audio continuously and closes up gaps where packets went missing. On a rough recording, the fingerprint drifted 20 minutes ahead of the video clock by the end of a film.

Aircheck scans packet timestamps with ffprobe to find gaps longer than 50 milliseconds, while ignoring backwards jumps or jumps over 10 minutes as broken clocks. It computes Chromaprint in parallel 60-second chunks with a 3-second margin on each side, then inserts random 32-bit values into every gap. Random filler never matches real audio or another gap, and every index stays tied to the file's real timestamp.

### Channel recording and audio-aligned joins

[`src/aircheck/recorder.py`](src/aircheck/recorder.py)

Recording per programme causes back-to-back films on one channel to clash over start and end padding. Instead, the recorder captures each active channel into 1-minute `.ts` segments named by Unix timestamp and assembles each programme when its window ends.

Dead streams do not always disconnect. Some streams send black, silent placeholder video, or dump minutes of black video at download speed. The recorder drops any segment whose luma stays at or below 18 with volume at or below -70 dB, or whose duration exceeds elapsed wall time by more than 30 seconds.

When a spare connection is free, a second capture records the same channel from another source. Wall-clock timestamps cannot align the two captures. Sources lag behind each other by several seconds, stalls leave clock gaps with no lost frames, and reconnects can resend seconds already captured. Instead, the recorder matches 8 seconds of audio from each side of a segment boundary against the backup capture. It cuts any missing stretch from the backup, re-encodes only that patch to match the main stream's codecs and frame layout, and trims duplicated heads.

![TV guide showing an active recording, a failed one, scheduled films with the results of their test clips, and earlier recordings](docs/images/guide.png)

### Continuous AI channel watch

[`src/aircheck/watch.py`](src/aircheck/watch.py), [`src/aircheck/openai_auth.py`](src/aircheck/openai_auth.py)

Some channels have no XMLTV guide or publish unreliable schedules. For those channels, Aircheck streams a dedicated `watch_only` source continuously into a rolling buffer of 1-minute `.ts` segments without interfering with scheduled recordings.

Every few minutes, it extracts up to 6 non-flat frames from recent segments, stitches them into a compact 3x2 JPEG contact sheet (~45 KB), and asks a vision model (Gemini API or OpenAI/ChatGPT via OAuth PKCE) what is airing. Visual recognition works regardless of dubbing language and ignores channel logos.

To keep token usage low and avoid false triggers:

- **Adaptive probing:** checks every 5 minutes by default, relaxes to 20–25 minutes while cruising inside a confirmed film, and tightens again near the expected end or during ad breaks.
- **Blind secondary verification:** wanted, uncertain, or bouncing detections are double-checked by a stronger secondary model without prior film context so bad guesses do not trigger exports.
- **Boundary refinement:** once a wanted film ends (tolerating commercial breaks up to 15 minutes), boundary segments are scanned with FFmpeg `blackdetect` to refine the cut before joining the segments and queueing them for normal ingest.

### Auto-trim

[`src/aircheck/autotrim.py`](src/aircheck/autotrim.py)

TV schedules drift, so recordings include 5 to 20 minutes of padding. Black-frame and silence detectors misfire on animated films.

Each time you trim a recording by hand, Aircheck stores 60 seconds of timeline audio fingerprint and 45 seconds of 32x18 greyscale video frames at 5 frames per second on each side of both cuts. Once a channel has at least 3 manual film trims, or a show has 3 episode trims, auto-trim searches new recordings for matching audio and requires at least 40% of stored trims to agree. Films anchor to the channel's pre-film and post-film idents because end credits and gaps vary. Episodes pair opening and closing matches separated by the show's median trimmed length within 5%.

After audio matches, auto-trim looks within 25 seconds for the stored 32x18 frames. If the frames land more than 1 second away from the sound, auto-trim refuses to cut and flags the copy as out of sync. Automatic trims never store new training edges, so a bad cut cannot affect later recordings. In leave-one-out tests across 38 manual trims, auto-trim cut 25 cleanly and caught two recordings that were 10 seconds out of sync.

![Trim editor showing 17-frame strips around the start and the end of a recording](docs/images/trim-editor.png)

![Trim queue showing recordings that still have their padding, one with a cut auto-trim was unsure about, one failed and one queued](docs/images/trim-queue.png)

### Post-trim checks and rerun swaps

[`src/aircheck/checks.py`](src/aircheck/checks.py)

After every trim, Aircheck scans the copy for two faults that leave FFmpeg with a zero exit code. First, it compares the timeline fingerprint against itself at lags from 3 seconds to 10 minutes to spot buffer replays where the source sent the same stretch twice. It then checks that moving 32x18 video frames also repeated, so looped music under rolling credits does not trigger a false alarm. Second, it flags any single audio packet hole of at least 2 seconds, or short holes totaling 10 seconds or more.

When an episode airs again, ingest drops the rerun into `trash/repeats/` for 3 days and links it to the filed copy. The checker aligns the rerun by sound. If the filed copy has a replay or misses at least 3 seconds, and the rerun is clean across the whole episode, Aircheck copies that stretch losslessly from the rerun and moves the damaged file to trash.

### Unnumbered episodes and language checks

[`src/aircheck/series.py`](src/aircheck/series.py), [`src/aircheck/langcheck.py`](src/aircheck/langcheck.py)

Roughly 12% of TV guide episode listings include season and episode numbers. Aircheck fingerprints unnumbered recordings and compares them against earlier captures of the same show, ignoring matches shorter than 20 seconds so shared theme songs do not count. If matches cover at least 70% of the slot, Aircheck drops the repeat. New airings wait on a web page that shows frame thumbnails alongside TMDB episode summaries.

Some channels mix dubbed films with subtitled English broadcasts without marking the language in the guide. When language checking is enabled, `faster-whisper` runs the `small` model in int8 on CPU across up to 5 clips of 30 seconds spread through the file. It discards clips with under 10 seconds of speech, where Whisper guesses close to random, and weights language probabilities by speech duration so untranslated songs cannot outvote Albanian dialogue.

### Storage and operations

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

The catalog and the persistent job queue live in one SQLite database in WAL mode, so scheduled recordings, trims, and ingests survive crashes and reboots without Redis or Postgres. Ingest remuxes to MKV without re-encoding, mounts the library read-only in Jellyfin, and sends unmatched files to `unsorted/` rather than deleting them.

External USB drives hold a `.aircheck-media` marker file checked before every write. If a drive fails to mount, writes stop and `/health` returns HTTP 503 instead of filling the boot SSD. Drives sit behind `mergerfs` with the `epmfs` create policy so multiple dub versions of one film stay in the same folder on one disk, and adding a drive later changes one line in `/etc/fstab`. Nightly `restic` backups encrypt the library and catalog, and a monthly job restores one random film and the database to verify them.

## Voice-matching experiment

[`experiments/voice-matching/`](experiments/voice-matching/README.md)

I tested whether uncredited Albanian voice actors could be identified from audio by aligning English hard-of-hearing subtitles to Albanian dub audio. Alignment used Silero VAD and automatic PAL 25 frames-per-second speed detection at 1.0427x, followed by `wespeaker` and `eres2net` speaker embeddings.

Cross-language alignment locked within 0.1 seconds across every 8-minute block, including a PAL-sped-up film with a 206-second alternate intro. Off-the-shelf speaker models scored near chance on 1 to 2 seconds of stylized cartoon speech, even after removing music with Demucs. I left the prototype in `experiments/` with its leave-one-out numbers and paused work on it instead of shipping unreliable cast guesses.

## Tech stack

| Layer | Choice |
|---|---|
| Runtime & web | Python 3.12+, FastAPI, Uvicorn, server-rendered Jinja2 HTML |
| State & job queue | SQLite (WAL mode, 23 SQL migrations) |
| Media & signal processing | FFmpeg / ffprobe, Chromaprint, PyAV |
| Vision & speech AI | Gemini API, OpenAI/ChatGPT (OAuth PKCE), `faster-whisper` (int8 CPU) |
| Metadata & matching | TMDB API, `rapidfuzz`, Jellyfin `.nfo` sidecars |
| Operations | Docker Compose, `mergerfs`, `restic`, optional Telegram notifications |

## Running locally

### Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` compiled with `chromaprint` muxer support (included in Debian/Ubuntu `apt install ffmpeg` and the repo's `Dockerfile`; stock macOS Homebrew builds omit Chromaprint, so audio-fingerprint tests run in Linux/Docker or CI)

### Quickstart

You do not need a tuner or TV guide to test the pipeline:

```bash
cp .env.example .env       # configure TMDB_API_KEY, XMLTV_URL, STREAM_1_M3U_URL, or local paths
uv sync
uv run ruff check src tests
uv run pytest
uv run aircheck            # starts the web UI on :8080 and watches $SCRATCH_ROOT/inbox/
```

Key web UI pages and endpoints:

- `/` — overview: what is recording, what went wrong, and what needs a decision
- `/catalog` — library catalog and copy inspection (`/copies/{id}`)
- `/guide` & `/aired` — XMLTV schedule, active recordings, test clips, and airing history
- `/watch` — continuous EPG-less channel watches, vision probe history, and OpenAI/ChatGPT OAuth connection
- `/trim` & `/trim/{id}` — manual frame-strip trim editor and automatic trim queue with undo
- `/shows` & `/episodes` — followed series and unnumbered episode identification
- `/review` & `/voice` — manual match review and voice match review
- `/archive` & `/missing` — imported reference catalogs and wanted films without a source
- `/publish` — publishing queue and published copies
- `/sources`, `/jobs`, `/downloads` — M3U stream sources, repeating jobs, and the job queue with download history
- `GET /health` — JSON health check (database, free disk space, and media mount markers; returns `503` when a marker is missing)

Common CLI commands:

```bash
uv run aircheck ingest FILE --check-lang    # ingest one local file now
uv run aircheck match --sq "Mbreti Luan" --year 1994
uv run aircheck epg refresh                 # read the XMLTV guide and schedule recordings
uv run aircheck autotrim plan               # preview automatic ident-based cuts
uv run aircheck check --all --swap          # scan trimmed recordings for replays and holes
uv run aircheck watch list                  # list continuous EPG-less channel watches
```

To run Aircheck with Jellyfin in Docker:

```bash
./aircheckctl start
./aircheckctl status
```

## License

MIT
