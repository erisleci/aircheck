# Aircheck Architecture & System Design

## Goal

Build a self-healing personal archive of broadcast animated films and series (originally created to preserve pre-2013 Albanian-dubbed releases) with as little manual maintenance as possible. Many archival broadcasts air infrequently or survive only on fragile copies, so the system prioritizes **lossless preservation**, **never deleting media on an uncertain match**, and **fail-closed storage checks**.

## Core Decisions

| Topic | Decision |
|---|---|
| Media server | Jellyfin (strictly read-only view of `/srv/media`) |
| Services | Docker Compose: `jellyfin` + single-process `aircheck` container |
| Stack | Python 3.12+, FastAPI, SQLite (WAL mode), server-rendered Jinja2/HTML, FFmpeg, rapidfuzz, faster-whisper |
| File format | Keep the source stream. Lossless remux to MKV—never re-encode during ingest |
| Remote access | Tailscale only; no public ports |
| Backups | Encrypted `restic` nightly snapshots + monthly automated random-file restore verification |
| TV guide | Standard XMLTV (`.xml` / `.xml.gz` via URL or local path), refreshed every 6 hours |
| Streams | Standard M3U / MPEG-TS playlists (e.g., local DVB/HDHomeRun/Tvheadend tuners) |
| Recording | Aircheck records with FFmpeg into 1-minute `.ts` segments; Jellyfin only serves finished files |
| Source of truth | SQLite catalog (`catalog.db`) for both media inventory and persistent job queue |

---

## Hardware & Storage Design

Designed for a quiet, single-box home server (e.g., OptiPlex 7070, i7-9700 with QuickSync, 16 GB RAM, internal SSD + external USB 3.0 UASP HDD enclosure):

| Tier | Mount | Contents |
|---|---|---|
| Internal SSD | `/` | OS, Docker, repo |
| | `/srv/appdata` | Jellyfin config/metadata, Aircheck's SQLite catalog |
| | `/srv/scratch` | Active captures, downloads, frame cache, ingest inbox |
| USB HDD(s) | `/mnt/hdd1` | Standalone ext4 library disk |
| `mergerfs` pool | `/srv/media` | Pooled library view (`/mnt/hdd1`, expandable later with 1 line in `/etc/fstab`) |

Downloads and recordings write to the SSD first; ingest moves complete MKVs to the HDD pool atomically.

### USB Disk Failure Guardrails

An external USB disk can disconnect or fail to mount at boot. If that happens, `/srv/media` silently becomes an empty folder on the boot SSD—filling the OS drive while Jellyfin sees an empty library. Four rules prevent that:

1. Mount by UUID with `nofail` and `x-systemd.device-timeout=30s` so a missing disk never blocks boot.
2. Every library disk carries a sentinel marker file (`/mnt/hddN/.aircheck-media`). Ingest, downloads, and backups verify every configured marker before writing; if any is missing, writes halt and `/health` returns HTTP 503.
3. Containers start only after the disks and `mergerfs` pool are mounted.
4. `mergerfs` uses `epmfs` (existing path, most free space) with `minfreespace=100G` so multiple dub versions of one film always land in the same folder on the same disk (required by Jellyfin version grouping), while any single disk remains readable standalone on another Linux machine.

---

## Folder Layout

```text
/srv/media/
  movies/
    The Lion King (1994) [tmdbid-8587]/
      The Lion King (1994) [tmdbid-8587] - StudioA.mkv
      The Lion King (1994) [tmdbid-8587] - StudioA.nfo
      The Lion King (1994) [tmdbid-8587] - unknown.mkv
  shows/
    <Show> (<year>) [tmdbid-N]/tvshow.nfo
    <Show> (<year>) [tmdbid-N]/Season 01/<Show> S01E01.mkv
  unsorted/
    other-language/
    shows/<Show> (<year>) [tmdbid-N]/<date> <channel>.mkv
  trash/
    repeats/                  # dropped rerun captures kept for SERIES_REPEAT_KEEP_D (3) days
/srv/scratch/
  inbox/                      # drop local rips here for automatic ingest
  captures/                   # active 1-minute .ts channel segments
  recordings/                 # stitched recordings waiting for ingest
  frames/                     # cached JPEG thumbnails for the manual Trim UI
```

The `[tmdbid-N]` tag lets Jellyfin match folders deterministically. Files named `<folder> - <label>.mkv` appear in Jellyfin as selectable versions of one film (one per dub studio).

---

## Data Model (SQLite WAL)

Everything lives in one SQLite database (`catalog.db`, WAL mode, 19 versioned SQL migrations):

- `titles`: movies, shows, and episodes (with `tmdb_id`, localized titles, `year`, `animated`).
- `aliases`: normalized alternative titles pointing to a `titles` row with provenance. Checked first on every match so a manual correction is only made once.
- `copies`: one row per file on disk (`title_id`, `dub_label`, `audio_lang`, resolution, duration, size, `health`, `health_notes`, `needs_trim`, `needs_episode`).
- `epg_programmes` & `epg_matches`: full permanent airing history across all configured channels.
- `programme_kinds`: cached film-vs-series classification per guide title (TMDB movie vs. TV disambiguation, with sticky manual overrides).
- `recordings` & `recording_tests`: scheduled/active/completed captures and pre-recording 20 s channel health probes.
- `trim_edges` & `auto_trims`: learned ident audio/video signatures from manual trims and audit log of automatic trims (including `untrimmed_path` for one-click Undo).
- `copy_checks` & `copy_backups`: post-trim fault reports (replays, audio holes, A/V desync) and kept rerun backups eligible for lossless healing.
- `jobs`: persistent SQLite job queue (`type`, `payload`, `status`, `attempts`, `run_after`, `progress`, `last_error`) surviving restarts and crashes.

---

## Key Subsystems

### 1. Multilingual Entity Resolution (`matcher.py`, `kinds.py`)
1. Exact lookup in `aliases` (lowercased, NFKD diacritics stripped, punctuation/year removed).
2. TMDB search with `original_title` + `year` when present.
3. TMDB search with localized title (`sq`), then English title.
4. `rapidfuzz` similarity against candidate titles across languages.

A match is automatic only when a single candidate matches on title and year (±1 year). Everything else routes to the human Review queue; confirming a match inserts an alias permanently.

### 2. Channel-Level Broadcast Recorder (`recorder.py`)
- **Channel capture, not programme capture:** While any scheduled window (programme + padding) is open on a channel, FFmpeg stream-copies the channel into 1-minute `.ts` files named by Unix timestamp. Back-to-back airings share one connection with full padding, and crashes lose at most the minutes the feed was down.
- **Pre-recording test clips:** 30 minutes before a scheduled recording, a 20 s probe verifies stream availability and captures a thumbnail.
- **Stand-in / placeholder detection:** Streams that serve black+silent placeholder video (`YAVG ≤ 18` across ≥95% of frames and `mean_volume ≤ -70 dB`), or burst faster than real time (>30 s more video than elapsed wall time), are dropped and treated as stream failures.
- **Redundant backup + audio-aligned stitching:** When a spare tuner/connection is idle, a backup capture records the same channel from a second source. When the window closes, segment boundaries are aligned against the backup using **8-second audio fingerprints** instead of wall-clock time—cutting missing stretches from the backup (re-encoding *only* the short patch to match the main stream's exact codec/resolution/interlacing/sample-rate) and trimming duplicated heads on reconnect.

### 3. Timeline-Aware Audio Fingerprinting (`fingerprint.py`)
Plain Chromaprint collapses packet drops and decoder holes, drifting minutes off wall-clock time on degraded streams. `fingerprint.compute(..., timeline=True)`:
1. Scans audio packet timestamps with `ffprobe` to find real holes (>50 ms; backwards jumps or jumps >10 min are treated as broken timestamps, not holes).
2. Computes Chromaprint in parallel 60-second chunks with 3 s warmup margins on each side.
3. Pads every hole with random 32-bit values so holes never falsely match real audio or other holes, locking index `i` strictly to `start_s + i / ITEMS_PER_S`.

### 4. Few-Shot Auto-Trim & A/V Desync Detection (`autotrim.py`)
- **Learning:** Every manual trim stores ±60 s of timeline audio fingerprint and ±45 s of **32×18 greyscale video frames (5 fps)** around both cut edges, grouped by channel (films) or show (episodes). Automatic trims never teach, preventing feedback drift.
- **Films:** Anchor start/end cuts to where the channel's pre/post ident audio stops/starts (requiring ≥40% of stored edges, min 2, to agree within 2 s).
- **Episodes:** Match intro/credits across the file and select the start/end pair separated by the show's median trimmed episode length (±5%).
- **Visual confirmation & A/V sync guard:** Searches ±25 s around the audio match for the stored 32×18 frames (skipping flat/dark frames). If the picture lands >1 s away from the audio, auto-trim refuses to cut and flags the copy as out of sync.

### 5. Post-Trim QA & Self-Healing from Reruns (`checks.py`)
- **Buffer replay detection:** Self-matches the timeline fingerprint (3 s – 10 min lag, skipping low-entropy silence/tones), then verifies with 32×18 moving frames that video also repeated (preventing false positives on looped music under rolling credits).
- **Audio hole scan:** Flags single dropouts ≥2 s or cumulative micro-dropouts ≥10 s.
- **Rerun healing:** Dropped episode reruns stay in `trash/repeats/` for 3 days and are linked in `copy_backups`. If the archived copy has a replay or ≥3 s gap, and the rerun is clean and covers the whole episode, the matching stretch is losslessly cut from the rerun to replace the damaged file.
- **Deleting by hand:** a copy's page has "Delete this copy" (with a confirm). The file and .nfo move to `trash/` (and a film folder left with only artwork too), the catalog row is removed with its checks, trims and episode links, queued jobs for it are cancelled, and Jellyfin refreshes. Refused while a job is running on the copy.

### 6. Unnumbered Episodes & Spoken-Language Verification (`series.py`, `langcheck.py`)
- **Episode repeat detection:** Unnumbered airings are fingerprinted and compared against earlier captures of the same show, requiring matching stretches ≥20 s (ignoring shared theme songs) covering ≥70% of the slot.
- **Whisper language verification:** When enabled (`--check-lang` or sidecar flag), `faster-whisper` (`small`, int8 on CPU) samples up to 5 distributed 30-second clips, verifies each seek landed, drops clips with <10 s of speech, and computes speech-duration-weighted language probabilities so untranslated songs cannot outvote dialogue.

---

## Backups & Recovery

- Nightly encrypted `restic` snapshots of `/srv/media/movies`, `/srv/media/unsorted`, `/srv/media/shows`, an online SQLite `.backup` of `catalog.db`, and Jellyfin config.
- Retention: 7 daily, 4 weekly, 12 monthly.
- Monthly automated restore drill pulls one random film and the database into a temp directory, verifies integrity, and sends a Telegram status report.
