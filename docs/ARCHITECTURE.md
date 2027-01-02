# Aircheck architecture

## Goal

Aircheck builds and maintains a personal archive of broadcast animated films and series with minimal manual work. I originally wrote it to preserve pre-2013 Albanian-dubbed releases. Many of these broadcasts air infrequently or survive only as single copies, so the design prioritizes lossless files, keeping unmatched media instead of deleting it, and halting writes when storage is missing.

## Core decisions

| Topic | Decision |
|---|---|
| Media server | Jellyfin with read-only access to `/srv/media` |
| Services | Docker Compose running `jellyfin` and one `aircheck` container |
| Stack | Python 3.12+, FastAPI, SQLite in WAL mode, server-rendered Jinja2 HTML, FFmpeg, rapidfuzz, faster-whisper |
| File format | Keep the original streams. Remux to MKV without re-encoding during ingest |
| Remote access | Tailscale only, with no public ports |
| Backups | Nightly encrypted `restic` snapshots and a monthly automated restore test |
| TV guide | Standard XMLTV `.xml` or `.xml.gz` from a URL or local path, refreshed every 6 hours |
| Streams | Standard M3U and MPEG-TS playlists from local tuners or user-supplied streams |
| Recording | Aircheck records with FFmpeg into 1-minute `.ts` segments. Jellyfin serves finished files |
| Source of truth | SQLite catalog at `catalog.db` for both library metadata and the persistent job queue |

## Hardware and storage

Aircheck runs on a single home server such as an OptiPlex 7070 with an i7-9700 for Intel QuickSync, 16 GB of RAM, an internal SSD, and an external USB 3.0 UASP drive enclosure.

| Tier | Mount | Contents |
|---|---|---|
| Internal SSD | `/` | OS, Docker, repository |
| | `/srv/appdata` | Jellyfin config and metadata, Aircheck's SQLite catalog |
| | `/srv/scratch` | Active captures, downloads, frame cache, ingest inbox |
| USB HDD | `/mnt/hdd1` | Standalone ext4 library disk |
| `mergerfs` pool | `/srv/media` | Pooled library view over `/mnt/hdd1` and any later disks |

Downloads and recordings write to the SSD first. Ingest moves complete MKVs to the HDD pool atomically.

### USB disk rules

An external USB disk can disconnect or fail to mount at boot. When that happens, `/srv/media` becomes an empty folder on the boot SSD. Without checks, the app would fill the OS drive and Jellyfin would treat the library as empty. Four rules prevent that:

1. Mount each drive by UUID with `nofail` and `x-systemd.device-timeout=30s` so a missing disk does not block boot.
2. Put a marker file at `/mnt/hddN/.aircheck-media` on every library disk. Ingest, downloads, and backups verify every configured marker before writing. If any marker is missing, writes stop and `/health` returns HTTP 503.
3. Start the containers only after the disks and the `mergerfs` pool mount.
4. Configure `mergerfs` with the `epmfs` create policy and `minfreespace=100G`. Multiple dub versions of one film land in the same folder on one disk, which Jellyfin requires for version grouping, while every disk remains a plain ext4 filesystem readable on another Linux machine. Adding a disk later changes one line in `/etc/fstab`.

## Folder layout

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
    shows/<Show> (<year>) [tmdbid-N]/<date> <channel>.mkv
  trash/
    repeats/                  # dropped rerun captures kept for SERIES_REPEAT_KEEP_D (3) days
/srv/scratch/
  inbox/                      # drop local rips here for automatic ingest
  captures/                   # active 1-minute .ts channel segments
  recordings/                 # stitched recordings waiting for ingest
  frames/                     # cached JPEG thumbnails for the manual Trim UI
```

The `[tmdbid-N]` tag lets Jellyfin match folders without guessing. Files named `<folder> - <label>.mkv` appear in Jellyfin as selectable versions of one film, one per dub studio.

## Data model

Everything lives in one SQLite database at `catalog.db` in WAL mode, managed by 23 numbered SQL migrations:

- `titles` stores movies, shows, and episodes with `tmdb_id`, localized titles, `year`, and `animated`. `default_dub` names the `copies.dub_label` to offer first when a film has several. Two dubs of a film by one studio are labelled `Studio (1st dub)` and `Studio (2nd dub)`.
- `aliases` maps normalized alternative titles to a `titles` row along with provenance. Matching checks this table first so you only confirm a title once.
- `copies` holds one row per file on disk, including `title_id`, `dub_label`, `audio_lang`, resolution, duration, size, `health`, `health_notes`, `needs_trim`, and `needs_episode`.
- `epg_programmes` and `epg_matches` keep permanent airing history across all configured channels.
- `programme_kinds` caches film versus series classification per guide title from TMDB, with manual overrides that never get overwritten. A close call is marked `unsure`; an animated one from before the cutoff is sent once on Telegram and listed under "Film or series?" on the Guide page until decided by hand. When a film and a series share a name (a 1999 film and a 2003 cartoon), an airing that cannot be the decided title (a short slot of a film from another year, or a long slot older than the series) gets its own key, the name plus the guide year. Repeated words count when names are compared ("Jin Jin" is not "Jin"). An old series TMDB cannot identify, which the guide does not mark as animated, is sent once on Telegram while an airing is still to come, so it can be followed by its TMDB link.
- `iptv_sources` holds the stream sources (an M3U playlist URL or local path, connections, priority) with optional `backup_urls`: other addresses of the same server. The playlist is read from the main address first, then from the same path on each backup, and the recorder opens a stream the same way (also trying the main address for a stream listed from a backup). A stream on some other host has no alternates.
- `recordings` and `recording_tests` track scheduled, active, and completed captures plus pre-recording 20-second channel probes.
- `stream_watches`, `watch_airings`, and `watch_probes` track continuous EPG-less channel watches, visually detected airings, and individual vision-model probes.
- `trim_edges` and `auto_trims` store learned ident audio and video signatures from manual trims plus an audit log of automatic trims, including `untrimmed_path` for one-click undo.
- `copy_checks` and `copy_backups` record post-trim faults such as replays, audio holes, and audio-video sync drift, along with kept reruns eligible for lossless replacement.
- `jobs` acts as a persistent SQLite job queue with `type`, `payload`, `status`, `attempts`, `run_after`, `progress`, and `last_error` so work survives restarts and crashes.

## Subsystems

### Multilingual title matching

`matcher.py` and `kinds.py` resolve guide and file titles in four steps:

1. Look up the normalized title in `aliases`, after lowercasing, stripping NFKD diacritics, and removing punctuation and years.
2. Search TMDB with `original_title` and `year` when present.
3. Search TMDB with the localized `sq` title, then the English title.
4. Score remaining candidates across languages with `rapidfuzz`.

A match is automatic only when one candidate matches on title and falls within 1 year of the expected year. Uncertain matches go to the review queue. Confirming a match writes a permanent row to `aliases`.

### Channel-level broadcast recorder

`recorder.py` records channels rather than individual programmes. While any scheduled window is open on a channel, FFmpeg stream-copies that channel into 1-minute `.ts` files named by Unix timestamp. Back-to-back airings share one connection with full padding, and a crash loses only the minutes the stream was down.

Thirty minutes before a scheduled recording, a 20-second test clip verifies stream availability and captures a thumbnail. During capture, the recorder drops placeholder segments whose luma stays at or below 18 across at least 95% of frames with mean volume at or below -70 dB, as well as segments holding more than 30 seconds more video than elapsed wall time.

A failing encoder upstream can send one frame in nine with a scrap of sound, in a steady beat, while the file still decodes without errors. `media.choppy_minutes()` hears this in the sound. After two such minutes in a row the capture moves to the channel's next stream, or reconnects when there is no other, trying each stream at most once in 10 minutes. A watched channel's other feeds are looked up by name (`watch.other_feeds`) when its own first breaks up. Ingest runs the same check: a file with broken minutes is marked suspect, and bad from a fifth of its length, so the programme is recorded again.

When a spare connection is free, a second capture records the same channel from another source. When the recording window closes, the recorder aligns every segment boundary against the backup capture using 8-second audio fingerprints instead of wall-clock timestamps. It cuts missing stretches from the backup, re-encodes only those short patches to match the main stream's codecs, resolution, interlacing, and sample rate, and trims duplicated heads after reconnects.

The joined file is checked against the length of its parts, because ffmpeg can stop halfway and still report success; a join that fails is tried again 5 minutes later with the segments kept. Ingest likewise checks that a remux is as long as its source before the source is deleted. A film saved from a channel watch carries its gaps too: more than a minute lost inside it marks the copy `suspect`.

When the guide replaces the programme in a slot, its film match is made again and a scheduled recording follows the new times. One the wanted rule made is dropped if the new film isn't wanted; one asked for by hand stays. A TMDB lookup that failed is not stored as "no such film", and a real "no such film" is asked again after a week. When channels can't be read, the next try comes sooner, and the second failure in a row sends one Telegram message.

### Timeline audio fingerprinting

`fingerprint.py` solves timestamp drift in Chromaprint. Plain Chromaprint closes up missing audio packets and decoder drops, drifting minutes off the video clock on degraded streams. `fingerprint.compute(..., timeline=True)` does three things:

1. It scans audio packet timestamps with `ffprobe` to find real holes longer than 50 milliseconds. Backwards jumps or jumps over 10 minutes count as broken timestamps rather than holes.
2. It computes Chromaprint in parallel 60-second chunks with 3-second warmup margins on each side.
3. It pads every hole with random 32-bit values so holes match neither real audio nor other holes, keeping index `i` at `start_s + i / ITEMS_PER_S`.

### Auto-trim and sync checks

`autotrim.py` learns where to cut recordings from manual trims. Every manual trim stores 60 seconds of timeline audio fingerprint and 45 seconds of 32x18 greyscale video frames at 5 frames per second on each side of both cuts, grouped by channel for films and by show for episodes. Automatic trims never store new training edges, so one bad cut cannot affect later trims.

For films, cuts anchor to where the channel's pre-film and post-film ident audio stops and starts. At least 40% of stored edges, with a minimum of 2, must agree within 2 seconds. For episodes, auto-trim matches opening and closing segments across the file and picks the pair separated by the show's median trimmed length within 5%.

After audio matches, auto-trim searches within 25 seconds for the stored 32x18 frames while skipping flat or dark frames. If the matching frames land more than 1 second away from the sound, auto-trim refuses to cut and marks the copy as out of sync.

### Post-trim checks, rerun swaps, and deletion

`checks.py` inspects every trimmed recording for two faults. First, it self-matches the timeline fingerprint at lags from 3 seconds to 10 minutes, skipping low-entropy silence or steady tones, to detect buffer replays. It then verifies with moving 32x18 frames that video also repeated, so looped music under rolling credits does not trigger a false alarm. Second, it flags any single audio packet hole of at least 2 seconds or cumulative short holes totaling 10 seconds or more.

Dropped episode reruns stay in `trash/repeats/` for 3 days and link to the filed copy in `copy_backups`. If the filed copy has a replay or lacks at least 3 seconds, and the rerun is clean across the full episode, Aircheck cuts the matching stretch losslessly from the rerun and moves the damaged file to trash.

Each film page also has a manual "Move to trash" action behind a confirmation prompt. It moves the video file and its `.nfo` to `trash/`, removes a film folder that only has artwork left, deletes the catalog row along with its checks, trims, and episode links, cancels queued jobs for that copy, and refreshes Jellyfin. Deletion is refused while a job is running on the copy.

### Unnumbered episodes and language verification

`series.py` handles TV guide listings that omit episode numbers. Unnumbered airings are fingerprinted and compared against earlier captures of the same show, requiring matching stretches of at least 20 seconds so shared theme songs do not count. Matches covering at least 70% of the slot drop automatically.

`langcheck.py` verifies spoken language when `--check-lang` or the sidecar flag is set. `faster-whisper` runs the `small` model in int8 on CPU across up to 5 clips of 30 seconds spread through the file. It skips damaged audio packets, verifies each seek landed, discards clips with under 10 seconds of speech, and weights language probabilities by speech duration so untranslated songs cannot outvote dialogue. Confirmed other-language files are discarded so the title stays wanted; uncertain results are filed as `suspect` for manual review.

### Quiet hours

`QUIET_START` and `QUIET_END` (local time, off by default) set hours in which only recording and watching go on, for a server that stands where people sleep. The workers leave every job in the queue except the light ones in `window.LIGHT_JOBS`, including jobs queued "now". A download, encode, upload or long voice pass that is already running stops at its next progress report and resumes afterwards.

## Web UI

FastAPI and Jinja2 render every page on the server. There is no build step and no outside font or script, except hls.js, which loads when a browser needs it for live view.

- **Shell** (`templates/base.html`): a rail on the left on wide screens, a bar at the bottom with pop-up menus on phones. `nav.py` holds the app's name, mark and page map.
- **Static files** (`static/`): one stylesheet, one script and the IBM Plex Sans fonts with their licence (SIL Open Font License, `static/fonts/LICENSE`). `web.static_url` puts a content hash in each address, so browsers never keep an old file.
- **Shared parts**: `templates/_ui.html` holds the building blocks, and `states` in it gives every stored state one name, icon and color. `listing.py` holds paging, filters, queues and safe return targets.
- **Theme**: dark is the default whatever the system prefers. The switch in the rail keeps "light" in a cookie, so the server draws the right theme from the start.
- **Lists** are filtered, sorted and paged on the server. Search ignores case and accents (`normalize.fold`). Every form carries its list's address (`back_to` or `next`), so an action returns to the same list. A return target outside the app is refused.
- **Addresses in errors**: a stream address may hold a login, so errors go through the `scrub` filter (`streams.scrub`), which cuts every address to its host.

Pages:

- **Overview** (`/`): what is recording or running now, problems, what needs a decision, the next recordings, publishing and channel watch. It only reads.
- **Catalog** (`/catalog`, `/copies/{id}`): films, copies, dub labels and health. Old `/?q=` links lead there.
- **Guide** (`/guide`): recordings on top, then the schedule. A running or failed recording and the next three scheduled ones are always listed, whatever the filters. Cancelling a scheduled recording that has begun meanwhile does nothing, so a stale page can't stop it.
- **Watch** (`/watch`): unavailable channels, unidentified films and films being saved come first and are never paged or filtered away. While a channel plays, forms are sent in the background and only the parts marked `data-part` are renewed, so the player goes on.
- **Aired** (`/aired`) and **Publish** (`/publish`): one list each. Publishing several films at once, republishing and clearing the queue ask first.
- **Review queues**: Matches (`/review`), Trim (`/trim`), Episodes (`/episodes`) and Voices (`/voice`). A decision opens the next item that still waits, with the same filters and order. `then` (the next item when the page was drawn) says the decision came from an item's page. `was` says the item was still waiting, so an answer from an old tab changes nothing once the item was dealt with elsewhere. A failure stays on the item. See `ReviewQueue` and `Decision` in `web.py` and `Queue` in `listing.py`.
- **Wanted** (`/missing`): wanted films no source can fetch by itself, grouped by what the library owns.
- **Downloads** (`/downloads`): what is downloading or being filed, the job queue and every finished download. Only the part under Now renews itself, from `/tracker/live`. `/tracker` leads to `/downloads#now`.
- **Shows** (`/shows`) and **Archive** (`/archive`): followed series and the imported reference catalogs.
- **Sources** (`/sources`): M3U playlists, their settings and the channels each one has. A full playlist URL is drawn only with `?show=1`. The browser doesn't store that answer, and no form or link on it leads back to it. A backup address with a login is shown without it and keeps it when saved unchanged.
- **Jobs** (`/jobs`): the repeating jobs with "Run now", and recent runs.

Keyboard shortcuts sit on elements as `data-key`. They follow links and play clips; on a button that decides something they only move the focus.

## Backups and recovery

Nightly encrypted `restic` snapshots back up `/srv/media/movies`, `/srv/media/unsorted`, `/srv/media/shows`, an online SQLite `.backup` of `catalog.db`, and Jellyfin config. Retention keeps 7 daily, 4 weekly, and 12 monthly snapshots. A monthly automated job restores one random film and the database into a temporary directory, verifies them, and sends a Telegram status report.

## Continuous channel watch

Channels without an XMLTV guide can be watched continuously on a dedicated stream source (`watch.py`):

- **Source reservation**: `iptv_sources.watch_only = 1` keeps a dedicated source out of scheduled EPG recordings (`epg.connections`, `recorder.Recorder`) and routine channel syncing.
- **Rolling capture**: `Watcher` runs `recorder.Capture` per enabled `stream_watches` row into 60 s `.ts` segments under `scratch/watch/<id>/segments/`, pruning old segments beyond `keep_hours` (default 12 h) while keeping any active airing intact.
- **Visual detection**: up to 6 diverse frames from the latest completed segments are tiled into a compact 3×2 JPEG contact sheet and classified by Gemini Vision (`MEDIA_RESOLUTION_MEDIUM`; `GEMINI_API_KEY`, `GEMINI_MODEL`, default `gemini-3.1-flash-lite`) or OpenAI's Responses API (`openai_auth.py` via **Sign in with ChatGPT** OAuth PKCE or `OPENAI_API_KEY`) into structured JSON, then resolved via `matcher.py` and `wanted.py`. Wanted, uncertain, bouncing, or switch-challenging movie probes are blindly re-verified with a stronger secondary fallback chain (`GEMINI_VERIFY_MODEL`, or ChatGPT in `verifier` mode), combining opening title-card segments when available.
- **Adaptive probing, hysteresis & export**: probes run at the base interval (default 5 min) while scanning or confirming, cruise at 20 min inside a confirmed wanted film (tightening back to 5 min after 75 min) or 25 min inside an unwanted/mid-stream film, and drop to 3 min when confirming a possible switch. Commercial breaks up to 15 min and single-probe misreads do not split a film. On a confirmed transition, boundary segments are refined in parallel with `blackdetect`; wanted films running at least 45 min (not joined mid-stream) are joined with ±3 min padding and queued for ingest. A film with no TMDB match can't go through the wanted rule, so the year the model saw decides: from `YEAR_CUTOFF` on it is skipped, older or undated it is kept.
- **Continuity check**: an `unknown` probe while a film is open is not counted as a miss straight away. `check_continuity` builds a sheet from the film's latest identifying probe segments, stacks it above the current sheet (white bar between), and asks the primary detector only "same programme?" (`same_programme`, `CONTINUITY_PROMPT`; pictures are compared, not titles, so a wrong title is not reinforced). A high/medium yes sets `ProbeResult.continues`: the probe is linked to the airing and extends `last_seen_at`, but does not raise `probes` or confidence. Not asked past `CONTINUITY_MAX_RUN_S` (150 min from the film's start) or for detectors without `same_programme`, so a sequel with the same characters can't merge into the film. Without it, obscure 2D films with no title card in view were closed as a 15-min ad break and skipped as too short.
- **Live view**: each channel has a **Watch live** player. `watch.live_playlist` turns the newest finished segments (window of 5; the one still being written is left out, and buffers older than 5 min return 404) into a sliding HLS playlist at `/watch/<id>/live.m3u8` (`GET`/`HEAD`), with segments served from `/watch/<id>/live/<start>.ts`. It plays straight from the capture's buffer, so it opens no second stream connection; it runs ~2 min behind live. Discontinuities (`#EXT-X-DISCONTINUITY`) are detected from MPEG-TS PTS continuity (`recorder.segment_bounds`, cached per file), catching fast capture restarts without false discontinuities from stream bursts or wall-clock jitter. Safari plays HLS natively; other browsers load hls.js on demand with automatic error recovery.
- **Saving waits**: a film that seems over keeps status `watching` with `ended_at` set (`watch.is_ending`) and is exported 45 min later (`EXPORT_AFTER_S`), by a worker of its own. Until then a probe that names the film again within 35 min of its end reopens it, so two misreadings don't save half a film. Its segments stay in the buffer, and because it waits in the catalog, a restart only delays it. A failed export is tried three times, 10 min apart. On a film with Save pressed, readings that name its series don't end it in its first 110 min.
- **Save**: on a film still on air, Save sets `keep_requested` and the whole film is exported once it ends (or once the watch is stopped), whatever the wanted rule says. On a film that is over it exports at once. Either way the film goes into `want_anyway`, so a repeat is recorded until we own a healthy copy. Cancel undoes both.
- **Export span**: the boundary between two programmes is a guess (the longest black gap between probes up to 25 min apart). An export therefore reaches back to when the previous programme was last seen and on to when the next one was first seen, up to 35 min each way. Trimming removes the extra.
- **Not identified**: a film can air without any probe naming it. After each probe `watch.flag_unknown` looks at the latest stretch between two identified programmes; if its unidentified probes span 20 min and the gap is 40 min or more, it goes into `watch_unknowns`, sends one Telegram message, and is listed on `/watch` with its frames until the buffer drops its start. Film readings that came to nothing (dropped, or skipped as too short) count as unidentified, unless the film isn't wanted. Save takes a TMDB link and exports the stretch like any other airing; Dismiss takes it off the list. A stretch with no end is listed after 3 h.
- **Films measured too short**: the measured run starts at the first probe that recognised the film, which can be half an hour in. A wanted, high-confidence film seen for at least 15 min is therefore judged by `possible_run_s`: the time between the neighbouring programmes, up to 50 min before it and 35 min after. A skipped film that turns up again within 35 min is reopened (`resume_airing`), so a misread in the middle does not split it into two short halves. A wanted or Save-pressed film less than 45 min in is only closed by two agreeing readings of the new title. A title read with medium confidence counts too once the continuity check matched its pictures three times, and a series named by a single probe right after an unidentified one is not taken as the programme before (Hercules and Xena was named 43 min in, after one "Mummies Alive!").
- **Contradicting titles**: two rules stop a guess from taking over a film whose credits were read (King Solomon's Mines, 1986, became "Five Weeks in a Balloon" after one medium reading). In the first 45 min a reading less sure than the open film's title never confirms a switch; only 15 min without a sign of the film ends it. And `check_continuity` also asks about a contradicting title when one reading is surer than the other. Only a high-confidence yes counts: then a weaker title is set aside (stored as an `unknown` probe linked to the film, with the title in its reasoning), and a guessed film that a sure reading contradicts within 45 min is renamed instead of split. Two sure readings are left to the hysteresis, because sequels look the same. Checked against 45 past title changes: medium yeses mixed up lookalikes. A "no" can be wrong too (two scenes of one film), and changes nothing. The model also says whether the picture is animated, and the matcher uses that between films of one name: the 1985 live-action King Solomon's Mines used to win over the 1986 cartoon by popularity, and was then skipped as "not animated".
- Managed via the `/watch` web page and `aircheck watch list|search|add|remove|probe`.

## Voice recognition

`voice.py` identifies recurring voice actors across dubbed films that lack cast credits and verifies unknown dub labels against archived casts, using only CPU ONNX inference and pure NumPy (no extra runtime dependencies):

- **Diarization & embeddings**: decodes 16 kHz mono audio, detects clean speech turns via Silero VAD (`silero_vad.onnx`), over-clusters turns with pure-NumPy average-linkage AHC, and pools up to 40 s of clean speech per cluster into raw L2-normalized embeddings from two WeSpeaker models (`CAM++_LM` 512-d and `resnet34_LM` 256-d) using exact Kaldi 80-bin Hamming fbank + per-utterance mean normalization (CMN). Representative clip timestamps are saved alongside embeddings in `voice_clusters`.
- **English songs**: songs a dub leaves in English form voices of their own and would match dub actors. Each voice's clips go through Whisper's language detection (`lang_sq`, `lang_en` on `voice_clusters`); a voice at `lang_en` >= 0.4 and `lang_sq` <= 0.03 is left out of enrollment and scoring. The `voice_language` job checks voices analyzed earlier, ten minutes at a time.
- **Weakly-supervised enrollment (no subtitles)**: enrolls actors purely from film-level archive casts (plus human-confirmed predictions) via multi-restart Diverse-Density (EM-DD) set-intersection mining on global-centered ensemble embeddings (`voice_actors`), computing impostor cohort statistics for symmetric AS-Norm and out-of-fold logistic QMF calibration (`app_state['voice_calibrator']`).
- **Open-set predictions & closed-set dub checks**: castless copies receive calibrated per-actor presence probabilities (`voice_predictions`); ultra-high-confidence matches (`prob >= 0.95`, `speech_s >= 15 s`) auto-populate `ref_titles(source='voice')` with `role=None` and rewrite `.nfo`, while borderline matches go to the `/voice` review page with side-by-side HTML5 `<audio>` players (film cluster clips vs. candidate actor reference clip). Unknown-label copies with archived dubs are verified in closed-set mode (`voice_dub_checks`) for 1-click studio relabeling.
- **Review**: `/voice` shows one voice or dub check at a time, with a paged list beside it (`view=list`).
- **Jobs & CLI**: `voice_analyze`, `voice_enroll` (daily repeat once models exist), and `voice_backfill`, plus `aircheck voice status|models|analyze|enroll`.

## Clip Studio & ChatGPT Scene Assistant

Generates shareable short clips (9:16, 4:5, 1:1, 16:9; 1–120 s) for social media from healthy, trimmed movie copies (`clips.py`, `clips_chat.py`, `clips_web.py`):

- **Storage and lifecycle**: saved clip exports (`r{rev}.mp4`, `r{rev}.jpg`, `r{rev}.srt`) live under `appdata/aircheck/clips/<clip_id>/` and are never auto-deleted by cleanup. Temporary staging (Whisper 16 kHz WAV, ASS overlay + copied TTF font dir, contact sheets) runs under `scratch/clips/job-<id>-<token>/`; abandoned staging directories older than 24 h are swept by the periodic `cleanup` job while skipping active jobs. Optimistic concurrency (`expected_revision`) protects edits; previous successful renders stay playable/downloadable until a replacement revision commits, and remain playable even if the original movie file changes or is removed.
- **Encoding and captions**: FFmpeg renders H.264 High@4.0 `yuv420p` (`-crf 20`, 30 fps, `open-gop=0`, `+faststart`) + AAC-LC 48 kHz stereo (`loudnorm=I=-14:TP=-1.5:LRA=11`), normalizing non-square SAR, deinterlacing interlaced sources (`bwdif`), and converting full-range color (`pc`/`jpeg`) to TV range. Optional title overlays and Whisper-transcribed captions (`faster-whisper`) are burned via a single UTF-8 `.ass` script with safe margins and `fontsdir=fonts` (`fonts-dejavu-core` in Docker).
- **Dedicated worker & quiet hours**: a 4th `jobs.Worker` (`aircheck-clip`) claims only `clip_render`, `clip_transcribe`, and `clip_inspect`, leaving `aircheck-worker` and the publish workers unaffected. All clip jobs respect quiet hours via `window.held` and mid-encode `stop_if_quiet()` deferral.
- **ChatGPT Scene Assistant & AI data boundary**: reuses `openai_auth.OpenAIAuthStore` (`Sign in with ChatGPT` OAuth PKCE) or an explicit `OPENAI_API_KEY` (never silently failing over from OAuth to a billable API key). Prompts, local movie metadata, and only the sampled scene contact sheets or short dialogue windows explicitly inspected during a turn are sent to OpenAI's Responses API; full movie files, OAuth tokens, reasoning items, and base64 images are never persisted to SQLite. Manual editing, rendering, downloads, Web Share, and Telegram `sendVideo` remain 100% usable when ChatGPT is disconnected.
