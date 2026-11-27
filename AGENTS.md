# Agent Instructions

## Project Overview

Aircheck is a self-healing personal broadcast archival pipeline built with Python 3.12+, FastAPI, SQLite (WAL), FFmpeg, Chromaprint, and faster-whisper.

## Development & Verification

```bash
uv sync
uv run pytest
uv run ruff check src tests
```

## Design & Scope Boundaries

- Keep the repository strictly standards-based: local inbox files, standard XMLTV EPG feeds (`XMLTV_URL`), and standard M3U / MPEG-TS playlists.
- Do not add site-specific media scrapers, player reverse-engineering, DRM/encryption circumvention, or provider-specific panels/credentials to this repository.
- External catalog/fetch integrations belong behind the `aircheck.sources` plugin interface (`discover()` / `fetch()`), outside core.
- Keep `docs/ARCHITECTURE.md` and `README.md` updated when core subsystems or storage invariants change.
