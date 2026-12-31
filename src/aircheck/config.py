"""Settings, read from the environment and the repo's .env file."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import time
from functools import cached_property
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class StreamSource:
    name: str
    m3u_url: str
    max_connections: int = 1
    priority: int = 1


# Compatibility alias
IptvSource = StreamSource


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    tmdb_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_verify_model: str = (
        "gemini-3.6-flash,gemini-3.5-flash,gemini-3-flash-preview,gemini-flash-latest"
    )
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-mini"

    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None

    jellyfin_url: str = "http://localhost:8096"
    jellyfin_api_key: SecretStr | None = None

    # Standard XMLTV EPG feed (http(s) URL or local .xml / .xml.gz file path).
    xmltv_url: str | None = None

    media_root: Path = Path("/srv/media")
    scratch_root: Path = Path("/srv/scratch")
    appdata_root: Path = Path("/srv/appdata")
    # Comma-separated. Every one must exist before the app writes to the library.
    media_markers: str = "/srv/media/.aircheck-media"
    min_free_gb: int = 100

    backup_enabled: bool = False
    restic_repository: str | None = None
    restic_password: SecretStr | None = None

    year_cutoff: int = 2013
    tz: str = "Europe/Tirane"

    # Scheduled fetches run only in this window (local time, hours), unless queued with --now.
    download_window_start: int = 1
    download_window_end: int = 7

    # Recorder: start this early and stop this late (seconds), and schedule wanted films
    # from the guide by itself (RECORD_WANTED=false: only what you pick on the Guide page).
    record_pad_before_s: int = 300
    record_pad_after_s: int = 1200
    record_wanted: bool = True
    # Take a 20 s test clip of the channel this long before each recording (0: only by
    # hand), and delete test clips older than RECORD_TEST_KEEP_H (checked twice a day).
    record_test_before_s: int = 1800
    record_test_keep_h: int = 12
    epg_refresh_h: int = 6
    # Series you follow: unnumbered airings recorded per show per day (unset: every one
    # the tuner is free for; a show can set its own), and a shorter padding than films.
    # Repeats found by their audio are deleted from trash/repeats/ after SERIES_REPEAT_KEEP_D days.
    series_max_per_day: int | None = None
    series_repeat_keep_d: int = 3
    series_pad_before_s: int = 120
    series_pad_after_s: int = 300
    # Trim recordings automatically once a channel or show has a few manual trims
    # to learn its idents from (docs/ARCHITECTURE.md, "Auto-trim").
    autotrim: bool = True
    # Diarize and identify voice actors on healthy movie copies once models are present.
    voice_enabled: bool = True

    # Quiet hours (local time, HH:MM): recordings go on, but jobs that work the CPU or the
    # disks wait until they end (window.py). Off while start and end are the
    # same, as they are here.
    quiet_start: time = time(0)
    quiet_end: time = time(0)

    whisper_model: str = "small"
    inbox_poll_s: int = 15
    # Seconds a file in the inbox must stay unchanged before it is ingested.
    inbox_settle_s: int = 30
    # Off in tests; on in the real app.
    workers_enabled: bool = True

    http_host: str = "0.0.0.0"
    http_port: int = 8080
    # How Jellyfin reaches this app, for cast photos in .nfo files.
    public_url: str = "http://localhost:8080"

    # Local directory holding optional reference catalog snapshots and images.
    archive_root: Path = Path("/srv/media/archive")

    # Static catalog & object-storage publishing (S3-compatible R2).
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: SecretStr | None = None
    r2_bucket: str = "aircheck-media"
    publish_site_url: str = "https://example.com"
    publish_stream_url: str = "https://stream.example.com"
    publish_work_dir: Path | None = None
    publish_out_dir: Path | None = None
    # Encoding and uploading run only in this window (local time, hours), unless queued "now".
    publish_window_start: int = 3
    publish_window_end: int = 10

    # Clip Studio: optional explicit font file and TMDB ratings snapshot.
    clip_font_path: Path | None = None
    clip_ratings_path: Path | None = None

    @property
    def marker_paths(self) -> list[Path]:
        return [Path(p.strip()) for p in self.media_markers.split(",") if p.strip()]

    @property
    def db_path(self) -> Path:
        return self.appdata_root / "aircheck" / "catalog.db"

    @property
    def openai_auth_path(self) -> Path:
        return self.db_path.parent / "openai-auth.json"

    @property
    def models_dir(self) -> Path:
        return self.appdata_root / "aircheck" / "models"

    @property
    def inbox_dir(self) -> Path:
        return self.scratch_root / "inbox"

    @property
    def downloads_dir(self) -> Path:
        return self.scratch_root / "downloads"

    @property
    def recordings_dir(self) -> Path:
        return self.scratch_root / "recordings"

    @property
    def tests_dir(self) -> Path:
        return self.scratch_root / "tests"

    @property
    def frames_dir(self) -> Path:
        return self.scratch_root / "frames"  # Trim page thumbnails

    @property
    def captures_dir(self) -> Path:
        return self.scratch_root / "captures"

    @property
    def watch_dir(self) -> Path:
        return self.scratch_root / "watch"

    @property
    def voice_clips_dir(self) -> Path:
        return self.scratch_root / "voice-clips"

    @property
    def clips_dir(self) -> Path:
        return self.db_path.parent / "clips"

    @property
    def clips_scratch_dir(self) -> Path:
        return self.scratch_root / "clips"

    @property
    def publish_tmp_dir(self) -> Path:
        if self.publish_work_dir is not None:
            return self.publish_work_dir
        return self.appdata_root / "aircheck" / "publish-tmp"

    @cached_property
    def stream_sources(self) -> list[StreamSource]:
        env: dict[str, str | None] = {}
        env_file = self.model_config.get("env_file")
        if env_file and Path(env_file).is_file():
            env.update(dotenv_values(env_file))
        env.update(os.environ)
        return parse_stream_sources(env)

    @property
    def iptv_sources(self) -> list[StreamSource]:
        return self.stream_sources


_STREAM_URL = re.compile(r"^(?:STREAM|IPTV)_(\d+)_M3U_URL$")


def parse_stream_sources(env: Mapping[str, str | None]) -> list[StreamSource]:
    """Read STREAM_<n>_NAME / _M3U_URL / _MAX_CONNECTIONS / _PRIORITY blocks."""
    sources: list[StreamSource] = []
    for key, url in env.items():
        m = _STREAM_URL.match(key)
        if not m or not url or not url.strip():
            continue
        prefix = key.split("_", 1)[0]
        n = m.group(1)

        def get(field: str, default: str, prefix: str = prefix, n: str = n) -> str:
            value = env.get(f"{prefix}_{n}_{field}")
            return value.strip() if value and value.strip() else default

        sources.append(
            StreamSource(
                name=get("NAME", f"source{n}"),
                m3u_url=url.strip(),
                max_connections=int(get("MAX_CONNECTIONS", "1")),
                priority=int(get("PRIORITY", n)),
            )
        )
    sources.sort(key=lambda s: (s.priority, s.name))
    names = [s.name for s in sources]
    if len(names) != len(set(names)):
        raise ValueError(f"Stream source names must be unique, got {names}")
    return sources


parse_iptv_sources = parse_stream_sources
