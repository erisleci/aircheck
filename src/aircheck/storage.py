"""Disk checks. Nothing writes to the library unless every marker file is present."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Settings

MEDIA_DIRS = ("movies", "shows", "unsorted", "trash")
SCRATCH_DIRS = ("downloads", "recordings", "captures", "watch", "tests", "inbox")


class MediaUnavailable(RuntimeError):
    """A media marker file is missing: the disk may be unmounted."""


@dataclass(frozen=True)
class DiskStatus:
    path: Path
    free_gb: float
    low: bool


def missing_markers(settings: Settings) -> list[Path]:
    return [p for p in settings.marker_paths if not p.is_file()]


def require_media(settings: Settings) -> None:
    """Call before every write to the library."""
    missing = missing_markers(settings)
    if missing:
        raise MediaUnavailable(f"media marker missing: {', '.join(map(str, missing))}")


def disk_status(path: Path, min_free_gb: int) -> DiskStatus:
    free_gb = shutil.disk_usage(path).free / 1e9
    return DiskStatus(path=path, free_gb=round(free_gb, 1), low=free_gb < min_free_gb)


def ensure_layout(settings: Settings) -> None:
    """Create the folder layout. Library folders only when the markers are present,
    so an unmounted disk never gets an empty tree written over its mount point."""
    for name in SCRATCH_DIRS:
        (settings.scratch_root / name).mkdir(parents=True, exist_ok=True)
    (settings.appdata_root / "aircheck").mkdir(parents=True, exist_ok=True)
    if not missing_markers(settings):
        for name in MEDIA_DIRS:
            (settings.media_root / name).mkdir(parents=True, exist_ok=True)
