from datetime import time
from pathlib import Path

import pytest

from aircheck.config import Settings


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    # Run from an empty dir so a developer's real .env is never read.
    monkeypatch.chdir(tmp_path)
    for key in list(__import__("os").environ):
        if key.startswith(("IPTV_", "STREAM_")):
            monkeypatch.delenv(key)
    media = tmp_path / "media"
    media.mkdir()
    (media / ".aircheck-media").touch()
    return Settings(
        media_root=media,
        scratch_root=tmp_path / "scratch",
        appdata_root=tmp_path / "appdata",
        media_markers=str(media / ".aircheck-media"),
        min_free_gb=0,
        workers_enabled=False,
        quiet_start=time(0),  # none, or tests would fail at night
        quiet_end=time(0),
    )
