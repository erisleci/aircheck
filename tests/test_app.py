import pytest
from fastapi.testclient import TestClient

from aircheck import db, storage
from aircheck.app import create_app


def test_health_ok_and_layout_created(settings):
    with TestClient(create_app(settings)) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["checks"]["db"]["schema"] == len(db._migrations())
    for name in storage.MEDIA_DIRS:
        assert (settings.media_root / name).is_dir()
    for name in storage.SCRATCH_DIRS:
        assert (settings.scratch_root / name).is_dir()
    assert settings.db_path.is_file()


def test_missing_marker_degrades_and_blocks_writes(settings):
    for p in settings.marker_paths:
        p.unlink()
    with TestClient(create_app(settings)) as client:
        r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["media"]["ok"] is False
    # No library folders get created over a missing mount.
    assert not (settings.media_root / "movies").exists()
    with pytest.raises(storage.MediaUnavailable):
        storage.require_media(settings)


def test_clips_router_mounted(settings):
    with TestClient(create_app(settings)) as client:
        r = client.get("/clips")
    assert r.status_code == 200
    assert "Clip Studio" in r.text
