import sqlite3
from datetime import time
from pathlib import Path

import pytest

from aircheck import db
from aircheck.config import Settings

_REAL_MIGRATE = db.migrate
_SKIP_DB_TEMPLATE_FILES = {"test_db.py", "test_app.py"}


@pytest.fixture(scope="session")
def _migrated_db_template(tmp_path_factory: pytest.TempPathFactory):
    """Pre-migrated SQLite schema snapshot, built once per worker via the real migrations."""
    tpl_path = tmp_path_factory.mktemp("db_template") / "template.db"
    disk = db.connect(tpl_path)
    latest = _REAL_MIGRATE(disk)
    disk.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    mem = sqlite3.connect(":memory:", check_same_thread=False)
    disk.backup(mem)
    disk.close()
    try:
        yield mem, latest
    finally:
        mem.close()


@pytest.fixture(autouse=True)
def _fast_db_migrate(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    _migrated_db_template: tuple[sqlite3.Connection, int],
) -> None:
    """Copy the pre-migrated schema into empty test DBs instead of replaying all migrations."""
    if request.path.name in _SKIP_DB_TEMPLATE_FILES or "migration" in request.node.name:
        return

    tpl_conn, latest = _migrated_db_template

    def fast_migrate(conn: sqlite3.Connection) -> int:
        if (
            not conn.in_transaction
            and conn.execute("PRAGMA user_version").fetchone()[0] == 0
            and conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 0
        ):
            tpl_conn.backup(conn)
            return latest
        return _REAL_MIGRATE(conn)

    monkeypatch.setattr(db, "migrate", fast_migrate)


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
