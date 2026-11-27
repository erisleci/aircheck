import sqlite3

import pytest

from aircheck import db
from aircheck.config import IptvSource

TABLES = {
    "titles",
    "aliases",
    "copies",
    "want_other_dub",
    "site_items",
    "youtube_items",
    "epg_programmes",
    "epg_matches",
    "recordings",
    "iptv_sources",
    "channel_streams",
    "stream_skips",
    "trim_edges",
    "auto_trims",
    "copy_checks",
    "copy_backups",
    "jobs",
}


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    yield c
    c.close()


def test_migrate_creates_schema_and_is_idempotent(conn):
    latest = len(db._migrations())
    assert latest >= 2
    assert db.migrate(conn) == latest
    assert db.migrate(conn) == latest
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert TABLES <= names
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_episode_requires_parent(conn):
    db.migrate(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO titles (kind, title_en) VALUES ('episode', 'x')")


def test_tmdb_id_unique_per_kind(conn):
    db.migrate(conn)
    conn.execute("INSERT INTO titles (kind, tmdb_id) VALUES ('movie', 8587)")
    conn.execute("INSERT INTO titles (kind, tmdb_id) VALUES ('show', 8587)")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO titles (kind, tmdb_id) VALUES ('movie', 8587)")


def test_sync_iptv_sources_imports_once(conn):
    db.migrate(conn)
    db.sync_iptv_sources(conn, [IptvSource("a", "http://a"), IptvSource("b", "http://b")])
    with conn:
        conn.execute("UPDATE iptv_sources SET max_connections = 2 WHERE name = 'a'")
    # .env changed later, or lost a block: the catalog (the Sources page) wins.
    db.sync_iptv_sources(conn, [IptvSource("a", "http://a2", max_connections=3)])
    rows = {r["name"]: dict(r) for r in conn.execute("SELECT * FROM iptv_sources")}
    assert rows["a"]["m3u_url"] == "http://a" and rows["a"]["max_connections"] == 2
    assert rows["b"]["enabled"] == 1
