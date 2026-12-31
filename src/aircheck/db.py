"""SQLite catalog: connections and migrations."""

from __future__ import annotations

import re
import sqlite3
from importlib import resources
from pathlib import Path

from .config import IptvSource
from .normalize import fold

_MIGRATION_NAME = re.compile(r"^(\d+)_.+\.sql$")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.create_function("fold", 1, fold, deterministic=True)  # title searches
    return conn


def _migrations() -> list[tuple[int, str]]:
    found = []
    for entry in resources.files("aircheck.migrations").iterdir():
        m = _MIGRATION_NAME.match(entry.name)
        if m:
            found.append((int(m.group(1)), entry.read_text(encoding="utf-8")))
    found.sort()
    versions = [v for v, _ in found]
    if versions != list(range(1, len(versions) + 1)):
        raise RuntimeError(f"migrations must be numbered 1..n without gaps, got {versions}")
    return found


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations. Returns the schema version afterwards."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for version, sql in _migrations():
        if version <= current:
            continue
        conn.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;")
        current = version
    return current


def sync_iptv_sources(conn: sqlite3.Connection, sources: list[IptvSource]) -> None:
    """Import IPTV_<n>_* blocks from .env into iptv_sources, once each: a provider whose
    name is already there is left alone, since it's edited on the Sources page."""
    with conn:
        for s in sources:
            conn.execute(
                """INSERT OR IGNORE INTO iptv_sources
                       (name, m3u_url, max_connections, priority, enabled, created_at)
                   VALUES (?, ?, ?, ?, 1, unixepoch())""",
                (s.name, s.m3u_url, s.max_connections, s.priority),
            )
