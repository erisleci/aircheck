"""Watches /srv/scratch/inbox and queues an ingest job for each finished file.

A file counts as finished once its size and mtime haven't changed for
`inbox_settle_s` seconds, so a copy in progress is never ingested half-done.
Sidecars (`*.aircheck.json`) and partial downloads are ignored.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

from . import jobs
from .config import Settings
from .media import VIDEO_EXTENSIONS

log = logging.getLogger(__name__)


def candidates(inbox: Path) -> list[Path]:
    if not inbox.is_dir():
        return []
    return sorted(
        p
        for p in inbox.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".")
    )


class InboxScanner:
    def __init__(self, settings: Settings):
        self.s = settings
        self._seen: dict[Path, tuple[int, float, float]] = {}  # size, mtime, first seen stable

    def scan(self, conn: sqlite3.Connection, now: float | None = None) -> list[Path]:
        now = time.time() if now is None else now
        queued = []
        present = set()
        for p in candidates(self.s.inbox_dir):
            present.add(p)
            st = p.stat()
            key = (st.st_size, st.st_mtime)
            prev = self._seen.get(p)
            if prev is None or prev[:2] != key:
                self._seen[p] = (*key, now)
                continue
            if now - max(prev[2], st.st_mtime) < self.s.inbox_settle_s:
                continue
            if jobs.pending(conn, "ingest", "path", str(p)):
                continue
            # A job that already failed for good on this exact file: don't loop.
            # Touch or replace the file to try again.
            if conn.execute(
                """SELECT 1 FROM jobs WHERE type = 'ingest' AND status = 'failed'
                   AND json_extract(payload, '$.path') = ? AND created_at >= ? LIMIT 1""",
                (str(p), int(st.st_mtime)),
            ).fetchone():
                continue
            jobs.enqueue(conn, "ingest", {"path": str(p)})
            log.info("inbox: queued %s", p.name)
            queued.append(p)
        for gone in set(self._seen) - present:
            del self._seen[gone]
        return queued


class InboxWatcher(threading.Thread):
    def __init__(self, settings: Settings, connect):
        super().__init__(name="aircheck-inbox", daemon=True)
        self.s = settings
        self._connect = connect
        self.stop_event = threading.Event()

    def run(self) -> None:
        conn = self._connect()
        scanner = InboxScanner(self.s)
        while not self.stop_event.is_set():
            try:
                scanner.scan(conn)
            except Exception:  # noqa: BLE001
                log.exception("inbox scan failed")
            self.stop_event.wait(self.s.inbox_poll_s)
        conn.close()
