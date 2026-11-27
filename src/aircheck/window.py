"""The night download window, a one-night extension of it, and a pause switch.

The window's hours come from settings (DOWNLOAD_WINDOW_START/END). An extension
("tonight until 09:00") is kept in app_state as a Unix time, so it reaches the
running app without a restart, and it lapses by itself: the next night is back to
the usual hours.

Pausing (the Downloads page's button) holds every download, inside the window or
queued "now", until resumed; it also stops the one running at its next progress
report, keeping its .part for the resume.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import Settings

UNTIL_KEY = "download_window_until"
PAUSED_KEY = "downloads_paused"


def extended_until(conn: sqlite3.Connection) -> int | None:
    try:
        row = conn.execute("SELECT value FROM app_state WHERE key = ?", (UNTIL_KEY,)).fetchone()
    except sqlite3.OperationalError:  # before migration 007
        return None
    return int(row[0]) if row and row[0] else None


def extension_night(settings: Settings, until: int | None) -> tuple[datetime, datetime] | None:
    """(opens, closes) of the night an extension belongs to: it opens at the usual
    hour on the day the extension ends."""
    if until is None:
        return None
    tz = ZoneInfo(settings.tz)
    closes = datetime.fromtimestamp(until, tz)
    opens = closes.replace(hour=settings.download_window_start, minute=0, second=0, microsecond=0)
    return opens, closes


def extend(
    conn: sqlite3.Connection, settings: Settings, hour: int, now: datetime | None = None
) -> datetime:
    """Keep tonight's window open until hour:00. 'Tonight' is the night that is open,
    or the next one: today's hour:00 if that's still ahead, else tomorrow's."""
    if not settings.download_window_end < hour <= 23:
        raise ValueError(
            f"pick an hour after the usual close ({settings.download_window_end}:00) and"
            " before midnight"
        )
    tz = ZoneInfo(settings.tz)
    now = now.astimezone(tz) if now else datetime.now(tz)
    until = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    if until <= now:
        until += timedelta(days=1)
    with conn:
        conn.execute(
            """INSERT INTO app_state (key, value) VALUES (?, ?)
               ON CONFLICT (key) DO UPDATE SET value = excluded.value,
                   updated_at = unixepoch()""",
            (UNTIL_KEY, str(int(until.timestamp()))),
        )
    return until


def clear(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute("DELETE FROM app_state WHERE key = ?", (UNTIL_KEY,))


def paused(conn: sqlite3.Connection) -> bool:
    try:
        row = conn.execute("SELECT value FROM app_state WHERE key = ?", (PAUSED_KEY,)).fetchone()
    except sqlite3.OperationalError:  # before migration 007
        return False
    return bool(row and row[0] == "1")


def pause(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute(
            """INSERT INTO app_state (key, value) VALUES (?, '1')
               ON CONFLICT (key) DO UPDATE SET value = '1', updated_at = unixepoch()""",
            (PAUSED_KEY,),
        )


def resume(conn: sqlite3.Connection) -> None:
    """Clear the pause and make the downloads it held ready to run again (each one
    still waits for the window unless it was queued "now")."""
    with conn:
        conn.execute("DELETE FROM app_state WHERE key = ?", (PAUSED_KEY,))
        conn.execute(
            """UPDATE jobs SET run_after = unixepoch(), updated_at = unixepoch()
               WHERE type = 'fetch' AND status = 'queued' AND run_after > unixepoch()"""
        )
