"""The show tracker: every series the TV guide lists, and a Telegram note for each new
animated show that first aired before YEAR_CUTOFF (docs/DESIGN.md, "Show tracker").
An old series TMDB can't identify is announced too, as one to check.

Series aren't recorded yet. Whether a title is a series or a film is decided once per
title in kinds.py (TMDB's TV and movie search); its first air year and genre come from
the TMDB TV show found there, since the guide's year is often an episode's.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from . import kinds
from .channels import BY_KEY
from .config import Settings
from .epg import FILLER, FILM_MIN_S
from .normalize import normalize

log = logging.getLogger(__name__)

clean = kinds.clean


@dataclass
class Seen:
    key: str
    title: str
    original: str
    year: int | None
    animated: bool
    channel: str
    next_start: int


def seen_in_guide(conn: sqlite3.Connection, now: int) -> dict[str, Seen]:
    """Every series the guide has listed, one per key, with its next airing (or its
    last one, if it isn't on again). Films (kinds.py) and filler are left out."""
    rows = conn.execute(
        "SELECT channel, start, end, title, original_title, year, kind, raw, show_key"
        " FROM epg_programmes WHERE kind != 'movie' ORDER BY start"
    ).fetchall()
    out: dict[str, Seen] = {}
    for r in rows:
        if r["kind"] != "episode" and (
            FILLER.match((r["title"] or "").strip()) or r["end"] - r["start"] >= FILM_MIN_S
        ):
            continue
        key = r["show_key"] or kinds.key(r["title"], r["original_title"])
        if not key:
            continue
        if key in out:
            if out[key].next_start < now <= r["start"]:
                out[key].next_start, out[key].channel = r["start"], r["channel"]
            continue
        raw = json.loads(r["raw"] or "{}")
        out[key] = Seen(
            key=key,
            title=clean(r["title"]),
            original=clean(r["original_title"] or r["title"]),
            year=r["year"],
            animated="animacion" in (raw.get("genres") or []),
            channel=r["channel"],
            next_start=r["start"],
        )
    return out


def wanted(row: sqlite3.Row | dict, cutoff: int) -> bool:
    return bool(row["animated"]) and row["year"] is not None and row["year"] < cutoff


def unsure(row: sqlite3.Row | dict, cutoff: int) -> bool:
    """An old series TMDB couldn't identify, which the guide doesn't call animated. The
    guide often leaves the genre out ("Jin Jin", 1992), so it may still be a cartoon."""
    return (
        bool(row["resolved"])
        and row["tmdb_id"] is None
        and row["title_id"] is None
        and not row["animated"]
        and row["year"] is not None
        and row["year"] < cutoff
    )


def track(
    conn: sqlite3.Connection,
    settings: Settings,
    tmdb=None,
    now: int | None = None,
    send: Callable[[str], bool] | None = None,
) -> list[sqlite3.Row]:
    """Record the guide's series, and send one Telegram message for the wanted ones not
    announced yet and the old ones TMDB can't identify (plus a correction for any
    announced one now known to be a film). Without TMDB, the guide's year and genre
    decide. Returns the rows announced."""
    now = int(now or time.time())
    if send is None:
        from . import telegram

        def send(text: str) -> bool:
            return telegram.send(settings, text)

    use_tmdb = tmdb is not None and hasattr(tmdb, "search_tv")
    first_run = conn.execute("SELECT count(*) FROM shows").fetchone()[0] == 0
    seen = seen_in_guide(conn, now)
    with conn:
        for s in seen.values():
            conn.execute(
                """INSERT INTO shows (key, title, original_title, epg_year, epg_animated,
                                      year, animated, channel, first_seen, last_seen)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (key) DO UPDATE SET last_seen = excluded.last_seen""",
                (
                    s.key, s.title, s.original, s.year, int(s.animated), s.year,
                    int(s.animated), s.channel, now, now,
                ),
            )  # fmt: skip
        # Take TMDB's show from the film-or-series decision.
        conn.execute(
            """UPDATE shows SET resolved = 1,
                   tmdb_id = k.tv_id, tmdb_name = k.tv_name,
                   year = coalesce(k.tv_year, shows.epg_year),
                   animated = CASE WHEN k.tv_id IS NULL THEN shows.epg_animated
                                   ELSE coalesce(k.tv_animated, shows.epg_animated) END
               FROM programme_kinds k
               WHERE k.key = shows.key AND k.kind = 'series' AND shows.resolved = 0"""
        )
    from . import series

    series.link_shows(conn)
    films = conn.execute(
        "SELECT s.* FROM shows s JOIN programme_kinds k ON k.key = s.key WHERE k.kind = 'movie'"
    ).fetchall()
    with conn:
        conn.executemany("DELETE FROM shows WHERE id = ?", [(r["id"],) for r in films])
    oops = [r for r in films if r["notified_at"]]
    if oops:
        names = ", ".join(r["title"] for r in oops)
        text = (
            f"Correction: {names} {'is a film' if len(oops) == 1 else 'are films'},"
            " not a show. The app now treats it as a film."
        )
        try:
            send(text)
        except Exception as e:  # noqa: BLE001
            log.warning("shows: Telegram correction failed: %s", e)

    pending = [
        r
        for r in conn.execute(
            "SELECT * FROM shows WHERE notified_at IS NULL ORDER BY year, title"
        ).fetchall()
        if wanted(r, settings.year_cutoff) and (r["resolved"] or not use_tmdb)
    ]
    # Only while it is still to come: there's nothing to do about one that has aired.
    if use_tmdb:
        pending += [
            r
            for r in conn.execute(
                "SELECT * FROM shows WHERE notified_at IS NULL ORDER BY year, title"
            ).fetchall()
            if unsure(r, settings.year_cutoff)
            and r["key"] in seen
            and seen[r["key"]].next_start >= now
        ]
    # A show the guide lists under two titles is announced once.
    fresh, dupes, ids = [], [], set()
    for r in pending:
        tid = r["tmdb_id"]
        if tid is not None and (
            tid in ids
            or conn.execute(
                "SELECT 1 FROM shows WHERE tmdb_id = ? AND notified_at IS NOT NULL", (tid,)
            ).fetchone()
        ):
            dupes.append(r)
            continue
        ids.add(tid)
        fresh.append(r)
    with conn:
        conn.executemany(
            "UPDATE shows SET notified_at = ? WHERE id = ?", [(now, r["id"]) for r in dupes]
        )
    if not fresh:
        return []
    text = message(fresh, seen, settings, first_run, now)
    try:
        sent = send(text)
    except Exception as e:  # noqa: BLE001
        log.warning("shows: Telegram message failed: %s", e)
        return []
    if not sent:
        log.info("shows: %d wanted shows waiting for Telegram to be set up", len(fresh))
        return []
    with conn:
        conn.executemany(
            "UPDATE shows SET notified_at = ? WHERE id = ?", [(now, r["id"]) for r in fresh]
        )
    return fresh


def message(
    rows: list, seen: dict[str, Seen], settings: Settings, first_run: bool, now: int
) -> str:
    tz = ZoneInfo(settings.tz)
    known = [r for r in rows if not unsure(r, settings.year_cutoff)]
    maybe = [r for r in rows if unsure(r, settings.year_cutoff)]
    head = (
        f"Shows before {settings.year_cutoff} already in the TV guide ({len(known)}):"
        if first_run
        else f"New show{'s' if len(known) > 1 else ''} before {settings.year_cutoff}"
        " in the TV guide:"
    )

    def line(r) -> str:
        orig = r["tmdb_name"] or r["original_title"]
        name = r["title"] if normalize(orig) == normalize(r["title"]) else f"{r['title']} ({orig})"
        s = seen.get(r["key"])
        ch = BY_KEY[s.channel].name if s and s.channel in BY_KEY else r["channel"]
        when = "?"
        if s:
            day = datetime.fromtimestamp(s.next_start, tz).strftime("%a %d %b %H:%M")
            when = f"next {day}" if s.next_start >= now else f"last aired {day}"
        src = "" if r["tmdb_id"] else ", not on TMDB"
        return f"• {name}, {r['year']}{src}. {ch}, {when}"

    lines = []
    if known:
        lines += [head, *map(line, known)]
        lines.append(
            "To record one: Follow on the Shows page, or `aircheck shows follow --title ...`"
        )
    if maybe:
        if lines:
            lines.append("")
        lines.append("Old series I couldn't identify. Is one of these a cartoon you want?")
        lines += map(line, maybe)
        url = f"{settings.public_url.rstrip('/')}/shows?all=1"
        lines.append(f"To record one: find it on TMDB, then Follow it with that link on {url}")
    return "\n".join(lines)
