"""Airing history: when each film and show that fits the archive's criteria (animated,
before YEAR_CUTOFF) was on our channels (docs/DESIGN.md, "Airing history").

Nothing extra is stored. The guide's past programmes are never deleted once they have
aired (epg.store() only drops vanished slots in the span it just read, which starts 6
hours back), so `epg_programmes` is the history, from the first guide read on.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field

from .shows import wanted as show_wanted


@dataclass
class Aired:
    kind: str  # film or show
    name: str  # as the guide has it (Albanian)
    en: str | None  # TMDB's name
    year: int | None
    tmdb_id: int | None
    link: str | None  # our page for it
    count: int = 0  # airings that have started
    first: int | None = None
    last: int | None = None
    last_channel: str | None = None
    next: int | None = None
    next_channel: str | None = None
    channels: list[str] = field(default_factory=list)
    state: str = ""  # owned, following, recorded, ...

    def see(self, start: int, channel: str, now: int) -> None:
        if channel not in self.channels:
            self.channels.append(channel)
        if start <= now:
            self.count += 1
            self.first = start if self.first is None else min(self.first, start)
            if self.last is None or start > self.last:
                self.last, self.last_channel = start, channel
        elif self.next is None or start < self.next:
            self.next, self.next_channel = start, channel


def since(conn: sqlite3.Connection) -> int | None:
    """When the history starts: the first programme the guide gave."""
    return conn.execute("SELECT min(start) FROM epg_programmes").fetchone()[0]


def history(conn: sqlite3.Connection, cutoff: int, now: int | None = None) -> list[Aired]:
    """Every film and show that fits the criteria and has been in the guide, most
    recently aired first (never-aired ones, only coming up, last)."""
    now = int(now or time.time())
    out: dict[tuple, Aired] = {}

    films = conn.execute(
        """SELECT p.start, p.channel, p.title, p.year AS p_year, p.raw, p.show_key,
                  t.id AS title_id, t.year, t.animated, t.title_en, t.tmdb_id,
                  EXISTS (SELECT 1 FROM copies c WHERE c.title_id = t.id
                          AND c.health != 'bad') AS owned
           FROM epg_programmes p LEFT JOIN epg_matches m ON m.programme_id = p.id
           LEFT JOIN titles t ON t.id = m.title_id
           WHERE p.kind = 'movie'"""
    ).fetchall()
    for r in films:
        guide_animated = "animacion" in (json.loads(r["raw"] or "{}").get("genres") or [])
        year = r["year"] or r["p_year"]
        if not ((r["animated"] or guide_animated) and year and year < cutoff):
            continue
        k = ("film", r["title_id"] or r["show_key"])
        a = out.get(k)
        if a is None:
            a = out[k] = Aired(
                "film", r["title"], r["title_en"], year, r["tmdb_id"], None,
                state="owned" if r["owned"] else ("" if r["title_id"] else "no TMDB match"),
            )  # fmt: skip
        a.see(r["start"], r["channel"], now)

    eps = conn.execute(
        """SELECT p.start, p.channel, s.key, s.title, s.tmdb_name, s.year, s.animated,
                  s.tmdb_id, s.title_id, f.title_id AS followed
           FROM epg_programmes p JOIN shows s ON s.key = p.show_key
           LEFT JOIN series_follow f ON f.title_id = s.title_id
           WHERE p.kind = 'episode'"""
    ).fetchall()
    for r in eps:
        if not show_wanted(r, cutoff):
            continue
        # Two guide names for one TMDB show are one show.
        k = ("show", r["tmdb_id"] or r["key"])
        a = out.get(k)
        if a is None:
            a = out[k] = Aired(
                "show", r["title"], r["tmdb_name"], r["year"], r["tmdb_id"],
                f"/shows/{r['title_id']}" if r["title_id"] else None,
            )  # fmt: skip
        if r["followed"]:
            a.state = "following"
        a.see(r["start"], r["channel"], now)

    return sorted(out.values(), key=lambda a: (a.last is None, -(a.last or 0), a.next or 0))
