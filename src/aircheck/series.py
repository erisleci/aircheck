"""Series: the shows you follow, their episodes from TMDB, and which ones are owned
(docs/DESIGN.md, "Series").

A followed show is a `titles` row of kind 'show'; each TMDB episode is a row of kind
'episode' under it (parent_id, season, episode). A file holds one or more episodes
(`copy_episodes`). The TV guide links to a show through the tracker's `shows` rows,
whose `title_id` points at the show title.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from . import kinds
from .normalize import normalize

log = logging.getLogger(__name__)

SYNC_EVERY_S = 7 * 86400
# TMDB's stand-in names for an episode without one in that language.
_GENERIC = re.compile(r"^(?:episode|episodi|epizoda|ep\.?)\s*\d+$", re.I)
_NUMBERED = re.compile(r"^\s*s(\d+)\s*e(\d+)(?:\s*-\s*e?(\d+))?\s*-\s*", re.I)


class SeriesError(ValueError):
    pass


@dataclass
class EpisodeRef:
    season: int  # 0 in the guide means "season not given"
    episodes: list[int]


def numbered(title: str | None) -> EpisodeRef | None:
    """The guide's 'S2E7 - ' (or 'S1E3-E4 - ') prefix."""
    m = _NUMBERED.match(title or "")
    if not m:
        return None
    a = int(m.group(2))
    b = int(m.group(3)) if m.group(3) else a
    return EpisodeRef(int(m.group(1)), list(range(a, max(a, b) + 1)))


def parse_tv_ref(text: str | None) -> int | None:
    """A TMDB TV id from '1234', 'tv/1234-name' or a themoviedb.org/tv/... link."""
    m = re.match(
        r"^\s*(?:https?://)?(?:www\.)?(?:themoviedb\.org/)?(?:tv/)?(\d+)(?:-[\w%-]*)?/?(?:[?#].*)?\s*$",
        text or "",
        re.I,
    )
    return int(m.group(1)) if m else None


def daily_cap(max_per_day: int | None, settings) -> int | None:
    """Unnumbered airings recorded a day for a show: its own number, else the setting.
    None: every airing the line is free for (repeats are dropped by their audio)."""
    return max_per_day if max_per_day is not None else settings.series_max_per_day


def cap_text(cap: int | None) -> str:
    if cap is None:
        return "every airing"
    return "numbered airings only" if cap == 0 else f"up to {cap} a day"


# ---- the catalog ---------------------------------------------------------------------


def show_title(conn: sqlite3.Connection, tmdb, tv_id: int, guide_title: str | None = None) -> int:
    """The show's `titles` row, made from TMDB the first time."""
    row = conn.execute(
        "SELECT id FROM titles WHERE kind = 'show' AND tmdb_id = ?", (tv_id,)
    ).fetchone()
    if row:
        return row["id"]
    if tmdb is None:
        raise SeriesError("TMDB isn't set up (TMDB_API_KEY)")
    s = tmdb.tv_details(tv_id)
    animated = s.animated
    if not s.genre_ids:  # TMDB lists no genres: the guide's say
        g = conn.execute("SELECT max(epg_animated) FROM shows WHERE tmdb_id = ?", (tv_id,))
        animated = bool(g.fetchone()[0])
    with conn:
        sid = conn.execute(
            """INSERT INTO titles (kind, tmdb_id, title_en, title_sq, original_title, year,
                                   animated, poster_url)
               VALUES ('show', ?, ?, ?, ?, ?, ?, ?)""",
            (
                s.tmdb_id,
                s.name,
                s.name_sq or guide_title,
                s.original_name,
                s.year,
                int(animated),
                s.poster_url,
            ),
        ).lastrowid
        for t in {s.name, s.original_name, s.name_sq, guide_title}:
            if n := normalize(t):
                conn.execute(
                    "INSERT OR IGNORE INTO aliases (title_id, alias_norm, source)"
                    " VALUES (?, ?, 'tmdb')",
                    (sid, n),
                )
    return sid


def sync_episodes(conn: sqlite3.Connection, tmdb, show_id: int, now: int | None = None) -> int:
    """Read every season's episodes from TMDB into `titles`. Returns how many there are."""
    now = int(now or time.time())
    show = conn.execute("SELECT * FROM titles WHERE id = ?", (show_id,)).fetchone()
    if show is None or show["kind"] != "show" or show["tmdb_id"] is None:
        raise SeriesError("not a TMDB show")
    details = tmdb.tv_details(show["tmdb_id"])
    n = 0
    for season in details.seasons:
        eps = tmdb.tv_season(show["tmdb_id"], season)
        try:
            sq = {e.episode: e.name for e in tmdb.tv_season(show["tmdb_id"], season, "sq-AL")}
        except Exception as e:  # noqa: BLE001
            log.info("series: no Albanian names for %s season %s: %s", show["tmdb_id"], season, e)
            sq = {}
        with conn:
            for e in eps:
                name_sq = sq.get(e.episode)
                if not name_sq or _GENERIC.match(name_sq.strip()) or name_sq == e.name:
                    name_sq = None
                year = int(e.air_date[:4]) if e.air_date and e.air_date[:4].isdigit() else None
                cols = (
                    show_id, e.season, e.episode, e.name or None, name_sq, e.overview or None,
                    e.air_date, year, e.still_url, show["animated"],
                )  # fmt: skip
                row = conn.execute(
                    "SELECT id FROM titles WHERE kind = 'episode' AND tmdb_id = ?", (e.tmdb_id,)
                ).fetchone()
                if row:
                    conn.execute(
                        """UPDATE titles SET parent_id = ?, season = ?, episode = ?,
                               title_en = ?, title_sq = coalesce(?, title_sq), overview = ?,
                               air_date = ?, year = ?, poster_url = ?, animated = ?,
                               updated_at = unixepoch() WHERE id = ?""",
                        (*cols, row["id"]),
                    )
                else:
                    conn.execute(
                        """INSERT INTO titles (parent_id, season, episode, title_en, title_sq,
                               overview, air_date, year, poster_url, animated, kind, tmdb_id)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'episode', ?)""",
                        (*cols, e.tmdb_id),
                    )
                n += 1
    with conn:
        conn.execute("UPDATE series_follow SET synced_at = ? WHERE title_id = ?", (now, show_id))
    return n


def episodes(conn: sqlite3.Connection, show_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT t.*, EXISTS (SELECT 1 FROM copy_episodes ce JOIN copies c ON c.id = ce.copy_id
                   WHERE ce.title_id = t.id AND c.health = 'ok') AS owned
           FROM titles t WHERE t.kind = 'episode' AND t.parent_id = ?
           ORDER BY t.season = 0, t.season, t.episode""",
        (show_id,),
    ).fetchall()


def find_episodes(conn: sqlite3.Connection, show_id: int, ref: EpisodeRef) -> list[sqlite3.Row]:
    """The episode rows the guide's number names, or [] when it can't be trusted: a
    number TMDB doesn't have, or 'S0' (no season) for a show with several seasons."""
    season = ref.season
    if season == 0:
        seasons = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT season FROM titles WHERE kind = 'episode' AND parent_id = ?"
                " AND season > 0",
                (show_id,),
            )
        ]
        if len(seasons) != 1:
            return []
        season = seasons[0]
    rows = []
    for ep in ref.episodes:
        r = conn.execute(
            """SELECT * FROM titles WHERE kind = 'episode' AND parent_id = ? AND season = ?
               AND episode = ?""",
            (show_id, season, ep),
        ).fetchone()
        if r is None:
            return []
        rows.append(r)
    return rows


def owned(conn: sqlite3.Connection, episode_id: int) -> bool:
    """A healthy Albanian copy of this episode that is really on disk."""
    rows = conn.execute(
        """SELECT c.path FROM copy_episodes ce JOIN copies c ON c.id = ce.copy_id
           WHERE ce.title_id = ? AND c.health = 'ok'
           AND (c.audio_lang IS NULL OR c.audio_lang = 'sq')""",
        (episode_id,),
    ).fetchall()
    return any(Path(r["path"]).exists() for r in rows)


def progress(conn: sqlite3.Connection, show_id: int) -> tuple[int, int]:
    """(episodes owned, episodes TMDB lists), specials left out."""
    r = conn.execute(
        """SELECT count(*) AS total, sum(EXISTS (SELECT 1 FROM copy_episodes ce
                   JOIN copies c ON c.id = ce.copy_id
                   WHERE ce.title_id = t.id AND c.health = 'ok')) AS have
           FROM titles t WHERE t.kind = 'episode' AND t.parent_id = ? AND t.season > 0""",
        (show_id,),
    ).fetchone()
    return int(r["have"] or 0), int(r["total"] or 0)


# ---- following -----------------------------------------------------------------------


def guide_rows(conn: sqlite3.Connection, title: str) -> list[sqlite3.Row]:
    """The tracker's rows for a show name as the guide (or TMDB) spells it."""
    n = normalize(kinds.clean(title))
    k = kinds.key(title, None)
    return [
        r
        for r in conn.execute("SELECT * FROM shows ORDER BY id").fetchall()
        if r["key"] == k
        or n in {normalize(r["title"]), normalize(r["original_title"]), normalize(r["tmdb_name"])}
    ]


def follow(
    conn: sqlite3.Connection,
    tmdb,
    *,
    title: str | None = None,
    tv_id: int | None = None,
    now: int | None = None,
) -> int:
    """Follow a show by its guide name or its TMDB TV id. Returns the show's title id."""
    rows = guide_rows(conn, title) if title else []
    if tv_id is None:
        if not rows:
            raise SeriesError(f"no show called {title!r} in the TV guide")
        ids = {r["tmdb_id"] for r in rows if r["tmdb_id"]}
        if not ids:
            raise SeriesError(
                f"TMDB doesn't know {rows[0]['title']!r}: give its TMDB TV id (--tmdb)"
            )
        if len(ids) > 1:
            raise SeriesError(f"{title!r} is more than one TMDB show ({sorted(ids)}): use --tmdb")
        tv_id = ids.pop()
    guide_title = rows[0]["title"] if rows else None
    show_id = show_title(conn, tmdb, tv_id, guide_title)
    with conn:
        conn.execute("UPDATE shows SET title_id = ? WHERE tmdb_id = ?", (show_id, tv_id))
        conn.executemany(
            "UPDATE shows SET title_id = ? WHERE id = ?", [(show_id, r["id"]) for r in rows]
        )
        conn.execute("INSERT OR IGNORE INTO series_follow (title_id) VALUES (?)", (show_id,))
    if tmdb is not None:
        sync_episodes(conn, tmdb, show_id, now)
    return show_id


def unfollow(conn: sqlite3.Connection, show_id: int) -> None:
    """Stop recording a show. Its episodes and files stay; scheduled recordings go."""
    with conn:
        conn.execute("DELETE FROM series_follow WHERE title_id = ?", (show_id,))
        conn.execute(
            """UPDATE recordings SET status = 'skipped', note = 'show unfollowed',
                   updated_at = unixepoch()
               WHERE status = 'scheduled' AND decided_by = 'rule' AND programme_id IN
                   (SELECT p.id FROM epg_programmes p JOIN shows s ON s.key = p.show_key
                    WHERE s.title_id = ?)""",
            (show_id,),
        )


def followed(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT t.*, f.max_per_day, f.synced_at, f.created_at AS followed_at
           FROM series_follow f JOIN titles t ON t.id = f.title_id ORDER BY t.title_en"""
    ).fetchall()


def link_shows(conn: sqlite3.Connection) -> int:
    """Point new tracker rows at the show title of their TMDB id (a second guide name
    for a show you follow)."""
    with conn:
        cur = conn.execute(
            """UPDATE shows SET title_id = (SELECT id FROM titles t WHERE t.kind = 'show'
                   AND t.tmdb_id = shows.tmdb_id)
               WHERE title_id IS NULL AND tmdb_id IS NOT NULL AND EXISTS
                   (SELECT 1 FROM titles t WHERE t.kind = 'show' AND t.tmdb_id = shows.tmdb_id)"""
        )
    return cur.rowcount


def resync(conn: sqlite3.Connection, tmdb, now: int | None = None) -> int:
    """Read the episode lists again for followed shows not read in a week."""
    now = int(now or time.time())
    n = 0
    for r in followed(conn):
        if r["tmdb_id"] and (r["synced_at"] or 0) < now - SYNC_EVERY_S:
            try:
                sync_episodes(conn, tmdb, r["id"], now)
                n += 1
            except Exception as e:  # noqa: BLE001
                log.warning("series: episode list of %s failed: %s", r["title_en"], e)
    return n


def show_of_programme(conn: sqlite3.Connection, prog: sqlite3.Row) -> int | None:
    """The followed show a guide slot is an episode of, if any."""
    r = conn.execute(
        """SELECT s.title_id FROM shows s JOIN series_follow f ON f.title_id = s.title_id
           WHERE s.key = ?""",
        (prog["show_key"],),
    ).fetchone()
    return r["title_id"] if r else None


def finish_complete(conn: sqlite3.Connection, settings, send=None) -> list[str]:
    """Stop following a show once every TMDB episode (specials aside) is owned, with a
    Telegram note. Returns the shows' names."""
    done = []
    for r in followed(conn):
        have, total = progress(conn, r["id"])
        # Unfollowing cancels its recordings, so be sure: the episode list was read to the
        # end, and every file is really there (not on a disk that dropped out).
        if total and have >= total and r["synced_at"] and all(
            owned(conn, e["id"])
            for e in conn.execute(
                """SELECT id FROM titles WHERE kind = 'episode' AND parent_id = ?
                   AND season > 0""",
                (r["id"],),
            ).fetchall()
        ):  # fmt: skip
            unfollow(conn, r["id"])
            done.append(r["title_sq"] or r["title_en"])
    if done:
        if send is None:
            from . import telegram

            def send(text: str) -> bool:
                return telegram.send(settings, text)

        try:
            send("Complete, no longer recorded: " + ", ".join(done))
        except Exception as e:  # noqa: BLE001
            log.warning("series: Telegram note failed: %s", e)
    return done
