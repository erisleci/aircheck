"""The TV guide: read standard XMLTV schedules, keep airing history, match films,
and schedule recordings.

Every programme seen in the guide is stored in `epg_programmes` and kept permanently
once aired. Films are matched to TMDB once per distinct title, and wanted ones are
scheduled automatically (oldest film first) on the earliest clash-free airing.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from . import kinds
from .channels import BY_KEY, CHANNELS, fold
from .config import Settings
from .matcher import Matcher, Query
from .normalize import is_episode_title
from .wanted import why_not_wanted

log = logging.getLogger(__name__)

PROVIDER = "xmltv"
DAYS = 5  # today plus 4
FILM_MIN_S = 60 * 60  # a slot this long that isn't marked as a series is a film
# Long filler slots that aren't programmes: "Unknown show", "Programi i ...".
FILLER = re.compile(r"^(unknown show|programi i\b|program(me)? (i|of)\b|promo$)", re.I)

_XMLTV_TS = re.compile(r"^(\d{14})(?:\s*([+-]\d{4}))?$")


def _parse_xmltv_time(raw: str | None) -> int | None:
    if not raw:
        return None
    m = _XMLTV_TS.match(raw.strip())
    if not m:
        return None
    dt = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    if m.group(2):
        dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S%z")
    else:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def _channel_map(root: ET.Element) -> dict[str, str]:
    """Map XMLTV channel ids to our configured channel keys."""
    by_name = {fold(c.name): c.key for c in CHANNELS}
    for c in CHANNELS:
        by_name[fold(c.key)] = c.key
        for s in c.streams:
            by_name[fold(s)] = c.key
    mapping: dict[str, str] = {}
    for ch in root.findall("channel"):
        cid = (ch.get("id") or "").strip()
        if not cid:
            continue
        candidates = [cid, cid.split(".")[0]] + [
            (el.text or "").strip() for el in ch.findall("display-name")
        ]
        for cand in candidates:
            key = by_name.get(fold(cand))
            if key:
                mapping[cid] = key
                break
    return mapping


def parse_xmltv(data: bytes, start: int, end: int) -> dict[str, list[dict]]:
    """Parse XMLTV bytes (plain XML or gzipped) into {channel_key: [programme_dict]}."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    root = ET.fromstring(data)
    cmap = _channel_map(root)
    by_channel: dict[str, list[dict]] = {c.key: [] for c in CHANNELS}
    for p in root.findall("programme"):
        ch_key = cmap.get((p.get("channel") or "").strip())
        if ch_key is None:
            continue
        s = _parse_xmltv_time(p.get("start"))
        e = _parse_xmltv_time(p.get("stop"))
        if s is None or e is None or e <= start or s >= end:
            continue
        titles = [(el.text or "").strip() for el in p.findall("title") if (el.text or "").strip()]
        if not titles:
            continue
        title = titles[0]
        original = titles[1] if len(titles) > 1 else None
        desc_el = p.find("desc")
        date_el = p.find("date")
        year = None
        if date_el is not None and date_el.text:
            ym = re.search(r"(19|20)\d{2}", date_el.text)
            if ym:
                year = int(ym.group(0))
        cats = [(el.text or "").strip() for el in p.findall("category") if (el.text or "").strip()]
        icon = p.find("icon")
        by_channel[ch_key].append(
            {
                "show_id": f"{ch_key}:{s}",
                "title": title,
                "original_title": original,
                "year": year,
                "categories": cats[0] if cats else "",
                "genres": cats,
                "summary": (desc_el.text or "").strip() if desc_el is not None else None,
                "show_start": s,
                "show_end": e,
                "thumbnail": icon.get("src") if icon is not None else None,
            }
        )
    return by_channel


def fetch_xmltv(
    source: str, start: int, end: int, client: httpx.Client | None = None
) -> dict[str, list[dict]]:
    """Load an XMLTV guide from a URL or local file path."""
    if source.startswith(("http://", "https://")):
        own = client is None
        client = client or httpx.Client(follow_redirects=True)
        try:
            r = client.get(source, timeout=60)
            r.raise_for_status()
            data = r.content
        finally:
            if own:
                client.close()
    else:
        data = Path(source).read_bytes()
    return parse_xmltv(data, start, end)


def classify(show: dict) -> str:
    """The guide's own answer: 'movie', 'episode' or 'other'. Categories in TV guides
    are often loose (films and cartoons share a kids category), so the slot length is
    the fallback; kinds.py replaces it with a per-title answer from TMDB."""
    title = show.get("title") or ""
    cat = (show.get("categories") or "").casefold()
    if cat in ("serial", "series", "tv series") or is_episode_title(title):
        return "episode"
    if FILLER.match(title.strip()):
        return "other"
    if show["show_end"] - show["show_start"] >= FILM_MIN_S:
        return "movie"
    return "other"


def animated(prog: sqlite3.Row | dict) -> bool:
    raw = json.loads(prog["raw"] or "{}") if isinstance(prog, sqlite3.Row) else prog
    return any(
        str(g).casefold().startswith(("animac", "animat")) for g in (raw.get("genres") or [])
    )


def store(
    conn: sqlite3.Connection, settings: Settings, channel: str, shows: list[dict], now: int
) -> int:
    """Upsert the shows for one channel, then drop programmes in the same span that the
    guide no longer lists (unless a recording points at one: it is re-linked to the new
    slot of the same title when there is one). A recording follows its programme: a new
    end moves its window, and another programme in its slot is handled by _slot_changed."""
    shows = [s for s in shows if s.get("title") and s.get("show_start") and s.get("show_end")]
    if not shows:
        return 0
    decided = dict(conn.execute("SELECT key, kind FROM programme_kinds").fetchall())
    lo, hi = min(s["show_start"] for s in shows), max(s["show_start"] for s in shows)
    before = {
        r["start"]: r
        for r in conn.execute(
            """SELECT * FROM epg_programmes WHERE provider = ? AND channel = ?
               AND start BETWEEN ? AND ?""",
            (PROVIDER, channel, lo, hi),
        )
    }
    replaced, resized = [], []
    with conn:
        for s in shows:
            year = s.get("year") or None
            guide_kind = classify(s)
            k = kinds.key(s["title"].strip(), (s.get("original_title") or "").strip())
            old = before.get(s["show_start"])
            if old is not None and kinds.key(old["title"], old["original_title"]) != k:
                replaced.append(old)
            elif old is not None and old["end"] != s["show_end"]:
                resized.append(old["id"])
            conn.execute(
                """INSERT INTO epg_programmes (channel, provider, provider_id, start, end,
                       title, original_title, year, kind, categories, description, raw,
                       first_seen, last_seen, show_key, guide_kind)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (provider, channel, start) DO UPDATE SET
                       provider_id = excluded.provider_id, end = excluded.end,
                       title = excluded.title, original_title = excluded.original_title,
                       year = excluded.year, kind = excluded.kind,
                       categories = excluded.categories, description = excluded.description,
                       raw = excluded.raw, last_seen = excluded.last_seen,
                       show_key = excluded.show_key, guide_kind = excluded.guide_kind""",
                (
                    channel,
                    PROVIDER,
                    s.get("show_id"),
                    s["show_start"],
                    s["show_end"],
                    s["title"].strip(),
                    (s.get("original_title") or "").strip() or None,
                    int(year) if year else None,
                    kinds.epg_kind(guide_kind, decided.get(k)),
                    json.dumps([s["categories"]] if s.get("categories") else []),
                    s.get("summary"),
                    json.dumps(s, ensure_ascii=False),
                    now,
                    now,
                    k,
                    guide_kind,
                ),
            )
        for pid in resized:
            _follow_window(conn, settings, pid, now)
        for old in replaced:
            _slot_changed(conn, settings, old, now)
        gone = conn.execute(
            """SELECT * FROM epg_programmes WHERE provider = ? AND channel = ?
               AND start BETWEEN ? AND ? AND last_seen < ?""",
            (PROVIDER, channel, lo, hi, now),
        ).fetchall()
        for p in gone:
            rec = conn.execute(
                "SELECT id, status FROM recordings WHERE programme_id = ?", (p["id"],)
            ).fetchone()
            if rec is None:
                conn.execute("DELETE FROM epg_programmes WHERE id = ?", (p["id"],))
                continue
            if rec["status"] != "scheduled":
                continue
            moved = _moved_to(conn, p, now)
            if moved:
                _move(conn, settings, rec["id"], moved, now)
                conn.execute("DELETE FROM epg_programmes WHERE id = ?", (p["id"],))
            else:
                conn.execute(
                    "UPDATE recordings SET note = ? WHERE id = ?",
                    ("no longer in the guide; it will still record the old slot", rec["id"]),
                )
    return len(shows)


SLOT_CHANGED = "the guide now lists another programme in this slot"


def _moved_to(conn: sqlite3.Connection, p: sqlite3.Row, now: int) -> int | None:
    """The slot the guide moved programme `p` to: the nearest one of the same title on its
    channel, within three hours, that nothing records yet."""
    r = conn.execute(
        """SELECT e.id FROM epg_programmes e WHERE e.provider = ? AND e.channel = ?
           AND e.title = ? AND e.id <> ? AND e.last_seen = ? AND abs(e.start - ?) <= 3 * 3600
           AND NOT EXISTS (SELECT 1 FROM recordings r WHERE r.programme_id = e.id)
           ORDER BY abs(e.start - ?) LIMIT 1""",
        (p["provider"], p["channel"], p["title"], p["id"], now, p["start"], p["start"]),
    ).fetchone()
    return r["id"] if r else None


def _move(conn: sqlite3.Connection, settings: Settings, rec_id: int, pid: int, now: int) -> None:
    conn.execute(
        "UPDATE recordings SET programme_id = ?, updated_at = ? WHERE id = ?",
        (pid, now, rec_id),
    )
    _set_window(conn, settings, rec_id)


def _follow_window(conn: sqlite3.Connection, settings: Settings, pid: int, now: int) -> None:
    """The programme's end changed: so does its recording's. One already running is only
    made longer, and one stopped by hand stays stopped."""
    r = conn.execute(
        """SELECT r.id, r.status, r.rec_end, p.start, p.end, p.kind FROM recordings r
           JOIN epg_programmes p ON p.id = r.programme_id
           WHERE p.id = ? AND r.status IN ('scheduled', 'recording')""",
        (pid,),
    ).fetchone()
    if r is None:
        return
    if r["status"] == "scheduled":
        _set_window(conn, settings, r["id"])
        return
    end = window(settings, r["start"], r["end"], r["kind"])[1]
    if now < r["rec_end"] < end:
        conn.execute("UPDATE recordings SET rec_end = ? WHERE id = ?", (end, r["id"]))


def _slot_changed(conn: sqlite3.Connection, settings: Settings, old: sqlite3.Row, now: int) -> None:
    """The guide put another programme where `old` was. The film match belonged to `old`.
    A recording follows it to its new slot; when there is none it stays on this one, no
    longer tied to the old film (the guide may only have corrected the title), until
    settle_changed knows what is on now."""
    moved = _moved_to(conn, old, now)
    if moved:
        conn.execute(
            "UPDATE OR IGNORE epg_matches SET programme_id = ? WHERE programme_id = ?",
            (moved, old["id"]),
        )
    conn.execute("DELETE FROM epg_matches WHERE programme_id = ?", (old["id"],))
    rec = conn.execute(
        """SELECT * FROM recordings WHERE programme_id = ?
           AND status IN ('scheduled', 'recording')""",
        (old["id"],),
    ).fetchone()
    if rec is None:
        return
    if moved and rec["status"] == "scheduled":
        _move(conn, settings, rec["id"], moved, now)
        return
    conn.execute("UPDATE recordings SET title_id = NULL WHERE id = ?", (rec["id"],))
    if rec["status"] == "scheduled":
        conn.execute("UPDATE recordings SET note = ? WHERE id = ?", (SLOT_CHANGED, rec["id"]))
    _follow_window(conn, settings, old["id"], now)


def settle_changed(conn: sqlite3.Connection, settings: Settings) -> None:
    """Recordings whose slot changed, once its new programme is matched: they get its film,
    and one the rule made is dropped if that film isn't wanted. Without a match they stay."""
    rows = conn.execute(
        GUIDE_SQL + " WHERE r.status IN ('scheduled', 'recording') AND r.title_id IS NULL"
        " AND m.title_id IS NOT NULL"
    ).fetchall()
    for p in rows:
        rec = conn.execute("SELECT * FROM recordings WHERE id = ?", (p["rec_id"],)).fetchone()
        why = why_not_wanted(
            conn, p["title_id"], year_cutoff=settings.year_cutoff, source_animated=animated(p)
        )
        with conn:
            if (rec["status"], rec["decided_by"], rec["note"]) == (
                "scheduled", "rule", SLOT_CHANGED
            ) and why:  # fmt: skip
                conn.execute("DELETE FROM recordings WHERE id = ?", (rec["id"],))
                log.info("epg: %s no longer recorded, the slot changed: %s", p["title"], why)
                continue
            conn.execute(
                "UPDATE recordings SET title_id = ?, note = nullif(note, ?) WHERE id = ?",
                (p["title_id"], SLOT_CHANGED, rec["id"]),
            )


ASK_AGAIN_S = 7 * 86400
PASSED_ON = "passed on"  # epg_matches.method of a "no match" taken from an earlier airing


def match_films(conn: sqlite3.Connection, matcher: Matcher, since: int) -> int:
    """Match every film from `since` on that has no epg_matches row yet. A title seen
    before (same title, original title and year) reuses that answer, so TMDB is asked
    once per film, not once per airing. "No such film" is asked again after a week, and
    a question TMDB didn't answer (it was down) at the next refresh."""
    todo = conn.execute(
        """SELECT p.* FROM epg_programmes p LEFT JOIN epg_matches m ON m.programme_id = p.id
           WHERE p.kind = 'movie' AND p.start >= ? AND m.programme_id IS NULL
           ORDER BY p.start""",
        (since,),
    ).fetchall()
    n = 0
    unanswered: set[tuple] = set()
    for p in todo:
        film = (p["title"], p["original_title"] or "", p["year"] or 0)
        if film in unanswered:
            continue
        prev = conn.execute(
            """SELECT m.* FROM epg_matches m JOIN epg_programmes e ON e.id = m.programme_id
               WHERE e.title = ? AND coalesce(e.original_title, '') = ?
               AND coalesce(e.year, 0) = ?
               AND (m.confirmed_by_user = 1 OR m.title_id IS NOT NULL
                    OR (m.method <> 'passed on' AND e.first_seen > ?))
               ORDER BY m.confirmed_by_user DESC, m.title_id IS NULL LIMIT 1""",
            (*film, p["first_seen"] - ASK_AGAIN_S),
        ).fetchone()
        if prev:
            # Passed on, "no match" is marked: only a real answer keeps for a week.
            method = prev["method"] if prev["title_id"] or prev["confirmed_by_user"] else PASSED_ON
            row = (prev["title_id"], prev["confidence"], method, prev["confirmed_by_user"])
        else:
            r = matcher.match(
                Query(
                    title_sq=p["title"],
                    original_title=p["original_title"],
                    year=p["year"],
                    source=f"epg:{PROVIDER}",
                )
            )
            if r.title_id is None and r.incomplete:
                unanswered.add(film)
                continue
            row = (r.title_id, r.confidence, r.method or r.status, 0)
            n += 1
        with conn:
            conn.execute(
                """INSERT OR IGNORE INTO epg_matches
                       (programme_id, title_id, confidence, method, confirmed_by_user)
                   VALUES (?, ?, ?, ?, ?)""",
                (p["id"], *row),
            )
    return n


def refresh(
    conn: sqlite3.Connection,
    settings: Settings,
    matcher: Matcher | None,
    client: httpx.Client | None = None,
    now: int | None = None,
) -> dict[str, int]:
    """Read XMLTV_URL (if configured), store, match, and schedule wanted films and
    followed shows. Returns shows per channel (-1 if loading the guide failed)."""
    now = int(now or time.time())
    out: dict[str, int] = {}
    if settings.xmltv_url:
        try:
            by_ch = fetch_xmltv(
                settings.xmltv_url, now - 6 * 3600, now + DAYS * 86400, client=client
            )
            for ch in CHANNELS:
                out[ch.key] = store(conn, settings, ch.key, by_ch.get(ch.key, []), now)
        except Exception as e:  # noqa: BLE001
            log.warning("epg xmltv failed: %s", e)
            for ch in CHANNELS:
                out[ch.key] = -1
    # Film or series, from TMDB (kinds.py), before films are matched and scheduled.
    kinds.refresh(conn, matcher.tmdb if matcher is not None else None, now)
    skip_series(conn)
    if matcher is not None:
        n = match_films(conn, matcher, now - 6 * 3600)
        log.info("epg: matched %d new film titles", n)
    settle_changed(conn, settings)
    if settings.record_wanted:
        scheduled = auto_schedule(conn, settings, now)
        if scheduled:
            log.info("epg: scheduled %d wanted films", len(scheduled))
    # Episodes of the shows you follow, after the films (they get the connection first).
    from . import series

    series.link_shows(conn)
    if matcher is not None and matcher.tmdb is not None:
        series.resync(conn, matcher.tmdb, now)
    eps = auto_schedule_episodes(conn, settings, now)
    if eps:
        log.info("epg: scheduled %d episodes of followed shows", len(eps))
    return out


# ---- status of a programme --------------------------------------------------------


@dataclass
class Status:
    state: str  # owned, wanted, other (not wanted), unmatched, none (not a film)
    reason: str = ""


def status(conn: sqlite3.Connection, prog: sqlite3.Row, settings: Settings) -> Status:
    if prog["kind"] != "movie":
        return Status("none")
    if prog["title_id"] is None:
        return Status("unmatched", "no TMDB match")
    why = why_not_wanted(
        conn, prog["title_id"], year_cutoff=settings.year_cutoff, source_animated=animated(prog)
    )
    if why is None:
        return Status("wanted")
    if why.startswith("already owned") or why.startswith("this dub"):
        return Status("owned", why)
    return Status("other", why)


GUIDE_SQL = """
SELECT p.*, m.title_id, m.method AS match_method, t.title_en, t.title_sq AS t_title_sq,
       t.year AS t_year, t.tmdb_id, t.poster_url,
       r.id AS rec_id, r.status AS rec_status, r.decided_by, r.note AS rec_note,
       r.rec_start, r.rec_end,
       k.movie_id AS k_movie_id, k.movie_title AS k_movie_title, k.movie_year AS k_movie_year,
       k.tv_id AS k_tv_id, k.tv_name AS k_tv_name, k.tv_year AS k_tv_year
FROM epg_programmes p
LEFT JOIN epg_matches m ON m.programme_id = p.id
LEFT JOIN titles t ON t.id = m.title_id
LEFT JOIN recordings r ON r.programme_id = p.id
LEFT JOIN programme_kinds k ON k.key = p.show_key
"""


def programmes(
    conn: sqlite3.Connection,
    start: int,
    end: int,
    channel: str | None = None,
    films_only: bool = True,
) -> list[sqlite3.Row]:
    where = ["p.end > ?", "p.start < ?"]
    args: list[object] = [start, end]
    if channel:
        where.append("p.channel = ?")
        args.append(channel)
    if films_only:
        where.append("p.kind = 'movie'")
    return conn.execute(
        GUIDE_SQL + " WHERE " + " AND ".join(where) + " ORDER BY p.start, p.channel", args
    ).fetchall()


def programme(conn: sqlite3.Connection, pid: int) -> sqlite3.Row | None:
    return conn.execute(GUIDE_SQL + " WHERE p.id = ?", (pid,)).fetchone()


# ---- scheduling ------------------------------------------------------------------


class ScheduleError(ValueError):
    pass


def window(settings: Settings, start: int, end: int, kind: str = "movie") -> tuple[int, int]:
    if kind == "episode":
        return start - settings.series_pad_before_s, end + settings.series_pad_after_s
    return start - settings.record_pad_before_s, end + settings.record_pad_after_s


def connections(conn: sqlite3.Connection) -> int:
    r = conn.execute(
        """SELECT coalesce(sum(max_connections), 0) FROM iptv_sources
           WHERE enabled = 1 AND watch_only = 0"""
    ).fetchone()
    return int(r[0])


def clashes(
    conn: sqlite3.Connection, channel: str, rec_start: int, rec_end: int, exclude: int = 0
) -> list[sqlite3.Row]:
    """Recordings on other channels that overlap this window. Recordings on the same
    channel share one stream, so they never clash."""
    return conn.execute(
        """SELECT r.*, p.channel, p.title, p.start, p.end, p.kind FROM recordings r
           JOIN epg_programmes p ON p.id = r.programme_id
           WHERE r.status IN ('scheduled', 'recording') AND r.id <> ?
           AND p.channel <> ? AND r.rec_start < ? AND r.rec_end > ?""",
        (exclude, channel, rec_end, rec_start),
    ).fetchall()


def _set_window(conn: sqlite3.Connection, settings: Settings, rec_id: int) -> None:
    p = conn.execute(
        """SELECT p.start, p.end, p.kind FROM recordings r JOIN epg_programmes p
           ON p.id = r.programme_id WHERE r.id = ?""",
        (rec_id,),
    ).fetchone()
    a, b = window(settings, p["start"], p["end"], p["kind"])
    conn.execute("UPDATE recordings SET rec_start = ?, rec_end = ? WHERE id = ?", (a, b, rec_id))


def schedule(
    conn: sqlite3.Connection,
    settings: Settings,
    pid: int,
    decided_by: str = "user",
    now: int | None = None,
) -> tuple[int, list[str]]:
    """Schedule a recording of one programme. Returns (recording id, warnings)."""
    now = int(now or time.time())
    p = programme(conn, pid)
    if p is None:
        raise ScheduleError("that programme is no longer in the guide")
    if p["end"] <= now:
        raise ScheduleError("that programme has already ended")
    if p["rec_status"] in ("scheduled", "recording", "done"):
        raise ScheduleError(f"already {p['rec_status']}")
    rec_start, rec_end = window(settings, p["start"], p["end"], p["kind"])
    warnings = []
    other = clashes(conn, p["channel"], rec_start, rec_end)
    busy = {o["channel"] for o in other}
    if len(busy) + 1 > connections(conn):
        names = ", ".join(f"{o['title']} on {BY_KEY[o['channel']].name}" for o in other)
        warnings.append(
            f"overlaps {names}; the sources allow {connections(conn)} stream(s) at once,"
            " so whichever starts first keeps it"
        )
    if rec_start < now:
        warnings.append("already on air: the recording starts now and misses the beginning")
    with conn:
        if p["rec_id"]:
            conn.execute(
                """UPDATE recordings SET status = 'scheduled', decided_by = ?, title_id = ?,
                       rec_start = ?, rec_end = ?, note = NULL, segments = NULL,
                       output_path = NULL, health = NULL, updated_at = ? WHERE id = ?""",
                (decided_by, p["title_id"], rec_start, rec_end, now, p["rec_id"]),
            )
            rid = p["rec_id"]
        else:
            rid = conn.execute(
                """INSERT INTO recordings (programme_id, title_id, status, decided_by,
                       rec_start, rec_end) VALUES (?, ?, 'scheduled', ?, ?, ?)""",
                (pid, p["title_id"], decided_by, rec_start, rec_end),
            ).lastrowid
    return rid, warnings


def cancel(conn: sqlite3.Connection, rec_id: int) -> None:
    """Skip a scheduled recording. A running one is stopped and keeps what it has: the
    recorder files the part it recorded."""
    with conn:
        r = conn.execute("SELECT status FROM recordings WHERE id = ?", (rec_id,)).fetchone()
        if r is None:
            return
        if r["status"] == "scheduled":
            conn.execute(
                """UPDATE recordings SET status = 'skipped', decided_by = 'user',
                       updated_at = unixepoch() WHERE id = ?""",
                (rec_id,),
            )
        elif r["status"] == "recording":
            # The recorder finishes it at its next pass, with what it has so far.
            conn.execute(
                """UPDATE recordings SET rec_end = min(rec_end, unixepoch()),
                       note = 'stopped by hand', updated_at = unixepoch() WHERE id = ?""",
                (rec_id,),
            )


def skip_series(conn: sqlite3.Connection) -> int:
    """Skip recordings the wanted rule scheduled for a title now known to be a series
    (episodes of a show you follow excepted)."""
    with conn:
        cur = conn.execute(
            """UPDATE recordings SET status = 'skipped', updated_at = unixepoch(),
                   note = 'a series, not a film'
               WHERE status = 'scheduled' AND decided_by = 'rule' AND programme_id IN
                   (SELECT p.id FROM epg_programmes p WHERE p.kind != 'movie'
                    AND NOT EXISTS (SELECT 1 FROM shows s JOIN series_follow f
                        ON f.title_id = s.title_id WHERE s.key = p.show_key))"""
        )
    return cur.rowcount


def auto_schedule(
    conn: sqlite3.Connection, settings: Settings, now: int | None = None
) -> list[int]:
    """Schedule the earliest clash-free airing of each wanted film that has none yet.
    A film you skipped by hand, or one recorded in the last 3 days (its ingest may still
    be running), is left alone. Older films go first, so they get the connection."""
    now = int(now or time.time())
    rows = conn.execute(
        GUIDE_SQL
        + """ WHERE p.kind = 'movie' AND p.start > ? AND m.title_id IS NOT NULL
              AND r.id IS NULL
              AND NOT EXISTS (SELECT 1 FROM recordings x WHERE x.title_id = m.title_id
                  AND (x.status IN ('scheduled', 'recording')
                       OR (x.status = 'skipped' AND x.decided_by = 'user')
                       OR (x.status = 'done' AND x.updated_at > ?)))
              ORDER BY coalesce(t.year, 9999), p.start""",
        (now + settings.record_pad_before_s, now - 3 * 86400),
    ).fetchall()
    done: set[int] = set()
    out = []
    limit = connections(conn)
    for p in rows:
        if p["title_id"] in done or limit < 1:
            continue
        if status(conn, p, settings).state != "wanted":
            continue
        a, b = window(settings, p["start"], p["end"])
        other = clashes(conn, p["channel"], a, b)
        if len({o["channel"] for o in other}) + 1 > limit:
            # A film comes before an episode the rule picked: that one gives way.
            episodes = [o for o in other if o["kind"] == "episode" and o["decided_by"] == "rule"
                        and o["status"] == "scheduled"]  # fmt: skip
            gone = {o["id"] for o in episodes}
            rest = {o["channel"] for o in other if o["id"] not in gone}
            if not episodes or len(rest) + 1 > limit:
                continue
            with conn:
                conn.executemany(
                    """UPDATE recordings SET status = 'skipped', updated_at = unixepoch(),
                           note = ? WHERE id = ?""",
                    [(f"gave way to the film {p['title']}", o["id"]) for o in episodes],
                )
        rid, _ = schedule(conn, settings, p["id"], decided_by="rule", now=now)
        done.add(p["title_id"])
        out.append(rid)
    return out


def auto_schedule_episodes(
    conn: sqlite3.Connection, settings: Settings, now: int | None = None
) -> list[int]:
    """Schedule airings of the shows you follow (docs/ARCHITECTURE.md, "Series").

    A numbered airing ("S2E7 - ") is recorded unless that episode is owned or another
    airing of it is already being recorded. Unnumbered airings are all recorded, since
    the guide can't tell a new episode from a repeat; ingest drops repeats by their
    audio. A show's daily cap (or SERIES_MAX_PER_DAY) keeps the day's first ones only.
    Films come first: an episode is scheduled only where the connection is free, and a
    wanted film found later takes its place."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from . import series, storage

    now = int(now or time.time())
    if connections(conn) < 1:
        return []
    disk = storage.disk_status(settings.media_root, settings.min_free_gb)
    if disk.low:
        log.warning("epg: %.0f GB free, not scheduling episodes", disk.free_gb)
        return []
    series.finish_complete(conn, settings)
    tz = ZoneInfo(settings.tz)

    def day(t: int) -> str:
        return datetime.fromtimestamp(t, tz).strftime("%Y-%m-%d")

    past = conn.execute(
        """SELECT s.title_id AS show_id, p.start, p.channel, p.title, r.status, r.updated_at
           FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           JOIN shows s ON s.key = p.show_key JOIN series_follow f ON f.title_id = s.title_id
           WHERE r.status IN ('scheduled', 'recording', 'done') AND p.start > ?""",
        (now - 14 * 86400,),
    ).fetchall()
    per_day: dict[tuple[int, str], int] = {}
    busy_titles: set[tuple[int, str]] = set()
    for r in past:
        if series.numbered(r["title"]) is None:
            key = (r["show_id"], day(r["start"]))
            per_day[key] = per_day.get(key, 0) + 1
        elif r["status"] != "done" or r["updated_at"] > now - 3 * 86400:
            busy_titles.add((r["show_id"], r["title"].strip().casefold()))

    rows = conn.execute(
        """SELECT p.*, s.title_id AS show_id, coalesce(f.max_per_day, ?) AS cap
           FROM epg_programmes p JOIN shows s ON s.key = p.show_key
           JOIN series_follow f ON f.title_id = s.title_id
           LEFT JOIN recordings r ON r.programme_id = p.id
           WHERE p.kind = 'episode' AND p.start > ? AND r.id IS NULL ORDER BY p.start""",
        (settings.series_max_per_day, now + settings.series_pad_before_s),
    ).fetchall()
    candidates = []
    for p in rows:
        ref = series.numbered(p["title"])
        eps = series.find_episodes(conn, p["show_id"], ref) if ref else []
        if eps and all(series.owned(conn, e["id"]) for e in eps):
            continue
        candidates.append((not eps, p["start"], p))
    candidates.sort(key=lambda c: c[:2])

    limit = connections(conn)
    out = []
    for unnumbered, _, p in candidates:
        is_numbered = not unnumbered
        key = (p["show_id"], day(p["start"]))
        if is_numbered:
            if (p["show_id"], p["title"].strip().casefold()) in busy_titles:
                continue
        elif p["cap"] is not None and per_day.get(key, 0) >= p["cap"]:
            continue
        a, b = window(settings, p["start"], p["end"], "episode")
        if len({o["channel"] for o in clashes(conn, p["channel"], a, b)}) + 1 > limit:
            continue
        rid, _ = schedule(conn, settings, p["id"], decided_by="rule", now=now)
        if is_numbered:
            busy_titles.add((p["show_id"], p["title"].strip().casefold()))
        else:
            per_day[key] = per_day.get(key, 0) + 1
        out.append(rid)
    return out
