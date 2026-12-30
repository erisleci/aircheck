"""Film or series: one decision per guide title, followed by the whole app.

The guide's own hints are weak: most films and cartoons share the "Fëmijë/Të rinj"
category, a 35-minute Christmas special is a film, and a 70-minute block of a cartoon
is a series. So each title is looked up once with TMDB's TV and movie search, and the
better fit wins (name, the guide's year, then slot length). An episode prefix
("S1E2 - ") always means a series; a "Serial" category does too unless TMDB has no
TV show and does have a matching film. A decision can be set by
hand (`aircheck epg kind`, or the Guide page), and a hand decision is never replaced.

A film and a cartoon series can share a name (Stuart Little, 1999, and the 2003
series). An airing that can't be the decided title (a short slot of a film from
another year, or a long slot older than the decided series) gets its own key, the
name plus the guide's year, and its own decision (split()).

A close call (TMDB fits both about as well) is marked unsure: an animated one from
before the cutoff is announced on Telegram and listed on the Guide page to be decided
by hand (review(), notify()).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from .normalize import normalize

log = logging.getLogger(__name__)

_EPISODE = re.compile(r"^\s*s\d+\s*e\d+\s*-\s*", re.I)
_CODE = re.compile(r"[-\s]\d{3,4}\s*$")  # trailing broadcast episode codes like "-0113"
_PART = re.compile(r"\s+(?:i{1,3}|iv|v)\.?\s*$", re.I)  # "... in Disguise I."


def clean(title: str | None) -> str:
    t = _EPISODE.sub("", title or "")
    t = _CODE.sub("", t)
    t = _PART.sub("", t)
    return t.strip(" -:")


def key(title: str | None, original: str | None) -> str:
    return normalize(clean(original or title)) or normalize(clean(title))


def epg_kind(guide_kind: str, decided: str | None) -> str:
    """The programme kind the app uses: 'movie', 'episode' (a series) or 'other'."""
    if decided == "movie":
        return "movie"
    if decided == "series":
        return "episode"
    return guide_kind


@dataclass
class Hit:
    tmdb_id: int
    name: str
    year: int | None
    animated: bool | None  # None: TMDB lists no genres for it
    exact: bool
    named: bool = True  # False: a near miss, taken only for its year


def _words(s: str) -> Counter[str]:
    """Counted, so a repeated word matters: "Jin Jin" is not "Jin"."""
    return Counter(normalize(s).split())


def _animated(r) -> bool | None:
    """TMDB's Animation genre, or None when TMDB lists no genres at all (Eckhart, 2000):
    the guide's genre decides then."""
    return r.animated if r.genre_ids else None


def _best(search, query: str, year: int | None, names) -> Hit | None:
    """The best-named result of `search(query, year)`, trying the guide's year first."""
    q, qn = _words(query), normalize(query)
    for y in [year, None] if year else [None]:
        results = search(query, y)
        if not results:
            continue
        # Every query word in the name, and the query most of the name: "Albert" is not
        # "Lost Cities with Albert Lin".
        named = [
            r
            for r in results
            if q and any(q <= _words(n) and 2 * len(q) >= len(_words(n)) for n in names(r) if n)
        ]
        if named:
            exact = [r for r in named if any(normalize(n) == qn for n in names(r) if n)]
            r = (exact or named)[0]
            return Hit(r.tmdb_id, names(r)[0], r.year, _animated(r), bool(exact))
        # A near miss ("The Smurf" -> "The Smurfs") counts only on the guide's year.
        r = results[0]
        if y and r.year and abs(r.year - y) <= 1:
            return Hit(r.tmdb_id, names(r)[0], r.year, _animated(r), False, named=False)
    return None


def _score(h: Hit | None, year: int | None) -> int:
    """2 for the exact name, 2 for the guide's year (within one); -1 for no hit, or a
    hit with neither (a sequel of another year: "Masha i Medved 3", 2019, for a 2007
    show). The slot length adds 1 in decide_one()."""
    if h is None:
        return -1
    fits = year is not None and h.year is not None and abs(h.year - year) <= 1
    score = 2 * h.exact + 2 * fits
    return score or -1


@dataclass
class Decision:
    kind: str  # movie or series
    source: str
    reason: str
    tv: Hit | None = None
    movie: Hit | None = None
    unsure: bool = False


RUNTIME_SLACK_MIN = 5


def decide_one(
    tmdb,
    original: str,
    year: int | None,
    guide_kind: str,
    longest_min: int | None = None,
    shortest_min: int | None = None,
    *,
    numbered: bool = False,
) -> Decision:
    """`longest_min` and `shortest_min` are the title's longest and shortest slots. A
    series usually has some short slots, even when it also fills a long block; a film
    never does."""
    tv = _best(
        lambda q, y: tmdb.search_tv(q, year=y), original, year, lambda r: [r.name, r.original_name]
    )
    if guide_kind == "episode" and (numbered or tv is not None):
        return Decision("series", "guide", "episode in the guide", tv=tv)
    mv = _best(
        lambda q, y: tmdb.search_movie(q, year=y),
        original,
        year,
        lambda r: [r.title, r.original_title],
    )
    # The guide says "Serial": only a film of that name overrules it, not a near miss
    # (TMDB answers "Jin Jin", 1992, with a Dragon Ball film of that year).
    if guide_kind == "episode" and mv is not None and not mv.named:
        mv = None
    # A film can't run longer than its slot: a 25-minute "Astro Boy" isn't the 2009 film.
    # (Only for short slots: a channel may trim a long film's credits.)
    if mv is not None and longest_min and longest_min < 60 and hasattr(tmdb, "movie_details"):
        runtime = tmdb.movie_details(mv.tmdb_id).runtime
        if runtime and runtime > longest_min + RUNTIME_SLACK_MIN:
            mv = None
    if shortest_min is None:
        short = guide_kind != "movie"
    else:
        short = shortest_min < 60
    by_slot = "series" if short else "movie"
    st, sm = _score(tv, year), _score(mv, year)
    if st < 0 and sm < 0:
        if guide_kind == "episode":
            return Decision("series", "guide", "episode in the guide")
        return Decision(by_slot, "guide", "not on TMDB; slot length")
    # The slot length counts too, as one point.
    if st >= 0 and sm >= 0:
        st, sm = st + short, sm + (not short)
    if st != sm:
        kind = "series" if st > sm else "movie"
        why = f"TMDB {'TV show' if kind == 'series' else 'film'}"
        if min(st, sm) >= 0:
            why += " (fits the name, year and slot better)"
        # Both found and one point apart: a close call.
        close = min(st, sm) >= 0 and abs(st - sm) <= 1
        return Decision(kind, "tmdb", why, tv=tv, movie=mv, unsure=close)
    return Decision(by_slot, "tmdb", "TMDB has both; slot length", tv=tv, movie=mv, unsure=True)


def backfill(conn: sqlite3.Connection) -> None:
    """Set show_key and guide_kind on programmes stored before they existed."""
    rows = conn.execute(
        "SELECT id, title, original_title, kind FROM epg_programmes WHERE show_key IS NULL"
    ).fetchall()
    with conn:
        conn.executemany(
            "UPDATE epg_programmes SET show_key = ?, guide_kind = coalesce(guide_kind, ?)"
            " WHERE id = ?",
            [(key(r["title"], r["original_title"]), r["kind"], r["id"]) for r in rows],
        )


def decide(conn: sqlite3.Connection, tmdb, now: int | None = None) -> int:
    """Decide each guide title not decided yet. Returns how many were decided."""
    if tmdb is None or not hasattr(tmdb, "search_tv"):
        return 0
    from .epg import FILLER

    now = int(now or time.time())
    rows = conn.execute(
        """SELECT p.show_key, p.title, p.original_title, p.year, p.guide_kind,
                  (p.end - p.start) / 60 AS minutes
           FROM epg_programmes p LEFT JOIN programme_kinds k ON k.key = p.show_key
           WHERE k.key IS NULL AND p.show_key != '' AND p.guide_kind IS NOT NULL
           ORDER BY p.start"""
    ).fetchall()
    todo: dict[str, sqlite3.Row] = {}
    longest: dict[str, int] = {}
    shortest: dict[str, int] = {}
    numbered: dict[str, bool] = {}
    for r in rows:
        if FILLER.match((r["title"] or "").strip()):
            continue
        # An episode anywhere makes the title a series.
        k = r["show_key"]
        longest[k] = max(longest.get(k, 0), r["minutes"])
        shortest[k] = min(shortest.get(k, r["minutes"]), r["minutes"])
        if _EPISODE.match(r["title"] or "") or _EPISODE.match(r["original_title"] or ""):
            numbered[k] = True
        if k not in todo or r["guide_kind"] == "episode":
            todo[k] = r
    n = 0
    for k, r in todo.items():
        original = clean(r["original_title"] or r["title"])
        try:
            d = decide_one(
                tmdb,
                original,
                r["year"],
                r["guide_kind"],
                longest[k],
                shortest[k],
                numbered=numbered.get(k, False),
            )
        except Exception as e:  # noqa: BLE001
            log.warning("kinds: TMDB lookup for %r failed: %s", original, e)
            continue
        save(conn, k, d, now)
        n += 1
    return n


def save(conn: sqlite3.Connection, k: str, d: Decision, now: int) -> None:
    tv, mv = d.tv, d.movie
    with conn:
        conn.execute(
            """INSERT INTO programme_kinds (key, kind, source, reason, tv_id, tv_name, tv_year,
                   tv_animated, movie_id, movie_title, movie_year, decided_at, unsure)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (key) DO UPDATE SET kind = excluded.kind,
                   source = excluded.source, reason = excluded.reason,
                   decided_at = excluded.decided_at, unsure = excluded.unsure""",
            (
                k,
                d.kind,
                d.source,
                d.reason,
                tv and tv.tmdb_id,
                tv and tv.name,
                tv and tv.year,
                None if tv is None or tv.animated is None else int(tv.animated),
                mv and mv.tmdb_id,
                mv and mv.name,
                mv and mv.year,
                now,
                int(d.unsure),
            ),
        )


def set_by_hand(conn: sqlite3.Connection, k: str, kind: str) -> None:
    if kind not in ("movie", "series"):
        raise ValueError(kind)
    save(conn, k, Decision(kind, "user", "set by hand"), int(time.time()))
    apply(conn)


def apply(conn: sqlite3.Connection) -> int:
    """Make every programme follow its title's decision. Returns programmes changed."""
    with conn:
        cur = conn.execute(
            """UPDATE epg_programmes SET kind = CASE
                   (SELECT k.kind FROM programme_kinds k WHERE k.key = epg_programmes.show_key)
                   WHEN 'movie' THEN 'movie' WHEN 'series' THEN 'episode' ELSE guide_kind END
               WHERE guide_kind IS NOT NULL AND kind IS NOT CASE
                   (SELECT k.kind FROM programme_kinds k WHERE k.key = epg_programmes.show_key)
                   WHEN 'movie' THEN 'movie' WHEN 'series' THEN 'episode' ELSE guide_kind END"""
        )
    return cur.rowcount


def lookup(conn: sqlite3.Connection, k: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM programme_kinds WHERE key = ?", (k,)).fetchone()


# ---- one name, a film and a series ----------------------------------------------


def _conflicts(d: sqlite3.Row, year: int | None, minutes: int) -> bool:
    """Whether an airing can't be the title its key was decided as: a short slot of a
    film from another year, or a long slot older than the series' first season."""
    if year is None:
        return False
    if d["kind"] == "movie" and d["movie_year"]:
        return abs(year - d["movie_year"]) > 1 and minutes < 60
    if d["kind"] == "series" and d["tv_year"]:
        return year < d["tv_year"] - 1 and minutes >= 60
    return False


def split(conn: sqlite3.Connection) -> int:
    """Give each airing that conflicts with its title's decision its own key (the name
    plus the guide's year), and put back one that no longer does. The guide is stored
    under the plain key on every read, so this runs after each. Returns airings moved."""
    decided = {r["key"]: r for r in conn.execute("SELECT * FROM programme_kinds")}
    rows = conn.execute(
        """SELECT id, title, original_title, year, (end - start) / 60 AS minutes, show_key
           FROM epg_programmes WHERE guide_kind IS NOT NULL"""
    ).fetchall()
    moves = []
    for r in rows:
        base = key(r["title"], r["original_title"])
        if not base:
            continue
        d = decided.get(base)
        want = base
        if d is not None and _conflicts(d, r["year"], r["minutes"]):
            want = f"{base} {r['year']}"
        if want != r["show_key"]:
            moves.append((want, r["id"]))
    if moves:
        with conn:
            conn.executemany("UPDATE epg_programmes SET show_key = ? WHERE id = ?", moves)
    return len(moves)


def refresh(conn: sqlite3.Connection, tmdb, now: int | None = None) -> None:
    """After the guide is stored: decide new titles, split off airings that aren't the
    decided title (and decide those), then make every airing follow its decision."""
    backfill(conn)
    decide(conn, tmdb, now)
    if split(conn):
        decide(conn, tmdb, now)
    apply(conn)


# ---- not sure: ask ------------------------------------------------------------------


@dataclass
class Unsure:
    key: str
    kind: str  # the guess: movie or series
    reason: str
    title: str
    original: str
    year: int | None
    channel: str
    next_start: int
    minutes: list[int] = field(default_factory=list)
    tv: tuple[int, str, int | None] | None = None  # TMDB id, name, year
    movie: tuple[int, str, int | None] | None = None
    notified_at: int | None = None
    pid: int = 0  # the next airing


def review(conn: sqlite3.Connection, cutoff: int, now: int | None = None) -> list[Unsure]:
    """Titles still on the guide that were a close call and not decided by hand, if they
    could be wanted: animated (the guide's genre or TMDB's show) and not clearly from
    the cutoff year on. Soonest first."""
    now = int(now or time.time())
    rows = conn.execute(
        """SELECT k.*, p.id AS pid, p.title, p.original_title, p.year AS p_year, p.channel,
                  p.start, p.end, p.raw
           FROM programme_kinds k JOIN epg_programmes p ON p.show_key = k.key
           WHERE k.unsure = 1 AND k.source != 'user' AND p.end > ?
           ORDER BY p.start""",
        (now,),
    ).fetchall()
    out: dict[str, Unsure] = {}
    animated: dict[str, bool] = {}
    years: dict[str, set[int]] = {}
    for r in rows:
        k = r["key"]
        u = out.get(k)
        if u is None:
            u = out[k] = Unsure(
                key=k,
                kind=r["kind"],
                reason=r["reason"],
                title=clean(r["title"]),
                original=clean(r["original_title"] or r["title"]),
                year=r["p_year"],
                channel=r["channel"],
                next_start=r["start"],
                tv=(r["tv_id"], r["tv_name"], r["tv_year"]) if r["tv_id"] else None,
                movie=(r["movie_id"], r["movie_title"], r["movie_year"]) if r["movie_id"] else None,
                notified_at=r["notified_at"],
                pid=r["pid"],
            )
            animated[k] = bool(r["tv_animated"])
            years[k] = {y for y in (r["tv_year"], r["movie_year"]) if y}
        m = (r["end"] - r["start"]) // 60
        if m not in u.minutes:
            u.minutes.append(m)
        genres = json.loads(r["raw"] or "{}").get("genres") or []
        animated[k] = animated[k] or "animacion" in genres
        if r["p_year"]:
            years[k].add(r["p_year"])
    return [u for k, u in out.items() if animated[k] and (not years[k] or min(years[k]) < cutoff)]


def notify(
    conn: sqlite3.Connection,
    settings,
    now: int | None = None,
    send: Callable[[str], bool] | None = None,
) -> list[Unsure]:
    """One Telegram message for the close calls not announced yet. Returns them."""
    now = int(now or time.time())
    todo = [u for u in review(conn, settings.year_cutoff, now) if u.notified_at is None]
    if not todo:
        return []
    if send is None:
        from . import telegram

        def send(text: str) -> bool:
            return telegram.send(settings, text)

    try:
        sent = send(message(todo, settings))
    except Exception as e:  # noqa: BLE001
        log.warning("kinds: Telegram message failed: %s", e)
        return []
    if not sent:
        return []
    with conn:
        conn.executemany(
            "UPDATE programme_kinds SET notified_at = ? WHERE key = ?",
            [(now, u.key) for u in todo],
        )
    return todo


def message(items: list[Unsure], settings) -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .channels import BY_KEY

    tz = ZoneInfo(settings.tz)
    lines = ["Film or series? Not sure about these, so I went with a guess:"]
    for u in items:
        name = (
            u.title if normalize(u.original) == normalize(u.title) else f"{u.title} ({u.original})"
        )
        guess = "a film" if u.kind == "movie" else "a series"
        ch = BY_KEY[u.channel].name if u.channel in BY_KEY else u.channel
        day = datetime.fromtimestamp(u.next_start, tz).strftime("%a %d %b %H:%M")
        mins = "/".join(str(m) for m in sorted(u.minutes))
        line = (
            f"• {name}{f', {u.year}' if u.year else ''}: guessed {guess}. {ch}, {day}, {mins} min"
        )
        tmdb = []
        if u.movie:
            tmdb.append(f"film {u.movie[1]}{f' ({u.movie[2]})' if u.movie[2] else ''}")
        if u.tv:
            tmdb.append(f"show {u.tv[1]}{f' ({u.tv[2]})' if u.tv[2] else ''}")
        if tmdb:
            line += ". TMDB has the " + " and the ".join(tmdb)
        lines.append(line)
    lines.append(f"Decide on the Guide page: {settings.public_url.rstrip('/')}/guide#unsure")
    return "\n".join(lines)
