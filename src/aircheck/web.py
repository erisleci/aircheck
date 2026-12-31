"""The web UI (docs/ARCHITECTURE.md, "Web UI"): every page and form of the app.

Plain server-rendered pages with forms; JavaScript only adds to them. Anything slow (moving a
file through ingest again) becomes a job, so a page never waits on ffmpeg.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.templating import Jinja2Templates

from . import (
    db,
    jobs,
    media,
    nav,
    publish,
    reference,
    sources,
    storage,
    streams,
    tracker,
    trim,
    voice,
    watch,
    window,
)
from .ingest import Ingester, IngestError
from .listing import Queue, choice, local_url, paginate, query_of, with_query
from .matcher import Matcher, Query, search
from .normalize import fold, person_key
from .tmdb import is_tv_link, parse_tmdb_ref
from .wanted import label_key, why_not_wanted

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
STATIC_DIR = Path(__file__).parent / "static"


@lru_cache
def static_url(name: str) -> str:
    """A static file's address, which changes with its content so browsers never keep
    an old one."""
    digest = hashlib.sha256((STATIC_DIR / name).read_bytes()).hexdigest()[:10]
    return f"/static/{name}?v={digest}"


templates.env.globals.update(static_url=static_url, app_name=nav.APP_NAME, nav=nav)


SERIES_MSG = (
    "That's a TV series on TMDB. The app archives films only for now, so a series"
    " can't be matched yet; use Skip on the review page to set it aside."
)


def get_conn(request: Request) -> Iterator[sqlite3.Connection]:
    conn = db.connect(request.app.state.settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


Conn = Depends(get_conn)


def back(
    url: str, msg: str | None = None, *, error: bool = False, **params: object
) -> RedirectResponse:
    """Go to a page after a form, with what happened: done, or an error to look at."""
    msg = streams.scrub(msg) if msg else None
    level = "error" if msg and error else None
    return RedirectResponse(with_query(url, **params, msg=msg, level=level), status_code=303)


def _fmt_time(request: Request, ts: int | None) -> str:
    if not ts:
        return ""
    tz = ZoneInfo(request.app.state.settings.tz)
    d = datetime.fromtimestamp(ts, tz)
    now = datetime.now(tz)
    return d.strftime("%H:%M") if d.date() == now.date() else d.strftime("%d %b %H:%M")


def _size(n: int | float | None) -> str:
    if not n:
        return ""
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _duration(s: float | None) -> str:
    if not s:
        return ""
    m = round(s / 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def _rate(r: float | None) -> str:
    return f"{r / 1e6:.1f} MB/s" if r else ""


def _span(s: float | None) -> str:
    """Seconds as '45 s', '12 min', '3 h 05 min'."""
    if s is None:
        return ""
    s = max(0, int(s))
    if s < 60:
        return f"{s} s"
    m = round(s / 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


templates.env.filters["size"] = _size
templates.env.filters["duration"] = _duration
templates.env.filters["rate"] = _rate
templates.env.filters["span"] = _span
templates.env.filters["scrub"] = streams.scrub


def _channel(key: str) -> str:
    """The channel's name for its key."""
    from .channels import BY_KEY

    return BY_KEY[key].name if key in BY_KEY else key


def _clock(s: float | None) -> str:
    """Seconds into a file as h:mm:ss."""
    s = max(0, int(s or 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _parse_clock(v: str) -> float | None:
    """'1:02:03', '62:03' or '3723' as seconds."""
    v = (v or "").strip()
    if not v:
        return None
    try:
        parts = [float(x) for x in v.split(":")]
    except ValueError:
        return None
    if len(parts) > 3 or any(x < 0 for x in parts):
        return None
    total = 0.0
    for x in parts:
        total = total * 60 + x
    return total


def _mmss(s: float | None) -> str:
    """Seconds as m:ss, or h:mm:ss from 1 hour up."""
    s = max(0, int(s or 0))
    if s >= 3600:
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


templates.env.filters["clock"] = _clock
templates.env.filters["channel"] = _channel
templates.env.filters["mmss"] = _mmss


def counts(conn: sqlite3.Connection, year_cutoff: int) -> dict[str, int]:
    r = conn.execute(
        """SELECT
             (SELECT count(*) FROM copies WHERE title_id IS NULL) AS unsorted,
             (SELECT count(*) FROM site_items WHERE status = 'new' AND title_id IS NULL
                AND (year IS NULL OR year < :cutoff)) AS posts,
             (SELECT count(*) FROM jobs WHERE status = 'failed') AS failed,
             (SELECT count(*) FROM ref_titles WHERE kind = 'movie'
                AND match IN ('review', 'none')) AS refs,
             (SELECT count(DISTINCT c.title_id) FROM copies c JOIN titles t ON t.id = c.title_id
                WHERE t.kind = 'movie') AS films,
             (SELECT count(*) FROM copies WHERE needs_episode = 1) AS episodes,
             (SELECT count(*) FROM series_follow) AS following,
             (SELECT count(*) FROM recordings WHERE status = 'recording') AS recording,
             (SELECT count(*) FROM stream_watches
                WHERE enabled = 1 AND status = 'error') AS watch_errors,
             (SELECT count(*) FROM copies WHERE needs_trim = 1) AS trim,
             (SELECT count(*) FROM voice_predictions WHERE status = 'suggested')
               + (SELECT count(*) FROM voice_dub_checks WHERE status = 'suggested') AS voices,
             (SELECT count(*) FROM clips
                WHERE rendered_rev IS NOT NULL AND rendered_rev = revision) AS clips_ready""",
        {"cutoff": year_cutoff},
    ).fetchone()
    return {**dict(r), "review": r["unsorted"] + r["posts"] + r["refs"]}


def _here(request: Request) -> str:
    """The page's own address without an old message, for links and forms that return to it."""
    url = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    return with_query(url, msg=None, level=None)


def render(
    request: Request, conn: sqlite3.Connection, page: str, nav_path: str | None = None, **ctx
) -> HTMLResponse:
    """A page in the shell. nav_path: the page it belongs to, when its address doesn't say."""
    group, item = nav.find(nav_path or request.url.path)
    return templates.TemplateResponse(
        request,
        page,
        {
            "counts": counts(conn, request.app.state.settings.year_cutoff),
            "msg": request.query_params.get("msg"),
            "msg_error": request.query_params.get("level") == "error",
            # Dark unless this browser asked for light with the switch in the navigation.
            "light": request.cookies.get("theme") == "light",
            "page_url": _here(request),
            "nav_group": group,
            "nav_item": item,
            "when": lambda ts: _fmt_time(request, ts),
            "now_ts": int(time.time()),
            **ctx,
        },
    )


@router.post("/theme")
def theme(theme: str = Form(""), next: str = Form("/")):
    """Keep the light or dark choice in this browser. It comes back with every request, so
    a page is drawn in the right colours from the start."""
    r = back(local_url(next, "/"))
    value = "light" if theme == "light" else "dark"
    r.set_cookie("theme", value, max_age=5 * 365 * 86400, httponly=True, samesite="lax")
    return r


def display_title(t) -> str:
    return t["title_sq"] or t["title_en"] or t["original_title"] or "untitled"


def copy_name(c) -> str:
    """A copy on the Trim pages (c joined with its title as t_kind): a film by its
    title, an episode by its file ("Eckhart S01E01"), a recording waiting to be
    identified by its show and airing ("Eckhart, 2026-11-16 1750 Çufo")."""
    stem = Path(c["path"]).stem
    if not c["title_id"]:
        return stem
    if c["t_kind"] == "episode":
        return stem
    if c["t_kind"] == "show":
        return f"{display_title(c)}, {stem}"
    return display_title(c)


# ---- review queues ----------------------------------------------------------


@dataclass(frozen=True)
class ReviewQueue:
    """One of the queues worked through an item at a time (Matches, Trim, Episodes, Voices).
    An item's page carries the list it came from, so its filters and sort hold for what
    comes next; a decision goes on to the next item that still waits."""

    home: str  # the list
    size: int  # its rows on a page
    rows: Callable  # (conn, settings, the list's filters, keys to keep) -> [{key, waits, ...}]
    page: Callable[[str, str], str]  # the page of one item: (key, list address)
    done: Callable[[str], str] = lambda origin: origin  # where the end of the queue leads

    def holds(self, origin: str) -> bool:
        """Whether a way back leads to this queue rather than to, say, a film's page."""
        return urlsplit(origin).path == self.home

    def queue(self, conn, settings, origin: str, at: str | None = None, *keep: str) -> Queue:
        rows = self.rows(conn, settings, query_of(origin), {k for k in (at, *keep) if k})
        return Queue([(r["key"], r["waits"]) for r in rows], at)

    def place(self, conn, settings, origin: str, at: str) -> dict:
        """Whether an item waits, and its place in the queue its page was opened from:
        what's left, and the links to its neighbours and back to its row."""
        if not self.holds(origin):
            q = self.queue(conn, settings, self.home, at)
            return {"left": None, "waits": at in q.waiting, "then": "end", "list": origin}
        q = self.queue(conn, settings, origin, at)
        n = q.page_of(self.size)
        return {
            "left": q.left,
            "waits": at in q.waiting,
            "then": q.next or "end",  # an empty field would count as not sent
            "next": q.next and self.page(q.next, origin),
            "previous": q.previous and self.page(q.previous, origin),
            "list": with_query(origin, page=n if n > 1 else None) + f"#item-{at}",
        }


class Decision:
    """A decision on one item. Make it before changing anything, so the item's place in the
    queue is known, and end with go(). `then` comes only from an item's own page: the item
    after it when it was drawn. `was` says the item was still waiting then."""

    def __init__(
        self, request: Request, conn: sqlite3.Connection, review: ReviewQueue, origin: str,
        key: object, then: str | None, was: str = "",
    ):  # fmt: skip
        self.review, self.origin = review, origin
        self._queue = lambda *a: review.queue(conn, request.app.state.settings, origin, *a)
        steps = then is not None and review.holds(origin)
        then = None if then == "end" else then
        settings = request.app.state.settings
        before = review.queue(conn, settings, origin if steps else review.home, str(key), then)
        self.rest = before.rest(then) if steps else None
        # Decided meanwhile, in another tab or by a job: deciding again could undo that.
        self.stale = bool(was) and str(key) not in before.waiting

    def go(self, msg: str, *, error: bool = False) -> RedirectResponse:
        if self.rest is None:
            return back(self.origin, msg, error=error)
        q = self._queue()
        following = q.first(self.rest)
        if following:
            return back(self.review.page(following, self.origin), msg, error=error)
        if q.left:
            waits = "waits" if q.left == 1 else "wait"
            msg += f" That was the last one; {q.left} you passed over still {waits}."
        else:
            msg += " Nothing else is waiting."
        return back(self.review.done(self.origin), msg, error=error)

    def nothing_changed(self) -> RedirectResponse:
        return self.go("That one was dealt with meanwhile, so nothing changed.", error=True)


def _origin(back_to: str, default: str) -> str:
    """The page an item was opened from. A list's page number is dropped: the item says
    which page it's on."""
    return with_query(local_url(back_to, default), page=None).split("#")[0]


def _matches(q: str | None, *names: str | None) -> bool:
    return fold((q or "").strip()) in fold(" \n".join(n for n in names if n))


# ---- overview -------------------------------------------------------------

# Failed jobs by what they do, for one line on the overview.
_JOB_GROUPS = {
    "fetch": "download",
    "ingest": "filing", "refile": "filing", "relabel": "filing", "rename": "filing",
    "nfo": "filing", "trim": "trimming",
    "publish": "publishing", "publish_upload": "publishing", "publish_auto": "publishing",
    "voice_analyze": "voice analysis", "voice_enroll": "voice analysis",
    "voice_language": "voice analysis", "voice_backfill": "voice analysis",
    "clip_render": "clip studio", "clip_transcribe": "clip studio", "clip_inspect": "clip studio",
}  # fmt: skip


def _problems(
    conn: sqlite3.Connection, settings, failed_jobs: int, publishing: dict, now: int
) -> list[dict]:
    """What's broken or held back, worst first, each with the page that deals with it."""
    out: list[dict] = []

    def add(title: str, detail: str, url: str, n: int | None = None, icon: str = "error"):
        out.append({"title": title, "detail": detail, "url": url, "n": n, "icon": icon})

    try:
        low = [
            f"{d.free_gb:.0f} GB free on {name}"
            for name, path in (("media", settings.media_root), ("scratch", settings.scratch_root))
            if (d := storage.disk_status(path, settings.min_free_gb)).low
        ]
        if storage.missing_markers(settings):
            add("Library disk missing", "Nothing can be filed until it's back", "/jobs")
        if low:
            add("Insufficient space", " · ".join(low), "/downloads")
    except OSError:
        add("Disk status unavailable", "The media or scratch folder can't be read", "/jobs")
    if failed_jobs:
        groups: dict[str, int] = {}
        for type_, n in conn.execute(
            "SELECT type, count(*) FROM jobs WHERE status = 'failed' GROUP BY type"
        ):
            name = _JOB_GROUPS.get(type_, "other")
            groups[name] = groups.get(name, 0) + n
        detail = " · ".join(f"{n} {g}" for g, n in sorted(groups.items(), key=lambda x: -x[1]))
        add("Failed jobs", detail, "/downloads?status=failed#queue", failed_jobs)
    offline = [
        r[0]
        for r in conn.execute(
            """SELECT stream_name FROM stream_watches WHERE enabled = 1 AND status = 'error'
               ORDER BY id"""
        )
    ]
    if offline:
        add(
            f"Channel{'s' if len(offline) != 1 else ''} offline",
            ", ".join(offline), "/watch", len(offline),
        )  # fmt: skip
    failed = conn.execute(
        """SELECT p.title FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           WHERE r.status = 'failed' AND r.updated_at > ? ORDER BY r.updated_at DESC""",
        (now - 2 * 86400,),
    ).fetchall()
    if failed:
        titles = list(dict.fromkeys(r[0] for r in failed))
        more = f" and {len(titles) - 2} more" if len(titles) > 2 else ""
        add("Failed recordings", ", ".join(titles[:2]) + more, "/guide", len(failed))
    read = conn.execute("SELECT max(last_seen) FROM epg_programmes").fetchone()[0]
    if read and now - read > 2 * settings.epg_refresh_h * 3600:
        add("Guide out of date", f"Last read {_span(now - read)} ago", "/guide", icon="warn")
    if publishing["over_cap"]:
        add("Storage full", "Publishing waits for space", "/publish")
    if publishing["paused"]:
        add("Publishing paused", "Nothing is published until you resume it", "/publish",
            icon="pause")  # fmt: skip
    if window.paused(conn):
        add("Downloads paused", "Nothing downloads until you resume them", "/downloads",
            icon="pause")  # fmt: skip
    return out


def _slots(conn: sqlite3.Connection, status: str, limit: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT r.id, coalesce(r.rec_start, p.start) AS rec_start,
                  coalesce(r.rec_end, p.end) AS rec_end, p.title, p.channel, p.start, p.end,
                  coalesce(t.title_en, CASE p.kind WHEN 'movie' THEN k.movie_title
                                       ELSE k.tv_name END) AS title_en,
                  coalesce(t.year, p.year) AS year
           FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
           LEFT JOIN epg_matches m ON m.programme_id = p.id
           LEFT JOIN titles t ON t.id = coalesce(r.title_id, m.title_id)
           LEFT JOIN programme_kinds k ON k.key = p.show_key
           WHERE r.status = ? ORDER BY rec_start, r.id LIMIT ?""",
        (status, limit),
    ).fetchall()


def overview(request: Request, conn: sqlite3.Connection) -> HTMLResponse:
    """What is running, what's broken and what needs you, as of now. Read only."""
    from . import kinds
    from .channels import BY_KEY
    from .recorder import segments

    settings = request.app.state.settings
    now = int(time.time())
    today = datetime.fromtimestamp(now, ZoneInfo(settings.tz))
    n = counts(conn, settings.year_cutoff)
    publishing = publish.summary(conn, settings)

    live = []
    for r in _slots(conn, "recording", 20):
        size = sum(
            path.stat().st_size
            for s, path in segments(settings.captures_dir / r["channel"])
            if s >= r["rec_start"] - 90
        )
        length = max(1, r["rec_end"] - r["rec_start"])
        pct = max(0, min(100, round((now - r["rec_start"]) / length * 100)))
        live.append({"r": r, "size": size, "pct": pct})
    working = [
        {"j": j, "what": describe_job(conn, j)}
        for j in conn.execute(
            """SELECT j.*, s.title_sq, s.title_en, s.year FROM jobs j LEFT JOIN site_items s
                 ON j.type = 'fetch' AND s.id = json_extract(j.payload, '$.item_id')
               WHERE j.status = 'running' AND j.type NOT IN ('publish', 'publish_upload')
               ORDER BY j.started_at, j.id"""
        )
    ]

    stretches, first_gone = conn.execute(
        """SELECT count(*), min(u.started_at + w.keep_hours * 3600) FROM watch_unknowns u
           JOIN stream_watches w ON w.id = u.watch_id
           WHERE u.status = 'open' AND u.started_at + w.keep_hours * 3600 > ?""",
        (now,),
    ).fetchone()
    matches = [
        f"{n[key]} {name}{'s' if n[key] != 1 else ''}"
        for key, name in (("unsorted", "file"), ("posts", "post"), ("refs", "archive film"))
        if n[key]
    ]
    decisions = [
        ("Name unidentified films", "watch", "/watch#unknown", stretches,
         f"First one is gone at {_fmt_time(request, first_gone)}"),
        ("Match films", "search", "/review", n["review"], " · ".join(matches)),
        ("Trim recordings", "trim", "/trim", n["trim"], ""),
        ("Identify episodes", "episodes", "/episodes", n["episodes"], ""),
        ("Check voices", "voices", "/voice", n["voices"], ""),
        ("Film or series?", "guide", "/guide#unsure",
         len(kinds.review(conn, settings.year_cutoff, now)), ""),
    ]  # fmt: skip
    watching = conn.execute(
        """SELECT count(*) AS enabled, count(*) FILTER (WHERE status = 'streaming') AS streaming
           FROM stream_watches WHERE enabled = 1"""
    ).fetchone()
    return render(
        request, conn, "overview.html",
        counts=n,
        today=today,
        live=live,
        working=working,
        problems=_problems(conn, settings, n["failed"], publishing, now),
        decisions=[d for d in decisions if d[3]],
        upcoming=_slots(conn, "scheduled", 3),
        publishing=publishing,
        watching=watching,
        channel_names={k: c.name for k, c in BY_KEY.items()},
    )  # fmt: skip


@router.get("/", response_class=HTMLResponse)
def home(request: Request, conn: sqlite3.Connection = Conn):
    if "q" in request.query_params:  # the catalog lived here: keep its searches working
        return RedirectResponse(f"/catalog?{request.url.query}", status_code=302)
    return overview(request, conn)


# ---- catalog --------------------------------------------------------------

CATALOG_SIZE = 40
HEALTH_FILTERS = {"all": "All health", "ok": "Healthy", "suspect": "Check", "bad": "Bad"}
CATALOG_SORTS = {"title": "Title A–Z", "newest": "Newest", "year": "Year"}
_HEALTH_RANK = {"ok": 0, "suspect": 1, "bad": 2}


@router.get("/catalog", response_class=HTMLResponse)
def catalog(
    request: Request,
    q: str = "",
    health: str = "all",
    studio: str = "",
    sort: str = "title",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    health = choice(health, HEALTH_FILTERS)
    sort = choice(sort, CATALOG_SORTS)
    studios = [
        r[0]
        for r in conn.execute(
            """SELECT DISTINCT c.dub_label FROM copies c JOIN titles t ON t.id = c.title_id
               WHERE t.kind = 'movie' ORDER BY c.dub_label = 'unknown', fold(c.dub_label)"""
        )
    ]
    studio = studio if studio in studios else ""
    # A film is listed when one copy of it fits every filter; its row opens that copy.
    fits = "c.title_id IS NOT NULL"
    args: dict[str, object] = {}
    if health != "all":
        fits += " AND c.health = :health"
        args["health"] = health
    if studio:
        fits += " AND c.dub_label = :studio"
        args["studio"] = studio
    where = f"t.kind = 'movie' AND t.id IN (SELECT c.title_id FROM copies c WHERE {fits})"
    if q.strip():
        where += """ AND (instr(fold(t.title_sq), :q) OR instr(fold(t.title_en), :q)
                          OR instr(fold(t.original_title), :q))"""
        args["q"] = fold(q.strip())
    total = conn.execute(f"SELECT count(*) FROM titles t WHERE {where}", args).fetchone()[0]
    pages = paginate(total, CATALOG_SIZE, page, _here(request))
    name = "fold(coalesce(t.title_sq, t.title_en, t.original_title))"
    order = {
        "title": name,
        "newest": "(SELECT max(added_at) FROM copies c WHERE c.title_id = t.id) DESC",
        "year": f"t.year IS NULL, t.year, {name}",
    }[sort]
    titles = conn.execute(
        f"""SELECT t.*, (SELECT min(c.id) FROM copies c
                    WHERE c.title_id = t.id AND {fits}) AS copy_id,
                   EXISTS (SELECT 1 FROM want_other_dub w WHERE w.title_id = t.id) AS other_dub
            FROM titles t WHERE {where} ORDER BY {order}, t.id LIMIT :size OFFSET :offset""",
        {**args, "size": pages.size, "offset": pages.offset},
    ).fetchall()
    copies: dict[int, list] = {}
    for c in conn.execute(
        f"""SELECT * FROM copies WHERE title_id IN ({",".join("?" * len(titles))})
            ORDER BY id""",
        [t["id"] for t in titles],
    ):
        copies.setdefault(c["title_id"], []).append(c)
    films = [
        {
            "t": t,
            "name": display_title(t),
            "copies": copies[t["id"]],
            "shown": next(c for c in copies[t["id"]] if c["id"] == t["copy_id"]),
            "health": max(
                (c["health"] for c in copies[t["id"]]), key=lambda h: _HEALTH_RANK.get(h, 0)
            ),
        }
        for t in titles
    ]
    return render(
        request, conn, "catalog.html",
        films=films, pages=pages, q=q, health=health, studio=studio, sort=sort,
        studios=studios, healths=HEALTH_FILTERS, sorts=CATALOG_SORTS,
        filtered=bool(q.strip() or health != "all" or studio),
    )  # fmt: skip


@router.get("/copies/{copy_id}", response_class=HTMLResponse)
def copy_page(
    request: Request, copy_id: int, back_to: str = "", conn: sqlite3.Connection = Conn
):
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        raise HTTPException(404, "no such copy")
    t = None
    other_dub = False
    siblings: list[sqlite3.Row] = []
    episodes: list[sqlite3.Row] = []
    home = "/review"  # where a copy without a film is dealt with
    if c["title_id"] is not None:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
        other_dub = bool(
            conn.execute(
                "SELECT 1 FROM want_other_dub WHERE title_id = ?", (c["title_id"],)
            ).fetchone()
        )
        if t["kind"] == "movie":
            home = "/catalog"
            siblings = conn.execute(
                "SELECT * FROM copies WHERE title_id = ? AND id <> ? ORDER BY id",
                (t["id"], copy_id),
            ).fetchall()
        else:
            home = f"/shows/{t['parent_id'] or t['id']}"
            episodes = conn.execute(
                """SELECT t.* FROM copy_episodes ce JOIN titles t ON t.id = ce.title_id
                   WHERE ce.copy_id = ? ORDER BY t.season, t.episode""",
                (copy_id,),
            ).fetchall()
    origin = local_url(back_to, home)
    pending = conn.execute(
        """SELECT * FROM jobs WHERE status IN ('queued', 'running')
           AND type IN ('refile', 'relabel') AND json_extract(payload, '$.copy_id') = ?""",
        (copy_id,),
    ).fetchone()
    voice_pending = conn.execute(
        """SELECT * FROM jobs WHERE status IN ('queued', 'running')
           AND type = 'voice_analyze' AND json_extract(payload, '$.copy_id') = ?""",
        (copy_id,),
    ).fetchone()
    return render(
        request,
        conn,
        "copy.html",
        nav_path=urlsplit(home).path,
        c=c,
        t=t,
        name=display_title(t) if t else Path(c["path"]).stem,
        notes=json.loads(c["health_notes"]) if c["health_notes"] else [],
        lang=json.loads(c["lang_check"]) if c["lang_check"] else None,
        other_dub=other_dub,
        siblings=siblings,
        episodes=episodes,
        origin=origin,
        origin_name=_page_name(origin),
        here=with_query(f"/copies/{copy_id}", back_to=origin if origin != home else None),
        pending=pending,
        voice=voice.copy_voice_info(conn, copy_id),
        voice_pending=voice_pending,
        on_disk=Path(c["path"]).exists(),
    )


def _page_name(url: str) -> str:
    """What a link back to one of the app's pages is called."""
    path = urlsplit(url).path
    if path.startswith("/copies/"):
        return "Film details"
    _, item = nav.find(path)
    return item.label if item else nav.HOME.label


@router.post("/copies/{copy_id}/label")
def copy_label(
    request: Request,
    copy_id: int,
    label: str = Form(""),
    next: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    to = local_url(next, f"/copies/{copy_id}")
    ing = Ingester(request.app.state.settings, conn, Matcher(conn, None), None, refresh=None)
    try:
        ing.relabel(copy_id, label)
    except IngestError as e:
        return back(to, str(e), error=True)
    refresh = request.app.state.refresh
    if refresh:
        refresh()
    return back(to, f"Label saved: {label}." if label else "Label saved.")


@router.post("/copies/{copy_id}/delete")
def copy_delete(
    request: Request, copy_id: int, back_to: str = Form(""), conn: sqlite3.Connection = Conn
):
    to = local_url(back_to, "/catalog")
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        return back(to, "Already deleted.")
    t = None
    if c["title_id"] is not None:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
    name = display_title(t) if t else Path(c["path"]).stem
    ing = Ingester(request.app.state.settings, conn, Matcher(conn, None), None, refresh=None)
    try:
        ing.delete_copy(copy_id)
    except IngestError as e:
        return back(f"/copies/{copy_id}", str(e), error=True, back_to=back_to or None)
    refresh = request.app.state.refresh
    if refresh:
        refresh()
    return back(to, f"Deleted {name}. The file is in trash/ if you want it back.")


@router.post("/titles/{title_id}/other-dub")
def other_dub(
    title_id: int,
    want: str = Form(""),
    next: str = Form("/catalog"),
    conn: sqlite3.Connection = Conn,
):
    with conn:
        if want:
            conn.execute("INSERT OR IGNORE INTO want_other_dub (title_id) VALUES (?)", (title_id,))
        else:
            conn.execute("DELETE FROM want_other_dub WHERE title_id = ?", (title_id,))
    msg = (
        "Marked: another dub of this film is wanted."
        if want
        else "Another dub is no longer wanted."
    )
    return back(local_url(next, "/catalog"), msg)


# ---- review ---------------------------------------------------------------


REVIEW_SIZE = 20
REVIEW_GROUPS = {
    "all": "All matches", "copy": "Unsorted files", "site": "Site posts", "ref": "Archive films",
}  # fmt: skip
REVIEW_SORTS = {"source": "By source", "title": "Title A–Z", "year": "Year"}


def _review_rows(conn, settings, args: dict, keep: set[str] = frozenset()) -> list[dict]:
    """What the matcher wasn't sure about: files, then site posts, then archive films."""
    group = choice(args.get("group"), REVIEW_GROUPS)
    sort = choice(args.get("sort"), REVIEW_SORTS)
    kept: dict[str, list[int]] = {"copy": [], "site": [], "ref": []}
    for k in keep:
        kind, _, n = k.partition("-")
        if kind in kept and n.isdigit():
            kept[kind].append(int(n))
    out: list[dict] = []

    def add(kind: str, row, title: str, other: str | None, year, candidates, busy=False):
        key = f"{kind}-{row['id']}"
        fits = group in ("all", kind) and _matches(args.get("q"), title, other)
        if (row["open"] and fits) or key in keep:
            out.append({
                "key": key, "kind": kind, "row": row, "title": title, "year": year,
                "other": other if other != title else None, "candidates": candidates[:4],
                "busy": busy, "waits": bool(row["open"] and fits and not busy),
            })  # fmt: skip

    def rows(kind: str, table: str, is_open: str, order: str, *params):
        ids = kept[kind]
        return conn.execute(
            f"""SELECT *, coalesce({is_open}, 0) AS open FROM {table}
                WHERE open OR id IN ({",".join("?" * len(ids))}) ORDER BY {order}, id""",
            (*params, *ids),
        )

    filing = {
        r[0]
        for r in conn.execute(
            """SELECT json_extract(payload, '$.copy_id') FROM jobs
               WHERE status IN ('queued', 'running') AND type = 'refile'"""
        )
    }
    for c in rows("copy", "copies", "title_id IS NULL", "id"):
        r = json.loads(c["review"]) if c["review"] else {}
        h = r.get("hints", {})
        other = " · ".join(dict.fromkeys(x for x in (h.get("title_sq"), h.get("title_en")) if x))
        add(
            "copy", c, Path(c["path"]).name, other, h.get("year"),
            r.get("candidates", []), c["id"] in filing,
        )  # fmt: skip
    # A post from the cutoff year on can't be wanted, so it isn't worth matching by hand.
    for p in rows(
        "site", "site_items",
        "status = 'new' AND title_id IS NULL AND (year IS NULL OR year < ?)",
        "year, title_sq", settings.year_cutoff,
    ):  # fmt: skip
        add("site", p, p["title_sq"] or p["title_en"] or "untitled", p["title_en"], p["year"], [])
    for r in rows(
        "ref", "ref_titles", "kind = 'movie' AND match IN ('review', 'none')",
        "animated DESC, year, title_en",
    ):  # fmt: skip
        add(
            "ref", r, r["title_sq"] or r["title_en"] or "untitled", r["title_en"], r["year"],
            json.loads(r["candidates"] or "[]"),
        )  # fmt: skip
    if sort == "title":
        out.sort(key=lambda x: fold(x["title"]))
    elif sort == "year":
        out.sort(key=lambda x: (x["year"] is None, x["year"], fold(x["title"])))
    return out


MATCHES = ReviewQueue(
    "/review", REVIEW_SIZE, _review_rows,
    lambda key, origin: with_query(f"/match/{key.replace('-', '/')}", back_to=origin),
)  # fmt: skip


@router.get("/review", response_class=HTMLResponse)
def review(request: Request, page: str = "", conn: sqlite3.Connection = Conn):
    args = dict(request.query_params)
    rows = _review_rows(conn, request.app.state.settings, args)
    pages = paginate(len(rows), REVIEW_SIZE, page, _here(request))
    origin = _origin(pages.here, "/review")
    waiting = [x for x in rows if x["waits"]]
    shown = rows[pages.offset : pages.offset + pages.size]
    for x in shown:
        x["url"] = MATCHES.page(x["key"], origin)
    return render(
        request, conn, "review.html",
        rows=shown, pages=pages, here=pages.here, left=len(waiting),
        first=waiting and MATCHES.page(waiting[0]["key"], origin),
        q=args.get("q", ""), group=choice(args.get("group"), REVIEW_GROUPS),
        sort=choice(args.get("sort"), REVIEW_SORTS), groups=REVIEW_GROUPS, sorts=REVIEW_SORTS,
        filtered=bool(args.get("q", "").strip() or args.get("group", "all") != "all"),
    )  # fmt: skip


def _target(conn: sqlite3.Connection, kind: str, item_id: int):
    if kind == "site":
        row = conn.execute("SELECT * FROM site_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such post")
        q = Query(
            title_sq=row["title_sq"],
            title_en=row["title_en"],
            year=row["year"],
            source=f"site:{row['site']}",
        )
        return row, q, row["title_en"] or row["title_sq"] or ""
    if kind == "copy":
        row = conn.execute("SELECT * FROM copies WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such copy")
        h = (json.loads(row["review"]) if row["review"] else {}).get("hints", {})
        q = Query(
            title_sq=h.get("title_sq"),
            title_en=h.get("title_en"),
            original_title=h.get("original_title"),
            year=h.get("year"),
            source=h.get("source_kind") or row["source_kind"],
        )
        default = h.get("title_en") or h.get("title_sq") or h.get("original_title")
        if not default and row["title_id"]:
            t = conn.execute("SELECT * FROM titles WHERE id = ?", (row["title_id"],)).fetchone()
            default = t["title_en"] or t["original_title"]
        return row, q, default or Path(row["path"]).stem
    if kind == "ref":
        row = conn.execute("SELECT * FROM ref_titles WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such archive title")
        q = Query(
            title_sq=row["title_sq"],
            title_en=row["title_en"],
            original_title=row["original_title"],
            year=row["year"],
            source=f"site:{row['source']}",
        )
        return row, q, row["title_en"] or row["title_sq"] or ""
    raise HTTPException(404, "unknown kind")


def _match_origin(kind: str, row, back_to: str) -> str:
    """Where a match was asked for: the queue, unless the item has a page of its own."""
    home = "/review"
    if kind == "ref":
        home = f"/archive/{row['id']}"
    elif kind == "copy" and row["title_id"] is not None:
        home = f"/copies/{row['id']}"
    return _origin(back_to, home)


@router.get("/match/{kind}/{item_id}", response_class=HTMLResponse)
def match_page(
    request: Request,
    kind: str,
    item_id: int,
    q: str | None = None,
    year: str | None = None,
    back_to: str = "",
    conn: sqlite3.Connection = Conn,
):
    row, query, default = _target(conn, kind, item_id)
    settings = request.app.state.settings
    origin = _match_origin(kind, row, back_to)
    key = f"{kind}-{item_id}"
    item = next(x for x in _review_rows(conn, settings, {}, {key}) if x["key"] == key)
    text = (q if q is not None else default).strip()
    # The year box starts with the source's year; an empty box searches without one.
    if year is None:
        year_n = query.year
    else:
        year_n = int(year) if year.strip().isdigit() else None
    tmdb = request.app.state.tmdb
    results, error = [], None
    ref = parse_tmdb_ref(text)
    if is_tv_link(text):
        error = SERIES_MSG
    elif text and tmdb is None:
        error = "TMDB_API_KEY is not set, so films can't be looked up."
    elif text:
        if ref is not None:
            # An ID, "10681-wall-e" or a TMDB link: show that film to confirm.
            try:
                results.append(tmdb.movie_details(ref))
            except Exception as e:  # noqa: BLE001
                error = f"No TMDB film with ID {ref} ({e.__class__.__name__})."
        if ref is None or text.isdigit():
            # A bare number may also be a title ("1917"): search it too.
            error = None if results else error
            seen = {m.tmdb_id for m in results}
            found = []
            failed: list[str] = []
            for lang in ("en-US", "sq-AL"):
                for m in search(tmdb, text, lang, year_n, failed):
                    if m.tmdb_id not in seen:
                        seen.add(m.tmdb_id)
                        found.append(m)
            if year_n:
                # Films from around the source's year first, then TMDB's order.
                found.sort(key=lambda m: m.year is None or abs(m.year - year_n) > 1)
            results = (results + found)[:12]
            if failed and not results:
                error = "TMDB didn't answer, so nothing could be looked up. Try again."
    return render(
        request, conn, "match.html",
        kind=kind, row=row, item=item, text=text, year=year_n, results=results, error=error,
        can_search=tmdb is not None, origin=origin, origin_name=_page_name(origin),
        place=MATCHES.place(conn, settings, origin, key),
    )  # fmt: skip


@router.post("/match/{kind}/{item_id}")
def match_pick(
    request: Request,
    kind: str,
    item_id: int,
    tmdb_id: str = Form(...),
    back_to: str = Form(""),
    then: str | None = Form(None),
    was: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    row, query, _ = _target(conn, kind, item_id)
    origin = _match_origin(kind, row, back_to)
    if then is None:  # picked in the list: back to the same page of it
        origin = local_url(back_to, origin)
    here = with_query(f"/match/{kind}/{item_id}", back_to=origin if back_to else None)
    if is_tv_link(tmdb_id):
        return back(here, SERIES_MSG, error=True)
    ref = parse_tmdb_ref(tmdb_id)
    if ref is None:
        return back(
            here,
            f"{tmdb_id.strip()!r} isn't a TMDB ID. Use the number, e.g. 10681, or the film's link.",
            error=True,
        )
    step = Decision(request, conn, MATCHES, origin, f"{kind}-{item_id}", then, was)
    if step.stale:
        return step.nothing_changed()
    tmdb_id = ref
    settings = request.app.state.settings
    matcher = Matcher(conn, request.app.state.tmdb)
    try:
        title_id = matcher.confirm(query, tmdb_id=tmdb_id)
    except Exception as e:  # noqa: BLE001
        return back(here, f"Could not load TMDB film {tmdb_id}: {e}", error=True)
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (title_id,)).fetchone()
    name = f"{display_title(t)} ({t['year']})" if t["year"] else display_title(t)

    if kind == "ref":
        reference.confirm(conn, item_id, title_id)
        jobs.enqueue(conn, "nfo", {"title_id": title_id})
        return step.go(f"Matched to {name}.")

    if kind == "copy":
        jobs.enqueue(conn, "refile", {"copy_id": item_id, "tmdb_id": tmdb_id})
        return step.go(f"Filing it as {name}. It moves in a minute or two.")

    with conn:
        conn.execute("UPDATE site_items SET title_id = ? WHERE id = ?", (title_id, item_id))
    reason = why_not_wanted(
        conn, title_id, year_cutoff=settings.year_cutoff, dub_label=row["dub_label"]
    )
    if not sources.can_fetch(row["site"]):
        with conn:
            conn.execute("UPDATE site_items SET status = 'missing' WHERE id = ?", (item_id,))
        if reason is None:
            return step.go(
                f"Matched to {name}. {row['site']} can't be downloaded from yet,"
                " so it's on the Missing page.",
            )
        return step.go(f"Matched to {name}. Not wanted: {reason}.")
    if reason is None:
        sources.queue(conn, item_id)
        return step.go(f"Matched to {name} and queued for tonight's downloads.")
    return step.go(f"Matched to {name}. Not downloading it: {reason}.")


def _match_skip(request, conn, kind: str, item_id: int, sql: str, msg: str, back_to, then, was):
    origin = (local_url if then is None else _origin)(back_to, "/review")
    step = Decision(request, conn, MATCHES, origin, f"{kind}-{item_id}", then, was)
    if step.stale:
        return step.nothing_changed()
    with conn:
        conn.execute(sql, (item_id,))
    return step.go(msg)


@router.post("/ref/{ref_id}/skip")
def ref_skip(
    request: Request, ref_id: int, back_to: str = Form(""), then: str | None = Form(None),
    was: str = Form(""), conn: sqlite3.Connection = Conn,
):  # fmt: skip
    sql = "UPDATE ref_titles SET match = 'skipped' WHERE id = ?"
    return _match_skip(request, conn, "ref", ref_id, sql, "Set aside.", back_to, then, was)


@router.post("/site/{item_id}/skip")
def site_skip(
    request: Request, item_id: int, back_to: str = Form(""), then: str | None = Form(None),
    was: str = Form(""), conn: sqlite3.Connection = Conn,
):  # fmt: skip
    sql = "UPDATE site_items SET status = 'skipped' WHERE id = ?"
    return _match_skip(request, conn, "site", item_id, sql, "Skipped.", back_to, then, was)


# ---- downloads and jobs ---------------------------------------------------


def _film_name(conn: sqlite3.Connection, title_id) -> str | None:
    t = conn.execute(
        "SELECT title_sq, title_en, year FROM titles WHERE id = ?", (title_id,)
    ).fetchone()
    if t is None:
        return None
    name = t["title_sq"] or t["title_en"] or f"film {title_id}"
    return f"{name} ({t['year']})" if t["year"] else name


def _copy_name_year(conn: sqlite3.Connection, copy_id) -> str:
    c = conn.execute("SELECT title_id, path FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        return f"copy {copy_id}"
    return _film_name(conn, c["title_id"]) or Path(c["path"]).name


# Every type of job: its name, and the word for it while it runs. The two steps of
# publishing are one kind in the filter.
JOB_KINDS = {
    "fetch": ("Download", "Downloading"),
    "ingest": ("File into the library", "Filing"),
    "refile": ("File under another film", "Filing"),
    "relabel": ("Change dub label", "Relabeling"),
    "rename": ("Rename folders", "Renaming"),
    "nfo": ("Metadata", "Writing"),
    "check": ("Health check", "Checking"),
    "autotrim": ("Automatic trim", "Checking"),
    "trim": ("Trim", "Trimming"),
    "publish": ("Publish", "Encoding"),
    "publish_upload": ("Publish", "Uploading"),
    "publish_auto": ("Overnight publish", "Checking"),
    "clip_render": ("Clip render", "Rendering"),
    "clip_transcribe": ("Clip captions", "Transcribing"),
    "clip_inspect": ("Scene inspect", "Inspecting"),
    "voice_analyze": ("Voice analysis", "Analyzing"),
    "voice_backfill": ("Voice analysis of all films", "Analyzing"),
    "voice_enroll": ("Voice enrollment", "Enrolling"),
    "voice_language": ("Voice language check", "Analyzing"),
    "epg": ("TV guide", "Reading"),
    "cleanup": ("Cleanup", "Cleaning up"),
}


def describe_job(conn: sqlite3.Connection, j) -> str:
    """A job in words. A fetch job's row has its site post's titles joined in."""
    p = json.loads(j["payload"])
    t = j["type"]
    if t == "fetch":
        name = j["title_sq"] or j["title_en"] or f"post {p.get('item_id')}"
        return f"{name} ({j['year']})" if j["year"] else name
    if t == "ingest":
        name = Path(p.get("path", "")).name
        # A download is named after its site post's id (feed:42 -> feed-42).
        stem = Path(name).stem.split(".")[0]
        s = conn.execute(
            """SELECT title_sq, title_en, year FROM site_items
               WHERE replace(external_id, ':', '-') = ? LIMIT 1""",
            (stem,),
        ).fetchone()
        if s and (s["title_sq"] or s["title_en"]):
            label = s["title_sq"] or s["title_en"]
            return f"{label} ({s['year']})" if s["year"] else label
        return name
    if t in ("refile", "relabel"):
        return _copy_name_year(conn, p.get("copy_id"))
    if t == "trim":
        return f"Cut {_copy_name_year(conn, p.get('copy_id'))}"
    if t == "nfo":
        return f"Metadata for {_film_name(conn, p.get('title_id')) or 'a film'}"
    if t == "epg":
        return "Read the TV guide"
    if t == "cleanup":
        return "Clean up old files"
    if t == "rename":
        return "Rename film folders"
    if t == "voice_analyze":
        return f"Analyze voices in {_copy_name_year(conn, p.get('copy_id'))}"
    if t == "voice_enroll":
        return "Enroll voiceprints & score films"
    if t == "voice_language":
        return "Find English songs among the voices"
    if t == "voice_backfill":
        return "Analyze missing films' voices"
    if t == "publish":
        return f"Publish {_copy_name_year(conn, p.get('copy_id'))}"
    if t == "publish_upload":
        return f"Upload {_copy_name_year(conn, p.get('copy_id'))}"
    if t == "publish_auto":
        return "Overnight auto-publish check"
    if t in ("clip_render", "clip_transcribe"):
        cid = p.get("clip_id")
        crow = conn.execute("SELECT name, source_title FROM clips WHERE id = ?", (cid,)).fetchone()
        label = (crow["name"] or crow["source_title"]) if crow else f"clip #{cid}"
        return f"Render clip: {label}" if t == "clip_render" else f"Transcribe clip: {label}"
    if t == "clip_inspect":
        return f"Inspect scene in {_copy_name_year(conn, p.get('copy_id'))}"
    name = JOB_KINDS.get(t, (t,))[0]
    return f"{name}: {_copy_name_year(conn, p['copy_id'])}" if p.get("copy_id") else name


DOWNLOADS_SIZE = 30
HISTORY_SIZE = 40
JOB_STATES = {
    "all": "All", "failed": "Failed", "queued": "Queued", "running": "Running",
    "finished": "Finished",
}  # fmt: skip
JOB_SORTS = {"status": "By status", "newest": "Newest"}
RESULTS = {
    "all": "All results", "downloaded": "Downloaded", "filed": "Filed",
    "missing": "No direct video", "failed": "Failed", "skipped": "Skipped",
}  # fmt: skip
HISTORY_SORTS = {"newest": "Newest", "size": "Largest"}


def _job_progress(j) -> str:
    """How far a running job says it is."""
    p = json.loads(j["progress"] or "{}")
    if p.get("pct") is not None:
        return f"{p['pct']:.0f}%"
    return f"{100 * p['done'] / p['total']:.0f}%" if p.get("done") and p.get("total") else ""


@router.get("/downloads", response_class=HTMLResponse)
def downloads(
    request: Request,
    status: str = "all",
    type: str = "",  # noqa: A002
    q: str = "",
    sort: str = "status",
    page: str = "",
    history_q: str = "",
    result: str = "all",
    history_sort: str = "newest",
    history_page: str = "",
    conn: sqlite3.Connection = Conn,
):
    here = _here(request)
    status, sort = choice(status, JOB_STATES), choice(sort, JOB_SORTS)
    live = _tracker_ctx(request, conn)
    stored = [r[0] for r in conn.execute("SELECT DISTINCT type FROM jobs ORDER BY type")]
    types = {"": "All jobs"} | {
        t: JOB_KINDS.get(t, (t,))[0] for t in stored if t != "publish_upload"
    }
    type = choice(type, types)  # noqa: A001
    where, args = ["j.status IN ('running', 'failed', 'queued')"], []
    if status == "finished":
        # The app's own repeating jobs (guide, cleanup) aren't news.
        where = [
            "j.status IN ('done', 'cancelled')",
            "coalesce(json_extract(j.payload, '$.repeat'), 0) = 0",
        ]
    elif status != "all":
        where, args = ["j.status = ?"], [status]
    elif not (q.strip() or type) and live["tr"].now:
        # What stands under Now isn't listed a second time.
        ids = [n["job"] for n in live["tr"].now]
        where.append(f"j.id NOT IN ({','.join('?' * len(ids))})")
        args += ids
    if type:
        kinds = ["publish", "publish_upload"] if type == "publish" else [type]
        where.append(f"j.type IN ({','.join('?' * len(kinds))})")
        args += kinds
    order = "j.updated_at DESC, j.id DESC"
    if status != "finished" and sort == "status":
        order = """CASE j.status WHEN 'running' THEN 0 WHEN 'failed' THEN 1 ELSE 2 END,
                   CASE j.type WHEN 'fetch' THEN 1 ELSE 0 END, j.run_after, j.id"""
    sql = f"""FROM jobs j LEFT JOIN site_items s
                ON j.type = 'fetch' AND s.id = json_extract(j.payload, '$.item_id')
              WHERE {" AND ".join(where)}"""
    cols = "SELECT j.*, s.title_sq, s.title_en, s.year, s.url"
    if q.strip():  # a job's name is put together here, not stored
        found = [
            (j, what)
            for j in conn.execute(f"{cols} {sql} ORDER BY {order}", args)
            if _matches(q, what := describe_job(conn, j))
        ]
        pages = paginate(len(found), DOWNLOADS_SIZE, page, here)
        rows = found[pages.offset : pages.offset + pages.size]
    else:
        total = conn.execute(f"SELECT count(*) {sql}", args).fetchone()[0]
        pages = paginate(total, DOWNLOADS_SIZE, page, here)
        rows = [
            (j, describe_job(conn, j))
            for j in conn.execute(
                f"{cols} {sql} ORDER BY {order} LIMIT ? OFFSET ?",
                [*args, pages.size, pages.offset],
            )
        ]
    tally = dict(
        conn.execute(
            """SELECT status, count(*) FROM jobs WHERE status IN ('running', 'failed', 'queued')
               GROUP BY status"""
        ).fetchall()
    )
    result, history_sort = choice(result, RESULTS), choice(history_sort, HISTORY_SORTS)
    history = [
        h
        for h in tracker.history(conn)
        if (result == "all" or h["result"] == result) and _matches(history_q, *h["names"])
    ]
    if history_sort == "size":
        history.sort(key=lambda h: -(h["bytes"] or 0))
    history_pages = paginate(len(history), HISTORY_SIZE, history_page, here, "history_page")
    waiting = conn.execute(
        "SELECT count(*) FROM jobs WHERE type = 'fetch' AND status = 'queued'"
    ).fetchone()[0]
    return render(
        request, conn, "downloads.html",
        jobs=[
            {
                "j": j, "what": what, "kind": JOB_KINDS.get(j["type"], (j["type"], "Running")),
                "progress": _job_progress(j) if j["status"] == "running" else "",
                "repeats": bool(json.loads(j["payload"]).get("repeat")),
            }
            for j, what in rows
        ],
        pages=pages, here=here, q=q, status=status, type=type, types=types, sort=sort,
        sorts=JOB_SORTS,
        tab=with_query(here, status=status if status != "all" else None, page=None) + "#queue",
        clear=with_query(here, q=None, type=None, sort=None, page=None) + "#queue",
        history_clear=with_query(here, history_q=None, result=None, history_page=None)
        + "#history",
        tabs=[
            (
                f"{name} · {tally[k]}" if tally.get(k) else name,
                with_query(here, status=k if k != "all" else None, page=None) + "#queue",
            )
            for k, name in JOB_STATES.items()
        ],
        history=history[history_pages.offset : history_pages.offset + history_pages.size],
        history_pages=history_pages, history_q=history_q, result=result, results=RESULTS,
        history_sort=history_sort, history_sorts=HISTORY_SORTS,
        history_open=any(k in request.query_params
                         for k in ("history_q", "result", "history_sort", "history_page")),
        waiting=waiting,
        downloading=any(n["kind"] == "download" for n in live["tr"].now),
        **live,
    )  # fmt: skip


@router.post("/downloads/{action}")
def downloads_action(action: str, back_to: str = Form(""), conn: sqlite3.Connection = Conn):
    to = local_url(back_to, "/downloads")
    if action == "pause":
        window.pause(conn)
        return back(to, "Downloads paused. The running one stops in a few seconds.")
    if action == "resume":
        window.resume(conn)
        return back(to, "Downloads resumed.")
    if action == "now":
        with conn:
            n = conn.execute(
                """UPDATE jobs SET payload = json_set(payload, '$.now', json('true')),
                       run_after = unixepoch(), updated_at = unixepoch()
                   WHERE type = 'fetch' AND status = 'queued'"""
            ).rowcount
        return back(to, f"Downloading all {n} now, outside the night window.")
    raise HTTPException(404, f"no action {action}")


def _scheduled(settings) -> list[tuple[str, str, str, str]]:
    """The app's own jobs, as (type, name, what it does, how often)."""
    return [
        ("epg", "TV guide",
         "Reads the channel list and XMLTV guide, schedules recordings of wanted films and"
         " followed shows, and announces new old animated shows.",
         f"every {settings.epg_refresh_h} h"),
        ("cleanup", "Cleanup",
         "Removes old test clips from before recordings, and repeat recordings after"
         f" {settings.series_repeat_keep_d} days.", "every 12 h"),
        ("rename", "Rename folders",
         "Renames film folders filed under an older naming.", "when the app starts"),
        ("voice_enroll", "Voice enrollment",
         "Builds actor voiceprints from known films and scores analyzed copies.",
         "every 24 h"),
        ("voice_backfill", "Voice analysis",
         "Diarizes and embeds unanalyzed movie copies, then re-enrolls and scores.",
         "on demand"),
        ("publish_auto", "Overnight publish",
         "Queues the next unpublished copy during the publish window when auto-publish is on.",
         "every 10 min"),
    ]  # fmt: skip


RUNS_SIZE = 30
RUN_STATES = {
    "all": "All results", "done": "Done", "running": "Running", "failed": "Failed",
    "cancelled": "Cancelled",
}  # fmt: skip
RUN_SORTS = {"newest": "Newest", "duration": "Longest"}


@router.get("/jobs", response_class=HTMLResponse)
def jobs_page(
    request: Request,
    type: str = "",  # noqa: A002
    status: str = "all",
    sort: str = "newest",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    sched = _scheduled(request.app.state.settings)
    names = {t: name for t, name, _, _ in sched}
    items = []
    for t, name, what, every in sched:
        current = conn.execute(
            """SELECT * FROM jobs WHERE type = ? AND status IN ('running', 'queued')
               ORDER BY status = 'running' DESC, run_after, id LIMIT 1""",
            (t,),
        ).fetchone()
        last = conn.execute(
            """SELECT * FROM jobs WHERE type = ? AND status IN ('done', 'failed')
               AND started_at IS NOT NULL ORDER BY started_at DESC, id DESC LIMIT 1""",
            (t,),
        ).fetchone()
        progress = json.loads(current["progress"]) if current and current["progress"] else None
        items.append(
            {"type": t, "name": name, "what": what, "every": every,
             "current": current, "last": last, "progress": progress}
        )  # fmt: skip
    type = choice(type, ["", *names])  # noqa: A001
    status, sort = choice(status, RUN_STATES), choice(sort, RUN_SORTS)
    kinds = [type] if type else list(names)
    states = [status] if status != "all" else [k for k in RUN_STATES if k != "all"]
    runs = f"""FROM jobs WHERE type IN ({",".join("?" * len(kinds))})
               AND started_at IS NOT NULL AND status IN ({",".join("?" * len(states))})"""
    total = conn.execute(f"SELECT count(*) {runs}", kinds + states).fetchone()[0]
    pages = paginate(total, RUNS_SIZE, page, _here(request))
    order = "updated_at - started_at DESC, " if sort == "duration" else ""
    history = conn.execute(
        f"SELECT * {runs} ORDER BY {order}started_at DESC, id DESC LIMIT ? OFFSET ?",
        [*kinds, *states, pages.size, pages.offset],
    ).fetchall()
    busy = conn.execute(
        "SELECT type FROM jobs WHERE status = 'running' ORDER BY started_at LIMIT 1"
    ).fetchone()
    return render(
        request, conn, "jobs.html", items=items, history=history, names=names,
        busy=busy["type"] if busy else None,
        pages=pages, type=type, types={"": "All jobs"} | names, status=status,
        states=RUN_STATES, sort=sort, sorts=RUN_SORTS,
        runs_open=any(k in request.query_params for k in ("type", "status", "sort", "page")),
    )  # fmt: skip


@router.post("/jobs/run")
def jobs_run(request: Request, conn: sqlite3.Connection = Conn, type: str = Form(...)):  # noqa: A002
    names = {t: name for t, name, _, _ in _scheduled(request.app.state.settings)}
    if type not in names:
        raise HTTPException(404, f"no job {type}")
    name = names[type]
    if conn.execute("SELECT 1 FROM jobs WHERE type = ? AND status = 'running'", (type,)).fetchone():
        return back("/jobs", f"{name} is running right now.")
    # Bring the queued run forward, so the next one still comes a full interval after it.
    with conn:
        moved = conn.execute(
            """UPDATE jobs SET run_after = unixepoch(), updated_at = unixepoch()
               WHERE id = (SELECT id FROM jobs WHERE type = ? AND status = 'queued'
                           ORDER BY run_after, id LIMIT 1)""",
            (type,),
        ).rowcount
    if not moved:
        jobs.enqueue(conn, type, {"repeat": type != "voice_backfill"})
    busy = conn.execute("SELECT type FROM jobs WHERE status = 'running' LIMIT 1").fetchone()
    if busy:
        return back("/jobs", f"{name} runs once the job running now ({busy['type']}) is done.")
    return back("/jobs", f"{name} is starting; reload in a minute.")


@router.post("/jobs/{job_id}/{action}")
def job_action(
    job_id: int, action: str, back_to: str = Form(""), conn: sqlite3.Connection = Conn
):
    to = local_url(back_to, "/downloads")
    j = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if j is None:
        raise HTTPException(404, "no such job")
    if j["status"] == "running":
        return back(to, "That job is running right now; try again when it ends.", error=True)
    p = json.loads(j["payload"])
    with conn:
        if action == "retry" and j["status"] == "failed":
            conn.execute(
                """UPDATE jobs SET status = 'queued', attempts = 0, run_after = unixepoch(),
                       updated_at = unixepoch() WHERE id = ?""",
                (job_id,),
            )
            msg = "Queued again."
        elif action == "now" and j["status"] == "queued" and j["type"] == "fetch":
            p["now"] = True
            conn.execute(
                """UPDATE jobs SET payload = ?, run_after = unixepoch(),
                       updated_at = unixepoch() WHERE id = ?""",
                (json.dumps(p), job_id),
            )
            msg = "Downloading it now, outside the night window."
        elif action == "cancel" and j["status"] in ("queued", "failed"):
            if p.get("repeat") and j["status"] == "queued":
                # Each run queues the next one: without it the guide would go stale.
                return back(to, "That job repeats by itself and can't be cancelled.", error=True)
            gone = conn.execute(
                """UPDATE jobs SET status = 'cancelled', updated_at = unixepoch()
                   WHERE id = ? AND status IN ('queued', 'failed')""",
                (job_id,),
            ).rowcount
            if not gone:
                return back(to, "That job just started; try again when it ends.", error=True)
            if j["type"] == "fetch" and p.get("item_id"):
                conn.execute(
                    "UPDATE site_items SET status = 'new' WHERE id = ? AND status = 'queued'",
                    (p["item_id"],),
                )
            msg = "Cancelled."
        else:
            raise HTTPException(400, f"can't {action} a {j['status']} {j['type']} job")
    return back(to, msg)


# ---- missing --------------------------------------------------------------


WANTED_SIZE = 30
FILM_SORTS = {"title": "Title A–Z", "year": "Oldest film"}
MISSING_GROUPS = {
    "all": "All films", "none": "Not owned", "unknown": "Unknown dub",
    "other": "Other dub needed",
}  # fmt: skip


def _film_order(sort: str, name: str | None, year: int | None) -> tuple:
    """Where a film goes in a list: by its title, or the oldest first and undated ones last."""
    return (fold(name or ""),) if sort == "title" else (not year, year or 0, fold(name or ""))


def _tally(rows: list[dict], names: dict[str, str]) -> dict[str, str]:
    """The groups of a list for its filter, each with how many it holds."""
    n = {k: sum(r["group"] == k for r in rows) for k in names}
    return {k: f"{name} · {n[k]}" if n[k] else name for k, name in names.items()}


@router.get("/missing", response_class=HTMLResponse)
def missing(
    request: Request,
    q: str = "",
    group: str = "all",
    sort: str = "title",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    group, sort = choice(group, MISSING_GROUPS), choice(sort, FILM_SORTS)
    copies: dict[int, list] = {}
    for c in conn.execute(
        "SELECT id, title_id, dub_label FROM copies WHERE health = 'ok' ORDER BY id"
    ):
        copies.setdefault(c["title_id"], []).append(c)
    # Three kinds: films not owned at all; films owned only with an unknown dub (often
    # this very dub, so one click labels the copy); films owned in another named dub.
    rows = []
    for r in sources.missing_items(conn, year_cutoff=request.app.state.settings.year_cutoff):
        mine = copies.get(r["title_id"], []) if r["title_id"] else []
        unknown = [c for c in mine if label_key(c["dub_label"]) is None]
        rows.append({
            "r": r,
            "name": r["t_sq"] or r["title_sq"] or r["t_en"] or r["title_en"],
            "en": r["t_en"] or r["title_en"],
            "year": r["t_year"] or r["year"],
            "unknown_copy": unknown[0]["id"] if unknown else None,
            "owned": sorted({c["dub_label"] for c in mine if label_key(c["dub_label"])}),
            "group": "none" if not mine
            else "unknown" if unknown and label_key(r["dub_label"]) else "other",
        })  # fmt: skip
    groups = _tally(rows, MISSING_GROUPS)
    rows = [
        x for x in rows
        if group in ("all", x["group"]) and _matches(q, x["name"], x["en"], x["r"]["title_sq"])
    ]  # fmt: skip
    order = list(MISSING_GROUPS)
    rows.sort(key=lambda x: (order.index(x["group"]), *_film_order(sort, x["name"], x["year"])))
    pages = paginate(len(rows), WANTED_SIZE, page, _here(request))
    return render(
        request, conn, "missing.html",
        rows=rows[pages.offset : pages.offset + pages.size], pages=pages, q=q, group=group,
        groups=groups, names=MISSING_GROUPS, sort=sort, sorts=FILM_SORTS,
        fetchable=sources.SITES,
    )  # fmt: skip


@router.post("/site/{item_id}/retry")
def site_retry(item_id: int, back_to: str = Form(""), conn: sqlite3.Connection = Conn):
    row = conn.execute("SELECT site FROM site_items WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "no such post")
    if not sources.can_fetch(row["site"]):
        raise HTTPException(400, f"{row['site']} can't be downloaded from yet")
    sources.queue(conn, item_id)
    return back(local_url(back_to, "/missing"), "Queued for tonight's downloads.")


# ---- tracker --------------------------------------------------------------


def _tracker_ctx(request: Request, conn: sqlite3.Connection) -> dict:
    now = time.time()
    return {
        "tr": tracker.build(conn, request.app.state.settings, now),
        "now_ts": int(now),
        "when": lambda ts: _fmt_time(request, ts),
        "hour": lambda d: d.strftime("%H:%M") if d else "",
        "paused": window.paused(conn),
    }


@router.get("/tracker")
def tracker_page(request: Request):
    """The old address of the live view, now the top of Downloads."""
    query = f"?{request.url.query}" if request.url.query else ""
    return RedirectResponse(f"/downloads{query}#now", status_code=302)


@router.get("/tracker/live", response_class=HTMLResponse)
def tracker_live(request: Request, conn: sqlite3.Connection = Conn):
    """The top of Downloads on its own, which the page renews while it's open."""
    return templates.TemplateResponse(request, "tracker_live.html", _tracker_ctx(request, conn))


# ---- archive (reference data) ---------------------------------------------------

ARCHIVE_SIZE = 40
ARCHIVE_STATES = {
    "wanted": "Wanted, no source", "all": "All films", "have": "Owned", "queued": "Queued",
    "missing": "No direct video", "available": "Available", "none": "No source",
    "unmatched": "No match",
}  # fmt: skip
ARCHIVE_KINDS = {"animated": "Animated", "live": "Live action", "both": "Both"}
ARCHIVE_SORTS = {"year": "Oldest film", "title": "Title A–Z"}


def film_poster(conn: sqlite3.Connection, refs, *, small: bool = False) -> str | None:
    """The reference catalog's local poster, else TMDB's."""
    for r in refs:
        if r["poster"]:
            return "/archive/file/" + quote(r["poster"])
    tid = next((r["title_id"] for r in refs if r["title_id"]), None)
    if tid is None:
        return None
    row = conn.execute("SELECT poster_url FROM titles WHERE id = ?", (tid,)).fetchone()
    url = row["poster_url"] if row else None
    if url and small:
        url = url.replace("/t/p/w500/", "/t/p/w185/")
    return url


@router.get("/archive/file/{path:path}")
def archive_file(request: Request, path: str):
    """An image from a saved site (posters, voice actors' photos), for pages and Jellyfin."""
    root = request.app.state.settings.archive_root.resolve()
    f = (root / path).resolve()
    if not f.is_relative_to(root) or not f.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(f, headers={"Cache-Control": "max-age=86400"})


@router.get("/archive", response_class=HTMLResponse)
def archive(
    request: Request,
    show: str = "wanted",
    q: str = "",
    kind: str = "animated",
    sort: str = "year",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    show, kind = choice(show, ARCHIVE_STATES), choice(kind, ARCHIVE_KINDS)
    sort = choice(sort, ARCHIVE_SORTS)
    sql = "SELECT * FROM ref_titles WHERE kind = 'movie'"
    if kind != "both":
        sql += f" AND animated = {int(kind == 'animated')}"
    rows, tally = [], dict.fromkeys(ARCHIVE_STATES, 0)
    seen: set[int] = set()
    for r in conn.execute(sql + " ORDER BY year, title_en COLLATE NOCASE").fetchall():
        if not _matches(q, r["title_sq"], r["title_en"], r["original_title"]):
            continue
        if r["title_id"] is not None:
            if r["title_id"] in seen:
                continue  # the same film from another source: shown once
            seen.add(r["title_id"])
        refs = reference.film_refs(conn, r)
        st = reference.film_standing(conn, refs)
        top = refs[0]
        year = top["year"] or r["year"]
        wanted = st["state"] == "none" and top["animated"] and year and year < settings.year_cutoff
        tally["all"] += 1
        tally[st["state"]] += 1
        tally["wanted"] += bool(wanted)
        if show == "all" or show == st["state"] or (show == "wanted" and wanted):
            rows.append({"r": top, "year": year, **st})
    rows.sort(key=lambda x: _film_order(
        sort, x["r"]["title_sq"] or x["r"]["title_en"], x["year"]))  # fmt: skip
    here = _here(request)
    pages = paginate(len(rows), ARCHIVE_SIZE, page, here)
    rows = rows[pages.offset : pages.offset + pages.size]
    for x in rows:
        x["poster"] = film_poster(conn, x["refs"], small=True)
    series = conn.execute("SELECT count(*) FROM ref_titles WHERE kind = 'series'").fetchone()[0]
    return render(
        request, conn, "archive.html",
        rows=rows, pages=pages, here=here, q=q, show=show, kind=kind, kinds=ARCHIVE_KINDS,
        states={k: f"{name} · {tally[k]}" if tally[k] else name
                for k, name in ARCHIVE_STATES.items()},
        sort=sort, sorts=ARCHIVE_SORTS, series=series, cutoff=settings.year_cutoff,
        filtered=bool(q.strip()) or show != "wanted" or kind != "animated",
        imported=conn.execute("SELECT 1 FROM ref_titles LIMIT 1").fetchone() is not None,
    )  # fmt: skip


@router.get("/archive/{ref_id}", response_class=HTMLResponse)
def archive_title(
    request: Request, ref_id: int, back_to: str = "", conn: sqlite3.Connection = Conn
):
    r = conn.execute("SELECT * FROM ref_titles WHERE id = ?", (ref_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "no such archive title")
    refs = reference.film_refs(conn, r)
    st = reference.film_standing(conn, refs)
    r = refs[0] if r["title_id"] is not None else r
    dubs = []
    for x in st["dubs"]:
        d = x["d"]
        credits = conn.execute(
            """SELECT c.*, p.photo, p.page AS person_page FROM ref_credits c
               LEFT JOIN ref_people p ON p.id = c.person_id
               WHERE c.dub_id = ? ORDER BY c.kind, c.position""",
            (d["id"],),
        ).fetchall()
        dubs.append(
            {
                **x,
                "cast": [c for c in credits if c["kind"] == "cast"],
                "crew": [c for c in credits if c["kind"] == "crew"],
                "songs": json.loads(d["songs"] or "[]"),
            }
        )
    t = None
    if r["title_id"]:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (r["title_id"],)).fetchone()
    origin = local_url(back_to, "/archive")
    return render(
        request,
        conn,
        "archive_title.html",
        origin=origin,
        origin_name=_page_name(origin),
        here=with_query(f"/archive/{ref_id}", back_to=origin if back_to else None),
        r=r,
        t=t,
        st=st,
        dubs=dubs,
        trivia=[x for ref in refs for x in json.loads(ref["trivia"] or "[]")],
        categories=sorted({x for ref in refs for x in json.loads(ref["categories"] or "[]")}),
        refs=refs,
        poster=film_poster(conn, refs),
        reason=reference.wanted_reason(conn, r, request.app.state.settings.year_cutoff),
    )


ROLE_KINDS = {"all": "Cast and crew", "cast": "Cast", "crew": "Crew"}


@router.get("/archive/person/{person_id}", response_class=HTMLResponse)
def archive_person(
    request: Request,
    person_id: int,
    q: str = "",
    kind: str = "all",
    sort: str = "year",
    page: str = "",
    back_to: str = "",
    conn: sqlite3.Connection = Conn,
):
    p = conn.execute("SELECT * FROM ref_people WHERE id = ?", (person_id,)).fetchone()
    if p is None:
        raise HTTPException(404, "no such person")
    # The archives give one actor several entries: the page shows the credits of them all.
    key = person_key(p["name"])
    same = [
        r["id"]
        for r in conn.execute("SELECT id, name FROM ref_people")
        if r["id"] == person_id or (key and person_key(r["name"]) == key)
    ]
    roles = conn.execute(
        f"""SELECT c.kind, c.role, d.studio, d.studio_source, r.id AS ref_id, r.title_sq,
               r.title_en, r.year, r.kind AS title_kind
           FROM ref_credits c JOIN ref_dubs d ON d.id = c.dub_id
           JOIN ref_titles r ON r.id = d.ref_title_id
           WHERE c.person_id IN ({",".join("?" * len(same))}) ORDER BY r.year, r.title_en, c.id""",
        same,
    ).fetchall()
    total, kind, sort = len(roles), choice(kind, ROLE_KINDS), choice(sort, ARCHIVE_SORTS)
    roles = [
        x for x in roles
        if kind in ("all", x["kind"])
        and _matches(q, x["title_sq"], x["title_en"], x["role"], x["studio"])
    ]  # fmt: skip
    roles.sort(key=lambda x: _film_order(sort, x["title_sq"] or x["title_en"], x["year"]))
    here = _here(request)
    pages = paginate(len(roles), ARCHIVE_SIZE, page, here)
    origin = local_url(back_to, "/archive")
    return render(
        request, conn, "archive_person.html",
        p=p, roles=roles[pages.offset : pages.offset + pages.size], pages=pages, total=total,
        q=q, kind=kind, kinds=ROLE_KINDS, sort=sort, sorts=ARCHIVE_SORTS, here=here,
        home=with_query(f"/archive/person/{person_id}", back_to=origin if back_to else None),
        back_to=origin if back_to else "", origin=origin, origin_name=_page_name(origin),
        sample=voice.actor_sample(conn, person_id),
    )  # fmt: skip


# ---- guide ------------------------------------------------------------------


def _tmdb_ref(p: sqlite3.Row) -> dict | None:
    """The TMDB page for a guide programme, with its English name: the catalog title a
    film matched, else the film or show TMDB's search found when deciding film or series."""
    if p["kind"] == "movie":
        if p["tmdb_id"]:
            return {
                "url": f"https://www.themoviedb.org/movie/{p['tmdb_id']}",
                "name": p["title_en"] or p["t_title_sq"],
                "year": p["t_year"],
                "sure": True,
            }
        if p["k_movie_id"]:
            return {
                "url": f"https://www.themoviedb.org/movie/{p['k_movie_id']}",
                "name": p["k_movie_title"],
                "year": p["k_movie_year"],
                "sure": False,
            }
    elif p["k_tv_id"]:
        return {
            "url": f"https://www.themoviedb.org/tv/{p['k_tv_id']}",
            "name": p["k_tv_name"],
            "year": p["k_tv_year"],
            "sure": False,
        }
    return None


GUIDE_SIZE = 30
RECS_SIZE = 10
NEXT_RECS = 3  # scheduled recordings always in view; the rest open below them
GUIDE_SORTS = {"time": "By time", "channel": "By channel"}

RECORDINGS_SQL = """
SELECT r.*, p.title, p.channel, p.start, p.end, p.year, p.kind,
       t.tmdb_id, t.title_en, t.title_sq AS t_title_sq, t.year AS t_year,
       k.movie_id AS k_movie_id, k.movie_title AS k_movie_title,
       k.movie_year AS k_movie_year, k.tv_id AS k_tv_id, k.tv_name AS k_tv_name,
       k.tv_year AS k_tv_year
FROM recordings r
JOIN epg_programmes p ON p.id = r.programme_id
LEFT JOIN epg_matches m ON m.programme_id = p.id
LEFT JOIN titles t ON t.id = coalesce(r.title_id, m.title_id)
LEFT JOIN programme_kinds k ON k.key = p.show_key
"""


def _recordings(conn: sqlite3.Connection, settings, where: str, *args: object) -> list[dict]:
    """Recordings for the Guide page, each with its newest test clip."""
    from .channels import BY_KEY
    from .recorder import segments

    out = []
    for r in conn.execute(f"{RECORDINGS_SQL} WHERE {where}", args).fetchall():
        size = None
        if r["status"] == "recording":
            size = sum(
                path.stat().st_size
                for s, path in segments(settings.captures_dir / r["channel"])
                if s >= r["rec_start"] - 90
            )
        test = conn.execute(
            "SELECT * FROM recording_tests WHERE recording_id = ? ORDER BY id DESC LIMIT 1",
            (r["id"],),
        ).fetchone()
        ch = BY_KEY.get(r["channel"])
        tm = _tmdb_ref(r)
        out.append(
            {
                "r": r,
                "channel": ch.name if ch else r["channel"],
                "size": size,
                "test": test,
                "en": tm and tm["name"],
                "tmdb_url": tm and tm["url"],
            }
        )
    return out


@router.get("/guide", response_class=HTMLResponse)
def guide(
    request: Request,
    day: int = 0,
    ch: str | None = None,
    all: int = 0,  # noqa: A002
    q: str = "",
    period: str = "",
    sort: str = "time",
    page: str = "",
    scheduled_page: str = "",
    rec_page: str = "",
    unsure_page: str = "",
    conn: sqlite3.Connection = Conn,
):
    from datetime import timedelta

    from . import epg, kinds
    from .channels import BY_KEY, CHANNELS

    settings = request.app.state.settings
    here = _here(request)
    tz = ZoneInfo(settings.tz)
    now = int(time.time())
    today = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    day = max(0, min(day, epg.DAYS - 1))
    ch = ch if ch in BY_KEY else None
    sort = choice(sort, GUIDE_SORTS)
    d0 = today + timedelta(days=day)
    start, end = int(d0.timestamp()), int((d0 + timedelta(days=1)).timestamp())
    earlier = day == 0 and period == "past"
    if earlier:
        end = now
    elif day == 0:
        start = now  # what's on now and the rest of today

    days = []
    for i in range(epg.DAYS):
        d = today + timedelta(days=i)
        days.append((i, "Today" if i == 0 else "Tomorrow" if i == 1 else d.strftime("%a %d %b")))

    found = [
        p
        for p in epg.programmes(conn, start, end, channel=ch, films_only=not all)
        if not earlier or p["end"] <= now
    ]
    if q.strip():
        needle = fold(q.strip())
        names = ("title", "original_title", "title_en", "t_title_sq", "k_movie_title", "k_tv_name")
        found = [p for p in found if any(needle in fold(p[n] or "") for n in names)]
    if sort == "channel":
        order = {c.key: n for n, c in enumerate(CHANNELS)}
        found.sort(key=lambda p: (order.get(p["channel"], 99), p["start"]))
    pages = paginate(len(found), GUIDE_SIZE, page, here)

    follows = {
        r["key"]: r["title_id"]
        for r in conn.execute(
            "SELECT s.key, s.title_id FROM shows s JOIN series_follow f ON f.title_id = s.title_id"
        )
    }
    rows = []
    for p in found[pages.offset : pages.offset + pages.size]:
        raw = json.loads(p["raw"] or "{}")
        rows.append(
            {
                "p": p,
                "tmdb": _tmdb_ref(p),
                "ch": BY_KEY.get(p["channel"]),
                "thumb": raw.get("thumbnail") or p["poster_url"],
                "genres": raw.get("genres") or [],
                "pg": raw.get("pg"),
                "st": epg.status(conn, p, settings),
                "on_air": p["start"] <= now < p["end"],
                "past": p["end"] <= now,
                "minutes": (p["end"] - p["start"]) // 60,
                "show_id": follows.get(p["show_key"]),
            }
        )

    # Running and failed recordings are all listed, whatever is filtered or paged below.
    since = now - 2 * 86400
    active = _recordings(conn, settings, "r.status = 'recording' ORDER BY r.rec_start, r.id")
    failed = _recordings(
        conn, settings,
        "r.status = 'failed' AND r.updated_at > ? ORDER BY r.updated_at DESC, r.id DESC", since,
    )  # fmt: skip
    scheduled, done = conn.execute(
        """SELECT count(*) FILTER (WHERE status = 'scheduled'),
                  count(*) FILTER (WHERE status = 'done' AND updated_at > ?) FROM recordings""",
        (since,),
    ).fetchone()
    by_start = "r.status = 'scheduled' ORDER BY r.rec_start, r.id LIMIT ? OFFSET ?"
    later_pages = paginate(
        max(0, scheduled - NEXT_RECS), RECS_SIZE, scheduled_page, here, key="scheduled_page"
    )
    done_pages = paginate(done, RECS_SIZE, rec_page, here, key="rec_page")
    unsure = kinds.review(conn, settings.year_cutoff, now)
    unsure_pages = paginate(len(unsure), RECS_SIZE, unsure_page, here, key="unsure_page")

    latest = conn.execute("SELECT max(last_seen) FROM epg_programmes").fetchone()[0]
    streams = dict(
        conn.execute("SELECT channel, count(*) FROM channel_streams GROUP BY channel").fetchall()
    )
    return render(
        request,
        conn,
        "guide.html",
        rows=rows,
        pages=pages,
        recs=[*active, *failed, *_recordings(conn, settings, by_start, NEXT_RECS, 0)],
        later=_recordings(conn, settings, by_start, RECS_SIZE, NEXT_RECS + later_pages.offset),
        later_pages=later_pages,
        later_open=bool(scheduled_page),
        done=_recordings(
            conn, settings,
            """r.status = 'done' AND r.updated_at > ?
               ORDER BY r.updated_at DESC, r.id DESC LIMIT ? OFFSET ?""",
            since, RECS_SIZE, done_pages.offset,
        ),
        done_pages=done_pages,
        done_open=bool(rec_page),
        unsure=unsure[unsure_pages.offset : unsure_pages.offset + RECS_SIZE],
        unsure_pages=unsure_pages,
        days=days,
        day=day,
        ch=ch,
        all=all,
        q=q,
        sort=sort,
        sorts=GUIDE_SORTS,
        earlier=earlier,
        pages_now=with_query(here, period=None, page=None),
        pages_past=with_query(here, period="past", page=None),
        filtered=bool(q.strip() or ch or day or all),
        channels=CHANNELS,
        channel_names={c.key: c.name for c in CHANNELS},
        streams=streams,
        connections=epg.connections(conn),
        latest=latest,
        refreshing=jobs.pending(conn, "epg", "repeat", False),
        here=here,
        record_wanted=settings.record_wanted,
        record_test_before=settings.record_test_before_s,
        pad=(settings.record_pad_before_s // 60, settings.record_pad_after_s // 60),
    )  # fmt: skip


@router.post("/guide/refresh")
def guide_refresh(conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")):
    if not jobs.pending(conn, "epg", "repeat", False):
        jobs.enqueue(conn, "epg", {"repeat": False})
    return _redirect_msg(back_to, "Reading the guide again; reload in a minute.")


@router.post("/guide/{pid}/record")
def guide_record(
    request: Request, pid: int, conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")
):
    from . import epg

    try:
        _, warnings = epg.schedule(conn, request.app.state.settings, pid, decided_by="user")
    except epg.ScheduleError as e:
        return _redirect_msg(back_to, f"Can't record it: {e}.", error=True)
    p = epg.programme(conn, pid)
    msg = f"{p['title']} will be recorded."
    if warnings:
        msg += " Note: " + "; ".join(warnings) + "."
    return _redirect_msg(back_to, msg)


def _set_kind(request: Request, conn: sqlite3.Connection, k: str, kind: str) -> None:
    """Set by hand whether a title is a film or a series (kinds.py), and follow it up."""
    from . import epg, kinds
    from .matcher import Matcher

    kinds.set_by_hand(conn, k, kind)
    epg.skip_series(conn)
    settings = request.app.state.settings
    if kind == "movie" and request.app.state.tmdb is not None:
        now = int(time.time())
        epg.match_films(conn, Matcher(conn, request.app.state.tmdb), now - 6 * 3600)
        if settings.record_wanted:
            epg.auto_schedule(conn, settings, now)


@router.post("/guide/{pid}/kind")
def guide_kind(
    request: Request,
    pid: int,
    conn: sqlite3.Connection = Conn,
    kind: str = Form(...),
    back_to: str = Form("/guide"),
):
    """Set by hand whether a title is a film or a series (kinds.py)."""
    from . import epg, kinds

    p = epg.programme(conn, pid)
    if p is None or kind not in ("movie", "series"):
        raise HTTPException(404, "no such programme")
    _set_kind(request, conn, p["show_key"] or kinds.key(p["title"], p["original_title"]), kind)
    what = "a film" if kind == "movie" else "a series"
    return _redirect_msg(back_to, f"{p['title']} is now {what}, for every airing.")


@router.post("/guide/unsure")
def guide_unsure(
    request: Request,
    conn: sqlite3.Connection = Conn,
    key: str = Form(...),
    kind: str = Form(...),
    back_to: str = Form("/guide"),
):
    """Decide a close call from the Guide page's "Film or series?" list."""
    from . import kinds

    if kinds.lookup(conn, key) is None or kind not in ("movie", "series"):
        raise HTTPException(404, "no such title")
    _set_kind(request, conn, key, kind)
    what = "a film" if kind == "movie" else "a series"
    return _redirect_msg(back_to, f"Noted: it's {what}, for every airing.")


@router.post("/recordings/{rid}/test")
def recording_test(rid: int, conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")):
    r = conn.execute(
        """SELECT r.status, p.channel FROM recordings r
           JOIN epg_programmes p ON p.id = r.programme_id WHERE r.id = ?""",
        (rid,),
    ).fetchone()
    if r is None:
        raise HTTPException(404, "no such recording")
    busy = conn.execute(
        """SELECT 1 FROM recording_tests WHERE recording_id = ?
           AND status IN ('queued', 'running')""",
        (rid,),
    ).fetchone()
    if not busy:
        with conn:
            conn.execute(
                "INSERT INTO recording_tests (recording_id, channel, requested_by)"
                " VALUES (?, ?, 'user')",
                (rid, r["channel"]),
            )
    return _redirect_msg(
        back_to, "Testing the channel: a 20 s clip, ready in about half a minute. Reload to see it."
    )


@router.get("/tests/{tid}/{what}")
def test_file(request: Request, tid: int, what: str, conn: sqlite3.Connection = Conn):
    t = conn.execute("SELECT * FROM recording_tests WHERE id = ?", (tid,)).fetchone()
    path = t and {"thumb.jpg": t["thumb_path"], "clip.ts": t["clip_path"]}.get(what)
    root = request.app.state.settings.tests_dir.resolve()
    if not path or not Path(path).is_file() or Path(path).resolve().parent != root:
        raise HTTPException(404, "that test clip has been cleaned up")
    media = "image/jpeg" if what == "thumb.jpg" else "video/mp2t"
    return FileResponse(
        path, media_type=media, filename=None if media == "image/jpeg" else f"test-{tid}.ts"
    )


@router.post("/recordings/{rid}/cancel")
def recording_cancel(
    rid: int,
    conn: sqlite3.Connection = Conn,
    back_to: str = Form("/guide"),
    was: str = Form(""),
):
    """Skip a scheduled recording, or stop a running one. was: its state on the page the
    button was pressed on, so that cancelling one that has begun meanwhile doesn't stop it."""
    from . import epg

    r = conn.execute("SELECT status FROM recordings WHERE id = ?", (rid,)).fetchone()
    if r is None:
        raise HTTPException(404, "no such recording")
    if was == "scheduled" and r["status"] == "recording":
        return _redirect_msg(
            back_to, "Not cancelled: it has started recording. You can still stop it.", error=True
        )
    epg.cancel(conn, rid)
    msg = (
        "Stopping it; what was recorded so far is filed."
        if r["status"] == "recording"
        else "Recording cancelled. The app won't schedule this film again by itself."
    )
    return _redirect_msg(back_to, msg)


def _redirect_msg(back_to: str | None, msg: str, *, error: bool = False) -> RedirectResponse:
    return back(local_url(back_to, "/guide", "/guide"), msg, error=error)


# ---- sources (M3U stream playlists) ---------------------------------------------------


def _source_link(url: str) -> str:
    url = url.strip()
    if not url:
        raise ValueError("enter an M3U playlist URL or local path")
    return url


def _run_test(request: Request, conn: sqlite3.Connection, sid: int) -> str:
    """Test a stream source and keep the result; save its streams when it found any."""
    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (sid,)).fetchone()
    rec = request.app.state.recorder
    busy = rec.in_use().get(sid, 0) if rec else 0
    play = busy < src["max_connections"]
    res = streams.test(src, play=play)
    lines = list(res.lines)
    if not play:
        lines.append("playback not tried: its connections are recording")
    with conn:
        conn.execute(
            """UPDATE iptv_sources SET checked_at = unixepoch(), check_ok = ?, check_note = ?,
                   expires_at = coalesce(?, expires_at),
                   max_connections = coalesce(?, max_connections) WHERE id = ?""",
            (int(res.ok or (not play and bool(res.streams))), " · ".join(lines),
             res.expires_at, res.max_connections, sid),
        )  # fmt: skip
    if res.streams:
        streams.save_streams(conn, sid, res.streams)
    return f"{src['name']}: " + " · ".join(lines) + "."


SOURCES_SIZE = 20
SOURCE_STATES = {
    "all": "All sources", "enabled": "On", "off": "Off", "failed": "Test failed",
}  # fmt: skip
SOURCE_SORTS = {"priority": "By priority", "name": "Name A–Z"}


@router.get("/sources", response_class=HTMLResponse)
def sources_page(
    request: Request,
    show: int = 0,
    q: str = "",
    state: str = "all",
    sort: str = "priority",
    page: str = "",
    open: str = "",  # noqa: A002
    conn: sqlite3.Connection = Conn,
):
    """The stream sources. A full address, which may hold a login, is drawn only when asked
    for with show=1; that page isn't kept by the browser, and nothing on it leads back to it."""
    from .channels import CHANNELS

    rows = conn.execute("SELECT * FROM iptv_sources ORDER BY enabled DESC, priority, id").fetchall()
    names: dict[tuple, list[str]] = {}
    for r in conn.execute("SELECT * FROM channel_streams ORDER BY priority, name"):
        names.setdefault((r["channel"], r["source_id"]), []).append(r["name"])
    rec = request.app.state.recorder
    in_use = rec.in_use() if rec else {}
    watcher = getattr(request.app.state, "watcher", None)
    watching = watcher.in_use() if watcher else {}
    reveal = show == 1
    items = [
        {
            "s": r,
            "link": streams.masked(r["m3u_url"], reveal=reveal),
            "backups": [b if reveal else streams.scrub(b) for b in streams.backups_of(r)],
            "in_use": in_use.get(r["id"], 0),
            "watching": watching.get(r["id"], 0),
            "states": {
                "all", "enabled" if r["enabled"] else "off",
                "failed" if r["checked_at"] and not r["check_ok"] else "",
            },
        }
        for r in rows
    ]  # fmt: skip
    used = [i for i in items if i["s"]["enabled"] and not i["s"]["watch_only"]]
    state, sort = choice(state, SOURCE_STATES), choice(sort, SOURCE_SORTS)
    listed = [i for i in items if state in i["states"] and _matches(q, i["s"]["name"])]
    if sort == "name":
        listed.sort(key=lambda i: fold(i["s"]["name"]))
    # What the forms return to: this list, without full addresses and an old failed form.
    here = with_query(_here(request), show=None, open=None, **dict.fromkeys(_ADD_FIELDS))
    pages = paginate(len(listed), SOURCES_SIZE, page, here)
    r = render(
        request, conn, "sources.html",
        items=listed[pages.offset : pages.offset + pages.size], pages=pages, here=here,
        shown=with_query(here, show=1), page_url=here, known=bool(items),
        q=q, state=state, states=SOURCE_STATES, sort=sort, sorts=SOURCE_SORTS, show=reveal,
        open=open,
        typed={k: request.query_params.get(k, "") for k in _ADD_FIELDS},
        total=sum(i["s"]["max_connections"] for i in used),
        coverage=[(c.name, [(i["s"]["name"], names.get((c.key, i["s"]["id"]), []))
                            for i in used]) for c in CHANNELS],
    )  # fmt: skip
    if reveal:
        r.headers["Cache-Control"] = "no-store"
        r.headers["Referrer-Policy"] = "no-referrer"
    return r


# What the Add form keeps after a mistake: never an address, which may hold a login.
_ADD_FIELDS = ("name", "max_connections", "priority")


@router.post("/sources")
def source_add(
    request: Request,
    conn: sqlite3.Connection = Conn,
    name: str = Form(...),
    playlist: str = Form(""),
    url: str = Form(""),
    max_connections: int = Form(1),
    priority: int | None = Form(None),
    backups: str = Form(""),
    back_to: str = Form(""),
):
    name = name.strip()
    to = local_url(back_to, "/sources", "/sources")

    def refused(why: str) -> RedirectResponse:
        return back(
            to, f"Not added: {why}.", error=True, open="add", name=name,
            max_connections=max_connections, priority=priority,
        )  # fmt: skip

    try:
        link = _source_link(playlist or url)
        backup_urls = "\n".join(streams.parse_backups(backups))
    except ValueError as e:
        return refused(str(e))
    if not name:
        return refused("give it a name")
    if conn.execute("SELECT 1 FROM iptv_sources WHERE name = ?", (name,)).fetchone():
        return refused(f"there is already a source called {name}")
    if priority is None:
        priority = conn.execute(
            "SELECT coalesce(max(priority), 0) + 1 FROM iptv_sources"
        ).fetchone()[0]
    with conn:
        sid = conn.execute(
            """INSERT INTO iptv_sources (name, m3u_url, kind, max_connections, priority,
                   enabled, created_at, backup_urls)
               VALUES (?, ?, 'm3u', ?, ?, 1, unixepoch(), ?)""",
            (name, link, max(1, max_connections), priority, backup_urls),
        ).lastrowid
    msg = "Added. " + _run_test(request, conn, sid)
    return back(to, msg)


@router.post("/sources/{sid}/test")
def source_test(
    request: Request, sid: int, back_to: str = Form(""), conn: sqlite3.Connection = Conn
):
    if not conn.execute("SELECT 1 FROM iptv_sources WHERE id = ?", (sid,)).fetchone():
        raise HTTPException(404, "no such source")
    msg = _run_test(request, conn, sid)
    ok = conn.execute("SELECT check_ok FROM iptv_sources WHERE id = ?", (sid,)).fetchone()[0]
    return back(local_url(back_to, "/sources", "/sources"), msg, error=not ok)


@router.post("/sources/{sid}/edit")
def source_edit(
    sid: int,
    conn: sqlite3.Connection = Conn,
    name: str = Form(...),
    url: str = Form(""),
    max_connections: int = Form(1),
    priority: int = Form(1),
    enabled: str | None = Form(None),
    watch_only: str | None = Form(None),
    backups: str = Form(""),
    back_to: str = Form(""),
):
    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (sid,)).fetchone()
    if src is None:
        raise HTTPException(404, "no such source")
    to = local_url(back_to, "/sources", "/sources")
    link = src["m3u_url"]
    try:
        if url.strip():
            link = _source_link(url)
        # A backup address with a login is shown without it, and keeps it when unchanged.
        kept: dict[str, list[str]] = {}
        for b in streams.backups_of(src):
            kept.setdefault(streams.scrub(b), []).append(b)
        backup_urls = "\n".join(
            x for b in streams.parse_backups(backups) for x in kept.get(b, [b])
        )
    except ValueError as e:
        return back(to, f"Not saved: {e}.", error=True, open=sid)
    name = name.strip() or src["name"]
    clash = conn.execute(
        "SELECT 1 FROM iptv_sources WHERE name = ? AND id <> ?", (name, sid)
    ).fetchone()
    if clash:
        return back(
            to, f"Not saved: there is already a source called {name}.", error=True, open=sid
        )
    with conn:
        conn.execute(
            """UPDATE iptv_sources SET name = ?, m3u_url = ?, max_connections = ?,
                   priority = ?, enabled = ?, watch_only = ?, backup_urls = ? WHERE id = ?""",
            (name, link, max(1, max_connections), priority, int(bool(enabled)),
             int(bool(watch_only)), backup_urls, sid),
        )  # fmt: skip
    msg = "Saved." if link == src["m3u_url"] else "Saved. Test it to read the new link's channels."
    return back(to, msg)


@router.post("/sources/{sid}/delete")
def source_delete(
    request: Request, sid: int, back_to: str = Form(""), conn: sqlite3.Connection = Conn
):
    with conn:
        r = conn.execute("DELETE FROM iptv_sources WHERE id = ? RETURNING name", (sid,)).fetchone()
    to = local_url(back_to, "/sources", "/sources")
    return back(to, f"Removed {r['name']}." if r else "Already gone.")


# ---- trim ---------------------------------------------------------------------------


TRIM_SIZE = 20
TRIM_STATES = {
    "all": "All states", "ready": "Ready to trim", "failed": "Failed", "queued": "Queued",
    "running": "Running",
}  # fmt: skip
TRIM_SORTS = {"newest": "Newest", "oldest": "Oldest", "title": "Title A–Z"}
AUTO_DAYS = 14  # how long an automatic trim is listed


def _sorted_copies(rows: list[dict], sort: str) -> list[dict]:
    """Recordings on a review list, by when they were added or by name."""
    rows.sort(key=lambda x: (x["c"]["added_at"], x["c"]["id"]), reverse=sort != "oldest")
    if sort in ("title", "show"):
        rows.sort(key=lambda x: fold(x["name"]))
    return rows


def _trim_rows(conn, settings, args: dict, keep: set[str] = frozenset()) -> list[dict]:
    state = choice(args.get("state"), TRIM_STATES)
    jobs_ = trim.pending(conn)
    ids = [int(k) for k in keep if k.isdigit()]
    out = []
    for c in conn.execute(
        f"""SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year AS t_year, t.poster_url,
                   t.kind AS t_kind
            FROM copies c LEFT JOIN titles t ON t.id = c.title_id
            WHERE c.needs_trim = 1 OR c.id IN ({",".join("?" * len(ids))})""",
        ids,
    ):
        job = jobs_.get(c["id"])
        now = job["status"] if job else "ready"
        name = copy_name(c)
        listed = (
            c["needs_trim"]
            and state in ("all", now)
            and _matches(args.get("q"), name, c["title_sq"], c["title_en"], c["original_title"])
        )
        if listed or c["id"] in ids:
            out.append({
                "key": str(c["id"]), "c": c, "name": name, "job": job, "state": now,
                "payload": json.loads(job["payload"]) if job else None,
                "waits": bool(listed and now in ("ready", "failed")),
            })  # fmt: skip
    return _sorted_copies(out, choice(args.get("sort"), TRIM_SORTS))


class _TrimQueue(ReviewQueue):
    def holds(self, origin: str) -> bool:
        return super().holds(origin) and query_of(origin).get("tab") != "automatic"


TRIMS = _TrimQueue(
    "/trim", TRIM_SIZE, _trim_rows,
    lambda key, origin: with_query(f"/trim/{key}", back_to=origin),
)  # fmt: skip


@router.get("/trim", response_class=HTMLResponse)
def trim_page(
    request: Request, tab: str = "pending", page: str = "", conn: sqlite3.Connection = Conn
):
    args = dict(request.query_params)
    here = _here(request)
    origin = _origin(here, "/trim")
    q = args.get("q", "")
    applied = """FROM auto_trims a JOIN copies c ON c.id = a.copy_id
                 LEFT JOIN titles t ON t.id = c.title_id
                 WHERE a.status = 'applied' AND c.needs_trim = 0
                   AND a.created_at > unixepoch() - ? * 86400"""
    ctx: dict[str, object] = {}
    if tab == "automatic":
        rows = [
            {"a": a, "name": name}
            for a in conn.execute(
                f"""SELECT a.*, c.duration_s, c.title_id, c.path, c.dub_label, c.health, t.title_sq,
                           t.title_en, t.original_title, t.year AS t_year, t.poster_url,
                           t.kind AS t_kind {applied}
                    ORDER BY a.created_at DESC, a.copy_id DESC""",
                (AUTO_DAYS,),
            )
            if _matches(q, name := copy_name(a), a["title_sq"], a["title_en"], a["original_title"])
        ]
        pages = paginate(len(rows), TRIM_SIZE, page, here)
        shown = rows[pages.offset : pages.offset + pages.size]
        n_auto = len(rows)
    else:
        tab = "pending"
        rows = _trim_rows(conn, None, args)
        pages = paginate(len(rows), TRIM_SIZE, page, here)
        shown = rows[pages.offset : pages.offset + pages.size]
        for x in shown:
            x["rec"] = trim.recording_for(conn, x["c"])
            x["auto"] = conn.execute(
                "SELECT * FROM auto_trims WHERE copy_id = ?", (x["c"]["id"],)
            ).fetchone()
            x["url"] = TRIMS.page(x["key"], origin)
        waiting = [x for x in rows if x["waits"]]
        ctx = {"left": len(waiting), "first": waiting and TRIMS.page(waiting[0]["key"], origin)}
        n_auto = conn.execute(f"SELECT count(*) {applied}", (AUTO_DAYS,)).fetchone()[0]
    return render(
        request, conn, "trim.html",
        tab=tab, rows=shown, pages=pages, here=here, n_auto=n_auto, days=AUTO_DAYS, q=q,
        state=choice(args.get("state"), TRIM_STATES), sort=choice(args.get("sort"), TRIM_SORTS),
        states=TRIM_STATES, sorts=TRIM_SORTS,
        filtered=bool(q.strip() or args.get("state", "all") != "all"), **ctx,
    )  # fmt: skip


def _gone(review: ReviewQueue, back_to: str) -> RedirectResponse:
    """An item whose link is older than its removal, opened from its list."""
    origin = _origin(back_to, review.home)
    return back(origin, "That recording isn't here any more.", error=True)


@router.get("/trim/{copy_id}", response_class=HTMLResponse)
def trim_edit(
    request: Request,
    copy_id: int,
    start: str = "",
    end: str = "",
    sc: float | None = None,
    ec: float | None = None,
    ss: float = 30,
    es: float = 60,
    move: str = "",
    pick: str = "",
    back_to: str = "",
    conn: sqlite3.Connection = Conn,
):
    c = conn.execute(
        """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year AS t_year,
                  t.kind AS t_kind
           FROM copies c LEFT JOIN titles t ON t.id = c.title_id WHERE c.id = ?""",
        (copy_id,),
    ).fetchone()
    if c is None:
        if back_to:
            return _gone(TRIMS, back_to)
        raise HTTPException(404, "no such copy")
    dur = float(c["duration_s"] or 0)
    s0, e0 = trim.suggest(conn, c)
    auto = conn.execute("SELECT * FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
    if auto is not None and auto["status"] == "unsure":
        # Auto-trim's guess beats the guide's, even when it wasn't sure enough to cut.
        s0 = auto["start_s"] if auto["start_s"] is not None else s0
        e0 = auto["end_s"] if auto["end_s"] is not None else e0
    # A frame picked without a script: "start-300.0".
    which, _, at = pick.partition("-")
    if _parse_clock(at) is not None:
        start = _clock(_parse_clock(at)) if which == "start" else start
        end = _clock(_parse_clock(at)) if which == "end" else end
    strips = {}
    for which, typed, guess, centre, step in (
        ("start", start, s0, sc, ss), ("end", end, e0, ec, es),
    ):  # fmt: skip
        t = _parse_clock(typed)
        value = guess if t is None else min(t, dur)
        centre = value if centre is None else centre
        step = min(max(step, 1), 3600)
        # The strip's buttons: "start-later", "end-in"; "show" goes to both typed times.
        to, _, how = move.partition("-")
        if move == "show" or (to == which and how in ("in", "out")):
            centre = value
        if to == which:
            if how in ("earlier", "later"):
                # From a strip cut off by an end of the file, the first press moves too.
                low, high = 8 * step, max(dur - 8 * step, 8 * step)
                centre = min(max(centre, low), high) + (low if how == "later" else -low)
                centre = min(max(centre, low), high)
            step = {"in": max(2, math.ceil(step / 5)), "out": min(step * 4, 3600)}.get(how, step)
        centre = min(max(centre, 0), dur)
        strips[which] = {
            "value": value,
            # What was typed stays as typed, also when it isn't a time.
            "text": typed.strip() or _clock(value),
            "wrong": bool(typed.strip()) and t is None,
            "centre": centre,
            "step": step,
            "times": trim.strip(centre, step, dur) if dur else [],
        }
    origin = _origin(back_to, "/trim")
    return render(
        request, conn, "trim_edit.html",
        c=c, name=copy_name(c), what="episode" if c["t_kind"] in ("episode", "show") else "film",
        rec=trim.recording_for(conn, c), on_disk=Path(c["path"]).exists(), strips=strips,
        suggested=(s0, e0), job=trim.pending(conn).get(copy_id), auto=auto, origin=origin,
        origin_name=_page_name(origin),
        place=TRIMS.place(conn, None, origin, str(copy_id)),
    )  # fmt: skip


@router.get("/copies/{copy_id}/frame")
def copy_frame(request: Request, copy_id: int, t: float, conn: sqlite3.Connection = Conn):
    c = conn.execute("SELECT path FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None or not Path(c["path"]).is_file():
        raise HTTPException(404, "no such copy")
    cache = request.app.state.settings.frames_dir / str(copy_id)
    out = trim.frame(Path(c["path"]), max(0.0, t), cache)
    if out is None:
        raise HTTPException(404, "no frame there")
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@router.post("/trim/{copy_id}")
def trim_queue(
    request: Request,
    copy_id: int,
    start: str = Form(""),
    end: str = Form(""),
    back_to: str = Form(""),
    then: str | None = Form(None),
    was: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    st, en = _parse_clock(start), _parse_clock(end)
    origin = _origin(back_to, "/trim")
    here = with_query(f"/trim/{copy_id}", back_to=origin if back_to else None)
    step = Decision(request, conn, TRIMS, origin, copy_id, then, was)
    if step.stale:
        return step.nothing_changed()
    if st is None or en is None:
        return back(
            here,
            "Write the times as h:mm:ss, for example 0:05:12.", start=start, end=end,
            error=True,
        )
    try:
        trim.queue(conn, copy_id, st, en)
    except trim.TrimError as e:
        return back(here, f"Not queued: {e}.", start=start, end=end, error=True)
    return step.go(f"Trim queued: keep {_clock(st)} to {_clock(en)}{_of_copy(conn, copy_id)}.")


def _of_copy(conn: sqlite3.Connection, copy_id: int) -> str:
    """" of The Lost Fox": the next item is on screen when this is read."""
    c = conn.execute(
        """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.kind AS t_kind
           FROM copies c LEFT JOIN titles t ON t.id = c.title_id WHERE c.id = ?""",
        (copy_id,),
    ).fetchone()
    return f" of {copy_name(c)}" if c else ""


@router.post("/trim/{copy_id}/undo")
def trim_undo(
    request: Request, copy_id: int, back_to: str = Form(""), conn: sqlite3.Connection = Conn
):
    """Put back the untrimmed file of an automatic trim; the copy goes back on the
    queue and auto-trim leaves it alone from then on."""
    origin = local_url(back_to, "/trim")
    a = conn.execute("SELECT * FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if a is None or c is None or a["status"] != "applied":
        return back(origin, "There's no automatic trim to undo for that copy.", error=True)
    old = Path(a["untrimmed_path"] or "")
    if not a["untrimmed_path"] or not old.exists():
        return back(
            origin,
            "The untrimmed file isn't in trash any more, so it can't be put back.",
            error=True,
        )
    dest = Path(c["path"])
    ing = _ingester(request, conn)
    if dest.exists():
        ing._to_trash(dest)
    shutil.move(str(old), dest)
    try:
        p = media.probe(dest)
        dur = p.duration_s
    except media.ProbeError:
        dur = c["duration_s"]
    with conn:
        conn.execute(
            "UPDATE copies SET needs_trim = 1, duration_s = ?, size_bytes = ? WHERE id = ?",
            (dur, dest.stat().st_size, copy_id),
        )
        conn.execute("UPDATE auto_trims SET status = 'undone' WHERE copy_id = ?", (copy_id,))
    shutil.rmtree(request.app.state.settings.frames_dir / str(copy_id), ignore_errors=True)
    return back(
        f"/trim/{copy_id}", "Put back untrimmed. Trim it by hand: auto-trim learns from it.",
        back_to=origin if back_to else None,
    )  # fmt: skip


@router.post("/trim/{copy_id}/skip")
def trim_skip(
    request: Request, copy_id: int, back_to: str = Form(""), then: str | None = Form(None),
    was: str = Form(""), conn: sqlite3.Connection = Conn,
):  # fmt: skip
    step = Decision(request, conn, TRIMS, _origin(back_to, "/trim"), copy_id, then, was)
    if step.stale:
        return step.nothing_changed()
    with conn:
        conn.execute("UPDATE copies SET needs_trim = 0 WHERE id = ?", (copy_id,))
        conn.execute(
            """DELETE FROM jobs WHERE type = 'trim' AND status IN ('queued', 'failed')
               AND json_extract(payload, '$.copy_id') = ?""",
            (copy_id,),
        )
    return step.go("Left as it is and taken off the trim queue.")


# ---- series -------------------------------------------------------------------------


def _ingester(request: Request, conn: sqlite3.Connection) -> Ingester:
    """For quick file moves from a page (no language check, so no Whisper)."""
    return Ingester(
        request.app.state.settings,
        conn,
        Matcher(conn, request.app.state.tmdb),
        None,
        refresh=request.app.state.refresh,
    )


def _back_series(url: str | None) -> str:
    return local_url(url, "/shows", "/shows", "/guide", "/episodes")


SHOWS_SIZE = 24
FOLLOWING_SORTS = {"title": "Following by title", "next": "Next recording first"}
SHOW_SORTS = {"year": "Guide by year", "title": "Guide by title"}


@router.get("/shows", response_class=HTMLResponse)
def shows_page(
    request: Request,
    all: int = 0,  # noqa: A002
    q: str = "",
    sort: str = "year",
    page: str = "",
    following_sort: str = "title",
    following_page: str = "",
    conn: sqlite3.Connection = Conn,
):
    from . import series

    settings = request.app.state.settings
    now = int(time.time())
    here = _here(request)
    sort, following_sort = choice(sort, SHOW_SORTS), choice(following_sort, FOLLOWING_SORTS)
    upcoming = dict(
        conn.execute(
            """SELECT s.title_id, min(p.start) FROM recordings r
               JOIN epg_programmes p ON p.id = r.programme_id JOIN shows s ON s.key = p.show_key
               WHERE r.status = 'scheduled' AND p.start > ? AND s.title_id IS NOT NULL
               GROUP BY s.title_id""",
            (now,),
        ).fetchall()
    )
    everything = series.followed(conn)
    ids = {t["id"] for t in everything}
    followed = [
        t for t in everything if _matches(q, t["title_sq"], t["title_en"], t["original_title"])
    ]
    followed.sort(key=lambda t: fold(display_title(t)))
    if following_sort == "next":
        followed.sort(key=lambda t: upcoming.get(t["id"], math.inf))
    following_pages = paginate(len(followed), SHOWS_SIZE, following_page, here, "following_page")
    rows = []
    for t in followed[following_pages.offset : following_pages.offset + following_pages.size]:
        have, total = series.progress(conn, t["id"])
        waiting = conn.execute(
            "SELECT count(*) FROM copies WHERE title_id = ? AND needs_episode = 1", (t["id"],)
        ).fetchone()[0]
        rows.append({
            "t": t, "have": have, "total": total, "next": upcoming.get(t["id"]),
            "cap": series.cap_text(series.daily_cap(t["max_per_day"], settings)),
            "waiting": waiting,
        })  # fmt: skip
    where = "" if all else " WHERE animated = 1 AND year < ?"
    params = () if all else (settings.year_cutoff,)
    found = [
        r
        for r in conn.execute(f"SELECT * FROM shows{where} ORDER BY year, title", params)
        if r["title_id"] not in ids and _matches(q, r["title"], r["tmdb_name"])
    ]
    found.sort(key=lambda r: _film_order(sort, r["title"], r["year"]))
    pages = paginate(len(found), SHOWS_SIZE, page, here)
    return render(
        request, conn, "shows.html",
        followed=rows, following_pages=following_pages, following=len(everything),
        following_sort=following_sort, following_sorts=FOLLOWING_SORTS,
        guide_shows=found[pages.offset : pages.offset + pages.size], pages=pages, here=here,
        q=q, sort=sort, sorts=SHOW_SORTS, all=all, cap=settings.series_max_per_day,
        other=with_query(here, all=None if all else 1, page=None), clear=with_query(here, q=None),
        cutoff=settings.year_cutoff,
    )  # fmt: skip


@router.post("/shows/follow")
def shows_follow(
    request: Request,
    key: str = Form(""),
    tmdb: str = Form(""),
    back_to: str = Form("/shows"),
    conn: sqlite3.Connection = Conn,
):
    from . import epg, series

    row = conn.execute("SELECT * FROM shows WHERE key = ?", (key,)).fetchone() if key else None
    tv_id = series.parse_tv_ref(tmdb) if tmdb.strip() else None
    if tmdb.strip() and tv_id is None:
        return back(_back_series(back_to), "Enter a TMDB TV ID or link.", error=True)
    if row is None and tv_id is None:
        return back(
            _back_series(back_to), "Pick a show from the guide, or give a TMDB TV id.", error=True
        )
    try:
        sid = series.follow(
            conn, request.app.state.tmdb, title=row["title"] if row else None, tv_id=tv_id
        )
    except series.SeriesError as e:
        return back(_back_series(back_to), f"Not followed: {e}.", error=True)
    except Exception as e:  # noqa: BLE001
        return back(_back_series(back_to), f"TMDB didn't answer: {e}.", error=True)
    n = len(epg.auto_schedule_episodes(conn, request.app.state.settings))
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (sid,)).fetchone()
    have, total = series.progress(conn, sid)
    return back(
        _back_series(back_to),
        f"Following {display_title(t)}: {total} episodes on TMDB, {have} owned,"
        f" {n} airings scheduled.",
    )


@router.post("/shows/{show_id}/unfollow")
def shows_unfollow(show_id: int, back_to: str = Form("/shows"), conn: sqlite3.Connection = Conn):
    from . import series

    series.unfollow(conn, show_id)
    return back(_back_series(back_to), "No longer following; its files stay.")


@router.post("/shows/{show_id}/per-day")
def shows_per_day(
    request: Request, show_id: int, per_day: str = Form(""), back_to: str = Form(""),
    conn: sqlite3.Connection = Conn,
):  # fmt: skip
    """A show's daily cap on unnumbered airings; blank: the setting (every airing)."""
    from . import epg, series

    settings = request.app.state.settings
    cap = max(0, min(int(per_day), 12)) if per_day.strip().isdigit() else None
    with conn:
        conn.execute("UPDATE series_follow SET max_per_day = ? WHERE title_id = ?", (cap, show_id))
    epg.auto_schedule_episodes(conn, settings)
    what = series.cap_text(series.daily_cap(cap, settings))
    return back(local_url(back_to, f"/shows/{show_id}"), f"Unnumbered airings: {what}.")


SEASON_SIZE = 40
HAVE = {"all": "All episodes", "yes": "Owned", "no": "Not owned"}
EPISODE_ORDERS = {"number": "By number", "title": "Title A–Z"}


@router.get("/shows/{show_id}", response_class=HTMLResponse)
def show_page(
    request: Request,
    show_id: int,
    season: str = "",
    q: str = "",
    have: str = "all",
    sort: str = "number",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    from . import series

    t = conn.execute("SELECT * FROM titles WHERE id = ? AND kind = 'show'", (show_id,)).fetchone()
    if t is None:
        raise HTTPException(404, "no such show")
    f = conn.execute("SELECT * FROM series_follow WHERE title_id = ?", (show_id,)).fetchone()
    copies: dict[int, list] = {}
    for c in conn.execute(
        """SELECT ce.title_id AS ep_id, c.* FROM copy_episodes ce JOIN copies c
           ON c.id = ce.copy_id JOIN titles e ON e.id = ce.title_id
           WHERE e.parent_id = ? ORDER BY c.id""",
        (show_id,),
    ):
        copies.setdefault(c["ep_id"], []).append(c)
    episodes = series.episodes(conn, show_id)  # the specials last
    seasons = {
        str(n): "Specials" if n == 0 else f"Season {n}"
        for n in dict.fromkeys(e["season"] for e in episodes)
    }
    season = choice(season, [*seasons, "all"])
    have, sort = choice(have, HAVE), choice(sort, EPISODE_ORDERS)
    rows = [
        {"e": e, "copies": copies.get(e["id"], [])}
        for e in episodes
        if season in ("all", str(e["season"]))
        and have in ("all", "yes" if copies.get(e["id"]) else "no")
        and _matches(q, e["title_sq"], e["title_en"], f"E{e['episode']:02d}")
    ]
    if sort == "title":
        rows.sort(key=lambda x: fold(x["e"]["title_sq"] or x["e"]["title_en"] or ""))
    here = _here(request)
    pages = paginate(len(rows), SEASON_SIZE, page, here)
    waiting = conn.execute(
        "SELECT * FROM copies WHERE title_id = ? AND needs_episode = 1 ORDER BY added_at",
        (show_id,),
    ).fetchall()
    owned_n, total = series.progress(conn, show_id)
    return render(
        request, conn, "show.html",
        t=t, follow=f, cap=f["max_per_day"] if f else None,
        cap_text=series.cap_text(
            series.daily_cap(f["max_per_day"] if f else None, request.app.state.settings)
        ),
        rows=rows[pages.offset : pages.offset + pages.size], pages=pages, here=here,
        season=season, seasons=seasons | ({"all": "All seasons"} if len(seasons) > 1 else {}),
        q=q, have=have, haves=HAVE, sort=sort, sorts=EPISODE_ORDERS,
        filtered=bool(q.strip()) or have != "all", waiting=waiting, owned=owned_n, total=total,
    )  # fmt: skip


EPISODES_SIZE = 20
EPISODE_SORTS = {"newest": "Newest", "oldest": "Oldest", "show": "By show"}


def _episode_rows(conn, settings, args: dict, keep: set[str] = frozenset()) -> list[dict]:
    ids = [int(k) for k in keep if k.isdigit()]
    out = []
    for c in conn.execute(
        f"""SELECT c.*, t.title_sq, t.title_en, t.original_title, t.poster_url
            FROM copies c JOIN titles t ON t.id = c.title_id
            WHERE c.needs_episode = 1 OR c.id IN ({",".join("?" * len(ids))})""",
        ids,
    ):
        listed = (
            c["needs_episode"]
            and args.get("show_id") in (None, "", str(c["title_id"]))
            and _matches(
                args.get("q"), c["title_sq"], c["title_en"], c["original_title"],
                Path(c["path"]).name,
            )
        )  # fmt: skip
        if listed or c["id"] in ids:
            out.append(
                {"key": str(c["id"]), "c": c, "name": display_title(c), "waits": bool(listed)}
            )
    return _sorted_copies(out, choice(args.get("sort"), EPISODE_SORTS))


EPISODES = ReviewQueue(
    "/episodes", EPISODES_SIZE, _episode_rows,
    lambda key, origin: with_query(f"/episodes/{key}", back_to=origin),
)  # fmt: skip


@router.get("/episodes", response_class=HTMLResponse)
def episodes_page(request: Request, page: str = "", conn: sqlite3.Connection = Conn):
    args = dict(request.query_params)
    here = _here(request)
    origin = _origin(here, "/episodes")
    rows = _episode_rows(conn, None, args)
    pages = paginate(len(rows), EPISODES_SIZE, page, here)
    shown = rows[pages.offset : pages.offset + pages.size]
    for x in shown:
        x["rec"] = trim.recording_for(conn, x["c"])
        x["url"] = EPISODES.page(x["key"], origin)
    shows = {str(x["c"]["title_id"]): x["name"] for x in _episode_rows(conn, None, {})}
    return render(
        request, conn, "episodes.html",
        rows=shown, pages=pages, first=rows and EPISODES.page(rows[0]["key"], origin),
        shows=sorted(shows.items(), key=lambda x: fold(x[1])), show_id=args.get("show_id", ""),
        q=args.get("q", ""), sort=choice(args.get("sort"), EPISODE_SORTS), sorts=EPISODE_SORTS,
        filtered=bool(args.get("q", "").strip() or args.get("show_id")),
    )  # fmt: skip


@router.get("/episodes/{copy_id}", response_class=HTMLResponse)
def episode_identify(
    request: Request,
    copy_id: int,
    at: float | None = None,
    ticked: str = "",
    back_to: str = "",
    conn: sqlite3.Connection = Conn,
):
    from . import series
    from .ingest import show_of_copy

    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        if back_to:
            return _gone(EPISODES, back_to)
        raise HTTPException(404, "no such copy")
    show_id = show_of_copy(conn, c)
    if show_id is None:
        raise HTTPException(404, "not an episode recording")
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (show_id,)).fetchone()
    dur = float(c["duration_s"] or 0)
    s0, e0 = trim.suggest(conn, c)
    step = max(5.0, (e0 - s0) / (trim.FRAMES - 1)) if e0 > s0 else max(5.0, dur / trim.FRAMES)
    centre = at if at is not None else (s0 + e0) / 2
    current = {r[0] for r in conn.execute(
        "SELECT title_id FROM copy_episodes WHERE copy_id = ?", (copy_id,)
    )}  # fmt: skip
    # What was ticked before a look at another frame, or before filing failed.
    chosen = current
    if ticked:
        chosen = {int(v) for v in request.query_params.getlist("episode") if v.isdigit()}
    seasons: dict[int, list] = {}
    for e in series.episodes(conn, show_id):
        seasons.setdefault(e["season"], []).append(e)
    seasons = sorted(seasons.items(), key=lambda kv: (kv[0] == 0, kv[0]))
    opened = {n for n, eps in seasons if any(e["id"] in chosen for e in eps)}
    origin = _origin(back_to, "/episodes")
    return render(
        request, conn, "episode_identify.html",
        c=c, t=t, name=display_title(t), rec=trim.recording_for(conn, c),
        on_disk=Path(c["path"]).exists(), times=trim.strip(centre, step, dur) if dur else [],
        step=step, at=at, seasons=seasons, opened=opened or {n for n, _ in seasons[:1]},
        current=current, chosen=chosen, origin=origin, origin_name=_page_name(origin),
        place=EPISODES.place(conn, None, origin, str(copy_id)),
    )  # fmt: skip


@router.post("/episodes/{copy_id}")
async def episode_identify_post(request: Request, copy_id: int, conn: sqlite3.Connection = Conn):
    form = await request.form()
    ids = [int(v) for v in form.getlist("episode") if str(v).isdigit()]
    back_to = str(form.get("back_to") or "")
    origin = _origin(back_to, "/episodes")
    step = Decision(
        request, conn, EPISODES, origin, copy_id, form.get("then"), str(form.get("was") or "")
    )
    if step.stale:
        return step.nothing_changed()
    try:
        dest = _ingester(request, conn).identify(copy_id, ids)
    except IngestError as e:
        return back(
            f"/episodes/{copy_id}", f"Not filed: {e}", error=True,
            back_to=origin if back_to else None, at=form.get("at"), ticked=1, episode=ids,
        )  # fmt: skip
    return step.go(f"Filed as {dest.stem}.")


@router.post("/episodes/{copy_id}/discard")
def episode_discard(
    request: Request, copy_id: int, why: str = Form("have"), back_to: str = Form(""),
    then: str | None = Form(None), was: str = Form(""), conn: sqlite3.Connection = Conn,
):  # fmt: skip
    origin = _origin(back_to, "/episodes")
    step = Decision(request, conn, EPISODES, origin, copy_id, then, was)
    if step.stale:
        return step.nothing_changed()
    try:
        _ingester(request, conn).discard_episode(copy_id, have_it=why == "have")
    except IngestError as e:
        return back(
            f"/episodes/{copy_id}", f"Not removed: {e}", error=True,
            back_to=origin if back_to else None,
        )  # fmt: skip
    return step.go(
        "Moved to trash. Its audio is kept, so the next airing of it is skipped."
        if why == "have"
        else "Moved to trash."
    )


# ---- airing history -----------------------------------------------------------------


AIRED_SIZE = 40
AIRED_KINDS = {"": "Films and shows", "film": "Films", "show": "Shows"}
AIRED_SORTS = {"last": "Aired lately", "quiet": "Not aired for longest", "most": "Aired most"}
# Each choice, and the state aired.history() gives such a title.
AIRED_STATES = {
    "all": ("All titles", None),
    "owned": ("Owned", "owned"),
    "following": ("Following", "following"),
    "unmatched": ("No match", "no TMDB match"),
}


@router.get("/aired", response_class=HTMLResponse)
def aired_page(
    request: Request,
    kind: str = "",
    sort: str = "last",
    state: str = "all",
    q: str = "",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    from . import aired
    from .channels import BY_KEY

    settings = request.app.state.settings
    kind, sort = choice(kind, AIRED_KINDS), choice(sort, AIRED_SORTS)
    state = choice(state, AIRED_STATES)
    now = int(time.time())
    items = aired.history(conn, settings.year_cutoff, now)
    if kind:
        items = [a for a in items if a.kind == kind]
    if state != "all":
        items = [a for a in items if a.state == AIRED_STATES[state][1]]
    if q.strip():
        needle = fold(q.strip())
        items = [a for a in items if needle in fold(a.name) or needle in fold(a.en or "")]
    if sort == "quiet":  # longest since it last aired first
        items.sort(key=lambda a: (a.last is None, a.last or 0))
    elif sort == "most":
        items.sort(key=lambda a: (-a.count, -(a.last or 0)))
    pages = paginate(len(items), AIRED_SIZE, page, _here(request))
    names = {k: c.name for k, c in BY_KEY.items()}
    return render(
        request,
        conn,
        "aired.html",
        items=items[pages.offset : pages.offset + pages.size],
        pages=pages,
        q=q,
        kind=kind,
        kinds=AIRED_KINDS,
        sort=sort,
        sorts=AIRED_SORTS,
        state=state,
        states={k: label for k, (label, _) in AIRED_STATES.items()},
        filtered=bool(q.strip() or kind or state != "all"),
        since=aired.since(conn),
        cutoff=settings.year_cutoff,
        ch=lambda key: names.get(key, key),
        now=now,
    )


# ---- continuous channel watch -------------------------------------------------------


def _sheet_url(watch_id: int, sheet_path: str | None) -> str | None:
    if not sheet_path:
        return None
    p = Path(sheet_path)
    if not p.exists():
        return None
    return f"/watch/sheets/{watch_id}/{p.name}"


def _airing_link(conn: sqlite3.Connection, airing: sqlite3.Row | None) -> str | None:
    """Where an airing's title should link: our best copy of it if we have one,
    else its TMDB page. There is no per-title page."""
    if airing is None:
        return None
    if airing["title_id"]:
        c = conn.execute(
            "SELECT id FROM copies WHERE title_id = ? ORDER BY height DESC, id LIMIT 1",
            (airing["title_id"],),
        ).fetchone()
        if c is not None:
            return f"/copies/{c['id']}"
    tmdb_id = airing["tmdb_id"]
    if not tmdb_id and airing["title_id"]:
        t = conn.execute(
            "SELECT tmdb_id FROM titles WHERE id = ?", (airing["title_id"],)
        ).fetchone()
        tmdb_id = t["tmdb_id"] if t else None
    if tmdb_id:
        return f"https://www.themoviedb.org/movie/{tmdb_id}"
    return None


WATCH_SIZE = 10
UNKNOWN_SIZE = 10
AIRINGS_SIZE = 20
PROBES_SIZE = 25
WATCH_SORTS = {"enabled": "Enabled first", "name": "Name"}
# Each choice, and its condition. Whether it's on comes first: a paused watch may still
# carry the state it had.
WATCH_STATES = {
    "all": ("All channels", "1"),
    "error": ("Stream error", "w.enabled = 1 AND w.status = 'error'"),
    "streaming": ("Streaming", "w.enabled = 1 AND w.status = 'streaming'"),
    "paused": ("Paused", "w.enabled = 0"),
    "idle": ("Idle", "w.enabled = 1 AND w.status NOT IN ('error', 'streaming')"),
}
# A film on now that will be saved: asked for, wanted anyway, or over and about to be.
SAVING = """a.status = 'watching' AND (a.keep_requested = 1 OR a.ended_at IS NOT NULL
            OR (a.wanted = 1 AND w.auto_record = 1))"""


def _unknown_stretches(
    conn: sqlite3.Connection, now: int, limit: int = -1, offset: int = 0
) -> list[dict]:
    """Stretches nobody could identify that can still be saved, the first to go first, with
    the frames each probe looked at (the denser "-verify" sheet too: it favours title cards)."""
    out = []
    for u in conn.execute(
        """SELECT u.*, w.stream_name, u.started_at + w.keep_hours * 3600 AS until
           FROM watch_unknowns u JOIN stream_watches w ON w.id = u.watch_id
           WHERE u.status = 'open' AND until > ? ORDER BY until, u.id LIMIT ? OFFSET ?""",
        (now, limit, offset),
    ).fetchall():
        sheets = []
        for p in conn.execute(
            """SELECT * FROM watch_probes
               WHERE watch_id = ? AND segment_ts >= ? AND segment_ts < ? ORDER BY segment_ts""",
            (u["watch_id"], u["started_at"], u["ended_at"]),
        ):
            if not p["sheet_path"]:
                continue
            path = Path(p["sheet_path"])
            for f in (path, path.with_name(f"{path.stem}-verify.jpg")):
                url = _sheet_url(u["watch_id"], str(f))
                if url:
                    sheets.append({"url": url, "at": p["segment_ts"], "guess": p["title"]})
        out.append({**dict(u), "sheets": sheets})
    return out


@router.get("/watch", response_class=HTMLResponse)
def watch_page(
    request: Request,
    q: str = "",
    state: str = "all",
    sort: str = "enabled",
    watch_id: str = "",
    page: str = "",
    unknown_page: str = "",
    airing_page: str = "",
    probe_page: str = "",
    conn: sqlite3.Connection = Conn,
):
    from . import openai_auth, recorder

    settings = request.app.state.settings
    here = _here(request)
    now = int(time.time())
    oai_status = openai_auth.OpenAIAuthStore(settings.openai_auth_path).status()
    oai_models = oai_status["available_models"] or list(openai_auth.PREFERRED_MODELS)
    if oai_status["model"] not in oai_models:
        oai_models = [oai_status["model"], *oai_models]

    state, sort = choice(state, WATCH_STATES), choice(sort, WATCH_SORTS)
    on, watched = conn.execute(
        "SELECT count(*) FILTER (WHERE enabled = 1), count(*) FROM stream_watches"
    ).fetchone()
    # Every channel in trouble is named at the top, also when it's filtered out below.
    broken = conn.execute(
        f"SELECT w.* FROM stream_watches w WHERE {WATCH_STATES['error'][1]} ORDER BY w.id"
    ).fetchall()
    where = f"{WATCH_STATES[state][1]} AND instr(fold(w.stream_name), ?)"
    needle = fold(q.strip())
    total = conn.execute(
        f"SELECT count(*) FROM stream_watches w WHERE {where}", (needle,)
    ).fetchone()[0]
    pages = paginate(total, WATCH_SIZE, page, here)
    order = {"enabled": "w.enabled DESC, w.id", "name": "fold(w.stream_name), w.id"}[sort]
    rows = conn.execute(
        f"""SELECT w.*, s.name AS provider_name, s.watch_only,
                   EXISTS (SELECT 1 FROM watch_airings a
                           WHERE a.watch_id = w.id AND {SAVING}) AS saving
            FROM stream_watches w JOIN iptv_sources s ON s.id = w.source_id
            WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?""",
        (needle, pages.size, pages.offset),
    ).fetchall()
    broadcasts = watch.broadcast_counts(conn)
    watches = []
    for w in rows:
        cur = (
            conn.execute(
                "SELECT * FROM watch_airings WHERE id = ?", (w["current_airing_id"],)
            ).fetchone()
            if w["current_airing_id"]
            else None
        )
        last_probe = conn.execute(
            "SELECT * FROM watch_probes WHERE watch_id = ? ORDER BY id DESC LIMIT 1",
            (w["id"],),
        ).fetchone()
        segs = len(recorder.segments(watch.watch_segments_dir(settings, w["id"])))
        interval_s, mode = watch.next_probe_interval_s(conn, w, time.time())
        watches.append(
            {
                "w": w,
                "current": cur,
                "current_link": _airing_link(conn, cur),
                "broadcasts": broadcasts.get(cur["tmdb_id"], []) if cur else [],
                "last_probe": last_probe,
                "sheet_url": _sheet_url(w["id"], last_probe["sheet_path"]) if last_probe else None,
                "segments": segs,
                "next_interval_s": interval_s,
                "probe_mode": mode,
            }
        )

    def airings(where: str, *args: object) -> list[dict]:
        return [
            {
                **dict(a),
                "link": _airing_link(conn, a),
                "broadcasts": broadcasts.get(a["tmdb_id"], []),
                "saved_by": a["ended_at"] + watch.EXPORT_AFTER_S if watch.is_ending(a) else None,
            }
            for a in conn.execute(
                f"""SELECT a.*, w.stream_name, w.auto_record FROM watch_airings a
                    JOIN stream_watches w ON w.id = a.watch_id WHERE {where}""",
                args,
            ).fetchall()
        ]

    # Films on their way to the library stand apart; the history below is everything else.
    scope = int(watch_id) if re.fullmatch(r"[0-9]{1,9}", watch_id) else None
    scoped = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (scope,)).fetchone()
    scope = scoped["id"] if scoped else None
    history = f"NOT ({SAVING}) AND (? IS NULL OR a.watch_id = ?)"
    airing_pages = paginate(
        conn.execute(
            f"""SELECT count(*) FROM watch_airings a JOIN stream_watches w ON w.id = a.watch_id
                WHERE {history}""",
            (scope, scope),
        ).fetchone()[0],
        AIRINGS_SIZE, airing_page, here, key="airing_page",
    )  # fmt: skip
    probe_pages = paginate(
        conn.execute(
            "SELECT count(*) FROM watch_probes WHERE ? IS NULL OR watch_id = ?", (scope, scope)
        ).fetchone()[0],
        PROBES_SIZE, probe_page, here, key="probe_page",
    )  # fmt: skip
    probes = [
        {**dict(p), "sheet_url": _sheet_url(p["watch_id"], p["sheet_path"])}
        for p in conn.execute(
            """SELECT p.*, w.stream_name FROM watch_probes p
               JOIN stream_watches w ON w.id = p.watch_id WHERE ? IS NULL OR p.watch_id = ?
               ORDER BY p.probed_at DESC, p.id DESC LIMIT ? OFFSET ?""",
            (scope, scope, probe_pages.size, probe_pages.offset),
        )
    ]
    stretches, first_gone = conn.execute(
        """SELECT count(*), min(u.started_at + w.keep_hours * 3600) FROM watch_unknowns u
           JOIN stream_watches w ON w.id = u.watch_id
           WHERE u.status = 'open' AND u.started_at + w.keep_hours * 3600 > ?""",
        (now,),
    ).fetchone()
    unknown_pages = paginate(stretches, UNKNOWN_SIZE, unknown_page, here, key="unknown_page")
    providers = conn.execute(
        "SELECT * FROM iptv_sources WHERE enabled = 1 ORDER BY watch_only DESC, priority, id"
    ).fetchall()
    return render(
        request,
        conn,
        "watch.html",
        here=here,
        on=on,
        watched=watched,
        broken=broken,
        watches=watches,
        pages=pages,
        q=q,
        state=state,
        states={k: label for k, (label, _) in WATCH_STATES.items()},
        sort=sort,
        sorts=WATCH_SORTS,
        filtered=bool(needle or state != "all"),
        saving=airings(f"{SAVING} ORDER BY a.started_at, a.id"),
        unknowns=_unknown_stretches(conn, now, unknown_pages.size, unknown_pages.offset),
        unknown_pages=unknown_pages,
        first_gone=first_gone,
        scoped=scoped,
        airings=airings(
            f"{history} ORDER BY a.started_at DESC, a.id DESC LIMIT ? OFFSET ?",
            scope, scope, airing_pages.size, airing_pages.offset,
        ),
        airing_pages=airing_pages,
        airings_open=bool(airing_page or scoped),
        probes=probes,
        probe_pages=probe_pages,
        probes_open=bool(probe_page or scoped),
        providers=providers,
        vision_ready=watch.vision_ready(settings),
        gemini_ready=settings.gemini_api_key is not None,
        openai_key_set=settings.openai_api_key is not None,
        openai_status=oai_status,
        openai_models=oai_models,
    )  # fmt: skip


def _watch_back(to: str | None, msg: str, *, error: bool = False) -> RedirectResponse:
    return back(local_url(to, "/watch", "/watch"), msg, error=error)


@router.get("/watch/search")
def watch_search(source_id: int, q: str = "", conn: sqlite3.Connection = Conn):
    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (source_id,)).fetchone()
    if src is None:
        raise HTTPException(404, "no such source")
    if not q.strip():
        return JSONResponse({"streams": []})
    try:
        hits = streams.search_live_streams(src, q, limit=30)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, streams.scrub(f"could not read source playlist: {e}")) from None
    return JSONResponse(
        {"streams": [{"name": h.name, "group": h.group, "url": h.url} for h in hits]}
    )


@router.post("/watch")
def watch_add(
    request: Request,
    conn: sqlite3.Connection = Conn,
    source_id: int = Form(...),
    stream_name: str = Form(...),
    stream_url: str = Form(...),
    probe_interval_s: int = Form(300),
    keep_hours: int = Form(12),
    reserve_provider: str | None = Form(None),
    auto_record: str | None = Form(None),
):
    try:
        watch.create_watch(
            conn,
            source_id=source_id,
            stream_name=stream_name,
            stream_url=stream_url,
            reserve_provider=bool(reserve_provider),
            auto_record=bool(auto_record),
            probe_interval_s=probe_interval_s,
            keep_hours=keep_hours,
        )
    except ValueError as e:
        return back("/watch", f"Not added: {e}.", error=True)
    msg = f"Watching {stream_name.strip()}."
    if reserve_provider:
        msg += " Source reserved for watching only."
    return back("/watch", msg)


@router.post("/watch/{wid}/toggle")
def watch_toggle(wid: int, next: str = Form(""), conn: sqlite3.Connection = Conn):
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    nxt = 0 if w["enabled"] else 1
    with conn:
        conn.execute("UPDATE stream_watches SET enabled = ? WHERE id = ?", (nxt, wid))
    return _watch_back(next, f"{'Resumed' if nxt else 'Paused'} {w['stream_name']}.")


@router.post("/watch/{wid}/probe")
def watch_probe_now(
    request: Request, wid: int, next: str = Form(""), conn: sqlite3.Connection = Conn
):
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    watcher = getattr(request.app.state, "watcher", None)
    if watcher is not None:
        watcher.trigger_probe(wid)
        return _watch_back(next, f"Probe requested for {w['stream_name']}.")
    return _watch_back(next, "Background watcher is not running.", error=True)


@router.post("/watch/{wid}/delete")
def watch_delete(wid: int, next: str = Form(""), conn: sqlite3.Connection = Conn):
    ending = conn.execute(
        """SELECT detected_title FROM watch_airings
           WHERE watch_id = ? AND status = 'watching' AND ended_at IS NOT NULL""",
        (wid,),
    ).fetchone()
    if ending:
        title = ending["detected_title"] or "A film"
        return _watch_back(next, f"Not removed: {title} is still being saved from it.", error=True)
    with conn:
        r = conn.execute(
            "DELETE FROM stream_watches WHERE id = ? RETURNING stream_name", (wid,)
        ).fetchone()
    return _watch_back(next, f"Removed watch for {r['stream_name']}." if r else "Already gone.")


def _open_unknown(conn: sqlite3.Connection, uid: int) -> sqlite3.Row:
    u = conn.execute(
        "SELECT * FROM watch_unknowns WHERE id = ? AND status = 'open'", (uid,)
    ).fetchone()
    if u is None:
        raise HTTPException(404, "no such stretch")
    return u


@router.post("/watch/unknown/{uid}/save")
def watch_unknown_save(
    request: Request,
    uid: int,
    tmdb_id: str = Form(""),
    next: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    u = _open_unknown(conn, uid)
    ref = parse_tmdb_ref(tmdb_id)
    if ref is None:
        return _watch_back(next, "Not saved: paste the film's TMDB link or ID.", error=True)
    tmdb = request.app.state.tmdb
    if tmdb is None:
        return _watch_back(next, "Not saved: TMDB_API_KEY is not set.", error=True)
    try:
        film = tmdb.movie_details(ref)
    except Exception as e:  # noqa: BLE001
        return _watch_back(
            next, f"Not saved: no TMDB film with ID {ref} ({e.__class__.__name__}).", error=True
        )
    out = watch.save_unknown(
        conn,
        request.app.state.settings,
        u,
        tmdb_id=film.tmdb_id,
        title=film.title or film.original_title,
        year=film.year,
    )
    if out is None:
        return _watch_back(next, "No buffered segments left for that stretch.", error=True)
    return _watch_back(next, f"Saved {out.name} and queued for ingest.")


@router.post("/watch/unknown/{uid}/dismiss")
def watch_unknown_dismiss(
    uid: int, next: str = Form(""), conn: sqlite3.Connection = Conn
):
    u = _open_unknown(conn, uid)
    with conn:
        conn.execute("UPDATE watch_unknowns SET status = 'dismissed' WHERE id = ?", (u["id"],))
    return _watch_back(next, "Taken off the list.")


@router.post("/watch/airings/{aid}/save")
def watch_airing_save(
    request: Request, aid: int, next: str = Form(""), conn: sqlite3.Connection = Conn
):
    air = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    if air is None:
        raise HTTPException(404, "no such airing")
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (air["watch_id"],)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    if watch.request_save(conn, w, air):
        return _watch_back(next, f"Will save {air['detected_title'] or 'it'} once it ends.")
    out = watch.export_airing(conn, request.app.state.settings, w, air)
    if out is None:
        return _watch_back(next, "No buffered segments left for that airing.", error=True)
    return _watch_back(next, f"Saved {out.name} and queued for ingest.")


@router.post("/watch/airings/{aid}/unsave")
def watch_airing_unsave(aid: int, next: str = Form(""), conn: sqlite3.Connection = Conn):
    air = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    if air is None:
        raise HTTPException(404, "no such airing")
    watch.cancel_save(conn, air)
    return _watch_back(next, f"Won't save {air['detected_title'] or 'it'}.")


@router.get("/watch/sheets/{wid}/{name}")
def watch_sheet(request: Request, wid: int, name: str):
    if not re.fullmatch(r"\d+(?:-verify)?\.jpg", name):
        raise HTTPException(404, "not found")
    path = watch.watch_sheets_dir(request.app.state.settings, wid) / name
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/jpeg")


_OPENAI_NEXT_COOKIE = "openai_oauth_next"
_OPENAI_NEXT_ALLOWLIST = {
    "/watch": "/watch",
    "watch": "/watch",
    "/clips": "/clips",
    "clips": "/clips",
}


def _openai_return_to(next_param: str | None = None, request: Request | None = None) -> str:
    cand = (next_param or "").strip().strip('"')
    if cand in _OPENAI_NEXT_ALLOWLIST:
        return _OPENAI_NEXT_ALLOWLIST[cand]
    if request is not None:
        cookie_val = (request.cookies.get(_OPENAI_NEXT_COOKIE) or "").strip().strip('"')
        if cookie_val in _OPENAI_NEXT_ALLOWLIST:
            return _OPENAI_NEXT_ALLOWLIST[cookie_val]
    return "/watch"


@router.post("/watch/openai/start")
def watch_openai_start(request: Request, next: str = Form("")):
    from . import openai_auth

    settings = request.app.state.settings
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    redirect_uri = f"http://localhost:{settings.http_port}/watch/openai/callback"
    auth_url = store.start_oauth(redirect_uri=redirect_uri, app_name="Aircheck")
    dest = _openai_return_to(next)
    host = (request.url.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        resp: RedirectResponse = RedirectResponse(auth_url, status_code=303)
    else:
        resp = back(
            dest, "Sign-in started — open the ChatGPT link below and paste the redirect URL."
        )
    resp.set_cookie(
        _OPENAI_NEXT_COOKIE,
        dest.lstrip("/"),
        max_age=900,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@router.api_route("/watch/{wid}/live.m3u8", methods=["GET", "HEAD"])
def watch_live_playlist(request: Request, wid: int):
    """The channel as HLS, from the watch's own buffer: no extra stream connection."""
    seg_dir = watch.watch_segments_dir(request.app.state.settings, wid)
    text = watch.live_playlist(seg_dir, wid)
    if text is None:
        raise HTTPException(404, "nothing buffered yet")
    return Response(
        "" if request.method == "HEAD" else text,
        media_type="application/vnd.apple.mpegurl",
        headers={"Cache-Control": "no-store"},
    )


@router.api_route("/watch/{wid}/live/{name}", methods=["GET", "HEAD"])
def watch_live_segment(request: Request, wid: int, name: str):
    if not re.fullmatch(r"\d+\.ts", name):
        raise HTTPException(404, "not found")
    path = watch.watch_segments_dir(request.app.state.settings, wid) / name
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="video/mp2t")


@router.get("/watch/openai/callback")
def watch_openai_callback(
    request: Request,
    code: str = "",
    state: str = "",
    client_id: str = "",
    error: str = "",
    error_description: str = "",
):
    from . import openai_auth

    dest = _openai_return_to(request=request)
    if error:
        resp = back(
            dest, f"ChatGPT sign-in cancelled: {error} {error_description}".strip(), error=True
        )
        resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
        return resp
    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    try:
        st = store.complete_oauth(code=code, state=state, client_id=client_id or None)
    except Exception as e:  # noqa: BLE001
        resp = back(dest, f"ChatGPT sign-in failed: {e}", error=True)
        resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
        return resp
    who = st["email"] or "ChatGPT"
    resp = back(dest, f"Connected {who} ({st['model']}, mode: {st['mode']}).")
    resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
    return resp


@router.post("/watch/openai/complete")
def watch_openai_complete(
    request: Request,
    callback_url: str = Form(...),
    next: str = Form(""),
):
    from . import openai_auth

    dest = _openai_return_to(next, request)
    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    try:
        st = store.complete_oauth_from_url(callback_url)
    except Exception as e:  # noqa: BLE001
        resp = back(dest, f"ChatGPT sign-in failed: {e}", error=True)
        resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
        return resp
    who = st["email"] or "ChatGPT"
    resp = back(dest, f"Connected {who} ({st['model']}, mode: {st['mode']}).")
    resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
    return resp


@router.post("/watch/openai/config")
def watch_openai_config(
    request: Request,
    mode: str = Form("all"),
    model: str = Form("gpt-5-mini"),
    next: str = Form(""),
):
    from . import openai_auth

    dest = _openai_return_to(next, request)
    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    st = store.update_preferences(mode=mode, model=model)
    return back(dest, f"Updated ChatGPT settings: {st['model']} ({st['mode']}).")


@router.post("/watch/openai/logout")
def watch_openai_logout(request: Request, next: str = Form("")):
    from . import openai_auth

    dest = _openai_return_to(next, request)
    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    store.logout()
    resp = back(dest, "Signed out of ChatGPT.")
    resp.delete_cookie(_OPENAI_NEXT_COOKIE, path="/")
    return resp


# ---- voice recognition --------------------------------------------------------------


def _voice_back(
    to: str | None, msg: str, default: str = "/voice", *, error: bool = False
) -> RedirectResponse:
    return back(local_url(to, default), msg, error=error)


VOICE_SIZE = 20
VOICE_SORTS = {"desc": "Highest %", "asc": "Lowest %"}
# Each tab's rows: the voices it lists, and the dub checks.
VOICE_STATUS = {
    "actors": (("suggested",), ()),
    "dubs": ((), ("suggested",)),
    "applied": (("accepted", "auto"), ("accepted",)),
    "rejected": (("rejected",), ("rejected",)),
}


def _voice_rows(conn, settings, args: dict, keep: set[str] = frozenset()) -> list[dict]:
    """The ids of the two review tabs, best or worst score first."""
    dubs = args.get("tab") == "dubs"
    copy_id = args.get("copy_id", "")
    order = (voice.dub_check_order if dubs else voice.prediction_order)(
        conn, ("suggested",), sort=args.get("sort", "desc"), q=args.get("q", ""),
        copy_id=int(copy_id) if copy_id.isdigit() else None, keep=keep,
    )  # fmt: skip
    return [{"key": k, "waits": waits} for k, waits in order]


class _VoiceQueue(ReviewQueue):
    def holds(self, origin: str) -> bool:
        return super().holds(origin) and query_of(origin).get("tab") in ("actors", "dubs")


VOICES = _VoiceQueue(
    "/voice", VOICE_SIZE, _voice_rows, lambda key, origin: with_query(origin, open=key),
    lambda origin: with_query(origin, view="list"),
)  # fmt: skip


def _voice_tabs(stats: dict) -> list[tuple[str, str]]:
    def tab(name: str, n: int, url: str) -> tuple[str, str]:
        return (f"{name} · {n}" if n else name, url)

    return [
        tab("Actor review", stats["actor_pending"], "/voice?tab=actors"),
        tab("Dub checks", stats["dub_pending"], "/voice?tab=dubs"),
        tab(
            "Confirmed & auto", stats["accepted"] + stats["auto_applied"], "/voice?tab=applied"
        ),
        tab("Rejected", stats["rejected"], "/voice?tab=rejected"),
        tab("Voice actors", stats["enrolled_actors"], "/voice/actors"),
    ]


@router.get("/voice", response_class=HTMLResponse)
def voice_page(
    request: Request,
    tab: str | None = None,
    sort: str = "desc",
    q: str = "",
    copy_id: str = "",
    view: str = "",
    open: str = "",  # noqa: A002
    page: str = "",
    dub_page: str = "",
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    stats = voice.summary(conn)
    if tab is None:
        tab = "dubs" if stats["dub_pending"] > 0 else "actors"
    else:
        tab = choice(tab, VOICE_STATUS)
    sort = choice(sort, VOICE_SORTS)
    here = with_query(_here(request), tab=tab)
    origin = with_query(here, open=None, page=None, dub_page=None, view=None)
    film = None
    if copy_id.isdigit():
        film = conn.execute(
            """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.kind AS t_kind
               FROM copies c LEFT JOIN titles t ON t.id = c.title_id WHERE c.id = ?""",
            (int(copy_id),),
        ).fetchone()
    ctx: dict[str, object] = {}
    reviewing = tab in ("actors", "dubs") and view != "list"
    if reviewing:
        # One at a time: the one asked for, or the next when that has been decided meanwhile.
        queue = VOICES.queue(conn, settings, origin, open or None)
        at = open if open in queue.waiting else queue.first(queue.rest()) or queue.first()
        if at:
            queue.at = at
            ahead = [k for k in queue.rest() if k in queue.waiting][:2]
            fetch = voice.list_dub_checks if tab == "dubs" else voice.list_predictions
            found = {str(x["id"]): x for x in fetch(conn, ids=[at, *ahead], **(
                {} if tab == "dubs" else {"statuses": ()}))}  # fmt: skip
            ctx = {
                "now": found[at],
                "ahead": [(found[k], VOICES.page(k, origin)) for k in ahead],
                "place": VOICES.place(conn, settings, origin, at),
                "moved_on": bool(open) and open != at,
            }
            ctx["place"]["list"] = with_query(ctx["place"]["list"], view="list")
    else:
        voices, dubs = VOICE_STATUS[tab]
        args = {"sort": sort, "q": q, "copy_id": film["id"] if film else None}
        order = [k for k, _ in voice.prediction_order(conn, voices, **args)] if voices else []
        pages = paginate(len(order), VOICE_SIZE, page, here)
        dub_order = [k for k, _ in voice.dub_check_order(conn, dubs, **args)] if dubs else []
        dub_pages = paginate(
            len(dub_order), VOICE_SIZE, page if tab == "dubs" else dub_page, here,
            "page" if tab == "dubs" else "dub_page",
        )  # fmt: skip
        ctx = {
            "pages": pages,
            "predictions": voice.list_predictions(
                conn, statuses=(), sort=sort,
                ids=order[pages.offset : pages.offset + pages.size],
            ),
            "dub_pages": dub_pages,
            "dub_checks": voice.list_dub_checks(
                conn, sort=sort,
                ids=dub_order[dub_pages.offset : dub_pages.offset + dub_pages.size],
            ),
            "review_url": origin,
        }  # fmt: skip

    backfill_job = conn.execute(
        """SELECT status, progress FROM jobs WHERE type = 'voice_backfill'
           AND status IN ('running', 'queued')
           ORDER BY status = 'running' DESC, id LIMIT 1"""
    ).fetchone()
    enroll_job = conn.execute(
        """SELECT status, progress FROM jobs WHERE type = 'voice_enroll'
           AND (status = 'running' OR (status = 'queued' AND run_after <= unixepoch() + 60))
           ORDER BY status = 'running' DESC, id LIMIT 1"""
    ).fetchone()
    return render(
        request, conn, "voice.html",
        stats=stats, tabs=_voice_tabs(stats), tab=tab, sort=sort, sorts=VOICE_SORTS, q=q,
        film=film, film_name=copy_name(film) if film else "", reviewing=reviewing,
        here=here, origin=origin,
        clear=with_query(origin, q=None, copy_id=None, view=view or None),
        missing_models=voice.missing_models(settings.models_dir),
        voice_enabled=settings.voice_enabled,
        backfill_job=backfill_job,
        backfill_progress=json.loads(backfill_job["progress"])
        if backfill_job and backfill_job["progress"]
        else None,
        enroll_job=enroll_job,
        enroll_progress=json.loads(enroll_job["progress"])
        if enroll_job and enroll_job["progress"]
        else None,
        **ctx,
    )  # fmt: skip


ACTORS_SIZE = 30
ACTOR_SORTS = {"films": "Most films", "name": "Name A–Z", "speech": "Most speech"}


@router.get("/voice/actors", response_class=HTMLResponse)
def voice_actors_page(
    request: Request,
    q: str = "",
    sort: str = "films",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    sort = choice(sort, ACTOR_SORTS)
    pages = paginate(voice.count_actors(conn, q), ACTORS_SIZE, page, _here(request))
    return render(
        request, conn, "voice_actors.html",
        tabs=_voice_tabs(voice.summary(conn)), pages=pages, q=q, sort=sort, sorts=ACTOR_SORTS,
        actors=voice.list_actors(conn, q=q, sort=sort, limit=pages.size, offset=pages.offset),
    )  # fmt: skip


@router.get("/voice/clip/{copy_id}")
def voice_clip(
    request: Request,
    copy_id: int,
    start: float,
    end: float,
    conn: sqlite3.Connection = Conn,
):
    c = conn.execute("SELECT path FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None or not Path(c["path"]).is_file():
        raise HTTPException(404, "copy not found on disk")
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise HTTPException(400, "invalid clip range")
    clamped_end = min(end, start + 15.0)
    clip_path = voice.render_clip(
        Path(c["path"]),
        copy_id,
        start,
        clamped_end,
        request.app.state.settings.voice_clips_dir,
    )
    if not clip_path or not Path(clip_path).is_file():
        raise HTTPException(404, "clip could not be rendered")
    return FileResponse(
        clip_path,
        media_type="audio/mpeg",
        headers={"Cache-Control": "max-age=86400"},
    )


def _voice_decision(
    request: Request, conn, next: str, default: str, key: int, then: str | None, was: str  # noqa: A002
) -> Decision:
    origin = local_url(next, default)
    if then is not None:
        origin = with_query(origin, open=None, page=None)
    return Decision(request, conn, VOICES, origin, key, then, was)


@router.post("/voice/predictions/{pred_id}/{action}")
def voice_prediction_action(
    request: Request,
    pred_id: int,
    action: str,
    next: str = Form("/voice?tab=actors"),
    then: str | None = Form(None),
    was: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    does = {
        "accept": (voice.accept_prediction, "Confirmed"),
        "reject": (voice.reject_prediction, "Rejected"),
        "reset": (voice.reset_prediction, "Moved back to review:"),
    }.get(action)
    if does is None:
        raise HTTPException(404, f"unknown action {action}")
    step = _voice_decision(request, conn, next, "/voice?tab=actors", pred_id, then, was)
    if step.stale:
        return step.nothing_changed()
    names = voice.list_predictions(conn, statuses=(), ids=[pred_id])
    if does[0](conn, pred_id) is None or not names:
        raise HTTPException(404, "no such prediction")
    return step.go(f"{does[1]} {names[0]['actor_name']} in {names[0]['title'] or 'this film'}.")


@router.post("/voice/dubs/{check_id}/{action}")
def voice_dub_action(
    request: Request,
    check_id: int,
    action: str,
    next: str = Form("/voice?tab=dubs"),
    then: str | None = Form(None),
    was: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    if action not in ("accept", "reject"):
        raise HTTPException(404, f"unknown action {action}")
    step = _voice_decision(request, conn, next, "/voice?tab=dubs", check_id, then, was)
    if step.stale:
        return step.nothing_changed()
    if action == "reject":
        if voice.reject_dub_check(conn, check_id) is None:
            raise HTTPException(404, "no such dub check")
        return step.go("Rejected the dub check.")
    row = voice.accept_dub_check(conn, check_id)
    if row is None:
        raise HTTPException(404, "no such dub check")
    studio, copy_id = row["studio"], row["copy_id"]
    if not studio:
        return step.go("Confirmed dub.")
    c = conn.execute("SELECT path FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c and Path(c["path"]).exists():
        ing = Ingester(request.app.state.settings, conn, Matcher(conn, None), None, refresh=None)
        try:
            ing.relabel(copy_id, studio)
        except IngestError as e:
            return step.go(f"Dub confirmed, but could not relabel copy: {e}.", error=True)
        refresh = request.app.state.refresh
        if refresh:
            refresh()
        return step.go(f"Confirmed dub ({studio}) and relabeled copy.")
    with conn:
        conn.execute("UPDATE copies SET dub_label = ? WHERE id = ?", (studio, copy_id))
    return step.go(f"Confirmed dub ({studio}).")


@router.post("/voice/run/{action}")
def voice_run_action(
    action: str,
    next: str = Form("/voice"),
    conn: sqlite3.Connection = Conn,
):
    if action == "backfill":
        busy = conn.execute(
            "SELECT 1 FROM jobs WHERE type = 'voice_backfill' AND status IN ('running', 'queued')"
        ).fetchone()
        if busy:
            return _voice_back(next, "Voice analysis is already queued or running.")
        jobs.enqueue(conn, "voice_backfill", {})
        return _voice_back(next, "Queued voice analysis for missing films.")
    if action == "enroll":
        running = conn.execute(
            "SELECT 1 FROM jobs WHERE type = 'voice_enroll' AND status = 'running'"
        ).fetchone()
        if running:
            return _voice_back(next, "Voice enrollment is running right now.")
        with conn:
            moved = conn.execute(
                """UPDATE jobs SET run_after = unixepoch(), updated_at = unixepoch()
                   WHERE id = (SELECT id FROM jobs WHERE type = 'voice_enroll'
                               AND status = 'queued' ORDER BY run_after, id LIMIT 1)"""
            ).rowcount
        if not moved:
            jobs.enqueue(conn, "voice_enroll", {"repeat": False})
        return _voice_back(next, "Queued voiceprint enrollment and scoring.")
    raise HTTPException(404, f"unknown action {action}")


@router.post("/voice/analyze/{copy_id}")
def voice_analyze_copy(
    copy_id: int,
    force: str = Form(""),
    next: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    if not conn.execute("SELECT 1 FROM copies WHERE id = ?", (copy_id,)).fetchone():
        raise HTTPException(404, "no such copy")
    default = f"/copies/{copy_id}"
    if jobs.pending(conn, "voice_analyze", "copy_id", copy_id):
        return _voice_back(
            next or default, "Voice analysis is already queued for this copy.", default
        )
    jobs.enqueue(conn, "voice_analyze", {"copy_id": copy_id, "force": bool(force)})
    return _voice_back(next or default, "Voice analysis queued for this copy.", default)


# ---- publish dashboard ----------------------------------------------------


def _publish_back(to: str | None, msg: str, *, error: bool = False) -> RedirectResponse:
    return back(local_url(to, "/publish"), msg, error=error)


PUBLISH_SIZE = 40
PUBLISH_FILTERS = {"all": "All copies", "unpublished": "Unpublished", "published": "Published"}
PUBLISH_SORTS = {"status": "By status", "title": "Title A–Z", "year": "Year", "size": "Largest"}


@router.get("/publish", response_class=HTMLResponse)
def publish_page(
    request: Request,
    filter: str = "all",  # noqa: A002
    q: str = "",
    sort: str = "status",
    page: str = "",
    conn: sqlite3.Connection = Conn,
):
    data = publish.dashboard(
        conn,
        request.app.state.settings,
        filter_mode=filter,
        q=q,
        sort=choice(sort, PUBLISH_SORTS),
    )
    here = _here(request)
    pages = paginate(len(data["items"]), PUBLISH_SIZE, page, here)
    return render(
        request,
        conn,
        "publish.html",
        stats=data["stats"],
        items=data["items"][pages.offset : pages.offset + pages.size],
        pages=pages,
        filter=data["filter"],
        filters=PUBLISH_FILTERS,
        sort=choice(sort, PUBLISH_SORTS),
        sorts=PUBLISH_SORTS,
        q=q,
        filtered=bool(q.strip() or data["filter"] != "all"),
        back_url=here,
    )


@router.post("/publish/pause")
def publish_pause(
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    publish.pause(conn)
    return _publish_back(next, "Publishing paused. Queued and running uploads will hold.")


@router.post("/publish/resume")
def publish_resume(
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    woken = publish.resume(conn)
    msg = (
        f"Publishing resumed; woke {woken} deferred job{'s' if woken != 1 else ''}."
        if woken
        else "Publishing resumed."
    )
    return _publish_back(next, msg)


@router.post("/publish/auto")
def publish_auto_toggle(
    enabled: str | None = Form(None),
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    if enabled is None:
        target = not publish.is_auto(conn)
    else:
        target = enabled.strip().lower() in ("1", "true", "on", "yes")
    publish.set_auto(conn, target)
    return _publish_back(
        next,
        "Overnight auto-publish enabled." if target else "Overnight auto-publish disabled.",
    )


@router.post("/publish/settings")
def publish_settings(
    strategy: str = Form("c"),
    max_gb: str = Form(str(publish.DEFAULT_MAX_GB)),
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    try:
        strat = publish.set_strategy(conn, strategy)
        cap = publish.set_max_gb(conn, float(max_gb))
    except ValueError as exc:
        return _publish_back(next, f"Could not save settings: {exc}.", error=True)
    return _publish_back(
        next, f"Saved publish settings: strategy {strat.upper()}, max {cap:g} GB."
    )


@router.post("/publish/copy/{copy_id}")
def publish_queue_copy(
    copy_id: int,
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    row = conn.execute(
        """SELECT c.id, t.title_sq, t.title_en FROM copies c
           LEFT JOIN titles t ON t.id = c.title_id
           WHERE c.id = ?""",
        (copy_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "no such copy")
    name = row["title_sq"] or row["title_en"] or f"copy #{copy_id}"
    jid = publish.queue_copy(conn, copy_id, now=True)
    if jid is None:
        return _publish_back(next, f"{name} is already queued or running.")
    note = " (publishing is currently paused)" if publish.is_paused(conn) else ""
    return _publish_back(next, f"Queued {name} for publishing{note}.")


@router.post("/publish/batch")
def publish_queue_batch(
    count: int = Form(1),
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    if count <= 0:
        return _publish_back(next, "Batch size must be positive.", error=True)
    ids = publish.queue_batch(conn, min(count, 100), now=True)
    if not ids:
        return _publish_back(next, "No unpublished copies available to queue.", error=True)
    note = " (publishing is currently paused)" if publish.is_paused(conn) else ""
    return _publish_back(
        next, f"Queued {len(ids)} cop{'y' if len(ids) == 1 else 'ies'} for publishing{note}."
    )


@router.post("/publish/clear-queue")
def publish_clear_queue(
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    n = publish.clear_queue(conn)
    msg = (
        f"Cleared {n} queued publish job{'s' if n != 1 else ''}."
        if n
        else "Publish queue was already empty."
    )
    return _publish_back(next, msg)


@router.post("/publish/export")
def publish_export_catalog(
    request: Request,
    next: str = Form("/publish"),
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    if settings.publish_out_dir is None:
        return _publish_back(next, "PUBLISH_OUT_DIR is not configured.", error=True)
    cat = publish.export_catalog(conn, settings, out_dir=settings.publish_out_dir)
    dubs = sum(len(m["dubs"]) for m in cat["movies"])
    return _publish_back(
        next,
        f"Exported {len(cat['movies'])} movies ({dubs} dubs) to catalog.json.",
    )
