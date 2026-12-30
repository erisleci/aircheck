"""The web UI (docs/DESIGN.md, "Web UI"): catalog, review, downloads and missing.

Plain server-rendered pages with forms; no JavaScript needed. Anything slow (moving a
file through ingest again) becomes a job, so a page never waits on ffmpeg.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode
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

from . import db, jobs, media, publish, reference, sources, tracker, trim, voice, watch, window
from .ingest import Ingester, IngestError
from .matcher import Matcher, Query, search
from .normalize import person_key
from .tmdb import is_tv_link, parse_tmdb_ref
from .wanted import label_key, why_not_wanted

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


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


def back(url: str, msg: str | None = None, **params: object) -> RedirectResponse:
    q = {k: v for k, v in params.items() if v is not None}
    if msg:
        q["msg"] = msg
    return RedirectResponse(url + (f"?{urlencode(q)}" if q else ""), status_code=303)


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
templates.env.filters["mmss"] = _mmss


def counts(conn: sqlite3.Connection, year_cutoff: int) -> dict[str, int]:
    r = conn.execute(
        """SELECT
             (SELECT count(*) FROM copies WHERE title_id IS NULL) AS unsorted,
             (SELECT count(*) FROM site_items WHERE status = 'new' AND title_id IS NULL
                AND (year IS NULL OR year < :cutoff)) AS posts,
             (SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')) AS queued,
             (SELECT count(*) FROM jobs WHERE status = 'failed') AS failed,
             (SELECT count(*) FROM ref_titles WHERE kind = 'movie'
                AND match IN ('review', 'none')) AS refs,
             (SELECT count(DISTINCT c.title_id) FROM copies c JOIN titles t ON t.id = c.title_id
                WHERE t.kind = 'movie') AS films,
             (SELECT count(*) FROM copies WHERE needs_episode = 1) AS episodes,
             (SELECT count(*) FROM series_follow) AS following,
             (SELECT count(*) FROM recordings WHERE status = 'recording') AS recording,
             (SELECT count(*) FROM recordings WHERE status = 'scheduled') AS scheduled,
             (SELECT count(*) FROM stream_watches WHERE enabled = 1) AS watching,
             (SELECT count(*) FROM copies WHERE needs_trim = 1) AS trim,
             (SELECT count(*) FROM voice_predictions WHERE status = 'suggested')
               + (SELECT count(*) FROM voice_dub_checks WHERE status = 'suggested') AS voices,
             (SELECT count(*) FROM jobs WHERE type IN ('publish', 'publish_upload')
                AND status IN ('queued', 'running')) AS publish_active""",
        {"cutoff": year_cutoff},
    ).fetchone()
    missing = len(sources.missing_items(conn, year_cutoff=year_cutoff))
    return {
        **dict(r),
        "missing": missing,
        "review": r["unsorted"] + r["posts"] + r["refs"],
    }


def render(request: Request, conn: sqlite3.Connection, page: str, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        page,
        {
            "counts": counts(conn, request.app.state.settings.year_cutoff),
            "msg": request.query_params.get("msg"),
            "when": lambda ts: _fmt_time(request, ts),
            "now_ts": int(time.time()),
            **ctx,
        },
    )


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


# ---- catalog --------------------------------------------------------------


@router.get("/", response_class=HTMLResponse)
def catalog(request: Request, q: str = "", conn: sqlite3.Connection = Conn):
    sql = """SELECT t.*, EXISTS (SELECT 1 FROM want_other_dub w WHERE w.title_id = t.id)
                 AS other_dub
             FROM titles t WHERE t.kind = 'movie'
             AND EXISTS (SELECT 1 FROM copies c WHERE c.title_id = t.id)"""
    args: list[object] = []
    if q.strip():
        like = f"%{q.strip()}%"
        sql += " AND (t.title_sq LIKE ? OR t.title_en LIKE ? OR t.original_title LIKE ?)"
        args += [like, like, like]
    sql += " ORDER BY coalesce(t.title_sq, t.title_en, t.original_title) COLLATE NOCASE"
    titles = conn.execute(sql, args).fetchall()
    copies: dict[int, list] = {}
    for c in conn.execute("SELECT * FROM copies WHERE title_id IS NOT NULL ORDER BY id"):
        copies.setdefault(c["title_id"], []).append(c)
    films = [{"t": t, "name": display_title(t), "copies": copies.get(t["id"], [])} for t in titles]
    return render(request, conn, "catalog.html", films=films, q=q)


@router.get("/copies/{copy_id}", response_class=HTMLResponse)
def copy_page(request: Request, copy_id: int, conn: sqlite3.Connection = Conn):
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        raise HTTPException(404, "no such copy")
    t = None
    other_dub = False
    if c["title_id"] is not None:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
        other_dub = bool(
            conn.execute(
                "SELECT 1 FROM want_other_dub WHERE title_id = ?", (c["title_id"],)
            ).fetchone()
        )
    review = json.loads(c["review"]) if c["review"] else None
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
        c=c,
        t=t,
        name=display_title(t) if t else Path(c["path"]).stem,
        notes=json.loads(c["health_notes"]) if c["health_notes"] else [],
        lang=json.loads(c["lang_check"]) if c["lang_check"] else None,
        review=review,
        other_dub=other_dub,
        pending=pending,
        voice=voice.copy_voice_info(conn, copy_id),
        voice_pending=voice_pending,
        on_disk=Path(c["path"]).exists(),
    )


@router.post("/copies/{copy_id}/label")
def copy_label(
    request: Request,
    copy_id: int,
    label: str = Form(""),
    next: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    to = next if next.startswith("/") and not next.startswith("//") else f"/copies/{copy_id}"
    ing = Ingester(request.app.state.settings, conn, Matcher(conn, None), None, refresh=None)
    try:
        ing.relabel(copy_id, label)
    except IngestError as e:
        return back(to, str(e))
    refresh = request.app.state.refresh
    if refresh:
        refresh()
    return back(to, f"Label saved: {label}." if label else "Label saved.")


@router.post("/copies/{copy_id}/delete")
def copy_delete(request: Request, copy_id: int, conn: sqlite3.Connection = Conn):
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        return back("/", "Already deleted.")
    t = None
    if c["title_id"] is not None:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
    name = display_title(t) if t else Path(c["path"]).stem
    ing = Ingester(request.app.state.settings, conn, Matcher(conn, None), None, refresh=None)
    try:
        ing.delete_copy(copy_id)
    except IngestError as e:
        return back(f"/copies/{copy_id}", str(e))
    refresh = request.app.state.refresh
    if refresh:
        refresh()
    return back("/", f"Deleted {name}. The file is in trash/ if you want it back.")


@router.post("/titles/{title_id}/other-dub")
def other_dub(
    title_id: int, want: str = Form(""), next: str = Form("/"), conn: sqlite3.Connection = Conn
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
    return back(next if next.startswith("/") and not next.startswith("//") else "/", msg)


# ---- review ---------------------------------------------------------------


@router.get("/review", response_class=HTMLResponse)
def review(request: Request, conn: sqlite3.Connection = Conn):
    unsorted = []
    for c in conn.execute("SELECT * FROM copies WHERE title_id IS NULL ORDER BY id"):
        r = json.loads(c["review"]) if c["review"] else {}
        pending = conn.execute(
            """SELECT 1 FROM jobs WHERE status IN ('queued', 'running') AND type = 'refile'
               AND json_extract(payload, '$.copy_id') = ?""",
            (c["id"],),
        ).fetchone()
        unsorted.append(
            {
                "c": c,
                "name": Path(c["path"]).name,
                "hints": r.get("hints", {}),
                "candidates": r.get("candidates", [])[:4],
                "pending": bool(pending),
            }
        )
    # A post from the cutoff year on can't be wanted, so it isn't worth matching by hand.
    posts = conn.execute(
        """SELECT * FROM site_items WHERE status = 'new' AND title_id IS NULL
           AND (year IS NULL OR year < ?) ORDER BY year, title_sq""",
        (request.app.state.settings.year_cutoff,),
    ).fetchall()
    refs = []
    for r in conn.execute(
        """SELECT * FROM ref_titles WHERE kind = 'movie' AND match IN ('review', 'none')
           ORDER BY animated DESC, year, title_en"""
    ):
        refs.append({"r": r, "candidates": json.loads(r["candidates"] or "[]")[:4]})
    return render(request, conn, "review.html", unsorted=unsorted, posts=posts, refs=refs)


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


@router.get("/match/{kind}/{item_id}", response_class=HTMLResponse)
def match_page(
    request: Request,
    kind: str,
    item_id: int,
    q: str | None = None,
    year: str | None = None,
    conn: sqlite3.Connection = Conn,
):
    row, query, default = _target(conn, kind, item_id)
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
        error = "TMDB_API_KEY is not set, so search is off. Enter a TMDB ID instead."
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
            for lang in ("en-US", "sq-AL"):
                for m in search(tmdb, text, lang, year_n):
                    if m.tmdb_id not in seen:
                        seen.add(m.tmdb_id)
                        found.append(m)
            if year_n:
                # Films from around the source's year first, then TMDB's order.
                found.sort(key=lambda m: m.year is None or abs(m.year - year_n) > 1)
            results = (results + found)[:12]
    return render(
        request,
        conn,
        "match.html",
        kind=kind,
        row=row,
        query=query,
        text=text,
        year=year_n,
        results=results,
        error=error,
    )


@router.post("/match/{kind}/{item_id}")
def match_pick(
    request: Request,
    kind: str,
    item_id: int,
    tmdb_id: str = Form(...),
    conn: sqlite3.Connection = Conn,
):
    row, query, _ = _target(conn, kind, item_id)
    if is_tv_link(tmdb_id):
        return back(f"/match/{kind}/{item_id}", SERIES_MSG)
    ref = parse_tmdb_ref(tmdb_id)
    if ref is None:
        return back(
            f"/match/{kind}/{item_id}",
            f"{tmdb_id.strip()!r} isn't a TMDB ID. Use the number, e.g. 10681, or the film's link.",
        )
    tmdb_id = ref
    settings = request.app.state.settings
    matcher = Matcher(conn, request.app.state.tmdb)
    try:
        title_id = matcher.confirm(query, tmdb_id=tmdb_id)
    except Exception as e:  # noqa: BLE001
        return back(f"/match/{kind}/{item_id}", f"Could not load TMDB film {tmdb_id}: {e}")
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (title_id,)).fetchone()
    name = f"{display_title(t)} ({t['year']})" if t["year"] else display_title(t)

    if kind == "ref":
        reference.confirm(conn, item_id, title_id)
        jobs.enqueue(conn, "nfo", {"title_id": title_id})
        return back(f"/archive/{item_id}", f"Matched to {name}.")

    if kind == "copy":
        jobs.enqueue(conn, "refile", {"copy_id": item_id, "tmdb_id": tmdb_id})
        return back(
            "/review" if row["title_id"] is None else f"/copies/{item_id}",
            f"Filing it as {name}. It moves in a minute or two.",
        )

    with conn:
        conn.execute("UPDATE site_items SET title_id = ? WHERE id = ?", (title_id, item_id))
    reason = why_not_wanted(
        conn, title_id, year_cutoff=settings.year_cutoff, dub_label=row["dub_label"]
    )
    if not sources.can_fetch(row["site"]):
        with conn:
            conn.execute("UPDATE site_items SET status = 'missing' WHERE id = ?", (item_id,))
        if reason is None:
            return back(
                "/review",
                f"Matched to {name}. {row['site']} can't be downloaded from yet,"
                " so it's on the Missing page.",
            )
        return back("/review", f"Matched to {name}. Not wanted: {reason}.")
    if reason is None:
        sources.queue(conn, item_id)
        return back("/review", f"Matched to {name} and queued for tonight's downloads.")
    return back("/review", f"Matched to {name}. Not downloading it: {reason}.")


@router.post("/ref/{ref_id}/skip")
def ref_skip(ref_id: int, conn: sqlite3.Connection = Conn):
    with conn:
        conn.execute("UPDATE ref_titles SET match = 'skipped' WHERE id = ?", (ref_id,))
    return back("/review", "Set aside.")


@router.post("/site/{item_id}/skip")
def site_skip(item_id: int, conn: sqlite3.Connection = Conn):
    with conn:
        conn.execute("UPDATE site_items SET status = 'skipped' WHERE id = ?", (item_id,))
    return back("/review", "Skipped.")


# ---- downloads and jobs ---------------------------------------------------


@router.get("/downloads", response_class=HTMLResponse)
def downloads(request: Request, conn: sqlite3.Connection = Conn):
    settings = request.app.state.settings
    rows = conn.execute(
        """SELECT j.*, s.title_sq, s.title_en, s.year, s.url, s.external_id, s.site
           FROM jobs j LEFT JOIN site_items s
             ON j.type = 'fetch' AND s.id = json_extract(j.payload, '$.item_id')
           WHERE j.status IN ('running', 'queued', 'failed')
           ORDER BY CASE j.status WHEN 'running' THEN 0 WHEN 'failed' THEN 1 ELSE 2 END,
                    CASE j.type WHEN 'fetch' THEN 1 ELSE 0 END, j.run_after, j.id"""
    ).fetchall()
    done = conn.execute(
        """SELECT j.*, s.title_sq, s.title_en, s.year, s.url
           FROM jobs j LEFT JOIN site_items s
             ON j.type = 'fetch' AND s.id = json_extract(j.payload, '$.item_id')
           WHERE j.status IN ('done', 'cancelled')
           AND coalesce(json_extract(j.payload, '$.repeat'), 0) = 0
           ORDER BY j.updated_at DESC, j.id DESC LIMIT 15"""
    ).fetchall()  # the app's own repeating jobs (guide, VOD lists, cleanup) aren't news

    def film(title_id) -> str | None:
        t = conn.execute(
            "SELECT title_sq, title_en, year FROM titles WHERE id = ?", (title_id,)
        ).fetchone()
        if t is None:
            return None
        name = t["title_sq"] or t["title_en"] or f"film {title_id}"
        return f"{name} ({t['year']})" if t["year"] else name

    def copy_film(copy_id) -> str:
        c = conn.execute("SELECT title_id, path FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            return f"copy {copy_id}"
        return film(c["title_id"]) or Path(c["path"]).name

    def describe(j) -> str:
        p = json.loads(j["payload"])
        t = j["type"]
        if t == "fetch":
            name = j["title_sq"] or j["title_en"] or f"post {p.get('item_id')}"
            return f"{name} ({j['year']})" if j["year"] else name
        if t == "ingest":
            name = Path(p.get("path", "")).name
            # A download is named after its source id (IPTV: provider:stream -> 1-1690216).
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
            return copy_film(p.get("copy_id"))
        if t == "trim":
            return f"Cut {copy_film(p.get('copy_id'))}"
        if t == "nfo":
            return f"Metadata for {film(p.get('title_id')) or 'a film'}"
        if t == "epg":
            return "Read the TV guide"
        if t == "cleanup":
            return "Clean up old files"
        if t == "rename":
            return "Rename film folders"
        if t == "voice_analyze":
            return f"Analyze voices in {copy_film(p.get('copy_id'))}"
        if t == "voice_enroll":
            return "Enroll voiceprints & score films"
        if t == "voice_language":
            return "Find English songs among the voices"
        if t == "voice_backfill":
            return "Analyze missing films' voices"
        if t == "publish":
            return f"Publish {copy_film(p.get('copy_id'))}"
        if t == "publish_upload":
            return f"Upload {copy_film(p.get('copy_id'))}"
        if t == "publish_auto":
            return "Overnight auto-publish check"
        return t

    def progress(j) -> str | None:
        if j["type"] != "fetch" or j["status"] != "running" or not j["external_id"]:
            return None
        part = settings.downloads_dir / j["site"] / f"{j['external_id']}.mp4.part"
        return _size(part.stat().st_size) if part.exists() else None

    items = [{"j": j, "what": describe(j), "progress": progress(j)} for j in rows]
    recent = [{"j": j, "what": describe(j)} for j in done]
    return render(
        request, conn, "downloads.html", items=items, recent=recent, paused=window.paused(conn)
    )


@router.post("/downloads/{action}")
def downloads_action(action: str, conn: sqlite3.Connection = Conn):
    if action == "pause":
        window.pause(conn)
        return back("/downloads", "Downloads paused. The running one stops in a few seconds.")
    if action == "resume":
        window.resume(conn)
        return back("/downloads", "Downloads resumed.")
    if action == "now":
        with conn:
            n = conn.execute(
                """UPDATE jobs SET payload = json_set(payload, '$.now', json('true')),
                       run_after = unixepoch(), updated_at = unixepoch()
                   WHERE type = 'fetch' AND status = 'queued'"""
            ).rowcount
        return back("/downloads", f"Downloading all {n} now, outside the night window.")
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


@router.get("/jobs", response_class=HTMLResponse)
def jobs_page(request: Request, conn: sqlite3.Connection = Conn):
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
    marks = ",".join("?" * len(names))
    history = conn.execute(
        f"""SELECT * FROM jobs WHERE type IN ({marks}) AND started_at IS NOT NULL
            AND status IN ('running', 'done', 'failed')
            ORDER BY started_at DESC, id DESC LIMIT 30""",
        list(names),
    ).fetchall()
    busy = conn.execute(
        "SELECT type FROM jobs WHERE status = 'running' ORDER BY started_at LIMIT 1"
    ).fetchone()
    return render(
        request, conn, "jobs.html", items=items, history=history, names=names,
        busy=busy["type"] if busy else None,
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
def job_action(job_id: int, action: str, conn: sqlite3.Connection = Conn):
    j = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if j is None:
        raise HTTPException(404, "no such job")
    if j["status"] == "running":
        return back("/downloads", "That job is running right now; try again when it ends.")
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
                return back("/downloads", "That job repeats by itself and can't be cancelled.")
            gone = conn.execute(
                """UPDATE jobs SET status = 'cancelled', updated_at = unixepoch()
                   WHERE id = ? AND status IN ('queued', 'failed')""",
                (job_id,),
            ).rowcount
            if not gone:
                return back("/downloads", "That job just started; try again when it ends.")
            if j["type"] == "fetch" and p.get("item_id"):
                conn.execute(
                    "UPDATE site_items SET status = 'new' WHERE id = ? AND status = 'queued'",
                    (p["item_id"],),
                )
            msg = "Cancelled."
        else:
            raise HTTPException(400, f"can't {action} a {j['status']} {j['type']} job")
    return back("/downloads", msg)


# ---- missing --------------------------------------------------------------


@router.get("/missing", response_class=HTMLResponse)
def missing(request: Request, conn: sqlite3.Connection = Conn):
    rows = sources.missing_items(conn, year_cutoff=request.app.state.settings.year_cutoff)
    # Three kinds: films not owned at all; films owned only with an unknown dub (often
    # this very dub, so one click labels the copy); films owned in another named dub.
    sections: dict[str, list[dict]] = {"none": [], "unknown": [], "other": []}
    for r in rows:
        copies = (
            conn.execute(
                "SELECT id, dub_label FROM copies WHERE title_id = ? AND health = 'ok' ORDER BY id",
                (r["title_id"],),
            ).fetchall()
            if r["title_id"]
            else []
        )
        unknown = [c for c in copies if label_key(c["dub_label"]) is None]
        named = sorted({c["dub_label"] for c in copies if label_key(c["dub_label"])})
        item = {"r": r, "unknown_copy": unknown[0]["id"] if unknown else None, "owned": named}
        if not copies:
            sections["none"].append(item)
        elif unknown and label_key(r["dub_label"]):
            sections["unknown"].append(item)
        else:
            sections["other"].append(item)
    return render(
        request, conn, "missing.html", sections=sections, total=len(rows), fetchable=sources.SITES
    )


@router.post("/site/{item_id}/retry")
def site_retry(item_id: int, conn: sqlite3.Connection = Conn):
    row = conn.execute("SELECT site FROM site_items WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "no such post")
    if not sources.can_fetch(row["site"]):
        raise HTTPException(400, f"{row['site']} can't be downloaded from yet")
    sources.queue(conn, item_id)
    return back("/missing", "Queued for tonight's downloads.")


# ---- tracker --------------------------------------------------------------


def _tracker_ctx(request: Request, conn: sqlite3.Connection) -> dict:
    now = time.time()
    return {
        "tr": tracker.build(conn, request.app.state.settings, now),
        "now_ts": int(now),
        "when": lambda ts: _fmt_time(request, ts),
        "clock": lambda d: d.strftime("%H:%M") if d else "",
    }


@router.get("/tracker", response_class=HTMLResponse)
def tracker_page(request: Request, conn: sqlite3.Connection = Conn):
    return render(request, conn, "tracker.html", **_tracker_ctx(request, conn))


@router.get("/tracker/live", response_class=HTMLResponse)
def tracker_live(request: Request, conn: sqlite3.Connection = Conn):
    """The page's live part on its own, for the page to refresh itself."""
    return templates.TemplateResponse(request, "tracker_live.html", _tracker_ctx(request, conn))


# ---- archive (reference data) ---------------------------------------------------

ARCHIVE_FILTERS = {
    "wanted": "Wanted, no source yet",
    "all": "All",
    "have": "In the library",
    "queued": "Queued",
    "missing": "On a site, no direct video",
    "available": "On a site, not queued",
    "none": "No source yet",
    "unmatched": "Not matched",
}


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
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    sql = "SELECT * FROM ref_titles WHERE kind = 'movie'"
    args: list[object] = []
    if kind == "animated":
        sql += " AND animated = 1"
    elif kind == "live":
        sql += " AND animated = 0"
    if q.strip():
        like = f"%{q.strip()}%"
        sql += " AND (title_sq LIKE ? OR title_en LIKE ? OR original_title LIKE ?)"
        args += [like, like, like]
    sql += " ORDER BY year, title_en COLLATE NOCASE"
    rows, tally = [], {k: 0 for k in reference.STATES}
    seen: set[int] = set()
    for r in conn.execute(sql, args).fetchall():
        if r["title_id"] is not None:
            if r["title_id"] in seen:
                continue  # the same film from another source: shown once
            seen.add(r["title_id"])
        refs = reference.film_refs(conn, r)
        st = reference.film_standing(conn, refs)
        top = refs[0]
        tally[st["state"]] += 1
        year = top["year"] or r["year"]
        wanted = st["state"] == "none" and top["animated"] and year and year < settings.year_cutoff
        if show == "wanted" and not wanted:
            continue
        if show not in ("all", "wanted") and st["state"] != show:
            continue
        rows.append({"r": top, "year": year, "poster": film_poster(conn, refs, small=True), **st})
    series = conn.execute("SELECT count(*) FROM ref_titles WHERE kind = 'series'").fetchone()[0]
    return render(
        request,
        conn,
        "archive.html",
        rows=rows,
        tally=tally,
        show=show,
        q=q,
        kind=kind,
        filters=ARCHIVE_FILTERS,
        states=reference.STATES,
        series=series,
        cutoff=settings.year_cutoff,
    )


@router.get("/archive/{ref_id}", response_class=HTMLResponse)
def archive_title(request: Request, ref_id: int, conn: sqlite3.Connection = Conn):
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
    return render(
        request,
        conn,
        "archive_title.html",
        r=r,
        t=t,
        st=st,
        dubs=dubs,
        states=reference.STATES,
        trivia=[x for ref in refs for x in json.loads(ref["trivia"] or "[]")],
        categories=sorted({x for ref in refs for x in json.loads(ref["categories"] or "[]")}),
        refs=refs,
        poster=film_poster(conn, refs),
        reason=reference.wanted_reason(conn, r, request.app.state.settings.year_cutoff),
    )


@router.get("/archive/person/{person_id}", response_class=HTMLResponse)
def archive_person(request: Request, person_id: int, conn: sqlite3.Connection = Conn):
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
           WHERE c.person_id IN ({",".join("?" * len(same))}) ORDER BY r.year, r.title_en""",
        same,
    ).fetchall()
    return render(
        request,
        conn,
        "archive_person.html",
        p=p,
        roles=roles,
        voice_sample=voice.actor_sample(conn, person_id),
    )


# ---- guide ------------------------------------------------------------------


def _local_back(url: str | None) -> str:
    return url if url and url.startswith("/guide") else "/guide"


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


@router.get("/guide", response_class=HTMLResponse)
def guide(
    request: Request,
    day: int = 0,
    ch: str | None = None,
    all: int = 0,  # noqa: A002
    conn: sqlite3.Connection = Conn,
):
    from datetime import timedelta

    from . import epg
    from .channels import BY_KEY, CHANNELS
    from .recorder import segments

    settings = request.app.state.settings
    tz = ZoneInfo(settings.tz)
    now = int(time.time())
    today = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    day = max(0, min(day, epg.DAYS - 1))
    ch = ch if ch in BY_KEY else None
    d0 = today + timedelta(days=day)
    start, end = int(d0.timestamp()), int((d0 + timedelta(days=1)).timestamp())
    if day == 0:
        start = max(start, now - 3 * 3600)  # what's on now and the rest of today

    days = []
    for i in range(epg.DAYS):
        d = today + timedelta(days=i)
        days.append((i, "Today" if i == 0 else "Tomorrow" if i == 1 else d.strftime("%a %d %b")))

    follows = {
        r["key"]: r["title_id"]
        for r in conn.execute(
            "SELECT s.key, s.title_id FROM shows s JOIN series_follow f ON f.title_id = s.title_id"
        )
    }
    rows = []
    for p in epg.programmes(conn, start, end, channel=ch, films_only=not all):
        raw = json.loads(p["raw"] or "{}")
        st = epg.status(conn, p, settings)
        rows.append(
            {
                "p": p,
                "tmdb": _tmdb_ref(p),
                "ch": BY_KEY.get(p["channel"]),
                "thumb": raw.get("thumbnail") or p["poster_url"],
                "genres": raw.get("genres") or [],
                "pg": raw.get("pg"),
                "st": st,
                "on_air": p["start"] <= now < p["end"],
                "past": p["end"] <= now,
                "minutes": (p["end"] - p["start"]) // 60,
                "show_id": follows.get(p["show_key"]),
            }
        )

    recs = conn.execute(
        """SELECT r.*, p.title, p.channel, p.start, p.end, p.year, p.kind,
                  t.tmdb_id, t.title_en, t.title_sq AS t_title_sq, t.year AS t_year,
                  k.movie_id AS k_movie_id, k.movie_title AS k_movie_title,
                  k.movie_year AS k_movie_year, k.tv_id AS k_tv_id, k.tv_name AS k_tv_name,
                  k.tv_year AS k_tv_year
           FROM recordings r
           JOIN epg_programmes p ON p.id = r.programme_id
           LEFT JOIN epg_matches m ON m.programme_id = p.id
           LEFT JOIN titles t ON t.id = coalesce(r.title_id, m.title_id)
           LEFT JOIN programme_kinds k ON k.key = p.show_key
           WHERE r.status IN ('scheduled', 'recording')
              OR (r.status IN ('done', 'failed') AND r.updated_at > ?)
           ORDER BY CASE r.status WHEN 'recording' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END,
                    CASE WHEN r.status IN ('done', 'failed') THEN -r.updated_at ELSE r.rec_start END
           LIMIT 40""",
        (now - 2 * 86400,),
    ).fetchall()
    rec_items = []
    for r in recs:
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
        tm = _tmdb_ref(r)
        rec_items.append(
            {
                "r": r,
                "ch": BY_KEY.get(r["channel"]),
                "size": size,
                "test": test,
                "en": tm and tm["name"],
                "tmdb_url": tm and tm["url"],
            }
        )

    from . import kinds

    unsure = kinds.review(conn, settings.year_cutoff, now)
    latest = conn.execute("SELECT max(last_seen) FROM epg_programmes").fetchone()[0]
    streams = dict(
        conn.execute("SELECT channel, count(*) FROM channel_streams GROUP BY channel").fetchall()
    )
    return render(
        request,
        conn,
        "guide.html",
        rows=rows,
        recs=rec_items,
        unsure=unsure,
        days=days,
        day=day,
        ch=ch,
        all=all,
        channels=CHANNELS,
        channel_names={c.key: c.name for c in CHANNELS},
        streams=streams,
        connections=epg.connections(conn),
        latest=latest,
        refreshing=jobs.pending(conn, "epg", "repeat", False),
        here=str(request.url.path) + (f"?{request.url.query}" if request.url.query else ""),
        record_wanted=settings.record_wanted,
        record_test_before=settings.record_test_before_s,
        pad=(settings.record_pad_before_s // 60, settings.record_pad_after_s // 60),
    )


@router.post("/guide/refresh")
def guide_refresh(conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")):
    if not jobs.pending(conn, "epg", "repeat", False):
        jobs.enqueue(conn, "epg", {"repeat": False})
    return back(_local_back(back_to), "Reading the guide again; reload in a minute.")


@router.post("/guide/{pid}/record")
def guide_record(
    request: Request, pid: int, conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")
):
    from . import epg

    try:
        _, warnings = epg.schedule(conn, request.app.state.settings, pid, decided_by="user")
    except epg.ScheduleError as e:
        return _redirect_msg(back_to, f"Can't record it: {e}.")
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
def recording_cancel(rid: int, conn: sqlite3.Connection = Conn, back_to: str = Form("/guide")):
    from . import epg

    r = conn.execute("SELECT status FROM recordings WHERE id = ?", (rid,)).fetchone()
    if r is None:
        raise HTTPException(404, "no such recording")
    epg.cancel(conn, rid)
    msg = (
        "Stopping it; what was recorded so far is filed."
        if r["status"] == "recording"
        else "Recording cancelled. The app won't schedule this film again by itself."
    )
    return _redirect_msg(back_to, msg)


def _redirect_msg(back_to: str | None, msg: str) -> RedirectResponse:
    url = _local_back(back_to)
    sep = "&" if "?" in url else "?"
    # Drop an old msg so they don't pile up.
    if "msg=" in url:
        from urllib.parse import parse_qsl, urlsplit

        u = urlsplit(url)
        q = [(k, v) for k, v in parse_qsl(u.query) if k != "msg"]
        url = u.path + (f"?{urlencode(q)}" if q else "")
        sep = "&" if q else "?"
    return RedirectResponse(f"{url}{sep}{urlencode({'msg': msg})}", status_code=303)


# ---- sources (M3U stream playlists) ---------------------------------------------------


def _source_link(url: str) -> str:
    url = url.strip()
    if not url:
        raise ValueError("enter an M3U playlist URL or local path")
    return url


def _run_test(request: Request, conn: sqlite3.Connection, sid: int) -> str:
    """Test a stream source and keep the result; save its streams when it found any."""
    from . import streams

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


@router.get("/sources", response_class=HTMLResponse)
def sources_page(request: Request, show: int = 0, conn: sqlite3.Connection = Conn):
    from . import streams
    from .channels import CHANNELS

    rows = conn.execute("SELECT * FROM iptv_sources ORDER BY enabled DESC, priority, id").fetchall()
    counts_ = {
        (r["source_id"], r["channel"]): r["n"]
        for r in conn.execute(
            "SELECT source_id, channel, count(*) AS n FROM channel_streams GROUP BY 1, 2"
        )
    }
    names = {}
    for r in conn.execute("SELECT * FROM channel_streams ORDER BY priority, name"):
        names.setdefault((r["source_id"], r["channel"]), []).append(r["name"])
    rec = request.app.state.recorder
    in_use = rec.in_use() if rec else {}
    watcher = getattr(request.app.state, "watcher", None)
    watching = watcher.in_use() if watcher else {}
    reveal = bool(show)
    items = [
        {
            "s": r,
            "link": streams.masked(r["m3u_url"], reveal=reveal),
            "backups": streams.backups_of(r),
            "in_use": in_use.get(r["id"], 0),
            "watching": watching.get(r["id"], 0),
        }
        for r in rows
    ]
    total = sum(r["max_connections"] for r in rows if r["enabled"] and not r["watch_only"])
    return render(
        request, conn, "sources.html",
        items=items, channels=CHANNELS, counts_=counts_, names=names, total=total,
        now_ts=int(time.time()), show=reveal,
    )  # fmt: skip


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
):
    from . import streams

    name = name.strip()
    try:
        link = _source_link(playlist or url)
        backup_urls = "\n".join(streams.parse_backups(backups))
    except ValueError as e:
        return back("/sources", f"Not added: {e}.")
    if not name:
        return back("/sources", "Not added: give it a name.")
    if conn.execute("SELECT 1 FROM iptv_sources WHERE name = ?", (name,)).fetchone():
        return back("/sources", f"Not added: there is already a source called {name}.")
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
    return back("/sources", msg)


@router.post("/sources/{sid}/test")
def source_test(request: Request, sid: int, conn: sqlite3.Connection = Conn):
    if not conn.execute("SELECT 1 FROM iptv_sources WHERE id = ?", (sid,)).fetchone():
        raise HTTPException(404, "no such source")
    return back("/sources", _run_test(request, conn, sid))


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
):
    from . import streams

    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (sid,)).fetchone()
    if src is None:
        raise HTTPException(404, "no such source")
    link = src["m3u_url"]
    try:
        if url.strip():
            link = _source_link(url)
        backup_urls = "\n".join(streams.parse_backups(backups))
    except ValueError as e:
        return back("/sources", f"Not saved: {e}.")
    name = name.strip() or src["name"]
    clash = conn.execute(
        "SELECT 1 FROM iptv_sources WHERE name = ? AND id <> ?", (name, sid)
    ).fetchone()
    if clash:
        return back("/sources", f"Not saved: there is already a source called {name}.")
    with conn:
        conn.execute(
            """UPDATE iptv_sources SET name = ?, m3u_url = ?, max_connections = ?,
                   priority = ?, enabled = ?, watch_only = ?, backup_urls = ? WHERE id = ?""",
            (name, link, max(1, max_connections), priority, int(bool(enabled)),
             int(bool(watch_only)), backup_urls, sid),
        )  # fmt: skip
    msg = "Saved." if link == src["m3u_url"] else "Saved. Test it to read the new link's channels."
    return back("/sources", msg)


@router.post("/sources/{sid}/delete")
def source_delete(sid: int, conn: sqlite3.Connection = Conn):
    with conn:
        r = conn.execute("DELETE FROM iptv_sources WHERE id = ? RETURNING name", (sid,)).fetchone()
    return back("/sources", f"Removed {r['name']}." if r else "Already gone.")


# ---- trim ---------------------------------------------------------------------------


@router.get("/trim", response_class=HTMLResponse)
def trim_page(request: Request, conn: sqlite3.Connection = Conn):
    rows = conn.execute(
        """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year AS t_year, t.poster_url,
                  t.kind AS t_kind
           FROM copies c LEFT JOIN titles t ON t.id = c.title_id
           WHERE c.needs_trim = 1 ORDER BY c.added_at DESC"""
    ).fetchall()
    waiting = trim.pending(conn)
    autos = {r["copy_id"]: r for r in conn.execute("SELECT * FROM auto_trims").fetchall()}
    items = []
    for c in rows:
        r = trim.recording_for(conn, c)
        items.append(
            {
                "c": c,
                "name": copy_name(c),
                "rec": r,
                "auto": autos.get(c["id"]),
                "job": waiting.get(c["id"]),
                "job_payload": json.loads(waiting[c["id"]]["payload"])
                if c["id"] in waiting
                else None,
            }
        )
    done = conn.execute(
        """SELECT a.*, c.duration_s, c.title_id, c.path, c.dub_label, c.health, t.title_sq,
                  t.title_en, t.original_title, t.year AS t_year, t.poster_url, t.kind AS t_kind
           FROM auto_trims a JOIN copies c ON c.id = a.copy_id
           LEFT JOIN titles t ON t.id = c.title_id
           WHERE a.status = 'applied' AND c.needs_trim = 0
             AND a.created_at > unixepoch() - 14 * 86400
           ORDER BY a.created_at DESC"""
    ).fetchall()
    recent = [{"a": a, "name": copy_name(a)} for a in done]
    return render(request, conn, "trim.html", items=items, recent=recent)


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
    conn: sqlite3.Connection = Conn,
):
    c = conn.execute(
        """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year AS t_year,
                  t.kind AS t_kind
           FROM copies c LEFT JOIN titles t ON t.id = c.title_id WHERE c.id = ?""",
        (copy_id,),
    ).fetchone()
    if c is None:
        raise HTTPException(404, "no such copy")
    dur = float(c["duration_s"] or 0)
    s0, e0 = trim.suggest(conn, c)
    auto = conn.execute("SELECT * FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
    if auto is not None and auto["status"] == "unsure":
        # Auto-trim's guess beats the guide's, even when it wasn't sure enough to cut.
        s0 = auto["start_s"] if auto["start_s"] is not None else s0
        e0 = auto["end_s"] if auto["end_s"] is not None else e0
    st = _parse_clock(start)
    en = _parse_clock(end)
    st = s0 if st is None else min(st, dur)
    en = e0 if en is None else min(en, dur)
    sc = st if sc is None else sc
    ec = en if ec is None else ec
    job = trim.pending(conn).get(copy_id)
    return render(
        request,
        conn,
        "trim_edit.html",
        c=c,
        name=copy_name(c),
        what="episode" if c["t_kind"] in ("episode", "show") else "film",
        rec=trim.recording_for(conn, c),
        on_disk=Path(c["path"]).exists(),
        start=st,
        end=en,
        suggested=(s0, e0),
        sc=sc,
        ec=ec,
        ss=ss,
        es=es,
        start_strip=trim.strip(sc, ss, dur),
        end_strip=trim.strip(ec, es, dur),
        job=job,
        auto=auto,
    )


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
    copy_id: int,
    start: str = Form(""),
    end: str = Form(""),
    conn: sqlite3.Connection = Conn,
):
    st, en = _parse_clock(start), _parse_clock(end)
    here = f"/trim/{copy_id}"
    if st is None or en is None:
        return back(here, "Write the times as h:mm:ss, for example 0:05:12.", start=start, end=end)
    try:
        trim.queue(conn, copy_id, st, en)
    except trim.TrimError as e:
        return back(here, f"Not queued: {e}.", start=start, end=end)
    return back("/trim", f"Trim queued: keep {_clock(st)} to {_clock(en)}.")


@router.post("/trim/{copy_id}/undo")
def trim_undo(request: Request, copy_id: int, conn: sqlite3.Connection = Conn):
    """Put back the untrimmed file of an automatic trim; the copy goes back on the
    queue and auto-trim leaves it alone from then on."""
    a = conn.execute("SELECT * FROM auto_trims WHERE copy_id = ?", (copy_id,)).fetchone()
    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if a is None or c is None or a["status"] != "applied":
        return back("/trim", "There's no automatic trim to undo for that copy.")
    old = Path(a["untrimmed_path"] or "")
    if not a["untrimmed_path"] or not old.exists():
        return back("/trim", "The untrimmed file isn't in trash any more, so it can't be put back.")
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
        f"/trim/{copy_id}", "Put back untrimmed. Trim it by hand: auto-trim learns from it."
    )


@router.post("/trim/{copy_id}/skip")
def trim_skip(copy_id: int, conn: sqlite3.Connection = Conn):
    with conn:
        conn.execute("UPDATE copies SET needs_trim = 0 WHERE id = ?", (copy_id,))
        conn.execute(
            """DELETE FROM jobs WHERE type = 'trim' AND status IN ('queued', 'failed')
               AND json_extract(payload, '$.copy_id') = ?""",
            (copy_id,),
        )
    return back("/trim", "Left as it is and taken off the trim queue.")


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
    return url if url and url.startswith(("/shows", "/guide", "/episodes")) else "/shows"


@router.get("/shows", response_class=HTMLResponse)
def shows_page(request: Request, all: int = 0, conn: sqlite3.Connection = Conn):  # noqa: A002
    from . import series

    settings = request.app.state.settings
    now = int(time.time())
    followed = []
    for t in series.followed(conn):
        have, total = series.progress(conn, t["id"])
        nxt = conn.execute(
            """SELECT min(p.start) FROM recordings r JOIN epg_programmes p ON p.id = r.programme_id
               JOIN shows s ON s.key = p.show_key
               WHERE s.title_id = ? AND r.status = 'scheduled' AND p.start > ?""",
            (t["id"], now),
        ).fetchone()[0]
        waiting = conn.execute(
            "SELECT count(*) FROM copies WHERE title_id = ? AND needs_episode = 1", (t["id"],)
        ).fetchone()[0]
        followed.append(
            {
                "t": t,
                "have": have,
                "total": total,
                "cap": series.cap_text(series.daily_cap(t["max_per_day"], settings)),
                "next": nxt,
                "waiting": waiting,
            }
        )
    ids = {f["t"]["id"] for f in followed}
    where = "" if all else " WHERE animated = 1 AND year < ?"
    params = () if all else (settings.year_cutoff,)
    guide_shows = [
        r
        for r in conn.execute(f"SELECT * FROM shows{where} ORDER BY year, title", params)
        if r["title_id"] not in ids
    ]
    return render(
        request,
        conn,
        "shows.html",
        followed=followed,
        guide_shows=guide_shows,
        all=all,
        cap=settings.series_max_per_day,
        cutoff=settings.year_cutoff,
    )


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
    if row is None and tv_id is None:
        return back(_back_series(back_to), "Pick a show from the guide, or give a TMDB TV id.")
    try:
        sid = series.follow(
            conn, request.app.state.tmdb, title=row["title"] if row else None, tv_id=tv_id
        )
    except series.SeriesError as e:
        return back(_back_series(back_to), f"Not followed: {e}.")
    except Exception as e:  # noqa: BLE001
        return back(_back_series(back_to), f"TMDB didn't answer: {e}.")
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
    request: Request, show_id: int, per_day: str = Form(""), conn: sqlite3.Connection = Conn
):
    """A show's daily cap on unnumbered airings; blank: the setting (every airing)."""
    from . import epg, series

    settings = request.app.state.settings
    cap = max(0, min(int(per_day), 12)) if per_day.strip().isdigit() else None
    with conn:
        conn.execute("UPDATE series_follow SET max_per_day = ? WHERE title_id = ?", (cap, show_id))
    epg.auto_schedule_episodes(conn, settings)
    what = series.cap_text(series.daily_cap(cap, settings))
    return back(f"/shows/{show_id}", f"Unnumbered airings: {what}.")


@router.get("/shows/{show_id}", response_class=HTMLResponse)
def show_page(request: Request, show_id: int, conn: sqlite3.Connection = Conn):
    from . import series

    t = conn.execute("SELECT * FROM titles WHERE id = ? AND kind = 'show'", (show_id,)).fetchone()
    if t is None:
        raise HTTPException(404, "no such show")
    f = conn.execute("SELECT * FROM series_follow WHERE title_id = ?", (show_id,)).fetchone()
    copies: dict[int, list] = {}
    for c in conn.execute(
        """SELECT ce.title_id AS ep_id, c.* FROM copy_episodes ce JOIN copies c
           ON c.id = ce.copy_id ORDER BY c.id"""
    ):
        copies.setdefault(c["ep_id"], []).append(c)
    seasons: dict[int, list] = {}
    for e in series.episodes(conn, show_id):
        seasons.setdefault(e["season"], []).append({"e": e, "copies": copies.get(e["id"], [])})
    waiting = conn.execute(
        "SELECT * FROM copies WHERE title_id = ? AND needs_episode = 1 ORDER BY added_at",
        (show_id,),
    ).fetchall()
    have, total = series.progress(conn, show_id)
    return render(
        request,
        conn,
        "show.html",
        t=t,
        follow=f,
        cap=f["max_per_day"] if f else None,
        cap_text=series.cap_text(
            series.daily_cap(f["max_per_day"] if f else None, request.app.state.settings)
        ),
        seasons=sorted(seasons.items(), key=lambda kv: (kv[0] == 0, kv[0])),
        waiting=waiting,
        have=have,
        total=total,
    )


@router.get("/episodes", response_class=HTMLResponse)
def episodes_page(request: Request, conn: sqlite3.Connection = Conn):
    rows = conn.execute(
        """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.poster_url
           FROM copies c JOIN titles t ON t.id = c.title_id
           WHERE c.needs_episode = 1 ORDER BY c.added_at DESC"""
    ).fetchall()
    items = [{"c": c, "name": display_title(c), "rec": trim.recording_for(conn, c)} for c in rows]
    return render(request, conn, "episodes.html", items=items)


@router.get("/episodes/{copy_id}", response_class=HTMLResponse)
def episode_identify(
    request: Request, copy_id: int, at: float | None = None, conn: sqlite3.Connection = Conn
):
    from . import series
    from .ingest import show_of_copy

    c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
    if c is None:
        raise HTTPException(404, "no such copy")
    show_id = show_of_copy(conn, c)
    if show_id is None:
        raise HTTPException(404, "not an episode recording")
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (show_id,)).fetchone()
    rec = trim.recording_for(conn, c)
    dur = float(c["duration_s"] or 0)
    s0, e0 = trim.suggest(conn, c)
    step = max(5.0, (e0 - s0) / (trim.FRAMES - 1)) if e0 > s0 else max(5.0, dur / trim.FRAMES)
    centre = at if at is not None else (s0 + e0) / 2
    current = {r[0] for r in conn.execute(
        "SELECT title_id FROM copy_episodes WHERE copy_id = ?", (copy_id,)
    )}  # fmt: skip
    seasons: dict[int, list] = {}
    for e in series.episodes(conn, show_id):
        seasons.setdefault(e["season"], []).append(e)
    return render(
        request,
        conn,
        "episode_identify.html",
        c=c,
        t=t,
        name=display_title(t),
        rec=rec,
        on_disk=Path(c["path"]).exists(),
        times=trim.strip(centre, step, dur),
        step=step,
        seasons=sorted(seasons.items(), key=lambda kv: (kv[0] == 0, kv[0])),
        current=current,
    )


@router.post("/episodes/{copy_id}")
async def episode_identify_post(request: Request, copy_id: int, conn: sqlite3.Connection = Conn):
    form = await request.form()
    ids = [int(v) for v in form.getlist("episode") if str(v).isdigit()]
    try:
        dest = _ingester(request, conn).identify(copy_id, ids)
    except IngestError as e:
        return back(f"/episodes/{copy_id}", f"Not filed: {e}")
    return back("/episodes", f"Filed as {dest.stem}.")


@router.post("/episodes/{copy_id}/discard")
def episode_discard(
    request: Request, copy_id: int, why: str = Form("have"), conn: sqlite3.Connection = Conn
):
    try:
        _ingester(request, conn).discard_episode(copy_id, have_it=why == "have")
    except IngestError as e:
        return back(f"/episodes/{copy_id}", f"Not removed: {e}")
    msg = (
        "Moved to trash. Its audio is kept, so the next airing of it is skipped."
        if why == "have"
        else "Moved to trash."
    )
    return back("/episodes", msg)


# ---- airing history -----------------------------------------------------------------


@router.get("/aired", response_class=HTMLResponse)
def aired_page(
    request: Request, kind: str = "", sort: str = "last", conn: sqlite3.Connection = Conn
):
    from . import aired
    from .channels import BY_KEY

    settings = request.app.state.settings
    now = int(time.time())
    items = aired.history(conn, settings.year_cutoff, now)
    if kind in ("film", "show"):
        items = [a for a in items if a.kind == kind]
    if sort == "quiet":  # longest since it last aired first
        items.sort(key=lambda a: (a.last is None, a.last or 0))
    elif sort == "most":
        items.sort(key=lambda a: (-a.count, -(a.last or 0)))
    names = {k: c.name for k, c in BY_KEY.items()}
    return render(
        request,
        conn,
        "aired.html",
        items=items,
        kind=kind,
        sort=sort,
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


def _unknown_stretches(conn: sqlite3.Connection, settings) -> list[dict]:
    """Stretches nobody could identify that can still be saved, with the frames each probe
    looked at (the denser "-verify" sheet too: it favours title cards)."""
    now = time.time()
    out = []
    for u in conn.execute(
        """SELECT u.*, w.stream_name, w.keep_hours FROM watch_unknowns u
           JOIN stream_watches w ON w.id = u.watch_id
           WHERE u.status = 'open' ORDER BY u.started_at DESC"""
    ).fetchall():
        until = u["started_at"] + u["keep_hours"] * 3600
        if until <= now:
            continue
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
        out.append({**dict(u), "until": until, "sheets": sheets})
    return out


@router.get("/watch", response_class=HTMLResponse)
def watch_page(request: Request, conn: sqlite3.Connection = Conn):
    from . import openai_auth, recorder

    settings = request.app.state.settings
    oai_status = openai_auth.OpenAIAuthStore(settings.openai_auth_path).status()
    oai_models = oai_status["available_models"] or list(openai_auth.PREFERRED_MODELS)
    if oai_status["model"] not in oai_models:
        oai_models = [oai_status["model"], *oai_models]
    rows = conn.execute(
        """SELECT w.*, s.name AS provider_name, s.watch_only
           FROM stream_watches w JOIN iptv_sources s ON s.id = w.source_id
           ORDER BY w.enabled DESC, w.id"""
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
    airings = [
        {
            **dict(a),
            "link": _airing_link(conn, a),
            "broadcasts": broadcasts.get(a["tmdb_id"], []),
            "saved_by": a["ended_at"] + watch.EXPORT_AFTER_S if watch.is_ending(a) else None,
        }
        for a in conn.execute(
            """SELECT a.*, w.stream_name FROM watch_airings a
               JOIN stream_watches w ON w.id = a.watch_id
               ORDER BY a.started_at DESC LIMIT 40"""
        ).fetchall()
    ]
    probes_raw = conn.execute(
        """SELECT p.*, w.stream_name FROM watch_probes p
           JOIN stream_watches w ON w.id = p.watch_id
           ORDER BY p.probed_at DESC LIMIT 25"""
    ).fetchall()
    probes = [
        {**dict(p), "sheet_url": _sheet_url(p["watch_id"], p["sheet_path"])} for p in probes_raw
    ]
    providers = conn.execute(
        "SELECT * FROM iptv_sources WHERE enabled = 1 ORDER BY watch_only DESC, priority, id"
    ).fetchall()
    return render(
        request,
        conn,
        "watch.html",
        watches=watches,
        unknowns=_unknown_stretches(conn, settings),
        airings=airings,
        probes=probes,
        providers=providers,
        vision_ready=watch.vision_ready(settings),
        gemini_ready=settings.gemini_api_key is not None,
        openai_key_set=settings.openai_api_key is not None,
        openai_status=oai_status,
        openai_models=oai_models,
    )


@router.get("/watch/search")
def watch_search(source_id: int, q: str = "", conn: sqlite3.Connection = Conn):
    from . import streams

    src = conn.execute("SELECT * FROM iptv_sources WHERE id = ?", (source_id,)).fetchone()
    if src is None:
        raise HTTPException(404, "no such source")
    if not q.strip():
        return JSONResponse({"streams": []})
    try:
        hits = streams.search_live_streams(src, q, limit=30)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"could not read source playlist: {e}") from None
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
        return back("/watch", f"Not added: {e}.")
    msg = f"Watching {stream_name.strip()}."
    if reserve_provider:
        msg += " Source reserved for watching only."
    return back("/watch", msg)


@router.post("/watch/{wid}/toggle")
def watch_toggle(wid: int, conn: sqlite3.Connection = Conn):
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    nxt = 0 if w["enabled"] else 1
    with conn:
        conn.execute("UPDATE stream_watches SET enabled = ? WHERE id = ?", (nxt, wid))
    return back("/watch", f"{'Resumed' if nxt else 'Paused'} {w['stream_name']}.")


@router.post("/watch/{wid}/probe")
def watch_probe_now(request: Request, wid: int, conn: sqlite3.Connection = Conn):
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (wid,)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    watcher = getattr(request.app.state, "watcher", None)
    if watcher is not None:
        watcher.trigger_probe(wid)
        return back("/watch", f"Probe requested for {w['stream_name']}.")
    return back("/watch", "Background watcher is not running.")


@router.post("/watch/{wid}/delete")
def watch_delete(wid: int, conn: sqlite3.Connection = Conn):
    ending = conn.execute(
        """SELECT detected_title FROM watch_airings
           WHERE watch_id = ? AND status = 'watching' AND ended_at IS NOT NULL""",
        (wid,),
    ).fetchone()
    if ending:
        title = ending["detected_title"] or "A film"
        return back("/watch", f"Not removed: {title} is still being saved from it.")
    with conn:
        r = conn.execute(
            "DELETE FROM stream_watches WHERE id = ? RETURNING stream_name", (wid,)
        ).fetchone()
    return back("/watch", f"Removed watch for {r['stream_name']}." if r else "Already gone.")


def _open_unknown(conn: sqlite3.Connection, uid: int) -> sqlite3.Row:
    u = conn.execute(
        "SELECT * FROM watch_unknowns WHERE id = ? AND status = 'open'", (uid,)
    ).fetchone()
    if u is None:
        raise HTTPException(404, "no such stretch")
    return u


@router.post("/watch/unknown/{uid}/save")
def watch_unknown_save(
    request: Request, uid: int, tmdb_id: str = Form(""), conn: sqlite3.Connection = Conn
):
    u = _open_unknown(conn, uid)
    ref = parse_tmdb_ref(tmdb_id)
    if ref is None:
        return back("/watch", "Not saved: paste the film's TMDB link or ID.")
    tmdb = request.app.state.tmdb
    if tmdb is None:
        return back("/watch", "Not saved: TMDB_API_KEY is not set.")
    try:
        film = tmdb.movie_details(ref)
    except Exception as e:  # noqa: BLE001
        return back("/watch", f"Not saved: no TMDB film with ID {ref} ({e.__class__.__name__}).")
    out = watch.save_unknown(
        conn,
        request.app.state.settings,
        u,
        tmdb_id=film.tmdb_id,
        title=film.title or film.original_title,
        year=film.year,
    )
    if out is None:
        return back("/watch", "No buffered segments left for that stretch.")
    return back("/watch", f"Saved {out.name} and queued for ingest.")


@router.post("/watch/unknown/{uid}/dismiss")
def watch_unknown_dismiss(uid: int, conn: sqlite3.Connection = Conn):
    u = _open_unknown(conn, uid)
    with conn:
        conn.execute("UPDATE watch_unknowns SET status = 'dismissed' WHERE id = ?", (u["id"],))
    return back("/watch", "Taken off the list.")


@router.post("/watch/airings/{aid}/save")
def watch_airing_save(request: Request, aid: int, conn: sqlite3.Connection = Conn):
    air = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    if air is None:
        raise HTTPException(404, "no such airing")
    w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (air["watch_id"],)).fetchone()
    if w is None:
        raise HTTPException(404, "no such watch")
    if watch.request_save(conn, w, air):
        return back("/watch", f"Will save {air['detected_title'] or 'it'} once it ends.")
    out = watch.export_airing(conn, request.app.state.settings, w, air)
    if out is None:
        return back("/watch", "No buffered segments left for that airing.")
    return back("/watch", f"Saved {out.name} and queued for ingest.")


@router.post("/watch/airings/{aid}/unsave")
def watch_airing_unsave(aid: int, conn: sqlite3.Connection = Conn):
    air = conn.execute("SELECT * FROM watch_airings WHERE id = ?", (aid,)).fetchone()
    if air is None:
        raise HTTPException(404, "no such airing")
    watch.cancel_save(conn, air)
    return back("/watch", f"Won't save {air['detected_title'] or 'it'}.")


@router.get("/watch/sheets/{wid}/{name}")
def watch_sheet(request: Request, wid: int, name: str):
    if not re.fullmatch(r"\d+(?:-verify)?\.jpg", name):
        raise HTTPException(404, "not found")
    path = watch.watch_sheets_dir(request.app.state.settings, wid) / name
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/jpeg")


@router.post("/watch/openai/start")
def watch_openai_start(request: Request):
    from . import openai_auth

    settings = request.app.state.settings
    store = openai_auth.OpenAIAuthStore(settings.openai_auth_path)
    redirect_uri = f"http://localhost:{settings.http_port}/watch/openai/callback"
    auth_url = store.start_oauth(redirect_uri=redirect_uri, app_name="Aircheck")
    host = (request.url.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return RedirectResponse(auth_url, status_code=303)
    return back(
        "/watch", "Sign-in started — open the ChatGPT link below and paste the redirect URL."
    )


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

    if error:
        return back("/watch", f"ChatGPT sign-in cancelled: {error} {error_description}".strip())
    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    try:
        st = store.complete_oauth(code=code, state=state, client_id=client_id or None)
    except Exception as e:  # noqa: BLE001
        return back("/watch", f"ChatGPT sign-in failed: {e}")
    who = st["email"] or "ChatGPT"
    return back("/watch", f"Connected {who} ({st['model']}, mode: {st['mode']}).")


@router.post("/watch/openai/complete")
def watch_openai_complete(request: Request, callback_url: str = Form(...)):
    from . import openai_auth

    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    try:
        st = store.complete_oauth_from_url(callback_url)
    except Exception as e:  # noqa: BLE001
        return back("/watch", f"ChatGPT sign-in failed: {e}")
    who = st["email"] or "ChatGPT"
    return back("/watch", f"Connected {who} ({st['model']}, mode: {st['mode']}).")


@router.post("/watch/openai/config")
def watch_openai_config(
    request: Request,
    mode: str = Form("all"),
    model: str = Form("gpt-5-mini"),
):
    from . import openai_auth

    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    st = store.update_preferences(mode=mode, model=model)
    return back("/watch", f"Updated ChatGPT vision: {st['model']} ({st['mode']}).")


@router.post("/watch/openai/logout")
def watch_openai_logout(request: Request):
    from . import openai_auth

    store = openai_auth.OpenAIAuthStore(request.app.state.settings.openai_auth_path)
    store.logout()
    return back("/watch", "Signed out of ChatGPT.")


# ---- voice recognition --------------------------------------------------------------


def _voice_back(to: str | None, msg: str, default: str = "/voice") -> RedirectResponse:
    from urllib.parse import parse_qsl, urlsplit

    url = to if to and to.startswith("/") and not to.startswith("//") else default
    u = urlsplit(url)
    q = [(k, v) for k, v in parse_qsl(u.query) if k != "msg"]
    q.append(("msg", msg))
    return RedirectResponse(f"{u.path}?{urlencode(q)}", status_code=303)


@router.get("/voice", response_class=HTMLResponse)
def voice_page(
    request: Request,
    tab: str | None = None,
    sort: str = "desc",
    conn: sqlite3.Connection = Conn,
):
    settings = request.app.state.settings
    stats = voice.summary(conn)
    if tab is None:
        tab = "dubs" if stats["dub_pending"] > 0 else "actors"
    elif tab not in ("actors", "dubs", "applied", "rejected"):
        tab = "actors"
    sort = "asc" if sort == "asc" else "desc"

    predictions: list[dict] = []
    dub_checks: list[dict] = []
    if tab == "actors":
        predictions = voice.list_predictions(conn, statuses=("suggested",), sort=sort, limit=150)
    elif tab == "dubs":
        dub_checks = voice.list_dub_checks(conn, status="suggested", limit=100)
    elif tab == "applied":
        predictions = voice.list_predictions(
            conn, statuses=("accepted", "auto"), sort=sort, limit=150
        )
        dub_checks = voice.list_dub_checks(conn, status="accepted", limit=100)
    elif tab == "rejected":
        predictions = voice.list_predictions(conn, statuses=("rejected",), sort=sort, limit=150)
        dub_checks = voice.list_dub_checks(conn, status="rejected", limit=100)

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
        request,
        conn,
        "voice.html",
        stats=stats,
        tab=tab,
        sort=sort,
        predictions=predictions,
        dub_checks=dub_checks,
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
    )


@router.get("/voice/actors", response_class=HTMLResponse)
def voice_actors_page(
    request: Request,
    q: str = "",
    conn: sqlite3.Connection = Conn,
):
    stats = voice.summary(conn)
    actors = voice.list_actors(conn, q=q, limit=500)
    return render(
        request,
        conn,
        "voice_actors.html",
        stats=stats,
        actors=actors,
        q=q,
    )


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


@router.post("/voice/predictions/{pred_id}/{action}")
def voice_prediction_action(
    pred_id: int,
    action: str,
    next: str = Form("/voice?tab=actors"),
    conn: sqlite3.Connection = Conn,
):
    if action == "accept":
        row = voice.accept_prediction(conn, pred_id)
        msg = "Confirmed voice actor."
    elif action == "reject":
        row = voice.reject_prediction(conn, pred_id)
        msg = "Rejected voice actor suggestion."
    elif action == "reset":
        row = voice.reset_prediction(conn, pred_id)
        msg = "Moved back to review."
    else:
        raise HTTPException(404, f"unknown action {action}")
    if row is None:
        raise HTTPException(404, "no such prediction")
    return _voice_back(next, msg)


@router.post("/voice/dubs/{check_id}/{action}")
def voice_dub_action(
    request: Request,
    check_id: int,
    action: str,
    next: str = Form("/voice?tab=dubs"),
    conn: sqlite3.Connection = Conn,
):
    if action == "accept":
        row = voice.accept_dub_check(conn, check_id)
        if row is None:
            raise HTTPException(404, "no such dub check")
        studio = row["studio"]
        copy_id = row["copy_id"]
        if studio:
            c = conn.execute("SELECT path FROM copies WHERE id = ?", (copy_id,)).fetchone()
            if c and Path(c["path"]).exists():
                ing = Ingester(
                    request.app.state.settings, conn, Matcher(conn, None), None, refresh=None
                )
                try:
                    ing.relabel(copy_id, studio)
                except IngestError as e:
                    return _voice_back(
                        next,
                        f"Dub confirmed, but could not relabel copy: {e}",
                        default="/voice?tab=dubs",
                    )
                refresh = request.app.state.refresh
                if refresh:
                    refresh()
                return _voice_back(
                    next,
                    f"Confirmed dub ({studio}) and relabeled copy.",
                    default="/voice?tab=dubs",
                )
            with conn:
                conn.execute("UPDATE copies SET dub_label = ? WHERE id = ?", (studio, copy_id))
            return _voice_back(
                next, f"Confirmed dub ({studio}).", default="/voice?tab=dubs"
            )
        return _voice_back(next, "Confirmed dub.", default="/voice?tab=dubs")
    if action == "reject":
        row = voice.reject_dub_check(conn, check_id)
        if row is None:
            raise HTTPException(404, "no such dub check")
        return _voice_back(next, "Rejected dub verification.", default="/voice?tab=dubs")
    raise HTTPException(404, f"unknown action {action}")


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


def _publish_back(to: str | None, msg: str) -> RedirectResponse:
    return _voice_back(to, msg, default="/publish")


@router.get("/publish", response_class=HTMLResponse)
def publish_page(
    request: Request,
    filter: str = "all",  # noqa: A002
    q: str = "",
    conn: sqlite3.Connection = Conn,
):
    data = publish.dashboard(
        conn,
        request.app.state.settings,
        filter_mode=filter,
        q=q,
    )
    qs: dict[str, str] = {}
    if data["filter"] != "all":
        qs["filter"] = data["filter"]
    if q.strip():
        qs["q"] = q.strip()
    back_url = "/publish" + (f"?{urlencode(qs)}" if qs else "")
    return render(
        request,
        conn,
        "publish.html",
        stats=data["stats"],
        items=data["items"],
        filter=data["filter"],
        q=q,
        back_url=back_url,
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
        return _publish_back(next, f"Could not save settings: {exc}.")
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
        return _publish_back(next, "Batch size must be positive.")
    ids = publish.queue_batch(conn, min(count, 100), now=True)
    if not ids:
        return _publish_back(next, "No unpublished copies available to queue.")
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
        return _publish_back(next, "PUBLISH_OUT_DIR is not configured.")
    cat = publish.export_catalog(conn, settings, out_dir=settings.publish_out_dir)
    dubs = sum(len(m["dubs"]) for m in cat["movies"])
    return _publish_back(
        next,
        f"Exported {len(cat['movies'])} movies ({dubs} dubs) to catalog.json.",
    )
