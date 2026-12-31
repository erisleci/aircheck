"""Numbers for the download tracker page: what's downloading now, tonight so far, how
long the queue will take, and whether the disk will hold it."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import storage
from . import window as win
from .config import Settings

# Until there's history to go by.
DEFAULT_FILM_BYTES = 1.5e9
DEFAULT_RATE = 30e6  # bytes/s; default estimate until transfer history exists
DEFAULT_INGEST_S = 60.0


@dataclass
class Window:
    open_now: bool
    opens_at: datetime  # this night's opening (or the next one, when closed)
    closes_at: datetime
    since: datetime  # start of the most recent window, for "tonight so far"
    regular_s: float = 6 * 3600  # a usual night's length, for "how many nights"
    extended: bool = False  # closes_at is a one-night extension


def window(
    settings: Settings, now: datetime | None = None, extended_until: int | None = None
) -> Window:
    tz = ZoneInfo(settings.tz)
    now = now.astimezone(tz) if now else datetime.now(tz)
    start, end = settings.download_window_start, settings.download_window_end
    regular_s = float((end - start) * 3600)
    today_open = now.replace(hour=start, minute=0, second=0, microsecond=0)
    today_close = now.replace(hour=end, minute=0, second=0, microsecond=0)
    if night := win.extension_night(settings, extended_until):
        opens, closes = night
        if opens <= now < closes:
            return Window(True, opens, closes, opens, regular_s, True)
        if now < opens < now + timedelta(days=1):
            since = opens - timedelta(days=1)
            return Window(False, opens, closes, since, regular_s, True)
    w = _regular(now, start, end, today_open, today_close)
    w.regular_s = regular_s
    return w


def _regular(now, start, end, today_open, today_close) -> Window:
    if start <= now.hour < end:
        return Window(True, today_open, today_close, today_open)
    if now.hour < start:
        return Window(False, today_open, today_close, today_open - timedelta(days=1))
    return Window(
        False, today_open + timedelta(days=1), today_close + timedelta(days=1), today_open
    )


@dataclass
class Estimate:
    remaining: int
    film_bytes: float
    rate: float
    ingest_s: float
    per_film_s: float
    total_s: float
    nights: int
    finish_at: datetime | None  # when it fits in the current night
    needed_bytes: float
    free_bytes: int
    keep_free_bytes: int
    from_history: bool

    @property
    def disk_ok(self) -> bool:
        return self.free_bytes - self.needed_bytes >= self.keep_free_bytes


@dataclass
class Tracker:
    window: Window
    now: list[dict] = field(default_factory=list)
    next_up: list[dict] = field(default_factory=list)
    tonight: dict = field(default_factory=dict)
    estimate: Estimate | None = None


def _p(row) -> dict:
    try:
        return json.loads(row["progress"]) if row["progress"] else {}
    except (TypeError, ValueError):
        return {}


def _name(row) -> str:
    t = row["title_sq"] or row["title_en"] or "?"
    return f"{t} ({row['year']})" if row["year"] else t


FETCH_JOIN = """
    FROM jobs j
    LEFT JOIN site_items s ON s.id = json_extract(j.payload, '$.item_id')
    LEFT JOIN titles t ON t.id = s.title_id
"""
FETCH_COLS = """j.*, s.title_sq, s.title_en, coalesce(t.year, s.year) AS year, s.url,
    s.external_id, s.site, s.dub_label, s.status AS item_status, t.poster_url"""


def _result(j) -> str:
    """How a finished download ended."""
    result = "failed" if j["status"] == "failed" else _p(j).get("result") or j["item_status"]
    # One that finished before progress was recorded still has its post's old state.
    return result if result in ("failed", "missing", "skipped") else "downloaded"


def history(conn: sqlite3.Connection) -> list[dict]:
    """Every download that ended, the newest first. One whose file is in the library now
    counts as filed."""
    copies = dict(
        conn.execute(
            "SELECT source_ref, id FROM copies WHERE source_ref IS NOT NULL ORDER BY id DESC"
        ).fetchall()
    )
    out = []
    for j in conn.execute(
        f"""SELECT {FETCH_COLS} {FETCH_JOIN}
            WHERE j.type = 'fetch' AND j.status IN ('done', 'failed')
            ORDER BY j.updated_at DESC, j.id DESC"""
    ):
        p, result = _p(j), _result(j)
        copy_id = copies.get(f"{j['site']}:{j['external_id']}")
        out.append(
            {
                "name": _name(j),
                "names": (j["title_sq"], j["title_en"]),
                "dub": j["dub_label"],
                "result": "filed" if result == "downloaded" and copy_id else result,
                "bytes": p.get("bytes"),
                "seconds": p.get("seconds"),
                "rate": p.get("rate"),
                "at": j["updated_at"],
                "url": j["url"],
                "copy_id": copy_id,
                "error": j["last_error"] if j["status"] == "failed" else None,
            }
        )
    return out


def build(conn: sqlite3.Connection, settings: Settings, now: float | None = None) -> Tracker:
    now = now or time.time()
    tz = ZoneInfo(settings.tz)
    w = window(settings, datetime.fromtimestamp(now, tz), win.extended_until(conn))
    tr = Tracker(window=w)

    # ---- now -------------------------------------------------------------
    for j in conn.execute(
        f"SELECT {FETCH_COLS} {FETCH_JOIN} WHERE j.status = 'running' AND j.type = 'fetch'"
    ):
        p = _p(j)
        done, total, rate = p.get("done"), p.get("total"), p.get("rate") or 0
        pct = 100 * done / total if done is not None and total else None
        eta = (total - done) / rate if total and done is not None and rate > 0 else None
        tr.now.append(
            {
                "kind": "download",
                "name": _name(j),
                "dub": j["dub_label"],
                "poster": j["poster_url"],
                "url": j["url"],
                "done": done,
                "total": total,
                "rate": rate,
                "pct": pct,
                "eta_s": eta,
                "started": j["started_at"],
                "attempt": j["attempts"],
                "job": j["id"],
            }
        )
    for j in conn.execute(
        "SELECT * FROM jobs WHERE status = 'running' AND type IN ('ingest', 'refile', 'relabel')"
    ):
        payload = json.loads(j["payload"])
        name = Path(payload.get("path", "")).name or f"copy {payload.get('copy_id')}"
        item = None
        if j["type"] == "ingest":
            item = conn.execute(
                """SELECT s.title_sq, s.title_en, coalesce(t.year, s.year) AS year, t.poster_url,
                       s.dub_label
                   FROM site_items s LEFT JOIN titles t ON t.id = s.title_id
                   WHERE s.external_id = ?""",
                (Path(name).stem,),
            ).fetchone()
        tr.now.append(
            {
                "kind": "filing",
                "name": _name(item) if item else name,
                "dub": item["dub_label"] if item else None,
                "poster": item["poster_url"] if item else None,
                "started": j["started_at"],
                "job": j["id"],
            }
        )

    # ---- next up -----------------------------------------------------------
    tr.next_up = [
        {"name": _name(j), "dub": j["dub_label"], "run_after": j["run_after"]}
        for j in conn.execute(
            f"""SELECT {FETCH_COLS} {FETCH_JOIN} WHERE j.status = 'queued' AND j.type = 'fetch'
                ORDER BY j.run_after, j.id LIMIT 5"""
        )
    ]

    # ---- tonight -----------------------------------------------------------
    finished = conn.execute(
        f"""SELECT {FETCH_COLS} {FETCH_JOIN}
            WHERE j.type = 'fetch' AND j.status IN ('done', 'failed')
            ORDER BY j.updated_at DESC, j.id DESC LIMIT 300"""
    ).fetchall()
    since = w.since.timestamp()
    # The night the stats are for: tonight's window while open, else the last one.
    until = since + (w.closes_at - w.opens_at).total_seconds()
    counts = {"downloaded": 0, "missing": 0, "skipped": 0, "failed": 0}
    bytes_tonight, secs_tonight = 0, 0.0
    for j in finished:
        p = _p(j)
        if since <= j["updated_at"] <= until:
            counts[_result(j)] += 1
            if p.get("bytes") and p.get("seconds"):
                bytes_tonight += p["bytes"]
                secs_tonight += p["seconds"]
    tr.tonight = {
        **counts,
        "bytes": bytes_tonight,
        "rate": bytes_tonight / secs_tonight if secs_tonight else None,
    }

    # ---- estimate --------------------------------------------------------
    remaining = conn.execute(
        "SELECT count(*) FROM jobs WHERE type = 'fetch' AND status IN ('queued', 'running')"
    ).fetchone()[0]
    sizes = [p["bytes"] for p in map(_p, finished) if p.get("bytes")]
    rates = [p["rate"] for p in map(_p, finished[:20]) if p.get("rate")]
    from_history = bool(sizes and rates)
    if not sizes:
        avg = conn.execute(
            "SELECT avg(size_bytes) FROM copies WHERE source_kind = 'site' AND size_bytes > 0"
        ).fetchone()[0]
        sizes = [avg] if avg else [DEFAULT_FILM_BYTES]
    film_bytes = sum(sizes) / len(sizes)
    rate = sum(rates) / len(rates) if rates else DEFAULT_RATE
    ingest = conn.execute(
        """SELECT avg(updated_at - started_at) FROM (
               SELECT updated_at, started_at FROM jobs
               WHERE type = 'ingest' AND status = 'done' AND started_at IS NOT NULL
               ORDER BY updated_at DESC LIMIT 20)"""
    ).fetchone()[0]
    ingest_s = float(ingest) if ingest else DEFAULT_INGEST_S
    per_film = film_bytes / rate + ingest_s
    total_s = remaining * per_film
    night_s = w.regular_s
    left_tonight = (w.closes_at.timestamp() - now) if w.open_now else night_s
    finish_at = None
    if remaining and total_s <= left_tonight:
        start = now if w.open_now else w.opens_at.timestamp()
        finish_at = datetime.fromtimestamp(start + total_s, tz)
    if not remaining:
        nights = 0
    elif total_s <= left_tonight:
        nights = 1
    else:
        nights = 1 + math.ceil((total_s - left_tonight) / night_s)
    disk = storage.disk_status(settings.media_root, settings.min_free_gb)
    # A download sits in scratch until ingest remuxes it into the library (same disk
    # here), so one film's worth more is needed at any moment.
    needed = remaining * film_bytes + (film_bytes if remaining else 0)
    tr.estimate = Estimate(
        remaining=remaining,
        film_bytes=film_bytes,
        rate=rate,
        ingest_s=ingest_s,
        per_film_s=per_film,
        total_s=total_s,
        nights=nights,
        finish_at=finish_at,
        needed_bytes=needed,
        free_bytes=int(disk.free_gb * 1e9),
        keep_free_bytes=settings.min_free_gb * 10**9,
        from_history=from_history,
    )
    return tr
