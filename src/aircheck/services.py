"""Builds the pieces that need settings: matcher, ingester, job handlers."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

from . import jellyfin, jobs, window
from .config import Settings
from .ingest import Ingester
from .langcheck import WhisperDetector
from .matcher import Matcher
from .tmdb import client_from_settings

log = logging.getLogger(__name__)


@cache
def _detector(model: str, root: str) -> WhisperDetector:
    # One model per process: it is large, and loading it takes a while.
    return WhisperDetector(model, Path(root))


def detector(settings: Settings) -> WhisperDetector:
    return _detector(settings.whisper_model, str(settings.models_dir))


def ingester(settings: Settings, conn: sqlite3.Connection) -> Ingester:
    return Ingester(
        settings,
        conn,
        Matcher(conn, client_from_settings(settings)),
        detector(settings),
        refresh=lambda: jellyfin.refresh_library(settings),
    )


def job_handlers(settings: Settings):
    def make(conn: sqlite3.Connection):
        ing = ingester(settings, conn)

        def ingest(payload: dict) -> None:
            path = Path(payload["path"])
            if not path.exists():
                return  # already ingested or removed by hand
            res = ing.ingest(path)
            copy_id = getattr(res, "copy_id", None)
            if copy_id and settings.autotrim:
                row = conn.execute(
                    "SELECT needs_trim FROM copies WHERE id = ?", (copy_id,)
                ).fetchone()
                if row and row["needs_trim"]:
                    jobs.enqueue(conn, "autotrim", {"copy_id": copy_id})

        def epg(payload: dict) -> None:
            """Refresh the guide, then queue the next refresh. The channel list is read
            again from the stream sources first, so a renamed stream is picked up."""
            from . import epg as guide
            from . import streams

            try:
                if payload.get("streams", True):
                    streams.sync_streams(conn)
                guide.refresh(conn, settings, ing.matcher)
                try:
                    from . import shows

                    shows.track(conn, settings, ing.matcher.tmdb)
                except Exception:  # noqa: BLE001
                    log.exception("shows: tracking failed")
                try:
                    from . import kinds

                    kinds.notify(conn, settings)
                except Exception:  # noqa: BLE001
                    log.exception("kinds: notifying failed")
            finally:
                if payload.get("repeat", True) and not jobs.pending(conn, "epg", "repeat", True):
                    jobs.enqueue(
                        conn, "epg", {"repeat": True}, delay_s=settings.epg_refresh_h * 3600
                    )

        def cleanup(payload: dict) -> None:
            """Twice a day: remove test clips older than RECORD_TEST_KEEP_H, and test
            rows older than a week."""
            try:
                clean_tests(settings, conn)
                clean_repeats(settings)
            finally:
                if payload.get("repeat", True) and not jobs.pending(
                    conn, "cleanup", "repeat", True
                ):
                    jobs.enqueue(conn, "cleanup", {"repeat": True}, delay_s=12 * 3600)

        def fetch(payload: dict) -> None:
            from .recorder import recording_now

            if recording_now(conn):
                # Recordings come first (DESIGN "Recorder"): keep the line for the stream.
                raise jobs.Defer(int(time.time()) + 600, "a recording is running")
            if window.paused(conn):
                # Held until resume() makes it ready again; the day is only a backstop.
                raise jobs.Defer(int(time.time()) + 86400, "downloads paused")
            if not payload.get("now"):
                wait = next_window_start(settings, extended_until=window.extended_until(conn))
                if wait is not None:
                    raise jobs.Defer(wait, "outside the download window")
            from . import sources

            site = sources.module(payload["site"])

            job_id = jobs.current_job()
            t0 = time.time()
            first: list[int] = []  # bytes already on disk from an earlier attempt

            def report(done: int, total: int | None, rate: float) -> None:
                if window.paused(conn):  # stop here; the .part is kept for the resume
                    raise jobs.Defer(int(time.time()) + 86400, "downloads paused")
                if not first:
                    first.append(done)
                jobs.set_progress(
                    conn,
                    job_id,
                    {"stage": "downloading", "done": done, "total": total, "rate": rate},
                )

            out = site.fetch(
                conn,
                payload["item_id"],
                settings.downloads_dir,
                min_free_bytes=settings.min_free_gb * 10**9,
                on_progress=report,
            )
            row = conn.execute(
                "SELECT status FROM site_items WHERE id = ?", (payload["item_id"],)
            ).fetchone()
            final: dict = {"stage": "done", "result": row["status"] if row else "gone"}
            if out is not None:
                size = out.stat().st_size
                secs = max(time.time() - t0, 1e-3)
                fresh = size - (first[0] if first and first[0] < size else 0)
                final |= {"bytes": size, "seconds": round(secs, 1), "rate": fresh / secs}
            jobs.set_progress(conn, job_id, final)

        def refile(payload: dict) -> None:
            ing.refile(payload["copy_id"], tmdb_id=payload.get("tmdb_id"))

        def relabel(payload: dict) -> None:
            ing.relabel(payload["copy_id"], payload["label"])

        def trim(payload: dict) -> None:
            """Cut a copy. A trim made by hand first teaches auto-trim its two edges;
            an automatic one keeps where the untrimmed file went, for undo. Then the
            copy is checked."""
            from . import autotrim
            from . import trim as cutter

            copy_id = payload["copy_id"]
            c = conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
            if c is not None and not payload.get("auto") and Path(c["path"]).exists():
                try:
                    autotrim.learn(conn, c, Path(c["path"]), payload["start_s"], payload["end_s"])
                except Exception:  # noqa: BLE001
                    log.exception("auto-trim: learning from copy %s failed", copy_id)
            moved: list[Path] = []

            def to_trash(p: Path) -> Path:
                moved.append(ing._to_trash(p))
                return moved[-1]

            cutter.cut(
                conn,
                copy_id,
                payload["start_s"],
                payload["end_s"],
                to_trash=to_trash,
                frames_dir=settings.frames_dir / str(copy_id),
            )
            if payload.get("auto") and moved:
                with conn:
                    conn.execute(
                        "UPDATE auto_trims SET untrimmed_path = ? WHERE copy_id = ?",
                        (str(moved[0]), copy_id),
                    )
            if not jobs.pending(conn, "check", "copy_id", copy_id):
                jobs.enqueue(conn, "check", {"copy_id": copy_id})
            if ing.refresh:
                ing.refresh()

        def autotrim(payload: dict) -> None:
            from . import autotrim as auto
            from . import checks

            p = auto.run(conn, payload["copy_id"])
            if p is not None and p.av_offset_s is not None:
                checks.add_problem(
                    conn, payload["copy_id"], {"kind": "av", "offset_s": round(p.av_offset_s, 1)}
                )

        def check(payload: dict) -> None:
            from . import checks

            checks.check(conn, payload["copy_id"], to_trash=ing._to_trash)
            if ing.refresh:
                ing.refresh()

        def nfo(payload: dict) -> None:
            ing.rewrite_nfos(title_id=payload.get("title_id"))

        def rename(payload: dict) -> None:
            ing.rename_folders()

        return {
            "ingest": ingest,
            "rename": rename,
            "fetch": fetch,
            "refile": refile,
            "relabel": relabel,
            "nfo": nfo,
            "epg": epg,
            "cleanup": cleanup,
            "trim": trim,
            "autotrim": autotrim,
            "check": check,
        }

    return make


def clean_tests(settings: Settings, conn: sqlite3.Connection, now: int | None = None) -> int:
    """Delete test clips and thumbnails older than RECORD_TEST_KEEP_H. Returns files removed."""
    now = int(now or time.time())
    cutoff = now - settings.record_test_keep_h * 3600
    removed = 0
    rows = conn.execute(
        """SELECT id, clip_path, thumb_path FROM recording_tests
           WHERE coalesce(finished_at, created_at) < ?
           AND (clip_path IS NOT NULL OR thumb_path IS NOT NULL)""",
        (cutoff,),
    ).fetchall()
    for r in rows:
        for f in (r["clip_path"], r["thumb_path"]):
            if f and Path(f).exists():
                Path(f).unlink()
                removed += 1
    with conn:
        conn.executemany(
            "UPDATE recording_tests SET clip_path = NULL, thumb_path = NULL WHERE id = ?",
            [(r["id"],) for r in rows],
        )
        conn.execute(
            "DELETE FROM recording_tests WHERE created_at < ? AND status IN ('ok', 'failed')",
            (now - 7 * 86400,),
        )
    # Strays: clips no row points at (e.g. a test cut short by a restart).
    if settings.tests_dir.is_dir():
        kept = {
            p
            for r in conn.execute("SELECT clip_path, thumb_path FROM recording_tests")
            for p in r
            if p
        }
        for f in settings.tests_dir.iterdir():
            if str(f) not in kept and f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
    return removed


def clean_repeats(settings: Settings, now: float | None = None) -> int:
    """Delete repeat recordings (trash/repeats/) older than SERIES_REPEAT_KEEP_D days.
    Their audio stays in `fingerprints`, so later airings are still caught. Returns
    files removed."""
    folder = settings.media_root / "trash" / "repeats"
    if not folder.is_dir():
        return 0
    cutoff = (now or time.time()) - settings.series_repeat_keep_d * 86400
    removed = 0
    for f in folder.iterdir():
        if f.is_file() and f.stat().st_mtime < cutoff:
            f.unlink()
            removed += 1
    if removed:
        log.info("cleanup: deleted %d repeat recordings", removed)
    return removed


def next_window_start(
    settings: Settings, now: datetime | None = None, extended_until: int | None = None
) -> int | None:
    """None inside the download window (or a one-night extension of it, see
    window.py), else the Unix time it next opens."""
    tz = ZoneInfo(settings.tz)
    now = now.astimezone(tz) if now else datetime.now(tz)
    start, end = settings.download_window_start, settings.download_window_end
    if start <= now.hour < end:
        return None
    if night := window.extension_night(settings, extended_until):
        opens, closes = night
        if opens <= now < closes:
            return None
        if now < opens < now + timedelta(days=1):
            return int(opens.timestamp())
    opens = now.replace(hour=start, minute=0, second=0, microsecond=0)
    if now.hour >= end:
        opens += timedelta(days=1)
    return int(opens.timestamp())
