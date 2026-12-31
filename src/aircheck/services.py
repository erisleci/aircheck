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
from .ingest import Ingester, LabelTaken
from .langcheck import WhisperDetector
from .matcher import Matcher
from .tmdb import client_from_settings

log = logging.getLogger(__name__)


def queue_voice(settings: Settings, conn: sqlite3.Connection, copy_id: int) -> None:
    """Queue the voice analysis of a healthy, trimmed film that has none yet."""
    if not settings.voice_enabled:
        return
    from . import voice

    if voice.missing_models(settings.models_dir):
        return
    row = conn.execute(
        """SELECT c.id FROM copies c
           JOIN titles t ON t.id = c.title_id
           WHERE c.id = ? AND t.kind = 'movie'
             AND c.health = 'ok' AND c.needs_trim = 0
             AND NOT EXISTS (
                 SELECT 1 FROM voice_clusters vc WHERE vc.copy_id = c.id
             )""",
        (copy_id,),
    ).fetchone()
    if row and not jobs.pending(conn, "voice_analyze", "copy_id", copy_id):
        jobs.enqueue(conn, "voice_analyze", {"copy_id": copy_id})


def queue_after_ingest(settings: Settings, conn: sqlite3.Connection, copy_id: int) -> None:
    """Queue what follows a filed copy, whether the inbox or the command line filed it:
    auto-trim when it needs trimming, else its voices."""
    if settings.autotrim:
        row = conn.execute("SELECT needs_trim FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if row and row["needs_trim"] and not jobs.pending(conn, "autotrim", "copy_id", copy_id):
            jobs.enqueue(conn, "autotrim", {"copy_id": copy_id})
    queue_voice(settings, conn, copy_id)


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


def _guide_alert(settings: Settings, missed: list[str], total: int) -> None:
    from . import telegram

    what = "any channel" if len(missed) == total else ", ".join(missed)
    try:
        telegram.send(
            settings,
            f"The TV guide could not be read for {what}, twice in a row. Films already in the"
            " guide are still recorded; it is tried again by itself.",
        )
    except Exception as e:  # noqa: BLE001
        log.warning("guide: Telegram note failed: %s", e)


def job_handlers(
    settings: Settings,
    *,
    only: tuple[str, ...] | None = None,
    exclude: tuple[str, ...] = (),
):
    def make(conn: sqlite3.Connection):
        ing = ingester(settings, conn)

        def stop_if_quiet() -> None:
            """For long jobs that were already running when the quiet hours began."""
            if until := window.quiet_until(settings):
                raise jobs.Defer(until, "quiet hours")

        def _voice_progress(job_id: int | None, default_stage: str, stoppable: bool = False):
            def report(*args) -> None:
                if stoppable:
                    stop_if_quiet()
                if len(args) == 2:
                    stage, done, total = default_stage, args[0], args[1]
                elif len(args) >= 3:
                    if isinstance(args[0], str):
                        stage, done, total = args[0], args[1], args[2]
                    else:
                        done, total, stage = args[0], args[1], args[2]
                else:
                    return
                jobs.set_progress(conn, job_id, {"stage": stage, "done": done, "total": total})

            return report

        def ingest(payload: dict) -> None:
            path = Path(payload["path"])
            if not path.exists():
                return  # already ingested or removed by hand
            res = ing.ingest(path)
            copy_id = getattr(res, "copy_id", None)
            if copy_id:
                queue_after_ingest(settings, conn, copy_id)

        def epg(payload: dict) -> None:
            """Refresh the guide, then queue the next refresh. The channel list is read
            again from the stream sources first, so a renamed stream is picked up."""
            from . import epg as guide
            from . import streams

            fails = int(payload.get("fails") or 0)
            try:
                if payload.get("streams", True):
                    streams.sync_streams(conn)
                got = guide.refresh(conn, settings, ing.matcher)
                missed = [ch for ch, n in got.items() if n < 0]
                fails = fails + 1 if missed else 0
                if fails == 2:  # once per outage, and not for a single hiccup
                    _guide_alert(settings, missed, len(got))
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
                    # After a failure: in 30 min, then 1 h, 2 h, up to the usual interval.
                    delay = settings.epg_refresh_h * 3600
                    if fails:
                        delay = min(delay, 1800 * 2 ** min(fails - 1, 10))
                    again = {"repeat": True, **({"fails": fails} if fails else {})}
                    jobs.enqueue(conn, "epg", again, delay_s=delay)

        def cleanup(payload: dict) -> None:
            """Twice a day: remove test clips older than RECORD_TEST_KEEP_H, test rows
            older than a week, repeat recordings, and abandoned clip scratch dirs."""
            from . import clips

            try:
                clean_tests(settings, conn)
                clean_repeats(settings)
                clips.sweep_scratch(settings, conn)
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
                stop_if_quiet()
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
            try:
                ing.relabel(payload["copy_id"], payload["label"])
            except LabelTaken as e:  # a retry can't help: the copy keeps its label
                log.info("copy %s not relabelled: %s", payload["copy_id"], e)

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

            copy_id = payload["copy_id"]
            checks.check(conn, copy_id, to_trash=ing._to_trash)
            if ing.refresh:
                ing.refresh()
            queue_voice(settings, conn, copy_id)

        def voice_analyze(payload: dict) -> None:
            from . import voice

            copy_id = int(payload["copy_id"])
            force = bool(payload.get("force", False))
            n = voice.analyze_copy(conn, copy_id, settings.models_dir, force=force)
            if n > 0:
                voice.check_languages(conn, detector(settings).probs, copy_id=copy_id)
                voice.score_copy(conn, copy_id)

        def voice_language(payload: dict) -> None:
            """Voices analysed before their language was checked, ten minutes at a time so
            that imports and trims get their turn."""
            from . import voice

            job_id = jobs.current_job()
            res = voice.check_languages(
                conn,
                detector(settings).probs,
                budget_s=600,
                progress=_voice_progress(job_id, "checking languages", stoppable=True),
            )
            jobs.set_progress(conn, job_id, {"stage": "done", **res})
            if res["remaining"]:
                jobs.enqueue(conn, "voice_language", {"repeat": True}, delay_s=60)
            else:
                jobs.enqueue(conn, "voice_enroll", {"repeat": False})

        def voice_enroll(payload: dict) -> None:
            from . import voice

            job_id = jobs.current_job()
            try:
                st = voice.enroll_and_score(
                    conn,
                    progress=_voice_progress(job_id, "enrolling & scoring"),
                )
                jobs.set_progress(
                    conn,
                    job_id,
                    {
                        "stage": "done",
                        "known_films": st.known_films,
                        "enrolled_actors": st.enrolled_actors,
                        "scored_copies": st.scored_copies,
                        "auto_applied": st.auto_applied,
                        "suggested": st.suggested,
                        "dub_checks": st.dub_checks,
                    },
                )
            finally:
                if payload.get("repeat") and not jobs.pending(conn, "voice_enroll", "repeat", True):
                    jobs.enqueue(conn, "voice_enroll", {"repeat": True}, delay_s=24 * 3600)

        def voice_backfill(payload: dict) -> None:
            from . import voice

            job_id = jobs.current_job()
            res = voice.backfill(
                conn,
                settings.models_dir,
                limit=payload.get("limit"),
                detect=detector(settings).probs,
                progress=_voice_progress(job_id, "analyzing films", stoppable=True),
            )
            jobs.set_progress(conn, job_id, {"stage": "done", **res})
            if res.get("analyzed", 0) > 0:
                voice.enroll_and_score(
                    conn,
                    progress=_voice_progress(job_id, "enrolling & scoring"),
                )

        def nfo(payload: dict) -> None:
            ing.rewrite_nfos(title_id=payload.get("title_id"))

        def rename(payload: dict) -> None:
            ing.rename_folders()

        def publish_job(payload: dict) -> None:
            from . import publish as pub

            job_id = jobs.current_job()
            if pub.is_paused(conn):
                raise jobs.Defer(int(time.time()) + 86400, "publishing paused")
            if not payload.get("now"):
                wait = next_publish_start(settings)
                if wait is not None:
                    raise jobs.Defer(wait, "outside the publish window")

            cap_gb = pub.get_max_gb(conn)
            if pub.over_storage_cap(conn, cap_gb):
                used_gb = pub.total_published_bytes(conn) / 1e9
                reason = f"storage cap reached ({used_gb:.1f} / {cap_gb:g} GB)"
                jobs.set_progress(conn, job_id, {"stage": "capped", "reason": reason})
                raise jobs.Defer(int(time.time()) + 86400, reason)

            # 1-ahead backpressure: keep at most 1 prepared .mp4 waiting in the upload queue.
            queued_uploads = conn.execute(
                "SELECT count(*) FROM jobs WHERE type = 'publish_upload' AND status = 'queued'"
            ).fetchone()[0]
            if queued_uploads >= 1:
                reason = "waiting for upload slot"
                jobs.set_progress(conn, job_id, {"stage": "waiting", "reason": reason})
                raise jobs.Defer(int(time.time()) + 15, reason)

            copy_id = int(payload["copy_id"])
            if jobs.pending(conn, "publish_upload", "copy_id", copy_id):
                return

            row = conn.execute(
                """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year
                   FROM copies c
                   JOIN titles t ON t.id = c.title_id
                   WHERE c.id = ?""",
                (copy_id,),
            ).fetchone()
            if row is None:
                return

            raw_strat = str(payload.get("strategy") or pub.get_strategy(conn)).strip().lower()
            strategy: pub.Strategy = "e" if raw_strat == "e" else "c"

            pub_row = conn.execute(
                "SELECT source_size, source_mtime_ns, strategy FROM published_copies"
                " WHERE copy_id = ?",
                (copy_id,),
            ).fetchone()
            src_path = Path(row["path"])
            if pub_row is not None and pub_row["strategy"] == strategy and src_path.is_file():
                st = src_path.stat()
                if (
                    int(pub_row["source_size"]) == st.st_size
                    and int(pub_row["source_mtime_ns"]) == st.st_mtime_ns
                ):
                    jobs.set_progress(conn, job_id, {"stage": "done", "status": "reused"})
                    return

            def check_paused() -> None:
                stop_if_quiet()
                if pub.is_paused(conn):
                    raise jobs.Defer(int(time.time()) + 86400, "publishing paused")

            prepared = pub.prepare_copy(
                conn,
                settings,
                row,
                strategy=strategy,
                progress_cb=lambda info: jobs.set_progress(conn, job_id, info),
                check_paused=check_paused,
            )
            if prepared is None:
                jobs.set_progress(conn, job_id, {"stage": "skipped"})
                return

            jobs.enqueue(
                conn,
                "publish_upload",
                prepared.to_payload(now=bool(payload.get("now"))),
            )

        def publish_upload_job(payload: dict) -> None:
            from . import publish as pub

            job_id = jobs.current_job()
            if pub.is_paused(conn):
                raise jobs.Defer(int(time.time()) + 86400, "publishing paused")
            if not payload.get("now"):
                wait = next_publish_start(settings)
                if wait is not None:
                    raise jobs.Defer(wait, "outside the publish window")

            cap_gb = pub.get_max_gb(conn)
            if pub.over_storage_cap(conn, cap_gb):
                used_gb = pub.total_published_bytes(conn) / 1e9
                reason = f"storage cap reached ({used_gb:.1f} / {cap_gb:g} GB)"
                jobs.set_progress(conn, job_id, {"stage": "capped", "reason": reason})
                raise jobs.Defer(int(time.time()) + 86400, reason)

            prepared = pub.PreparedCopy.from_payload(payload)
            if not prepared.tmp_path.is_file() or prepared.tmp_path.stat().st_size == 0:
                log.warning(
                    "publish_upload: prepared file missing for copy #%d (%s), re-enqueueing",
                    prepared.copy_id,
                    prepared.tmp_path,
                )
                prepared.tmp_path.unlink(missing_ok=True)
                if not jobs.pending(conn, "publish", "copy_id", prepared.copy_id):
                    jobs.enqueue(
                        conn,
                        "publish",
                        {
                            "copy_id": prepared.copy_id,
                            "strategy": prepared.strategy,
                            "now": bool(payload.get("now", True)),
                        },
                    )
                jobs.set_progress(
                    conn, job_id, {"stage": "requeued", "reason": "prepared file missing"}
                )
                return

            def check_paused() -> None:
                stop_if_quiet()
                if pub.is_paused(conn):
                    raise jobs.Defer(int(time.time()) + 86400, "publishing paused")

            res = pub.upload_prepared(
                conn,
                settings,
                prepared,
                progress_cb=lambda info: jobs.set_progress(conn, job_id, info),
                check_paused=check_paused,
            )
            if res.status == "failed":
                raise pub.PublishError(res.error or "publish upload failed")

            if res.status in ("published", "reused") and settings.publish_out_dir is not None:
                pub.export_catalog(conn, settings, out_dir=settings.publish_out_dir)

            if not payload.get("now") and pub.is_auto(conn):
                pub.maybe_enqueue_auto(conn, settings)

        def publish_auto(payload: dict) -> None:
            from . import publish as pub

            try:
                pub.maybe_enqueue_auto(conn, settings)
            finally:
                if payload.get("repeat", True) and not jobs.pending(
                    conn, "publish_auto", "repeat", True
                ):
                    jobs.enqueue(conn, "publish_auto", {"repeat": True}, delay_s=600)

        def clip_render(payload: dict) -> None:
            from . import clips

            job_id = jobs.current_job()
            clips.run_render_job(
                conn,
                settings,
                payload,
                check_quiet=stop_if_quiet,
                progress_cb=lambda info: jobs.set_progress(conn, job_id, info),
            )

        def clip_transcribe(payload: dict) -> None:
            from . import clips

            job_id = jobs.current_job()
            clips.run_transcribe_job(
                conn,
                settings,
                payload,
                check_quiet=stop_if_quiet,
                progress_cb=lambda info: jobs.set_progress(conn, job_id, info),
            )

        def clip_inspect(payload: dict) -> None:
            from . import clips

            job_id = jobs.current_job()
            clips.run_inspect_job(
                conn,
                settings,
                payload,
                progress_cb=lambda info: jobs.set_progress(conn, job_id, info),
            )

        all_handlers = {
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
            "voice_analyze": voice_analyze,
            "voice_enroll": voice_enroll,
            "voice_language": voice_language,
            "voice_backfill": voice_backfill,
            "publish": publish_job,
            "publish_upload": publish_upload_job,
            "publish_auto": publish_auto,
            "clip_render": clip_render,
            "clip_transcribe": clip_transcribe,
            "clip_inspect": clip_inspect,
        }
        if only is not None:
            return {k: v for k, v in all_handlers.items() if k in only}
        if exclude:
            return {k: v for k, v in all_handlers.items() if k not in exclude}
        return all_handlers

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


def next_publish_start(settings: Settings, now: datetime | None = None) -> int | None:
    """None inside the publish window (PUBLISH_WINDOW_START/END), else the Unix time it
    next opens. Extending the download window doesn't change it."""
    hours = {
        "download_window_start": settings.publish_window_start,
        "download_window_end": settings.publish_window_end,
    }
    return next_window_start(settings.model_copy(update=hours), now=now)
