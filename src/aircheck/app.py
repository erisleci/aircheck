"""The web app: the UI pages, /health, and the job worker and inbox watcher threads."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, clips_web, db, jellyfin, jobs, services, storage, web, window
from .config import Settings
from .inbox import InboxWatcher
from .jobs import Worker
from .recorder import Recorder
from .tmdb import client_from_settings
from .watch import Watcher

log = logging.getLogger("aircheck")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        storage.ensure_layout(settings)
        conn = db.connect(settings.db_path)
        version = db.migrate(conn)
        db.sync_iptv_sources(conn, settings.iptv_sources)
        app.state.db = conn
        log.info("catalog %s at schema v%d", settings.db_path, version)
        if missing := storage.missing_markers(settings):
            log.warning("media markers missing, library writes disabled: %s", missing)
        threads = []
        if settings.workers_enabled:

            def connect():
                return db.connect(settings.db_path)

            # The guide refreshes every EPG_REFRESH_H hours; the first one runs now.
            if not jobs.pending(conn, "epg", "repeat", True):
                jobs.enqueue(conn, "epg", {"repeat": True})
            # Old test clips are removed twice a day.
            if not jobs.pending(conn, "cleanup", "repeat", True):
                jobs.enqueue(conn, "cleanup", {"repeat": True})
            # Films filed under an older naming are renamed (runs before any download).
            # "repeat" marks it as the app's own job, kept off the Downloads page's list.
            if not jobs.pending(conn, "rename", "repeat", True):
                jobs.enqueue(conn, "rename", {"repeat": True})
            # Re-enroll and score voiceprints once a day, only when models are already present.
            if settings.voice_enabled:
                from . import voice

                # Voices from before songs were told apart get their language checked.
                if voice.unchecked_voices(conn) and not jobs.pending(
                    conn, "voice_language", "repeat", True
                ):
                    jobs.enqueue(conn, "voice_language", {"repeat": True}, delay_s=60)
                if not voice.missing_models(settings.models_dir) and not jobs.pending(
                    conn, "voice_enroll", "repeat", True
                ):
                    jobs.enqueue(conn, "voice_enroll", {"repeat": True}, delay_s=3600)
            # Overnight auto-publish checks periodically and queues one movie copy at a time.
            if not jobs.pending(conn, "publish_auto", "repeat", True):
                jobs.enqueue(conn, "publish_auto", {"repeat": True}, delay_s=60)

            from . import publish

            publish.sweep_tmp(conn, settings)

            def held(type_: str) -> bool:
                return window.held(settings, type_)

            app.state.recorder = Recorder(settings, connect)
            app.state.watcher = Watcher(settings, connect)
            threads = [
                Worker(
                    connect,
                    services.job_handlers(
                        settings,
                        exclude=(
                            "publish",
                            "publish_auto",
                            "publish_upload",
                            "clip_render",
                            "clip_transcribe",
                            "clip_inspect",
                        ),
                    ),
                    name="aircheck-worker",
                    held=held,
                ),
                Worker(
                    connect,
                    services.job_handlers(settings, only=("publish", "publish_auto")),
                    name="aircheck-publish-encode",
                    held=held,
                ),
                Worker(
                    connect,
                    services.job_handlers(settings, only=("publish_upload",)),
                    name="aircheck-publish-upload",
                    held=held,
                ),
                Worker(
                    connect,
                    services.job_handlers(
                        settings, only=("clip_render", "clip_transcribe", "clip_inspect")
                    ),
                    name="aircheck-clip",
                    held=held,
                ),
                InboxWatcher(settings, connect),
                app.state.recorder,
                app.state.watcher,
            ]
            for t in threads:
                t.start()
        try:
            yield
        finally:
            for t in threads:
                t.stop_event.set()
            conn.close()

    app = FastAPI(title="Aircheck", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.recorder = None
    app.state.watcher = None
    app.state.tmdb = client_from_settings(settings)
    app.state.refresh = lambda: jellyfin.refresh_library(settings)
    app.include_router(web.router)
    app.include_router(clips_web.router)
    app.mount("/static", StaticFiles(directory=web.STATIC_DIR), name="static")

    @app.get("/health")
    def health() -> JSONResponse:
        checks: dict[str, object] = {}
        ok = True

        try:
            row = app.state.db.execute(
                "SELECT (SELECT user_version FROM pragma_user_version) AS v,"
                " (SELECT count(*) FROM jobs WHERE status = 'failed') AS failed"
            ).fetchone()
            queued = app.state.db.execute(
                "SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()[0]
            checks["db"] = {
                "ok": True,
                "schema": row["v"],
                "failed_jobs": row["failed"],
                "queued_jobs": queued,
            }
        except Exception as e:  # noqa: BLE001
            checks["db"] = {"ok": False, "error": str(e)}
            ok = False

        missing = storage.missing_markers(settings)
        checks["media"] = {"ok": not missing, "missing_markers": [str(p) for p in missing]}
        ok = ok and not missing

        disks = {}
        for name, path in (("media", settings.media_root), ("scratch", settings.scratch_root)):
            if path.exists():
                d = storage.disk_status(path, settings.min_free_gb)
                disks[name] = {"free_gb": d.free_gb, "low": d.low}
        checks["disk"] = disks

        checks["config"] = {
            "tmdb": settings.tmdb_api_key is not None,
            "gemini": settings.gemini_api_key is not None,
            "telegram": settings.telegram_bot_token is not None,
            "iptv_sources": len(settings.iptv_sources),
            "backup_enabled": settings.backup_enabled,
        }

        return JSONResponse(
            {"status": "ok" if ok else "degraded", "version": __version__, "checks": checks},
            status_code=200 if ok else 503,
        )

    return app
