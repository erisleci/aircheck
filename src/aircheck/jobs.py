"""Persistent job queue on the `jobs` table. Jobs survive restarts: anything left
'running' by a crash goes back to 'queued' when the worker starts."""

from __future__ import annotations

import contextvars
import json
import logging
import sqlite3
import threading
import time
import traceback
from collections.abc import Callable

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 5

Handler = Callable[[dict], object]


class Defer(Exception):  # noqa: N818
    """Raised by a handler to run the job later without counting an attempt."""

    def __init__(self, run_at: int, reason: str = ""):
        super().__init__(reason)
        self.run_at = run_at
        self.reason = reason


def enqueue(conn: sqlite3.Connection, type_: str, payload: dict, delay_s: int = 0) -> int:
    with conn:
        return conn.execute(
            "INSERT INTO jobs (type, payload, run_after) VALUES (?, ?, unixepoch() + ?)",
            (type_, json.dumps(payload, ensure_ascii=False), delay_s),
        ).lastrowid


def pending(conn: sqlite3.Connection, type_: str, key: str, value: str) -> bool:
    """Is there a queued or running job of this type whose payload[key] == value?

    The job that asks is left out: a repeating job checks this before queuing its next
    run, while its own row is still 'running'."""
    row = conn.execute(
        """SELECT 1 FROM jobs WHERE type = ? AND status IN ('queued', 'running')
           AND json_extract(payload, '$.' || ?) = ? AND id IS NOT ? LIMIT 1""",
        (type_, key, value, current_job()),
    ).fetchone()
    return row is not None


def recover(conn: sqlite3.Connection, types: list[str] | None = None) -> int:
    with conn:
        if types:
            placeholders = ",".join("?" * len(types))
            return conn.execute(
                f"UPDATE jobs SET status = 'queued', updated_at = unixepoch()"
                f" WHERE status = 'running' AND type IN ({placeholders})",
                types,
            ).rowcount
        return conn.execute(
            "UPDATE jobs SET status = 'queued', updated_at = unixepoch() WHERE status = 'running'"
        ).rowcount


def claim(conn: sqlite3.Connection, types: list[str]) -> sqlite3.Row | None:
    placeholders = ",".join("?" * len(types))
    with conn:
        return conn.execute(
            f"""UPDATE jobs SET status = 'running', attempts = attempts + 1,
                    updated_at = unixepoch(), started_at = unixepoch(), progress = NULL
                WHERE id = (SELECT id FROM jobs WHERE status = 'queued'
                            AND run_after <= unixepoch() AND type IN ({placeholders})
                            ORDER BY CASE type WHEN 'fetch' THEN 1 ELSE 0 END,
                                     run_after, id
                            LIMIT 1)
                RETURNING *""",
            types,
        ).fetchone()


def finish(conn: sqlite3.Connection, job_id: int) -> None:
    with conn:
        conn.execute(
            "UPDATE jobs SET status = 'done', last_error = NULL, updated_at = unixepoch()"
            " WHERE id = ?",
            (job_id,),
        )


def fail(conn: sqlite3.Connection, job: sqlite3.Row, error: str, final: bool = False) -> None:
    final = final or job["attempts"] >= MAX_ATTEMPTS
    backoff = min(3600, 60 * 2 ** (job["attempts"] - 1))
    with conn:
        conn.execute(
            """UPDATE jobs SET status = ?, last_error = ?, run_after = unixepoch() + ?,
                   updated_at = unixepoch() WHERE id = ?""",
            ("failed" if final else "queued", error[-2000:], backoff, job["id"]),
        )


_current: contextvars.ContextVar[int | None] = contextvars.ContextVar("job", default=None)


def current_job() -> int | None:
    """The id of the job the calling handler runs for, if any."""
    return _current.get()


def set_progress(conn: sqlite3.Connection, job_id: int | None, progress: dict) -> None:
    if job_id is None:
        return
    with conn:
        conn.execute("UPDATE jobs SET progress = ? WHERE id = ?", (json.dumps(progress), job_id))


def run_one(
    conn: sqlite3.Connection,
    handlers: dict[str, Handler],
    held: Callable[[str], bool] | None = None,
) -> bool:
    """Run the next ready job, leaving the types that are `held` in the queue. Returns
    False when there was nothing to do."""
    types = [t for t in handlers if held is None or not held(t)]
    job = claim(conn, types) if types else None
    if job is None:
        return False
    log.info("job %s %s attempt %s", job["id"], job["type"], job["attempts"])
    token = _current.set(job["id"])
    try:
        handlers[job["type"]](json.loads(job["payload"]))
    except Defer as d:
        log.info("job %s deferred: %s", job["id"], d.reason)
        with conn:
            conn.execute(
                """UPDATE jobs SET status = 'queued', attempts = attempts - 1, run_after = ?,
                       updated_at = unixepoch() WHERE id = ?""",
                (d.run_at, job["id"]),
            )
    except Exception as e:  # noqa: BLE001
        log.error("job %s failed: %s", job["id"], e)
        fail(
            conn, job, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}",
            final=getattr(e, "final", False),
        )  # fmt: skip
    else:
        finish(conn, job["id"])
    finally:
        _current.reset(token)
    return True


class Worker(threading.Thread):
    """One worker thread with its own connection: jobs run one at a time."""

    def __init__(
        self,
        connect: Callable[[], sqlite3.Connection],
        handlers: Callable[[sqlite3.Connection], dict[str, Handler]],
        idle_s: float = 5.0,
        held: Callable[[str], bool] | None = None,
        name: str = "aircheck-worker",
    ):
        super().__init__(name=name, daemon=True)
        self._connect = connect
        self._handlers = handlers
        self._idle_s = idle_s
        self._held = held
        self.stop_event = threading.Event()

    def run(self) -> None:
        conn = self._connect()
        handlers = self._handlers(conn)
        n = recover(conn, list(handlers))
        if n:
            log.info("requeued %d interrupted jobs", n)
        while not self.stop_event.is_set():
            try:
                if not run_one(conn, handlers, self._held):
                    self.stop_event.wait(self._idle_s)
            except Exception:  # noqa: BLE001
                log.exception("worker loop error")
                time.sleep(self._idle_s)
        conn.close()
