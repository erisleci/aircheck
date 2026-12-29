"""Pluggable source registry.

Custom catalog/fetch plugins can register themselves via `register(name, module, ...)`
implementing `discover(conn, matcher, ...)` and `fetch(conn, item_id, downloads_dir, ...)`.
The core repository ships no site-specific scrapers.
"""

from __future__ import annotations

import json
import sqlite3
from types import ModuleType

from .. import jobs
from ..wanted import Shelf, label_key, same_dub, why_not_wanted

SITES: tuple[str, ...] = ()
CATALOG_ONLY: tuple[str, ...] = ()
ALL_SITES: tuple[str, ...] = ()
QUEUE_ONLY: tuple[str, ...] = ()

_REGISTRY: dict[str, ModuleType] = {}


def register(name: str, mod: ModuleType, *, catalog_only: bool = False) -> None:
    """Register an external source plugin."""
    global SITES, CATALOG_ONLY, ALL_SITES
    _REGISTRY[name] = mod
    if catalog_only:
        if name not in CATALOG_ONLY:
            CATALOG_ONLY = (*CATALOG_ONLY, name)
    elif name not in SITES:
        SITES = (*SITES, name)
    ALL_SITES = SITES + CATALOG_ONLY


def can_fetch(site: str) -> bool:
    return site in SITES or site in QUEUE_ONLY


def module(site: str) -> ModuleType:
    if site in _REGISTRY:
        return _REGISTRY[site]
    raise ValueError(f"unknown source plugin {site!r}")


def wanted_items(
    conn: sqlite3.Connection, *, year_cutoff: int, sites: list[str] | None = None
) -> list[sqlite3.Row]:
    """Matched, wanted, not yet queued or downloaded. Oldest films first.

    One item per film and dub: a repost of a dub already listed or queued is left
    out, and of two sources with the same film and dub the preferred one is kept.
    """
    sites = list(sites or SITES)
    if not sites:
        return []
    rank = {s: i for i, s in enumerate(SITES)}
    rows = conn.execute(
        f"""SELECT s.*, t.year AS t_year FROM site_items s JOIN titles t ON t.id = s.title_id
            WHERE s.site IN ({",".join("?" * len(sites))}) AND s.status = 'new'""",
        sites,
    ).fetchall()
    rows.sort(key=lambda r: (r["t_year"] or 0, r["title_id"], rank.get(r["site"], 99), r["id"]))
    seen = {
        (r["title_id"], label_key(r["dub_label"]))
        for r in conn.execute(
            "SELECT title_id, dub_label FROM site_items WHERE status = 'queued'"
            " AND title_id IS NOT NULL"
        )
    }
    queued_films = {tid for tid, _ in seen}
    out = []
    for r in rows:
        key = (r["title_id"], label_key(r["dub_label"]))
        if key in seen or (key[1] is None and r["title_id"] in queued_films):
            continue  # an item that doesn't name its dub may be a repost: one is enough
        if (
            why_not_wanted(conn, r["title_id"], year_cutoff=year_cutoff, dub_label=r["dub_label"])
            is None
        ):
            out.append(r)
            seen.add(key)
            queued_films.add(r["title_id"])
    return out


def _source_animated(row: sqlite3.Row) -> bool:
    try:
        genres = json.loads(row["genres"] or "[]")
    except ValueError:
        return False
    return any(str(g).casefold().startswith(("animac", "animat")) for g in genres)


def missing_items(
    conn: sqlite3.Connection, *, year_cutoff: int, shelf: Shelf | None = None
) -> list[sqlite3.Row]:
    """Catalog items with no downloadable media, for films still wanted: not owned
    in that dub, and not queued from another source. Oldest films first."""
    rows = conn.execute(
        """SELECT s.*, t.title_sq AS t_sq, t.title_en AS t_en, t.year AS t_year
           FROM site_items s LEFT JOIN titles t ON t.id = s.title_id
           WHERE s.status = 'missing'
           ORDER BY coalesce(t.year, s.year), coalesce(t.title_en, s.title_en, s.title_sq)"""
    ).fetchall()
    queued: dict[int, list[str | None]] = {}
    for tid, label in conn.execute(
        "SELECT title_id, dub_label FROM site_items WHERE status = 'queued'"
        " AND title_id IS NOT NULL"
    ):
        queued.setdefault(tid, []).append(label)
    shelf = shelf or Shelf(conn)
    out = []
    for r in rows:
        if r["title_id"] is None:
            out.append(r)
            continue
        on_way = queued.get(r["title_id"], [])
        if on_way and (
            label_key(r["dub_label"]) is None or any(same_dub(r["dub_label"], q) for q in on_way)
        ):
            continue
        reason = why_not_wanted(
            conn,
            r["title_id"],
            year_cutoff=year_cutoff,
            dub_label=r["dub_label"],
            source_animated=_source_animated(r),
            shelf=shelf,
        )
        if reason is None:
            out.append(r)
    return out


def queue(
    conn: sqlite3.Connection, item_id: int, *, now: bool = False, site: str | None = None
) -> int:
    """Queue an item's fetch job."""
    if site is None:
        row = conn.execute("SELECT site FROM site_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise ValueError(f"no site_items row {item_id}")
        site = row["site"]
    if not can_fetch(site):
        raise ValueError(f"{site} does not support fetching")
    with conn:
        conn.execute("UPDATE site_items SET status = 'queued' WHERE id = ?", (item_id,))
    return jobs.enqueue(conn, "fetch", {"site": site, "item_id": item_id, "now": now})
