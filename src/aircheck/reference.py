"""Reference catalog data: tracking known dubs, voice casts, and posters for Jellyfin
NFO enrichment (docs/ARCHITECTURE.md, "Reference catalogs").

Reference metadata is imported from local JSON snapshots rather than scraped at runtime.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .normalize import normalize, person_key
from .wanted import why_not_wanted

log = logging.getLogger(__name__)


@dataclass
class ImportStats:
    titles: int = 0
    films: int = 0
    series: int = 0
    people: int = 0
    dubs: int = 0
    credits: int = 0
    matched: int = 0
    review: int = 0
    unmatched: int = 0
    kept: int = 0


def studio_key(name: str | None) -> str | None:
    """Normalize a dub studio name so spelling/word-order variants collapse to one key."""
    if not name or name.strip().lower() == "unknown":
        return None
    s = normalize(re.sub(r"\([^)]*\)", "", name))
    tokens = sorted(t for t in s.split() if t not in {"studio", "recording", "dub", "films"})
    return " ".join(tokens) or s or None


def runtime_minutes(text: str | None) -> int | None:
    """'1h 31m' -> 91, '2h' -> 120, '88 min' -> 88."""
    if not text:
        return None
    m = re.search(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?", text.replace("min", "m"))
    if not m or not (m.group(1) or m.group(2)):
        return None
    return int(m.group(1) or 0) * 60 + int(m.group(2) or 0)


def confirm(conn: sqlite3.Connection, ref_id: int, title_id: int) -> None:
    with conn:
        conn.execute(
            "UPDATE ref_titles SET title_id = ?, match = 'user', candidates = NULL WHERE id = ?",
            (title_id, ref_id),
        )


# ---- how a film stands with us --------------------------------------------------

def dub_key(label: str | None) -> str | None:
    if not label or label.strip().lower() == "unknown":
        return None
    return studio_key(label.removesuffix(" Dub"))


_DUB_NUMBER = re.compile(r"\((\d+)(?:st|nd|rd|th) dub\)", re.IGNORECASE)


def other_numbered_dub(a: str | None, b: str | None) -> bool:
    """Whether two labels name different dubs by one studio: '(1st dub)' and '(2nd dub)'.
    dub_key() drops what is in brackets, so it takes them for the same."""
    na, nb = (_DUB_NUMBER.search(x or "") for x in (a, b))
    return bool(na and nb and na[1] != nb[1])


def standing(conn: sqlite3.Connection, ref: sqlite3.Row) -> dict:
    """The film's state, and each reference dub's: in the library, queued, or neither."""
    dubs = conn.execute(
        "SELECT * FROM ref_dubs WHERE ref_title_id = ? ORDER BY position", (ref["id"],)
    ).fetchall()
    out = {"state": "unmatched", "dubs": [], "copies": [], "posts": []}
    if ref["title_id"] is None:
        out["dubs"] = [{"d": d, "state": None} for d in dubs]
        return out
    copies = conn.execute(
        "SELECT * FROM copies WHERE title_id = ? ORDER BY id", (ref["title_id"],)
    ).fetchall()
    posts = conn.execute(
        "SELECT * FROM site_items WHERE title_id = ? ORDER BY id", (ref["title_id"],)
    ).fetchall()
    have = {dub_key(c["dub_label"]) for c in copies if Path(c["path"]).exists()}
    queued = {dub_key(p["dub_label"]) for p in posts if p["status"] == "queued"}
    for d in dubs:
        k = dub_key(d["studio"])
        state = "have" if k and k in have else "queued" if k and k in queued else None
        out["dubs"].append({"d": d, "state": state})
    statuses = {p["status"] for p in posts}
    if any(Path(c["path"]).exists() for c in copies):
        out["state"] = "have"
    elif "queued" in statuses or "downloaded" in statuses:
        out["state"] = "queued"
    elif "missing" in statuses:
        out["state"] = "missing"
    elif "new" in statuses:
        out["state"] = "available"
    else:
        out["state"] = "none"
    out["copies"], out["posts"] = copies, posts
    return out


def film_refs(conn: sqlite3.Connection, ref: sqlite3.Row) -> list[sqlite3.Row]:
    """Every reference source's entry for this film, or just this one."""
    if ref["title_id"] is None:
        return [ref]
    return conn.execute(
        "SELECT * FROM ref_titles WHERE title_id = ? ORDER BY id",
        (ref["title_id"],),
    ).fetchall()


def film_standing(conn: sqlite3.Connection, refs: list[sqlite3.Row]) -> dict:
    """standing() merged across multiple reference sources: one list of dubs, keeping the
    fuller cast when multiple sources describe the same studio dub."""
    out = standing(conn, refs[0])
    merged: dict[object, dict] = {}
    order: list[object] = []
    for r in refs:
        st = out if r is refs[0] else standing(conn, r)
        for x in st["dubs"]:
            d = x["d"]
            k = dub_key(d["studio"]) or ("dub", d["id"])
            n = conn.execute(
                "SELECT count(*) FROM ref_credits WHERE dub_id = ? AND kind = 'cast'", (d["id"],)
            ).fetchone()[0]
            entry = {**x, "sources": [r["source"]], "urls": [d["url"] or r["url"]], "n": n}
            if k not in merged:
                merged[k] = entry
                order.append(k)
            else:
                m = merged[k]
                m["sources"].append(r["source"])
                m["urls"].append(d["url"] or r["url"])
                if n > m["n"]:
                    merged[k] = {**entry, "sources": m["sources"], "urls": m["urls"]}
    out["dubs"] = [merged[k] for k in order]
    out["refs"] = refs
    return out


def wanted_reason(conn: sqlite3.Connection, ref: sqlite3.Row, year_cutoff: int) -> str | None:
    if ref["title_id"] is None:
        return "not matched"
    return why_not_wanted(
        conn, ref["title_id"], year_cutoff=year_cutoff, source_animated=bool(ref["animated"])
    )


# ---- for Jellyfin -----------------------------------------------------------------


@dataclass
class Extras:
    """What the reference catalog adds to one copy's .nfo: its dub's voices and poster."""

    actors: list[tuple[str, str | None, str | None]]  # name, role, photo path
    poster: str | None  # path under the archive root
    studio_inferred: bool = False


def _one_per_person(actors: list[tuple[str, str | None, str | None]]):
    """One entry per voice, their roles joined: 'Role A / Role B'."""
    by: dict[str, list] = {}
    for name, role, photo in actors:
        clean = re.sub(r"[\u200b-\u200d\ufeff]", "", name).strip()
        key = person_key(clean) or clean.casefold()
        e = by.setdefault(key, [clean, [], photo])
        if clean != e[0] and not clean.isascii() and e[0].isascii():
            e[0] = clean
        if role and role not in e[1]:
            e[1].append(role)
        e[2] = e[2] or photo
    return [(n, " / ".join(r) or None, ph) for n, r, ph in by.values()]


SAME_DUB_SHARE = 0.5  # of the smaller cast's voices, for two listings to be one dub


def _voices(conn: sqlite3.Connection, dub_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM ref_credits WHERE dub_id = ? AND kind = 'cast'", (dub_id,)
    )
    return {re.sub(r"[\u200b-\u200d\ufeff]", "", r[0]).strip().casefold() for r in rows}


def _studio_by_voices(conn: sqlite3.Connection, dubs: list) -> dict[int, str | None]:
    """Each dub's studio key. A dub that names no studio takes the studio of a named dub
    of the same film with mostly the same voices."""
    key = {d["id"]: dub_key(d["studio"]) for d in dubs}
    named = [(key[d["id"]], _voices(conn, d["id"])) for d in dubs if key[d["id"]]]
    for d in dubs:
        if key[d["id"]]:
            continue
        mine = _voices(conn, d["id"])
        best = 0.0
        for k, theirs in named:
            share = len(mine & theirs) / (min(len(mine), len(theirs)) or 1)
            if share >= SAME_DUB_SHARE and share > best:
                key[d["id"]], best = k, share
    return key


def extras_for(conn: sqlite3.Connection, title_id: int, dub_label: str | None) -> Extras | None:
    refs = conn.execute(
        "SELECT * FROM ref_titles WHERE title_id = ? ORDER BY id", (title_id,)
    ).fetchall()
    if not refs:
        return None
    poster = next((r["poster"] for r in refs if r["poster"]), None)
    want = dub_key(dub_label)
    dubs = [
        d
        for r in refs
        for d in conn.execute(
            """SELECT * FROM ref_dubs d WHERE ref_title_id = ? AND EXISTS (
                   SELECT 1 FROM ref_credits c WHERE c.dub_id = d.id AND c.kind = 'cast')
               ORDER BY position""",
            (r["id"],),
        )
        if not other_numbered_dub(d["studio"], dub_label)
    ]
    key = _studio_by_voices(conn, dubs)
    assumed = want is None
    if want is not None:
        mine = [d for d in dubs if key[d["id"]] == want]
    else:
        keys = set(key.values())
        mine = dubs if len(dubs) == 1 or (len(keys) == 1 and None not in keys) else []
    best: tuple[tuple[int, int], list, bool] | None = None
    for d in mine:
        actors = [
            (c["name"], c["role"], p_photo)
            for c, p_photo in [
                (r, r["photo"])
                for r in conn.execute(
                    """SELECT c.name, c.role, p.photo FROM ref_credits c
                       LEFT JOIN ref_people p ON p.id = c.person_id
                       WHERE c.dub_id = ? AND c.kind = 'cast' ORDER BY c.position""",
                    (d["id"],),
                )
            ]
        ]
        actors = _one_per_person(actors)
        score = (sum(1 for a in actors if a[2]), len(actors))
        if actors and (best is None or score > best[0]):
            best = (score, actors, assumed or not d["studio"] or d["studio_source"] == "cast")
    return Extras(
        actors=best[1] if best else [], poster=poster, studio_inferred=bool(best and best[2])
    )
