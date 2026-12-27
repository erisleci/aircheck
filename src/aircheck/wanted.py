"""The wanted rule (docs/DESIGN.md, "Wanted rule").

Every dub studio's version of a film is worth keeping: a dub may survive only on one
site. So a film is owned per dub label. A source that doesn't name its dub can't be
told apart from what we have, so any Albanian copy owns it.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from rapidfuzz import fuzz

from .ingest import safe_name


def label_key(label: str | None) -> str | None:
    """Comparable form of a dub label; None when the dub is unknown."""
    if not label or not label.strip():
        return None
    key = safe_name(label).casefold()
    return None if key == "unknown" else key


def _compact(label: str) -> str:
    return re.sub(r"[\W_]+", "", label.casefold())


def same_dub(a: str | None, b: str | None) -> bool:
    """Whether two named dub labels are the same dub, allowing for how sites spell
    them: 'N.G.S Recording' is 'NGS Recording', 'Jess Discocgraphic' (a typo) is
    'Jess Discographic', and a bare 'ALBATR@DE' may be 'ALBATR@DE (Studio 2)'.
    Two qualified labels ('(Studio 1)', '(Studio 2)') stay apart."""
    if label_key(a) is None or label_key(b) is None:
        return False
    ca, cb = _compact(a), _compact(b)
    if ca == cb:
        return True
    base_a, base_b = (re.sub(r"\s*\(.*?\)\s*", " ", x).strip() for x in (a, b))
    qualified_a, qualified_b = base_a != a.strip(), base_b != b.strip()
    if qualified_a != qualified_b and _compact(base_a) == _compact(base_b):
        return True
    if qualified_a or qualified_b:
        return False
    return len(ca) >= 8 and fuzz.ratio(ca, cb) >= 90


def owned(conn: sqlite3.Connection, title_id: int, dub_label: str | None = None) -> bool:
    """A healthy Albanian copy that is really on disk (of this dub, when one is named)."""
    rows = conn.execute(
        """SELECT path, dub_label FROM copies WHERE title_id = ? AND health = 'ok'
           AND (audio_lang IS NULL OR audio_lang = 'sq')""",
        (title_id,),
    ).fetchall()
    want = label_key(dub_label)
    return any(
        Path(r["path"]).exists() and (want is None or same_dub(r["dub_label"], dub_label))
        for r in rows
    )


def why_not_wanted(
    conn: sqlite3.Connection,
    title_id: int,
    *,
    year_cutoff: int,
    source_animated: bool = False,
    dub_label: str | None = None,
) -> str | None:
    """None when the film (in this dub, if named) is wanted, else the reason it isn't."""
    t = conn.execute("SELECT * FROM titles WHERE id = ?", (title_id,)).fetchone()
    if t is None:
        return "unknown title"
    if t["kind"] != "movie":
        return "not a film"
    by_hand = conn.execute(
        "SELECT 1 FROM want_anyway WHERE title_id = ?", (title_id,)
    ).fetchone()
    if not by_hand:
        if not (t["animated"] or source_animated):
            return "not animated"
        if t["year"] is None:
            return "no year"
        if t["year"] >= year_cutoff:
            return f"from {t['year']}"
    other_dub = conn.execute(
        "SELECT 1 FROM want_other_dub WHERE title_id = ?", (title_id,)
    ).fetchone()
    if owned(conn, title_id, dub_label) and not other_dub:
        return "this dub is already owned" if label_key(dub_label) else "already owned"
    return None
