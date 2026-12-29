"""Turns a title from a site, a YouTube video or the EPG into a `titles` row.

Steps, in order, stopping at the first confident hit (docs/DESIGN.md, "Matcher"):

1. aliases lookup on the normalized title
2. TMDB search with original_title (+ year)
3. TMDB search with the Albanian title, then the English title
4. fuzzy match against every candidate's titles in every language

Confident = exactly one candidate matches on title AND its year is within one
year of the source's. Everything else is returned as a review item with the
top candidates. Confirming a match (automatically or by the user) records
aliases, so the same title hits step 1 next time.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field, replace
from typing import Literal

from rapidfuzz import fuzz

from .normalize import normalize
from .tmdb import Tmdb, TmdbMovie

log = logging.getLogger(__name__)

FUZZY_THRESHOLD = 90
YEAR_TOLERANCE = 1
MAX_CANDIDATES = 8
MAX_DETAILS = 5

Method = Literal["alias", "tmdb_original", "tmdb_sq", "tmdb_en", "fuzzy", "user", "tiebreak"]


@dataclass
class Query:
    """What a source knows about a film. Any title may be missing."""

    title_sq: str | None = None
    title_en: str | None = None
    original_title: str | None = None
    year: int | None = None
    animated: bool | None = None  # only for sources that have seen the picture
    source: str = "unknown"  # alias provenance: epg:xmltv, manual, plugin:..., ...

    def titles(self) -> list[str]:
        return [t for t in (self.original_title, self.title_sq, self.title_en) if t]

    def normalized(self) -> list[str]:
        seen: list[str] = []
        for t in self.titles():
            n = normalize(t)
            if n and n not in seen:
                seen.append(n)
        return seen


@dataclass
class Candidate:
    tmdb_id: int
    title: str
    year: int | None
    score: float  # 0-100, best title similarity
    poster_url: str | None = None
    animated: bool = False


@dataclass
class MatchResult:
    status: Literal["matched", "review", "none"]
    title_id: int | None = None
    method: Method | None = None
    confidence: float = 0.0
    candidates: list[Candidate] = field(default_factory=list)
    incomplete: bool = False  # TMDB didn't answer every question: ask again later


def _year_ok(query_year: int | None, cand_year: int | None) -> bool:
    return (
        query_year is not None
        and cand_year is not None
        and abs(query_year - cand_year) <= YEAR_TOLERANCE
    )


def _could_be(q: Query, m: TmdbMovie) -> bool:
    """False for a live-action film when the source saw a cartoon. TMDB lists some obscure
    cartoons without any genre; those stay in."""
    return not q.animated or m.animated or not m.genre_ids


def _narrow(q: Query, hits: list[TmdbMovie]) -> list[TmdbMovie]:
    """Pick between films of the same name from about the same year, when the source saw
    the picture: "King Solomon's Mines" is a 1985 live-action film and a 1986 cartoon."""
    if q.animated is None or len(hits) < 2:
        return hits
    hits = [m for m in hits if m.animated == q.animated] or hits
    return [m for m in hits if m.year == q.year] or hits


def _best_score(query_norms: list[str], cand_titles: list[str]) -> float:
    best = 0.0
    for ct in cand_titles:
        cn = normalize(ct)
        if not cn:
            continue
        for qn in query_norms:
            if qn == cn:
                return 100.0
            best = max(best, fuzz.token_sort_ratio(qn, cn))
    return best


def search(
    tmdb: Tmdb, text: str, lang: str, year: int | None = None, errors: list[str] | None = None
) -> list[TmdbMovie]:
    """TMDB search, the source's year first. TMDB's ranking buries some titles without
    it ("wall-e" doesn't find WALL·E in the top 20; with 2008 it is second). The search
    without the year follows, since sites sometimes list the year off by one. A search
    that failed is added to `errors`: no answer isn't the same as no such film."""
    out: dict[int, TmdbMovie] = {}
    for y in ([year] if year else []) + [None]:
        try:
            for m in tmdb.search_movie(text, language=lang, year=y):
                out.setdefault(m.tmdb_id, m)
        except Exception as e:  # noqa: BLE001
            log.warning("tmdb search %r (year %s) failed: %s", text, y, e)
            if errors is not None:
                errors.append(str(e))
    return list(out.values())


class Matcher:
    def __init__(self, conn: sqlite3.Connection, tmdb: Tmdb | None):
        self.conn = conn
        self.tmdb = tmdb

    # ---- public -----------------------------------------------------------

    def match(self, q: Query) -> MatchResult:
        norms = q.normalized()
        if not norms:
            return MatchResult(status="none")

        # 1. aliases
        title_id = self._alias_lookup(norms, q.year, q.animated)
        if title_id is not None:
            self._add_aliases(title_id, q)
            return MatchResult(status="matched", title_id=title_id, method="alias", confidence=1.0)

        if self.tmdb is None:
            return MatchResult(status="review")

        pool: dict[int, TmdbMovie] = {}
        errors: list[str] = []

        # 2 and 3. TMDB searches, exact normalized title match required.
        searches: list[tuple[Method, str | None, str]] = [
            ("tmdb_original", q.original_title, "en-US"),
            ("tmdb_sq", q.title_sq, "sq-AL"),
            ("tmdb_en", q.title_en, "en-US"),
        ]
        for method, text, lang in searches:
            if not text:
                continue
            results = self._search(text, lang, q.year, errors)
            for m in results:
                pool.setdefault(m.tmdb_id, m)
            hits = [
                m
                for m in results
                if _best_score(norms, [m.title, m.original_title]) == 100.0
                and _year_ok(q.year, m.year)
                and _could_be(q, m)
            ]
            hits = _narrow(q, hits)
            if len(hits) == 1:
                return self._accept(hits[0].tmdb_id, q, method, 1.0, pool)

        # 4. Fuzzy over every candidate's titles in every language.
        ranked = sorted(
            (m for m in pool.values() if _could_be(q, m)),
            key=lambda m: (q.animated is not None and m.animated == q.animated, m.popularity),
            reverse=True,
        )[:MAX_CANDIDATES]
        detailed: list[tuple[TmdbMovie, float]] = []
        for i, m in enumerate(ranked):
            if i < MAX_DETAILS:
                try:
                    m = self.tmdb.movie_details(m.tmdb_id)
                    pool[m.tmdb_id] = m
                except Exception as e:  # noqa: BLE001
                    log.warning("tmdb details %s failed: %s", m.tmdb_id, e)
                    errors.append(str(e))
            detailed.append((m, _best_score(norms, m.all_titles)))

        hits = [(m, s) for m, s in detailed if s >= FUZZY_THRESHOLD and _year_ok(q.year, m.year)]
        narrowed = _narrow(q, [m for m, _ in hits])
        hits = [(m, s) for m, s in hits if m in narrowed]
        if len(hits) == 1:
            m, s = hits[0]
            return self._accept(m.tmdb_id, q, "fuzzy", s / 100, pool)

        candidates = sorted(
            (
                Candidate(
                    tmdb_id=m.tmdb_id,
                    title=m.title,
                    year=m.year,
                    score=round(s, 1),
                    poster_url=m.poster_url,
                    animated=m.animated,
                )
                for m, s in detailed
            ),
            key=lambda c: (_year_ok(q.year, c.year), c.score),
            reverse=True,
        )
        return MatchResult(
            status="review" if candidates else "none",
            candidates=candidates,
            incomplete=bool(errors),
        )

    def from_tmdb(self, tmdb_id: int, q: Query | None = None) -> int:
        """The source already knows the TMDB ID (e.g. a sidecar): no search needed."""
        title_id = self._upsert_tmdb(tmdb_id, None)
        if q is not None:
            self._add_aliases(title_id, q)
        return title_id

    def confirm(self, q: Query, *, tmdb_id: int | None = None, title_id: int | None = None) -> int:
        """A user picked the right film for a review item. Returns the title id."""
        if (tmdb_id is None) == (title_id is None):
            raise ValueError("pass exactly one of tmdb_id, title_id")
        if tmdb_id is not None:
            title_id = self._upsert_tmdb(tmdb_id, None)
        assert title_id is not None
        self._add_aliases(title_id, replace(q, source="user"))
        return title_id

    def create_local(self, q: Query, poster_url: str | None = None) -> int:
        """A film that isn't on TMDB. Its metadata comes from the source."""
        base = q.normalized()[0].replace(" ", "-")
        local_id = f"{base}-{q.year}" if q.year else base
        with self.conn:
            row = self.conn.execute(
                "SELECT id FROM titles WHERE local_id = ?", (local_id,)
            ).fetchone()
            if row:
                title_id = row["id"]
            else:
                title_id = self.conn.execute(
                    """INSERT INTO titles (kind, local_id, title_sq, title_en, original_title,
                                           year, animated, poster_url)
                       VALUES ('movie', ?, ?, ?, ?, ?, 1, ?)""",
                    (local_id, q.title_sq, q.title_en, q.original_title, q.year, poster_url),
                ).lastrowid
        self._add_aliases(title_id, replace(q, source="user"))
        return title_id

    # ---- internals --------------------------------------------------------

    def _search(
        self, text: str, lang: str, year: int | None = None, errors: list[str] | None = None
    ) -> list[TmdbMovie]:
        assert self.tmdb is not None
        # Search with the cleaned title: site noise and years confuse TMDB.
        cleaned = normalize(text) or text
        found = search(self.tmdb, cleaned, lang, year, errors)
        if "&" in text:
            # normalize() spells "&" as "and", and TMDB's search doesn't take one for the
            # other: "barbie and her sisters" finds nothing, "Barbie & Her Sisters" does.
            raw = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", text).strip()
            seen = {m.tmdb_id for m in found}
            more = search(self.tmdb, raw, lang, year, errors)
            found += [m for m in more if m.tmdb_id not in seen]
        return found

    def _alias_lookup(
        self, norms: list[str], year: int | None, animated: bool | None = None
    ) -> int | None:
        placeholders = ",".join("?" * len(norms))
        rows = self.conn.execute(
            f"""SELECT DISTINCT t.id, t.year, t.animated
                FROM aliases a JOIN titles t ON t.id = a.title_id
                WHERE a.alias_norm IN ({placeholders}) AND t.kind = 'movie'""",
            norms,
        ).fetchall()
        if animated is not None:  # the other kind of the same name may be on TMDB
            rows = [r for r in rows if bool(r["animated"]) == animated]
        if len(rows) == 1:
            r = rows[0]
            # A year that clearly disagrees means a remake, not this film.
            if year is None or r["year"] is None or abs(year - r["year"]) <= YEAR_TOLERANCE:
                return r["id"]
            return None
        if year is not None:
            fits = [
                r for r in rows if r["year"] is not None and abs(year - r["year"]) <= YEAR_TOLERANCE
            ]
            if len(fits) == 1:
                return fits[0]["id"]
        return None

    def _accept(
        self, tmdb_id: int, q: Query, method: Method, confidence: float, pool: dict[int, TmdbMovie]
    ) -> MatchResult:
        title_id = self._upsert_tmdb(tmdb_id, pool.get(tmdb_id))
        self._add_aliases(title_id, q)
        return MatchResult(
            status="matched", title_id=title_id, method=method, confidence=round(confidence, 3)
        )

    def _upsert_tmdb(self, tmdb_id: int, known: TmdbMovie | None) -> int:
        row = self.conn.execute(
            "SELECT id FROM titles WHERE kind = 'movie' AND tmdb_id = ?", (tmdb_id,)
        ).fetchone()
        if row:
            return row["id"]
        assert self.tmdb is not None
        m = known if known is not None and known.alt_titles else self.tmdb.movie_details(tmdb_id)
        with self.conn:
            title_id = self.conn.execute(
                """INSERT INTO titles (kind, tmdb_id, title_en, title_sq, original_title, year,
                                       animated, poster_url)
                   VALUES ('movie', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    m.tmdb_id,
                    m.title,
                    m.title_sq,
                    m.original_title,
                    m.year,
                    int(m.animated),
                    m.poster_url,
                ),
            ).lastrowid
            # TMDB's own titles are aliases too, so other sources hit step 1.
            for t in {m.title, m.original_title, m.title_sq}:
                if n := normalize(t):
                    self._insert_alias(title_id, n, "tmdb")
        return title_id

    def _add_aliases(self, title_id: int, q: Query) -> None:
        with self.conn:
            for n in q.normalized():
                self._insert_alias(title_id, n, q.source)

    def _insert_alias(self, title_id: int, norm: str, source: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO aliases (title_id, alias_norm, source) VALUES (?, ?, ?)",
            (title_id, norm, source),
        )
