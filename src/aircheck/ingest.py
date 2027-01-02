"""Ingest: one file in, one named, tagged, catalogued film out (docs/DESIGN.md, "Ingest").

Every source ends by handing a file to `Ingester.ingest()`. What the source knows
about the file travels in a sidecar, `<file>.aircheck.json` (see `Hints`). Files
dropped in the inbox by hand need no sidecar: the file name is parsed instead,
e.g. "Monsters vs Aliens (2009) [tmdbid-15512] - Jess.mkv".

Nothing is ever deleted because of a bad or missing match. The source file is
removed only after the finished MKV is in place and catalogued.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Literal

from . import media, storage
from .config import Settings
from .langcheck import LangResult, LanguageDetector
from .matcher import Matcher, Query
from .nfo import write_movie_nfo

log = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".aircheck.json"
SOURCE_KINDS = ("site", "youtube", "iptv", "manual")
REPEAT_SHARE = 0.3  # a stored recording covering this much of a new one names its episodes
# ISO 639-1 (Whisper) -> ISO 639-2/B (Matroska). Only what we expect to meet.
ISO639_2 = {
    "sq": "alb",
    "en": "eng",
    "it": "ita",
    "de": "ger",
    "fr": "fre",
    "es": "spa",
    "tr": "tur",
    "sr": "srp",
    "hr": "hrv",
    "bs": "bos",
    "mk": "mac",
    "el": "gre",
    "ru": "rus",
    "pt": "por",
    "ar": "ara",
    "ja": "jpn",
}

Status = Literal["filed", "upgraded", "unsorted", "other_language", "duplicate"]


class IngestError(RuntimeError):
    pass


class LabelTaken(IngestError):
    """Another copy of the film already has this dub label."""


@dataclass
class Hints:
    title_sq: str | None = None
    title_en: str | None = None
    original_title: str | None = None
    year: int | None = None
    tmdb_id: int | None = None
    dub_label: str | None = None
    source_kind: str = "manual"
    source_ref: str | None = None
    expected_duration_s: float | None = None
    # The audio language. Sources are Albanian dubs, so empty means "sq".
    audio_lang: str | None = None
    # Run the Whisper language check. Off unless asked for explicitly.
    check_language: bool = False
    # IPTV recordings start untrimmed; set True for a file you already cut.
    trimmed: bool = False
    # A downloaded TV recording: it has the channel's promos at its ends, so it waits
    # on the Trim page like one the app recorded.
    needs_trim: bool = False
    # IPTV recordings: what the recording lost in the middle of the programme.
    recording_gaps: list[str] = field(default_factory=list)
    # An episode of a followed show (docs/DESIGN.md, "Series"): the show's TMDB TV id,
    # and the season and episode numbers when the guide gave them (season 0: not given).
    show_tmdb_id: int | None = None
    season: int | None = None
    episodes: list[int] = field(default_factory=list)
    # Where the guide's slot is in the file (seconds), for the audio fingerprint.
    slot_start_s: float | None = None
    slot_duration_s: float | None = None

    @classmethod
    def from_dict(cls, d: dict) -> Hints:
        known = {f.name for f in fields(cls)}
        h = cls(**{k: v for k, v in d.items() if k in known})
        if h.source_kind not in SOURCE_KINDS:
            raise IngestError(f"unknown source_kind {h.source_kind!r}")
        return h

    def needs_language_check(self) -> bool:
        return bool(self.check_language)

    def query(self) -> Query:
        return Query(
            title_sq=self.title_sq,
            title_en=self.title_en,
            original_title=self.original_title,
            year=self.year,
            source=f"{self.source_kind}:{self.source_ref}" if self.source_ref else self.source_kind,
        )


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name + SIDECAR_SUFFIX)


_NAME_RE = re.compile(
    r"^(?P<name>.+?)\s*\((?P<year>(?:19|20)\d{2})\)"
    r"(?:\s*\[tmdbid-(?P<tmdb>\d+)\])?"
    r"(?:\s*-\s*(?P<label>[^\[\]]+?))?\s*$"
)
_TMDB_RE = re.compile(r"\[tmdbid-(\d+)\]")


def hints_from_filename(path: Path) -> Hints:
    stem = path.stem
    m = _NAME_RE.match(stem)
    if m:
        label = (m.group("label") or "").strip()
        return Hints(
            title_en=m.group("name").strip(),
            year=int(m.group("year")),
            tmdb_id=int(m.group("tmdb")) if m.group("tmdb") else None,
            dub_label=label if label and label.lower() != "unknown" else None,
        )
    t = _TMDB_RE.search(stem)
    name = _TMDB_RE.sub("", stem).replace(".", " ").replace("_", " ").strip(" -")
    return Hints(title_en=name or None, tmdb_id=int(t.group(1)) if t else None)


def load_hints(path: Path) -> Hints:
    sc = sidecar_path(path)
    if sc.exists():
        return Hints.from_dict(json.loads(sc.read_text(encoding="utf-8")))
    return hints_from_filename(path)


_UNSAFE = re.compile(r'[*?"<>|\x00-\x1f]')


def _clean(s: str) -> str:
    # "Ice Age: Continental Drift" -> "Ice Age - Continental Drift",
    # "Bugs Bunny/Road Runner" -> "Bugs Bunny-Road Runner"; the rest is dropped.
    s = re.sub(r"\s*:\s*", " - ", s)
    s = re.sub(r"\s*[\\/]\s*", "-", s)
    s = _UNSAFE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" -")
    return s[:150].rstrip(" -")


def safe_name(s: str) -> str:
    """A file or folder name that ends here (so no trailing dot)."""
    return _clean(s).rstrip(". ") or "untitled"


def folder_name(t: sqlite3.Row) -> str:
    # The title is followed by the year, so "Titan A.E." and "Monsters, Inc." keep their dot.
    name = _clean(t["title_en"] or t["original_title"] or t["title_sq"] or "untitled") or "untitled"
    year = f" ({t['year']})" if t["year"] else ""
    tag = f" [tmdbid-{t['tmdb_id']}]" if t["tmdb_id"] else ""
    return f"{name}{year}{tag}"


@dataclass
class IngestResult:
    status: Status
    path: Path | None
    copy_id: int | None = None
    title_id: int | None = None
    health: str | None = None
    audio_lang: str | None = None
    notes: list[str] = field(default_factory=list)


class Ingester:
    def __init__(
        self,
        settings: Settings,
        conn: sqlite3.Connection,
        matcher: Matcher,
        detector: LanguageDetector | None,
        refresh: Callable[[], object] | None = None,
        *,
        health_gap_s: float = 120.0,
    ):
        self.s = settings
        self.conn = conn
        self.matcher = matcher
        self.detector = detector
        self.refresh = refresh
        self.health_gap_s = health_gap_s

    # ---- the pipeline -----------------------------------------------------

    def ingest(self, src: Path, hints: Hints | None = None) -> IngestResult:
        storage.require_media(self.s)
        if not src.is_file():
            raise IngestError(f"{src} does not exist")
        hints = hints or load_hints(src)
        notes: list[str] = []

        # 1-2. probe and health
        p = media.probe(src)
        health = media.health_check(src, p, hints.expected_duration_s, gap_s=self.health_gap_s)
        status_health = health.status
        notes += health.reasons
        if hints.recording_gaps:
            notes += hints.recording_gaps
            if status_health == "ok":
                status_health = "suspect"

        # 3. language
        lang: LangResult | None = None
        audio_lang = hints.audio_lang or "sq"
        if hints.needs_language_check() and p.audio:
            if self.detector is None:
                notes.append("language not checked (no detector)")
            else:
                lang = self.detector(src)
                audio_lang = lang.lang
                if lang.verdict == "other":
                    src.unlink(missing_ok=True)
                    sidecar_path(src).unlink(missing_ok=True)
                    log.info("deleted %s: detected %s (%s)", src.name, lang.lang, lang.scores)
                    return IngestResult(
                        "other_language",
                        None,
                        None,
                        None,
                        status_health,
                        audio_lang,
                        notes + [f"deleted: audio is {lang.lang}"],
                    )
                if lang.verdict == "unsure":
                    notes.append("language unsure")
                    if status_health == "ok":
                        status_health = "suspect"

        if hints.show_tmdb_id:
            return self._ingest_episode(src, hints, p, status_health, notes, audio_lang)

        # match
        title_id, candidates = self._match(hints)
        label = safe_name(hints.dub_label) if hints.dub_label else "unknown"

        # destination
        trash_old: sqlite3.Row | None = None
        title_row = None
        if title_id is None:
            status: Status = "unsorted"
            dest = self._unique(self.s.media_root / "unsorted", self._loose_name(hints, src))
        else:
            title_row = self.conn.execute(
                "SELECT * FROM titles WHERE id = ?", (title_id,)
            ).fetchone()
            folder = folder_name(title_row)
            dest = self.s.media_root / "movies" / folder / f"{folder} - {label}.mkv"
            status = "filed"
            old = self.conn.execute(
                "SELECT * FROM copies WHERE title_id = ? AND dub_label = ? ORDER BY id",
                (title_id, label),
            ).fetchone()
            if old is not None and not Path(old["path"]).exists():
                # The file was moved or deleted by hand: the row is stale.
                with self.conn:
                    self.conn.execute("DELETE FROM copies WHERE id = ?", (old["id"],))
                log.info("dropped stale copy %s (%s missing)", old["id"], old["path"])
                old = None
            if old is not None:
                if _better(status_health, p.height, old):
                    trash_old, status = old, "upgraded"
                else:
                    moved = self._to_trash(src)
                    sidecar_path(src).unlink(missing_ok=True)
                    log.info("duplicate of copy %s, moved to %s", old["id"], moved)
                    return IngestResult(
                        "duplicate",
                        moved,
                        None,
                        title_id,
                        status_health,
                        audio_lang,
                        notes + [f"duplicate of copy {old['id']}"],
                    )

        # 4. remux
        display = self._display_title(title_row, hints)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = _remux(src, dest, p, display, audio_lang)
        _check_remux(tmp, p)
        # Only once the new file exists: the old copy and the new one share a path.
        if trash_old is not None:
            self._trash_copy(trash_old)
        self._make_way(dest, src)
        tmp.replace(dest)

        # 5. nfo
        if title_row is not None:
            if hints.title_sq and not title_row["title_sq"]:
                with self.conn:
                    self.conn.execute(
                        "UPDATE titles SET title_sq = ?, updated_at = unixepoch() WHERE id = ?",
                        (hints.title_sq, title_id),
                    )
            self._write_nfo(dest, title_row, label, display, bool(hints.title_sq))

        # catalog
        review = None
        if status == "unsorted":
            review = json.dumps(
                {"hints": asdict(hints), "candidates": [asdict(c) for c in candidates]},
                ensure_ascii=False,
            )
        with self.conn:
            copy_id = self.conn.execute(
                """INSERT INTO copies (title_id, dub_label, audio_lang, path, width, height,
                       duration_s, size_bytes, source_kind, source_ref, health, needs_trim,
                       review, health_notes, lang_check)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    title_id if status in ("filed", "upgraded") else None,
                    label,
                    audio_lang,
                    str(dest),
                    p.width,
                    p.height,
                    p.duration_s,
                    dest.stat().st_size,
                    hints.source_kind,
                    hints.source_ref,
                    status_health,
                    int(hints.needs_trim or (hints.source_kind == "iptv" and not hints.trimmed)),
                    review,
                    json.dumps(notes, ensure_ascii=False) if notes else None,
                    json.dumps(lang.to_json()) if lang else None,
                ),
            ).lastrowid

        # done: the source is no longer needed
        src.unlink()
        sidecar_path(src).unlink(missing_ok=True)
        if self.refresh:
            self.refresh()
        log.info("ingested %s -> %s (%s, %s)", src.name, dest, status, status_health)
        return IngestResult(status, dest, copy_id, title_id, status_health, audio_lang, notes)

    # ---- changes from the web UI -------------------------------------------

    def refile(self, copy_id: int, *, tmdb_id: int | None = None, title_id: int | None = None):
        """File an existing copy (unsorted, or filed under the wrong film) under another
        title. The file goes through ingest again; the old row goes once that succeeds."""
        c = self.conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            raise IngestError(f"no copy {copy_id}")
        src = Path(c["path"])
        if not src.is_file():
            raise IngestError(f"{src} does not exist")
        if show_of_copy(self.conn, c) is not None:
            raise IngestError("an episode recording: name it on the Episodes page")
        if tmdb_id is None and title_id is not None:
            t = self.conn.execute("SELECT tmdb_id FROM titles WHERE id = ?", (title_id,)).fetchone()
            tmdb_id = t["tmdb_id"] if t else None
        if tmdb_id is None:
            raise IngestError("refile needs a TMDB film")
        if c["title_id"] is not None:
            cur = self.conn.execute(
                "SELECT tmdb_id FROM titles WHERE id = ?", (c["title_id"],)
            ).fetchone()
            if cur and cur["tmdb_id"] == int(tmdb_id):
                return IngestResult("filed", src, copy_id, c["title_id"], c["health"])
        known = (json.loads(c["review"]) if c["review"] else {}).get("hints", {})
        hints = Hints.from_dict(known) if known else Hints()
        hints.tmdb_id = int(tmdb_id)
        hints.check_language = False  # a person has decided
        hints.audio_lang = c["audio_lang"] or hints.audio_lang
        hints.dub_label = None if c["dub_label"] == "unknown" else c["dub_label"]
        hints.source_kind = c["source_kind"]
        hints.source_ref = c["source_ref"] or hints.source_ref
        hints.trimmed = not c["needs_trim"]
        hints.needs_trim = bool(c["needs_trim"])
        result = self.ingest(src, hints)
        old_nfo = src.with_suffix(".nfo")
        with self.conn:
            self.conn.execute("DELETE FROM copies WHERE id = ?", (copy_id,))
        if old_nfo.exists() and result.status != "duplicate":
            old_nfo.unlink()
        _remove_empty_film_folder(self.s, src.parent)
        return result

    def relabel(self, copy_id: int, label: str) -> Path:
        """Set a copy's dub label. The label is part of the file name, so it renames."""
        c = self.conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            raise IngestError(f"no copy {copy_id}")
        label = safe_name(label) if label and label.strip() else "unknown"
        if show_of_copy(self.conn, c) is not None:
            raise IngestError("episode recordings keep their label for now")
        src = Path(c["path"])
        dest = src
        t = None
        if c["title_id"] is not None:
            t = self.conn.execute("SELECT * FROM titles WHERE id = ?", (c["title_id"],)).fetchone()
            folder = folder_name(t)
            dest = src.with_name(f"{folder} - {label}.mkv")
            clash = self.conn.execute(
                "SELECT 1 FROM copies WHERE path = ? AND id <> ?", (str(dest), copy_id)
            ).fetchone()
            if clash or (dest != src and dest.exists()):
                raise LabelTaken(f"this film already has a copy labelled {label!r}")
            storage.require_media(self.s)
            if dest != src:
                src.rename(dest)
                src.with_suffix(".nfo").unlink(missing_ok=True)
            display = t["title_sq"] or t["title_en"] or t["original_title"] or "untitled"
            self._write_nfo(dest, t, label, display, False)
        with self.conn:
            self.conn.execute(
                "UPDATE copies SET dub_label = ?, path = ? WHERE id = ?",
                (label, str(dest), copy_id),
            )
            self.conn.execute(
                "UPDATE titles SET default_dub = ? WHERE id = ? AND default_dub = ?",
                (label, c["title_id"], c["dub_label"]),
            )
        if self.refresh and dest != src:
            self.refresh()
        return dest

    def rename_folders(self) -> int:
        """Move filed films whose folder no longer has the name folder_name() gives (the
        naming changed, or the title did). The files in it are renamed to match. Returns
        how many folders were moved."""
        storage.require_media(self.s)
        movies = self.s.media_root / "movies"
        rows = self.conn.execute(
            """SELECT c.id AS copy_id, c.path, t.* FROM copies c JOIN titles t ON t.id = c.title_id
               WHERE t.kind = 'movie' ORDER BY t.id, c.id"""
        ).fetchall()
        wanted: dict[Path, str] = {}  # old folder -> new folder name
        for r in rows:
            old = Path(r["path"]).parent
            if old.parent == movies and old.name != folder_name(r):
                wanted[old] = folder_name(r)
        moved = 0
        for old, name in wanted.items():
            if not old.is_dir():
                continue
            new = movies / name
            new.mkdir(exist_ok=True)
            for f in sorted(old.iterdir()):
                dest = new / (
                    name + f.name[len(old.name) :] if f.name.startswith(old.name) else f.name
                )
                if dest.exists():
                    log.warning("not moving %s: %s is already there", f, dest)
                    continue
                f.rename(dest)
                with self.conn:
                    self.conn.execute(
                        "UPDATE copies SET path = ? WHERE path = ?", (str(dest), str(f))
                    )
            if not any(old.iterdir()):
                old.rmdir()
            log.info("renamed %s -> %s", old.name, name)
            moved += 1
        if self.refresh and moved:
            self.refresh()
        return moved

    def rewrite_nfos(self, title_id: int | None = None) -> int:
        """Write filed copies' .nfo again (e.g. after importing reference data): every
        copy, or one film's."""
        storage.require_media(self.s)
        n = 0
        rows = self.conn.execute(
            """SELECT c.path, c.dub_label, t.* FROM copies c JOIN titles t ON t.id = c.title_id
               WHERE t.kind = 'movie' AND (? IS NULL OR t.id = ?) ORDER BY c.id""",
            (title_id, title_id),
        ).fetchall()
        for r in rows:
            path = Path(r["path"])
            if not path.exists():
                continue
            display = r["title_sq"] or r["title_en"] or r["original_title"] or "untitled"
            self._write_nfo(path, r, r["dub_label"], display, False)
            n += 1
        if self.refresh and n:
            self.refresh()
        return n

    def _write_nfo(self, dest: Path, t, label: str, display: str, sq_hint: bool) -> None:
        from . import reference  # reference -> wanted -> ingest: import here, not at the top

        extras = reference.extras_for(self.conn, t["id"], label)
        actors = []
        if extras:
            base = self.s.public_url.rstrip("/")
            actors = [
                (name, role, f"{base}/archive/file/{photo}" if photo else None)
                for name, role, photo in extras.actors
            ]
            if extras.poster:
                _place_poster(self.s.archive_root / extras.poster, dest.parent)
        write_movie_nfo(
            dest.with_suffix(".nfo"),
            title=display,
            original_title=t["original_title"],
            title_en=t["title_en"],
            year=t["year"],
            tmdb_id=t["tmdb_id"],
            poster_url=t["poster_url"],
            tags=["Aircheck"] + ([f"Dub: {label}"] if label != "unknown" else []),
            lock_title=bool(sq_hint or t["title_sq"]),
            actors=actors,
        )

    # ---- series -----------------------------------------------------------

    def _ingest_episode(
        self,
        src: Path,
        hints: Hints,
        p: media.Probe,
        health: str,
        notes: list[str],
        audio_lang: str,
    ) -> IngestResult:
        """File a recording of a followed show: under its episode when the guide named
        it (or its audio matches a known one), else in unsorted/shows to be identified
        on the Episodes page. A repeat of a recording we already have goes to trash."""
        from . import fingerprint, kinds, series

        tmdb = self.matcher.tmdb
        show_id = series.show_title(
            self.conn, tmdb, int(hints.show_tmdb_id), kinds.clean(hints.title_sq) or None
        )
        show = self.conn.execute("SELECT * FROM titles WHERE id = ?", (show_id,)).fetchone()
        has_list = self.conn.execute(
            "SELECT 1 FROM titles WHERE kind = 'episode' AND parent_id = ?", (show_id,)
        ).fetchone()
        if not has_list and tmdb is not None:
            try:
                series.sync_episodes(self.conn, tmdb, show_id)
            except Exception as e:  # noqa: BLE001
                notes.append(f"episode list not read: {e}")
        eps: list[sqlite3.Row] = []
        if hints.episodes:
            ref = series.EpisodeRef(hints.season or 0, list(hints.episodes))
            eps = series.find_episodes(self.conn, show_id, ref)
            if not eps:
                notes.append(f"the guide's S{ref.season}E{ref.episodes[0]} isn't on TMDB")

        fp: list[int] = []
        try:
            fp = fingerprint.compute(src, hints.slot_start_s or 0.0, hints.slot_duration_s)
        except Exception as e:  # noqa: BLE001
            notes.append("no audio fingerprint")
            log.warning("fingerprint of %s failed: %s", src.name, e)

        label = safe_name(hints.dub_label) if hints.dub_label else "unknown"
        if fp and not eps:
            verdict, known = self._repeat(show_id, fp)
            if verdict == "repeat":
                return self._drop_repeat(src, show_id, fp, known, hints, health, audio_lang, notes)
            if verdict == "known":
                eps = known
                notes.append("identified by its audio")

        trash_old = None
        if eps:
            dest = episode_path(self.s, show, eps, label)
            old = self.conn.execute(
                """SELECT c.* FROM copies c JOIN copy_episodes ce ON ce.copy_id = c.id
                   WHERE ce.title_id = ? AND c.dub_label = ? ORDER BY c.id""",
                (eps[0]["id"], label),
            ).fetchone()
            if old is not None and not Path(old["path"]).exists():
                with self.conn:
                    self.conn.execute("DELETE FROM copies WHERE id = ?", (old["id"],))
                old = None
            if old is not None:
                if _better(health, p.height, old):
                    trash_old = old
                else:
                    self.repeat_of = [old["id"]]
                    return self._drop_repeat(
                        src, show_id, fp, eps, hints, health, audio_lang,
                        notes + [f"duplicate of copy {old['id']}"],
                    )  # fmt: skip
            status: Status = "upgraded" if trash_old is not None else "filed"
        else:
            folder = self.s.media_root / "unsorted" / "shows" / folder_name(show)
            dest = self._unique(folder, _airing_name(self.s, hints, src) + ".mkv")
            status = "unsorted"

        display = (
            " / ".join(e["title_sq"] or e["title_en"] or f"Episodi {e['episode']}" for e in eps)
            or show["title_sq"]
            or show["title_en"]
            or "untitled"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = _remux(src, dest, p, display, audio_lang)
        _check_remux(tmp, p)
        if trash_old is not None:
            self._trash_copy(trash_old)
        self._make_way(dest, src)
        tmp.replace(dest)

        with self.conn:
            copy_id = self.conn.execute(
                """INSERT INTO copies (title_id, dub_label, audio_lang, path, width, height,
                       duration_s, size_bytes, source_kind, source_ref, health, needs_trim,
                       needs_episode, health_notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    eps[0]["id"] if eps else show_id, label, audio_lang, str(dest), p.width,
                    p.height, p.duration_s, dest.stat().st_size, hints.source_kind,
                    hints.source_ref, health,
                    int(hints.source_kind == "iptv" and not hints.trimmed), int(not eps),
                    json.dumps(notes, ensure_ascii=False) if notes else None,
                ),
            ).lastrowid  # fmt: skip
            self.conn.executemany(
                "INSERT INTO copy_episodes (copy_id, title_id) VALUES (?, ?)",
                [(copy_id, e["id"]) for e in eps],
            )
            if fp:
                self.conn.execute(
                    """INSERT INTO fingerprints (show_id, copy_id, episodes, fp, duration_s)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        show_id, copy_id, json.dumps([e["id"] for e in eps]) if eps else None,
                        fingerprint.to_blob(fp), len(fp) / fingerprint.ITEMS_PER_S,
                    ),
                )  # fmt: skip
        if eps:
            self._write_episode_nfos(dest, show, eps, label)
        src.unlink()
        sidecar_path(src).unlink(missing_ok=True)
        if self.refresh:
            self.refresh()
        log.info("ingested episode %s -> %s (%s, %s)", src.name, dest, status, health)
        return IngestResult(status, dest, copy_id, show_id, health, audio_lang, notes)

    def _repeat(self, show_id: int, fp: list[int]) -> tuple[str, list[sqlite3.Row]]:
        """'repeat' (with its episodes, if known) when the audio is mostly one we
        already have; 'known' when it matches a recording whose episodes are known but
        no longer owned; else 'new'. The copies it matched are left in
        self.repeat_of, for _drop_repeat to keep the repeat as their backup."""
        self.repeat_of = []
        from . import fingerprint, series

        stored = {
            r["id"]: r
            for r in self.conn.execute(
                "SELECT * FROM fingerprints WHERE show_id = ?", (show_id,)
            ).fetchall()
        }
        cover, per = fingerprint.compare(
            fp, {k: fingerprint.from_blob(r["fp"]) for k, r in stored.items()}
        )
        if cover < fingerprint.REPEAT_COVERAGE:
            return "new", []
        # Only recordings that hold a good part of this one say what it is: every
        # episode shares the theme song and the credits with it, and taking their
        # episodes too named a rerun of one episode after five.
        matched = [stored[o.other] for o in per if o.items >= REPEAT_SHARE * len(fp)]
        self.repeat_of = [r["copy_id"] for r in matched if r["copy_id"]]
        ids: list[int] = []
        for r in matched:
            ids += [i for i in json.loads(r["episodes"] or "[]") if i not in ids]
        eps = [
            e
            for i in ids
            if (e := self.conn.execute("SELECT * FROM titles WHERE id = ?", (i,)).fetchone())
        ]
        have = any(
            r["episodes"] == "[]"  # you said "already have it"
            or (
                r["copy_id"]
                and (
                    c := self.conn.execute(
                        "SELECT path FROM copies WHERE id = ?", (r["copy_id"],)
                    ).fetchone()
                )
                and Path(c["path"]).exists()
            )
            for r in matched
        )
        if have or (eps and all(series.owned(self.conn, e["id"]) for e in eps)):
            return "repeat", eps
        if eps:
            return "known", sorted(eps, key=lambda e: (e["season"], e["episode"]))
        return "new", []

    def _drop_repeat(
        self,
        src: Path,
        show_id: int,
        fp: list[int],
        eps: list[sqlite3.Row],
        hints: Hints,
        health: str,
        audio_lang: str,
        notes: list[str],
    ) -> IngestResult:
        from . import fingerprint

        moved = self._to_trash(src, "repeats")
        sidecar_path(src).unlink(missing_ok=True)
        what = (
            "repeat of " + ", ".join(f"S{e['season']:02d}E{e['episode']:02d}" for e in eps)
            if eps
            else "repeat of a recording we have"
        )
        with self.conn:
            if fp:
                self.conn.execute(
                    """INSERT INTO fingerprints (show_id, copy_id, episodes, fp, duration_s)
                       VALUES (?, NULL, ?, ?, ?)""",
                    (
                        show_id, json.dumps([e["id"] for e in eps]) if eps else "[]",
                        fingerprint.to_blob(fp), len(fp) / fingerprint.ITEMS_PER_S,
                    ),
                )  # fmt: skip
            self._note_recording(hints.source_ref, what)
        self._keep_as_backup(moved, getattr(self, "repeat_of", []))
        log.info("%s: %s, moved to %s", src.name, what, moved)
        return IngestResult("duplicate", moved, None, show_id, health, audio_lang, notes + [what])

    def _keep_as_backup(self, path: Path, copy_ids: list[int]) -> None:
        """List a dropped repeat as another airing of the copies it matched. A check
        (docs/DESIGN.md "Checks") swaps it in when one of them has a fault it doesn't;
        a copy still waiting to be trimmed is checked after its trim."""
        from . import jobs

        for cid in dict.fromkeys(copy_ids):
            c = self.conn.execute(
                "SELECT needs_trim, path FROM copies WHERE id = ?", (cid,)
            ).fetchone()
            if c is None or not Path(c["path"]).exists():
                continue
            with self.conn:
                self.conn.execute(
                    "INSERT OR IGNORE INTO copy_backups (copy_id, path) VALUES (?, ?)",
                    (cid, str(path)),
                )
            if not c["needs_trim"] and not jobs.pending(self.conn, "check", "copy_id", cid):
                jobs.enqueue(self.conn, "check", {"copy_id": cid})

    def _note_recording(self, source_ref: str | None, note: str) -> None:
        channel, _, start = (source_ref or "").partition(":")
        if not start.isdigit():
            return
        self.conn.execute(
            """UPDATE recordings SET note = coalesce(note || '; ', '') || ?
               WHERE programme_id IN (SELECT id FROM epg_programmes WHERE channel = ?
                                      AND start = ?)""",
            (note, channel, int(start)),
        )

    def _write_episode_nfos(self, dest: Path, show: sqlite3.Row, eps, label: str) -> None:
        from .nfo import write_episode_nfo, write_tvshow_nfo

        show_dir = self.s.media_root / "shows" / folder_name(show)
        write_tvshow_nfo(
            show_dir / "tvshow.nfo",
            title=show["title_sq"] or show["title_en"] or show["original_title"] or "untitled",
            original_title=show["original_title"] or show["title_en"],
            year=show["year"],
            tmdb_id=show["tmdb_id"],
            poster_url=show["poster_url"],
            lock_title=bool(show["title_sq"]),
        )
        write_episode_nfo(
            dest.with_suffix(".nfo"),
            [
                {
                    "title": e["title_sq"] or e["title_en"],
                    "season": e["season"],
                    "episode": e["episode"],
                    "aired": e["air_date"],
                    "plot": e["overview"],
                    "tmdb_id": e["tmdb_id"],
                }
                for e in eps
            ],
            tags=["Aircheck"] + ([f"Dub: {label}"] if label != "unknown" else []),
        )

    def identify(self, copy_id: int, episode_ids: list[int]) -> Path:
        """Name the episode(s) a series recording holds (the Episodes page): the file
        moves into shows/ under them. Works for a filed episode too, to correct it."""
        c = self.conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            raise IngestError(f"no copy {copy_id}")
        show_id = show_of_copy(self.conn, c)
        if show_id is None:
            raise IngestError("not an episode recording")
        if not episode_ids:
            raise IngestError("pick at least one episode")
        eps = sorted(
            (
                self.conn.execute(
                    "SELECT * FROM titles WHERE id = ? AND kind = 'episode' AND parent_id = ?",
                    (int(i), show_id),
                ).fetchone()
                for i in episode_ids
            ),
            key=lambda e: (e["season"], e["episode"]) if e else (0, 0),
        )
        if any(e is None for e in eps):
            raise IngestError("those aren't episodes of this show")
        if len({e["season"] for e in eps}) > 1 or [e["episode"] for e in eps] != list(
            range(eps[0]["episode"], eps[0]["episode"] + len(eps))
        ):
            raise IngestError("pick episodes that follow each other in one season")
        storage.require_media(self.s)
        show = self.conn.execute("SELECT * FROM titles WHERE id = ?", (show_id,)).fetchone()
        src = Path(c["path"])
        dest = episode_path(self.s, show, eps, c["dub_label"])
        if dest != src:
            clash = self.conn.execute(
                "SELECT id FROM copies WHERE path = ? AND id <> ?", (str(dest), copy_id)
            ).fetchone()
            if clash or dest.exists():
                raise IngestError(f"{dest.stem} is already in the library: use “Already have it”")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            src.with_suffix(".nfo").unlink(missing_ok=True)
        with self.conn:
            self.conn.execute(
                """UPDATE copies SET path = ?, title_id = ?, needs_episode = 0 WHERE id = ?""",
                (str(dest), eps[0]["id"], copy_id),
            )
            self.conn.execute("DELETE FROM copy_episodes WHERE copy_id = ?", (copy_id,))
            self.conn.executemany(
                "INSERT INTO copy_episodes (copy_id, title_id) VALUES (?, ?)",
                [(copy_id, e["id"]) for e in eps],
            )
            self.conn.execute(
                "UPDATE fingerprints SET episodes = ? WHERE copy_id = ?",
                (json.dumps([e["id"] for e in eps]), copy_id),
            )
        self._write_episode_nfos(dest, show, eps, c["dub_label"])
        _remove_empty_dirs(src.parent, self.s.media_root)
        if self.refresh:
            self.refresh()
        return dest

    def discard_episode(self, copy_id: int, *, have_it: bool) -> Path:
        """Throw a series recording away. have_it: a repeat of an episode we have, so its
        fingerprint stays and catches the next airing; else it isn't this show at all."""
        c = self.conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            raise IngestError(f"no copy {copy_id}")
        storage.require_media(self.s)
        src = Path(c["path"])
        moved = self._to_trash(src) if src.exists() else src
        src.with_suffix(".nfo").unlink(missing_ok=True)
        with self.conn:
            if have_it:
                self.conn.execute(
                    "UPDATE fingerprints SET episodes = coalesce(episodes, '[]'), copy_id = NULL"
                    " WHERE copy_id = ?",
                    (copy_id,),
                )
            else:
                self.conn.execute("DELETE FROM fingerprints WHERE copy_id = ?", (copy_id,))
            self.conn.execute("DELETE FROM copies WHERE id = ?", (copy_id,))
        _remove_empty_dirs(src.parent, self.s.media_root)
        if self.refresh:
            self.refresh()
        return moved

    # ---- helpers ----------------------------------------------------------

    def _match(self, hints: Hints) -> tuple[int | None, list]:
        q = hints.query()
        if hints.tmdb_id:
            return self.matcher.from_tmdb(int(hints.tmdb_id), q), []
        if not q.titles():
            return None, []
        r = self.matcher.match(q)
        return (r.title_id if r.status == "matched" else None), r.candidates

    def _display_title(self, title_row: sqlite3.Row | None, hints: Hints) -> str:
        if title_row is not None:
            return (
                hints.title_sq
                or title_row["title_sq"]
                or title_row["title_en"]
                or title_row["original_title"]
                or "untitled"
            )
        return hints.title_sq or hints.title_en or hints.original_title or "untitled"

    def _loose_name(self, hints: Hints, src: Path) -> str:
        base = hints.title_sq or hints.title_en or hints.original_title
        if base and hints.year:
            base = f"{base} ({hints.year})"
        return safe_name(base or src.stem) + ".mkv"

    @staticmethod
    def _unique(folder: Path, name: str) -> Path:
        p = folder / name
        n = 2
        while p.exists():
            p = folder / f"{Path(name).stem} ({n}).mkv"
            n += 1
        return p

    def _to_trash(self, path: Path, sub: str | None = None) -> Path:
        trash = self.s.media_root / "trash"
        if sub:
            trash = trash / sub  # trash/repeats/ is emptied sooner (services.clean_repeats)
        trash.mkdir(parents=True, exist_ok=True)
        dest = trash / f"{date.today():%Y%m%d}-{path.name}"
        n = 2
        while dest.exists():
            dest = trash / f"{date.today():%Y%m%d}-{n}-{path.name}"
            n += 1
        shutil.move(str(path), dest)
        return dest

    def delete_copy(self, copy_id: int) -> list[Path]:
        """Delete a copy by hand: its file and .nfo go to trash/ and its catalog row
        is removed (checks, trims and episode links go with it). A film folder left
        with nothing but artwork goes to trash too. Returns where things went."""
        c = self.conn.execute("SELECT * FROM copies WHERE id = ?", (copy_id,)).fetchone()
        if c is None:
            raise IngestError(f"no copy {copy_id}")
        if self.conn.execute(
            """SELECT 1 FROM jobs WHERE status = 'running'
               AND json_extract(payload, '$.copy_id') = ?""",
            (copy_id,),
        ).fetchone():
            raise IngestError("a job is working on this copy right now; try again when it ends")
        storage.require_media(self.s)
        path = Path(c["path"])
        moved = [self._to_trash(p) for p in (path, path.with_suffix(".nfo")) if p.exists()]
        folder = path.parent
        movies = (self.s.media_root / "movies").resolve()
        if (
            folder.is_dir()
            and folder.resolve().parent == movies
            and not any(p.suffix.lower() in media.VIDEO_EXTENSIONS for p in folder.iterdir())
        ):
            for p in sorted(folder.iterdir()):
                if p.is_file():
                    moved.append(self._to_trash(p, sub=folder.name))
            if not any(folder.iterdir()):
                folder.rmdir()
        with self.conn:
            self.conn.execute(
                """UPDATE jobs SET status = 'cancelled', updated_at = unixepoch()
                   WHERE status = 'queued' AND json_extract(payload, '$.copy_id') = ?""",
                (copy_id,),
            )
            self.conn.execute("DELETE FROM copies WHERE id = ?", (copy_id,))
        log.info("deleted copy %s (%s) by hand", copy_id, path.name)
        return moved

    def _make_way(self, dest: Path, src: Path) -> None:
        """A file at `dest` the catalog doesn't know goes to trash, not under the new one."""
        if dest.exists() and dest != src:
            log.warning("%s was there but not in the catalog: moved to %s",
                        dest, self._to_trash(dest))  # fmt: skip

    def _trash_copy(self, old: sqlite3.Row) -> None:
        old_path = Path(old["path"])
        self._to_trash(old_path)
        nfo = old_path.with_suffix(".nfo")
        if nfo.exists():
            self._to_trash(nfo)
        with self.conn:
            self.conn.execute("DELETE FROM copies WHERE id = ?", (old["id"],))
        log.info("upgrade: moved copy %s (%s) to trash", old["id"], old_path.name)


def _place_poster(src: Path, folder: Path) -> None:
    """The archive's Albanian poster as the film's poster (Jellyfin prefers a local
    poster.jpg over TMDB's). Copied only when it changed."""
    if not src.is_file():
        return
    dest = folder / f"poster{src.suffix.lower() or '.jpg'}"
    for other in folder.glob("poster.*"):
        if other != dest:
            other.unlink()
    if not dest.exists() or dest.stat().st_size != src.stat().st_size:
        tmp = folder / f".{dest.name}.tmp"
        shutil.copyfile(src, tmp)
        tmp.replace(dest)


def episode_path(s: Settings, show: sqlite3.Row, eps, label: str) -> Path:
    """shows/<Show> (<year>) [tmdbid-N]/Season 01/<Show> S01E02[-E04][ - <label>].mkv"""
    season = eps[0]["season"]
    num = f"S{season:02d}E{eps[0]['episode']:02d}"
    if len(eps) > 1:
        num += f"-E{eps[-1]['episode']:02d}"
    name = (
        _clean(show["title_en"] or show["original_title"] or show["title_sq"] or "") or "untitled"
    )
    base = f"{name} {num}" + (f" - {label}" if label and label != "unknown" else "")
    return s.media_root / "shows" / folder_name(show) / f"Season {season:02d}" / f"{base}.mkv"


def _airing_name(s: Settings, hints: Hints, src: Path) -> str:
    """'2026-11-16 1530 Çufo' for a recording waiting to be identified."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .channels import BY_KEY

    channel, _, start = (hints.source_ref or "").partition(":")
    if not start.isdigit():
        return safe_name(src.stem)
    when = datetime.fromtimestamp(int(start), ZoneInfo(s.tz)).strftime("%Y-%m-%d %H%M")
    ch = BY_KEY[channel].name if channel in BY_KEY else channel
    return safe_name(f"{when} {ch}")


def show_of_copy(conn: sqlite3.Connection, c: sqlite3.Row) -> int | None:
    """The show a series copy belongs to: its title while it waits to be identified,
    else its episodes' parent. None for a film."""
    t = conn.execute(
        "SELECT kind, parent_id, id FROM titles WHERE id = ?", (c["title_id"],)
    ).fetchone()
    if t is None:
        return None
    if t["kind"] == "show":
        return t["id"]
    return t["parent_id"] if t["kind"] == "episode" else None


def _remove_empty_dirs(folder: Path, root: Path) -> None:
    """Remove empty folders (or ones holding only tvshow.nfo) up to the library root."""
    stop = {root, root / "shows", root / "unsorted", root / "unsorted" / "shows"}
    while folder not in stop and folder.is_dir() and root in folder.parents:
        rest = list(folder.iterdir())
        if any(f.name != "tvshow.nfo" for f in rest):
            return
        for f in rest:
            f.unlink()
        folder.rmdir()
        folder = folder.parent


def _remove_empty_film_folder(s: Settings, folder: Path) -> None:
    """Remove a film folder left with no film in it (only our poster, if anything)."""
    movies = s.media_root / "movies"
    if folder.parent != movies or not folder.is_dir():
        return
    rest = list(folder.iterdir())
    if all(f.is_file() and f.stem == "poster" for f in rest):
        for f in rest:
            f.unlink()
        folder.rmdir()


def _better(new_health: str, new_height: int | None, old: sqlite3.Row) -> bool:
    nr, orank = media.HEALTH_RANK[new_health], media.HEALTH_RANK[old["health"]]
    if nr != orank:
        return nr > orank
    return (new_height or 0) > (old["height"] or 0)


_FILL_NOPTS = (
    r"setts="
    r"pts=if(eq(PTS\,NOPTS)\,if(eq(PREV_OUTPTS\,NOPTS)\,0\,PREV_OUTPTS+DURATION)\,PTS):"
    r"dts=if(eq(DTS\,NOPTS)\,if(eq(PREV_OUTDTS\,NOPTS)\,0\,PREV_OUTDTS+DURATION)\,DTS)"
)


def _remux(src: Path, dest: Path, p: media.Probe, title: str, audio_lang: str | None) -> Path:
    """Stream copy into a hidden temp MKV next to dest. Never re-encodes.
    Returns the temp path; the caller renames it into place."""
    tmp = dest.with_name(f".{dest.stem}.partial.mkv")
    lang_args: list[str] = []
    if audio_lang and len(p.audio) == 1 and audio_lang in ISO639_2:
        lang_args = ["-metadata:s:a:0", f"language={ISO639_2[audio_lang]}"]

    def run(
        with_subs: bool, fill_nopts: bool = False, drop: dict[int, list[int]] | None = None
    ) -> subprocess.CompletedProcess:
        maps = ["-map", "0:v?", "-map", "0:a?"] + (["-map", "0:s?"] if with_subs else [])
        bsf: list[str] = []
        if fill_nopts:
            bsf += ["-bsf:v", _FILL_NOPTS]
        for k in range(len(p.audio)):
            chain = []
            if drop and drop.get(k):
                chain.append("noise=drop=" + "+".join(rf"eq(n\,{n})" for n in drop[k]))
            if fill_nopts:
                chain.append(_FILL_NOPTS)
            if chain:
                bsf += [f"-bsf:a:{k}", ",".join(chain)]
        return subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-loglevel",
                "error",
                "-y",
                "-fflags",
                "+genpts",
                "-i",
                str(src),
                *maps,
                "-c",
                "copy",
                *bsf,
                "-map_metadata",
                "0",
                "-metadata",
                f"title={title}",
                *lang_args,
                "-f",
                "matroska",
                str(tmp),
            ],
            capture_output=True,
            text=True,
        )

    with_subs, fill_nopts = True, False
    r = run(with_subs=with_subs)
    if r.returncode != 0 and p.subtitles:
        # Some subtitle formats (e.g. DVB teletext) can't go into MKV.
        log.warning("remux with subtitles failed, retrying without: %s", r.stderr[-300:])
        with_subs = False
        r = run(with_subs=with_subs)
    if r.returncode != 0 and "unknown timestamp" in r.stderr.lower():
        # Live TS recordings occasionally have a packet with NOPTS at a segment boundary.
        log.warning("remux hit missing timestamps, retrying with setts fill: %s", r.stderr[-300:])
        fill_nopts = True
        r = run(with_subs=with_subs, fill_nopts=fill_nopts)
    if r.returncode != 0 and "adts" in r.stderr.lower():
        # A dropout can cut an AAC frame short; the recorder joins the backup right
        # after it, and MKV can't take the stub. Drop such stubs and copy the rest.
        drop = {k: _broken_adts(src, k) for k, a in enumerate(p.audio) if a.codec == "aac"}
        if any(drop.values()):
            log.warning(
                "remux hit broken AAC frames, dropping %s",
                {k: len(v) for k, v in drop.items() if v},
            )
            r = run(with_subs=with_subs, fill_nopts=fill_nopts, drop=drop)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise IngestError(f"ffmpeg remux failed: {r.stderr.strip()[-500:]}")
    return tmp


def _check_remux(tmp: Path, p: media.Probe) -> None:
    """Refuse a remux that isn't all of its source, which is deleted right after. ffmpeg
    reports success on a file that breaks off early, whatever length its header claims."""
    try:
        got = media.probe(tmp)
    except media.ProbeError as e:
        tmp.unlink(missing_ok=True)
        raise IngestError(f"the remuxed file can't be read, so the source stays: {e}") from e
    wrong = []
    if got.duration_s <= 0 or got.duration_s < p.duration_s - max(5.0, p.duration_s * 0.02):
        wrong.append(f"{got.duration_s:.0f} s of the source's {p.duration_s:.0f} s")
    if p.has_video and not got.has_video:
        wrong.append("no video")
    if len(got.audio) < len(p.audio):
        wrong.append(f"{len(got.audio)} of {len(p.audio)} audio streams")
    if wrong:
        tmp.unlink(missing_ok=True)
        raise IngestError(f"the remuxed file has only {', '.join(wrong)}; the source stays")


MAX_BROKEN_FRAMES = 500  # more than this and the stream isn't AAC in ADTS at all


def _broken_adts(src: Path, k: int) -> list[int]:
    """Indexes of the packets of audio stream k that aren't one whole ADTS frame (the
    sync word, and a frame length that is the packet's size). Read the same way the
    remux reads them, so the indexes line up with its packet count."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-fflags", "+genpts", "-select_streams", f"a:{k}",
         "-show_entries", "packet=size", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True,
    )  # fmt: skip
    sizes = [int(x.strip(",")) for x in probe.stdout.split() if x.strip(",").isdigit()]
    data = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-fflags", "+genpts", "-i", str(src),
         "-map", f"0:a:{k}", "-c", "copy", "-f", "data", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    assert data.stdout is not None
    bad: list[int] = []
    try:
        for n, size in enumerate(sizes):
            b = data.stdout.read(size)
            if len(b) < size:
                return []  # the two reads disagree: drop nothing rather than the wrong ones
            frame_len = ((b[3] & 3) << 11) | (b[4] << 3) | (b[5] >> 5) if size >= 7 else 0
            if b[0] != 0xFF or (b[1] & 0xF6) != 0xF0 or frame_len != size:
                bad.append(n)
                if len(bad) > MAX_BROKEN_FRAMES:
                    return []
        if data.stdout.read(1):
            return []
    finally:
        data.stdout.close()
        data.kill()
        data.wait()
    return bad
