"""Jellyfin movie .nfo files. Jellyfin reads <file name>.nfo next to each version."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET


def write_movie_nfo(
    path: Path,
    *,
    title: str,
    original_title: str | None = None,
    title_en: str | None = None,
    year: int | None = None,
    tmdb_id: int | None = None,
    plot: str | None = None,
    poster_url: str | None = None,
    tags: list[str] | None = None,
    lock_title: bool = False,
    actors: list[tuple[str, str | None, str | None]] | None = None,
) -> None:
    """actors: (name, role, photo URL) — the dub's voices, which replace TMDB's cast."""
    root = ET.Element("movie")

    def add(tag: str, text: object, **attrs: str) -> None:
        if text not in (None, ""):
            el = ET.SubElement(root, tag, attrs)
            el.text = str(text)

    add("title", title)
    add("originaltitle", original_title or title_en)
    if title_en and title_en != title:
        add("sorttitle", title)
    add("year", year)
    add("plot", plot)
    if tmdb_id:
        add("uniqueid", tmdb_id, type="tmdb", default="true")
        add("tmdbid", tmdb_id)
    add("thumb", poster_url, aspect="poster")
    # No <genre>: Jellyfin treats the .nfo's genre list as complete, so writing
    # one genre would hide TMDB's full list. TMDB fills genres in.
    for t in tags or []:
        add("tag", t)
    for name, role, thumb in actors or []:
        a = ET.SubElement(root, "actor")
        for tag, text in (("name", name), ("role", role), ("type", "Actor"), ("thumb", thumb)):
            if text:
                ET.SubElement(a, tag).text = text
    # Keep the Albanian title when Jellyfin refreshes from TMDB.
    if lock_title:
        add("lockedfields", "Name")
    ET.indent(root)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(
        b'<?xml version="1.0" encoding="utf-8" standalone="yes"?>\n'
        + ET.tostring(root, encoding="utf-8")
        + b"\n"
    )
    tmp.replace(path)


def _save(path: Path, roots: list[ET.Element]) -> None:
    body = b""
    for root in roots:
        ET.indent(root)
        body += ET.tostring(root, encoding="utf-8") + b"\n"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(b'<?xml version="1.0" encoding="utf-8" standalone="yes"?>\n' + body)
    tmp.replace(path)


def _adder(root: ET.Element):
    def add(tag: str, text: object, **attrs: str) -> None:
        if text not in (None, ""):
            el = ET.SubElement(root, tag, attrs)
            el.text = str(text)

    return add


def write_tvshow_nfo(
    path: Path,
    *,
    title: str,
    original_title: str | None = None,
    year: int | None = None,
    tmdb_id: int | None = None,
    poster_url: str | None = None,
    lock_title: bool = False,
) -> None:
    """tvshow.nfo in the show's folder."""
    root = ET.Element("tvshow")
    add = _adder(root)
    add("title", title)
    add("originaltitle", original_title)
    add("year", year)
    if tmdb_id:
        add("uniqueid", tmdb_id, type="tmdb", default="true")
        add("tmdbid", tmdb_id)
    add("thumb", poster_url, aspect="poster")
    add("tag", "Aircheck")
    if lock_title:
        add("lockedfields", "Name")
    _save(path, [root])


def write_episode_nfo(path: Path, episodes: list[dict], tags: list[str] | None = None) -> None:
    """<file>.nfo for one file; a file holding several episodes gets one
    <episodedetails> per episode, as Kodi and Jellyfin read them. Each dict has
    title, season, episode and optionally plot, aired and tmdb_id."""
    roots = []
    for e in episodes:
        root = ET.Element("episodedetails")
        add = _adder(root)
        add("title", e.get("title"))
        add("season", e["season"])
        add("episode", e["episode"])
        add("aired", e.get("aired"))
        add("plot", e.get("plot"))
        if e.get("tmdb_id"):
            add("uniqueid", e["tmdb_id"], type="tmdb", default="true")
        for t in tags or []:
            add("tag", t)
        roots.append(root)
    _save(path, roots)
