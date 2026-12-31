"""A small TMDB client: movie search and movie details."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

ANIMATION_GENRE = 16
IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


@dataclass
class TmdbMovie:
    tmdb_id: int
    title: str
    original_title: str
    year: int | None
    genre_ids: list[int] = field(default_factory=list)
    poster_path: str | None = None
    popularity: float = 0.0
    # Filled only by details(): every known title, any language.
    alt_titles: list[str] = field(default_factory=list)
    title_sq: str | None = None
    runtime: int | None = None  # minutes; from details only

    @property
    def animated(self) -> bool:
        return ANIMATION_GENRE in self.genre_ids

    @property
    def poster_url(self) -> str | None:
        return f"{IMAGE_BASE}{self.poster_path}" if self.poster_path else None

    @property
    def all_titles(self) -> list[str]:
        titles = [self.title, self.original_title, *self.alt_titles]
        if self.title_sq:
            titles.append(self.title_sq)
        return [t for t in titles if t]


class Tmdb(Protocol):
    def search_movie(
        self, query: str, language: str = "en-US", year: int | None = None
    ) -> list[TmdbMovie]: ...
    def movie_details(self, tmdb_id: int) -> TmdbMovie: ...


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and len(date) >= 4 and date[:4].isdigit() else None


class TmdbClient:
    BASE = "https://api.themoviedb.org/3"

    def __init__(self, api_key: str, client: httpx.Client | None = None):
        # A v4 read access token is a long JWT; a v3 key is 32 hex chars.
        if api_key.startswith("eyJ"):
            headers, params = {"Authorization": f"Bearer {api_key}"}, {}
        else:
            headers, params = {}, {"api_key": api_key}
        self._http = client or httpx.Client(timeout=20)
        self._headers = headers
        self._params = params

    def _get(self, path: str, **params: object) -> dict:
        r = self._http.get(
            f"{self.BASE}{path}", headers=self._headers, params={**self._params, **params}
        )
        r.raise_for_status()
        return r.json()

    def search_movie(
        self, query: str, language: str = "en-US", year: int | None = None
    ) -> list[TmdbMovie]:
        params: dict[str, object] = {"query": query, "language": language}
        if year:
            params["year"] = year
        data = self._get("/search/movie", include_adult="false", **params)
        return [
            TmdbMovie(
                tmdb_id=m["id"],
                title=m.get("title") or "",
                original_title=m.get("original_title") or "",
                year=_year(m.get("release_date")),
                genre_ids=m.get("genre_ids") or [],
                poster_path=m.get("poster_path"),
                popularity=m.get("popularity") or 0.0,
            )
            for m in data.get("results", [])
        ]

    def popular_movies(self, page: int = 1, language: str = "en-US") -> list[TmdbMovie]:
        """Fetch one page of TMDB popular movies (page bounded to 1..20)."""
        bounded_page = max(1, min(int(page), 20))
        try:
            data = self._get("/movie/popular", language=language, page=bounded_page)
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("tmdb popular_movies(page=%d) failed: %s", bounded_page, exc)
            return []
        results = data.get("results")
        if not isinstance(results, list):
            return []
        out: list[TmdbMovie] = []
        for m in results:
            if not isinstance(m, dict) or not isinstance(m.get("id"), int):
                continue
            out.append(
                TmdbMovie(
                    tmdb_id=m["id"],
                    title=m.get("title") or "",
                    original_title=m.get("original_title") or "",
                    year=_year(m.get("release_date")),
                    genre_ids=m.get("genre_ids") or [],
                    poster_path=m.get("poster_path"),
                    popularity=float(m.get("popularity") or 0.0),
                )
            )
        return out

    def movie_details(self, tmdb_id: int) -> TmdbMovie:
        m = self._get(
            f"/movie/{tmdb_id}",
            language="en-US",
            append_to_response="alternative_titles,translations",
        )
        alt = [
            t["title"] for t in m.get("alternative_titles", {}).get("titles", []) if t.get("title")
        ]
        title_sq = None
        for tr in m.get("translations", {}).get("translations", []):
            t = (tr.get("data") or {}).get("title")
            if not t:
                continue
            alt.append(t)
            if tr.get("iso_639_1") == "sq":
                title_sq = t
        return TmdbMovie(
            tmdb_id=m["id"],
            title=m.get("title") or "",
            original_title=m.get("original_title") or "",
            year=_year(m.get("release_date")),
            genre_ids=[g["id"] for g in m.get("genres", [])],
            poster_path=m.get("poster_path"),
            popularity=m.get("popularity") or 0.0,
            alt_titles=alt,
            title_sq=title_sq,
            runtime=m.get("runtime") or None,
        )

    def search_tv(self, query: str, year: int | None = None) -> list[TmdbShow]:
        params: dict[str, object] = {"query": query, "language": "en-US"}
        if year:
            params["first_air_date_year"] = year
        data = self._get("/search/tv", include_adult="false", **params)
        return [
            TmdbShow(
                tmdb_id=s["id"],
                name=s.get("name") or "",
                original_name=s.get("original_name") or "",
                year=_year(s.get("first_air_date")),
                genre_ids=s.get("genre_ids") or [],
                popularity=s.get("popularity") or 0.0,
            )
            for s in data.get("results", [])
        ]

    def tv_details(self, tv_id: int) -> TmdbShow:
        s = self._get(
            f"/tv/{tv_id}", language="en-US", append_to_response="alternative_titles,translations"
        )
        alt = [
            t["title"] for t in s.get("alternative_titles", {}).get("results", []) if t.get("title")
        ]
        name_sq = None
        for tr in s.get("translations", {}).get("translations", []):
            n = (tr.get("data") or {}).get("name")
            if not n:
                continue
            alt.append(n)
            if tr.get("iso_639_1") == "sq":
                name_sq = n
        return TmdbShow(
            tmdb_id=s["id"],
            name=s.get("name") or "",
            original_name=s.get("original_name") or "",
            year=_year(s.get("first_air_date")),
            genre_ids=[g["id"] for g in s.get("genres", [])],
            popularity=s.get("popularity") or 0.0,
            poster_path=s.get("poster_path"),
            alt_names=alt,
            name_sq=name_sq,
            seasons=[x["season_number"] for x in s.get("seasons", []) if "season_number" in x],
        )

    def tv_season(self, tv_id: int, season: int, language: str = "en-US") -> list[TmdbEpisode]:
        s = self._get(f"/tv/{tv_id}/season/{season}", language=language)
        return [
            TmdbEpisode(
                tmdb_id=e["id"],
                season=e.get("season_number", season),
                episode=e["episode_number"],
                name=e.get("name") or "",
                overview=e.get("overview") or "",
                still_path=e.get("still_path"),
                air_date=e.get("air_date") or None,
                runtime=e.get("runtime") or None,
            )
            for e in s.get("episodes", [])
            if e.get("episode_number") is not None
        ]


@dataclass
class TmdbShow:
    tmdb_id: int
    name: str
    original_name: str
    year: int | None  # first air year
    genre_ids: list[int] = field(default_factory=list)
    popularity: float = 0.0
    poster_path: str | None = None
    # Filled only by tv_details().
    alt_names: list[str] = field(default_factory=list)
    name_sq: str | None = None
    seasons: list[int] = field(default_factory=list)

    @property
    def animated(self) -> bool:
        return ANIMATION_GENRE in self.genre_ids

    @property
    def poster_url(self) -> str | None:
        return f"{IMAGE_BASE}{self.poster_path}" if self.poster_path else None


@dataclass
class TmdbEpisode:
    tmdb_id: int
    season: int
    episode: int
    name: str
    overview: str = ""
    still_path: str | None = None
    air_date: str | None = None
    runtime: int | None = None  # minutes

    @property
    def still_url(self) -> str | None:
        return f"{IMAGE_BASE}{self.still_path}" if self.still_path else None


def client_from_settings(settings) -> TmdbClient | None:
    key = settings.tmdb_api_key
    return TmdbClient(key.get_secret_value()) if key is not None else None


_TMDB_REF = re.compile(
    r"^\s*(?:https?://)?(?:www\.)?(?:themoviedb\.org/(?P<kind>movie|tv)/)?(?P<id>\d+)"
    r"(?:-[\w%-]*)?/?(?:[?#].*)?\s*$",
    re.I,
)


def parse_tmdb_ref(text: str | None) -> int | None:
    """A TMDB film ID from '10681', '10681-wall-e' or a themoviedb.org/movie/... link.
    None for anything else, including a /tv/ link: TV IDs are a separate numbering, so
    tv/888 (Spider-Man) is not movie 888 (The Flintstones)."""
    m = _TMDB_REF.match(text or "")
    if not m or (m.group("kind") or "movie").lower() != "movie":
        return None
    return int(m.group("id"))


def is_tv_link(text: str | None) -> bool:
    m = _TMDB_REF.match(text or "")
    return bool(m and (m.group("kind") or "").lower() == "tv")
