"""Title normalization, shared by the matcher and the aliases table."""

from __future__ import annotations

import re
import unicodedata

# Phrases the source sites and the EPG add to titles. Matched after diacritics
# and punctuation are gone, so "Aircheck në Shqip" and "aircheck ne shqip" both go.
_NOISE = [
    r"me dublim shqip",
    r"aircheck ne shqip",
    r"dublim shqip",
    r"aircheck",
    r"full hd",
    r"\b(?:hd|fhd|uhd|4k|1080p|720p)\b",
    r"\bfilm(?:i)? (?:i )?(?:plote|animuar)\b",
]
_NOISE_RE = re.compile("|".join(f"(?:{p})" for p in _NOISE))
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_EPISODE_PREFIX_RE = re.compile(r"^s\d+\s*e\d+\b")
_NON_WORD_RE = re.compile(r"[^\w\s]|_")
_SPACE_RE = re.compile(r"\s+")


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def fold(text: str | None) -> str:
    """For searching and sorting: no case and no accents, so "cufo" finds "Çufo"."""
    return strip_diacritics(text or "").casefold()


def normalize(title: str | None) -> str:
    """Lowercase, no diacritics, no punctuation, no year, no site noise.

    >>> normalize("Mbreti Luan (1994) - Aircheck në Shqip - FULL HD")
    'mbreti luan'
    """
    if not title:
        return ""
    t = strip_diacritics(title).lower()
    t = t.replace("&", " and ")
    t = _NON_WORD_RE.sub(" ", t)
    t = _YEAR_RE.sub(" ", t)
    t = _NOISE_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t


# Voice actors credited under two spellings: the normalized other name -> the main one.
PERSON_ALIASES = {
    "esi kame": "esmeralda kame",
    "liljana shanto": "liliana shanto",
}


def person_key(name: str | None) -> str:
    """What tells two credited people apart: the normalized name, other spellings resolved."""
    key = normalize(name)
    return PERSON_ALIASES.get(key, key)


def extract_year(text: str | None) -> int | None:
    """The first plausible year in a string, if any."""
    if not text:
        return None
    m = _YEAR_RE.search(text)
    return int(m.group()) if m else None


def is_episode_title(title: str) -> bool:
    """EPG episode titles often start with e.g. 'S0E2 - '."""
    return bool(_EPISODE_PREFIX_RE.match(title.strip().lower()))
