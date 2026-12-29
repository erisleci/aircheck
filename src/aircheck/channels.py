"""The channels the guide follows and the recorder can record.

Playlists label channels in many ways: "AL: ÇUFO TV", "HD: FAMILY ᴴᴰ", "|AL| Cufo HD",
or just "Cufo" inside a regional group. `stream_key()` folds Unicode superscripts to
plain capitals (NFKD), splits off a group prefix and drops quality tags, so each channel
only needs its canonical bare names in `streams`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    key: str  # canonical channel key (also matched against XMLTV channel ids/names)
    name: str
    streams: frozenset[str]  # stream names without the group prefix


CHANNELS: tuple[Channel, ...] = (
    Channel("cufo", "Çufo", frozenset({"CUFO"})),
    Channel("bang-bang", "Bang Bang", frozenset({"BANG BANG"})),
    Channel("prince-kids", "Prince Kids", frozenset({"PRINCE KIDS", "ART PRINCE KIDS"})),
    Channel("tring-tring", "Tring Tring", frozenset({"TRING TRING"})),
    Channel("tring-kids", "Tring Kids", frozenset({"TRING KIDS"})),
    Channel("family-hd", "Family HD", frozenset({"FAMILY"})),
    Channel("tring-family", "Tring Family", frozenset({"TRING FAMILY"})),
)
BY_KEY = {c.key: c for c in CHANNELS}

# Group prefix -> failover priority within one provider. Albanian prefixes always count;
# the tier names (GOLD, VIP, SAT) only inside an Albanian group, or when there's no group.
ALBANIAN_PREFIX = {"AL": 1, "ALB": 1, "ALBANIA": 1, "KS": 1, "KOS": 1, "AL-VIP": 3}
TIER_PREFIX = {"GOLD": 2, "VIP": 3, "SAT": 4}
NO_PREFIX = 5
QUALITY = {"RAW", "HD", "FHD", "SD", "HQ", "TV", "HEVC", "H265", "H264", "50FPS", "BACKUP"}
SKIP = {"4K", "UHD", "8K"}  # same channel, but files several times the size
_ALBANIAN_GROUP = re.compile(r"\b(AL|ALB|ALBANIA|ALBANIAN|SHQIP|SHQIPERI|KOSOVA|KOSOVO|KS)\b")


def fold(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in plain if not unicodedata.combining(ch)).upper()


def stream_key(name: str) -> tuple[str | None, str, set[str]]:
    """(prefix, bare name, quality words) from e.g. 'GOLD: FAMILY ᴴᴰ' ->
    ('GOLD', 'FAMILY', {'HD'})."""
    plain = fold(name)
    m = re.match(r"^\s*[\[(|]?\s*([A-Z][A-Z-]{0,9})(?:\s*[\])|:]|\s+-(?=\s))\s*(.+)$", plain)
    prefix, rest = (m.group(1), m.group(2)) if m else (None, plain)
    words = re.sub(r"[^A-Z0-9]+", " ", rest).split()
    tags = set()
    while words and (words[-1] in QUALITY or words[-1] in SKIP):
        tags.add(words.pop())
    return prefix, " ".join(words), tags


def albanian_group(group: str | None) -> bool:
    return bool(group and _ALBANIAN_GROUP.search(fold(group)))


# Names too common to tell which channel they mean.
VAGUE = {"", "KIDS", "FILM", "FILMA", "MOVIE", "MOVIES", "CINEMA", "SPORT", "MUSIC", "NEWS"}


def same_channel(name: str, other: str, other_group: str | None = None) -> bool:
    """Whether the stream `other` is another feed of the Albanian channel in `name`."""
    prefix, bare, tags = stream_key(other)
    if bare in VAGUE or bare != stream_key(name)[1] or tags & SKIP:
        return False
    if prefix in ALBANIAN_PREFIX:
        return True
    return (prefix is None or prefix in TIER_PREFIX) and albanian_group(other_group)


def channel_for_stream(name: str, group: str | None = None) -> tuple[Channel, int] | None:
    """The channel a provider stream carries and its priority (lower first), or None.
    `group` is the provider's category or group-title, when it has one."""
    prefix, bare, tags = stream_key(name)
    if tags & SKIP:
        return None
    if prefix in ALBANIAN_PREFIX:
        prio = ALBANIAN_PREFIX[prefix]
    elif prefix in TIER_PREFIX and (group is None or albanian_group(group)):
        prio = TIER_PREFIX[prefix]
    elif prefix is None and albanian_group(group):
        prio = NO_PREFIX
    else:
        return None
    for ch in CHANNELS:
        if bare in ch.streams:
            return ch, prio
    return None
