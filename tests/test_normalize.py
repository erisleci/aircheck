import pytest

from aircheck.normalize import extract_year, is_episode_title, normalize


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Mbreti Luan (1994) - Aircheck në Shqip - FULL HD", "mbreti luan"),
        ("Mbreti Luan (The Lion King) - Aircheck në shqip - FULL HD", "mbreti luan the lion king"),
        ("Bukuroshja dhe Bisha me dublim shqip", "bukuroshja dhe bisha"),
        ("Çufo: Aventura e Madhe!", "cufo aventura e madhe"),
        ("Tom & Jerry", "tom and jerry"),
        ("  WALL·E  ", "wall e"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_extract_year():
    assert extract_year("2003 / AIRCHECK NE SHQIP / 1h 41m") == 2003
    assert extract_year("no year") is None


def test_episode_prefix():
    assert is_episode_title("S0E2 - Aventura")
    assert is_episode_title("s12e3 Titulli")
    assert not is_episode_title("Shrek 2")
