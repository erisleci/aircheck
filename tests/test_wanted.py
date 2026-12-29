from pathlib import Path

import pytest

from aircheck import db
from aircheck.wanted import Shelf, owned, why_not_wanted


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "c.db")
    db.migrate(c)
    yield c
    c.close()


def test_shelf_answers_as_the_catalog_does(conn, tmp_path):
    """The lists ask a Shelf, downloads and recordings ask the catalog: same rule."""

    def film(name, year=1994, animated=1, kind="movie"):
        return conn.execute(
            "INSERT INTO titles (kind, title_en, year, animated) VALUES (?, ?, ?, ?)",
            (kind, name, year, animated),
        ).lastrowid

    def copy(title, label="unknown", health="ok", lang="sq", there=True):
        p = tmp_path / f"{title}-{label}-{health}-{lang}.mkv"
        if there:
            p.touch()
        conn.execute(
            """INSERT INTO copies (title_id, path, dub_label, source_kind, health, audio_lang)
               VALUES (?, ?, ?, 'manual', ?, ?)""",
            (title, str(p), label, health, lang),
        )

    with conn:
        names = ("free", "owned", "jess", "gone", "bad", "english", "by hand", "other")
        ids = {n: film(n) for n in names}
        ids |= {
            "new": film("new", year=2020), "undated": film("undated", year=None),
            "live": film("live", animated=0), "show": film("show", kind="show"), "none": 9999,
        }  # fmt: skip
        copy(ids["owned"], lang=None)
        copy(ids["jess"], "Jess Discographic")
        copy(ids["gone"], there=False)
        copy(ids["bad"], health="suspect")
        copy(ids["english"], lang="en")
        copy(ids["other"])
        conn.execute("UPDATE titles SET year = 2020 WHERE id = ?", (ids["by hand"],))
        conn.execute("INSERT INTO want_anyway (title_id) VALUES (?)", (ids["by hand"],))
        conn.execute("INSERT INTO want_other_dub (title_id) VALUES (?)", (ids["other"],))

    shelf = Shelf(conn)
    got = {}
    for name, tid in ids.items():
        for label in (None, "Jess Discocgraphic", "AA Film"):
            rule = {"year_cutoff": 2013, "dub_label": label}
            plain = why_not_wanted(conn, tid, **rule)
            assert why_not_wanted(conn, tid, **rule, shelf=shelf) == plain
            assert owned(conn, tid, label, shelf) == owned(conn, tid, label)
            got[name, label] = plain
    assert [n for n in ids if got[n, None] is None] == [
        "free", "gone", "bad", "english", "by hand", "other"
    ]  # fmt: skip
    assert got["jess", "Jess Discocgraphic"] and got["jess", "AA Film"] is None


def test_shelf_looks_at_each_file_once(conn, tmp_path, monkeypatch):
    f = tmp_path / "a.mkv"
    f.touch()
    with conn:
        conn.execute("INSERT INTO titles (id, kind, title_en) VALUES (1, 'movie', 'x')")
        conn.execute(
            """INSERT INTO copies (title_id, path, source_kind, health)
               VALUES (1, ?, 'manual', 'ok')""",
            (str(f),),
        )
    shelf = Shelf(conn)
    looks = []
    real = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: looks.append(self) or real(self))
    assert all(owned(conn, 1, shelf=shelf) for _ in range(5))
    assert len(looks) == 1
