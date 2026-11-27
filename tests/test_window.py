from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from aircheck import db, tracker
from aircheck import window as win
from aircheck.services import next_window_start

TZ = ZoneInfo("Europe/Tirane")


def at(day, hour, minute=0):
    return datetime(2026, 11, day, hour, minute, tzinfo=TZ)


def ts(dt):
    return int(dt.timestamp())


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "c.db")
    db.migrate(c)
    yield c
    c.close()


def test_extend_tonight_until_nine(settings, conn):
    until = win.extend(conn, settings, 9, now=at(8, 3))
    assert until == at(8, 9)
    ext = win.extended_until(conn)
    assert ext == ts(at(8, 9))
    # Open past the usual 07:00 close, until 09:00.
    assert next_window_start(settings, at(8, 7, 30), ext) is None
    assert next_window_start(settings, at(8, 8, 59), ext) is None
    # Then closed until the usual 01:00 the next night.
    assert next_window_start(settings, at(8, 9, 0), ext) == ts(at(9, 1))
    assert next_window_start(settings, at(9, 7, 30), ext) == ts(at(10, 1))


def test_extension_set_in_the_evening_is_for_the_coming_night(settings, conn):
    until = win.extend(conn, settings, 9, now=at(7, 20))
    assert until == at(8, 9)
    ext = win.extended_until(conn)
    # It doesn't open early: still 01:00 to 09:00.
    assert next_window_start(settings, at(7, 22), ext) == ts(at(8, 1))
    assert next_window_start(settings, at(8, 0, 30), ext) == ts(at(8, 1))
    assert next_window_start(settings, at(8, 8), ext) is None


def test_extend_rejects_hours_inside_the_window(settings, conn):
    with pytest.raises(ValueError):
        win.extend(conn, settings, 6, now=at(8, 3))
    win.extend(conn, settings, 9, now=at(8, 3))
    win.clear(conn)
    assert win.extended_until(conn) is None


def test_tracker_shows_the_extended_close(settings, conn):
    ext = ts(at(8, 9))
    w = tracker.window(settings, at(8, 8), ext)
    assert w.open_now and w.extended and w.closes_at == at(8, 9) and w.opens_at == at(8, 1)
    assert w.regular_s == 6 * 3600  # "how many nights" still uses usual nights
    later = tracker.window(settings, at(8, 10), ext)
    assert not later.open_now and not later.extended and later.opens_at == at(9, 1)
    normal = tracker.window(settings, at(8, 8))
    assert not normal.open_now and normal.opens_at == at(9, 1)
