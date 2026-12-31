import pytest

from aircheck.listing import choice, local_url, paginate, with_query


@pytest.mark.parametrize(
    "url",
    [
        None, "", "catalog", "https://evil.example/", "//evil.example/", "/\\evil.example",
        "\\\\evil.example", "/\t/evil.example", "javascript:alert(1)", "/catalog\r\nX: 1",
        "https:/catalog", " /catalog",
    ],
)  # fmt: skip
def test_local_url_refuses_other_places(url):
    assert local_url(url, "/default") == "/default"


def test_local_url_keeps_a_page_of_this_app():
    assert local_url("/catalog?q=%C3%A7ufo&page=2#list", "/") == "/catalog?q=%C3%A7ufo&page=2#list"
    assert local_url("/trim?msg=Old+news&level=error&at=3", "/") == "/trim?at=3"
    assert local_url('/trim#a"b', "/") == "/trim"
    # A prefix is a whole part of the path.
    assert local_url("/voice/actors", "/", "/voice") == "/voice/actors"
    assert local_url("/voices", "/voice", "/voice") == "/voice"


def test_local_url_checks_the_return_target_inside():
    kept = local_url("/copies/3?back_to=/catalog%3Fpage%3D2", "/")
    assert kept == "/copies/3?back_to=%2Fcatalog%3Fpage%3D2"
    assert local_url("/copies/3?back_to=https://evil.example", "/") == "/copies/3"
    # One level deep: the target's own target goes.
    assert local_url("/copies/3?back_to=/copies/4%3Fback_to%3D/trim", "/") == (
        "/copies/3?back_to=%2Fcopies%2F4"
    )


def test_with_query_sets_and_drops():
    assert with_query("/a?x=1&y=2#top", x=None, z=3) == "/a?y=2&z=3#top"


def test_choice_falls_back_to_the_first():
    assert choice("b", ["a", "b"]) == "b"
    assert choice("c", {"a": 1, "b": 2}) == choice(None, ["a", "b"]) == "a"


@pytest.mark.parametrize(
    ("asked", "number"),
    [("", 1), (None, 1), ("2", 2), ("0", 1), ("-1", 1), ("x", 1), ("99", 3), ("9" * 40, 1),
     ("²", 1)],
)  # fmt: skip
def test_paginate_stays_inside_the_list(asked, number):
    assert paginate(81, 40, asked, "/list").number == number


def test_pages_edges_and_links():
    here = "/list?q=a&page=2"
    first, middle, last = (paginate(81, 40, n, here) for n in "123")
    assert (first.start, first.end, first.offset) == (1, 40, 0)
    assert (last.start, last.end, last.offset, last.last) == (81, 81, 80, 3)
    assert first.previous is None and last.next is None
    assert middle.previous == "/list?q=a" and middle.next == "/list?q=a&page=3"
    empty = paginate(0, 40, "4", here)
    assert (empty.number, empty.last, empty.start, empty.end) == (1, 1, 0, 0)
    assert paginate(80, 40, "3", here).number == 2  # a full last page adds no empty one
    # Two lists on one page keep each other's place.
    assert paginate(90, 40, "1", "/x?page=2", key="done").next == "/x?page=2&done=2"
