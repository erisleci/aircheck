import pytest

from aircheck.config import StreamSource, parse_stream_sources


def test_parses_blocks_sorted_by_priority():
    env = {
        "STREAM_1_NAME": "main",
        "STREAM_1_M3U_URL": "http://a/list.m3u",
        "STREAM_1_MAX_CONNECTIONS": "2",
        "STREAM_1_PRIORITY": "5",
        "STREAM_2_M3U_URL": "http://b/list.m3u",
        "OTHER": "x",
    }
    assert parse_stream_sources(env) == [
        StreamSource(name="source2", m3u_url="http://b/list.m3u", max_connections=1, priority=2),
        StreamSource(name="main", m3u_url="http://a/list.m3u", max_connections=2, priority=5),
    ]


def test_skips_blocks_without_url():
    assert parse_stream_sources({"STREAM_1_NAME": "x", "STREAM_1_M3U_URL": " "}) == []


def test_duplicate_names_rejected():
    env = {
        "STREAM_1_NAME": "x",
        "STREAM_1_M3U_URL": "http://a",
        "STREAM_2_NAME": "x",
        "STREAM_2_M3U_URL": "http://b",
    }
    with pytest.raises(ValueError):
        parse_stream_sources(env)


def test_settings_reads_dotenv(settings, tmp_path):
    (tmp_path / ".env").write_text("STREAM_1_NAME=p\nSTREAM_1_M3U_URL=http://p\nTMDB_API_KEY=k\n")
    from aircheck.config import Settings

    s = Settings()
    assert s.tmdb_api_key.get_secret_value() == "k"
    assert [x.name for x in s.stream_sources] == ["p"]
