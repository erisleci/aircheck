-- Continuous channel watching: reserve a source for 24/7 watching and detect
-- movies visually without relying on an EPG.

ALTER TABLE iptv_sources ADD COLUMN watch_only INTEGER NOT NULL DEFAULT 0;

CREATE TABLE stream_watches (
    id                INTEGER PRIMARY KEY,
    source_id         INTEGER NOT NULL REFERENCES iptv_sources (id) ON DELETE CASCADE,
    channel_key       TEXT NOT NULL,
    stream_name       TEXT NOT NULL,
    stream_url        TEXT NOT NULL,
    enabled           INTEGER NOT NULL DEFAULT 1,
    auto_record       INTEGER NOT NULL DEFAULT 1,
    probe_interval_s  INTEGER NOT NULL DEFAULT 300,
    keep_hours        INTEGER NOT NULL DEFAULT 6,
    status            TEXT NOT NULL DEFAULT 'idle',
    note              TEXT,
    current_airing_id INTEGER,
    last_probe_at     INTEGER,
    created_at        INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX idx_stream_watches_source ON stream_watches (source_id);

CREATE TABLE watch_airings (
    id              INTEGER PRIMARY KEY,
    watch_id        INTEGER NOT NULL REFERENCES stream_watches (id) ON DELETE CASCADE,
    status          TEXT NOT NULL DEFAULT 'watching'
                    CHECK (status IN ('watching', 'recorded', 'skipped', 'failed')),
    tmdb_id         INTEGER,
    title_id        INTEGER REFERENCES titles (id) ON DELETE SET NULL,
    detected_title  TEXT,
    detected_year   INTEGER,
    kind            TEXT NOT NULL DEFAULT 'unknown',
    confidence      TEXT NOT NULL DEFAULT 'low',
    started_at      INTEGER NOT NULL,
    ended_at        INTEGER,
    last_seen_at    INTEGER NOT NULL,
    probes          INTEGER NOT NULL DEFAULT 1,
    joined_mid      INTEGER NOT NULL DEFAULT 0,
    wanted          INTEGER,
    wanted_reason   TEXT,
    output_path     TEXT,
    note            TEXT,
    created_at      INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX idx_watch_airings_watch ON watch_airings (watch_id, started_at DESC);

CREATE TABLE watch_probes (
    id          INTEGER PRIMARY KEY,
    watch_id    INTEGER NOT NULL REFERENCES stream_watches (id) ON DELETE CASCADE,
    airing_id   INTEGER REFERENCES watch_airings (id) ON DELETE SET NULL,
    probed_at   INTEGER NOT NULL,
    segment_ts  INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    title       TEXT,
    year        INTEGER,
    tmdb_id     INTEGER,
    confidence  TEXT,
    is_credits  INTEGER NOT NULL DEFAULT 0,
    reasoning   TEXT,
    sheet_path  TEXT,
    raw_json    TEXT
);

CREATE INDEX idx_watch_probes_watch ON watch_probes (watch_id, probed_at DESC);
