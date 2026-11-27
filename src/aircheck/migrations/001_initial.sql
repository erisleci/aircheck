-- Initial catalog schema. See docs/DESIGN.md, "Catalog".
-- Times are Unix seconds (UTC). JSON values are stored as TEXT.

CREATE TABLE titles (
    id             INTEGER PRIMARY KEY,
    kind           TEXT    NOT NULL CHECK (kind IN ('movie', 'show', 'episode')),
    tmdb_id        INTEGER,
    local_id       TEXT    UNIQUE,          -- for films missing from TMDB
    title_en       TEXT,
    title_sq       TEXT,
    original_title TEXT,
    year           INTEGER,
    animated       INTEGER NOT NULL DEFAULT 0,
    poster_url     TEXT,
    parent_id      INTEGER REFERENCES titles (id),
    season         INTEGER,
    episode        INTEGER,
    created_at     INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at     INTEGER NOT NULL DEFAULT (unixepoch()),
    CHECK (kind <> 'episode' OR parent_id IS NOT NULL)
);
CREATE UNIQUE INDEX titles_tmdb ON titles (kind, tmdb_id) WHERE tmdb_id IS NOT NULL;
CREATE INDEX titles_parent ON titles (parent_id, season, episode);

CREATE TABLE aliases (
    id         INTEGER PRIMARY KEY,
    title_id   INTEGER NOT NULL REFERENCES titles (id) ON DELETE CASCADE,
    alias_norm TEXT    NOT NULL,           -- normalized: lowercase, no diacritics/punctuation/year
    source     TEXT    NOT NULL,           -- tmdb, site:<name>, epg:<provider>, user
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (alias_norm, title_id)
);
CREATE INDEX aliases_norm ON aliases (alias_norm);

CREATE TABLE copies (
    id          INTEGER PRIMARY KEY,
    title_id    INTEGER REFERENCES titles (id),  -- NULL while the file sits in unsorted/
    dub_label   TEXT    NOT NULL DEFAULT 'unknown',
    audio_lang  TEXT,                            -- ISO 639-1 from the language check; NULL = not checked
    path        TEXT    NOT NULL UNIQUE,
    width       INTEGER,
    height      INTEGER,
    duration_s  REAL,
    size_bytes  INTEGER,
    source_kind TEXT    NOT NULL CHECK (source_kind IN ('site', 'youtube', 'iptv', 'manual')),
    source_ref  TEXT,
    health      TEXT    NOT NULL DEFAULT 'suspect' CHECK (health IN ('ok', 'suspect', 'bad')),
    needs_trim  INTEGER NOT NULL DEFAULT 0,
    added_at    INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX copies_title ON copies (title_id, health);

CREATE TABLE want_other_dub (
    title_id   INTEGER PRIMARY KEY REFERENCES titles (id) ON DELETE CASCADE,
    note       TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE site_items (
    id          INTEGER PRIMARY KEY,
    site        TEXT    NOT NULL,
    external_id TEXT    NOT NULL,
    url         TEXT    NOT NULL,
    title_sq    TEXT,
    title_en    TEXT,
    year        INTEGER,
    dub_label   TEXT,
    genres      TEXT,                      -- JSON array
    media_urls  TEXT,                      -- JSON array
    title_id    INTEGER REFERENCES titles (id),
    status      TEXT    NOT NULL DEFAULT 'new'
                CHECK (status IN ('new', 'queued', 'downloaded', 'skipped', 'missing')),
    first_seen  INTEGER NOT NULL DEFAULT (unixepoch()),
    last_seen   INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (site, external_id)
);
CREATE INDEX site_items_status ON site_items (status);

CREATE TABLE youtube_items (
    id          INTEGER PRIMARY KEY,
    video_id    TEXT    NOT NULL UNIQUE,
    channel_id  TEXT,
    playlist_id TEXT,
    url         TEXT    NOT NULL,
    title       TEXT,
    duration_s  REAL,
    upload_date TEXT,
    title_id    INTEGER REFERENCES titles (id),
    status      TEXT    NOT NULL DEFAULT 'new'
                CHECK (status IN ('new', 'queued', 'downloaded', 'skipped', 'missing')),
    first_seen  INTEGER NOT NULL DEFAULT (unixepoch()),
    last_seen   INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX youtube_items_status ON youtube_items (status);

CREATE TABLE epg_programmes (
    id             INTEGER PRIMARY KEY,
    channel        TEXT    NOT NULL,
    provider       TEXT    NOT NULL,       -- xmltv, ...
    provider_id    TEXT,
    start          INTEGER NOT NULL,
    end            INTEGER NOT NULL,
    title          TEXT    NOT NULL,
    original_title TEXT,
    year           INTEGER,
    kind           TEXT    NOT NULL DEFAULT 'other' CHECK (kind IN ('movie', 'episode', 'other')),
    categories     TEXT,                   -- JSON array
    description    TEXT,
    raw            TEXT,                   -- provider payload, JSON
    first_seen     INTEGER NOT NULL DEFAULT (unixepoch()),
    last_seen      INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (provider, channel, start)
);
CREATE INDEX epg_programmes_start ON epg_programmes (start);

CREATE TABLE epg_matches (
    programme_id      INTEGER PRIMARY KEY REFERENCES epg_programmes (id) ON DELETE CASCADE,
    title_id          INTEGER REFERENCES titles (id),
    confidence        REAL,
    method            TEXT,                -- alias, tmdb_original, tmdb_sq, tmdb_en, fuzzy, user
    confirmed_by_user INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE recordings (
    id           INTEGER PRIMARY KEY,
    programme_id INTEGER NOT NULL REFERENCES epg_programmes (id),
    title_id     INTEGER REFERENCES titles (id),
    status       TEXT    NOT NULL DEFAULT 'scheduled'
                 CHECK (status IN ('scheduled', 'skipped', 'recording', 'done', 'failed')),
    decided_by   TEXT    NOT NULL CHECK (decided_by IN ('rule', 'user')),
    segments     TEXT,                     -- JSON array of segment paths
    output_path  TEXT,
    health       TEXT    CHECK (health IN ('ok', 'suspect', 'bad')),
    created_at   INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at   INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE UNIQUE INDEX recordings_programme ON recordings (programme_id);

CREATE TABLE iptv_sources (
    id              INTEGER PRIMARY KEY,
    name            TEXT    NOT NULL UNIQUE,
    m3u_url         TEXT    NOT NULL,
    max_connections INTEGER NOT NULL DEFAULT 1,
    priority        INTEGER NOT NULL DEFAULT 1,
    enabled         INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE channel_streams (
    id         INTEGER PRIMARY KEY,
    channel    TEXT    NOT NULL,           -- our channel key, e.g. cufo
    source_id  INTEGER NOT NULL REFERENCES iptv_sources (id) ON DELETE CASCADE,
    stream_url TEXT    NOT NULL,
    priority   INTEGER NOT NULL DEFAULT 1,
    UNIQUE (channel, source_id)
);

CREATE TABLE jobs (
    id         INTEGER PRIMARY KEY,
    type       TEXT    NOT NULL,
    payload    TEXT    NOT NULL DEFAULT '{}',  -- JSON
    status     TEXT    NOT NULL DEFAULT 'queued'
               CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    attempts   INTEGER NOT NULL DEFAULT 0,
    run_after  INTEGER NOT NULL DEFAULT (unixepoch()),
    last_error TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX jobs_ready ON jobs (status, run_after);
