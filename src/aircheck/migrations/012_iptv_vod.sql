-- Films in each IPTV provider's Albanian VOD groups (docs/DESIGN.md, "IPTV VOD").
-- Read by vod.scan(); the IPTV films page lists the ones still wanted.
CREATE TABLE iptv_vod (
    id          INTEGER PRIMARY KEY,
    source_id   INTEGER NOT NULL REFERENCES iptv_sources (id) ON DELETE CASCADE,
    stream_id   INTEGER NOT NULL,          -- the provider's VOD id
    name        TEXT    NOT NULL,          -- as listed, e.g. "AL - Rango (2011)  FHD"
    title       TEXT,                      -- name without prefix, year and quality
    year        INTEGER,                   -- from the name, or from TMDB once resolved
    category    TEXT,                      -- the provider's group, e.g. "AL - PËR FËMIJË"
    kids        INTEGER NOT NULL DEFAULT 0,-- a kids group: its films are usually dubbed
    ext         TEXT,                      -- container_extension
    icon        TEXT,
    added       INTEGER,                   -- when the provider added it
    tmdb_id     INTEGER,                   -- from the listing or get_vod_info
    animated    INTEGER,                   -- from TMDB; NULL until resolved
    title_id    INTEGER REFERENCES titles (id) ON DELETE SET NULL,
    resolved    INTEGER NOT NULL DEFAULT 0,-- TMDB lookup done (found or not)
    first_seen  INTEGER NOT NULL DEFAULT (unixepoch()),
    last_seen   INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (source_id, stream_id)
);
CREATE INDEX iptv_vod_title ON iptv_vod (title_id);

ALTER TABLE iptv_sources ADD COLUMN vod_scanned_at INTEGER;
ALTER TABLE iptv_sources ADD COLUMN vod_note TEXT;
