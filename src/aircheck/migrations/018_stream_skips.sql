-- Provider streams that carry something other than the channel their name says (in
-- e.g. when a playlist label points to the wrong channel). The stream
-- sync leaves them out, so a refresh doesn't bring them back.
CREATE TABLE stream_skips (
    source_id  INTEGER NOT NULL REFERENCES iptv_sources (id) ON DELETE CASCADE,
    channel    TEXT    NOT NULL,
    name       TEXT    NOT NULL,            -- the provider's stream name, as listed
    note       TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    PRIMARY KEY (source_id, channel, name)
);
