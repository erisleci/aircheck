-- Long stretches of a watched channel that no probe could identify, kept for a look by
-- hand on /watch: an older film can air without the model ever naming it.
CREATE TABLE watch_unknowns (
    id          INTEGER PRIMARY KEY,
    watch_id    INTEGER NOT NULL REFERENCES stream_watches (id) ON DELETE CASCADE,
    started_at  INTEGER NOT NULL,   -- when the programme before it was last seen
    ended_at    INTEGER NOT NULL,   -- when the programme after it was first seen
    status      TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'saved', 'dismissed')),
    airing_id   INTEGER REFERENCES watch_airings (id) ON DELETE SET NULL,
    created_at  INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX idx_watch_unknowns_watch ON watch_unknowns (watch_id, ended_at DESC);
