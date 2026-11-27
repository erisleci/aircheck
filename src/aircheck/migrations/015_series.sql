-- Series (docs/DESIGN.md, "Series"). A show you follow is recorded from the TV guide;
-- its episodes come from TMDB as `titles` rows (kind 'episode', parent_id = the show).

-- Followed shows. max_per_day: unnumbered airings recorded per day (NULL: the setting).
CREATE TABLE series_follow (
    title_id      INTEGER PRIMARY KEY REFERENCES titles (id) ON DELETE CASCADE,
    max_per_day   INTEGER,
    synced_at     INTEGER,                 -- TMDB episode list last read
    created_at    INTEGER NOT NULL DEFAULT (unixepoch())
);

-- The show title a tracker row belongs to (two guide names can share one TMDB show).
ALTER TABLE shows ADD COLUMN title_id INTEGER REFERENCES titles (id);
CREATE INDEX shows_title ON shows (title_id);

-- Episode metadata from TMDB.
ALTER TABLE titles ADD COLUMN overview TEXT;
ALTER TABLE titles ADD COLUMN air_date TEXT;

-- One file can hold several episodes (short cartoons share a slot). copies.title_id is
-- the first of them, or the show while the recording waits to be identified.
CREATE TABLE copy_episodes (
    copy_id  INTEGER NOT NULL REFERENCES copies (id) ON DELETE CASCADE,
    title_id INTEGER NOT NULL REFERENCES titles (id),
    PRIMARY KEY (copy_id, title_id)
);
CREATE INDEX copy_episodes_title ON copy_episodes (title_id);
ALTER TABLE copies ADD COLUMN needs_episode INTEGER NOT NULL DEFAULT 0;

-- Audio fingerprints of episode recordings (ffmpeg's chromaprint, raw 32-bit values),
-- to spot a repeat. Kept after the file is trashed as a repeat, so later ones match too.
CREATE TABLE fingerprints (
    id         INTEGER PRIMARY KEY,
    show_id    INTEGER NOT NULL REFERENCES titles (id) ON DELETE CASCADE,
    copy_id    INTEGER REFERENCES copies (id) ON DELETE SET NULL,
    episodes   TEXT,                       -- JSON list of episode title ids; NULL: not known yet
    fp         BLOB    NOT NULL,
    duration_s REAL    NOT NULL,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX fingerprints_show ON fingerprints (show_id);
