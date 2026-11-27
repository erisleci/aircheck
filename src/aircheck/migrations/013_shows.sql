-- Shows (series) seen in the TV guide (docs/DESIGN.md, "Show tracker"). Series aren't
-- recorded yet; shows.track() keeps this list and sends a Telegram note for each new
-- animated show that first aired before YEAR_CUTOFF.
CREATE TABLE shows (
    id             INTEGER PRIMARY KEY,
    key            TEXT    NOT NULL UNIQUE, -- normalized original title, episode prefix gone
    title          TEXT    NOT NULL,        -- as the guide shows it (usually Albanian)
    original_title TEXT,
    epg_year       INTEGER,                 -- the guide's year (often an episode's)
    epg_animated   INTEGER NOT NULL DEFAULT 0, -- the guide's genre says "animacion"
    tmdb_id        INTEGER,                 -- a TMDB TV id; NULL when not found
    tmdb_name      TEXT,
    year           INTEGER,                 -- first air year: TMDB's, else the guide's
    animated       INTEGER,                 -- TMDB's Animation genre, else the guide's
    resolved       INTEGER NOT NULL DEFAULT 0, -- TMDB lookup done (found or not)
    channel        TEXT,                    -- where it was first seen
    first_seen     INTEGER NOT NULL DEFAULT (unixepoch()),
    last_seen      INTEGER NOT NULL DEFAULT (unixepoch()),
    notified_at    INTEGER                  -- Telegram note sent (or not needed: a duplicate)
);
CREATE INDEX shows_tmdb ON shows (tmdb_id);
