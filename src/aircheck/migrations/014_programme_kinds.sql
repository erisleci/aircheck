-- Whether a guide title is a film or a series (docs/DESIGN.md, "Film or series").
-- Decided once per title by kinds.decide() from TMDB's TV and movie search, or set by
-- hand; epg.store() and kinds.apply() make every programme of that title follow it.
CREATE TABLE programme_kinds (
    key          TEXT    PRIMARY KEY,      -- kinds.key(): normalized original title
    kind         TEXT    NOT NULL CHECK (kind IN ('movie', 'series')),
    source       TEXT    NOT NULL,         -- tmdb, guide (no TMDB hit: slot length), user
    reason       TEXT,
    tv_id        INTEGER,
    tv_name      TEXT,
    tv_year      INTEGER,
    tv_animated  INTEGER,
    movie_id     INTEGER,
    movie_title  TEXT,
    movie_year   INTEGER,
    decided_at   INTEGER NOT NULL DEFAULT (unixepoch())
);

ALTER TABLE epg_programmes ADD COLUMN show_key TEXT;
ALTER TABLE epg_programmes ADD COLUMN guide_kind TEXT; -- epg.classify(), before overrides
CREATE INDEX epg_programmes_key ON epg_programmes (show_key);
