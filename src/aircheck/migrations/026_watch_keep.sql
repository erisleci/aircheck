-- Save on /watch while the film is still airing: keep it, whatever the wanted rule says,
-- and export it once it ends (not the part that has aired so far).
ALTER TABLE watch_airings ADD COLUMN keep_requested INTEGER NOT NULL DEFAULT 0;

-- Films wanted by hand although the rule (animated, older than the cutoff) says no.
-- They stop being wanted once a healthy copy is owned, like any other film.
CREATE TABLE want_anyway (
    title_id   INTEGER PRIMARY KEY REFERENCES titles (id) ON DELETE CASCADE,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);
