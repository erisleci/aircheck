-- Small settings changed from the app at run time, e.g. a one-night extension of the
-- download window ("download_window_until": a Unix time).
CREATE TABLE app_state (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);
