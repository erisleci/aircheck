-- Track copies transcoded/remuxed and uploaded to object storage for static publishing.

CREATE TABLE published_copies (
    copy_id           INTEGER PRIMARY KEY REFERENCES copies (id) ON DELETE CASCADE,
    r2_key            TEXT    NOT NULL,
    source_size       INTEGER NOT NULL,
    source_mtime_ns   INTEGER NOT NULL,
    strategy          TEXT    NOT NULL,
    output_sha256     TEXT    NOT NULL,
    output_size       INTEGER NOT NULL,
    output_width      INTEGER,
    output_height     INTEGER,
    output_duration_s REAL,
    uploaded_at       INTEGER NOT NULL DEFAULT (unixepoch())
);
