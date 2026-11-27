-- Auto-trim and checks (docs/DESIGN.md "Auto-trim" and "Checks").

-- Each trim made by hand keeps the sound and small pictures around both of its cuts:
-- later recordings from the same channel (films) or of the same show (episodes) are
-- cut where the same idents, opening titles or credits play.
CREATE TABLE trim_edges (
    id          INTEGER PRIMARY KEY,
    copy_id     INTEGER REFERENCES copies (id) ON DELETE SET NULL,
    channel     TEXT    NOT NULL,
    show_id     INTEGER REFERENCES titles (id) ON DELETE CASCADE,  -- NULL: a film's
    kind        TEXT    NOT NULL CHECK (kind IN ('start', 'end')),
    cut_s       REAL    NOT NULL,   -- where the cut was, in the untrimmed file
    fp          BLOB    NOT NULL,   -- chromaprint of the sound around it
    fp_from     REAL    NOT NULL,   -- seconds from the cut to the first fp item (<= 0)
    frames      BLOB    NOT NULL,   -- grey 32x18 pictures, 5 a second
    frames_from REAL    NOT NULL,   -- seconds from the cut to the first picture (<= 0)
    created_at  INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX trim_edges_group ON trim_edges (channel, show_id, kind);

-- What auto-trim made of a recording: a trim it queued, or why it left it to you.
CREATE TABLE auto_trims (
    copy_id        INTEGER PRIMARY KEY REFERENCES copies (id) ON DELETE CASCADE,
    status         TEXT    NOT NULL CHECK (status IN ('applied', 'unsure', 'undone')),
    start_s        REAL,
    end_s          REAL,
    av_offset_s    REAL,   -- the picture runs this much later than the sound
    detail         TEXT,
    untrimmed_path TEXT,   -- in trash, for undo
    created_at     INTEGER NOT NULL DEFAULT (unixepoch())
);

-- The last check of a copy for faults the recording left in it.
CREATE TABLE copy_checks (
    copy_id        INTEGER PRIMARY KEY REFERENCES copies (id) ON DELETE CASCADE,
    checked_at     INTEGER NOT NULL DEFAULT (unixepoch()),
    problems       TEXT,   -- JSON list; [] when clean
    flagged_health TEXT    -- the copy's health before a check marked it suspect
);

-- Other airings of a copy's episode (repeats ingest put in trash/repeats/): a check
-- swaps one in when the copy has a fault the repeat doesn't.
CREATE TABLE copy_backups (
    copy_id  INTEGER NOT NULL REFERENCES copies (id) ON DELETE CASCADE,
    path     TEXT    NOT NULL,
    note     TEXT,
    added_at INTEGER NOT NULL DEFAULT (unixepoch()),
    PRIMARY KEY (copy_id, path)
);
