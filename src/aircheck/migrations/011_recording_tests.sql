-- Test recordings: a short clip of a recording's channel taken ahead of time, to show
-- the stream works (and is the right channel) before the film airs.
CREATE TABLE recording_tests (
    id           INTEGER PRIMARY KEY,
    recording_id INTEGER REFERENCES recordings (id) ON DELETE CASCADE,
    channel      TEXT    NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'running', 'ok', 'failed')),
    requested_by TEXT    NOT NULL DEFAULT 'rule' CHECK (requested_by IN ('rule', 'user')),
    run_after    INTEGER NOT NULL DEFAULT (unixepoch()),
    started_at   INTEGER,
    finished_at  INTEGER,
    stream       TEXT,                     -- "AL: ÇUFO TV (tuner1)": the stream that worked
    note         TEXT,                     -- what was found, and the streams that failed
    clip_path    TEXT,                     -- NULL once the cleanup job removed it
    thumb_path   TEXT,
    created_at   INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX recording_tests_status ON recording_tests (status, run_after);
CREATE INDEX recording_tests_recording ON recording_tests (recording_id, id);
