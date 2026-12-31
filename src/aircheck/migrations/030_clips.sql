-- Clip Studio & ChatGPT Scene Assistant: chat sessions, messages, and clips.

CREATE TABLE clip_chat_sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    created_at  INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at  INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE clip_chat_messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES clip_chat_sessions(id)
                ON DELETE CASCADE,
    role        TEXT NOT NULL
                CHECK (role IN ('user', 'assistant', 'tool')),
    content     TEXT NOT NULL,
    meta        TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(meta)),
    created_at  INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX clip_messages_session
    ON clip_chat_messages(session_id, id);

CREATE TABLE clips (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    copy_id         INTEGER REFERENCES copies(id) ON DELETE SET NULL,
    session_id      INTEGER REFERENCES clip_chat_sessions(id)
                    ON DELETE SET NULL,
    source_title    TEXT NOT NULL,
    source_size     INTEGER NOT NULL,
    source_mtime_ns INTEGER NOT NULL,
    name            TEXT NOT NULL,
    start_ms        INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms          INTEGER NOT NULL,
    audio_pos       INTEGER NOT NULL DEFAULT 0 CHECK (audio_pos >= 0),
    aspect          TEXT NOT NULL DEFAULT '9:16'
                    CHECK (aspect IN ('9:16','4:5','1:1','16:9')),
    framing         TEXT NOT NULL DEFAULT 'blur'
                    CHECK (framing IN ('blur','crop','cinema')),
    crop_x          REAL NOT NULL DEFAULT 0.5
                    CHECK (crop_x BETWEEN 0 AND 1),
    fade_ms         INTEGER NOT NULL DEFAULT 150
                    CHECK (fade_ms BETWEEN 0 AND 1000),
    title_overlay   TEXT NOT NULL DEFAULT '',
    captions        TEXT NOT NULL DEFAULT '[]'
                    CHECK (json_valid(captions)),
    burn_captions   INTEGER NOT NULL DEFAULT 0
                    CHECK (burn_captions IN (0,1)),
    social_sq       TEXT NOT NULL DEFAULT '',
    social_en       TEXT NOT NULL DEFAULT '',
    hashtags        TEXT NOT NULL DEFAULT '',
    revision        INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    rendered_rev    INTEGER,
    output_size     INTEGER,
    render_job_id   INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
    speech_job_id   INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
    created_at      INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at      INTEGER NOT NULL DEFAULT (unixepoch()),
    CHECK (end_ms - start_ms BETWEEN 1000 AND 120000),
    CHECK (rendered_rev IS NULL OR rendered_rev <= revision)
);

CREATE INDEX clips_updated ON clips(updated_at DESC, id DESC);
CREATE INDEX clips_copy ON clips(copy_id);
CREATE INDEX clips_session ON clips(session_id);
