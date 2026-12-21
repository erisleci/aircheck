-- Voice actor recognition: per-copy diarized voice clusters, enrolled actor voiceprints,
-- per-copy actor predictions, and closed-set dub verifications.

CREATE TABLE voice_clusters (
    id          INTEGER PRIMARY KEY,
    copy_id     INTEGER NOT NULL REFERENCES copies (id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,            -- 'r34', 'campp'
    cluster_idx INTEGER NOT NULL,
    speech_s    REAL    NOT NULL,
    turn_count  INTEGER NOT NULL,
    mean_vad    REAL    NOT NULL DEFAULT 0.0,
    intra_cos   REAL    NOT NULL DEFAULT 0.0,
    embedding   BLOB    NOT NULL,            -- float32 L2-normalized vector
    clips_json  TEXT    NOT NULL DEFAULT '[]', -- JSON list of [start_s, end_s] representative clips
    created_at  INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (copy_id, model, cluster_idx)
);
CREATE INDEX voice_clusters_copy ON voice_clusters (copy_id, model);

CREATE TABLE voice_actors (
    id             INTEGER PRIMARY KEY,
    person_id      INTEGER NOT NULL REFERENCES ref_people (id) ON DELETE CASCADE,
    model          TEXT    NOT NULL,         -- 'ensemble', 'r34', 'campp'
    n_films        INTEGER NOT NULL,
    speech_s       REAL    NOT NULL DEFAULT 0.0,
    quality        REAL    NOT NULL DEFAULT 0.0,
    embedding      BLOB    NOT NULL,         -- float32 L2-normalized prototype
    asnorm_mu      REAL    NOT NULL DEFAULT 0.0,
    asnorm_sd      REAL    NOT NULL DEFAULT 1.0,
    sample_copy_id INTEGER REFERENCES copies (id) ON DELETE SET NULL,
    sample_start_s REAL,
    sample_end_s   REAL,
    updated_at     INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (person_id, model)
);
CREATE INDEX voice_actors_model ON voice_actors (model);

CREATE TABLE voice_predictions (
    id          INTEGER PRIMARY KEY,
    copy_id     INTEGER NOT NULL REFERENCES copies (id) ON DELETE CASCADE,
    person_id   INTEGER NOT NULL REFERENCES ref_people (id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,
    cluster_idx INTEGER NOT NULL,
    raw_score   REAL    NOT NULL,
    asnorm      REAL    NOT NULL,
    margin      REAL    NOT NULL,
    speech_s    REAL    NOT NULL,
    intra_cos   REAL    NOT NULL DEFAULT 0.0,
    prob        REAL    NOT NULL,            -- evidence-only calibrated P(present)
    status      TEXT    NOT NULL DEFAULT 'suggested'
                CHECK (status IN ('auto', 'suggested', 'accepted', 'rejected')),
    decided_at  INTEGER,
    created_at  INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (copy_id, person_id)
);
CREATE INDEX voice_predictions_status ON voice_predictions (status, prob DESC);
CREATE INDEX voice_predictions_copy ON voice_predictions (copy_id);

CREATE TABLE voice_dub_checks (
    id          INTEGER PRIMARY KEY,
    copy_id     INTEGER NOT NULL REFERENCES copies (id) ON DELETE CASCADE,
    dub_id      INTEGER NOT NULL REFERENCES ref_dubs (id) ON DELETE CASCADE,
    studio      TEXT,
    score       REAL    NOT NULL,
    matched_n   INTEGER NOT NULL,
    enrolled_n  INTEGER NOT NULL,
    cast_n      INTEGER NOT NULL,
    prob        REAL    NOT NULL,
    status      TEXT    NOT NULL DEFAULT 'suggested'
                CHECK (status IN ('suggested', 'accepted', 'rejected')),
    decided_at  INTEGER,
    created_at  INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (copy_id, dub_id)
);
CREATE INDEX voice_dub_checks_status ON voice_dub_checks (status, prob DESC);
