-- Reference catalog data (known dubs, studios, casts): what dubs exist, with
-- their studio, voices and crew. Nothing here is downloaded; it describes films.

CREATE TABLE ref_titles (
    id             INTEGER PRIMARY KEY,
    source         TEXT    NOT NULL,           -- catalog source name
    page           TEXT    NOT NULL,           -- the page's file name: the key in the source
    url            TEXT,
    kind           TEXT    NOT NULL CHECK (kind IN ('movie', 'series')),
    animated       INTEGER NOT NULL DEFAULT 1,
    title_sq       TEXT,
    title_en       TEXT,
    original_title TEXT,
    year           INTEGER,
    runtime        TEXT,
    genres         TEXT,
    status         TEXT,                       -- licensed / unlicensed dub, as the site says
    categories     TEXT,                       -- JSON array
    trivia         TEXT,                       -- JSON array
    release_dates  TEXT,
    used_titles    TEXT,
    poster         TEXT,                       -- path under the source's folder
    title_id       INTEGER REFERENCES titles (id),
    match          TEXT    NOT NULL DEFAULT 'new'
                   CHECK (match IN ('new', 'matched', 'review', 'none', 'user', 'skipped')),
    candidates     TEXT,                       -- JSON, when match is review
    imported_at    INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (source, page)
);
CREATE INDEX ref_titles_title ON ref_titles (title_id);

CREATE TABLE ref_people (
    id     INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    page   TEXT NOT NULL,
    name   TEXT NOT NULL,
    photo  TEXT,                               -- path under the source's folder
    born   TEXT,
    UNIQUE (source, page)
);

CREATE TABLE ref_dubs (
    id            INTEGER PRIMARY KEY,
    ref_title_id  INTEGER NOT NULL REFERENCES ref_titles (id) ON DELETE CASCADE,
    position      INTEGER NOT NULL,
    name          TEXT,                        -- "Jess Discographic Dub"; NULL for a title's only dub
    studio        TEXT,
    studio_source TEXT CHECK (studio_source IN ('archive', 'cast')),  -- cast = inferred
    songs         TEXT                         -- JSON array
);
CREATE INDEX ref_dubs_title ON ref_dubs (ref_title_id);

CREATE TABLE ref_credits (
    id        INTEGER PRIMARY KEY,
    dub_id    INTEGER NOT NULL REFERENCES ref_dubs (id) ON DELETE CASCADE,
    position  INTEGER NOT NULL,
    kind      TEXT    NOT NULL CHECK (kind IN ('cast', 'crew')),
    person_id INTEGER REFERENCES ref_people (id),
    name      TEXT    NOT NULL,
    role      TEXT
);
CREATE INDEX ref_credits_dub ON ref_credits (dub_id, kind, position);
CREATE INDEX ref_credits_person ON ref_credits (person_id);
