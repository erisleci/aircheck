-- TV guide and recorder (docs/DESIGN.md, "EPG" and "Recorder").
--
-- channel_streams held one stream per channel and source, but a provider carries each
-- channel in several groups (FEMIJË, GOLD, VIP, SAT): all of them are failover streams.
DROP TABLE channel_streams;
CREATE TABLE channel_streams (
    id         INTEGER PRIMARY KEY,
    channel    TEXT    NOT NULL,           -- our channel key, e.g. cufo
    source_id  INTEGER NOT NULL REFERENCES iptv_sources (id) ON DELETE CASCADE,
    name       TEXT,                       -- stream label from the M3U playlist
    stream_url TEXT    NOT NULL,
    priority   INTEGER NOT NULL DEFAULT 1, -- lower is tried first
    UNIQUE (channel, source_id, stream_url)
);

-- The recording window (programme times plus padding), fixed when it is scheduled,
-- and what went wrong or what to know about the result.
ALTER TABLE recordings ADD COLUMN rec_start INTEGER;
ALTER TABLE recordings ADD COLUMN rec_end INTEGER;
ALTER TABLE recordings ADD COLUMN note TEXT;
CREATE INDEX recordings_status ON recordings (status, rec_start);
CREATE INDEX epg_programmes_channel ON epg_programmes (channel, start);
