-- IPTV providers are managed on the Sources page (an .env block is imported once).
-- The last connection test is kept with each provider.
ALTER TABLE iptv_sources ADD COLUMN kind TEXT NOT NULL DEFAULT 'm3u'
    CHECK (kind IN ('m3u'));
ALTER TABLE iptv_sources ADD COLUMN checked_at INTEGER;
ALTER TABLE iptv_sources ADD COLUMN check_ok INTEGER;
ALTER TABLE iptv_sources ADD COLUMN check_note TEXT;
ALTER TABLE iptv_sources ADD COLUMN expires_at INTEGER;
ALTER TABLE iptv_sources ADD COLUMN created_at INTEGER;
