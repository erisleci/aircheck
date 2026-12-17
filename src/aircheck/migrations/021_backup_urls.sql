-- Other addresses of the same source, one per line (scheme://host[:port]). When the
-- main address doesn't answer, the same request is tried on each of these in turn.
ALTER TABLE iptv_sources ADD COLUMN backup_urls TEXT NOT NULL DEFAULT '';
