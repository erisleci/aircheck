-- The length a site lists for a film, for ingest's health check.
ALTER TABLE site_items ADD COLUMN duration_s INTEGER;
