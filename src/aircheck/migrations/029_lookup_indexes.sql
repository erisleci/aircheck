-- The archive looks up every film's posts, and the tracker every download's copy: both
-- read the whole table each time.
CREATE INDEX site_items_title ON site_items (title_id);
CREATE INDEX copies_source_ref ON copies (source_ref);
