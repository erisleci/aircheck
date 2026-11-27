-- Files ingest could not match sit in unsorted/ with title_id NULL. They are the
-- review queue for files: keep what ingest knew and the matcher's candidates.
ALTER TABLE copies ADD COLUMN review TEXT;      -- JSON: {"hints": {...}, "candidates": [...]}
ALTER TABLE copies ADD COLUMN health_notes TEXT; -- JSON array of reasons, e.g. ["black for 130s"]
ALTER TABLE copies ADD COLUMN lang_check TEXT;   -- JSON: the language check's clips and verdict
