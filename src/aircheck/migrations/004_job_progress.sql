-- What a running job is doing, for the download tracker. JSON, e.g. for a download:
-- {"stage": "downloading", "done": bytes, "total": bytes, "rate": bytes/s}; when it ends:
-- {"stage": "done", "result": "downloaded", "bytes": n, "seconds": s}.
ALTER TABLE jobs ADD COLUMN progress TEXT;
ALTER TABLE jobs ADD COLUMN started_at INTEGER;  -- when the last attempt began
