-- Film or series: a close call is marked unsure, announced once on Telegram and
-- listed on the Guide page until it is decided by hand (kinds.py).
ALTER TABLE programme_kinds ADD COLUMN unsure INTEGER NOT NULL DEFAULT 0;
ALTER TABLE programme_kinds ADD COLUMN notified_at INTEGER;
