-- TikTok-ready preset and optional brand tag for Clip Studio.

ALTER TABLE clips
    ADD COLUMN tiktok_mode INTEGER NOT NULL DEFAULT 0
    CHECK (tiktok_mode IN (0, 1));

ALTER TABLE clips
    ADD COLUMN brand_tag TEXT NOT NULL DEFAULT '';
