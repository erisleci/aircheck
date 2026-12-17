-- Track whether a Telegram notification was already sent for a wanted watch airing.

ALTER TABLE watch_airings ADD COLUMN notified INTEGER NOT NULL DEFAULT 0;
