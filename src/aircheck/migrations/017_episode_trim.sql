-- Episode recordings go on the Trim page too (they used to skip it): every IPTV
-- episode copy so far still has its recording's padding.
UPDATE copies SET needs_trim = 1
WHERE source_kind = 'iptv'
  AND (needs_episode = 1 OR id IN (SELECT copy_id FROM copy_episodes));
