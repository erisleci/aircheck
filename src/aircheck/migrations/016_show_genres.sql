-- A show TMDB lists with no genres at all (Eckhart, 2000) was taken as not animated,
-- though the guide says "animacion". The guide decides now (kinds._animated); decide
-- those shows again on the next guide read.
DELETE FROM programme_kinds
WHERE kind = 'series' AND tv_animated = 0
  AND key IN (SELECT key FROM shows
              WHERE tmdb_id IS NOT NULL AND animated = 0 AND epg_animated = 1);

UPDATE shows SET resolved = 0
WHERE resolved = 1 AND tmdb_id IS NOT NULL AND animated = 0 AND epg_animated = 1
  AND key NOT IN (SELECT key FROM programme_kinds);
