-- The dub to offer first when a film has several: a copies.dub_label of that film.
-- NULL leaves it to picture quality. A label outlives the copy: a better file gets a new row.

ALTER TABLE titles ADD COLUMN default_dub TEXT;
