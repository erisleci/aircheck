-- Songs left in English are not the dub's actors: how Albanian and how English each voice
-- sounds (0..1, from Whisper). NULL until checked.
ALTER TABLE voice_clusters ADD COLUMN lang_sq REAL;
ALTER TABLE voice_clusters ADD COLUMN lang_en REAL;
