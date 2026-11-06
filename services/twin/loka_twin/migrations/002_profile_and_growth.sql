-- What registration now collects, and the retirement of the cold-start gate.
--
-- Idempotent like 001 and applied after it on every start. Additive only: the columns are
-- nullable with defaults, so a database holding twins created before this file keeps working
-- and those twins simply carry an empty profile.

-- The four registration screens, stored whole rather than spread across columns. It is read
-- as a unit when the twin's resident context is rebuilt, never queried field by field, and
-- the question bank it answers will change — a jsonb document survives that, a dozen columns
-- do not.
ALTER TABLE twins ADD COLUMN IF NOT EXISTS profile JSONB NOT NULL DEFAULT '{}'::jsonb;

-- The paragraph prepended to X on every judgment, materialised rather than rebuilt per call.
-- It is part of what the model saw, so it belongs next to the record of what the model said;
-- recomputing it from `profile` later would silently rewrite the history of every judgment
-- made before the generator changed.
ALTER TABLE twins ADD COLUMN IF NOT EXISTS resident_context TEXT NOT NULL DEFAULT '';

-- cold_start_until survives but no longer gates anything. It is the date the twin comes back
-- to confirm the ontology it guessed at registration. What it may *say* now follows from how
-- often it has been right or wrong (see loka_twin/growth.py), because a fortnight of silence
-- left a new user with an empty screen and threw away the period when asking teaches it most.
COMMENT ON COLUMN twins.cold_start_until IS
    'When to re-confirm the guessed ontology. Not a gate: speech is governed by growth stage.';

-- What an ask was about, beyond its text. A learning ask carries the option the model picked,
-- so that the user's answer can be marked against it rather than merely recorded: the point of
-- a new twin asking is that each answer settles a guess it would otherwise wait a month for.
ALTER TABLE asks ADD COLUMN IF NOT EXISTS meta JSONB NOT NULL DEFAULT '{}'::jsonb;
