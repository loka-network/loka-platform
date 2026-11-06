-- When not to speak, and in whose clock.
--
-- Replaces a daily count as the thing the user sets. Deciding *whether* a particular thought
-- is worth saying is the twin's job and it already does it from confidence and worth; the part
-- only the user knows is when they are asleep, in a meeting, or with their family. The count
-- survives as a fuse (twins.daily_speak_cap) and is no longer asked at registration: it exists
-- so that a model fault cannot push forty times in a day, not as a preference.
--
-- Idempotent and additive, like the others. A twin created before this has no quiet hours and
-- behaves exactly as it did.

-- [{"from": "22:00", "to": "09:00"}] — local wall-clock, may wrap past midnight, several
-- allowed. Stored as given rather than as UTC instants: "do not wake me at night" has to keep
-- meaning that after the clocks change and after the user flies somewhere.
ALTER TABLE twins ADD COLUMN IF NOT EXISTS quiet_hours JSONB NOT NULL DEFAULT '[]'::jsonb;

-- The IANA zone those wall-clock times are read in. Without it the server's UTC would silently
-- shift everyone's night by their offset, which is the kind of bug that only shows up as users
-- quietly turning notifications off.
ALTER TABLE twins ADD COLUMN IF NOT EXISTS timezone TEXT NOT NULL DEFAULT 'UTC';

COMMENT ON COLUMN twins.daily_speak_cap IS
    'A fuse, not a preference: the most it may say in a day whatever else it decides.';

-- Why a judgment was not said, as decided at the time.
--
-- It was recomputed on read from the confidence, which can only ever reconstruct one of the
-- reasons: a judgment held because the user was asleep, because the fuse had blown, or
-- because interrupting was not worth it all looked alike afterwards and were reported as
-- "not confident enough". The reason is shown to the user — it is what makes the silence
-- legible rather than indistinguishable from a crash — so it is a fact about that moment and
-- belongs in the row.
ALTER TABLE judgments ADD COLUMN IF NOT EXISTS silence_reason TEXT;
