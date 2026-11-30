-- The owner's answer to a rehearsal is sourced memory. The original prediction remains
-- in rehearsals, and the answer does not settle a prediction about a real outcome.
CREATE TABLE IF NOT EXISTS memory.decision_feedback (
    feedback_id  TEXT        PRIMARY KEY,
    twin_id      TEXT        NOT NULL,
    rehearsal_id TEXT        NOT NULL REFERENCES memory.rehearsals (rehearsal_id),
    choice       TEXT        NOT NULL,
    reason       TEXT        NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    withdrawn_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS active_feedback_per_rehearsal
    ON memory.decision_feedback (rehearsal_id) WHERE withdrawn_at IS NULL;
CREATE INDEX IF NOT EXISTS decision_feedback_twin
    ON memory.decision_feedback (twin_id, created_at DESC) WHERE withdrawn_at IS NULL;
