-- Rehearsals: what the twin predicted the owner would do, before they did it.
--
-- Kept apart from the sea on purpose. A prediction is not a memory: nothing here is ever
-- recalled as something the owner said or did. Only a settled rehearsal has any effect, and
-- that effect is on how sure the twin is of the tendencies it reasoned from.

CREATE TABLE IF NOT EXISTS memory.rehearsals (
    rehearsal_id TEXT        PRIMARY KEY,
    twin_id      TEXT        NOT NULL,
    situation    TEXT        NOT NULL,
    about_node   TEXT,
    prediction   TEXT        NOT NULL,
    options      JSONB       NOT NULL DEFAULT '[]'::jsonb,
    confidence   REAL        NOT NULL,
    basis        JSONB       NOT NULL DEFAULT '[]'::jsonb,   -- node ids it reasoned from
    due_at       TIMESTAMPTZ,
    state        TEXT        NOT NULL DEFAULT 'open',        -- open | settled | expired
    outcome      TEXT,
    correct      BOOLEAN,
    settled_by   TEXT,                                       -- owner | conversation
    settled_at   TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS rehearsals_twin ON memory.rehearsals (twin_id, state, created_at DESC);
