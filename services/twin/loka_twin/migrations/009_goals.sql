-- 009_goals.sql
-- What the person is working toward, and the steps to it.

CREATE TABLE IF NOT EXISTS twin_goals (
    id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    title TEXT NOT NULL,
    due DATE,
    steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_twin_goals_twin ON twin_goals (twin_id, status, created_at);
