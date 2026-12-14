-- 008_proactive_today.sql
-- Today AI-style proactive interaction: Morning/Evening Brief preferences + Semantic Follow-up Queue.

CREATE TABLE IF NOT EXISTS twin_proactive_settings (
    twin_id TEXT PRIMARY KEY,
    timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
    morning_brief_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    morning_hour INTEGER NOT NULL DEFAULT 9,
    evening_brief_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    evening_hour INTEGER NOT NULL DEFAULT 21,
    last_morning_date TEXT,
    last_evening_date TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS twin_followups (
    id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    title TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    due_at TIMESTAMPTZ NOT NULL,
    source TEXT NOT NULL DEFAULT 'chat',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_twin_followups_twin_status_due
    ON twin_followups (twin_id, status, due_at ASC);
