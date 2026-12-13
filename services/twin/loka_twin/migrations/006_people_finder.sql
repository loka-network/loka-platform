-- Durable People Finder searches, contacts/outreach threads, ranking preferences, and schedules.

CREATE TABLE IF NOT EXISTS twin_people_searches (
    search_id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    query TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'all',
    criteria_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    ranking_pref TEXT NOT NULL DEFAULT 'auto',
    providers_used JSONB NOT NULL DEFAULT '[]'::jsonb,
    matches_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_twin_people_searches_twin ON twin_people_searches (twin_id, created_at DESC);

CREATE TABLE IF NOT EXISTS twin_people_preferences (
    twin_id TEXT PRIMARY KEY,
    ranking_pref TEXT NOT NULL DEFAULT 'auto',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS twin_contacts (
    contact_id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    person_id TEXT NOT NULL,
    person_json JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft_ready',
    unread BOOLEAN NOT NULL DEFAULT FALSE,
    take_over BOOLEAN NOT NULL DEFAULT FALSE,
    policy TEXT NOT NULL DEFAULT 'draft_review',
    goal TEXT NOT NULL DEFAULT '',
    messages_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (twin_id, person_id)
);
CREATE INDEX IF NOT EXISTS idx_twin_contacts_twin ON twin_contacts (twin_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS twin_people_schedules (
    schedule_id TEXT PRIMARY KEY,
    twin_id TEXT NOT NULL,
    query TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'all',
    criteria_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    ranking_pref TEXT NOT NULL DEFAULT 'auto',
    cadence TEXT NOT NULL DEFAULT 'weekly',
    timezone TEXT NOT NULL DEFAULT 'UTC',
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    next_run_at TIMESTAMPTZ NOT NULL,
    last_run_at TIMESTAMPTZ,
    last_match_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_twin_people_schedules_due ON twin_people_schedules (enabled, next_run_at);
