ALTER TABLE twins ADD COLUMN IF NOT EXISTS owner_subject text;

CREATE INDEX IF NOT EXISTS twins_owner_created_idx
    ON twins (owner_subject, created_at DESC) WHERE owner_subject IS NOT NULL;
