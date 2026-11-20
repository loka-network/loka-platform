-- Organisation ontology service, schema v1.
--
-- Its own tables in the same Postgres server the twin uses; nothing here references a twin
-- table, and nothing in the twin references these. Idempotent throughout: the whole file runs
-- on every start.

CREATE TABLE IF NOT EXISTS orgs (
    org_id      TEXT PRIMARY KEY,
    name        TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Bearer tokens. Only the hash is kept. ``department`` is 'org' for the administrator, else
-- the department code whose section the holder may edit.
CREATE TABLE IF NOT EXISTS org_tokens (
    token_hash  TEXT PRIMARY KEY,
    org_id      TEXT        NOT NULL REFERENCES orgs(org_id),
    department  TEXT        NOT NULL,
    label       TEXT        NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every version of an organisation's ontology, plus at most one draft being worked on.
-- A published row is frozen; a new version starts as a new draft.
CREATE TABLE IF NOT EXISTS org_ontologies (
    ontology_id   TEXT PRIMARY KEY,
    org_id        TEXT        NOT NULL REFERENCES orgs(org_id),
    state         TEXT        NOT NULL CHECK (state IN ('draft', 'published')),
    version       TEXT,
    revision      INTEGER     NOT NULL DEFAULT 1,
    yaml          TEXT        NOT NULL,
    source        TEXT        NOT NULL DEFAULT '',
    provenance    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    history       JSONB       NOT NULL DEFAULT '[]'::jsonb,
    based_on      TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at  TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS org_ontologies_one_draft
    ON org_ontologies (org_id) WHERE state = 'draft';
CREATE UNIQUE INDEX IF NOT EXISTS org_ontologies_version
    ON org_ontologies (org_id, version) WHERE version IS NOT NULL;

-- Frozen means frozen: a published row may not be edited or deleted, whatever the code does.
CREATE OR REPLACE FUNCTION org_ontologies_frozen() RETURNS trigger AS $$
BEGIN
    IF OLD.state = 'published' THEN
        RAISE EXCEPTION 'ontology % is published as % and frozen', OLD.ontology_id, OLD.version;
    END IF;
    RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS org_ontologies_frozen ON org_ontologies;
CREATE TRIGGER org_ontologies_frozen
    BEFORE UPDATE OR DELETE ON org_ontologies
    FOR EACH ROW EXECUTE FUNCTION org_ontologies_frozen();
