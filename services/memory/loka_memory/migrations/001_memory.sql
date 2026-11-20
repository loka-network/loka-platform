-- The memory layer's schema. Its own schema, beside the twin's tables rather than among them,
-- so the two can be split into separate services without a data migration: nothing here has a
-- foreign key into the twin's tables, only the twin_id they share.
--
-- Idempotent, like the twin's migrations: run in full on every start.

CREATE SCHEMA IF NOT EXISTS memory;

-- L0: what was said or read, exactly, append-only. said_at is when it was said, not when it
-- arrived -- an imported chat from 2023 is a 2023 memory.
CREATE TABLE IF NOT EXISTS memory.records (
    record_id  TEXT        PRIMARY KEY,
    twin_id    TEXT        NOT NULL,
    said_at    TIMESTAMPTZ NOT NULL,
    speaker    TEXT        NOT NULL,      -- owner | contact:<id> | twin | web
    channel    TEXT        NOT NULL,      -- chat | material | research | registration
    text       TEXT        NOT NULL,
    meta       JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS records_twin_said ON memory.records (twin_id, said_at DESC);

-- The sea. One row per thing it knows or knows it does not know.
CREATE TABLE IF NOT EXISTS memory.nodes (
    node_id           TEXT        PRIMARY KEY,
    twin_id           TEXT        NOT NULL,
    kind              TEXT        NOT NULL,
    label             TEXT        NOT NULL,
    norm_label        TEXT        NOT NULL,
    summary           TEXT        NOT NULL DEFAULT '',
    about             TEXT        NOT NULL DEFAULT 'owner',   -- owner | person:<node> | world
    origin            TEXT        NOT NULL,   -- owner_said | owner_material | research | inferred | system
    state             TEXT        NOT NULL,   -- candidate | active | dormant | archived (+ gap states)
    s                 REAL        NOT NULL DEFAULT 0.5,
    e                 REAL        NOT NULL DEFAULT 0.0,
    c                 REAL        NOT NULL DEFAULT 0.0,
    i                 REAL        NOT NULL DEFAULT 0.0,
    q                 REAL        NOT NULL DEFAULT 0.5,
    stability         REAL        NOT NULL DEFAULT 1.0,
    mentions          INTEGER     NOT NULL DEFAULT 0,
    access            REAL        NOT NULL DEFAULT 1.0,
    mastery           INTEGER,
    slot_key          TEXT,
    version           INTEGER     NOT NULL DEFAULT 1,
    superseded_by     TEXT,
    locked            BOOLEAN     NOT NULL DEFAULT false,
    sealed            BOOLEAN     NOT NULL DEFAULT false,
    region            TEXT,
    attrs             JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding         REAL[],
    ontology_version  TEXT        NOT NULL,
    last_mentioned_at TIMESTAMPTZ,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS nodes_twin_kind ON memory.nodes (twin_id, kind, state);
CREATE INDEX IF NOT EXISTS nodes_twin_label ON memory.nodes (twin_id, kind, norm_label);
CREATE INDEX IF NOT EXISTS nodes_twin_slot ON memory.nodes (twin_id, slot_key);

CREATE TABLE IF NOT EXISTS memory.edges (
    twin_id        TEXT        NOT NULL,
    src            TEXT        NOT NULL,
    dst            TEXT        NOT NULL,
    rel            TEXT        NOT NULL,
    weight         REAL        NOT NULL DEFAULT 0.3,
    co_activations INTEGER     NOT NULL DEFAULT 0,
    evidence_ids   JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (src, dst, rel)
);
CREATE INDEX IF NOT EXISTS edges_twin ON memory.edges (twin_id);

-- Why it believes a node: the words, what was observed from them, what was inferred.
CREATE TABLE IF NOT EXISTS memory.evidence (
    evidence_id TEXT        PRIMARY KEY,
    twin_id     TEXT        NOT NULL,
    node_id     TEXT        NOT NULL,
    level       TEXT        NOT NULL,      -- quote | observation | inference
    record_id   TEXT,
    source_url  TEXT,
    quote       TEXT        NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS evidence_node ON memory.evidence (node_id);

-- What one recall lit up, and what it chose. The sea's "live" view replays these.
CREATE TABLE IF NOT EXISTS memory.traces (
    trace_id         TEXT        PRIMARY KEY,
    twin_id          TEXT        NOT NULL,
    query            TEXT        NOT NULL,
    audience         TEXT        NOT NULL DEFAULT 'owner',
    lit              JSONB       NOT NULL DEFAULT '[]'::jsonb,
    chosen           JSONB       NOT NULL DEFAULT '[]'::jsonb,
    diagnosis        TEXT,
    ontology_version TEXT        NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS traces_twin ON memory.traces (twin_id, created_at DESC);

-- One per night: how the sea looked, for the growth replay and for rolling back a value.
CREATE TABLE IF NOT EXISTS memory.snapshots (
    twin_id    TEXT        NOT NULL,
    day        TEXT        NOT NULL,
    stats      JSONB       NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (twin_id, day)
);

-- Small per-twin state for the runtime: last consolidation, today's study budget, what it is
-- doing right now.
CREATE TABLE IF NOT EXISTS memory.state (
    twin_id TEXT  NOT NULL,
    key     TEXT  NOT NULL,
    value   JSONB NOT NULL,
    PRIMARY KEY (twin_id, key)
);
