-- Twin backend schema, v1.
--
-- The shape of this file is set by one sentence from the ontology service's grade.py, which
-- says the top grade reachable from an ontology alone is R2, and names what R3 additionally
-- needs:
--
--     that judgements were sealed before the fact, opened on the day, marked against what
--     happened, and that the count of commitments past their date with no mark against them
--     is zero.
--
-- An ontology can say who may seal; only a ledger can say whether anyone did. This is that
-- ledger. Every design choice below follows from it:
--
--   * judgments is append-only, enforced by a trigger rather than by convention, because a
--     seal that the operator can quietly edit is not a seal and the whole record is then worth
--     what our word is worth — which is the thing the seal exists to stop us having to ask for.
--   * a judgment is sealed whether or not it was ever said out loud. The ones held back are
--     predictions too, they settle the same way, and they are most of the calibration data
--     during the weeks when the twin is deliberately silent.
--   * raw observations are not here. They stay on the user's machine; what arrives is the few
--     hundred words of state_text that a judgment was actually made from.

-- ─────────────────────────────────────── twins ───────────────────────────────────────────

CREATE TABLE IF NOT EXISTS twins (
    twin_id          TEXT PRIMARY KEY,
    display_name     TEXT        NOT NULL,

    -- One secp256k1 key, two identities. nostr signs the record; the address receives.
    nostr_pubkey     TEXT        NOT NULL,
    npub             TEXT        NOT NULL,
    eth_address      TEXT        NOT NULL,
    chain_id         INTEGER,                              -- null in v1: no chain bound yet
    -- managed | mpc | self. The whitepaper forbids a plaintext private key in the front end,
    -- so this names who holds it; moving custody later is a value change, not a migration.
    key_custody      TEXT        NOT NULL DEFAULT 'managed',
    wallet_state     TEXT        NOT NULL DEFAULT 'created',  -- created | active

    -- The twin records but does not speak until this passes. Framed to the user as a trait
    -- ("let me watch for a fortnight first"), and it is also when calibration data accrues.
    cold_start_until TIMESTAMPTZ NOT NULL,
    daily_speak_cap  INTEGER     NOT NULL DEFAULT 3,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS twins_nostr_pubkey_key ON twins (nostr_pubkey);
CREATE UNIQUE INDEX IF NOT EXISTS twins_eth_address_key  ON twins (lower(eth_address));

-- ────────────────────────────────── authorisation ────────────────────────────────────────

-- "Logging in, granting data, and signing for assets are three different acts; registering
--  does not open data and does not permit transactions." Three acts, so three records — one
--  row per scope, each with its own moment of consent and its own revocation.
CREATE TABLE IF NOT EXISTS grants (
    twin_id    TEXT        NOT NULL REFERENCES twins (twin_id),
    scope      TEXT        NOT NULL,          -- work_dir | git | calendar | sign | ...
    granted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at TIMESTAMPTZ,
    PRIMARY KEY (twin_id, scope)
);

-- ────────────────────────────────── ontology ─────────────────────────────────────────────

-- The twin's own ontology: the roles it reasons through, the rules the user holds themselves
-- to, and the boundary of what it may do. Versioned and never updated in place, because a
-- judgment cites the version it was composed from and that citation has to stay resolvable.
--
-- Kept here rather than in the platform ontology service because the shapes differ: that
-- service models domains (concepts, relations, attributes, with a CΩ check over them), and a
-- twin ontology is four lists about one person. The lifecycle discipline is borrowed from it
-- — only a published version may compose a question — but the storage is not shared.
CREATE TABLE IF NOT EXISTS ontologies (
    twin_id     TEXT        NOT NULL REFERENCES twins (twin_id),
    version     INTEGER     NOT NULL,
    state       TEXT        NOT NULL DEFAULT 'published',   -- draft | published
    roles       JSONB       NOT NULL,
    rules       JSONB       NOT NULL,
    permissions JSONB       NOT NULL,
    -- guessed | user_edited. Which of these it is drives the whole interaction: the user never
    -- fills in a form, they correct a guess, and this column is how we know whether a given
    -- line is still ours or now theirs.
    source      TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (twin_id, version)
);

-- ────────────────────────────────── contexts ─────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS contexts (
    context_id  TEXT        PRIMARY KEY,
    twin_id     TEXT        NOT NULL REFERENCES twins (twin_id),
    -- The few hundred words a judgment is made from. Compressed on the user's machine; the
    -- diffs and file bodies it was computed from never leave it.
    state_text  TEXT        NOT NULL,
    -- Counted on device, not recalled by a model: {"edits_today": 7, "days_invested": 21, ...}
    -- This is why a twin does not forget. It is not remembering, it is reading a count.
    features    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    trigger     TEXT,                                       -- what made the observer report
    observed_at TIMESTAMPTZ NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS contexts_twin_observed ON contexts (twin_id, observed_at DESC);

-- ────────────────────────────────── judgments ────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS judgments (
    judgment_id      TEXT        PRIMARY KEY,
    twin_id          TEXT        NOT NULL REFERENCES twins (twin_id),
    context_id       TEXT        NOT NULL REFERENCES contexts (context_id),
    ontology_version INTEGER     NOT NULL,
    domain           TEXT        NOT NULL,   -- calibration is per domain, never global

    questions        JSONB       NOT NULL,   -- each carries `from`: which ontology row made it
    results          JSONB       NOT NULL,   -- what the model returned, before calibration

    conclusion       TEXT        NOT NULL,
    confidence_raw   REAL        NOT NULL,   -- what the model said
    confidence       REAL        NOT NULL,   -- after calibration; equal to raw while provisional
    confidence_state TEXT        NOT NULL,   -- calibrated | provisional

    -- "价值比较：{不介入基线, 预计改善, 资源成本, 打扰成本}" — without the counterfactual there
    -- is nothing to subtract from, and any later claim about what the twin saved is unfounded.
    baseline         JSONB,

    spoke            BOOLEAN     NOT NULL,
    tone             TEXT,                   -- assert | ask | silent
    utterance_text   TEXT,

    -- A content commitment with a random salt, per the whitepaper's public-verification note.
    -- The salt is what lets the sealed text stay private until it is revealed, while the hash
    -- still proves it was fixed beforehand.
    seal_hash        TEXT        NOT NULL,
    seal_salt        TEXT        NOT NULL,

    due_at           TIMESTAMPTZ,
    verify_by        TEXT,

    nostr_event_id   TEXT,                   -- filled when published (v2)
    onchain_tx       TEXT,                   -- filled if ever anchored (v3)

    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS judgments_twin_created ON judgments (twin_id, created_at DESC);
CREATE INDEX IF NOT EXISTS judgments_due          ON judgments (due_at) WHERE due_at IS NOT NULL;

-- The seal, enforced. A convention that says "we never update this table" is worth exactly as
-- much as the next person's memory of it.
CREATE OR REPLACE FUNCTION judgments_are_sealed() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'judgments is append-only: a sealed judgment cannot be % (id %)',
        lower(TG_OP), COALESCE(OLD.judgment_id, '?');
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS judgments_no_update ON judgments;
CREATE TRIGGER judgments_no_update
    BEFORE UPDATE OR DELETE ON judgments
    FOR EACH ROW EXECUTE FUNCTION judgments_are_sealed();

-- Publishing a judgment to nostr fills one column on a table that forbids updates, so the
-- pointer lives beside it instead. Same reason as above: the record must not become editable
-- in order to record that it was published.
CREATE TABLE IF NOT EXISTS judgment_anchors (
    judgment_id    TEXT        PRIMARY KEY REFERENCES judgments (judgment_id),
    nostr_event_id TEXT,
    relays         JSONB       NOT NULL DEFAULT '[]'::jsonb,
    onchain_tx     TEXT,
    anchored_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ────────────────────────────────── settlements ──────────────────────────────────────────

-- Two different things, deliberately in two columns:
--   outcome  did the check itself conclude      passed | needs_evidence | withdrawn
--   correct  did the prediction come true       true | false | null
-- A check that could not be run is never recorded as a miss. Reading "unevaluable" as "wrong"
-- would quietly manufacture calibration data out of our own failure to look.
CREATE TABLE IF NOT EXISTS settlements (
    judgment_id TEXT        PRIMARY KEY REFERENCES judgments (judgment_id),
    outcome     TEXT        NOT NULL,
    correct     BOOLEAN,
    evidence    TEXT,
    settled_by  TEXT        NOT NULL DEFAULT 'rule',   -- rule | user | model
    settled_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT settlements_outcome_valid
        CHECK (outcome IN ('passed', 'needs_evidence', 'withdrawn')),
    CONSTRAINT settlements_correct_only_when_passed
        CHECK ((outcome = 'passed') = (correct IS NOT NULL))
);

-- ────────────────────────────────── calibration ──────────────────────────────────────────

-- An isotonic fit of stated confidence against what actually happened, per twin and domain.
-- Stored rather than recomputed per request, and stamped with n_samples so a curve fitted on
-- eleven settlements is never mistaken for one fitted on three hundred.
CREATE TABLE IF NOT EXISTS calibration (
    twin_id   TEXT        NOT NULL REFERENCES twins (twin_id),
    domain    TEXT        NOT NULL,
    n_samples INTEGER     NOT NULL,
    curve     JSONB       NOT NULL,          -- [{"lo": .., "hi": .., "y": ..}, ...]
    ece       REAL,
    fitted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (twin_id, domain)
);

-- ────────────────────────────── emergent options ─────────────────────────────────────────

-- Options the model proposed itself (source ③). When one keeps winning, the twin asks whether
-- it has found a part of the person that the ontology does not yet name — which is how the
-- ontology grows without the user ever being shown a form.
CREATE TABLE IF NOT EXISTS emergent_options (
    twin_id          TEXT        NOT NULL REFERENCES twins (twin_id),
    option_text      TEXT        NOT NULL,
    hit_count        INTEGER     NOT NULL DEFAULT 0,
    first_seen       TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen        TIMESTAMPTZ NOT NULL DEFAULT now(),
    promoted_to_role TEXT,
    declined         BOOLEAN     NOT NULL DEFAULT FALSE,
    PRIMARY KEY (twin_id, option_text)
);

-- ────────────────────────────────── asks ─────────────────────────────────────────────────

-- The twin asking the user for something it cannot work out. One per day at most, always
-- answerable in one tap, always refusable — a refusal is itself recorded, so it stops asking.
CREATE TABLE IF NOT EXISTS asks (
    ask_id      TEXT        PRIMARY KEY,
    twin_id     TEXT        NOT NULL REFERENCES twins (twin_id),
    judgment_id TEXT        REFERENCES judgments (judgment_id),
    question    TEXT        NOT NULL,
    options     JSONB       NOT NULL,
    reason      TEXT        NOT NULL,       -- why it needs this, shown to the user
    answer      TEXT,
    answered_at TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS asks_twin_open ON asks (twin_id) WHERE answered_at IS NULL;

-- ────────────────────────────────── usage ledger ─────────────────────────────────────────

-- "预算先预留，按实际工作结算，未使用额度释放；输入与输出 token 分开计量."
-- Built now rather than later because it cannot be backfilled: a month of unmetered calls is
-- a month that no billing, and no claim about cost, can ever be reconstructed from.
CREATE TABLE IF NOT EXISTS usage_ledger (
    entry_id   TEXT        PRIMARY KEY,
    twin_id    TEXT        NOT NULL REFERENCES twins (twin_id),
    ref_id     TEXT,                         -- judgment_id, ask_id, learning id
    purpose    TEXT        NOT NULL,         -- judge | generate | settle
    provider   TEXT        NOT NULL,
    model      TEXT        NOT NULL,
    tokens_in  INTEGER     NOT NULL DEFAULT 0,
    tokens_out INTEGER     NOT NULL DEFAULT 0,
    unit_price NUMERIC(20, 10) NOT NULL DEFAULT 0,
    amount     NUMERIC(20, 10) NOT NULL DEFAULT 0,
    state      TEXT        NOT NULL DEFAULT 'settled',   -- reserved | settled | released
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS usage_twin_created ON usage_ledger (twin_id, created_at DESC);
