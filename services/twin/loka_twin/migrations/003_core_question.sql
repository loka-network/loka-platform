-- The one question a twin exists to answer, per person.
--
-- Until now the domain, the question that defines it and the sentence the twin would stand
-- behind were all constants: every twin asked "这件事做完会被用上吗？" and every conclusion
-- read "这件事做完不会被用上". That is one researcher's question. A founder deciding whether
-- to ship, a trader deciding whether to add, and someone deciding whether to leave a job are
-- not asking it, and a record filed under a domain that is not theirs cannot be read back as
-- a standing in anything.
--
-- Nullable with no default: a row without it falls back to the constant in composer.py, so
-- twins created before this file keep behaving exactly as they did.
ALTER TABLE ontologies ADD COLUMN IF NOT EXISTS core JSONB;

COMMENT ON COLUMN ontologies.core IS
    'domain / question / yes / no / conclusion — the closed question this twin is for.';
