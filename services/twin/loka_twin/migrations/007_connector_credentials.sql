-- Encrypted persistence for Twin connector credentials (Gmail IMAP/SMTP, GitHub, LinkedIn Unipile, X OAuth)
-- so container restarts never require re-entering tokens or app passwords.

CREATE TABLE IF NOT EXISTS twin_connector_credentials (
  twin_id      TEXT NOT NULL,
  scope        TEXT NOT NULL,
  account      TEXT NOT NULL DEFAULT '',
  config_enc   TEXT NOT NULL,
  synced_at    TIMESTAMPTZ,
  items        INTEGER NOT NULL DEFAULT 0,
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (twin_id, scope)
);
