-- Subsystem 2: Coasean Control Plane Persistence Schema (PostgreSQL 17)
CREATE TABLE IF NOT EXISTS human_directives (
    directive_id            UUID PRIMARY KEY,
    operator_id             TEXT NOT NULL,
    target_node_id          TEXT NOT NULL,
    boost_weight            DOUBLE PRECISION NOT NULL CHECK (boost_weight >= 0.0),
    hard_mute               BOOLEAN NOT NULL DEFAULT FALSE,
    half_life_hours         INTEGER NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at              TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS orchestrator_registry (
    orchestrator_id         TEXT PRIMARY KEY,
    vertical                domain_vertical NOT NULL,
    state                   TEXT NOT NULL CHECK (state IN (
                                'ACTIVE', 'SPLIT_PENDING', 'SPLITTING',
                                'MERGE_PENDING', 'DRAINING', 'TERMINATED'
                            )),
    ownership_epoch         BIGINT NOT NULL DEFAULT 1,
    nig_mu                  DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    nig_kappa               DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    nig_alpha               DOUBLE PRECISION NOT NULL DEFAULT 2.0,
    nig_beta                DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    pid_scout_fraction      DOUBLE PRECISION NOT NULL DEFAULT 0.30,
    pid_integral_term       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pid_prev_queue_hours    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pid_prev_deriv_term     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    last_heartbeat_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS credit_ledger_entries (
    entry_id                BIGSERIAL PRIMARY KEY,
    control_epoch           BIGINT NOT NULL,
    account_id              TEXT NOT NULL,
    vertical                domain_vertical NOT NULL,
    entry_type              TEXT NOT NULL CHECK (entry_type IN (
                                'EPOCH_GRANT', 'EXPLORATION_FLOOR', 'CHARTER_RESERVE',
                                'EXECUTION_DEBIT', 'CHARTER_REFUND', 'SPLIT_TRANSFER'
                            )),
    delta_ncu               NUMERIC(18, 6) NOT NULL,
    reference_id            TEXT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_credit_account_epoch ON credit_ledger_entries (account_id, control_epoch);
