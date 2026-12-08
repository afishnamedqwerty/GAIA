-- Subsystem 3: S3-SGHP PostgreSQL Persistence Schema
CREATE SCHEMA IF NOT EXISTS s3_sghp;

DO $$ BEGIN
    CREATE TYPE eprocess_family AS ENUM (
        'BETTING_ONS', 'SELF_NORMALIZED_SYMMETRIC', 'CATONI_HEAVY_TAIL',
        'QUANTILE_BETTING', 'DETERMINISTIC_KERNEL'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE shard_state AS ENUM (
        'ACTIVE_EXACT', 'ACTIVE_THRESHOLDOUT', 'ROTATING_PROVISIONING', 'EXHAUSTED_RETIRED'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE TABLE IF NOT EXISTS s3_sghp.fdr_vertical_ledgers (
    vertical                TEXT PRIMARY KEY,
    alpha_global            DOUBLE PRECISION NOT NULL DEFAULT 0.01,
    vertical_weight_w       DOUBLE PRECISION NOT NULL CHECK (vertical_weight_w > 0 AND vertical_weight_w <= 1.0),
    gamma_k0                INTEGER NOT NULL DEFAULT 50,
    gamma_norm_const        DOUBLE PRECISION NOT NULL DEFAULT 0.2512,
    next_test_index_k       BIGINT NOT NULL DEFAULT 1,
    verified_discoveries_r  BIGINT NOT NULL DEFAULT 0,
    retracted_count         BIGINT NOT NULL DEFAULT 0,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS s3_sghp.holdout_shard_budgets (
    shard_id                UUID PRIMARY KEY,
    contract_id             UUID NOT NULL,
    shard_state             shard_state NOT NULL DEFAULT 'ACTIVE_EXACT',
    sample_size_n           INTEGER NOT NULL CHECK (sample_size_n > 0),
    metric_width_w          DOUBLE PRECISION NOT NULL,
    tolerance_tau_gen       DOUBLE PRECISION NOT NULL DEFAULT 0.02,
    dp_sigma                DOUBLE PRECISION NOT NULL,
    dp_delta                DOUBLE PRECISION NOT NULL DEFAULT 1e-6,
    exact_query_limit       INTEGER NOT NULL,
    max_total_queries_m     INTEGER NOT NULL,
    max_dp_triggers_b       INTEGER NOT NULL,
    queries_used_m          INTEGER NOT NULL DEFAULT 0,
    dp_triggers_used_b      INTEGER NOT NULL DEFAULT 0,
    encrypted_gamma_offset  BYTEA NOT NULL,
    shard_fingerprint_hash  BYTEA NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    retired_at              TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS s3_sghp.eprocess_checkpoints (
    charter_id              UUID NOT NULL,
    stage                   TEXT NOT NULL CHECK (stage IN ('SUBSET', 'FULL_SET', 'ABLATION', 'VERIFIER')),
    component_key           TEXT NOT NULL DEFAULT 'PRIMARY',
    family                  eprocess_family NOT NULL,
    replicates_processed    INTEGER NOT NULL DEFAULT 0,
    log_e_efficacy          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    log_e_futility          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    running_cs_lower        DOUBLE PRECISION NOT NULL DEFAULT -1e300,
    running_cs_upper        DOUBLE PRECISION NOT NULL DEFAULT 1e300,
    prev_half_width         DOUBLE PRECISION,
    consecutive_stalls      INTEGER NOT NULL DEFAULT 0,
    predictable_state_json  JSONB NOT NULL,
    last_harness_sig        BYTEA NOT NULL,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (charter_id, stage, component_key)
);

CREATE TABLE IF NOT EXISTS s3_sghp.gate_verdict_audit_log (
    verdict_id              UUID PRIMARY KEY,
    charter_id              UUID NOT NULL,
    contract_id             UUID NOT NULL,
    shard_id                UUID REFERENCES s3_sghp.holdout_shard_budgets(shard_id),
    vertical                TEXT NOT NULL,
    stage                   TEXT NOT NULL,
    elond_test_index_k      BIGINT,
    elond_alpha_k           DOUBLE PRECISION,
    observed_e_value        DOUBLE PRECISION NOT NULL,
    cs_lower                DOUBLE PRECISION NOT NULL,
    cs_upper                DOUBLE PRECISION NOT NULL,
    ablation_attr_ratio     DOUBLE PRECISION,
    pareto_status           TEXT NOT NULL,
    verdict                 TEXT NOT NULL,
    verdict_reasons         TEXT[] NOT NULL,
    evoi_ratio              DOUBLE PRECISION,
    attestation_ed25519     BYTEA NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
