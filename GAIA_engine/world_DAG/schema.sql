-- SPEC-SUBSYS-01-WKDAG: Production PostgreSQL 17 DDL for Layer 1 Epistemic DAG
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SEQUENCE IF NOT EXISTS dag_epoch_seq START 1 INCREMENT 1 NO CYCLE;

DO $$ BEGIN
    CREATE TYPE epistemic_status AS ENUM (
        'EXTERNAL_UNREPRODUCED',
        'OPEN_CONJECTURE',
        'REBASING',
        'VERIFIED_CLAIM',
        'FALSIFIED_PATH',
        'UNDERDETERMINED_STALLED',
        'SUPERSEDED',
        'RETRACTED'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE domain_vertical AS ENUM (
        'ML_AI_SYSTEMS',
        'PHYSICS_MATERIALS_CHEM',
        'COMP_BIO_WETLAB',
        'ALGORITHMS_DISTRIBUTED_SYS',
        'FORMAL_MATH_PROOFS',
        'OTHER_EMPIRICAL'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE artifact_kind AS ENUM (
        'FOUNDATIONAL_RUNTIME',
        'CODE_REPO',
        'CONTAINER_IMG',
        'PDF_MANUSCRIPT',
        'LATEX_SOURCE',
        'MODEL_WEIGHTS',
        'DATASET_SHARD',
        'SIMULATOR_KERNEL',
        'EXEC_TRACE',
        'PROOF_OBJECT',
        'PROTOCOL_DSL'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE edge_kind AS ENUM (
        'DERIVES_FROM',
        'SUPERSEDES',
        'DEPENDS_ON_ASSUMPTION',
        'INVALIDATED_BY',
        'REFINES',
        'COMPOSED_FROM',
        'ANALOGOUS_TO'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE TABLE IF NOT EXISTS topic_clusters (
    topic_id                   TEXT PRIMARY KEY,
    parent_topic_id            TEXT REFERENCES topic_clusters(topic_id),
    vertical                   domain_vertical NOT NULL,
    assigned_orchestrator_id   TEXT,
    human_boost_weight         DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (human_boost_weight >= 0.0),
    human_mute_mask            SMALLINT NOT NULL DEFAULT 1 CHECK (human_mute_mask IN (0, 1)),
    priority_potential         DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    saturation_score           DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_epoch              BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS vertical_fdr_epochs (
    vertical                   domain_vertical NOT NULL,
    fdr_epoch_num              INTEGER NOT NULL,
    alpha_global               DOUBLE PRECISION NOT NULL DEFAULT 0.01 CHECK (alpha_global > 0 AND alpha_global < 0.2),
    tests_conducted            INTEGER NOT NULL DEFAULT 0,
    max_tests_per_epoch        INTEGER NOT NULL DEFAULT 5000,
    discoveries_count          INTEGER NOT NULL DEFAULT 0,
    is_active                  BOOLEAN NOT NULL DEFAULT TRUE,
    started_epoch              BIGINT NOT NULL,
    closed_epoch               BIGINT,
    PRIMARY KEY (vertical, fdr_epoch_num)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_fdr_epoch_per_vertical
    ON vertical_fdr_epochs (vertical) WHERE is_active = TRUE;

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_hash              BYTEA PRIMARY KEY CHECK (octet_length(artifact_hash) = 32),
    kind                       artifact_kind NOT NULL,
    is_foundational_runtime    BOOLEAN NOT NULL DEFAULT FALSE,
    storage_uri                TEXT NOT NULL,
    lockfile_hash              BYTEA CHECK (lockfile_hash IS NULL OR octet_length(lockfile_hash) = 32),
    ast_footprint_manifest     JSONB NOT NULL DEFAULT '{}',
    source_layer0_repo_sha     TEXT,
    created_epoch              BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_direct_parents (
    child_hash                 BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    parent_hash                BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    PRIMARY KEY (child_hash, parent_hash),
    CHECK (child_hash <> parent_hash)
);

CREATE TABLE IF NOT EXISTS artifact_epistemic_ancestry (
    descendant_hash            BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    ancestor_hash              BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    min_depth                  INTEGER NOT NULL CHECK (min_depth >= 0),
    PRIMARY KEY (descendant_hash, ancestor_hash)
);
CREATE INDEX IF NOT EXISTS idx_artifact_ancestry_rev
    ON artifact_epistemic_ancestry (ancestor_hash, descendant_hash);

CREATE TABLE IF NOT EXISTS assumptions (
    assumption_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_hash             BYTEA UNIQUE NOT NULL CHECK (octet_length(canonical_hash) = 32),
    vertical                   domain_vertical NOT NULL,
    predicate_spec             JSONB NOT NULL,
    status                     TEXT NOT NULL CHECK (status IN ('HELD', 'RELAXED', 'FALSIFIED')),
    created_epoch              BIGINT NOT NULL,
    invalidated_epoch          BIGINT,
    invalidating_claim_id      UUID
);

CREATE TABLE IF NOT EXISTS evaluation_contracts (
    contract_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    vertical                   domain_vertical NOT NULL,
    contract_version           INTEGER NOT NULL DEFAULT 1,
    harness_image_digest       TEXT NOT NULL,
    subset_oracle_uri          TEXT NOT NULL,
    sealed_oracle_shard_ref    TEXT NOT NULL,
    oracle_root_artifact_hashes BYTEA[] NOT NULL,
    primary_metric_spec        JSONB NOT NULL,
    rope_delta_min             DOUBLE PRECISION NOT NULL CHECK (rope_delta_min >= 0.0),
    pareto_constraints         JSONB NOT NULL,
    invariants_spec            JSONB NOT NULL,
    holdout_queries_used       INTEGER NOT NULL DEFAULT 0 CHECK (holdout_queries_used >= 0),
    holdout_query_budget       INTEGER NOT NULL DEFAULT 250 CHECK (holdout_query_budget > 0),
    thresholdout_active        BOOLEAN NOT NULL DEFAULT FALSE,
    thresholdout_params        JSONB NOT NULL DEFAULT '{"T": 0.01, "sigma_dp": 0.0025}',
    contract_status            TEXT NOT NULL DEFAULT 'ACTIVE'
                               CHECK (contract_status IN ('ACTIVE', 'ORACLE_EXHAUSTED', 'DEPRECATED')),
    created_epoch              BIGINT NOT NULL,
    CHECK (holdout_queries_used <= holdout_query_budget)
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    topic_id                   TEXT NOT NULL REFERENCES topic_clusters(topic_id),
    vertical                   domain_vertical NOT NULL,
    status                     epistemic_status NOT NULL,
    contract_id                UUID NOT NULL REFERENCES evaluation_contracts(contract_id),
    target_baseline_id         UUID REFERENCES claims(claim_id),
    source_layer0_work_id      TEXT,
    source_span_ids            BYTEA[] NOT NULL DEFAULT '{}',
    artifact_hash              BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    manuscript_pdf_hash        BYTEA REFERENCES artifacts(artifact_hash),
    mechanism_canonical_key    BYTEA NOT NULL CHECK (octet_length(mechanism_canonical_key) = 32),
    bottleneck_vec             vector(768) NOT NULL,
    mechanism_vec              vector(768) NOT NULL,
    mechanism_spec             JSONB NOT NULL,
    ast_footprint_ops          JSONB NOT NULL DEFAULT '[]',
    assumption_hashes          BYTEA[] NOT NULL DEFAULT '{}',
    statistics                 JSONB NOT NULL,
    ablation_attribution       JSONB,
    failure_taxonomy           TEXT[] NOT NULL DEFAULT '{}',
    reopen_trigger_hashes      BYTEA[] NOT NULL DEFAULT '{}',
    dag_epoch_read             BIGINT NOT NULL,
    dag_epoch_commit           BIGINT NOT NULL,
    verifier_key_id            TEXT,
    verifier_signature         BYTEA,
    reproduction_divergence    DOUBLE PRECISION,
    CONSTRAINT chk_verified_requires_sig
        CHECK (status <> 'VERIFIED_CLAIM' OR (verifier_signature IS NOT NULL AND verifier_key_id IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_claims_topic_status ON claims (topic_id, status);
CREATE INDEX IF NOT EXISTS idx_claims_baseline_contract ON claims (target_baseline_id, contract_id, status);
CREATE INDEX IF NOT EXISTS idx_claims_mech_key ON claims (mechanism_canonical_key);
CREATE INDEX IF NOT EXISTS idx_claims_assumptions_gin ON claims USING GIN (assumption_hashes);
CREATE INDEX IF NOT EXISTS idx_claims_reopen_gin ON claims USING GIN (reopen_trigger_hashes)
    WHERE status = 'FALSIFIED_PATH';
CREATE INDEX IF NOT EXISTS idx_claims_bottleneck_hnsw ON claims USING hnsw (bottleneck_vec vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);
CREATE INDEX IF NOT EXISTS idx_claims_mechanism_hnsw ON claims USING hnsw (mechanism_vec vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id                     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    claim_id                   UUID NOT NULL REFERENCES claims(claim_id),
    contract_id                UUID NOT NULL REFERENCES evaluation_contracts(contract_id),
    stage                      TEXT NOT NULL CHECK (stage IN ('BASELINE_REPRO', 'SUBSET', 'FULL_SET', 'ABLATION', 'VERIFIER_SEALED', 'REBASE_H2H')),
    artifact_hash              BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    replicates_count           INTEGER NOT NULL CHECK (replicates_count > 0),
    signed_metric_series       JSONB NOT NULL,
    invariant_report           JSONB NOT NULL,
    resource_telemetry         JSONB NOT NULL,
    harness_signature          BYTEA NOT NULL,
    compute_cost_usd           DOUBLE PRECISION NOT NULL CHECK (compute_cost_usd >= 0.0),
    executed_epoch             BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS dag_edges (
    edge_id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    src_claim_id               UUID NOT NULL REFERENCES claims(claim_id),
    dst_claim_id               UUID NOT NULL REFERENCES claims(claim_id),
    kind                       edge_kind NOT NULL,
    metadata                   JSONB NOT NULL DEFAULT '{}',
    created_epoch              BIGINT NOT NULL,
    UNIQUE (src_claim_id, dst_claim_id, kind),
    CHECK (src_claim_id <> dst_claim_id)
);
CREATE INDEX IF NOT EXISTS idx_dag_edges_dst ON dag_edges (dst_claim_id, kind);
CREATE INDEX IF NOT EXISTS idx_dag_edges_src ON dag_edges (src_claim_id, kind);

CREATE TABLE IF NOT EXISTS lease_fencing_watermarks (
    lease_key                  BYTEA PRIMARY KEY CHECK (octet_length(lease_key) = 32),
    max_fencing_token          BIGINT NOT NULL,
    active_charter_id          TEXT NOT NULL,
    updated_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dag_epoch_outbox (
    dag_epoch                  BIGINT PRIMARY KEY,
    event_type                 TEXT NOT NULL,
    topic_id                   TEXT NOT NULL,
    payload                    JSONB NOT NULL,
    published                  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_outbox_unpublished ON dag_epoch_outbox (dag_epoch) WHERE published = FALSE;

CREATE OR REPLACE FUNCTION register_artifact_with_ancestry(
    p_hash BYTEA,
    p_kind artifact_kind,
    p_is_foundational BOOLEAN,
    p_uri TEXT,
    p_lockfile BYTEA,
    p_parents BYTEA[],
    p_epoch BIGINT
) RETURNS VOID AS $$
BEGIN
    INSERT INTO artifacts (artifact_hash, kind, is_foundational_runtime, storage_uri, lockfile_hash, created_epoch)
    VALUES (p_hash, p_kind, p_is_foundational, p_uri, p_lockfile, p_epoch)
    ON CONFLICT (artifact_hash) DO NOTHING;

    IF NOT p_is_foundational THEN
        INSERT INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth)
        VALUES (p_hash, p_hash, 0)
        ON CONFLICT DO NOTHING;

        IF array_length(p_parents, 1) IS NOT NULL THEN
            INSERT INTO artifact_direct_parents (child_hash, parent_hash)
            SELECT p_hash, unnest(p_parents)
            ON CONFLICT DO NOTHING;

            INSERT INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth)
            SELECT p_hash, aea.ancestor_hash, MIN(aea.min_depth + 1)
            FROM artifact_epistemic_ancestry aea
            JOIN artifacts art ON art.artifact_hash = aea.descendant_hash
            WHERE aea.descendant_hash = ANY(p_parents)
              AND art.is_foundational_runtime = FALSE
            GROUP BY aea.ancestor_hash
            ON CONFLICT (descendant_hash, ancestor_hash)
            DO UPDATE SET min_depth = LEAST(artifact_epistemic_ancestry.min_depth, EXCLUDED.min_depth);
        END IF;
    END IF;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION assert_oracle_independence(
    p_candidate_hash BYTEA,
    p_contract_id UUID
) RETURNS BOOLEAN AS $$
DECLARE
    v_oracle_roots BYTEA[];
    v_overlap_exists BOOLEAN;
BEGIN
    SELECT oracle_root_artifact_hashes INTO v_oracle_roots
    FROM evaluation_contracts WHERE contract_id = p_contract_id;

    SELECT EXISTS (
        SELECT 1
        FROM artifact_epistemic_ancestry cand_anc
        JOIN artifact_epistemic_ancestry orac_anc
          ON cand_anc.ancestor_hash = orac_anc.ancestor_hash
        WHERE cand_anc.descendant_hash = p_candidate_hash
          AND orac_anc.descendant_hash = ANY(v_oracle_roots)
    ) INTO v_overlap_exists;

    RETURN NOT v_overlap_exists;
END;
$$ LANGUAGE plpgsql STABLE;

CREATE OR REPLACE FUNCTION enforce_dag_acyclicity() RETURNS TRIGGER AS $$
DECLARE
    v_cycle_found BOOLEAN;
BEGIN
    IF NEW.kind IN ('DERIVES_FROM', 'SUPERSEDES') THEN
        WITH RECURSIVE reach(node_id, depth) AS (
            SELECT NEW.dst_claim_id, 1
            UNION ALL
            SELECT e.dst_claim_id, r.depth + 1
            FROM dag_edges e
            JOIN reach r ON e.src_claim_id = r.node_id
            WHERE e.kind IN ('DERIVES_FROM', 'SUPERSEDES')
              AND r.depth < 1000
        )
        SELECT EXISTS (SELECT 1 FROM reach WHERE node_id = NEW.src_claim_id)
        INTO v_cycle_found;

        IF v_cycle_found THEN
            RAISE EXCEPTION 'INVARIANT_I1_VIOLATION: Edge (% -> %, %) introduces a cycle',
                NEW.src_claim_id, NEW.dst_claim_id, NEW.kind;
        END IF;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_enforce_dag_acyclicity ON dag_edges;
CREATE TRIGGER trg_enforce_dag_acyclicity
BEFORE INSERT OR UPDATE ON dag_edges
FOR EACH ROW EXECUTE FUNCTION enforce_dag_acyclicity();
