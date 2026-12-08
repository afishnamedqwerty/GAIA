# Subsystem 1 Technical Project Specification: Universal Ingestion Engine & Two-Layer World Knowledge DAG

**Document ID:** `SPEC-SUBSYS-01-WKDAG`

**Scope:** Bulk and streaming ingestion of external academic corpora, repositories, and autonomous ScientistTwo artifacts; two-layer storage topology; bitemporal entity resolution; lazy frontier materialization; transactional Layer 1 epistemic DAG; distributed semantic claim-locking; optimistic MVCC commit and rebase protocol; counterfactual-safe context retrieval.

---

## 1. Architectural Formalism & System Invariants

Let the World Knowledge DAG be defined as a coupled two-tier structure $\mathcal{W} = (\mathcal{G}_0, \mathcal{G}_1, \Phi_{\text{mat}})$:

* **Layer 0 ($\mathcal{G}_0 = (V_0, E_0, \mathcal{B}_0)$):** An immutable, append-only, bitemporal bibliographic and artifact substrate holding raw works, citation edges, parsed full-text span trees, commit-pinned source repositories, and dense vector representations across $10^8$–$10^9$ works and $10^{10}$ edges.
* **Layer 1 ($\mathcal{G}_1 = (V_1, E_1, \mathcal{A}_1, \mathcal{C}_1, \mathcal{E})$):** A strongly consistent, MVCC-versioned transactional epistemic DAG indexed by monotonically increasing integer epoch $e \in \mathbb{N}^+$, storing structured scientific claims, explicit validity assumptions, executable evaluation contracts, content-addressed artifacts, empirical runs, and typed epistemic edges.
* **Lazy Materialization Operator ($\Phi_{\text{mat}}: \mathcal{G}_0 \times \mathcal{Q} \rightharpoonup \mathcal{G}_1$):** A bounded, on-demand projection that lifts high-priority Layer 0 works and repositories into Layer 1 baseline claims strictly when a topic frontier is activated, eliminating global LLM extraction bloat.

### Formal System Invariants (Traceability to Second-Order Hazards)

Every storage schema, database trigger, and RPC handler in Subsystem 1 enforces six non-negotiable invariants:

| ID | Invariant Name | Formal Condition | Mitigated Second-Order Hazard |
| --- | --- | --- | --- |
| **I1** | **Causal & Dominance Acyclicity** | Subgraph $G_{\text{lin}} = (V_{\text{claim}}, E_{\text{DERIVES\_FROM}} \cup E_{\text{SUPERSEDES}})$ is strictly a DAG at every epoch $e$. | Logical paradoxes and cyclic SOTA promotion loops. |
| **I2** | **Oracle Independence Invariant** | For any candidate artifact $h$ evaluated under contract $c$, let $\mathcal{A}_{\text{ep}}^*(x)$ be the transitive closure of non-foundational parent artifacts. Require $\mathcal{A}_{\text{ep}}^*(h) \cap \mathcal{A}_{\text{ep}}^*(\mathcal{O}_c) = \emptyset$. | Implicit epistemic cycles via pretrained surrogates or weights trained on target oracle traces. |
| **I3** | **Bitemporal Immutability** | Every Layer 0 record carries valid-time $[t_v^-, t_v^+)$ and transaction-time $[t_x^-, t_x^+)$; Layer 1 nodes bind exclusively to content-addressed SHA-256 digests and immutable span/commit hashes. | Bitemporal entity resolution drift, mutable Git branch heads, and re-parsed PDF span shifts. |
| **I4** | **Fenced Linearizable Ownership** | Every mutation under an `EXCLUSIVE_FINISHER` lease carries monotonic `fencing_token` $\tau$; PostgreSQL rejects any commit where $\tau \lt \tau_{\max}(\text{lease\_key})$ inside a `SERIALIZABLE` transaction. | Split-brain writes from GC-paused or network-partitioned workers after lease expiration. |
| **I5** | **Budgeted Holdout Conservation** | For every `EvaluationContract` $c$, `holdout_queries_used` $\le$ `holdout_query_budget` is enforced atomically at commit/verification time; exhausted contracts reject commits until shard rotation. | Adaptive holdout exhaustion and implicit overfitting of sealed verification oracles. |
| **I6** | **Assumption-Scoped Retrieval & Rebase** | Negative-evidence queries return only `FALSIFIED_PATH` nodes whose assumptions are subsets of active charter assumptions; concurrent SOTA updates trigger footprint orthogonality triage before aborting in-flight work. | Negative-evidence context poisoning and SOTA rebase thundering herds. |

### Physical Infrastructure Topology

| Plane | Component | Technology Stack | Consistency & Durability Model |
| --- | --- | --- | --- |
| **Layer 0 Lakehouse** | Canonical corpus tables, full-text ASTs, artifact blobs | Apache Iceberg v2 on S3/GCS (Parquet + Zstd) + Content-Addressed Object Store (CAS) | Immutable snapshots; snapshot-isolated batch reads |
| **Layer 0 Graph & Vector** | $10^{10}$-edge citation graph & dense retrieval | Memory-mapped CSR graph engine (Rust) + Distributed DiskANN/HNSW cluster (Qdrant/Milvus) | Eventually consistent with Layer 0 Iceberg snapshot watermarks |
| **Layer 1 Epistemic Store** | Transactional DAG, contracts, runs, ancestry closure | PostgreSQL 17 (partitioned) + `pgvector` (HNSW) + Transactional Outbox | ACID `SERIALIZABLE` MVCC; synchronous primary-standby replication |
| **Lease & Fencing Plane** | Semantic hypothesis locks, semaphores, fencing counters | etcd v3 cluster (5-node Raft) or FoundationDB | Strict linearizability (CP) |
| **Event Backbone** | Epoch deltas, ingestion streams, invalidation cascades | NATS JetStream or Apache Kafka (partitioned by `topic_id`) | At-least-once durable delivery; idempotent consumers keyed by `dag_epoch` |

---

## 2. Layer 0: Universal Ingestion Engine

### 2.1 Multi-Source Acquisition Connectors

The ingestion engine normalizes six heterogeneous source classes into a single canonical Intermediate Representation (`WorkRecord`, `SpanTree`, `RepoSnapshot`):

1. **OpenAlex Bulk & Daily Sync:** Ingests Works, Authors, Institutions, Concepts/Topics (4-level taxonomy: Domain $\to$ Field $\to$ Subfield $\to$ Topic), and citation arrays via S3 snapshot syncs and incremental cursor updates.
2. **Semantic Scholar Academic Graph & S2ORC:** Ingests structured citation contexts (intent labels: `methodology`, `background`, `result`), full-text parsed section trees, equations, and table extractions.
3. **Preprint & Biomedical Repositories (arXiv, bioRxiv, PubMed Central):** Pulls native LaTeX source bundles (preferred over PDF OCR to preserve mathematical fidelity) and JATS XML full text. PDF-only records pass through a deterministic pinned parser container (`GROBID + Nougat/Marker` pinned by OCI digest) to guarantee reproducible byte-span offsets.
4. **Executable Code & Artifact Repositories (GitHub, GitLab, Zenodo, Hugging Face):** Resolves paper-to-code links (Papers With Code, explicit URLs, DOI-minted Zenodo releases). Every repository is shallow-cloned at an immutable commit SHA (`repo_uri@commit_sha`), converted into a deterministic **Repository Merkle Digest** over normalized file paths and contents, parsed via Tree-sitter to extract symbol AST footprints, and scanned for dependency lockfiles (`pyproject.toml`, `environment.yml`, `Cargo.lock`, `lakefile.lean`).
5. **Autonomous ScientistTwo Outputs:** Upon a `VERIFIED_CLAIM` or `FALSIFIED_PATH` commit in Layer 1, an asynchronous projector writes the generated manuscript PDF, LaTeX source, locked code bundle, signed execution traces, and citation links back into Layer 0 Iceberg tables with `source_origin = 'AUTONOMOUS_SWARM'`, unifying human and autonomous literature under one queryable substrate.

### 2.2 Bitemporal Entity Resolution Algebra

To prevent silent ID drift when upstream aggregators merge duplicate records or issue version revisions, Layer 0 separates **raw source records** (`raw_records`) from **canonical works** (`canonical_works`) via an append-only equivalence-class union-find log (`entity_merges`).

**Deterministic Identifier Priority Lattice:**
Define total priority order over external identifiers:


$$\text{DOI}_{\text{norm}} \succ \text{arXiv}_{\text{base}+\text{ver}} \succ \text{PMCID} \succ \text{S2\_CorpusID} \succ \text{OpenAlex\_ID} \succ \text{TitleAuthorYear\_LSH}$$

* **Exact-Key Resolution:** Normalize DOIs (lowercase, strip resolver prefixes) and pin arXiv versions (`2609.19644v1` and `2609.19644v2` share a `work_family_id` while retaining distinct `canonical_work_id` digests so claims cite exact text versions).
* **Fuzzy Fallback Resolution:** Records lacking persistent identifiers are clustered using MinHash/LSH over normalized title trigrams + first-author surname phonetic key + publication year ($\pm 1$), confirmed by exact Jaccard similarity $\ge 0.90$ and SPECTER2 cosine similarity $\ge 0.94$.
* **Bitemporal Versioning Rule:** Every row in `canonical_works` and `entity_merges` carries:
* `valid_from`, `valid_to`: Publication/revision timeline in the real world.
* `tx_from`, `tx_to`: Ingestion transaction timestamp in Layer 0.
* When two previously distinct IDs $(w_a, w_b)$ merge at transaction time $t_x$, existing rows are **never deleted or overwritten**. Instead, a redirect record `(alias_id = w_b, target_id = w_a, tx_from = t_x)` is appended to `entity_merges`. Any Layer 1 claim citing `w_b` remains resolvable identically to its read-time snapshot while new queries transparently dereference to `w_a`.



**Deterministic Span Addressing:**
Every parsed paragraph, equation, algorithm block, or table in Layer 0 receives a content-addressed `span_id`:


$$\text{span\_id} = \text{SHA256}(\text{work\_content\_digest} \parallel \text{parser\_oci\_digest} \parallel \text{section\_path} \parallel \text{byte\_start} \parallel \text{byte\_end})$$

### 2.3 Iceberg Physical Layout, Dual Embeddings & CSR Citation Engine

* **Apache Iceberg Table Partitioning:**
* `layer0.canonical_works`: Partitioned by `(openalex_domain_id, bucket(64, pub_year))`; Z-ordered by `(openalex_topic_id, canonical_work_id)`.
* `layer0.parsed_spans`: Partitioned by `bucket(256, canonical_work_id)` for fast single-work retrieval during lazy materialization.
* `layer0.repo_snapshots`: Partitioned by `primary_language`; stores Tree-sitter symbol manifests and content-addressed tarball pointers.


* **Dual-Space Embedding Pipeline:**
* `bib_vec` (768-dim, SPECTER2 / SciNCL): Computed over `title + abstract + methodology_summary` for semantic literature search and cross-vertical analogy discovery.
* `code_mech_vec` (768-dim): Computed over extracted AST method signatures and algorithmic pseudocode for structural mechanism matching across repos.


* **Memory-Mapped CSR Citation Engine:** Every 6 hours, a Spark/Ray compaction job builds an immutable CSR binary (`indptr: uint64[]`, `indices: uint32[]`, `edge_flags: uint8[]` encoding citation intent) from Iceberg citation edges, memory-mapped onto high-RAM graph servers. Supports sub-10 ms 2-hop neighborhood expansion and rapid sparse matrix-vector multiplication for Subsystem 2's Personalized PageRank field $\Phi(v, t)$.

### 2.4 Lazy Frontier Materializer (Layer 0 $\to$ Layer 1 Bridge)

External literature is **not** assumed to be empirically reproducible or cleanly containerized. When Subsystem 2 raises a `TopicCluster`'s priority potential $\Phi(v, t) \ge \Phi_{\text{act}}$ (or a human explicitly injects seed works), the Lazy Materializer executes a bounded 4-stage pipeline:

1. **Frontier Selection:** Queries Layer 0 CSR + vector index for the top-$N$ high-centrality, code-backed or formal-proof-backed works in the target `TopicCluster` not yet linked to a Layer 1 `Claim`.
2. **Structured Extraction:** Runs a constrained JSON-schema extractor over pinned Layer 0 `span_id`s and repository AST manifests to synthesize:
* Candidate baseline `Claim` (`mechanism_spec`, reported metrics, `source_work_id`, `source_span_ids[]`).
* Explicit `Assumption` predicates (hardware precision, dataset regime, physical/biological conditions).
* Draft `EvaluationContract` (metric direction, scale, initial ROPE $\delta_{\min}$ heuristic, invariant checklist, lockfile reference).


3. **Artifact Pinning & Oracle Scrubbing:** Archives the pinned Git commit snapshot into CAS as an `Artifact` (`CODE_REPO`) and verifies its `lockfile_hash`. Ensures any dataset/simulator referenced as the `EvaluationContract` oracle has zero overlap with the candidate repo's training/model artifacts.
4. **Epistemic Staging (`EXTERNAL_UNREPRODUCED`):** Commits the materialized baseline into Layer 1 with status `EXTERNAL_UNREPRODUCED` (never directly `VERIFIED_CLAIM`). Before any ScientistTwo Scout can branch hypotheses off an external paper, an automated **Baseline Reproduction Job** runs the repo inside Subsystem 5's Execution Harness:
* If reproduced within tolerance $\to$ promoted to `VERIFIED_CLAIM` (eligible parent baseline).
* If reproduction fails $\to$ transitioned to `FALSIFIED_PATH` (`failure_taxonomy = ['EXTERNAL_REPRODUCTION_FAILURE']`), preventing the entire swarm from building recursive castles on broken academic code.



---

## 3. Layer 1: Transactional Epistemic DAG Specification

### 3.1 Complete Production PostgreSQL 17 DDL

The Layer 1 schema enforces bitemporality, MVCC epoch sequencing, per-vertical alpha-wealth isolation, holdout budget accounting, $\mathcal{O}(1)$ Oracle Independence verification via an incremental ancestry closure table, and cryptographic verifier attestation.

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Monotonic global DAG epoch governing Snapshot Isolation & CDC ordering
CREATE SEQUENCE dag_epoch_seq START 1 INCREMENT 1 NO CYCLE;

CREATE TYPE epistemic_status AS ENUM (
    'EXTERNAL_UNREPRODUCED',   -- Materialized from Layer 0; awaiting harness baseline reproduction
    'OPEN_CONJECTURE',         -- Active INCONCLUSIVE hypothesis in staging partition
    'REBASING',                -- Held awaiting Head-to-Head Rebase against newer SOTA
    'VERIFIED_CLAIM',          -- Canonical PASS (signed by Zero-Context Independent Verifier)
    'FALSIFIED_PATH',          -- Isolated negative evidence (FAIL)
    'UNDERDETERMINED_STALLED', -- Evicted via Refinement TTL / variance contraction / EVOI cutoff
    'SUPERSEDED',              -- Previously VERIFIED_CLAIM, now Pareto-dominated under same contract
    'RETRACTED'                -- Invalidated via post-hoc audit or corrupted oracle discovery
);

CREATE TYPE domain_vertical AS ENUM (
    'ML_AI_SYSTEMS',
    'PHYSICS_MATERIALS_CHEM',
    'COMP_BIO_WETLAB',
    'ALGORITHMS_DISTRIBUTED_SYS',
    'FORMAL_MATH_PROOFS',
    'OTHER_EMPIRICAL'
);

CREATE TYPE artifact_kind AS ENUM (
    'FOUNDATIONAL_RUNTIME',    -- Whitelisted base OS/CUDA/compiler images (excluded from I2)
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

CREATE TYPE edge_kind AS ENUM (
    'DERIVES_FROM',            -- Causal research lineage (STRICTLY ACYCLIC)
    'SUPERSEDES',              -- Pareto dominance under same contract (STRICTLY ACYCLIC)
    'DEPENDS_ON_ASSUMPTION',   -- Explicit validity boundary link
    'INVALIDATED_BY',          -- Reopens FALSIFIED_PATH when witness breaks precondition
    'REFINES',                 -- Iterative refinement chain inside staging partition
    'COMPOSED_FROM',           -- Compositional merge of orthogonal verified claims
    'ANALOGOUS_TO'             -- Cross-vertical structural transfer edge
);

-- ============================================================================
-- 1. TOPIC CLUSTERS & VERTICAL-PARTITIONED ONLINE FDR STATE
-- ============================================================================
CREATE TABLE topic_clusters (
    topic_id                   TEXT PRIMARY KEY,          -- OpenAlex ID or spectral-split ID
    parent_topic_id            TEXT REFERENCES topic_clusters(topic_id),
    vertical                   domain_vertical NOT NULL,
    assigned_orchestrator_id   TEXT,
    human_boost_weight         DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (human_boost_weight >= 0.0),
    human_mute_mask            SMALLINT NOT NULL DEFAULT 1 CHECK (human_mute_mask IN (0, 1)),
    priority_potential         DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    saturation_score           DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_epoch              BIGINT NOT NULL DEFAULT 0
);

-- Prevents Cross-Vertical Alpha-Wealth Starvation (Hazard #3)
CREATE TABLE vertical_fdr_epochs (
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
CREATE UNIQUE INDEX idx_one_active_fdr_epoch_per_vertical
    ON vertical_fdr_epochs (vertical) WHERE is_active = TRUE;

-- ============================================================================
-- 2. CONTENT-ADDRESSED ARTIFACTS & INCREMENTAL TRANSITIVE CLOSURE (INVARIANT I2)
-- ============================================================================
CREATE TABLE artifacts (
    artifact_hash              BYTEA PRIMARY KEY CHECK (octet_length(artifact_hash) = 32), -- SHA-256
    kind                       artifact_kind NOT NULL,
    is_foundational_runtime    BOOLEAN NOT NULL DEFAULT FALSE, -- Excluded from epistemic cycle checks
    storage_uri                TEXT NOT NULL,
    lockfile_hash              BYTEA CHECK (lockfile_hash IS NULL OR octet_length(lockfile_hash) = 32),
    ast_footprint_manifest     JSONB NOT NULL DEFAULT '{}',    -- {files, symbols, interfaces}
    source_layer0_repo_sha     TEXT,
    created_epoch              BIGINT NOT NULL
);

CREATE TABLE artifact_direct_parents (
    child_hash                 BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    parent_hash                BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    PRIMARY KEY (child_hash, parent_hash),
    CHECK (child_hash <> parent_hash)
);

-- Materialized transitive closure of non-foundational epistemic artifacts
-- Guarantees O(1) indexed check for Invariant I2 (Oracle Independence)
CREATE TABLE artifact_epistemic_ancestry (
    descendant_hash            BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    ancestor_hash              BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    min_depth                  INTEGER NOT NULL CHECK (min_depth >= 0),
    PRIMARY KEY (descendant_hash, ancestor_hash)
);
CREATE INDEX idx_artifact_ancestry_rev ON artifact_epistemic_ancestry (ancestor_hash, descendant_hash);

-- ============================================================================
-- 3. ASSUMPTIONS & EVALUATION CONTRACTS (INVARIANT I5)
-- ============================================================================
CREATE TABLE assumptions (
    assumption_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    canonical_hash             BYTEA UNIQUE NOT NULL CHECK (octet_length(canonical_hash) = 32),
    vertical                   domain_vertical NOT NULL,
    predicate_spec             JSONB NOT NULL,            -- Canonical sorted predicate AST
    status                     TEXT NOT NULL CHECK (status IN ('HELD', 'RELAXED', 'FALSIFIED')),
    created_epoch              BIGINT NOT NULL,
    invalidated_epoch          BIGINT,
    invalidating_claim_id      UUID
);

CREATE TABLE evaluation_contracts (
    contract_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    vertical                   domain_vertical NOT NULL,
    contract_version           INTEGER NOT NULL DEFAULT 1,
    harness_image_digest       TEXT NOT NULL,             -- Immutable OCI sha256 digest
    subset_oracle_uri          TEXT NOT NULL,
    -- Resolved ONLY inside Zero-Context Independent Verifier trust boundary
    sealed_oracle_shard_ref    TEXT NOT NULL,
    -- Direct artifact hashes comprising the oracle (datasets, simulators, reference kernels)
    oracle_root_artifact_hashes BYTEA[] NOT NULL,
    primary_metric_spec        JSONB NOT NULL,            -- {name, direction, bounded, min, max}
    rope_delta_min             DOUBLE PRECISION NOT NULL CHECK (rope_delta_min >= 0.0),
    pareto_constraints         JSONB NOT NULL,            -- Hard resource ceilings
    invariants_spec            JSONB NOT NULL,            -- Domain physical/formal/leakage predicates
    -- Adaptive Holdout Exhaustion Defense (Hazard #2 / Invariant I5)
    holdout_queries_used       INTEGER NOT NULL DEFAULT 0 CHECK (holdout_queries_used >= 0),
    holdout_query_budget       INTEGER NOT NULL DEFAULT 250 CHECK (holdout_query_budget > 0),
    thresholdout_active        BOOLEAN NOT NULL DEFAULT FALSE,
    thresholdout_params        JSONB NOT NULL DEFAULT '{"T": 0.01, "sigma_dp": 0.0025}',
    contract_status            TEXT NOT NULL DEFAULT 'ACTIVE'
                               CHECK (contract_status IN ('ACTIVE', 'ORACLE_EXHAUSTED', 'DEPRECATED')),
    created_epoch              BIGINT NOT NULL,
    CHECK (holdout_queries_used <= holdout_query_budget)
);

-- ============================================================================
-- 4. CLAIMS, EXPERIMENT RUNS & TYPED DAG EDGES
-- ============================================================================
CREATE TABLE claims (
    claim_id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    topic_id                   TEXT NOT NULL REFERENCES topic_clusters(topic_id),
    vertical                   domain_vertical NOT NULL,
    status                     epistemic_status NOT NULL,
    contract_id                UUID NOT NULL REFERENCES evaluation_contracts(contract_id),
    target_baseline_id         UUID REFERENCES claims(claim_id),
    -- Layer 0 bitemporal provenance
    source_layer0_work_id      TEXT,
    source_span_ids            BYTEA[] NOT NULL DEFAULT '{}',
    -- Content-addressed execution bundle
    artifact_hash              BYTEA NOT NULL REFERENCES artifacts(artifact_hash),
    manuscript_pdf_hash        BYTEA REFERENCES artifacts(artifact_hash),
    -- 3-Tier Anti-Duplication & Footprints
    mechanism_canonical_key    BYTEA NOT NULL CHECK (octet_length(mechanism_canonical_key) = 32),
    bottleneck_vec             vector(768) NOT NULL,
    mechanism_vec              vector(768) NOT NULL,
    mechanism_spec             JSONB NOT NULL,
    ast_footprint_ops          JSONB NOT NULL DEFAULT '[]', -- Structured component/symbol targets
    -- Explicit assumption snapshot for O(1) subset filtering (Hazard #4 / Invariant I6)
    assumption_hashes          BYTEA[] NOT NULL DEFAULT '{}',
    -- Statistical & Ablation Proof
    statistics                 JSONB NOT NULL,            -- {e_value, cs_lo, cs_hi, mean_delta, n_rep, alpha_k}
    ablation_attribution       JSONB,
    failure_taxonomy           TEXT[] NOT NULL DEFAULT '{}',
    reopen_trigger_hashes      BYTEA[] NOT NULL DEFAULT '{}',
    -- MVCC & Cryptographic Verification
    dag_epoch_read             BIGINT NOT NULL,
    dag_epoch_commit           BIGINT NOT NULL,
    verifier_key_id            TEXT,
    verifier_signature         BYTEA,
    reproduction_divergence    DOUBLE PRECISION,
    CONSTRAINT chk_verified_requires_sig
        CHECK (status <> 'VERIFIED_CLAIM' OR (verifier_signature IS NOT NULL AND verifier_key_id IS NOT NULL))
);

CREATE INDEX idx_claims_topic_status ON claims (topic_id, status);
CREATE INDEX idx_claims_baseline_contract ON claims (target_baseline_id, contract_id, status);
CREATE INDEX idx_claims_mech_key ON claims (mechanism_canonical_key);
CREATE INDEX idx_claims_assumptions_gin ON claims USING GIN (assumption_hashes);
CREATE INDEX idx_claims_reopen_gin ON claims USING GIN (reopen_trigger_hashes)
    WHERE status = 'FALSIFIED_PATH';
CREATE INDEX idx_claims_bottleneck_hnsw ON claims USING hnsw (bottleneck_vec vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);
CREATE INDEX idx_claims_mechanism_hnsw ON claims USING hnsw (mechanism_vec vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);

CREATE TABLE experiment_runs (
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

CREATE TABLE dag_edges (
    edge_id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    src_claim_id               UUID NOT NULL REFERENCES claims(claim_id),
    dst_claim_id               UUID NOT NULL REFERENCES claims(claim_id),
    kind                       edge_kind NOT NULL,
    metadata                   JSONB NOT NULL DEFAULT '{}',
    created_epoch              BIGINT NOT NULL,
    UNIQUE (src_claim_id, dst_claim_id, kind),
    CHECK (src_claim_id <> dst_claim_id)
);
CREATE INDEX idx_dag_edges_dst ON dag_edges (dst_claim_id, kind);
CREATE INDEX idx_dag_edges_src ON dag_edges (src_claim_id, kind);

-- ============================================================================
-- 5. FENCING TOKEN WATERMARKS (INVARIANT I4) & TRANSACTIONAL OUTBOX
-- ============================================================================
CREATE TABLE lease_fencing_watermarks (
    lease_key                  BYTEA PRIMARY KEY CHECK (octet_length(lease_key) = 32),
    max_fencing_token          BIGINT NOT NULL,
    active_charter_id          TEXT NOT NULL,
    updated_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE dag_epoch_outbox (
    dag_epoch                  BIGINT PRIMARY KEY,
    event_type                 TEXT NOT NULL,             -- CLAIM_VERIFIED, PATH_FALSIFIED, ASSUMPTION_INVALIDATED, etc.
    topic_id                   TEXT NOT NULL,
    payload                    JSONB NOT NULL,
    published                  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_outbox_unpublished ON dag_epoch_outbox (dag_epoch) WHERE published = FALSE;

```

### 3.2 Mandatory Database-Enforced Invariant Functions

**1. Incremental Artifact Ancestry Maintenance & Invariant I2 Check:**
Whenever a new non-foundational `Artifact` is registered, its transitive closure is maintained atomically. Checking Oracle Independence for candidate `h` against contract `c` becomes a single sub-millisecond indexed join.

```sql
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
        -- Reflexive closure node (depth 0)
        INSERT INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth)
        VALUES (p_hash, p_hash, 0)
        ON CONFLICT DO NOTHING;

        -- Direct parent edges + transitive closure propagation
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

-- Invariant I2 Verifier: Must return TRUE (zero intersection)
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

```

**2. Invariant I1 Acyclicity Trigger (Causal & Dominance Subgraph):**

```sql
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

CREATE TRIGGER trg_enforce_dag_acyclicity
BEFORE INSERT OR UPDATE ON dag_edges
FOR EACH ROW EXECUTE FUNCTION enforce_dag_acyclicity();

```

---

## 4. Distributed Claim-Locking & Optimistic MVCC Commit Protocol

### 4.1 etcd Keyspace & Linearizable Lease State Machine

All active exploration locks live in a 5-node etcd v3 cluster. A monotonic `fencing_token` is derived directly from etcd's Raft-replicated `ModRevision` on key creation, eliminating external clock dependencies.

**Keyspace Layout:**

* `/swarm/scouts/{baseline_id}/{contract_id}/{charter_id}` — Ephemeral key bound to a 600-second etcd Lease (renewed every 60 s via keepalive stream). Count of keys under prefix enforces the `SHARED_SCOUT` concurrency cap $K_{\max}$ atomically via etcd `Txn` compare-and-swap (`Count(prefix) < K_max`).
* `/swarm/finisher/{lease_key}` — Mutual exclusion lock where `lease_key = SHA256(baseline_id || contract_id || mechanism_cluster_id)`. Bound to a 1,200-second etcd Lease with hard wall-clock ceiling $T_{\max}$. Acquiring succeeds iff `CreateRevision == 0`; the returned `ModRevision` becomes `fencing_token`.
* `/swarm/reopen/{falsified_claim_id}` — Mutual exclusion lock permitting reopening of a `FALSIFIED_PATH`. Acquisition requires passing a pre-validated **Witness Proof** `(witness_claim_or_assumption_id, witness_dag_epoch)` verified against PostgreSQL:

$$\text{witness.dag\_epoch\_commit} \gt \text{failed.dag\_epoch\_commit} \quad \land \quad \text{witness.canonical\_hash} \in \text{failed.reopen\_trigger\_hashes}$$



**Split-Brain Protection (Fencing Token Enforcement):**
Even if an etcd lease expires while a Finisher worker is paused (e.g., network partition or OOM stall) and a new worker acquires the lock with $\tau_2 \gt \tau_1$, the stale worker cannot corrupt Layer 1. Upon Finisher lease acquisition, the Lease Manager synchronously writes `(lease_key, max_fencing_token = tau_2)` into PostgreSQL `lease_fencing_watermarks`. Every commit transaction asserts `fencing_token >= max_fencing_token` (and strictly equals the active charter's token), rejecting stale writers deterministically.

### 4.2 Optimistic MVCC Commit & AST-Orthogonality Rebase Triage

Workers read an immutable Layer 1 snapshot at `dag_epoch_read` and execute without holding any database locks. When a Finisher completes and receives a signed `VerifierAttestation`, the **DAG Commit Coordinator** executes the following protocol inside a `SERIALIZABLE` PostgreSQL transaction (with bounded exponential backoff on `SQLSTATE 40001` serialization failures):

```python
def commit_verified_bundle(bundle: FinisherBundle, attestation: VerifierAttestation) -> CommitResult:
    # Step 1: Stateless cryptographic pre-checks (outside DB transaction)
    verify_ed25519(attestation, trusted_verifier_keyring)
    assert attestation.final_artifact_hash == bundle.final_artifact_hash
    assert verify_metric_bindings(bundle.manuscript_pdf_hash, bundle.metric_bindings)

    with pg_transaction(isolation="SERIALIZABLE") as tx:
        # Step 2: Invariant I4 (Fencing Token Validation)
        wm = tx.select_for_update("lease_fencing_watermarks", lease_key=bundle.lease_key)
        if wm is None or bundle.fencing_token < wm.max_fencing_token:
            raise StaleFencingTokenError("Lease preempted; aborting zombie commit")

        # Step 3: Invariant I2 (Oracle Independence)
        if not tx.call("assert_oracle_independence", bundle.final_artifact_hash, bundle.contract_id):
            raise OracleCycleViolationError("Candidate artifact shares epistemic ancestry with oracle")

        # Step 4: Invariant I5 (Holdout Query Budget & Online FDR Epoch Accounting)
        contract = tx.select_for_update("evaluation_contracts", contract_id=bundle.contract_id)
        if contract.contract_status != "ACTIVE" or contract.holdout_queries_used >= contract.holdout_query_budget:
            raise OracleExhaustedError("Sealed holdout exhausted; contract awaits shard rotation")
        tx.increment_holdout_usage(contract.contract_id) # Activates Thresholdout at 70% budget

        fdr_epoch = tx.select_for_update_active_fdr(bundle.vertical)
        tx.record_fdr_test_and_discovery(fdr_epoch)

        # Step 5: SOTA Staleness Detection (MVCC Conflict Check)
        newer_sota = tx.query_superseding_claims(
            baseline_id=bundle.target_baseline_claim_id,
            contract_id=bundle.contract_id,
            after_epoch=bundle.dag_epoch_read
        )

        # Step 6: AST / Component Orthogonality Rebase Triage (Hazard #5)
        if not newer_sota:
            # Case A: Clean fast-path commit
            new_epoch = tx.nextval("dag_epoch_seq")
            claim_id = tx.insert_claim(bundle, attestation, status="VERIFIED_CLAIM", epoch=new_epoch)
            tx.insert_edge(claim_id, bundle.target_baseline_claim_id, "DERIVES_FROM", new_epoch)
            tx.insert_edge(claim_id, bundle.target_baseline_claim_id, "SUPERSEDES", new_epoch)
            tx.mark_claim_superseded(bundle.target_baseline_claim_id)
            tx.emit_outbox(new_epoch, "CLAIM_VERIFIED", bundle.topic_id, claim_id)
            return CommitResult(status="COMMITTED", claim_id=claim_id, dag_epoch=new_epoch)

        latest_sota = newer_sota[-1]
        overlap = compute_footprint_overlap(
            cand_ops=bundle.ast_footprint_ops,
            cand_assumptions=bundle.assumption_hashes,
            sota_ops=latest_sota.ast_footprint_ops,
            sota_assumptions=latest_sota.assumption_hashes
        )

        if overlap.is_disjoint and overlap.assumptions_compatible:
            # Case B: Orthogonal SOTA — commit as parallel verified branch + enqueue Compositional Merge
            new_epoch = tx.nextval("dag_epoch_seq")
            claim_id = tx.insert_claim(bundle, attestation, status="VERIFIED_CLAIM", epoch=new_epoch)
            tx.insert_edge(claim_id, bundle.target_baseline_claim_id, "DERIVES_FROM", new_epoch)
            tx.emit_outbox(new_epoch, "COMPOSITIONAL_MERGE_REQUIRED", bundle.topic_id, {
                "claim_a": latest_sota.claim_id,
                "claim_b": claim_id,
                "contract_id": bundle.contract_id
            })
            return CommitResult(status="COMMITTED_ORTHOGONAL_MERGE_QUEUED", claim_id=claim_id, dag_epoch=new_epoch)

        # Case C: Overlapping Mechanism Footprint — Head-to-Head Rebase without full Finisher restart
        new_epoch = tx.nextval("dag_epoch_seq")
        claim_id = tx.insert_claim(bundle, attestation, status="REBASING", epoch=new_epoch)
        tx.emit_outbox(new_epoch, "HEAD_TO_HEAD_REBASE_DISPATCH", bundle.topic_id, {
            "candidate_claim_id": claim_id,
            "challenger_sota_id": latest_sota.claim_id,
            "frozen_artifact_hash": bundle.final_artifact_hash
        })
        return CommitResult(status="REBASE_DISPATCHED", claim_id=claim_id, dag_epoch=new_epoch)

```

**Formal Definition of Footprint Overlap (`compute_footprint_overlap`):**
Each claim carries a structured footprint $F(c) = (S_{\text{sym}}, S_{\text{iface}}, S_{\text{param}})$ extracted by Tree-sitter / vertical DSL parsers:

* $S_{\text{sym}}$: Set of modified `(relative_file_path, ast_symbol_qualified_name)` pairs (or modified protocol/simulator blocks in non-ML verticals).
* $S_{\text{iface}}$: Set of mutated shared state interfaces (tensor shapes, shared cache keys, physical boundary conditions, theorem lemma signatures).
* $S_{\text{param}}$: Set of modified global hyperparameters/config namespaces.

Two claims are **orthogonally composable** iff $(S_{\text{sym}}^{(1)} \cap S_{\text{sym}}^{(2)} = \emptyset) \land (S_{\text{iface}}^{(1)} \cap S_{\text{iface}}^{(2)} = \emptyset) \land (\text{Assump}_1 \cup \text{Assump}_2 \text{ is satisfiable})$. When satisfied, Subsystem 1 prevents a thundering-herd abort by committing the valid discovery and scheduling a cheap single-branch merge verification ($c_1 \oplus c_2$).

### 4.3 Assumption Invalidation & Negative-Evidence Reopening Cascade

When a committed `VERIFIED_CLAIM` $c^*$ falsifies or relaxes an `Assumption` $a$ (e.g., demonstrating a stable FP8 quantization scheme that relaxes `asm_fp16_required`):

1. Update `assumptions SET status = 'RELAXED', invalidated_epoch = e, invalidating_claim_id = c^*`.
2. Query the partial GIN index `idx_claims_reopen_gin`:
```sql
SELECT claim_id, topic_id FROM claims
WHERE status = 'FALSIFIED_PATH'
  AND reopen_trigger_hashes @> ARRAY[a.canonical_hash];

```


3. Insert `INVALIDATED_BY` edges $(f \to c^*)$ for all affected `FALSIFIED_PATH` nodes $f$.
4. Emit `ASSUMPTION_INVALIDATED` events to the outbox, causing Subsystem 2 to zero out assumption-scoped saturation $s(v, t)$ on those branches and unlock `REOPEN_LEASE` eligibility.

---

## 5. Counterfactual-Safe Retrieval Plane & gRPC Wire Contracts

### 5.1 Assumption-Filtered Counterfactual Retrieval Algorithm (Mitigating Hazard #4)

Injecting unstructured failure logs into ScientistTwo's §3.1 prompt causes prompt bloat and induces conservative failure-aversion. Subsystem 1 exposes a dedicated `BuildCharterContext` query enforcing strict logical filtering and token compression:

1. **Logical Applicability Filter:** Given a candidate charter with active assumption hash set $A_{\text{charter}}$ and target `(baseline_id, contract_id)`, retrieve `FALSIFIED_PATH` nodes $f$ satisfying:

$$\text{Assump}(f) \subseteq A_{\text{charter}} \quad \land \quad \neg \exists e \in E_{\text{INVALIDATED\_BY}} \text{ with } \text{src}(e) = f$$



*(Interpretation: Retrieve only failures whose governing assumptions still hold under the current charter and have not been invalidated by subsequent breakthroughs.)*
2. **Hybrid Ranking:** Score applicable failures by:

$$\text{Score}(f) = 0.50 \cdot \cos(\mathbf{b}_{\text{charter}}, \mathbf{b}_f) + 0.30 \cdot \mathbf{1}(f.\text{target\_baseline\_id} = \text{baseline\_id}) + 0.20 \cdot \min\!\left(1, \frac{\log(1 + \text{cost}_f)}{\log(1 + C_{\text{ref}})}\right)$$


3. **Strict Token-Budgeted Compression:** Serialize top-$k$ failures into canonical compact tuples (`mechanism_summary <= 40 tokens`, `failure_taxonomy[]`, `effect_cs_bounds`, `reopen_condition`) until reaching a hard ceiling of **15% of the Scout prompt window** (hard cap: 2,400 tokens). Raw execution traces are never injected into §3.1 prompts.

### 5.2 Canonical gRPC Service Interfaces (Protobuf v3)

```protobuf
syntax = "proto3";
package wkdag.subsys1.v1;

service IngestionService {
  // Bulk & streaming Layer 0 ingestion (OpenAlex, S2ORC, arXiv, GitHub)
  rpc IngestExternalBatch(IngestBatchRequest) returns (IngestBatchResponse);
  // On-demand Layer 0 -> Layer 1 projection when TopicCluster potential activates
  rpc MaterializeFrontier(MaterializeFrontierRequest) returns (MaterializeFrontierResponse);
  // Projects verified/falsified ScientistTwo outputs back into Layer 0 Iceberg
  rpc ProjectAutonomousWorkToLayer0(ProjectWorkRequest) returns (ProjectWorkResponse);
}

service LeaseManagerService {
  rpc AcquireScoutLease(ScoutLeaseRequest) returns (LeaseGrant);
  rpc UpgradeToFinisherLease(FinisherUpgradeRequest) returns (LeaseGrant);
  rpc AcquireReopenLease(ReopenLeaseRequest) returns (LeaseGrant);
  rpc HeartbeatLease(stream LeaseHeartbeat) returns (stream LeaseAck);
  rpc ReleaseLease(ReleaseLeaseRequest) returns (ReleaseLeaseResponse);
}

service DagCommitService {
  rpc RegisterArtifact(RegisterArtifactRequest) returns (RegisterArtifactResponse);
  rpc CommitVerifiedClaim(CommitVerifiedRequest) returns (CommitResponse);
  rpc CommitFalsifiedPath(CommitFalsifiedRequest) returns (CommitResponse);
  rpc CommitStagingCheckpoint(StagingCheckpointRequest) returns (CommitResponse);
  rpc CompleteRebaseHeadToHead(RebaseCompletionRequest) returns (CommitResponse);
  rpc RetractClaimCascade(RetractClaimRequest) returns (RetractResponse);
}

service DagQueryService {
  // Builds token-capped CharterPacket context with Assumption-Filtered Counterfactuals
  rpc BuildCharterContext(CharterContextRequest) returns (CharterContextResponse);
  // Sub-millisecond pre-flight check for Invariant I2 before allocating Finisher GPUs
  rpc CheckOracleIndependence(OracleCheckRequest) returns (OracleCheckResponse);
  // Dual-space vector + structural Tier-1/Tier-2 lookup backing Subsystem 2 Anti-Duplication
  rpc QuerySemanticCollisions(CollisionQueryRequest) returns (CollisionQueryResponse);
  // Ordered epoch delta stream backed by Transactional Outbox
  rpc StreamEpochDeltas(EpochStreamRequest) returns (stream DagEpochDelta);
}

```

---

## 6. Event Delivery, Recovery, Security & Operational SLOs

### 6.1 Transactional Outbox & Exactly-Once Causal Ordering

State mutations in PostgreSQL and event emissions to NATS JetStream / Kafka cannot use dual writes. Every mutating RPC inside `DagCommitService` appends its delta payload to `dag_epoch_outbox` within the **same `SERIALIZABLE` database transaction** that updates `claims` and `dag_edges`.

* A dedicated **Outbox Relay Daemon** (or Debezium PostgreSQL logical replication connector) tails `dag_epoch_outbox` strictly in ascending `dag_epoch` order, publishes to JetStream subject `wkdag.deltas.{vertical}.{topic_id}` with deduplication header `Nats-Msg-Id: epoch-{dag_epoch}`, and marks `published = TRUE`.
* Downstream orchestrators maintain a local `last_applied_epoch` watermark and ignore any duplicate message with `epoch <= last_applied_epoch`.

### 6.2 Crash Recovery & Reconciliation Protocols

* **etcd-to-PostgreSQL Watermark Drift:** If etcd loses an active lease due to network partition while a worker is mid-flight, etcd expiration triggers a watcher callback that releases the Scout semaphore or marks the Finisher lease free, while PostgreSQL's `lease_fencing_watermarks` guarantees any late-arriving write from the orphaned worker fails deterministically.
* **Orphaned `REBASING` Claims:** A background sweeper inspects claims stuck in `status = 'REBASING'` beyond $2 \times T_{\text{rebase\_sla}}$ (default: 45 min), checks Verifier job status, and either re-enqueues the headless rebase or transitions the claim to `UNDERDETERMINED_STALLED` (`REBASE_TIMEOUT`).
* **Retroactive Retraction Cascade (`RetractClaimCascade`):** If a quarterly audit or discovered simulator bug invalidates a `VERIFIED_CLAIM` $c_{\text{bad}}$ (or corrupts an `EvaluationContract`), Subsystem 1 executes a forward traversal over `DERIVES_FROM` and `COMPOSED_FROM` edges, flags all transitive descendant claims with `status = 'REBASING'` (requiring re-verification against a clean parent/oracle), rolls back `SUPERSEDED` pointers on direct parents, and emits `RETRACTION_CASCADE` alerts to owning orchestrators.

### 6.3 Trust Boundaries & Cryptographic Controls

* **Sealed Oracle Isolation:** `evaluation_contracts.sealed_oracle_shard_ref` stores an opaque KMS-encrypted secret reference. Network policy (mTLS SPIFFE/SPIRE identities) grants decryption and storage read permissions **strictly** to the Zero-Context Independent Verifier service account; Ingestion, Orchestrator, Scout, and Finisher identities receive `PERMISSION_DENIED`.
* **Hardware-Backed Attestation Keys:** Verifier Ed25519 signing keys reside in Cloud HSM / KMS with automatic 90-day key rotation; `DagCommitService` validates signatures against the pinned `verifier_key_id` public key registry before opening a database transaction.

### 6.4 Subsystem 1 SLIs, SLOs & Circuit Breakers

| Metric (SLI) | Measurement Method | Target SLO | Automated Circuit Breaker Action |
| --- | --- | --- | --- |
| **Layer 0 Ingestion Lag** | $t_{\text{indexed}} - t_{\text{published}}$ for arXiv/OpenAlex daily deltas & autonomous outputs | Less than 15 min (autonomous); less than 6 hr (bulk sync) | Autoscale Iceberg Spark/Ray parser workers; prioritize `AUTONOMOUS_SWARM` queue over bulk backfill |
| **Invariant I2 Check Latency** | p99 execution latency of `assert_oracle_independence` | Less than 5 ms | Trigger `VACUUM ANALYZE` on `artifact_epistemic_ancestry`; alert if non-foundational closure depth exceeds 200 |
| **Serializable Commit Retry Rate** | Fraction of `DagCommitService` transactions encountering `SQLSTATE 40001` | Less than 2.0% | Partition hot `topic_clusters` (trigger Subsystem 2 spectral split) and decouple `vertical_fdr_epochs` row updates via batched sequence allocation |
| **Lease Split-Brain Rejections** | Count of commits rejected by `StaleFencingTokenError` | Zero silent corruptions (100% caught); rate less than 0.5% | Increase Finisher lease heartbeat frequency; audit worker pod GC/OOM eviction rates |
| **Orthogonal Merge Rescue Rate** | Fraction of stale-baseline commits resolved via Case B (`COMPOSITIONAL_MERGE`) instead of full rerun | Greater than 40% on multi-worker hot topics | Audit Tree-sitter footprint granularity if false overlaps exceed 30% |
| **Entity Resolution Collision Error** | Precision/Recall on quarterly 1,000-pair gold audit across OpenAlex/S2ORC/arXiv | Precision greater than 99.5%; Recall greater than 96.0% | Halt automated fuzzy LSH merges; route ambiguous pairs (Jaccard 0.85–0.92) to offline adjudication queue |

---