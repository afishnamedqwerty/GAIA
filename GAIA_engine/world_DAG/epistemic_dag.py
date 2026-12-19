from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence

from GAIA_engine.models import (
    AcyclicityViolationError,
    ArtifactKind,
    ArtifactRecord,
    AssumptionRecord,
    BranchCheckpoint,
    ClaimRecord,
    CommitResult,
    CounterfactualPrior,
    DagEdge,
    DagEpochDelta,
    DomainVertical,
    Ed25519KeyPair,
    EdgeKind,
    EpistemicStatus,
    EvaluationContract,
    EvidenceClass,
    EvidenceMode,
    ExperimentRunRecord,
    FixturePromotionBlockedError,
    OracleCycleViolationError,
    OracleExhaustedError,
    ResearchProgram,
    SignatureVerificationError,
    StaleFencingTokenError,
    TopicAdmissionState,
    TopicCluster,
    TopicRevision,
    canonical_json_bytes,
    compute_footprint_overlap,
    cosine_similarity,
    new_id,
    sha256_hex,
)


class EpistemicDAG:
    """Layer 1 Transactional Epistemic DAG (ACID SERIALIZABLE semantics over SQLite WAL).

    Enforces Formal System Invariants I1-I6 from SPEC-SUBSYS-01-WKDAG:
      I1: Causal & Dominance Acyclicity (DERIVES_FROM, SUPERSEDES)
      I2: Oracle Independence via materialized transitive artifact_epistemic_ancestry
      I3: Bitemporal Immutability & content-addressed SHA-256 bindings
      I4: Fenced Linearizable Ownership via lease_fencing_watermarks
      I5: Budgeted Holdout Conservation & Thresholdout activation at 70%
      I6: Assumption-Scoped Counterfactual Retrieval & AST-Orthogonality Rebase Triage
    """

    def __init__(
        self,
        db_path: str | Path,
        trusted_verifier_keys: dict[str, bytes] | None = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.trusted_verifier_keys: dict[str, bytes] = dict(trusted_verifier_keys or {})
        self._lock = threading.RLock()
        self._outbox_subscribers: list[Callable[[DagEpochDelta], None]] = []
        self._init_db()

    def register_verifier_public_key(self, key_id: str, public_raw: bytes) -> None:
        self.trusted_verifier_keys[key_id] = public_raw

    def subscribe_outbox(self, callback: Callable[[DagEpochDelta], None]) -> None:
        self._outbox_subscribers.append(callback)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dag_epoch_seq_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_epoch INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO dag_epoch_seq_state (id, current_epoch) VALUES (1, 0);

                CREATE TABLE IF NOT EXISTS topic_clusters (
                    topic_id TEXT PRIMARY KEY,
                    parent_topic_id TEXT,
                    vertical TEXT NOT NULL,
                    assigned_orchestrator_id TEXT,
                    human_boost_weight REAL NOT NULL DEFAULT 0.0 CHECK (human_boost_weight >= 0.0),
                    human_mute_mask INTEGER NOT NULL DEFAULT 1 CHECK (human_mute_mask IN (0, 1)),
                    priority_potential REAL NOT NULL DEFAULT 0.0,
                    saturation_score REAL NOT NULL DEFAULT 0.0,
                    updated_epoch INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS vertical_fdr_epochs (
                    vertical TEXT NOT NULL,
                    fdr_epoch_num INTEGER NOT NULL,
                    alpha_global REAL NOT NULL DEFAULT 0.01,
                    tests_conducted INTEGER NOT NULL DEFAULT 0,
                    max_tests_per_epoch INTEGER NOT NULL DEFAULT 5000,
                    discoveries_count INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    started_epoch INTEGER NOT NULL,
                    closed_epoch INTEGER,
                    PRIMARY KEY (vertical, fdr_epoch_num)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_hash TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    is_foundational_runtime INTEGER NOT NULL DEFAULT 0,
                    storage_uri TEXT NOT NULL,
                    lockfile_hash TEXT,
                    ast_footprint_manifest_json TEXT NOT NULL DEFAULT '{}',
                    source_layer0_repo_sha TEXT,
                    created_epoch INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS artifact_direct_parents (
                    child_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    parent_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    PRIMARY KEY (child_hash, parent_hash),
                    CHECK (child_hash <> parent_hash)
                );

                CREATE TABLE IF NOT EXISTS artifact_epistemic_ancestry (
                    descendant_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    ancestor_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    min_depth INTEGER NOT NULL CHECK (min_depth >= 0),
                    PRIMARY KEY (descendant_hash, ancestor_hash)
                );
                CREATE INDEX IF NOT EXISTS idx_anc_rev ON artifact_epistemic_ancestry (ancestor_hash, descendant_hash);

                CREATE TABLE IF NOT EXISTS assumptions (
                    assumption_id TEXT PRIMARY KEY,
                    canonical_hash TEXT UNIQUE NOT NULL,
                    vertical TEXT NOT NULL,
                    predicate_spec_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('HELD', 'RELAXED', 'FALSIFIED')),
                    created_epoch INTEGER NOT NULL,
                    invalidated_epoch INTEGER,
                    invalidating_claim_id TEXT
                );

                CREATE TABLE IF NOT EXISTS evaluation_contracts (
                    contract_id TEXT PRIMARY KEY,
                    vertical TEXT NOT NULL,
                    contract_version INTEGER NOT NULL DEFAULT 1,
                    harness_image_digest TEXT NOT NULL,
                    subset_oracle_uri TEXT NOT NULL,
                    sealed_oracle_shard_ref TEXT NOT NULL,
                    oracle_root_artifact_hashes_json TEXT NOT NULL,
                    primary_metric_spec_json TEXT NOT NULL,
                    rope_delta_min REAL NOT NULL CHECK (rope_delta_min >= 0.0),
                    pareto_constraints_json TEXT NOT NULL,
                    invariants_spec_json TEXT NOT NULL,
                    holdout_queries_used INTEGER NOT NULL DEFAULT 0,
                    holdout_query_budget INTEGER NOT NULL DEFAULT 250,
                    thresholdout_active INTEGER NOT NULL DEFAULT 0,
                    thresholdout_params_json TEXT NOT NULL,
                    contract_status TEXT NOT NULL DEFAULT 'ACTIVE',
                    created_epoch INTEGER NOT NULL,
                    CHECK (holdout_queries_used <= holdout_query_budget)
                );

                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL REFERENCES topic_clusters(topic_id),
                    vertical TEXT NOT NULL,
                    status TEXT NOT NULL,
                    contract_id TEXT NOT NULL REFERENCES evaluation_contracts(contract_id),
                    target_baseline_id TEXT,
                    source_layer0_work_id TEXT,
                    source_span_ids_json TEXT NOT NULL DEFAULT '[]',
                    artifact_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    manuscript_pdf_hash TEXT,
                    mechanism_canonical_key TEXT NOT NULL,
                    bottleneck_vec_json TEXT NOT NULL,
                    mechanism_vec_json TEXT NOT NULL,
                    mechanism_spec_json TEXT NOT NULL,
                    ast_footprint_ops_json TEXT NOT NULL DEFAULT '{}',
                    assumption_hashes_json TEXT NOT NULL DEFAULT '[]',
                    statistics_json TEXT NOT NULL,
                    ablation_attribution_json TEXT,
                    failure_taxonomy_json TEXT NOT NULL DEFAULT '[]',
                    reopen_trigger_hashes_json TEXT NOT NULL DEFAULT '[]',
                    dag_epoch_read INTEGER NOT NULL,
                    dag_epoch_commit INTEGER NOT NULL,
                    verifier_key_id TEXT,
                    verifier_signature TEXT,
                    reproduction_divergence REAL,
                    evidence_mode TEXT NOT NULL DEFAULT 'SIMULATION_FIXTURE',
                    provenance_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_cl_topic_status ON claims (topic_id, status);
                CREATE INDEX IF NOT EXISTS idx_cl_base_contract ON claims (target_baseline_id, contract_id, status);
                CREATE INDEX IF NOT EXISTS idx_cl_mech_key ON claims (mechanism_canonical_key);

                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    claim_id TEXT NOT NULL REFERENCES claims(claim_id),
                    contract_id TEXT NOT NULL REFERENCES evaluation_contracts(contract_id),
                    stage TEXT NOT NULL,
                    artifact_hash TEXT NOT NULL REFERENCES artifacts(artifact_hash),
                    replicates_count INTEGER NOT NULL CHECK (replicates_count > 0),
                    signed_metric_series_json TEXT NOT NULL,
                    invariant_report_json TEXT NOT NULL,
                    resource_telemetry_json TEXT NOT NULL,
                    harness_signature TEXT NOT NULL,
                    compute_cost_usd REAL NOT NULL DEFAULT 0.0,
                    executed_epoch INTEGER NOT NULL,
                    evidence_mode TEXT NOT NULL DEFAULT 'SIMULATION_FIXTURE',
                    provenance_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS dag_edges (
                    edge_id TEXT PRIMARY KEY,
                    src_claim_id TEXT NOT NULL REFERENCES claims(claim_id),
                    dst_claim_id TEXT NOT NULL REFERENCES claims(claim_id),
                    kind TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_epoch INTEGER NOT NULL,
                    UNIQUE (src_claim_id, dst_claim_id, kind),
                    CHECK (src_claim_id <> dst_claim_id)
                );
                CREATE INDEX IF NOT EXISTS idx_ed_src ON dag_edges (src_claim_id, kind);
                CREATE INDEX IF NOT EXISTS idx_ed_dst ON dag_edges (dst_claim_id, kind);

                CREATE TABLE IF NOT EXISTS lease_fencing_watermarks (
                    lease_key TEXT PRIMARY KEY,
                    max_fencing_token INTEGER NOT NULL,
                    active_charter_id TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dag_epoch_outbox (
                    dag_epoch INTEGER PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    published INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS durable_jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    vertical TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    priority REAL NOT NULL DEFAULT 0.5,
                    payload_json TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    parent_job_id TEXT,
                    claimed_by TEXT,
                    error_message TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_djobs_type_status ON durable_jobs (job_type, status, priority DESC);

                CREATE TABLE IF NOT EXISTS topic_revisions (
                    topic_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    research_vertical TEXT NOT NULL,
                    admission_state TEXT NOT NULL DEFAULT 'APPROVED',
                    descriptive_tags_json TEXT NOT NULL DEFAULT '[]',
                    source_span_ids_json TEXT NOT NULL DEFAULT '[]',
                    classification_provenance TEXT NOT NULL DEFAULT 'registry_approved',
                    created_at REAL NOT NULL,
                    PRIMARY KEY (topic_id, revision)
                );

                CREATE TABLE IF NOT EXISTS research_programs (
                    program_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    authorized_verticals_json TEXT NOT NULL,
                    authorized_topics_json TEXT NOT NULL DEFAULT '[]',
                    budget_ncu_cap REAL NOT NULL DEFAULT 1000.0,
                    policy_revision INTEGER NOT NULL DEFAULT 1,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS branch_checkpoints (
                    branch_id TEXT PRIMARY KEY,
                    charter_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    topic_revision INTEGER NOT NULL DEFAULT 1,
                    vertical TEXT NOT NULL,
                    stage_state TEXT NOT NULL,
                    charter_payload_json TEXT NOT NULL DEFAULT '{}',
                    scout_checkpoint_json TEXT,
                    finisher_bundle_json TEXT,
                    holdout_reservation_id TEXT,
                    committed_claim_id TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS capacity_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    harness_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'RESERVED',
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 3,
                    preemptible INTEGER NOT NULL DEFAULT 0,
                    gpus_reserved INTEGER NOT NULL DEFAULT 0,
                    vram_mib_reserved INTEGER NOT NULL DEFAULT 0,
                    cpu_cores_reserved INTEGER NOT NULL DEFAULT 1,
                    exclusive_lock INTEGER NOT NULL DEFAULT 0,
                    execution_id TEXT,
                    orchestrator_id TEXT,
                    topic_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_cap_res_harness ON capacity_reservations (harness_id, status, expires_at);

                CREATE TABLE IF NOT EXISTS formal_mechanisms (
                    digest TEXT PRIMARY KEY,
                    mechanism_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    vertical TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS formal_compositions (
                    digest TEXT PRIMARY KEY,
                    composition_id TEXT NOT NULL,
                    feasibility_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS proof_obligations (
                    digest TEXT PRIMARY KEY,
                    obligation_id TEXT NOT NULL,
                    composition_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS proof_certificates (
                    certificate_id TEXT PRIMARY KEY,
                    obligation_id TEXT NOT NULL,
                    obligation_digest TEXT NOT NULL,
                    disposition TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prediction_links (
                    link_id TEXT PRIMARY KEY,
                    certificate_id TEXT NOT NULL,
                    empirical_claim_id TEXT NOT NULL,
                    formal_disposition TEXT NOT NULL,
                    empirical_status TEXT NOT NULL,
                    model_mismatch_detected INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            for tbl in ("claims", "experiment_runs"):
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "evidence_mode" not in cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN evidence_mode TEXT NOT NULL DEFAULT 'SIMULATION_FIXTURE'")
                if "evidence_class" not in cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN evidence_class TEXT NOT NULL DEFAULT 'FIXTURE'")
                if "provenance_json" not in cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN provenance_json TEXT NOT NULL DEFAULT '{{}}'")
            cap_cols = {r["name"] for r in conn.execute("PRAGMA table_info(capacity_reservations)").fetchall()}
            for col_name, col_ddl in (
                ("priority", "INTEGER NOT NULL DEFAULT 3"),
                ("preemptible", "INTEGER NOT NULL DEFAULT 0"),
                ("gpus_reserved", "INTEGER NOT NULL DEFAULT 0"),
                ("vram_mib_reserved", "INTEGER NOT NULL DEFAULT 0"),
                ("cpu_cores_reserved", "INTEGER NOT NULL DEFAULT 1"),
                ("exclusive_lock", "INTEGER NOT NULL DEFAULT 0"),
                ("execution_id", "TEXT"),
                ("orchestrator_id", "TEXT"),
                ("topic_id", "TEXT"),
            ):
                if col_name not in cap_cols:
                    conn.execute(f"ALTER TABLE capacity_reservations ADD COLUMN {col_name} {col_ddl}")
            tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(topic_clusters)").fetchall()}
            if "topic_revision" not in tc_cols:
                conn.execute("ALTER TABLE topic_clusters ADD COLUMN topic_revision INTEGER NOT NULL DEFAULT 1")
            if "admission_state" not in tc_cols:
                conn.execute("ALTER TABLE topic_clusters ADD COLUMN admission_state TEXT NOT NULL DEFAULT 'APPROVED'")
            ec_cols = {r["name"] for r in conn.execute("PRAGMA table_info(evaluation_contracts)").fetchall()}
            if "required_capability_id" not in ec_cols:
                conn.execute("ALTER TABLE evaluation_contracts ADD COLUMN required_capability_id TEXT NOT NULL DEFAULT ''")
            if "auxiliary_operations_json" not in ec_cols:
                conn.execute("ALTER TABLE evaluation_contracts ADD COLUMN auxiliary_operations_json TEXT NOT NULL DEFAULT '{}'")
            # Initialize active FDR epoch for every vertical
            for v in DomainVertical:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO vertical_fdr_epochs
                    (vertical, fdr_epoch_num, alpha_global, tests_conducted, max_tests_per_epoch, discoveries_count, is_active, started_epoch)
                    VALUES (?, 1, 0.01, 0, 5000, 0, 1, 0)
                    """,
                    (v.value,),
                )

    def current_epoch(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT current_epoch FROM dag_epoch_seq_state WHERE id = 1").fetchone()
            return int(row["current_epoch"]) if row else 0

    def _next_epoch(self, conn: sqlite3.Connection) -> int:
        conn.execute("UPDATE dag_epoch_seq_state SET current_epoch = current_epoch + 1 WHERE id = 1")
        row = conn.execute("SELECT current_epoch FROM dag_epoch_seq_state WHERE id = 1").fetchone()
        return int(row["current_epoch"])

    def _emit_outbox(
        self, conn: sqlite3.Connection, epoch: int, event_type: str, topic_id: str, payload: dict[str, Any]
    ) -> DagEpochDelta:
        now = time.time()
        conn.execute(
            "INSERT INTO dag_epoch_outbox (dag_epoch, event_type, topic_id, payload_json, published, created_at) VALUES (?, ?, ?, ?, 0, ?)",
            (epoch, event_type, topic_id, json.dumps(payload), now),
        )
        return DagEpochDelta(dag_epoch=epoch, event_type=event_type, topic_id=topic_id, payload=payload, created_at=now)

    def _notify_subscribers(self, delta: DagEpochDelta) -> None:
        for cb in self._outbox_subscribers:
            try:
                cb(delta)
            except Exception:
                pass

    # =========================================================================
    # Topic Clusters, Assumptions, Artifacts (Invariant I2) & Contracts
    # =========================================================================

    def upsert_topic_cluster(self, topic: TopicCluster) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO topic_clusters
                    (topic_id, parent_topic_id, vertical, assigned_orchestrator_id,
                     human_boost_weight, human_mute_mask, priority_potential, saturation_score,
                     updated_epoch, topic_revision, admission_state)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(topic_id) DO UPDATE SET
                        parent_topic_id = COALESCE(excluded.parent_topic_id, topic_clusters.parent_topic_id),
                        assigned_orchestrator_id = COALESCE(excluded.assigned_orchestrator_id, topic_clusters.assigned_orchestrator_id),
                        human_boost_weight = excluded.human_boost_weight,
                        human_mute_mask = excluded.human_mute_mask,
                        priority_potential = excluded.priority_potential,
                        saturation_score = excluded.saturation_score,
                        updated_epoch = excluded.updated_epoch,
                        topic_revision = MAX(topic_clusters.topic_revision, excluded.topic_revision),
                        admission_state = excluded.admission_state
                    """,
                    (
                        topic.topic_id,
                        topic.parent_topic_id,
                        topic.vertical.value,
                        topic.assigned_orchestrator_id,
                        topic.human_boost_weight,
                        topic.human_mute_mask,
                        topic.priority_potential,
                        topic.saturation_score,
                        topic.updated_epoch,
                        topic.topic_revision,
                        topic.admission_state.value,
                    ),
                )
                # Ensure matching immutable TopicRevision row exists
                conn.execute(
                    """
                    INSERT OR IGNORE INTO topic_revisions
                    (topic_id, revision, research_vertical, admission_state, classification_provenance, created_at)
                    VALUES (?, ?, ?, ?, 'registry_approved', ?)
                    """,
                    (topic.topic_id, topic.topic_revision, topic.vertical.value, topic.admission_state.value, time.time()),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def register_topic_revision(self, rev: TopicRevision) -> TopicRevision:
        """Persist an immutable versioned TopicRevision and synchronize topic_clusters admission state."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO topic_revisions
                    (topic_id, revision, research_vertical, admission_state, descriptive_tags_json,
                     source_span_ids_json, classification_provenance, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rev.topic_id,
                        rev.revision,
                        rev.research_vertical.value,
                        rev.admission_state.value,
                        json.dumps(list(rev.descriptive_tags)),
                        json.dumps(list(rev.source_span_ids)),
                        rev.classification_provenance,
                        rev.created_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO topic_clusters
                    (topic_id, vertical, topic_revision, admission_state, updated_epoch)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(topic_id) DO UPDATE SET
                        vertical = excluded.vertical,
                        topic_revision = MAX(topic_clusters.topic_revision, excluded.topic_revision),
                        admission_state = excluded.admission_state
                    """,
                    (rev.topic_id, rev.research_vertical.value, rev.revision, rev.admission_state.value, self.current_epoch()),
                )
                conn.execute("COMMIT")
                return rev
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_latest_topic_revision(self, topic_id: str) -> TopicRevision | None:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM topic_revisions WHERE topic_id = ? ORDER BY revision DESC LIMIT 1",
                (topic_id,),
            ).fetchone()
            if r is None:
                return None
            return TopicRevision(
                topic_id=r["topic_id"],
                revision=int(r["revision"]),
                research_vertical=DomainVertical(r["research_vertical"]),
                admission_state=TopicAdmissionState(r["admission_state"]),
                descriptive_tags=tuple(json.loads(r["descriptive_tags_json"])),
                source_span_ids=tuple(json.loads(r["source_span_ids_json"])),
                classification_provenance=r["classification_provenance"],
                created_at=float(r["created_at"]),
            )

    def register_research_program(self, program: ResearchProgram) -> ResearchProgram:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO research_programs
                    (program_id, tenant_id, name, authorized_verticals_json, authorized_topics_json,
                     budget_ncu_cap, policy_revision, active, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        program.program_id,
                        program.tenant_id,
                        program.name,
                        json.dumps([v.value for v in program.authorized_verticals]),
                        json.dumps(list(program.authorized_topics)),
                        program.budget_ncu_cap,
                        program.policy_revision,
                        1 if program.active else 0,
                        program.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return program
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def save_branch_checkpoint(self, cp: BranchCheckpoint) -> None:
        """Persist durable ScientistTwo stage checkpoint for crash/restart resumability."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO branch_checkpoints
                    (branch_id, charter_id, topic_id, topic_revision, vertical, stage_state,
                     charter_payload_json, scout_checkpoint_json, finisher_bundle_json,
                     holdout_reservation_id, committed_claim_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cp.branch_id,
                        cp.charter_id,
                        cp.topic_id,
                        cp.topic_revision,
                        cp.vertical.value,
                        cp.stage_state,
                        json.dumps(cp.charter_payload, default=str),
                        json.dumps(cp.scout_checkpoint, default=str) if cp.scout_checkpoint is not None else None,
                        json.dumps(cp.finisher_bundle, default=str) if cp.finisher_bundle is not None else None,
                        cp.holdout_reservation_id,
                        cp.committed_claim_id,
                        time.time(),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_branch_checkpoint(self, branch_id: str) -> BranchCheckpoint | None:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM branch_checkpoints WHERE branch_id = ?", (branch_id,)).fetchone()
            if r is None:
                return None
            return BranchCheckpoint(
                branch_id=r["branch_id"],
                charter_id=r["charter_id"],
                topic_id=r["topic_id"],
                topic_revision=int(r["topic_revision"]),
                vertical=DomainVertical(r["vertical"]),
                stage_state=r["stage_state"],
                charter_payload=json.loads(r["charter_payload_json"]),
                scout_checkpoint=json.loads(r["scout_checkpoint_json"]) if r["scout_checkpoint_json"] else None,
                finisher_bundle=json.loads(r["finisher_bundle_json"]) if r["finisher_bundle_json"] else None,
                holdout_reservation_id=r["holdout_reservation_id"],
                committed_claim_id=r["committed_claim_id"],
                updated_at=float(r["updated_at"]),
            )

    def reserve_capacity_slot(
        self, harness_id: str, profile_id: str, attempt_id: str, stage: str, max_concurrency: int, ttl_s: float = 300.0
    ) -> str | None:
        """Transactional capacity slot reservation honoring max_concurrency across concurrent schedulers."""
        res_id, _ = self.reserve_elastic_capacity(
            harness_id=harness_id,
            profile_id=profile_id,
            attempt_id=attempt_id,
            stage=stage,
            max_concurrency=max_concurrency,
            ttl_s=ttl_s,
        )
        return res_id

    def reserve_elastic_capacity(
        self,
        harness_id: str,
        profile_id: str,
        attempt_id: str,
        stage: str,
        max_concurrency: int,
        ttl_s: float = 300.0,
        priority: int = 3,
        preemptible: bool = False,
        allow_preemption: bool = False,
        total_gpus: int = 0,
        required_gpus: int = 0,
        total_vram_mib: int = 0,
        required_vram_mib: int = 0,
        total_cpu_cores: int = 4,
        required_cpu_cores: int = 0,
        exclusive_device_lock: bool = False,
        elasticity_class: str = "FUNGIBLE_ELASTIC",
        orchestrator_id: str = "",
        topic_id: str = "",
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Atomic host-level elastic resource reservation with strict priority preemption on Class A hosts.

        Invariants:
          - Class B (`NON_FUNGIBLE_EXCLUSIVE` / `exclusive_device_lock=True`) is NEVER preempted and enforces
            strict mutual exclusion (`active_cnt == 0`) so wet-lab assays, robotics arms, and bare-metal perf
            hosts never suffer noisy neighbors or mid-run eviction.
          - Class C (`SEALED_ONLY`) is NEVER preempted by untrusted work.
          - Class A (`FUNGIBLE_ELASTIC`) packs concurrent slots/GPUs/VRAM/CPUs and, when `allow_preemption=True`,
            atomically evicts the minimal set of strictly lower-priority (`existing.priority > priority`)
            preemptible (`preemptible = 1`) reservations (newest first to minimize wasted work).
        """
        now = time.time()
        req_gpus = max(0, int(required_gpus))
        req_vram = max(0, int(required_vram_mib))
        req_cpus = max(0, int(required_cpu_cores))
        eff_max_conc = max(1, int(max_concurrency))
        is_fungible = elasticity_class == "FUNGIBLE_ELASTIC" and not exclusive_device_lock

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE capacity_reservations SET status = 'EXPIRED' WHERE status = 'RESERVED' AND expires_at < ?",
                    (now,),
                )
                active_rows = conn.execute(
                    """
                    SELECT reservation_id, attempt_id, stage, priority, preemptible,
                           gpus_reserved, vram_mib_reserved, cpu_cores_reserved,
                           exclusive_lock, execution_id, orchestrator_id, topic_id, created_at
                    FROM capacity_reservations
                    WHERE harness_id = ? AND status = 'RESERVED'
                    ORDER BY priority DESC, created_at DESC
                    """,
                    (harness_id,),
                ).fetchall()

                # Exclusive device lock: zero co-location and zero preemption
                if exclusive_device_lock or any(int(r["exclusive_lock"]) == 1 for r in active_rows):
                    if active_rows:
                        conn.execute("COMMIT")
                        return None, []
                    if req_gpus > total_gpus or req_vram > total_vram_mib:
                        conn.execute("COMMIT")
                        return None, []
                    res_id = new_id("cap")
                    conn.execute(
                        """
                        INSERT INTO capacity_reservations
                        (reservation_id, harness_id, profile_id, attempt_id, stage, status, expires_at, created_at,
                         priority, preemptible, gpus_reserved, vram_mib_reserved, cpu_cores_reserved,
                         exclusive_lock, orchestrator_id, topic_id)
                        VALUES (?, ?, ?, ?, ?, 'RESERVED', ?, ?, ?, 0, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            res_id, harness_id, profile_id, attempt_id, stage, now + ttl_s, now,
                            int(priority), req_gpus, req_vram, req_cpus, orchestrator_id, topic_id,
                        ),
                    )
                    conn.execute("COMMIT")
                    return res_id, []

                # Host static envelope checks
                if (total_gpus > 0 and req_gpus > total_gpus) or (req_gpus > 0 and total_gpus <= 0):
                    conn.execute("COMMIT")
                    return None, []
                if (total_vram_mib > 0 and req_vram > total_vram_mib) or (req_vram > 0 and total_vram_mib <= 0):
                    conn.execute("COMMIT")
                    return None, []
                if total_cpu_cores > 0 and req_cpus > total_cpu_cores:
                    conn.execute("COMMIT")
                    return None, []

                used_slots = len(active_rows)
                used_gpus = sum(int(r["gpus_reserved"]) for r in active_rows)
                used_vram = sum(int(r["vram_mib_reserved"]) for r in active_rows)
                used_cpus = sum(int(r["cpu_cores_reserved"]) for r in active_rows)

                def _fits(slots_u: int, gpus_u: int, vram_u: int, cpus_u: int) -> bool:
                    if slots_u + 1 > eff_max_conc:
                        return False
                    if total_gpus > 0 and gpus_u + req_gpus > total_gpus:
                        return False
                    if total_vram_mib > 0 and vram_u + req_vram > total_vram_mib:
                        return False
                    if total_cpu_cores > 0 and req_cpus > 0 and cpus_u + req_cpus > total_cpu_cores:
                        return False
                    return True

                evicted: list[dict[str, Any]] = []
                if not _fits(used_slots, used_gpus, used_vram, used_cpus):
                    if not (allow_preemption and is_fungible):
                        conn.execute("COMMIT")
                        return None, []
                    # Select minimal victim set of strictly lower-priority preemptible jobs
                    cur_slots, cur_gpus, cur_vram, cur_cpus = used_slots, used_gpus, used_vram, used_cpus
                    victims: list[sqlite3.Row] = []
                    for r in active_rows:
                        if int(r["preemptible"]) != 1:
                            continue
                        if int(r["priority"]) <= int(priority):
                            continue
                        victims.append(r)
                        cur_slots -= 1
                        cur_gpus -= int(r["gpus_reserved"])
                        cur_vram -= int(r["vram_mib_reserved"])
                        cur_cpus -= int(r["cpu_cores_reserved"])
                        if _fits(cur_slots, cur_gpus, cur_vram, cur_cpus):
                            break
                    if not _fits(cur_slots, cur_gpus, cur_vram, cur_cpus):
                        conn.execute("COMMIT")
                        return None, []
                    for v in victims:
                        conn.execute(
                            "UPDATE capacity_reservations SET status = 'PREEMPTED' WHERE reservation_id = ?",
                            (v["reservation_id"],),
                        )
                        evicted.append(
                            {
                                "reservation_id": v["reservation_id"],
                                "attempt_id": v["attempt_id"],
                                "execution_id": v["execution_id"] or "",
                                "stage": v["stage"],
                                "priority": int(v["priority"]),
                                "orchestrator_id": v["orchestrator_id"] or "",
                                "topic_id": v["topic_id"] or "",
                            }
                        )

                res_id = new_id("cap")
                eff_preemptible = 1 if (preemptible and is_fungible) else 0
                conn.execute(
                    """
                    INSERT INTO capacity_reservations
                    (reservation_id, harness_id, profile_id, attempt_id, stage, status, expires_at, created_at,
                     priority, preemptible, gpus_reserved, vram_mib_reserved, cpu_cores_reserved,
                     exclusive_lock, orchestrator_id, topic_id)
                    VALUES (?, ?, ?, ?, ?, 'RESERVED', ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        res_id, harness_id, profile_id, attempt_id, stage, now + ttl_s, now,
                        int(priority), eff_preemptible, req_gpus, req_vram, req_cpus, orchestrator_id, topic_id,
                    ),
                )
                conn.execute("COMMIT")
                return res_id, evicted
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def bind_reservation_execution(self, reservation_id: str, execution_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE capacity_reservations SET execution_id = ? WHERE reservation_id = ?",
                    (execution_id, reservation_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_host_utilization(self, harness_id: str) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT priority, preemptible, gpus_reserved, vram_mib_reserved, cpu_cores_reserved, exclusive_lock
                FROM capacity_reservations
                WHERE harness_id = ? AND status = 'RESERVED' AND expires_at >= ?
                """,
                (harness_id, now),
            ).fetchall()
            return {
                "harness_id": harness_id,
                "active_slots": len(rows),
                "preemptible_slots": sum(1 for r in rows if int(r["preemptible"]) == 1),
                "gpus_reserved": sum(int(r["gpus_reserved"]) for r in rows),
                "vram_mib_reserved": sum(int(r["vram_mib_reserved"]) for r in rows),
                "cpu_cores_reserved": sum(int(r["cpu_cores_reserved"]) for r in rows),
                "exclusive_locked": any(int(r["exclusive_lock"]) == 1 for r in rows),
            }

    def list_active_reservations(self, harness_id: str | None = None) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            if harness_id:
                rows = conn.execute(
                    "SELECT * FROM capacity_reservations WHERE harness_id = ? AND status = 'RESERVED' AND expires_at >= ?",
                    (harness_id, now),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM capacity_reservations WHERE status = 'RESERVED' AND expires_at >= ?",
                    (now,),
                ).fetchall()
            return [dict(r) for r in rows]

    def release_capacity_slot(self, reservation_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE capacity_reservations SET status = 'RELEASED' WHERE reservation_id = ? AND status = 'RESERVED'",
                    (reservation_id,),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # =========================================================================
    # FormalGen Typed Mechanisms, Compositions, Proof Certificates & Links
    # =========================================================================

    def store_mechanism_revision(self, mech: Any) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO formal_mechanisms (digest, mechanism_id, revision, vertical, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mech.digest,
                        mech.mechanism_id,
                        mech.revision,
                        mech.vertical.value,
                        json.dumps(
                            {
                                "name": mech.name,
                                "source_work_id": mech.source_work_id,
                                "source_span_id": mech.source_span_id,
                                "input_ports": [p.to_dict() for p in mech.input_ports],
                                "output_ports": [p.to_dict() for p in mech.output_ports],
                                "component_laws": [l.to_dict() for l in mech.component_laws],
                                "parameter_domains": {k: list(v) for k, v in mech.parameter_domains.items()},
                                "assumptions": list(mech.assumptions),
                            }
                        ),
                        mech.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return mech.digest
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def store_composition_revision(self, comp: Any) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO formal_compositions (digest, composition_id, feasibility_status, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        comp.digest,
                        comp.composition_id,
                        comp.feasibility_status.value,
                        json.dumps(
                            {
                                "parent_mechanism_digests": list(comp.parent_mechanism_digests),
                                "wired_ports": [list(x) for x in comp.wired_ports],
                                "adapters_used": [a.to_dict() for a in comp.adapters_used],
                                "shared_parameter_domains": {k: list(v) for k, v in comp.shared_parameter_domains.items()},
                                "feasibility_witness": comp.feasibility_witness,
                                "incompatibility_reasons": list(comp.incompatibility_reasons),
                                "omitted_nonlinear_constraints": list(comp.omitted_nonlinear_constraints),
                            }
                        ),
                        comp.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return comp.digest
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def store_proof_obligation(self, obl: Any) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO proof_obligations (digest, obligation_id, composition_digest, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        obl.digest,
                        obl.obligation_id,
                        obl.parent_composition_digest,
                        json.dumps(
                            {
                                "property_name": obl.property_name,
                                "frozen_statement": obl.frozen_statement,
                                "model_definition_digest": obl.model_definition_digest,
                                "assumptions_digest": obl.assumptions_digest,
                                "toolchain_version": obl.toolchain_version,
                                "allowed_axioms": list(obl.allowed_axioms),
                                "checker_capability_id": obl.checker_capability_id,
                            }
                        ),
                        obl.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return obl.digest
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def store_proof_certificate(self, cert: Any) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO proof_certificates
                    (certificate_id, obligation_id, obligation_digest, disposition, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cert.certificate_id,
                        cert.obligation_id,
                        cert.obligation_digest,
                        cert.disposition.value,
                        json.dumps(
                            {
                                "proof_bytes_digest": cert.proof_bytes_digest,
                                "checker_identity": cert.checker_identity,
                                "toolchain_fingerprint": cert.toolchain_fingerprint,
                                "axioms_used": list(cert.axioms_used),
                                "parent_certificate_ids": list(cert.parent_certificate_ids),
                                "replay_receipt_signature": cert.replay_receipt_signature,
                                "counterexample_witness": cert.counterexample_witness,
                                "unresolved_reason": cert.unresolved_reason,
                            }
                        ),
                        cert.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return cert.certificate_id
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def store_prediction_link(self, link: Any) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO prediction_links
                    (link_id, certificate_id, empirical_claim_id, formal_disposition,
                     empirical_status, model_mismatch_detected, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        link.link_id,
                        link.certificate_id,
                        link.empirical_claim_id,
                        link.formal_disposition.value,
                        link.empirical_status,
                        1 if link.model_mismatch_detected else 0,
                        json.dumps(
                            {
                                "prediction_summary": link.prediction_summary,
                                "protocol_id": link.protocol_id,
                                "calibration_notes": link.calibration_notes,
                            }
                        ),
                        link.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return link.link_id
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_proof_certificates(self, disposition: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if disposition:
                rows = conn.execute("SELECT * FROM proof_certificates WHERE disposition = ?", (disposition,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM proof_certificates").fetchall()
            return [
                {
                    "certificate_id": r["certificate_id"],
                    "obligation_id": r["obligation_id"],
                    "obligation_digest": r["obligation_digest"],
                    "disposition": r["disposition"],
                    **json.loads(r["payload_json"]),
                }
                for r in rows
            ]

    def list_prediction_links(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM prediction_links").fetchall()
            return [
                {
                    "link_id": r["link_id"],
                    "certificate_id": r["certificate_id"],
                    "empirical_claim_id": r["empirical_claim_id"],
                    "formal_disposition": r["formal_disposition"],
                    "empirical_status": r["empirical_status"],
                    "model_mismatch_detected": bool(r["model_mismatch_detected"]),
                    **json.loads(r["payload_json"]),
                }
                for r in rows
            ]

    def list_topic_clusters(self, vertical: DomainVertical | None = None) -> list[TopicCluster]:
        with self._lock, self._connect() as conn:
            if vertical is None:
                rows = conn.execute("SELECT * FROM topic_clusters").fetchall()
            else:
                rows = conn.execute("SELECT * FROM topic_clusters WHERE vertical = ?", (vertical.value,)).fetchall()
            return [
                TopicCluster(
                    topic_id=r["topic_id"],
                    parent_topic_id=r["parent_topic_id"],
                    vertical=DomainVertical(r["vertical"]),
                    assigned_orchestrator_id=r["assigned_orchestrator_id"],
                    human_boost_weight=r["human_boost_weight"],
                    human_mute_mask=r["human_mute_mask"],
                    priority_potential=r["priority_potential"],
                    saturation_score=r["saturation_score"],
                    updated_epoch=r["updated_epoch"],
                    topic_revision=int(r["topic_revision"]) if "topic_revision" in r.keys() and r["topic_revision"] else 1,
                    admission_state=TopicAdmissionState(r["admission_state"]) if "admission_state" in r.keys() and r["admission_state"] else TopicAdmissionState.APPROVED,
                )
                for r in rows
            ]

    def register_assumption(self, predicate_spec: dict[str, Any], vertical: DomainVertical) -> AssumptionRecord:
        c_hash = sha256_hex(canonical_json_bytes(predicate_spec))
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM assumptions WHERE canonical_hash = ?", (c_hash,)
                ).fetchone()
                if existing:
                    conn.execute("COMMIT")
                    return self._row_to_assumption(existing)
                aid = new_id("asm")
                epoch = self.current_epoch()
                conn.execute(
                    """
                    INSERT INTO assumptions (assumption_id, canonical_hash, vertical, predicate_spec_json, status, created_epoch)
                    VALUES (?, ?, ?, ?, 'HELD', ?)
                    """,
                    (aid, c_hash, vertical.value, json.dumps(predicate_spec, sort_keys=True), epoch),
                )
                conn.execute("COMMIT")
                return AssumptionRecord(
                    assumption_id=aid,
                    canonical_hash=c_hash,
                    vertical=vertical,
                    predicate_spec=predicate_spec,
                    status="HELD",
                    created_epoch=epoch,
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def register_artifact_with_ancestry(self, artifact: ArtifactRecord) -> None:
        """Register artifact and atomically maintain transitive epistemic ancestry closure (Invariant I2)."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                epoch = artifact.created_epoch or self.current_epoch()
                conn.execute(
                    """
                    INSERT OR IGNORE INTO artifacts
                    (artifact_hash, kind, is_foundational_runtime, storage_uri, lockfile_hash,
                     ast_footprint_manifest_json, source_layer0_repo_sha, created_epoch)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        artifact.artifact_hash,
                        artifact.kind.value,
                        1 if artifact.is_foundational_runtime else 0,
                        artifact.storage_uri,
                        artifact.lockfile_hash,
                        json.dumps(artifact.ast_footprint_manifest),
                        artifact.source_layer0_repo_sha,
                        epoch,
                    ),
                )

                if not artifact.is_foundational_runtime:
                    conn.execute(
                        "INSERT OR IGNORE INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth) VALUES (?, ?, 0)",
                        (artifact.artifact_hash, artifact.artifact_hash),
                    )
                    for p_hash in artifact.parent_hashes:
                        if p_hash == artifact.artifact_hash:
                            continue
                        # Ensure parent exists (auto-stub if external)
                        parent_row = conn.execute(
                            "SELECT is_foundational_runtime FROM artifacts WHERE artifact_hash = ?", (p_hash,)
                        ).fetchone()
                        if parent_row is None:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO artifacts
                                (artifact_hash, kind, is_foundational_runtime, storage_uri, created_epoch)
                                VALUES (?, 'CODE_REPO', 0, ?, ?)
                                """,
                                (p_hash, f"cas://auto/{p_hash}", epoch),
                            )
                            conn.execute(
                                "INSERT OR IGNORE INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth) VALUES (?, ?, 0)",
                                (p_hash, p_hash),
                            )
                            parent_is_foundational = False
                        else:
                            parent_is_foundational = bool(parent_row["is_foundational_runtime"])

                        conn.execute(
                            "INSERT OR IGNORE INTO artifact_direct_parents (child_hash, parent_hash) VALUES (?, ?)",
                            (artifact.artifact_hash, p_hash),
                        )
                        if not parent_is_foundational:
                            anc_rows = conn.execute(
                                "SELECT ancestor_hash, min_depth FROM artifact_epistemic_ancestry WHERE descendant_hash = ?",
                                (p_hash,),
                            ).fetchall()
                            for anc in anc_rows:
                                new_depth = int(anc["min_depth"]) + 1
                                conn.execute(
                                    """
                                    INSERT INTO artifact_epistemic_ancestry (descendant_hash, ancestor_hash, min_depth)
                                    VALUES (?, ?, ?)
                                    ON CONFLICT(descendant_hash, ancestor_hash) DO UPDATE SET
                                        min_depth = MIN(artifact_epistemic_ancestry.min_depth, excluded.min_depth)
                                    """,
                                    (artifact.artifact_hash, anc["ancestor_hash"], new_depth),
                                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_transitive_artifact_lineage(self, artifact_hash: str) -> frozenset[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT ancestor_hash FROM artifact_epistemic_ancestry WHERE descendant_hash = ?",
                (artifact_hash,),
            ).fetchall()
            return frozenset(r["ancestor_hash"] for r in rows)

    def assert_oracle_independence(
        self, candidate_hash: str, contract_id: str, baseline_hash: str | None = None
    ) -> bool:
        """Invariant I2: O(1) fail-closed indexed intersection check between A_ep*(cand) and A_ep*(O_c)."""
        with self._lock, self._connect() as conn:
            return self._assert_oracle_independence_tx(conn, candidate_hash, contract_id, baseline_hash=baseline_hash)

    def _assert_oracle_independence_tx(
        self, conn: sqlite3.Connection, candidate_hash: str, contract_id: str,
        baseline_hash: str | None = None,
    ) -> bool:
        """Fail-closed Invariant I2 check: requires registered contract AND registered artifacts."""
        if not candidate_hash or not contract_id:
            return False
        row = conn.execute(
            "SELECT oracle_root_artifact_hashes_json FROM evaluation_contracts WHERE contract_id = ?",
            (contract_id,),
        ).fetchone()
        if row is None:
            return False

        cand_exists = conn.execute(
            "SELECT is_foundational_runtime FROM artifacts WHERE artifact_hash = ?",
            (candidate_hash,),
        ).fetchone()
        if cand_exists is None:
            return False

        check_hashes = [candidate_hash]
        if baseline_hash:
            base_exists = conn.execute(
                "SELECT 1 FROM artifacts WHERE artifact_hash = ?",
                (baseline_hash,),
            ).fetchone()
            if base_exists is None:
                return False
            check_hashes.append(baseline_hash)

        oracle_roots: list[str] = json.loads(row["oracle_root_artifact_hashes_json"])
        if not oracle_roots:
            return True
        orac_ph = ",".join("?" for _ in oracle_roots)
        cand_ph = ",".join("?" for _ in check_hashes)
        overlap = conn.execute(
            f"""
            SELECT 1
            FROM artifact_epistemic_ancestry cand_anc
            JOIN artifact_epistemic_ancestry orac_anc
              ON cand_anc.ancestor_hash = orac_anc.ancestor_hash
            WHERE cand_anc.descendant_hash IN ({cand_ph})
              AND orac_anc.descendant_hash IN ({orac_ph})
            LIMIT 1
            """,
            (*check_hashes, *oracle_roots),
        ).fetchone()
        return overlap is None

    def register_evaluation_contract(self, contract: EvaluationContract) -> None:
        # Ensure all oracle roots are registered as non-foundational epistemic artifacts
        for oh in contract.oracle_root_artifact_hashes:
            self.register_artifact_with_ancestry(
                ArtifactRecord(
                    artifact_hash=oh,
                    kind=ArtifactKind.DATASET_SHARD,
                    storage_uri=contract.sealed_oracle_shard_ref,
                    is_foundational_runtime=False,
                    created_epoch=contract.created_epoch,
                )
            )
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO evaluation_contracts (
                        contract_id, vertical, contract_version, harness_image_digest,
                        subset_oracle_uri, sealed_oracle_shard_ref, oracle_root_artifact_hashes_json,
                        primary_metric_spec_json, rope_delta_min, pareto_constraints_json,
                        invariants_spec_json, holdout_queries_used, holdout_query_budget,
                        thresholdout_active, thresholdout_params_json, contract_status, created_epoch,
                        required_capability_id, auxiliary_operations_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        contract.contract_id,
                        contract.vertical.value,
                        contract.contract_version,
                        contract.harness_image_digest,
                        contract.subset_oracle_uri,
                        contract.sealed_oracle_shard_ref,
                        json.dumps(list(contract.oracle_root_artifact_hashes)),
                        json.dumps(contract.primary_metric_spec),
                        contract.rope_delta_min,
                        json.dumps(contract.pareto_constraints),
                        json.dumps(contract.invariants_spec),
                        contract.holdout_queries_used,
                        contract.holdout_query_budget,
                        1 if contract.thresholdout_active else 0,
                        json.dumps(contract.thresholdout_params),
                        contract.contract_status,
                        contract.created_epoch or self.current_epoch(),
                        contract.required_capability_id,
                        json.dumps(contract.auxiliary_operations),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_contract(self, contract_id: str) -> EvaluationContract | None:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM evaluation_contracts WHERE contract_id = ?", (contract_id,)
            ).fetchone()
            return self._row_to_contract(r) if r else None

    def rotate_contract_oracle_shard(
        self, contract_id: str, new_shard_ref: str, new_oracle_roots: Sequence[str], new_budget: int | None = None
    ) -> EvaluationContract:
        """Rotate an exhausted contract's sealed holdout shard and reset holdout_queries_used."""
        for oh in new_oracle_roots:
            self.register_artifact_with_ancestry(
                ArtifactRecord(
                    artifact_hash=oh,
                    kind=ArtifactKind.DATASET_SHARD,
                    storage_uri=new_shard_ref,
                    is_foundational_runtime=False,
                )
            )
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM evaluation_contracts WHERE contract_id = ?", (contract_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown contract_id: {contract_id}")
                budget = new_budget or int(row["holdout_query_budget"])
                conn.execute(
                    """
                    UPDATE evaluation_contracts
                    SET sealed_oracle_shard_ref = ?,
                        oracle_root_artifact_hashes_json = ?,
                        holdout_queries_used = 0,
                        holdout_query_budget = ?,
                        thresholdout_active = 0,
                        contract_status = 'ACTIVE',
                        contract_version = contract_version + 1
                    WHERE contract_id = ?
                    """,
                    (new_shard_ref, json.dumps(list(new_oracle_roots)), budget, contract_id),
                )
                updated = conn.execute(
                    "SELECT * FROM evaluation_contracts WHERE contract_id = ?", (contract_id,)
                ).fetchone()
                conn.execute("COMMIT")
                return self._row_to_contract(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # =========================================================================
    # Fencing Watermarks (Invariant I4) & Edge Acyclicity (Invariant I1)
    # =========================================================================

    def upsert_fencing_watermark(self, lease_key: str, fencing_token: int, charter_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO lease_fencing_watermarks (lease_key, max_fencing_token, active_charter_id, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(lease_key) DO UPDATE SET
                        max_fencing_token = MAX(lease_fencing_watermarks.max_fencing_token, excluded.max_fencing_token),
                        active_charter_id = CASE
                            WHEN excluded.max_fencing_token >= lease_fencing_watermarks.max_fencing_token
                            THEN excluded.active_charter_id
                            ELSE lease_fencing_watermarks.active_charter_id
                        END,
                        updated_at = excluded.updated_at
                    """,
                    (lease_key, fencing_token, charter_id, time.time()),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _insert_edge_tx(
        self,
        conn: sqlite3.Connection,
        src_claim_id: str,
        dst_claim_id: str,
        kind: EdgeKind,
        epoch: int,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if src_claim_id == dst_claim_id:
            raise AcyclicityViolationError(f"Self-loop disallowed: {src_claim_id}")

        # Invariant I1: Unbounded exact reachability check from dst -> src across DERIVES_FROM / SUPERSEDES
        if kind in (EdgeKind.DERIVES_FROM, EdgeKind.SUPERSEDES):
            visited: set[str] = {dst_claim_id}
            queue: deque[str] = deque([dst_claim_id])
            while queue:
                curr = queue.popleft()
                if curr == src_claim_id:
                    raise AcyclicityViolationError(
                        f"INVARIANT_I1_VIOLATION: Edge ({src_claim_id} -> {dst_claim_id}, {kind.value}) introduces a cycle"
                    )
                rows = conn.execute(
                    "SELECT dst_claim_id FROM dag_edges WHERE src_claim_id = ? AND kind IN ('DERIVES_FROM', 'SUPERSEDES')",
                    (curr,),
                ).fetchall()
                for r in rows:
                    nxt = r["dst_claim_id"]
                    if nxt == src_claim_id:
                        raise AcyclicityViolationError(
                            f"INVARIANT_I1_VIOLATION: Edge ({src_claim_id} -> {dst_claim_id}, {kind.value}) introduces a cycle"
                        )
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

        edge_id = new_id("edge")
        conn.execute(
            """
            INSERT OR IGNORE INTO dag_edges (edge_id, src_claim_id, dst_claim_id, kind, metadata_json, created_epoch)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (edge_id, src_claim_id, dst_claim_id, kind.value, json.dumps(metadata or {}), epoch),
        )
        return edge_id

    def add_edge(
        self, src_claim_id: str, dst_claim_id: str, kind: EdgeKind, metadata: dict[str, Any] | None = None
    ) -> str:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                epoch = self.current_epoch()
                eid = self._insert_edge_tx(conn, src_claim_id, dst_claim_id, kind, epoch, metadata)
                conn.execute("COMMIT")
                return eid
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # =========================================================================
    # Staging External Baselines & Optimistic MVCC Verified Commit Protocol
    # =========================================================================

    def insert_claim_direct(self, claim: ClaimRecord) -> int:
        """Insert a baseline/staged claim (e.g. EXTERNAL_UNREPRODUCED or reproduced baseline)."""
        if claim.status == EpistemicStatus.VERIFIED_CLAIM and not (claim.verifier_signature and claim.verifier_key_id):
            raise SignatureVerificationError("VERIFIED_CLAIM requires verifier_key_id and verifier_signature")
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                epoch = self._next_epoch(conn)
                claim.dag_epoch_commit = epoch
                self._insert_claim_row(conn, claim)
                delta = self._emit_outbox(
                    conn,
                    epoch,
                    f"CLAIM_{claim.status.value}",
                    claim.topic_id,
                    {"claim_id": claim.claim_id, "status": claim.status.value},
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return epoch

    def promote_external_baseline(
        self,
        claim_id: str,
        reproduced: bool,
        verifier_key_id: str,
        verifier_signature: str,
        repro_stats: dict[str, Any],
        evidence_mode: EvidenceMode = EvidenceMode.MEASURED_REAL,
    ) -> int:
        """Transition EXTERNAL_UNREPRODUCED -> VERIFIED_CLAIM (if MEASURED) or FIXTURE_VERIFIED (if FIXTURE) or FALSIFIED_PATH."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Unknown claim_id: {claim_id}")
                epoch = self._next_epoch(conn)
                if reproduced:
                    target_status = (
                        EpistemicStatus.FIXTURE_VERIFIED.value
                        if evidence_mode == EvidenceMode.SIMULATION_FIXTURE
                        else EpistemicStatus.VERIFIED_CLAIM.value
                    )
                    conn.execute(
                        """
                        UPDATE claims
                        SET status = ?,
                            statistics_json = ?,
                            verifier_key_id = ?,
                            verifier_signature = ?,
                            evidence_mode = ?,
                            dag_epoch_commit = ?
                        WHERE claim_id = ?
                        """,
                        (target_status, json.dumps(repro_stats), verifier_key_id, verifier_signature, evidence_mode.value, epoch, claim_id),
                    )
                    ev_type = "BASELINE_REPRODUCED_VERIFIED" if target_status == EpistemicStatus.VERIFIED_CLAIM.value else "BASELINE_FIXTURE_STAGED"
                else:
                    conn.execute(
                        """
                        UPDATE claims
                        SET status = 'FALSIFIED_PATH',
                            failure_taxonomy_json = ?,
                            statistics_json = ?,
                            evidence_mode = ?,
                            dag_epoch_commit = ?
                        WHERE claim_id = ?
                        """,
                        (json.dumps(["EXTERNAL_REPRODUCTION_FAILURE"]), json.dumps(repro_stats), evidence_mode.value, epoch, claim_id),
                    )
                    ev_type = "BASELINE_REPRODUCTION_FAILED"
                delta = self._emit_outbox(conn, epoch, ev_type, row["topic_id"], {"claim_id": claim_id, "evidence_mode": evidence_mode.value})
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return epoch

    def commit_verified_bundle(
        self,
        claim: ClaimRecord,
        lease_key: str,
        fencing_token: int,
        attestation_payload: bytes,
        attestation_signature_hex: str,
        verifier_key_id: str,
        bypass_signature_check: bool = False,
        supersedes_baseline: bool = True,
        allow_fixture_promotion: bool = False,
        projection_payload: dict[str, Any] | None = None,
        skip_holdout_increment: bool = False,
        lease_id: str | None = None,
        expected_bundle_digest: str | None = None,
    ) -> CommitResult:
        """Optimistic MVCC Commit & AST-Orthogonality Rebase Triage (Subsystem 1 Section 4.2)."""
        if claim.evidence_mode == EvidenceMode.SIMULATION_FIXTURE and not allow_fixture_promotion:
            raise FixturePromotionBlockedError(
                "Canonical VERIFIED_CLAIM promotion blocked for SIMULATION_FIXTURE evidence_mode. "
                "Use a measured executor or enable isolated fixture namespace."
            )

        if not bypass_signature_check:
            pub = self.trusted_verifier_keys.get(verifier_key_id)
            if pub is None:
                raise SignatureVerificationError(f"Untrusted verifier_key_id: {verifier_key_id}")
            sig_bytes = bytes.fromhex(attestation_signature_hex)
            if not Ed25519KeyPair.verify_with_public_bytes(pub, sig_bytes, attestation_payload):
                raise SignatureVerificationError("Invalid Ed25519 VerifierAttestation signature")

        claim.verifier_key_id = verifier_key_id
        claim.verifier_signature = attestation_signature_hex
        target_verified_status = (
            EpistemicStatus.FIXTURE_VERIFIED
            if claim.evidence_mode == EvidenceMode.SIMULATION_FIXTURE
            else EpistemicStatus.VERIFIED_CLAIM
        )

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                # Step 2: Invariant I4 (Strict Equality Fencing Token + Live Lease Subject Validation)
                wm = conn.execute(
                    "SELECT * FROM lease_fencing_watermarks WHERE lease_key = ?", (lease_key,)
                ).fetchone()
                if wm is None or fencing_token != int(wm["max_fencing_token"]):
                    raise StaleFencingTokenError(
                        f"Lease preempted or token mismatch: token {fencing_token} != watermark {wm['max_fencing_token'] if wm else 'NONE'}"
                    )
                if lease_id:
                    # Verify live lease row in the SAME commit transaction (closes preflight-to-commit TOCTOU gap!)
                    has_al = conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='active_leases'"
                    ).fetchone()
                    if has_al is not None:
                        rev = conn.execute(
                            "SELECT 1 FROM revoked_lease_tokens WHERE lease_id = ?", (lease_id,)
                        ).fetchone()
                        al = conn.execute(
                            "SELECT * FROM active_leases WHERE lease_id = ?", (lease_id,)
                        ).fetchone()
                        if rev is not None or al is None:
                            raise StaleFencingTokenError(f"Lease {lease_id} is no longer active or was revoked")
                        if int(al["fencing_token"]) != fencing_token or float(al["expires_at"]) < time.time():
                            raise StaleFencingTokenError(f"Lease {lease_id} expired or fencing token mismatch")
                        if al["contract_id"] != claim.contract_id:
                            raise StaleFencingTokenError(f"Lease {lease_id} contract mismatch")
                        if al["candidate_artifact_hash"] and al["candidate_artifact_hash"] != claim.artifact_hash:
                            raise StaleFencingTokenError(f"Lease {lease_id} candidate artifact mismatch")
                        if expected_bundle_digest and al["bundle_digest"] and al["bundle_digest"] != expected_bundle_digest:
                            raise StaleFencingTokenError(f"Lease {lease_id} bundle digest mismatch")

                # Step 3: Invariant I2 (Fail-Closed Oracle Independence on Candidate + Baseline)
                base_art = None
                if claim.target_baseline_id:
                    brow = conn.execute("SELECT artifact_hash FROM claims WHERE claim_id = ?", (claim.target_baseline_id,)).fetchone()
                    if brow is not None:
                        base_art = brow["artifact_hash"]
                if not self._assert_oracle_independence_tx(conn, claim.artifact_hash, claim.contract_id, baseline_hash=base_art):
                    raise OracleCycleViolationError(
                        f"Candidate artifact {claim.artifact_hash[:12]} failed fail-closed Oracle Independence check"
                    )

                # Step 4: Invariant I5 (Holdout Query Budget & Online FDR Accounting)
                contract_row = conn.execute(
                    "SELECT * FROM evaluation_contracts WHERE contract_id = ?", (claim.contract_id,)
                ).fetchone()
                if contract_row is None:
                    raise KeyError(f"Unknown evaluation_contract: {claim.contract_id}")
                used = int(contract_row["holdout_queries_used"])
                budget = int(contract_row["holdout_query_budget"])
                if not skip_holdout_increment:
                    if contract_row["contract_status"] != "ACTIVE" or used >= budget:
                        raise OracleExhaustedError(
                            f"Sealed holdout exhausted ({used}/{budget}) for contract {claim.contract_id}"
                        )
                    new_used = used + 1
                    thresholdout_on = 1 if (new_used >= int(0.7 * budget)) else int(contract_row["thresholdout_active"])
                    new_status = "ORACLE_EXHAUSTED" if new_used >= budget else "ACTIVE"
                    conn.execute(
                        """
                        UPDATE evaluation_contracts
                        SET holdout_queries_used = ?, thresholdout_active = ?, contract_status = ?
                        WHERE contract_id = ?
                        """,
                        (new_used, thresholdout_on, new_status, claim.contract_id),
                    )
                conn.execute(
                    """
                    UPDATE vertical_fdr_epochs
                    SET tests_conducted = tests_conducted + 1,
                        discoveries_count = discoveries_count + 1
                    WHERE vertical = ? AND is_active = 1
                    """,
                    (claim.vertical.value,),
                )

                # Step 5: SOTA Staleness Detection (MVCC Conflict Check)
                newer_sota_rows = []
                if claim.target_baseline_id:
                    newer_sota_rows = conn.execute(
                        """
                        SELECT c.*
                        FROM claims c
                        JOIN dag_edges e ON e.src_claim_id = c.claim_id
                        WHERE e.dst_claim_id = ?
                          AND e.kind = 'SUPERSEDES'
                          AND c.contract_id = ?
                          AND c.status IN ('VERIFIED_CLAIM', 'FIXTURE_VERIFIED')
                          AND c.dag_epoch_commit > ?
                        ORDER BY c.dag_epoch_commit ASC
                        """,
                        (claim.target_baseline_id, claim.contract_id, claim.dag_epoch_read),
                    ).fetchall()

                # Step 6: AST / Component Orthogonality Rebase Triage (Hazard #5 / Invariant I6)
                new_epoch = self._next_epoch(conn)
                claim.dag_epoch_commit = new_epoch

                if not newer_sota_rows:
                    claim.status = target_verified_status
                    self._insert_claim_row(conn, claim)
                    if claim.target_baseline_id:
                        self._insert_edge_tx(conn, claim.claim_id, claim.target_baseline_id, EdgeKind.DERIVES_FROM, new_epoch)
                        if supersedes_baseline:
                            self._insert_edge_tx(
                                conn, claim.claim_id, claim.target_baseline_id, EdgeKind.SUPERSEDES, new_epoch
                            )
                            conn.execute(
                                "UPDATE claims SET status = 'SUPERSEDED' WHERE claim_id = ? AND status IN ('VERIFIED_CLAIM', 'FIXTURE_VERIFIED')",
                                (claim.target_baseline_id,),
                            )
                    delta = self._emit_outbox(
                        conn,
                        new_epoch,
                        "CLAIM_VERIFIED" if target_verified_status == EpistemicStatus.VERIFIED_CLAIM else "CLAIM_FIXTURE_VERIFIED",
                        claim.topic_id,
                        {
                            "claim_id": claim.claim_id,
                            "status": target_verified_status.value,
                            "evidence_mode": claim.evidence_mode.value,
                            "target_baseline_id": claim.target_baseline_id,
                            "supersedes": supersedes_baseline,
                            "ast_footprint_ops": claim.ast_footprint_ops,
                            "projection": projection_payload,
                        },
                    )
                    conn.execute("COMMIT")
                    result = CommitResult(status="COMMITTED", claim_id=claim.claim_id, dag_epoch=new_epoch)
                else:
                    latest_sota = self._row_to_claim(newer_sota_rows[-1])
                    overlap = compute_footprint_overlap(
                        cand_ops=claim.ast_footprint_ops,
                        cand_assumptions=claim.assumption_hashes,
                        sota_ops=latest_sota.ast_footprint_ops,
                        sota_assumptions=latest_sota.assumption_hashes,
                    )
                    if overlap.is_disjoint and overlap.assumptions_compatible:
                        claim.status = target_verified_status
                        self._insert_claim_row(conn, claim)
                        if claim.target_baseline_id:
                            self._insert_edge_tx(
                                conn, claim.claim_id, claim.target_baseline_id, EdgeKind.DERIVES_FROM, new_epoch
                            )
                        delta = self._emit_outbox(
                            conn,
                            new_epoch,
                            "COMPOSITIONAL_MERGE_REQUIRED",
                            claim.topic_id,
                            {
                                "claim_id": claim.claim_id,
                                "status": target_verified_status.value,
                                "evidence_mode": claim.evidence_mode.value,
                                "claim_a": latest_sota.claim_id,
                                "claim_b": claim.claim_id,
                                "contract_id": claim.contract_id,
                                "projection": projection_payload,
                            },
                        )
                        conn.execute("COMMIT")
                        result = CommitResult(
                            status="COMMITTED_ORTHOGONAL_MERGE_QUEUED",
                            claim_id=claim.claim_id,
                            dag_epoch=new_epoch,
                            details={"orthogonal_with": latest_sota.claim_id},
                        )
                    else:
                        claim.status = EpistemicStatus.REBASING
                        self._insert_claim_row(conn, claim)
                        delta = self._emit_outbox(
                            conn,
                            new_epoch,
                            "HEAD_TO_HEAD_REBASE_DISPATCH",
                            claim.topic_id,
                            {
                                "candidate_claim_id": claim.claim_id,
                                "challenger_sota_id": latest_sota.claim_id,
                                "frozen_artifact_hash": claim.artifact_hash,
                                "symbol_overlap": sorted(overlap.symbol_overlap),
                            },
                        )
                        conn.execute("COMMIT")
                        result = CommitResult(
                            status="REBASE_DISPATCHED",
                            claim_id=claim.claim_id,
                            dag_epoch=new_epoch,
                            details={"challenger_sota_id": latest_sota.claim_id},
                        )
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self._notify_subscribers(delta)
        return result

    def debit_contract_holdout_atomic(self, contract_id: str) -> tuple[bool, int, int, bool]:
        """Atomically debit holdout_queries_used BEFORE sealed execution (counts retries & post-access failures)."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT holdout_queries_used, holdout_query_budget, contract_status FROM evaluation_contracts WHERE contract_id = ?",
                    (contract_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False, 0, 0, False
                used = int(row["holdout_queries_used"])
                budget = int(row["holdout_query_budget"])
                if row["contract_status"] != "ACTIVE" or used >= budget:
                    conn.execute("COMMIT")
                    return False, used, budget, True
                new_used = used + 1
                thresh_on = new_used >= int(0.7 * budget)
                new_st = "ORACLE_EXHAUSTED" if new_used >= budget else "ACTIVE"
                conn.execute(
                    "UPDATE evaluation_contracts SET holdout_queries_used = ?, thresholdout_active = ?, contract_status = ? WHERE contract_id = ?",
                    (new_used, 1 if thresh_on else 0, new_st, contract_id),
                )
                conn.execute("COMMIT")
                return True, new_used, budget, thresh_on
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def commit_operational_incident(self, claim: ClaimRecord, reason: str) -> CommitResult:
        """Record non-scientific operational/tamper/exhaustion incidents as OPERATIONAL_BLOCKED."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                new_epoch = self._next_epoch(conn)
                claim.status = EpistemicStatus.OPERATIONAL_BLOCKED
                claim.dag_epoch_commit = new_epoch
                if reason and reason not in claim.failure_taxonomy:
                    claim.failure_taxonomy = tuple(list(claim.failure_taxonomy) + [reason])
                self._insert_claim_row(conn, claim)
                delta = self._emit_outbox(
                    conn,
                    new_epoch,
                    "OPERATIONAL_INCIDENT",
                    claim.topic_id,
                    {"claim_id": claim.claim_id, "reason": reason},
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return CommitResult(status="OPERATIONAL_BLOCKED", claim_id=claim.claim_id, dag_epoch=new_epoch)

    def project_pending_outbox(self, layer0: Any, project_fixtures: bool = True) -> list[str]:
        """Idempotent Transactional Outbox Projector: projects ONLY confirmed verified claims to Layer 0."""
        projected_work_ids: list[str] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dag_epoch_outbox WHERE published = 0 ORDER BY dag_epoch ASC"
            ).fetchall()

        for row in rows:
            ev_type = row["event_type"]
            payload = json.loads(row["payload_json"])
            epoch = int(row["dag_epoch"])
            proj = payload.get("projection")
            status = payload.get("status")

            should_project = (
                proj is not None
                and ev_type in ("CLAIM_VERIFIED", "CLAIM_FIXTURE_VERIFIED", "COMPOSITIONAL_MERGE_REQUIRED")
                and (status == EpistemicStatus.VERIFIED_CLAIM.value or (project_fixtures and status == EpistemicStatus.FIXTURE_VERIFIED.value))
            )
            if should_project:
                cw = layer0.project_autonomous_work(
                    claim_id=payload["claim_id"],
                    title=proj["title"],
                    abstract=proj["abstract"],
                    topic_id=row["topic_id"],
                    vertical=DomainVertical(proj["vertical"]),
                    manuscript_tex=proj.get("manuscript_tex", ""),
                    code_files=proj.get("code_files", {}),
                    metrics=proj.get("metrics", {}),
                    cited_work_ids=proj.get("cited_work_ids", []),
                    assumptions=proj.get("assumptions", []),
                    status_tag=status,
                    evidence_mode=payload.get("evidence_mode", EvidenceMode.SIMULATION_FIXTURE.value),
                )
                projected_work_ids.append(cw.canonical_work_id)

            with self._lock, self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("UPDATE dag_epoch_outbox SET published = 1 WHERE dag_epoch = ?", (epoch,))
                conn.execute("COMMIT")

        return projected_work_ids

    def enqueue_job(
        self,
        job_type: str,
        topic_id: str,
        vertical: DomainVertical,
        payload: dict[str, Any],
        priority: float = 0.5,
        parent_job_id: str | None = None,
        job_id: str | None = None,
    ) -> str:
        jid = job_id or new_id(f"job_{job_type[:3].lower()}")
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO durable_jobs (
                        job_id, job_type, topic_id, vertical, status, priority,
                        payload_json, attempt_count, max_attempts, parent_job_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?, 0, 3, ?, ?, ?)
                    """,
                    (jid, job_type, topic_id, vertical.value, priority, json.dumps(payload), parent_job_id, now, now),
                )
                conn.execute("COMMIT")
                return jid
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim_next_job(self, job_type: str, worker_id: str, vertical: DomainVertical | None = None) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if vertical is None:
                    row = conn.execute(
                        "SELECT * FROM durable_jobs WHERE job_type = ? AND status = 'PENDING' ORDER BY priority DESC, created_at ASC LIMIT 1",
                        (job_type,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM durable_jobs WHERE job_type = ? AND vertical = ? AND status = 'PENDING' ORDER BY priority DESC, created_at ASC LIMIT 1",
                        (job_type, vertical.value),
                    ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                now = time.time()
                conn.execute(
                    "UPDATE durable_jobs SET status = 'RUNNING', claimed_by = ?, attempt_count = attempt_count + 1, updated_at = ? WHERE job_id = ?",
                    (worker_id, now, row["job_id"]),
                )
                conn.execute("COMMIT")
                return {
                    "job_id": row["job_id"],
                    "job_type": row["job_type"],
                    "topic_id": row["topic_id"],
                    "vertical": row["vertical"],
                    "priority": float(row["priority"]),
                    "payload": json.loads(row["payload_json"]),
                    "parent_job_id": row["parent_job_id"],
                    "attempt_count": int(row["attempt_count"]) + 1,
                }
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def complete_job(self, job_id: str, status: str = "COMPLETED", error_message: str | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE durable_jobs SET status = ?, error_message = ?, updated_at = ? WHERE job_id = ?",
                    (status, error_message, time.time(), job_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_jobs(self, job_type: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if job_type:
            clauses.append("job_type = ?")
            params.append(job_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM durable_jobs {where} ORDER BY created_at ASC", params).fetchall()
            return [
                {
                    "job_id": r["job_id"],
                    "job_type": r["job_type"],
                    "topic_id": r["topic_id"],
                    "vertical": r["vertical"],
                    "status": r["status"],
                    "priority": float(r["priority"]),
                    "parent_job_id": r["parent_job_id"],
                    "payload": json.loads(r["payload_json"]),
                    "error_message": r["error_message"],
                }
                for r in rows
            ]

    def commit_falsified_path(
        self,
        claim: ClaimRecord,
        lease_key: str | None = None,
        fencing_token: int | None = None,
    ) -> CommitResult:
        """Commit an isolated FALSIFIED_PATH (negative evidence) into Layer 1."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if lease_key is not None and fencing_token is not None:
                    wm = conn.execute(
                        "SELECT max_fencing_token FROM lease_fencing_watermarks WHERE lease_key = ?", (lease_key,)
                    ).fetchone()
                    if wm is not None and fencing_token < int(wm["max_fencing_token"]):
                        raise StaleFencingTokenError("Stale fencing token on FALSIFIED_PATH commit")

                new_epoch = self._next_epoch(conn)
                claim.status = EpistemicStatus.FALSIFIED_PATH
                claim.dag_epoch_commit = new_epoch
                self._insert_claim_row(conn, claim)
                if claim.target_baseline_id:
                    self._insert_edge_tx(conn, claim.claim_id, claim.target_baseline_id, EdgeKind.DERIVES_FROM, new_epoch)
                delta = self._emit_outbox(
                    conn,
                    new_epoch,
                    "PATH_FALSIFIED",
                    claim.topic_id,
                    {
                        "claim_id": claim.claim_id,
                        "failure_taxonomy": list(claim.failure_taxonomy),
                    },
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return CommitResult(status="FALSIFIED", claim_id=claim.claim_id, dag_epoch=new_epoch)

    def commit_stalled_or_conjecture(self, claim: ClaimRecord, status: EpistemicStatus) -> CommitResult:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                new_epoch = self._next_epoch(conn)
                claim.status = status
                claim.dag_epoch_commit = new_epoch
                self._insert_claim_row(conn, claim)
                if claim.target_baseline_id:
                    self._insert_edge_tx(conn, claim.claim_id, claim.target_baseline_id, EdgeKind.REFINES, new_epoch)
                delta = self._emit_outbox(
                    conn, new_epoch, f"CLAIM_{status.value}", claim.topic_id, {"claim_id": claim.claim_id}
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return CommitResult(status=status.value, claim_id=claim.claim_id, dag_epoch=new_epoch)

    def complete_rebase_head_to_head(
        self, candidate_claim_id: str, challenger_sota_id: str, candidate_wins: bool
    ) -> CommitResult:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cand = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (candidate_claim_id,)).fetchone()
                if cand is None:
                    raise KeyError(f"Unknown candidate claim: {candidate_claim_id}")
                epoch = self._next_epoch(conn)
                if candidate_wins:
                    conn.execute(
                        "UPDATE claims SET status = 'VERIFIED_CLAIM', dag_epoch_commit = ? WHERE claim_id = ?",
                        (epoch, candidate_claim_id),
                    )
                    self._insert_edge_tx(conn, candidate_claim_id, challenger_sota_id, EdgeKind.SUPERSEDES, epoch)
                    conn.execute(
                        "UPDATE claims SET status = 'SUPERSEDED' WHERE claim_id = ?", (challenger_sota_id,)
                    )
                    ev_type = "REBASE_CANDIDATE_WON"
                    st = "COMMITTED"
                else:
                    conn.execute(
                        "UPDATE claims SET status = 'FALSIFIED_PATH', dag_epoch_commit = ? WHERE claim_id = ?",
                        (epoch, candidate_claim_id),
                    )
                    ev_type = "REBASE_CANDIDATE_DOMINATED"
                    st = "FALSIFIED"
                delta = self._emit_outbox(
                    conn,
                    epoch,
                    ev_type,
                    cand["topic_id"],
                    {"candidate_claim_id": candidate_claim_id, "challenger_sota_id": challenger_sota_id},
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return CommitResult(status=st, claim_id=candidate_claim_id, dag_epoch=epoch)

    # =========================================================================
    # Assumption Invalidation Cascade & Retroactive Retraction Cascade
    # =========================================================================

    def invalidate_assumption(
        self, assumption_canonical_hash: str, invalidating_claim_id: str, new_status: str = "RELAXED"
    ) -> list[str]:
        """Section 4.3: Relax/falsify an assumption and cascade INVALIDATED_BY edges onto FALSIFIED_PATHs."""
        reopened_ids: list[str] = []
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                epoch = self._next_epoch(conn)
                conn.execute(
                    """
                    UPDATE assumptions
                    SET status = ?, invalidated_epoch = ?, invalidating_claim_id = ?
                    WHERE canonical_hash = ?
                    """,
                    (new_status, epoch, invalidating_claim_id, assumption_canonical_hash),
                )
                rows = conn.execute(
                    "SELECT claim_id, topic_id, reopen_trigger_hashes_json FROM claims WHERE status = 'FALSIFIED_PATH'"
                ).fetchall()
                affected_topics: set[str] = set()
                for r in rows:
                    triggers = set(json.loads(r["reopen_trigger_hashes_json"]))
                    if assumption_canonical_hash in triggers:
                        reopened_ids.append(r["claim_id"])
                        affected_topics.add(r["topic_id"])
                        self._insert_edge_tx(
                            conn,
                            r["claim_id"],
                            invalidating_claim_id,
                            EdgeKind.INVALIDATED_BY,
                            epoch,
                            {"assumption_hash": assumption_canonical_hash},
                        )
                topic_tag = next(iter(affected_topics), "GLOBAL")
                delta = self._emit_outbox(
                    conn,
                    epoch,
                    "ASSUMPTION_INVALIDATED",
                    topic_tag,
                    {
                        "assumption_hash": assumption_canonical_hash,
                        "invalidating_claim_id": invalidating_claim_id,
                        "reopened_claim_ids": reopened_ids,
                    },
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return reopened_ids

    def verify_reopen_witness(self, falsified_claim_id: str, witness_id: str) -> bool:
        """Check witness.dag_epoch_commit > failed.dag_epoch_commit and canonical_hash in reopen_trigger_hashes."""
        with self._lock, self._connect() as conn:
            failed = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (falsified_claim_id,)).fetchone()
            if failed is None or failed["status"] != "FALSIFIED_PATH":
                return False
            triggers = set(json.loads(failed["reopen_trigger_hashes_json"]))
            failed_epoch = int(failed["dag_epoch_commit"])

            # Check if witness is an assumption
            asm = conn.execute(
                "SELECT canonical_hash, invalidated_epoch FROM assumptions WHERE assumption_id = ? OR canonical_hash = ?",
                (witness_id, witness_id),
            ).fetchone()
            if asm and asm["invalidated_epoch"] is not None:
                return int(asm["invalidated_epoch"]) > failed_epoch and asm["canonical_hash"] in triggers

            # Check if witness is a verified claim
            wclaim = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (witness_id,)).fetchone()
            if wclaim and wclaim["status"] == "VERIFIED_CLAIM":
                return (
                    int(wclaim["dag_epoch_commit"]) > failed_epoch
                    and (
                        wclaim["mechanism_canonical_key"] in triggers
                        or wclaim["claim_id"] in triggers
                        or bool(
                            conn.execute(
                                "SELECT 1 FROM dag_edges WHERE src_claim_id = ? AND dst_claim_id = ? AND kind = 'INVALIDATED_BY'",
                                (falsified_claim_id, witness_id),
                            ).fetchone()
                        )
                    )
                )
            return False

    def retract_claim_cascade(self, claim_id: str, reason: str) -> list[str]:
        """Section 6.2: Mark bad claim RETRACTED, cascade REBASING to descendants, restore SUPERSEDED parents."""
        affected: list[str] = []
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                root = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
                if root is None:
                    raise KeyError(f"Unknown claim_id: {claim_id}")
                epoch = self._next_epoch(conn)
                conn.execute(
                    "UPDATE claims SET status = 'RETRACTED', dag_epoch_commit = ? WHERE claim_id = ?",
                    (epoch, claim_id),
                )
                # Roll back SUPERSEDED pointers on direct parents
                parent_rows = conn.execute(
                    "SELECT dst_claim_id FROM dag_edges WHERE src_claim_id = ? AND kind = 'SUPERSEDES'",
                    (claim_id,),
                ).fetchall()
                for pr in parent_rows:
                    conn.execute(
                        "UPDATE claims SET status = 'VERIFIED_CLAIM' WHERE claim_id = ? AND status = 'SUPERSEDED'",
                        (pr["dst_claim_id"],),
                    )
                # Forward traversal over DERIVES_FROM / COMPOSED_FROM (edge src derives from dst)
                queue: deque[str] = deque([claim_id])
                visited: set[str] = {claim_id}
                while queue:
                    curr = queue.popleft()
                    child_rows = conn.execute(
                        "SELECT src_claim_id FROM dag_edges WHERE dst_claim_id = ? AND kind IN ('DERIVES_FROM', 'COMPOSED_FROM')",
                        (curr,),
                    ).fetchall()
                    for cr in child_rows:
                        cid = cr["src_claim_id"]
                        if cid not in visited:
                            visited.add(cid)
                            affected.append(cid)
                            conn.execute(
                                "UPDATE claims SET status = 'REBASING' WHERE claim_id = ? AND status = 'VERIFIED_CLAIM'",
                                (cid,),
                            )
                            queue.append(cid)
                delta = self._emit_outbox(
                    conn,
                    epoch,
                    "RETRACTION_CASCADE",
                    root["topic_id"],
                    {"retracted_claim_id": claim_id, "reason": reason, "affected_descendants": affected},
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._notify_subscribers(delta)
        return affected

    # =========================================================================
    # Counterfactual-Safe Retrieval Plane (Invariant I6 / Section 5.1)
    # =========================================================================

    def build_charter_context(
        self,
        baseline_id: str,
        contract_id: str,
        active_assumption_hashes: set[str] | frozenset[str],
        bottleneck_vec: Sequence[float],
        prompt_window_tokens: int = 16000,
        c_ref_usd: float = 100.0,
    ) -> list[CounterfactualPrior]:
        """Retrieve assumption-filtered FALSIFIED_PATH priors strictly capped at min(15% window, 2400 tokens)."""
        token_cap = min(int(prompt_window_tokens * 0.15), 2400)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*
                FROM claims c
                WHERE c.status = 'FALSIFIED_PATH'
                  AND c.contract_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM dag_edges e
                      WHERE e.src_claim_id = c.claim_id AND e.kind = 'INVALIDATED_BY'
                  )
                """,
                (contract_id,),
            ).fetchall()

        scored: list[CounterfactualPrior] = []
        active_set = set(active_assumption_hashes)
        for r in rows:
            claim = self._row_to_claim(r)
            # Logical Applicability Filter: Assump(f) subseteq A_charter
            if not set(claim.assumption_hashes).issubset(active_set):
                continue
            cos = max(0.0, cosine_similarity(bottleneck_vec, claim.bottleneck_vec))
            same_base = 1.0 if claim.target_baseline_id == baseline_id else 0.0
            cost_f = float(claim.statistics.get("cost_usd", 1.0))
            cost_term = min(1.0, math.log1p(max(0.0, cost_f)) / math.log1p(c_ref_usd))
            score = 0.50 * cos + 0.30 * same_base + 0.20 * cost_term

            summary = str(claim.mechanism_spec.get("causal_hypothesis") or claim.mechanism_spec.get("summary") or "failed_mech")
            summary_words = summary.split()[:30]  # <= 40 tokens
            cs_lo = float(claim.statistics.get("cs_lo", claim.statistics.get("cs_lower", -1.0)))
            cs_hi = float(claim.statistics.get("cs_hi", claim.statistics.get("cs_upper", 0.0)))
            scored.append(
                CounterfactualPrior(
                    claim_id=claim.claim_id,
                    mechanism_summary=" ".join(summary_words),
                    failure_taxonomy=claim.failure_taxonomy,
                    effect_cs_bounds=(cs_lo, cs_hi),
                    reopen_condition=claim.reopen_trigger_hashes[:4],
                    assumption_hashes=claim.assumption_hashes,
                    score=score,
                )
            )

        scored.sort(key=lambda p: p.score, reverse=True)
        selected: list[CounterfactualPrior] = []
        used_tokens = 0
        for p in scored:
            est_tokens = max(12, len(p.mechanism_summary) // 4 + len(p.failure_taxonomy) * 4 + 16)
            if used_tokens + est_tokens > token_cap:
                break
            selected.append(p)
            used_tokens += est_tokens
        return selected

    # =========================================================================
    # Query Helpers & Serialization
    # =========================================================================

    def record_experiment_run(self, run: ExperimentRunRecord) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO experiment_runs (
                        run_id, claim_id, contract_id, stage, artifact_hash, replicates_count,
                        signed_metric_series_json, invariant_report_json, resource_telemetry_json,
                        harness_signature, compute_cost_usd, executed_epoch, evidence_mode, provenance_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.claim_id,
                        run.contract_id,
                        run.stage,
                        run.artifact_hash,
                        run.replicates_count,
                        json.dumps(run.signed_metric_series),
                        json.dumps(run.invariant_report),
                        json.dumps(run.resource_telemetry),
                        run.harness_signature,
                        run.compute_cost_usd,
                        run.executed_epoch,
                        run.evidence_mode.value,
                        json.dumps(run.provenance),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_claim(self, claim_id: str) -> ClaimRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
            return self._row_to_claim(row) if row else None

    def list_claims(
        self,
        topic_id: str | None = None,
        status: EpistemicStatus | None = None,
        vertical: DomainVertical | None = None,
    ) -> list[ClaimRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if topic_id is not None:
            clauses.append("topic_id = ?")
            params.append(topic_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if vertical is not None:
            clauses.append("vertical = ?")
            params.append(vertical.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM claims {where} ORDER BY dag_epoch_commit DESC", params).fetchall()
            return [self._row_to_claim(r) for r in rows]

    def get_superseding_claim(self, baseline_claim_id: str, after_epoch: int) -> ClaimRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*
                FROM claims c
                JOIN dag_edges e ON e.src_claim_id = c.claim_id
                WHERE e.dst_claim_id = ?
                  AND e.kind = 'SUPERSEDES'
                  AND c.status = 'VERIFIED_CLAIM'
                  AND c.dag_epoch_commit > ?
                ORDER BY c.dag_epoch_commit DESC
                LIMIT 1
                """,
                (baseline_claim_id, after_epoch),
            ).fetchone()
            return self._row_to_claim(row) if row else None

    def find_claim_by_canonical_key(self, canonical_key: str) -> ClaimRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM claims WHERE mechanism_canonical_key = ? ORDER BY dag_epoch_commit DESC LIMIT 1",
                (canonical_key,),
            ).fetchone()
            return self._row_to_claim(row) if row else None

    def list_edges(self, kind: EdgeKind | None = None) -> list[DagEdge]:
        with self._lock, self._connect() as conn:
            if kind is None:
                rows = conn.execute("SELECT * FROM dag_edges").fetchall()
            else:
                rows = conn.execute("SELECT * FROM dag_edges WHERE kind = ?", (kind.value,)).fetchall()
            return [
                DagEdge(
                    edge_id=r["edge_id"],
                    src_claim_id=r["src_claim_id"],
                    dst_claim_id=r["dst_claim_id"],
                    kind=EdgeKind(r["kind"]),
                    metadata=json.loads(r["metadata_json"]),
                    created_epoch=int(r["created_epoch"]),
                )
                for r in rows
            ]

    def fetch_outbox_deltas(self, after_epoch: int = 0) -> list[DagEpochDelta]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dag_epoch_outbox WHERE dag_epoch > ? ORDER BY dag_epoch ASC", (after_epoch,)
            ).fetchall()
            return [
                DagEpochDelta(
                    dag_epoch=int(r["dag_epoch"]),
                    event_type=r["event_type"],
                    topic_id=r["topic_id"],
                    payload=json.loads(r["payload_json"]),
                    published=bool(r["published"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]

    def summary_stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            counts = {
                r["status"]: int(r["cnt"])
                for r in conn.execute("SELECT status, COUNT(*) as cnt FROM claims GROUP BY status")
            }
            topics = int(conn.execute("SELECT COUNT(*) as cnt FROM topic_clusters").fetchone()["cnt"])
            edges = int(conn.execute("SELECT COUNT(*) as cnt FROM dag_edges").fetchone()["cnt"])
            contracts = int(conn.execute("SELECT COUNT(*) as cnt FROM evaluation_contracts").fetchone()["cnt"])
            return {
                "dag_epoch": self.current_epoch(),
                "topics": topics,
                "contracts": contracts,
                "edges": edges,
                "claims_by_status": counts,
                "total_claims": sum(counts.values()),
            }

    def _insert_claim_row(self, conn: sqlite3.Connection, claim: ClaimRecord) -> None:
        conn.execute(
            """
            INSERT INTO claims (
                claim_id, topic_id, vertical, status, contract_id, target_baseline_id,
                source_layer0_work_id, source_span_ids_json, artifact_hash, manuscript_pdf_hash,
                mechanism_canonical_key, bottleneck_vec_json, mechanism_vec_json, mechanism_spec_json,
                ast_footprint_ops_json, assumption_hashes_json, statistics_json, ablation_attribution_json,
                failure_taxonomy_json, reopen_trigger_hashes_json, dag_epoch_read, dag_epoch_commit,
                verifier_key_id, verifier_signature, reproduction_divergence,
                evidence_mode, evidence_class, provenance_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim.claim_id,
                claim.topic_id,
                claim.vertical.value,
                claim.status.value,
                claim.contract_id,
                claim.target_baseline_id,
                claim.source_layer0_work_id,
                json.dumps(list(claim.source_span_ids)),
                claim.artifact_hash,
                claim.manuscript_pdf_hash,
                claim.mechanism_canonical_key,
                json.dumps(claim.bottleneck_vec),
                json.dumps(claim.mechanism_vec),
                json.dumps(claim.mechanism_spec),
                json.dumps(claim.ast_footprint_ops),
                json.dumps(list(claim.assumption_hashes)),
                json.dumps(claim.statistics),
                json.dumps(claim.ablation_attribution) if claim.ablation_attribution is not None else None,
                json.dumps(list(claim.failure_taxonomy)),
                json.dumps(list(claim.reopen_trigger_hashes)),
                claim.dag_epoch_read,
                claim.dag_epoch_commit,
                claim.verifier_key_id,
                claim.verifier_signature,
                claim.reproduction_divergence,
                claim.evidence_mode.value,
                claim.evidence_class.value,
                json.dumps(claim.provenance),
            ),
        )

    @staticmethod
    def _row_to_claim(r: sqlite3.Row) -> ClaimRecord:
        keys = set(r.keys())
        return ClaimRecord(
            claim_id=r["claim_id"],
            topic_id=r["topic_id"],
            vertical=DomainVertical(r["vertical"]),
            status=EpistemicStatus(r["status"]),
            contract_id=r["contract_id"],
            target_baseline_id=r["target_baseline_id"],
            source_layer0_work_id=r["source_layer0_work_id"],
            source_span_ids=tuple(json.loads(r["source_span_ids_json"])),
            artifact_hash=r["artifact_hash"],
            manuscript_pdf_hash=r["manuscript_pdf_hash"],
            mechanism_canonical_key=r["mechanism_canonical_key"],
            bottleneck_vec=json.loads(r["bottleneck_vec_json"]),
            mechanism_vec=json.loads(r["mechanism_vec_json"]),
            mechanism_spec=json.loads(r["mechanism_spec_json"]),
            ast_footprint_ops=json.loads(r["ast_footprint_ops_json"]),
            assumption_hashes=tuple(json.loads(r["assumption_hashes_json"])),
            statistics=json.loads(r["statistics_json"]),
            ablation_attribution=json.loads(r["ablation_attribution_json"]) if r["ablation_attribution_json"] else None,
            failure_taxonomy=tuple(json.loads(r["failure_taxonomy_json"])),
            reopen_trigger_hashes=tuple(json.loads(r["reopen_trigger_hashes_json"])),
            dag_epoch_read=int(r["dag_epoch_read"]),
            dag_epoch_commit=int(r["dag_epoch_commit"]),
            verifier_key_id=r["verifier_key_id"],
            verifier_signature=r["verifier_signature"],
            reproduction_divergence=r["reproduction_divergence"],
            evidence_mode=EvidenceMode(r["evidence_mode"]) if "evidence_mode" in keys and r["evidence_mode"] else EvidenceMode.SIMULATION_FIXTURE,
            evidence_class=EvidenceClass(r["evidence_class"]) if "evidence_class" in keys and r["evidence_class"] else EvidenceClass.FIXTURE,
            provenance=json.loads(r["provenance_json"]) if "provenance_json" in keys and r["provenance_json"] else {},
        )

    @staticmethod
    def _row_to_contract(r: sqlite3.Row) -> EvaluationContract:
        keys = set(r.keys())
        return EvaluationContract(
            contract_id=r["contract_id"],
            vertical=DomainVertical(r["vertical"]),
            contract_version=int(r["contract_version"]),
            harness_image_digest=r["harness_image_digest"],
            subset_oracle_uri=r["subset_oracle_uri"],
            sealed_oracle_shard_ref=r["sealed_oracle_shard_ref"],
            oracle_root_artifact_hashes=tuple(json.loads(r["oracle_root_artifact_hashes_json"])),
            primary_metric_spec=json.loads(r["primary_metric_spec_json"]),
            rope_delta_min=float(r["rope_delta_min"]),
            pareto_constraints=json.loads(r["pareto_constraints_json"]),
            invariants_spec=json.loads(r["invariants_spec_json"]),
            holdout_queries_used=int(r["holdout_queries_used"]),
            holdout_query_budget=int(r["holdout_query_budget"]),
            thresholdout_active=bool(r["thresholdout_active"]),
            thresholdout_params=json.loads(r["thresholdout_params_json"]),
            contract_status=r["contract_status"],
            created_epoch=int(r["created_epoch"]),
            required_capability_id=r["required_capability_id"] if "required_capability_id" in keys and r["required_capability_id"] else "",
            auxiliary_operations=json.loads(r["auxiliary_operations_json"]) if "auxiliary_operations_json" in keys and r["auxiliary_operations_json"] else {},
        )

    @staticmethod
    def _row_to_assumption(r: sqlite3.Row) -> AssumptionRecord:
        return AssumptionRecord(
            assumption_id=r["assumption_id"],
            canonical_hash=r["canonical_hash"],
            vertical=DomainVertical(r["vertical"]),
            predicate_spec=json.loads(r["predicate_spec_json"]),
            status=r["status"],
            created_epoch=int(r["created_epoch"]),
            invalidated_epoch=r["invalidated_epoch"],
            invalidating_claim_id=r["invalidating_claim_id"],
        )
