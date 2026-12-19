from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping, Sequence

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


# =============================================================================
# Core Enums (SPEC-SUBSYS-01-WKDAG)
# =============================================================================

class EpistemicStatus(str, Enum):
    EXTERNAL_UNREPRODUCED = "EXTERNAL_UNREPRODUCED"
    OPEN_CONJECTURE = "OPEN_CONJECTURE"
    REBASING = "REBASING"
    VERIFIED_CLAIM = "VERIFIED_CLAIM"
    FIXTURE_VERIFIED = "FIXTURE_VERIFIED"
    FALSIFIED_PATH = "FALSIFIED_PATH"
    UNDERDETERMINED_STALLED = "UNDERDETERMINED_STALLED"
    OPERATIONAL_BLOCKED = "OPERATIONAL_BLOCKED"
    SUPERSEDED = "SUPERSEDED"
    RETRACTED = "RETRACTED"


class EvidenceMode(str, Enum):
    SIMULATION_FIXTURE = "SIMULATION_FIXTURE"
    MEASURED_EMULATOR = "MEASURED_EMULATOR"
    MEASURED_REAL = "MEASURED_REAL"


class EvidenceClass(str, Enum):
    """Explicit evidence scope distinguishing fixtures, synthetic benchmarks, simulations, external data, and formal proofs."""
    FIXTURE = "FIXTURE"
    MEASURED_SYNTHETIC_BENCHMARK = "MEASURED_SYNTHETIC_BENCHMARK"
    MODEL_SIMULATION = "MODEL_SIMULATION"
    MEASURED_EXTERNAL = "MEASURED_EXTERNAL"
    FORMAL_CERTIFICATE = "FORMAL_CERTIFICATE"


class TopicAdmissionState(str, Enum):
    APPROVED = "APPROVED"
    WAITING_FOR_CLASSIFICATION = "WAITING_FOR_CLASSIFICATION"
    REJECTED = "REJECTED"


class PlacementStatus(str, Enum):
    LEASED = "LEASED"
    WAITING_FOR_CAPABILITY = "WAITING_FOR_CAPABILITY"
    WAITING_FOR_CAPACITY = "WAITING_FOR_CAPACITY"
    WAITING_FOR_EXTERNAL_DEVICE = "WAITING_FOR_EXTERNAL_DEVICE"
    OPERATIONAL_BLOCKED = "OPERATIONAL_BLOCKED"


class ElasticityClass(str, Enum):
    """3-class DSec-style compute elasticity taxonomy separating fungible GPUs, physical/lab gear, and sealed verifiers."""
    FUNGIBLE_ELASTIC = "FUNGIBLE_ELASTIC"
    NON_FUNGIBLE_EXCLUSIVE = "NON_FUNGIBLE_EXCLUSIVE"
    SEALED_ONLY = "SEALED_ONLY"


class StagePriority(IntEnum):
    """Strict preemption priority hierarchy (lower int = higher priority)."""
    P1_SEALED_VERIFY = 1
    P2_FINISHER_OR_FLOOR = 2
    P3_NORMAL_SCOUT = 3
    P4_BACKFILL_SCOUT = 4


class DomainVertical(str, Enum):
    ML_AI_SYSTEMS = "ML_AI_SYSTEMS"
    PHYSICS_MATERIALS_CHEM = "PHYSICS_MATERIALS_CHEM"
    COMP_BIO_WETLAB = "COMP_BIO_WETLAB"
    ALGORITHMS_DISTRIBUTED_SYS = "ALGORITHMS_DISTRIBUTED_SYS"
    FORMAL_MATH_PROOFS = "FORMAL_MATH_PROOFS"
    OTHER_EMPIRICAL = "OTHER_EMPIRICAL"


class ArtifactKind(str, Enum):
    FOUNDATIONAL_RUNTIME = "FOUNDATIONAL_RUNTIME"
    CODE_REPO = "CODE_REPO"
    CONTAINER_IMG = "CONTAINER_IMG"
    PDF_MANUSCRIPT = "PDF_MANUSCRIPT"
    LATEX_SOURCE = "LATEX_SOURCE"
    MODEL_WEIGHTS = "MODEL_WEIGHTS"
    DATASET_SHARD = "DATASET_SHARD"
    SIMULATOR_KERNEL = "SIMULATOR_KERNEL"
    EXEC_TRACE = "EXEC_TRACE"
    PROOF_OBJECT = "PROOF_OBJECT"
    PROTOCOL_DSL = "PROTOCOL_DSL"


class EdgeKind(str, Enum):
    DERIVES_FROM = "DERIVES_FROM"
    SUPERSEDES = "SUPERSEDES"
    DEPENDS_ON_ASSUMPTION = "DEPENDS_ON_ASSUMPTION"
    INVALIDATED_BY = "INVALIDATED_BY"
    REFINES = "REFINES"
    COMPOSED_FROM = "COMPOSED_FROM"
    PROVED_UNDER = "PROVED_UNDER"
    MODELS = "MODELS"
    TESTS_PREDICTION = "TESTS_PREDICTION"
    ANALOGOUS_TO = "ANALOGOUS_TO"


class SourceOrigin(str, Enum):
    OPENALEX = "OPENALEX"
    SEMANTIC_SCHOLAR = "SEMANTIC_SCHOLAR"
    ARXIV = "ARXIV"
    BIORXIV_PMC = "BIORXIV_PMC"
    CODE_REPO = "CODE_REPO"
    AUTONOMOUS_SWARM = "AUTONOMOUS_SWARM"


# =============================================================================
# Exceptions for Formal System Invariants (I1 - I6)
# =============================================================================

class InvariantViolationError(RuntimeError):
    """Base error for formal World Knowledge DAG invariant violations."""


class AcyclicityViolationError(InvariantViolationError):
    """Invariant I1: DERIVES_FROM / SUPERSEDES cycle detected."""


class OracleCycleViolationError(InvariantViolationError):
    """Invariant I2: Candidate artifact shares non-foundational ancestry with oracle."""


class StaleFencingTokenError(InvariantViolationError):
    """Invariant I4: Stale fencing token rejected to prevent split-brain writes."""


class OracleExhaustedError(InvariantViolationError):
    """Invariant I5: EvaluationContract sealed holdout query budget exhausted."""


class SignatureVerificationError(InvariantViolationError):
    """Cryptographic attestation verification failure."""


class FixturePromotionBlockedError(InvariantViolationError):
    """Raised when a SIMULATION_FIXTURE attempts canonical VERIFIED_CLAIM promotion."""


class CrossVerticalOwnershipError(InvariantViolationError):
    """Raised when an orchestrator attempts to own or synthesize work outside its authorized vertical."""


class CapabilityMismatchError(InvariantViolationError):
    """Raised when a stage job cannot be matched to an approved capability profile."""


class LeaseError(RuntimeError):
    """Raised when a scout, finisher, or reopen lease cannot be acquired."""


# =============================================================================
# Deterministic Hashing, Embeddings & Cryptographic Utilities
# =============================================================================

def sha256_bytes(data: bytes | str) -> bytes:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes | str) -> str:
    return sha256_bytes(data).hex()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def compute_span_id(
    work_content_digest: str,
    parser_oci_digest: str,
    section_path: str,
    byte_start: int,
    byte_end: int,
) -> str:
    payload = f"{work_content_digest}|{parser_oci_digest}|{section_path}|{byte_start}|{byte_end}"
    return sha256_hex(payload)


def compute_repo_merkle_digest(files: Mapping[str, str | bytes]) -> str:
    """Deterministic Merkle digest over normalized file paths and contents."""
    hasher = hashlib.sha256()
    for path in sorted(files.keys()):
        norm_path = path.replace("\\", "/").lstrip("./")
        raw = files[path].encode("utf-8") if isinstance(files[path], str) else files[path]
        file_digest = hashlib.sha256(raw).hexdigest()
        hasher.update(f"{norm_path}:{file_digest}\n".encode("utf-8"))
    return hasher.hexdigest()


def deterministic_embed(text: str, dim: int = 768) -> list[float]:
    """Deterministic semantic-preserving hashed n-gram projection into R^dim.

    Produces unit-normalized vectors where lexically/conceptually similar texts
    exhibit high cosine similarity, enabling offline/test operation without GPU
    embedding servers while remaining drop-in replaceable by SPECTER2 / SciNCL.
    """
    vec = np.zeros(dim, dtype=np.float64)
    tokens = [tok.strip(".,:;()[]{}\"'`!?/\\") for tok in text.lower().split()]
    tokens = [t for t in tokens if len(t) >= 2]
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    # Unigrams + bigrams + character trigrams for smooth semantic similarity
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.35))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
        # Project each feature into 4 buckets with deterministic signs
        for k in range(4):
            idx = int.from_bytes(digest[k * 4 : k * 4 + 3], "little") % dim
            sign = 1.0 if (digest[k * 4 + 3] & 1) == 0 else -1.0
            vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec[0] = 1.0
        return vec.tolist()
    return (vec / norm).astype(np.float32).tolist()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


class Ed25519KeyPair:
    """Ed25519 key pair wrapper for HSM/Verifier/Harness signing."""

    def __init__(self, key_id: str, private_key: Ed25519PrivateKey | None = None):
        self.key_id = key_id
        self._private = private_key or Ed25519PrivateKey.generate()
        self._public = self._private.public_key()

    @classmethod
    def from_seed(cls, key_id: str, seed_text: str) -> "Ed25519KeyPair":
        seed_bytes = hashlib.sha256(seed_text.encode("utf-8")).digest()
        return cls(key_id=key_id, private_key=Ed25519PrivateKey.from_private_bytes(seed_bytes))

    def sign(self, payload: bytes) -> bytes:
        return self._private.sign(payload)

    def sign_hex(self, payload: bytes) -> str:
        return self.sign(payload).hex()

    def public_bytes(self) -> bytes:
        return self._public.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @staticmethod
    def verify_with_public_bytes(public_raw: bytes, signature: bytes, payload: bytes) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(public_raw)
            pub.verify(signature, payload)
            return True
        except Exception:
            return False


# =============================================================================
# Layer 0 Intermediate Representation
# =============================================================================

@dataclass
class SpanNode:
    span_id: str
    canonical_work_id: str
    section_path: str
    byte_start: int
    byte_end: int
    text: str
    span_kind: str = "paragraph"  # paragraph | equation | algorithm | table
    parser_oci_digest: str = "sha256:grobid-nougat-pinned-v1"


@dataclass
class RepoSnapshot:
    repo_id: str
    repo_uri: str
    commit_sha: str
    merkle_digest: str
    primary_language: str
    lockfile_hash: str
    symbol_manifest: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    tarball_cas_uri: str = ""
    code_mech_vec: list[float] = field(default_factory=list)


@dataclass
class WorkRecord:
    raw_id: str
    source_origin: SourceOrigin
    title: str
    abstract: str
    authors: list[str]
    pub_year: int
    vertical: DomainVertical
    openalex_domain_id: str = "D001"
    openalex_topic_id: str = "T_GENERAL"
    doi: str | None = None
    arxiv_id_versioned: str | None = None
    pmcid: str | None = None
    s2_corpus_id: str | None = None
    openalex_id: str | None = None
    methodology_summary: str = ""
    full_text_sections: dict[str, str] = field(default_factory=dict)
    citations: list[dict[str, str]] = field(default_factory=list)  # [{target_id, intent}]
    repo_snapshot: RepoSnapshot | None = None
    reported_metrics: dict[str, float] = field(default_factory=dict)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    valid_from: float = field(default_factory=time.time)
    valid_to: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CanonicalWork:
    canonical_work_id: str
    work_family_id: str
    source_origin: SourceOrigin
    title: str
    abstract: str
    authors: list[str]
    pub_year: int
    vertical: DomainVertical
    openalex_domain_id: str
    openalex_topic_id: str
    doi: str | None
    arxiv_id_versioned: str | None
    pmcid: str | None
    s2_corpus_id: str | None
    openalex_id: str | None
    content_digest: str
    bib_vec: list[float]
    code_mech_vec: list[float]
    spans: list[SpanNode]
    repo_snapshot: RepoSnapshot | None
    reported_metrics: dict[str, float]
    assumptions: list[dict[str, Any]]
    valid_from: float
    valid_to: float | None
    tx_from: float
    tx_to: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Layer 1 Epistemic DAG Entities
# =============================================================================

@dataclass
class TopicCluster:
    topic_id: str
    vertical: DomainVertical
    parent_topic_id: str | None = None
    assigned_orchestrator_id: str | None = None
    human_boost_weight: float = 0.0
    human_mute_mask: int = 1
    priority_potential: float = 0.0
    saturation_score: float = 0.0
    updated_epoch: int = 0
    topic_revision: int = 1
    admission_state: TopicAdmissionState = TopicAdmissionState.APPROVED


@dataclass
class TopicRevision:
    """Immutable versioned topic taxonomy record separating scientific taxonomy from execution authority."""
    topic_id: str
    revision: int
    research_vertical: DomainVertical
    admission_state: TopicAdmissionState = TopicAdmissionState.APPROVED
    descriptive_tags: tuple[str, ...] = ()
    source_span_ids: tuple[str, ...] = ()
    classification_provenance: str = "registry_approved"
    created_at: float = field(default_factory=time.time)


@dataclass
class ResearchProgram:
    """Separates topic stewardship from per-program compute budgets and admission access."""
    program_id: str
    tenant_id: str
    name: str
    authorized_verticals: tuple[DomainVertical, ...]
    authorized_topics: tuple[str, ...] = ()
    budget_ncu_cap: float = 1000.0
    policy_revision: int = 1
    active: bool = True
    created_at: float = field(default_factory=time.time)


@dataclass
class CapabilityProfile:
    """Controller-enrolled execution capability manifest (heartbeats report availability only, never entitlements)."""
    harness_id: str
    profile_id: str
    profile_version: int
    vertical: DomainVertical
    trust_tier: str  # UNTRUSTED_WORKER | SEALED_VERIFIER
    endpoint_url: str
    adapter_version: str = "1.0.0"
    supported_stages: tuple[str, ...] = ("SUBSET", "FULL_SET", "ABLATION")
    evidence_modes: tuple[str, ...] = ("MEASURED_REAL",)
    evidence_classes: tuple[str, ...] = ("MEASURED_SYNTHETIC_BENCHMARK",)
    hardware_class: str = "cpu-standard"
    accelerator_class: str = "none"
    isolation_class: str = "python-isolated-subprocess"
    memory_mib: int = 4096
    cpu_cores: int = 4
    max_concurrency: int = 4
    data_policy_id: str = "public-benchmark-v1"
    approved: bool = True
    revoked: bool = False
    public_key_hex: str = ""
    signer_key_id: str = ""
    key_version: int = 1
    key_history: dict[int, str] = field(default_factory=dict)  # key_version -> public_key_hex
    runtime_image_digest: str = "sha256:gaia-harness-runtime-v1"
    last_heartbeat: float = field(default_factory=time.time)
    ttl_s: float = 120.0
    ready: bool = True
    elasticity_class: ElasticityClass = ElasticityClass.FUNGIBLE_ELASTIC
    gpu_count: int = 0
    gpu_vram_mib: int = 0
    free_gpus: int = 0
    free_vram_mib: int = 0
    exclusive_device_lock: bool = False
    preemptible: bool = True
    supports_replicate_fanout: bool = True
    role_mode: str = "EXEC_WORKER"  # EXEC_WORKER | LLM_INFERENCE | HYBRID_SHIFT | DEDICATED_LAB | SEALED_VERIFIER


@dataclass
class CapabilityRequirement:
    """Hard capability specification derived from an EvaluationContract for a StageJob."""
    vertical: DomainVertical
    trust_tier: str  # UNTRUSTED_WORKER | SEALED_VERIFIER
    stage: str
    profile_id: str = ""
    min_profile_version: int = 1
    required_adapter_version: str = ""
    required_hardware_class: str = ""
    required_accelerator_class: str = ""
    required_isolation_class: str = ""
    min_memory_mib: int = 0
    min_cpu_cores: int = 0
    required_data_policy_id: str = ""
    require_measured: bool = True
    allowed_evidence_modes: tuple[str, ...] = ()
    is_auxiliary: bool = False
    auxiliary_operation: str = ""
    priority: int = int(StagePriority.P3_NORMAL_SCOUT)
    required_gpus: int = 0
    required_vram_mib: int = 0
    allow_preemption: bool = False
    preemptible_job: bool = False
    required_elasticity_class: ElasticityClass | None = None
    orchestrator_id: str = ""
    topic_id: str = ""


@dataclass
class PlacementDecision:
    status: PlacementStatus
    requirement_digest: str
    harness_id: str | None = None
    endpoint_url: str | None = None
    profile_id: str | None = None
    profile_version: int | None = None
    reservation_id: str | None = None
    attempt_id: str | None = None
    public_key_hex: str | None = None
    signer_key_id: str | None = None
    key_version: int = 1
    missing_categories: tuple[str, ...] = ()
    reason: str = ""
    elasticity_class: str = ElasticityClass.FUNGIBLE_ELASTIC.value
    preempted_reservations: tuple[str, ...] = ()
    preempted_attempt_ids: tuple[str, ...] = ()
    preempted_execution_ids: tuple[str, ...] = ()
    allocated_gpus: int = 0
    allocated_vram_mib: int = 0


@dataclass
class BranchCheckpoint:
    """Durable stage-level checkpoint enabling crash/restart recovery without re-running completed stages."""
    branch_id: str
    charter_id: str
    topic_id: str
    topic_revision: int
    vertical: DomainVertical
    stage_state: str  # SCOUT_COMPLETED | FINISHER_COMPLETED | VERIFIER_PENDING | COMMITTED | FAILED
    charter_payload: dict[str, Any] = field(default_factory=dict)
    scout_checkpoint: dict[str, Any] | None = None
    finisher_bundle: dict[str, Any] | None = None
    holdout_reservation_id: str | None = None
    committed_claim_id: str | None = None
    updated_at: float = field(default_factory=time.time)


@dataclass
class ArtifactRecord:
    artifact_hash: str  # 64-char hex SHA-256
    kind: ArtifactKind
    storage_uri: str
    is_foundational_runtime: bool = False
    lockfile_hash: str | None = None
    ast_footprint_manifest: dict[str, Any] = field(default_factory=dict)
    source_layer0_repo_sha: str | None = None
    parent_hashes: tuple[str, ...] = ()
    created_epoch: int = 0


@dataclass
class AssumptionRecord:
    assumption_id: str
    canonical_hash: str
    vertical: DomainVertical
    predicate_spec: dict[str, Any]
    status: str = "HELD"  # HELD | RELAXED | FALSIFIED
    created_epoch: int = 0
    invalidated_epoch: int | None = None
    invalidating_claim_id: str | None = None


@dataclass
class EvaluationContract:
    contract_id: str
    vertical: DomainVertical
    harness_image_digest: str
    subset_oracle_uri: str
    sealed_oracle_shard_ref: str
    oracle_root_artifact_hashes: tuple[str, ...]
    primary_metric_spec: dict[str, Any]
    rope_delta_min: float
    pareto_constraints: dict[str, Any]
    invariants_spec: dict[str, Any]
    contract_version: int = 1
    holdout_queries_used: int = 0
    holdout_query_budget: int = 250
    thresholdout_active: bool = False
    thresholdout_params: dict[str, float] = field(
        default_factory=lambda: {"T": 0.01, "sigma_dp": 0.0025}
    )
    contract_status: str = "ACTIVE"  # ACTIVE | ORACLE_EXHAUSTED | DEPRECATED
    created_epoch: int = 0
    required_capability_id: str = ""
    auxiliary_operations: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class FootprintSpec:
    """Structured AST / subsystem footprint F(c) = (S_sym, S_iface, S_param)."""
    symbols: frozenset[str] = frozenset()
    interfaces: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "symbols": sorted(self.symbols),
            "interfaces": sorted(self.interfaces),
            "params": sorted(self.params),
        }

    @classmethod
    def from_raw(cls, raw: Any) -> "FootprintSpec":
        if isinstance(raw, FootprintSpec):
            return raw
        if isinstance(raw, dict):
            return cls(
                symbols=frozenset(raw.get("symbols", [])),
                interfaces=frozenset(raw.get("interfaces", [])),
                params=frozenset(raw.get("params", [])),
            )
        if isinstance(raw, (list, tuple, set, frozenset)):
            return cls(symbols=frozenset(str(x) for x in raw))
        return cls()


@dataclass
class FootprintOverlapResult:
    is_disjoint: bool
    assumptions_compatible: bool
    symbol_overlap: frozenset[str]
    interface_overlap: frozenset[str]
    jaccard_overlap: float


def compute_footprint_overlap(
    cand_ops: Any,
    cand_assumptions: Sequence[str] | set[str] | frozenset[str],
    sota_ops: Any,
    sota_assumptions: Sequence[str] | set[str] | frozenset[str],
    incompatible_assumption_pairs: set[tuple[str, str]] | None = None,
) -> FootprintOverlapResult:
    f1 = FootprintSpec.from_raw(cand_ops)
    f2 = FootprintSpec.from_raw(sota_ops)
    sym_inter = f1.symbols & f2.symbols
    iface_inter = f1.interfaces & f2.interfaces
    union_all = (f1.symbols | f1.interfaces) | (f2.symbols | f2.interfaces)
    inter_all = sym_inter | iface_inter
    jaccard = len(inter_all) / len(union_all) if union_all else 0.0

    compatible = True
    if incompatible_assumption_pairs:
        a1 = set(cand_assumptions)
        a2 = set(sota_assumptions)
        for x, y in incompatible_assumption_pairs:
            if (x in a1 and y in a2) or (y in a1 and x in a2):
                compatible = False
                break

    return FootprintOverlapResult(
        is_disjoint=(len(sym_inter) == 0 and len(iface_inter) == 0),
        assumptions_compatible=compatible,
        symbol_overlap=sym_inter,
        interface_overlap=iface_inter,
        jaccard_overlap=jaccard,
    )


@dataclass
class ClaimRecord:
    claim_id: str
    topic_id: str
    vertical: DomainVertical
    status: EpistemicStatus
    contract_id: str
    artifact_hash: str
    mechanism_canonical_key: str
    bottleneck_vec: list[float]
    mechanism_vec: list[float]
    mechanism_spec: dict[str, Any]
    statistics: dict[str, Any]
    dag_epoch_read: int
    dag_epoch_commit: int
    target_baseline_id: str | None = None
    source_layer0_work_id: str | None = None
    source_span_ids: tuple[str, ...] = ()
    manuscript_pdf_hash: str | None = None
    ast_footprint_ops: dict[str, list[str]] = field(default_factory=dict)
    assumption_hashes: tuple[str, ...] = ()
    ablation_attribution: dict[str, Any] | None = None
    failure_taxonomy: tuple[str, ...] = ()
    reopen_trigger_hashes: tuple[str, ...] = ()
    verifier_key_id: str | None = None
    verifier_signature: str | None = None
    reproduction_divergence: float | None = None
    evidence_mode: EvidenceMode = EvidenceMode.SIMULATION_FIXTURE
    evidence_class: EvidenceClass = EvidenceClass.FIXTURE
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentRunRecord:
    run_id: str
    claim_id: str
    contract_id: str
    stage: str
    artifact_hash: str
    replicates_count: int
    signed_metric_series: dict[str, Any]
    invariant_report: dict[str, Any]
    resource_telemetry: dict[str, Any]
    harness_signature: str
    compute_cost_usd: float
    executed_epoch: int
    evidence_mode: EvidenceMode = EvidenceMode.SIMULATION_FIXTURE
    evidence_class: EvidenceClass = EvidenceClass.FIXTURE
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class DagEdge:
    edge_id: str
    src_claim_id: str
    dst_claim_id: str
    kind: EdgeKind
    metadata: dict[str, Any] = field(default_factory=dict)
    created_epoch: int = 0


@dataclass
class LeaseGrant:
    lease_id: str
    lease_key: str
    mode: str  # SHARED_SCOUT | EXCLUSIVE_FINISHER | VERIFIER_AUDIT | REOPEN_LEASE
    charter_id: str
    fencing_token: int
    ttl_seconds: float
    expires_at: float
    baseline_id: str
    contract_id: str
    witness_id: str | None = None
    role: str = "scout"
    allowed_stage: str = "SUBSET"
    bundle_digest: str | None = None
    candidate_artifact_hash: str | None = None
    baseline_artifact_hash: str | None = None


@dataclass
class CommitResult:
    status: str  # COMMITTED | COMMITTED_ORTHOGONAL_MERGE_QUEUED | REBASE_DISPATCHED | FALSIFIED | STALLED
    claim_id: str
    dag_epoch: int
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class CounterfactualPrior:
    claim_id: str
    mechanism_summary: str
    failure_taxonomy: tuple[str, ...]
    effect_cs_bounds: tuple[float, float]
    reopen_condition: tuple[str, ...]
    assumption_hashes: tuple[str, ...]
    score: float


@dataclass
class DagEpochDelta:
    dag_epoch: int
    event_type: str
    topic_id: str
    payload: dict[str, Any]
    published: bool = False
    created_at: float = field(default_factory=time.time)


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex
    return f"{prefix}_{uid[:12]}" if prefix else str(uuid.uuid4())
