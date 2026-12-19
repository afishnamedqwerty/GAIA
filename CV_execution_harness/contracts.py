from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


class DomainVertical(str, Enum):
    ML_AI_SYSTEMS = "ML_AI_SYSTEMS"
    PHYSICS_MATERIALS_CHEM = "PHYSICS_MATERIALS_CHEM"
    COMP_BIO_WETLAB = "COMP_BIO_WETLAB"
    ALGORITHMS_DISTRIBUTED_SYS = "ALGORITHMS_DISTRIBUTED_SYS"
    FORMAL_MATH_PROOFS = "FORMAL_MATH_PROOFS"
    OTHER_EMPIRICAL = "OTHER_EMPIRICAL"


class HarnessStatus(str, Enum):
    OK = "OK"
    RUNTIME_ERR = "RUNTIME_ERR"
    INVARIANT_BREACH = "INVARIANT_BREACH"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"


class EvidenceMode(str, Enum):
    SIMULATION_FIXTURE = "SIMULATION_FIXTURE"
    MEASURED_EMULATOR = "MEASURED_EMULATOR"
    MEASURED_REAL = "MEASURED_REAL"


class EvidenceClass(str, Enum):
    FIXTURE = "FIXTURE"
    MEASURED_SYNTHETIC_BENCHMARK = "MEASURED_SYNTHETIC_BENCHMARK"
    MODEL_SIMULATION = "MODEL_SIMULATION"
    MEASURED_EXTERNAL = "MEASURED_EXTERNAL"
    FORMAL_CERTIFICATE = "FORMAL_CERTIFICATE"


class TrustTier(str, Enum):
    UNTRUSTED_WORKER = "UNTRUSTED_WORKER"
    SEALED_VERIFIER = "SEALED_VERIFIER"


class ElasticityClass(str, Enum):
    FUNGIBLE_ELASTIC = "FUNGIBLE_ELASTIC"
    NON_FUNGIBLE_EXCLUSIVE = "NON_FUNGIBLE_EXCLUSIVE"
    SEALED_ONLY = "SEALED_ONLY"


# Authoritative vertical adapter catalog used by vertical-specific installer, CLI & Docker builds
VERTICAL_ADAPTER_CATALOG: dict[str, dict[str, Any]] = {
    "ml": {
        "vertical": DomainVertical.ML_AI_SYSTEMS,
        "extra": "ml",
        "default_profile_id": "ml-python-benchmark",
        "adapter_version": "1.1.0",
        "supports_measured_real": True,
        "default_elasticity_class": ElasticityClass.FUNGIBLE_ELASTIC.value,
        "default_exclusive_device_lock": False,
        "description": "ML & AI Systems isolated Python/NumPy/GPU benchmark adapter",
    },
    "physics": {
        "vertical": DomainVertical.PHYSICS_MATERIALS_CHEM,
        "extra": "physics",
        "default_profile_id": "physics-sim-cv",
        "adapter_version": "1.0.0",
        "supports_measured_real": False,
        "default_elasticity_class": ElasticityClass.FUNGIBLE_ELASTIC.value,
        "default_exclusive_device_lock": False,
        "description": "Physics, Materials & Chemistry multi-fidelity control-variate adapter",
    },
    "bio": {
        "vertical": DomainVertical.COMP_BIO_WETLAB,
        "extra": "bio",
        "default_profile_id": "compbio-offline-qc",
        "adapter_version": "1.0.0",
        "supports_measured_real": False,
        "default_elasticity_class": ElasticityClass.NON_FUNGIBLE_EXCLUSIVE.value,
        "default_exclusive_device_lock": True,
        "description": "Computational Biology offline assay QC & Z'-factor adapter (no unattended wet-lab dispatch)",
    },
    "systems": {
        "vertical": DomainVertical.ALGORITHMS_DISTRIBUTED_SYS,
        "extra": "systems",
        "default_profile_id": "systems-latency-benchmark",
        "adapter_version": "1.0.0",
        "supports_measured_real": False,
        "default_elasticity_class": ElasticityClass.NON_FUNGIBLE_EXCLUSIVE.value,
        "default_exclusive_device_lock": True,
        "description": "Algorithms & Distributed Systems latency/throughput/fuzzing adapter",
    },
    "formal": {
        "vertical": DomainVertical.FORMAL_MATH_PROOFS,
        "extra": "formal",
        "default_profile_id": "lean-formal-checker",
        "adapter_version": "1.1.0",
        "supports_measured_real": True,
        "default_elasticity_class": ElasticityClass.FUNGIBLE_ELASTIC.value,
        "default_exclusive_device_lock": False,
        "description": "Formal Math & FormalGen Lean 4 / proof-certificate replay adapter",
    },
    "other": {
        "vertical": DomainVertical.OTHER_EMPIRICAL,
        "extra": "all",
        "default_profile_id": "other-empirical-sdk",
        "adapter_version": "1.0.0",
        "supports_measured_real": False,
        "default_elasticity_class": ElasticityClass.FUNGIBLE_ELASTIC.value,
        "default_exclusive_device_lock": False,
        "description": "Extensible VerticalAdapterV1 SDK for custom empirical domains",
    },
}


def resolve_vertical_tokens(raw_tokens: str) -> list[DomainVertical]:
    """Parse friendly vertical aliases ('ml,formal') or full enum names ('ML_AI_SYSTEMS')."""
    if not raw_tokens or raw_tokens.strip().lower() == "all":
        return list(DomainVertical)
    out: list[DomainVertical] = []
    for tok in raw_tokens.split(","):
        t = tok.strip()
        if not t:
            continue
        low = t.lower()
        if low in VERTICAL_ADAPTER_CATALOG:
            v = VERTICAL_ADAPTER_CATALOG[low]["vertical"]
        else:
            v = DomainVertical(t.upper())
        if v not in out:
            out.append(v)
    return out


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex
    return f"{prefix}_{uid[:12]}" if prefix else str(uuid.uuid4())


def compute_plate_z_prime(mu_pos: float, sd_pos: float, mu_neg: float, sd_neg: float) -> float:
    denom = abs(mu_pos - mu_neg)
    if denom < 1e-12:
        return -10.0
    return 1.0 - (3.0 * (abs(sd_pos) + abs(sd_neg))) / denom


class HarnessKeyPair:
    """Self-contained Ed25519 signing key pair for Subsystem 5 DSSE attestation.

    Generates a unique ephemeral/per-worker Ed25519 private key by default (never sharing
    a publicly derivable dev seed across remote worker nodes).
    """

    def __init__(self, key_id: str | None = None, private_key: Ed25519PrivateKey | None = None):
        self._private = private_key or Ed25519PrivateKey.generate()
        self._public = self._private.public_key()
        self.key_id = key_id or f"harness_ed25519_{sha256_hex(self.public_bytes())[:12]}"

    @classmethod
    def from_seed(cls, key_id: str, seed_text: str) -> "HarnessKeyPair":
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

    def public_hex(self) -> str:
        return self.public_bytes().hex()

    @staticmethod
    def verify_with_public_bytes(public_raw: bytes, signature: bytes, payload: bytes) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(public_raw)
            pub.verify(signature, payload)
            return True
        except Exception:
            return False


@dataclass
class HarnessRunResult:
    """Wire-compatible execution result carrying full DSSE receipt & provenance."""
    run_id: str
    stage: str
    status: HarnessStatus
    artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    metric_series: tuple[float, ...]
    mean_gain: float
    se_gain: float
    resource_vector: dict[str, float]
    invariants_passed: bool
    invariant_details: list[dict[str, Any]]
    truncated_stderr: str
    cost_credits: float
    harness_signature: str
    ood_series: tuple[float, ...] = ()
    surrogate_series: tuple[float, ...] = ()
    surrogate_indep_mean: float | None = None
    plate_controls: tuple[dict[str, float], ...] = ()
    quantile_indicators: dict[str, tuple[float, ...]] = field(default_factory=dict)
    evidence_mode: str = EvidenceMode.SIMULATION_FIXTURE.value
    evidence_class: str = EvidenceClass.FIXTURE.value
    executor_id: str = ""
    profile_id: str = ""
    profile_version: int = 1
    signer_key_id: str = ""
    signer_key_version: int = 1
    signer_public_key_hex: str = ""
    dsse_payload_type: str = ""
    receipt_payload_utf8: str = ""
    ordered_observations_digest: str = ""


@dataclass
class ClusterPreFlightInfo:
    """Cluster-authoritative pre-flight metadata (resolved over async HTTP or in-process)."""
    lease_valid: bool = False
    oracle_independent: bool = False
    holdout_budget_ok: bool = False
    baseline_reference: float = 0.70
    reason: str = ""


class PreFlightContextProvider(Protocol):
    """Decoupled interface for verifying leases, Oracle Independence, and contract budgets."""

    def check_preflight(
        self,
        lease_id: str,
        fencing_token: int,
        baseline_artifact_hash: str,
        candidate_artifact_hash: str,
        contract_id: str,
        caller_role: str,
        stage: str,
    ) -> ClusterPreFlightInfo: ...
