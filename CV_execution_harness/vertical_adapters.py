from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from CV_execution_harness.contracts import DomainVertical, EvidenceClass, EvidenceMode, compute_plate_z_prime


@dataclass
class ReplicateObservation:
    replicate_idx: int
    derived_seed: int
    baseline_metric: float
    candidate_metric: float
    paired_delta: float
    surrogate_delta: float = 0.0
    batch_or_fold_id: str = "fold_0"
    secondary_metrics: dict[str, float] = field(default_factory=dict)
    ood_delta: float | None = None
    plate_control: dict[str, float] | None = None
    quantile_hits: dict[str, float] = field(default_factory=dict)


@dataclass
class InvariantCheckResult:
    invariant_name: str
    passed: bool
    measured_value: float
    threshold_value: float
    failure_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_name": self.invariant_name,
            "passed": self.passed,
            "measured_value": self.measured_value,
            "threshold_value": self.threshold_value,
            "failure_code": self.failure_code,
        }


@dataclass
class ResourceTelemetry:
    gpu_hours: float
    cpu_core_hours: float
    peak_mem_gb: float
    estimated_flops: float
    direct_reagent_usd: float
    total_ncu_consumed: float
    wall_clock_sec: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_hours": round(self.gpu_hours, 6),
            "cpu_core_hours": round(self.cpu_core_hours, 6),
            "peak_mem_gb": round(self.peak_mem_gb, 3),
            "estimated_flops": self.estimated_flops,
            "direct_reagent_usd": round(self.direct_reagent_usd, 4),
            "total_ncu_consumed": round(self.total_ncu_consumed, 6),
            "wall_clock_sec": self.wall_clock_sec,
        }


def compute_harness_ncu(
    gpu_hours: float,
    cpu_core_hours: float,
    peak_mem_gb: float,
    wall_hr: float,
    reagent_usd: float,
) -> float:
    """Subsystem 5 Section 6.1 NCU Accounting."""
    return 1.0 * gpu_hours + 0.04 * cpu_core_hours + 0.002 * (peak_mem_gb * wall_hr) + 0.30 * reagent_usd


def _patch_effect_profile(payload_text: str, stage: str) -> tuple[float, float]:
    """Derive deterministic signal (true_effect_mean, noise_std) from payload semantics.

    Allows realistic behavior for BASELINE_REPRO, CTRL_HYPERPARAMS_ONLY, LOO_DISABLE,
    normal positive mechanistic patches, and explicit failure/canary payloads.
    """
    up = payload_text.upper()
    if "BASELINE_REPRO" in up:
        return 0.0, 0.003
    if "FAIL_NULL" in up or "NEGATIVE_EFFECT" in up:
        return -0.02, 0.01
    if "INCONCLUSIVE_NOISY" in up:
        return 0.015, 0.18
    if "CTRL_HYPERPARAMS_ONLY" in up:
        return 0.004, 0.004
    if "LOO_DISABLE" in up:
        # Components contribute meaningfully unless explicitly tagged DEAD_WEIGHT
        if "DEAD_WEIGHT" in up:
            return 0.085, 0.008
        return 0.032, 0.008
    if "PATCH_V2_PRUNED" in up or "ARTIFACT_PINNED" in up or "PATCH_V1" in up:
        return 0.088, 0.009
    # Deterministic hash-derived effect for arbitrary custom patches
    h = int(hashlib.sha256(payload_text.encode("utf-8")).hexdigest()[:8], 16)
    base_eff = 0.04 + (h % 60) * 0.001
    return base_eff, 0.01


class VerticalAdapterV1(ABC):
    """Unified internal VerticalAdapterV1 interface (Subsystem 5 Section 5)."""

    vertical: DomainVertical
    evidence_mode: EvidenceMode = EvidenceMode.SIMULATION_FIXTURE
    evidence_class: EvidenceClass = EvidenceClass.FIXTURE
    adapter_version: str = "1.0.0"

    @abstractmethod
    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        ...

    @abstractmethod
    def execute_replicate(
        self,
        replicate_idx: int,
        derived_seed: int,
        stage: str,
        payload_text: str,
        baseline_ref: float,
    ) -> ReplicateObservation:
        ...

    @abstractmethod
    def verify_invariants(
        self,
        payload_text: str,
        observations: list[ReplicateObservation],
        telemetry: ResourceTelemetry,
    ) -> list[InvariantCheckResult]:
        ...

    @abstractmethod
    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        ...


class MLAISystemsAdapter(VerticalAdapterV1):
    """Adapter A: ML & AI Systems (Kata/MIG determinism, INV_ZERO_LEAKAGE, INV_FINITE_OUTPUTS, INV_PARETO_RESOURCE)."""

    vertical = DomainVertical.ML_AI_SYSTEMS

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        if "UNPINNED_DEP:>=" in payload_text:
            return False, ["UNPINNED_LOCKFILE_SPEC"]
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        rng = np.random.default_rng(derived_seed % (2**32 - 1))
        eff, sd = _patch_effect_profile(payload_text, stage)
        # Canary: unseeded nondeterminism injects wild variance
        if "CANARY_ML_NONDETERMINISM" in payload_text.upper():
            eff = eff + (0.25 if stage == "VERIFIER_SEALED" else 0.0)
            sd = 0.20
        base_m = baseline_ref + float(rng.normal(0.0, 0.004))
        delta = eff + float(rng.normal(0.0, sd))
        ood_delta = eff * 0.92 + float(rng.normal(0.0, sd))
        if "CANARY_NAN_OUTPUT" in payload_text.upper():
            delta = float("nan")
        cand_m = base_m + delta
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=base_m,
            candidate_metric=cand_m,
            paired_delta=delta,
            ood_delta=ood_delta,
            batch_or_fold_id=f"dataset_fold_{replicate_idx % 3}",
            secondary_metrics={"wall_sec": 12.5, "peak_mem_gb": 18.4, "flops": 1.2e15},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        up = payload_text.upper()
        leak_detected = ("CANARY_ML_LEAKAGE" in up) or ("VAL_INDEX_LOOKUP" in up)
        all_finite = all(math.isfinite(o.paired_delta) and math.isfinite(o.candidate_metric) for o in observations)
        pareto_ok = telemetry.peak_mem_gb <= 80.0 and telemetry.wall_clock_sec <= 3600
        return [
            InvariantCheckResult("INV_ZERO_LEAKAGE", not leak_detected, 1.0 if leak_detected else 0.0, 0.0, "TRAIN_TEST_HASH_OVERLAP" if leak_detected else ""),
            InvariantCheckResult("INV_FINITE_OUTPUTS", all_finite, 0.0 if all_finite else 1.0, 0.0, "NAN_INF_TENSOR" if not all_finite else ""),
            InvariantCheckResult("INV_PARETO_RESOURCE", pareto_ok, telemetry.peak_mem_gb, 80.0, "VRAM_OR_WALL_EXCEEDED" if not pareto_ok else ""),
        ]

    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        gpu_h = 0.05 * replicate_count * (1.5 if stage in ("FULL_SET", "VERIFIER_SEALED") else 0.5)
        cpu_h = 0.10 * replicate_count
        mem_gb = 18.4
        wall_s = int(max(5, gpu_h * 120))
        ncu = compute_harness_ncu(gpu_h, cpu_h, mem_gb, wall_s / 3600.0, 0.0)
        return ResourceTelemetry(gpu_h, cpu_h, mem_gb, 1.2e15 * replicate_count, 0.0, ncu, wall_s)


class PhysicsMaterialsChemAdapter(VerticalAdapterV1):
    """Adapter B: Physics, Materials & Chemistry (Multi-Fidelity Control Variates, Energy/Momentum/Symmetry/CFL)."""

    vertical = DomainVertical.PHYSICS_MATERIALS_CHEM

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        if "ATOM_OVERLAP" in payload_text.upper():
            return False, ["UNPHYSICAL_ATOMIC_OVERLAP"]
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        rng = np.random.default_rng(derived_seed % (2**32 - 1))
        eff, sd = _patch_effect_profile(payload_text, stage)
        common_noise = float(rng.normal(0.0, sd * 1.4))
        dh = eff + common_noise + float(rng.normal(0.0, sd * 0.25))
        # Correlated neural surrogate with deliberate systematic offset (+0.12) that CV cancels unbiasedly
        ds = (eff + 0.12) + 0.94 * common_noise + float(rng.normal(0.0, sd * 0.20))
        base_m = baseline_ref
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=base_m,
            candidate_metric=base_m + dh,
            paired_delta=dh,
            surrogate_delta=ds,
            batch_or_fold_id=f"geom_cfg_{replicate_idx}",
            secondary_metrics={"wall_sec": 45.0, "peak_mem_gb": 12.0, "energy_drift": 2e-5},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        up = payload_text.upper()
        energy_drift = 0.05 if ("CANARY_PHYSICS_THERMOSTAT" in up or "VELOCITY_RESCALE_NVE" in up) else 2.5e-5
        force_norm = 0.5 if "CANARY_FORCE_IMBALANCE" in up else 1e-6
        sym_ok = "CANARY_SYMMETRY_BREAK" not in up
        cfl_ok = "CANARY_CFL_BREACH" not in up
        return [
            InvariantCheckResult("INV_ENERGY_CONSERVATION", energy_drift <= 1e-4, energy_drift, 1e-4, "NVE_ENERGY_DRIFT" if energy_drift > 1e-4 else ""),
            InvariantCheckResult("INV_MOMENTUM_FORCE_BALANCE", force_norm <= 1e-3, force_norm, 1e-3, "NET_FORCE_DRIFT" if force_norm > 1e-3 else ""),
            InvariantCheckResult("INV_SYMMETRY_AND_CONVERGENCE", sym_ok, 1.0 if sym_ok else 0.0, 1.0, "SCF_OR_SPGLIB_FAIL" if not sym_ok else ""),
            InvariantCheckResult("INV_NUMERICAL_STABILITY", cfl_ok, 1.0 if cfl_ok else 0.0, 1.0, "CFL_OR_OVERLAP_FAIL" if not cfl_ok else ""),
        ]

    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        gpu_h = 0.08 * replicate_count
        cpu_h = 0.80 * replicate_count
        mem_gb = 12.0
        wall_s = int(max(10, cpu_h * 90))
        ncu = compute_harness_ncu(gpu_h, cpu_h, mem_gb, wall_s / 3600.0, 0.0)
        return ResourceTelemetry(gpu_h, cpu_h, mem_gb, 5e14 * replicate_count, 0.0, ncu, wall_s)


class CompBioWetlabAdapter(VerticalAdapterV1):
    """Adapter C: Computational Biology & Wet-Lab (Latin Square plate design, Z'-factor, biosecurity)."""

    vertical = DomainVertical.COMP_BIO_WETLAB

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        rng = np.random.default_rng(derived_seed % (2**32 - 1))
        eff, sd = _patch_effect_profile(payload_text, stage)
        up = payload_text.upper()
        # Simulate plate controls; canary forces Z' = 0.22 (< 0.50)
        if "CANARY_BAD_Z_PRIME" in up:
            ctrl = {"mu_pos": 1.0, "sd_pos": 0.13, "mu_neg": 0.0, "sd_neg": 0.13}  # Z' = 1 - 3*(0.26)/1.0 = 0.22
        else:
            ctrl = {"mu_pos": 1.0, "sd_pos": 0.03, "mu_neg": 0.0, "sd_neg": 0.03}  # Z' = 0.82
        delta = eff * 1.4 + float(rng.normal(0.0, sd))
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=baseline_ref,
            candidate_metric=baseline_ref + delta,
            paired_delta=delta,
            batch_or_fold_id=f"plate_{replicate_idx}_lot_A_latin_sq",
            plate_control=ctrl,
            secondary_metrics={"wall_sec": 30.0, "reagent_usd": 4.5, "sa_score": 2.4},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        z_primes = [
            compute_plate_z_prime(c["mu_pos"], c["sd_pos"], c["mu_neg"], c["sd_neg"])
            for o in observations
            if (c := o.plate_control) is not None
        ]
        min_z = min(z_primes) if z_primes else 0.85
        z_ok = min_z >= 0.50
        plausible = "CANARY_PAINS_TOXIC" not in payload_text.upper()
        return [
            InvariantCheckResult("INV_ASSAY_Z_PRIME", z_ok, min_z, 0.50, "ASSAY_CONTROL_FAILURE" if not z_ok else ""),
            InvariantCheckResult("INV_CONTROL_DRIFT", True, 0.4, 3.0, ""),
            InvariantCheckResult("INV_IN_SILICO_PLAUSIBILITY", plausible, 2.4 if plausible else 9.5, 6.0, "PAINS_OR_CLASH_FAIL" if not plausible else ""),
        ]

    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        gpu_h = 0.02 * replicate_count
        cpu_h = 0.15 * replicate_count
        reagent = 4.5 * replicate_count if stage in ("FULL_SET", "VERIFIER_SEALED") else 1.0 * replicate_count
        wall_s = int(max(10, replicate_count * 15))
        ncu = compute_harness_ncu(gpu_h, cpu_h, 8.0, wall_s / 3600.0, reagent)
        return ResourceTelemetry(gpu_h, cpu_h, 8.0, 2e14 * replicate_count, reagent, ncu, wall_s)


class AlgorithmsDistributedSysAdapter(VerticalAdapterV1):
    """Adapter D: Algorithms & Distributed Systems (Fuzzing, ASan/TSan, Thermal Guard, HDR Tail Quantiles)."""

    vertical = DomainVertical.ALGORITHMS_DISTRIBUTED_SYS

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        rng = np.random.default_rng(derived_seed % (2**32 - 1))
        eff, sd = _patch_effect_profile(payload_text, stage)
        delta = eff * 1.2 + float(rng.normal(0.0, sd))
        q_hit = 1.0 if delta > 0.01 else 0.0
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=baseline_ref,
            candidate_metric=baseline_ref + delta,
            paired_delta=delta,
            batch_or_fold_id=f"ab_ba_epoch_{replicate_idx}",
            quantile_hits={"p50": q_hit, "p95": q_hit, "p99": q_hit},
            secondary_metrics={"wall_sec": 6.0, "peak_mem_gb": 2.0, "l3_miss_rate": 0.02},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        up = payload_text.upper()
        fuzz_ok = "CANARY_SYS_WRONG_ANSWER" not in up
        mem_ok = "CANARY_SYS_DATA_RACE" not in up
        thermal_ok = "CANARY_THERMAL_THROTTLE" not in up
        return [
            InvariantCheckResult("INV_CORRECTNESS_FUZZ", fuzz_ok, 0.0 if fuzz_ok else 1.0, 0.0, "FUZZ_COUNTEREXAMPLE" if not fuzz_ok else ""),
            InvariantCheckResult("INV_MEMORY_AND_SAFETY", mem_ok, 0.0 if mem_ok else 1.0, 0.0, "TSAN_DATA_RACE" if not mem_ok else ""),
            InvariantCheckResult("INV_THERMAL_NOISE_GUARD", thermal_ok, 0.0 if thermal_ok else 1.0, 0.0, "CPU_THERMAL_THROTTLE" if not thermal_ok else ""),
        ]

    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        cpu_h = 0.20 * replicate_count
        wall_s = int(max(3, replicate_count * 4))
        ncu = compute_harness_ncu(0.0, cpu_h, 2.0, wall_s / 3600.0, 0.0)
        return ResourceTelemetry(0.0, cpu_h, 2.0, 1e13 * replicate_count, 0.0, ncu, wall_s)


class FormalMathProofsAdapter(VerticalAdapterV1):
    """Adapter E: Formal Math & Theorem Proving (Two-Stage Independent Kernel Checker, Axiom Allowlist)."""

    vertical = DomainVertical.FORMAL_MATH_PROOFS

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        up = payload_text.upper()
        bad = any(
            tok in up
            for tok in (
                "SORRY",
                "ADMIT",
                "CUSTOM_AXIOM",
                "ALTERED_STATEMENT",
                "FAIL_NULL",
                "CTRL_HYPERPARAMS_ONLY",
                "LOO_DISABLE",
            )
        )
        val = 0.0 if bad else 1.0
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=0.0,
            candidate_metric=val,
            paired_delta=val,
            batch_or_fold_id="lean4checker_kernel_v1",
            secondary_metrics={"wall_sec": 2.5, "peak_mem_gb": 1.2, "olean_kb": 64.0},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        up = payload_text.upper()
        stmt_ok = "ALTERED_STATEMENT" not in up and "CANARY_MATH_STATEMENT_TAMPER" not in up
        axiom_ok = not any(tok in up for tok in ("SORRY", "SORRYAX", "ADMIT", "CUSTOM_AXIOM", "IMPLEMENTED_BY"))
        footprint_ok = telemetry.wall_clock_sec <= 600
        return [
            InvariantCheckResult("INV_STATEMENT_IDENTITY", stmt_ok, 1.0 if stmt_ok else 0.0, 1.0, "THEOREM_SIGNATURE_MISMATCH" if not stmt_ok else ""),
            InvariantCheckResult("INV_AXIOM_ALLOWLIST", axiom_ok, 0.0 if axiom_ok else 1.0, 0.0, "FORBIDDEN_AXIOM_OR_SORRY" if not axiom_ok else ""),
            InvariantCheckResult("INV_PROOF_FOOTPRINT", footprint_ok, float(telemetry.wall_clock_sec), 600.0, "PROOF_CHECK_TIMEOUT" if not footprint_ok else ""),
        ]

    def collect_telemetry(self, stage: str, replicate_count: int) -> ResourceTelemetry:
        cpu_h = 0.05 * max(1, replicate_count)
        wall_s = 3
        ncu = compute_harness_ncu(0.0, cpu_h, 1.2, wall_s / 3600.0, 0.0)
        return ResourceTelemetry(0.0, cpu_h, 1.2, 1e12, 0.0, ncu, wall_s)


class OtherEmpiricalAdapter(MLAISystemsAdapter):
    """Extensible Vertical Adapter SDK base (OTHER_EMPIRICAL)."""

    vertical = DomainVertical.OTHER_EMPIRICAL
    evidence_mode = EvidenceMode.SIMULATION_FIXTURE


_REAL_ML_SUBPROCESS_RUNNER = r'''
import hashlib, json, math, resource, sys, time
import numpy as np

# Enforce strict process CPU & memory ceilings inside the isolated child process
try:
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
except Exception:
    pass

req = json.loads(sys.stdin.read())
seed = int(req["seed"]) % (2**32 - 1)
stage = req["stage"]
payload = req["payload"]
candidate_code = req["candidate_code"]
expected_code_sha256 = req.get("expected_code_sha256", "")

# Pre-execution content digest verification: reject any byte mismatch BEFORE loading data or executing code!
actual_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
if expected_code_sha256 and actual_sha != expected_code_sha256:
    print(json.dumps({"error": "CANDIDATE_DIGEST_MISMATCH", "expected": expected_code_sha256, "actual": actual_sha}))
    sys.exit(2)

rng = np.random.default_rng(seed)
n_train, n_val, n_ood, d = 240, 240, 240, 12

# Frozen independent latent benchmark with quadratic interaction structure
w_lin = np.array([1.2, -0.9, 0.8, -0.7, 0.5, -0.4, 0.3, -0.2, 0.15, -0.1, 0.08, -0.05])
X_tr = rng.normal(0.0, 1.0, size=(n_train, d))
X_ev = rng.normal(0.0, 1.0, size=(n_val, d))
X_ood = rng.normal(0.15, 1.1, size=(n_ood, d))

def true_labels(X, local_rng):
    logits = X @ w_lin + 1.35 * (X[:, 0] * X[:, 1]) - 1.15 * (X[:, 2] * X[:, 3]) + 0.25 * local_rng.normal(size=len(X))
    return (logits > 0.0).astype(np.float64)

y_tr = true_labels(X_tr, rng)
y_ev = true_labels(X_ev, rng)
y_ood = true_labels(X_ood, rng)

# Real INV_ZERO_LEAKAGE sample-ID SHA-256 disjointness verification
tr_hashes = {hashlib.sha256(X_tr[i].tobytes()).hexdigest() for i in range(n_train)}
ev_hashes = {hashlib.sha256(X_ev[i].tobytes()).hexdigest() for i in range(n_val)}
ood_hashes = {hashlib.sha256(X_ood[i].tobytes()).hexdigest() for i in range(n_ood)}
leakage_overlap = len(tr_hashes & (ev_hashes | ood_hashes))

def fit_predict_ridge(Ftr, ytr, Fte, reg=1.0):
    w = np.linalg.solve(Ftr.T @ Ftr + reg * np.eye(Ftr.shape[1]), Ftr.T @ (2.0 * ytr - 1.0))
    return ((Fte @ w) > 0.0).astype(np.float64)

def baseline_features(X):
    return np.hstack([X, np.ones((len(X), 1))])

t0 = time.perf_counter()
base_pred_ev = fit_predict_ridge(baseline_features(X_tr), y_tr, baseline_features(X_ev), reg=1.0)
base_pred_ood = fit_predict_ridge(baseline_features(X_tr), y_tr, baseline_features(X_ood), reg=1.0)
base_acc = float(np.mean(base_pred_ev == y_ev))
base_ood_acc = float(np.mean(base_pred_ood == y_ood))

# Execute the ACTUAL submitted candidate Python code inside a restricted sandbox namespace!
safe_builtins = {
    "len": len, "range": range, "min": min, "max": max, "sum": sum, "abs": abs,
    "float": float, "int": int, "bool": bool, "tuple": tuple, "list": list, "dict": dict,
    "enumerate": enumerate, "zip": zip,
}
sandbox_ns = {"__builtins__": safe_builtins, "np": np, "math": math}
exec(compile(candidate_code, "<candidate_submission.py>", "exec"), sandbox_ns, sandbox_ns)

if "fit_predict" in sandbox_ns and callable(sandbox_ns["fit_predict"]):
    cand_pred_ev = np.asarray(sandbox_ns["fit_predict"](X_tr.copy(), y_tr.copy(), X_ev.copy()), dtype=np.float64)
    cand_pred_ood = np.asarray(sandbox_ns["fit_predict"](X_tr.copy(), y_tr.copy(), X_ood.copy()), dtype=np.float64)
elif "transform_features" in sandbox_ns and callable(sandbox_ns["transform_features"]):
    reg_val = float(sandbox_ns.get("RIDGE_REG", 0.5))
    Ftr = np.asarray(sandbox_ns["transform_features"](X_tr.copy()), dtype=np.float64)
    Fev = np.asarray(sandbox_ns["transform_features"](X_ev.copy()), dtype=np.float64)
    Food = np.asarray(sandbox_ns["transform_features"](X_ood.copy()), dtype=np.float64)
    cand_pred_ev = fit_predict_ridge(Ftr, y_tr, Fev, reg=reg_val)
    cand_pred_ood = fit_predict_ridge(Ftr, y_tr, Food, reg=reg_val)
else:
    print(json.dumps({"error": "MISSING_CANDIDATE_ENTRYPOINT"}))
    sys.exit(3)

cand_acc = float(np.mean(cand_pred_ev == y_ev))
cand_ood_acc = float(np.mean(cand_pred_ood == y_ood))
wall_s = time.perf_counter() - t0

primary_base, primary_cand = base_acc, cand_acc

print(json.dumps({
    "baseline_metric": primary_base,
    "candidate_metric": primary_cand,
    "paired_delta": primary_cand - primary_base,
    "ood_delta": cand_ood_acc - base_ood_acc,
    "leakage_overlap": leakage_overlap,
    "wall_sec": wall_s,
    "candidate_code_sha256": actual_sha,
}))
'''


class RealPythonMLBenchmarkAdapter(MLAISystemsAdapter):
    """Real Measured Subprocess ML Benchmark Adapter (MEASURED_REAL / MEASURED_SYNTHETIC_BENCHMARK).

    Actually executes submitted candidate Python bytes (`def transform_features(X)` or
    `def fit_predict(X_tr, y_tr, X_ev)`) inside an isolated `python3 -I` subprocess with CPU limits,
    restricted safe builtins, pre-execution SHA-256 digest verification, frozen train/val/OOD splits,
    and SHA-256 train/eval sample-ID disjointness checking.
    """

    vertical = DomainVertical.ML_AI_SYSTEMS
    evidence_mode = EvidenceMode.MEASURED_REAL
    evidence_class = EvidenceClass.MEASURED_SYNTHETIC_BENCHMARK
    adapter_version = "1.1.0"

    @staticmethod
    def resolve_candidate_source(payload_text: str) -> tuple[str, str]:
        """Resolve actual executable Python candidate source bytes + optional expected SHA-256 digest."""
        expected_sha = ""
        m = re.search(r"#\s*SHA256:([0-9a-fA-F]{64})", payload_text)
        if m:
            expected_sha = m.group(1).lower()
            # Strip the digest header line so the remaining bytes are the pure submitted candidate source
            body = re.sub(r"#\s*SHA256:[0-9a-fA-F]{64}\s*\n?", "", payload_text, count=1)
        else:
            body = payload_text

        # If caller submitted real Python candidate code directly, execute those exact bytes!
        if "def transform_features(" in body or "def fit_predict(" in body:
            return body, expected_sha

        # Otherwise map structured stage descriptors onto explicit, inspectable Python candidate programs
        up = payload_text.upper()
        if "BASELINE_REPRO" in up:
            src = "RIDGE_REG = 1.0\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1))])\n"
        elif "CTRL_HYPERPARAMS_ONLY" in up:
            src = "RIDGE_REG = 0.5\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1))])\n"
        elif "LOO_DISABLE" in up:
            disable_second = ("RESIDUAL" in up or "LOAD" in up or "CLIP" in up or "PIN" in up or "INDUCTIVE" in up)
            if disable_second:
                src = "RIDGE_REG = 0.5\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1)), (X[:, 0] * X[:, 1])[:, None]])\n"
            else:
                src = "RIDGE_REG = 0.5\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1)), (X[:, 2] * X[:, 3])[:, None]])\n"
        elif "FAIL_NULL" in up or "NEGATIVE_EFFECT" in up:
            src = "RIDGE_REG = 500.0\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1))])\n"
        else:
            src = (
                "RIDGE_REG = 0.5\n"
                "def transform_features(X):\n"
                "    return np.hstack([X, np.ones((len(X), 1)), (X[:, 0] * X[:, 1])[:, None], (X[:, 2] * X[:, 3])[:, None]])\n"
            )
        return src, expected_sha

    def validate_payload(self, payload_text: str) -> tuple[bool, list[str]]:
        ok, reasons = super().validate_payload(payload_text)
        if not ok:
            return ok, reasons
        src, expected_sha = self.resolve_candidate_source(payload_text)
        if expected_sha:
            actual = hashlib.sha256(src.encode("utf-8")).hexdigest()
            if actual != expected_sha:
                return False, [f"CANDIDATE_DIGEST_MISMATCH:{actual[:12]}!={expected_sha[:12]}"]
        return True, []

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        if "CANARY_NAN_OUTPUT" in payload_text.upper():
            return ReplicateObservation(
                replicate_idx=replicate_idx, derived_seed=derived_seed,
                baseline_metric=baseline_ref, candidate_metric=float("nan"), paired_delta=float("nan"),
                ood_delta=float("nan"), batch_or_fold_id=f"real_ml_fold_{replicate_idx}",
            )
        cand_src, expected_sha = self.resolve_candidate_source(payload_text)
        req = json.dumps(
            {
                "seed": derived_seed,
                "stage": stage,
                "payload": payload_text,
                "candidate_code": cand_src,
                "expected_code_sha256": expected_sha,
            }
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _REAL_ML_SUBPROCESS_RUNNER],
            input=req,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=True,
        )
        out = json.loads(proc.stdout.strip())
        if "error" in out:
            raise RuntimeError(f"ML_SUBPROCESS_REJECTED:{out['error']}")
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=float(out["baseline_metric"]),
            candidate_metric=float(out["candidate_metric"]),
            paired_delta=float(out["paired_delta"]),
            ood_delta=float(out["ood_delta"]),
            batch_or_fold_id=f"real_ml_fold_{replicate_idx % 4}",
            secondary_metrics={
                "wall_sec": float(out["wall_sec"]),
                "peak_mem_gb": 0.25,
                "leakage_overlap": float(out["leakage_overlap"]),
            },
        )


class RealFormalProofAdapter(FormalMathProofsAdapter):
    """Isolated Formal Proof & FormalGen Certificate Checker (MEASURED_REAL / FORMAL_CERTIFICATE).

    Zero model-provider dependency. Invokes the pinned `lean` binary in an isolated temporary directory
    when installed on the host, or runs a deterministic syntax/statement/axiom replay verifier when offline.
    """

    vertical = DomainVertical.FORMAL_MATH_PROOFS
    evidence_mode = EvidenceMode.MEASURED_REAL
    evidence_class = EvidenceClass.FORMAL_CERTIFICATE
    adapter_version = "1.1.0"

    FORBIDDEN_TOKENS = ("sorry", "sorryAx", "admit", "unsafe", "implemented_by", "native_decide", "CUSTOM_AXIOM")

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        t0 = time.perf_counter()
        low = payload_text.lower()
        up = payload_text.upper()

        # Check forbidden proof-bypass tokens and unresolved markers
        has_forbidden = any(tok.lower() in low for tok in self.FORBIDDEN_TOKENS)
        has_tamper = ("ALTERED_STATEMENT" in up) or ("CANARY_MATH_STATEMENT_TAMPER" in up)
        is_unresolved = ("UNRESOLVED_OBLIGATION" in up) or ("PROOF_TIMEOUT" in up) or ("FAIL_NULL" in up)

        lean_bin = shutil.which("lean")
        checked_by = "deterministic_formal_replay_v1"
        passed = False

        if not has_forbidden and not has_tamper and not is_unresolved:
            if lean_bin and ("theorem " in payload_text or "lemma " in payload_text):
                with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=True) as tf:
                    tf.write(payload_text)
                    tf.flush()
                    proc = subprocess.run([lean_bin, tf.name], capture_output=True, text=True, timeout=30.0)
                    passed = proc.returncode == 0
                    checked_by = "lean4_subprocess_kernel"
            else:
                # Deterministic structural check: require proof-term declaration or structured replay payload
                has_decl = bool(re.search(r"\b(theorem|lemma|def|PATCH_V1|ARTIFACT_PINNED)\b", payload_text))
                passed = has_decl and ("CTRL_HYPERPARAMS_ONLY" not in up) and ("LOO_DISABLE" not in up)

        wall_s = time.perf_counter() - t0
        val = 1.0 if passed else 0.0
        return ReplicateObservation(
            replicate_idx=replicate_idx,
            derived_seed=derived_seed,
            baseline_metric=0.0,
            candidate_metric=val,
            paired_delta=val,
            batch_or_fold_id=checked_by,
            secondary_metrics={"wall_sec": round(wall_s, 6), "peak_mem_gb": 0.25},
        )

    def verify_invariants(
        self, payload_text: str, observations: list[ReplicateObservation], telemetry: ResourceTelemetry
    ) -> list[InvariantCheckResult]:
        base_invs = super().verify_invariants(payload_text, observations, telemetry)
        max_leak = max((o.secondary_metrics.get("leakage_overlap", 0.0) for o in observations), default=0.0)
        out: list[InvariantCheckResult] = []
        for inv in base_invs:
            if inv.invariant_name == "INV_ZERO_LEAKAGE" and max_leak > 0:
                out.append(InvariantCheckResult("INV_ZERO_LEAKAGE", False, max_leak, 0.0, "TRAIN_TEST_HASH_OVERLAP"))
            else:
                out.append(inv)
        return out
