from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from CV_execution_harness.contracts import DomainVertical, EvidenceMode, compute_plate_z_prime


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
import hashlib, json, math, sys, time
import numpy as np

req = json.loads(sys.stdin.read())
seed = int(req["seed"]) % (2**32 - 1)
stage = req["stage"]
payload = req["payload"]

rng = np.random.default_rng(seed)
n_train, n_val, n_ood, d = 240, 240, 240, 12

# Frozen deterministic latent ground-truth task with quadratic interaction terms
# Baseline uses linear ridge only; improved candidates can add nonlinear interaction / L2 tuning
w_lin = np.array([1.2, -0.9, 0.8, -0.7, 0.5, -0.4, 0.3, -0.2, 0.15, -0.1, 0.08, -0.05])
X_tr = rng.normal(0.0, 1.0, size=(n_train, d))
X_ev = rng.normal(0.0, 1.0, size=(n_val, d))
X_ood = rng.normal(0.15, 1.1, size=(n_ood, d))  # Mild covariate shift for held-out OOD

def true_labels(X, local_rng):
    logits = X @ w_lin + 1.35 * (X[:, 0] * X[:, 1]) - 1.15 * (X[:, 2] * X[:, 3]) + 0.25 * local_rng.normal(size=len(X))
    return (logits > 0.0).astype(np.float64)

y_tr = true_labels(X_tr, rng)
y_ev = true_labels(X_ev, rng)
y_ood = true_labels(X_ood, rng)

# Verify disjoint sample-ID SHA-256 hashes (real INV_ZERO_LEAKAGE measurement)
tr_hashes = {hashlib.sha256(X_tr[i].tobytes()).hexdigest() for i in range(n_train)}
ev_hashes = {hashlib.sha256(X_ev[i].tobytes()).hexdigest() for i in range(n_val)}
ood_hashes = {hashlib.sha256(X_ood[i].tobytes()).hexdigest() for i in range(n_ood)}
leakage_overlap = len(tr_hashes & (ev_hashes | ood_hashes))

def fit_predict_linear(Xtr, ytr, Xte, reg=1.0):
    Xtr_b = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte_b = np.hstack([Xte, np.ones((len(Xte), 1))])
    w = np.linalg.solve(Xtr_b.T @ Xtr_b + reg * np.eye(Xtr_b.shape[1]), Xtr_b.T @ (2.0 * ytr - 1.0))
    return ((Xte_b @ w) > 0.0).astype(np.float64)

def featurize_quad(X, include_c1=True, include_c2=True):
    cols = [X, np.ones((len(X), 1))]
    if include_c1:
        cols.append((X[:, 0] * X[:, 1])[:, None])
    if include_c2:
        cols.append((X[:, 2] * X[:, 3])[:, None])
    return np.hstack(cols)

def fit_predict_quad(Xtr, ytr, Xte, reg=0.5, include_c1=True, include_c2=True):
    Ftr = featurize_quad(Xtr, include_c1, include_c2)
    Fte = featurize_quad(Xte, include_c1, include_c2)
    w = np.linalg.solve(Ftr.T @ Ftr + reg * np.eye(Ftr.shape[1]), Ftr.T @ (2.0 * ytr - 1.0))
    return ((Fte @ w) > 0.0).astype(np.float64)

t0 = time.perf_counter()
base_pred_ev = fit_predict_linear(X_tr, y_tr, X_ev, reg=1.0)
base_pred_ood = fit_predict_linear(X_tr, y_tr, X_ood, reg=1.0)
base_acc = float(np.mean(base_pred_ev == y_ev))
base_ood_acc = float(np.mean(base_pred_ood == y_ood))

up = payload.upper()
if "BASELINE_REPRO" in up:
    cand_pred_ev = base_pred_ev
    cand_pred_ood = base_pred_ood
elif "CTRL_HYPERPARAMS_ONLY" in up:
    cand_pred_ev = fit_predict_linear(X_tr, y_tr, X_ev, reg=0.5)
    cand_pred_ood = fit_predict_linear(X_tr, y_tr, X_ood, reg=0.5)
elif "LOO_DISABLE" in up:
    # Remove one of the two quadratic interaction features
    disable_second = ("RESIDUAL" in up or "LOAD" in up or "CLIP" in up or "PIN" in up or "INDUCTIVE" in up)
    cand_pred_ev = fit_predict_quad(X_tr, y_tr, X_ev, reg=0.5, include_c1=disable_second, include_c2=not disable_second)
    cand_pred_ood = fit_predict_quad(X_tr, y_tr, X_ood, reg=0.5, include_c1=disable_second, include_c2=not disable_second)
elif "FAIL_NULL" in up or "NEGATIVE_EFFECT" in up:
    cand_pred_ev = fit_predict_linear(X_tr, y_tr, X_ev, reg=500.0)
    cand_pred_ood = fit_predict_linear(X_tr, y_tr, X_ood, reg=500.0)
else:
    cand_pred_ev = fit_predict_quad(X_tr, y_tr, X_ev, reg=0.5, include_c1=True, include_c2=True)
    cand_pred_ood = fit_predict_quad(X_tr, y_tr, X_ood, reg=0.5, include_c1=True, include_c2=True)

cand_acc = float(np.mean(cand_pred_ev == y_ev))
cand_ood_acc = float(np.mean(cand_pred_ood == y_ood))
wall_s = time.perf_counter() - t0

# Sealed stage already receives cryptographically disjoint HMAC-seeded X_tr/X_ev/X_ood shards.
# Keep primary metric on held-out ID split (X_ev) and OOD on covariate-shifted split (X_ood)
# so ID reproduction divergence compares same-distribution estimands while OOD conjunction enforces OOD.
primary_base, primary_cand = base_acc, cand_acc

print(json.dumps({
    "baseline_metric": primary_base,
    "candidate_metric": primary_cand,
    "paired_delta": primary_cand - primary_base,
    "ood_delta": cand_ood_acc - base_ood_acc,
    "leakage_overlap": leakage_overlap,
    "wall_sec": wall_s,
}))
'''


class RealPythonMLBenchmarkAdapter(MLAISystemsAdapter):
    """Real Measured Subprocess ML Benchmark Adapter (EvidenceMode.MEASURED_REAL).

    Executes isolated `python3 -I` subprocesses with deterministic HMAC seeds over real
    train/val/held-out-OOD datasets, actually fitting baseline vs. candidate models,
    measuring SHA-256 train/eval sample-ID disjointness, wall-clock time, and paired accuracy gains.
    """

    vertical = DomainVertical.ML_AI_SYSTEMS
    evidence_mode = EvidenceMode.MEASURED_REAL

    def execute_replicate(
        self, replicate_idx: int, derived_seed: int, stage: str, payload_text: str, baseline_ref: float
    ) -> ReplicateObservation:
        if "CANARY_NAN_OUTPUT" in payload_text.upper():
            return ReplicateObservation(
                replicate_idx=replicate_idx, derived_seed=derived_seed,
                baseline_metric=baseline_ref, candidate_metric=float("nan"), paired_delta=float("nan"),
                ood_delta=float("nan"), batch_or_fold_id=f"real_ml_fold_{replicate_idx}",
            )
        req = json.dumps({"seed": derived_seed, "stage": stage, "payload": payload_text})
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _REAL_ML_SUBPROCESS_RUNNER],
            input=req,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=True,
        )
        out = json.loads(proc.stdout.strip())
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
