from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from GAIA_engine.models import DomainVertical, Ed25519KeyPair, new_id, sha256_hex
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from CV_execution_harness.security_and_crypto import (
    DSSEAttestor,
    DSSEEnvelope,
    DiagnosticSanitizer,
    PreFlightPolicyGate,
    SeedKDF,
)
from CV_execution_harness.vertical_adapters import (
    AlgorithmsDistributedSysAdapter,
    CompBioWetlabAdapter,
    FormalMathProofsAdapter,
    InvariantCheckResult,
    MLAISystemsAdapter,
    OtherEmpiricalAdapter,
    PhysicsMaterialsChemAdapter,
    ReplicateObservation,
    ResourceTelemetry,
    VerticalAdapterV1,
)
from scientist_two.types_and_guards import HarnessStatus, SignedExperimentRun


@dataclass
class ExecutionRecord:
    execution_id: str
    idempotency_key: str
    charter_id: str
    contract_id: str
    vertical: DomainVertical
    stage: str
    lease_id: str
    fencing_token: int
    baseline_artifact_hash: str
    candidate_artifact_hash: str
    payload_text: str
    state: str = "QUEUED"  # QUEUED | PREFLIGHT_OK | RESERVING | RUNNING | INVARIANT_CHECK | ATTESTING | COMPLETED | FAILED | PREEMPTED
    status: str = "OK"
    observations: list[ReplicateObservation] = field(default_factory=list)
    invariants: list[InvariantCheckResult] = field(default_factory=list)
    telemetry: ResourceTelemetry | None = None
    sanitized_trace: str = ""
    envelope: DSSEEnvelope | None = None
    receipt_payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None


class CrossVerticalExecutionHarness:
    """Subsystem 5: Cross-Vertical Execution Harness & Cryptographic Attestation Plane.

    Implements:
      - Harness Gateway with SPIFFE role enforcement & etcd fencing validation
      - OPA Pre-Flight Policy Gate + Oracle Independence + Biosecurity screening
      - HMAC-SHA256 SeedKDF with deterministic AppendReplicates extension
      - 5 Vertical Adapters + Extensible SDK (OTHER_EMPIRICAL)
      - DSSE / Ed25519 HSM Receipt Attestation & Diagnostic Sanitization
    """

    def __init__(
        self,
        dag: EpistemicDAG | None = None,
        leases: LeaseManager | None = None,
        attestor: DSSEAttestor | None = None,
        seed_kdf: SeedKDF | None = None,
        enforce_leases: bool = True,
    ):
        self.dag = dag
        self.leases = leases
        self.attestor = attestor or DSSEAttestor()
        self.seed_kdf = seed_kdf or SeedKDF()
        self.enforce_leases = enforce_leases
        self._lock = threading.RLock()

        self.adapters: dict[DomainVertical, VerticalAdapterV1] = {
            DomainVertical.ML_AI_SYSTEMS: MLAISystemsAdapter(),
            DomainVertical.PHYSICS_MATERIALS_CHEM: PhysicsMaterialsChemAdapter(),
            DomainVertical.COMP_BIO_WETLAB: CompBioWetlabAdapter(),
            DomainVertical.ALGORITHMS_DISTRIBUTED_SYS: AlgorithmsDistributedSysAdapter(),
            DomainVertical.FORMAL_MATH_PROOFS: FormalMathProofsAdapter(),
            DomainVertical.OTHER_EMPIRICAL: OtherEmpiricalAdapter(),
        }
        self._executions: dict[str, ExecutionRecord] = {}
        self._by_idempotency: dict[str, str] = {}
        self._cancelled_ids: set[str] = set()
        self._quarantined_adapters: set[DomainVertical] = set()
        self._total_ncu: float = 0.0

    def register_adapter(self, adapter: VerticalAdapterV1) -> None:
        self.adapters[adapter.vertical] = adapter

    def submit_experiment(
        self,
        charter_id: str,
        contract_id: str,
        vertical: DomainVertical,
        stage: str,
        baseline_artifact_hash: str,
        payload_text: str,
        replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "scout",
        replicate_start_idx: int = 0,
        idempotency_key: str | None = None,
        biosafety_approval_jwt: str = "",
    ) -> ExecutionRecord:
        idem = idempotency_key or f"{charter_id}|{stage}|{replicate_start_idx}|{replicates}|{sha256_hex(payload_text)[:12]}"
        with self._lock:
            if idem in self._by_idempotency:
                return self._executions[self._by_idempotency[idem]]

        exec_id = new_id("run")
        cand_hash = sha256_hex(f"{baseline_artifact_hash}|{payload_text}")
        rec = ExecutionRecord(
            execution_id=exec_id,
            idempotency_key=idem,
            charter_id=charter_id,
            contract_id=contract_id,
            vertical=vertical,
            stage=stage,
            lease_id=lease_id,
            fencing_token=fencing_token,
            baseline_artifact_hash=baseline_artifact_hash,
            candidate_artifact_hash=cand_hash,
            payload_text=payload_text,
            state="QUEUED",
        )

        # Adapter quarantine circuit breaker check
        if vertical in self._quarantined_adapters:
            rec.state = "FAILED"
            rec.status = HarnessStatus.SECURITY_VIOLATION.value
            rec.sanitized_trace = f"Adapter {vertical.value} is currently quarantined."
            return self._attest_and_store(rec)

        # Step 1: Pre-Flight Policy & Lineage Gate
        caller_spiffe = f"spiffe://swarm/role/{caller_role}"
        lease_valid = True
        if self.enforce_leases and self.leases is not None and caller_role != "verifier":
            lease_valid = self.leases.validate(lease_id, fencing_token)

        oracle_independent = True
        holdout_ok = True
        baseline_ref = 0.70
        if self.dag is not None:
            oracle_independent = self.dag.assert_oracle_independence(baseline_artifact_hash, contract_id)
            ctr = self.dag.get_contract(contract_id)
            if ctr is not None:
                holdout_ok = ctr.contract_status == "ACTIVE" and ctr.holdout_queries_used < ctr.holdout_query_budget
                baseline_ref = float(ctr.primary_metric_spec.get("baseline_reference", 0.70))

        requires_bio_jwt = (vertical == DomainVertical.COMP_BIO_WETLAB and "BSL2_PHYSICAL_DISPATCH" in payload_text.upper())
        pf = PreFlightPolicyGate.evaluate(
            caller_spiffe=caller_spiffe,
            stage=stage,
            vertical=vertical,
            payload_text=payload_text,
            lease_valid=lease_valid,
            oracle_independent=oracle_independent,
            holdout_budget_ok=holdout_ok,
            requires_biosafety_jwt=requires_bio_jwt,
            biosafety_approval_jwt=biosafety_approval_jwt,
        )
        if not pf.allowed:
            rec.state = "FAILED"
            rec.status = HarnessStatus.SECURITY_VIOLATION.value
            rec.invariants = [
                InvariantCheckResult("PREFLIGHT_POLICY_GATE", False, 1.0, 0.0, ";".join(pf.reasons))
            ]
            rec.sanitized_trace = DiagnosticSanitizer.sanitize(f"PREFLIGHT_DENIED: {pf.reasons}", stage)
            return self._attest_and_store(rec)

        rec.state = "PREFLIGHT_OK"
        adapter = self.adapters[vertical]
        valid_ok, val_errs = adapter.validate_payload(payload_text)
        if not valid_ok:
            rec.state = "FAILED"
            rec.status = HarnessStatus.INVARIANT_BREACH.value
            rec.invariants = [InvariantCheckResult("PAYLOAD_VALIDATION", False, 1.0, 0.0, ";".join(val_errs))]
            rec.sanitized_trace = DiagnosticSanitizer.sanitize(f"PAYLOAD_INVALID: {val_errs}", stage)
            return self._attest_and_store(rec)

        # Step 2: Execute Deterministic Replicates via SeedKDF
        rec.state = "RUNNING"
        observations: list[ReplicateObservation] = []
        raw_trace_lines = [f"stage={stage} vertical={vertical.value} replicates={replicates}"]
        for idx in range(replicate_start_idx, replicate_start_idx + max(1, replicates)):
            if exec_id in self._cancelled_ids:
                rec.state = "PREEMPTED"
                rec.status = HarnessStatus.QUOTA_EXCEEDED.value
                rec.sanitized_trace = "PREEMPTED_BY_ORCHESTRATOR"
                return self._attest_and_store(rec)
            seed = self.seed_kdf.derive_seed(contract_id, stage, idx)
            obs = adapter.execute_replicate(idx, seed, stage, payload_text, baseline_ref)
            observations.append(obs)
            raw_trace_lines.append(
                f"rep={idx} delta={obs.paired_delta:.5f} fold={obs.batch_or_fold_id}"
            )

        rec.observations = observations
        rec.telemetry = adapter.collect_telemetry(stage, len(observations))
        with self._lock:
            self._total_ncu += rec.telemetry.total_ncu_consumed

        # Step 3: Post-Execution Domain Invariant Verifiers
        rec.state = "INVARIANT_CHECK"
        inv_results = adapter.verify_invariants(payload_text, observations, rec.telemetry)
        rec.invariants = inv_results
        all_passed = all(r.passed for r in inv_results)

        if not all_passed:
            rec.state = "COMPLETED"
            rec.status = HarnessStatus.INVARIANT_BREACH.value
            failed_names = [f"{r.invariant_name}:{r.failure_code}" for r in inv_results if not r.passed]
            raw_trace_lines.append(f"INVARIANT_BREACH: {failed_names}")
        else:
            rec.state = "COMPLETED"
            rec.status = HarnessStatus.OK.value

        rec.sanitized_trace = DiagnosticSanitizer.sanitize("\n".join(raw_trace_lines), stage)
        return self._attest_and_store(rec)

    def append_replicates(
        self,
        parent_execution_id: str,
        additional_replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "finisher",
    ) -> ExecutionRecord:
        """Deterministically extend an existing execution with non-overlapping HMAC seeds (Section 2.3)."""
        with self._lock:
            parent = self._executions.get(parent_execution_id)
        if parent is None:
            raise KeyError(f"Unknown parent_execution_id: {parent_execution_id}")

        next_start = len(parent.observations)
        ext = self.submit_experiment(
            charter_id=parent.charter_id,
            contract_id=parent.contract_id,
            vertical=parent.vertical,
            stage=parent.stage,
            baseline_artifact_hash=parent.baseline_artifact_hash,
            payload_text=parent.payload_text,
            replicates=additional_replicates,
            lease_id=lease_id,
            fencing_token=fencing_token,
            caller_role=caller_role,
            replicate_start_idx=next_start,
        )
        # Merge observations so downstream SAVI receives contiguous series [0 .. next_start + additional - 1]
        ext.observations = list(parent.observations) + list(ext.observations)
        return self._attest_and_store(ext)

    def cancel_execution(self, execution_id: str) -> bool:
        with self._lock:
            self._cancelled_ids.add(execution_id)
            rec = self._executions.get(execution_id)
            if rec is not None and rec.state == "RUNNING":
                rec.state = "PREEMPTED"
                return True
        return True

    def get_signed_receipt(self, execution_id: str) -> DSSEEnvelope | None:
        with self._lock:
            rec = self._executions.get(execution_id)
            return rec.envelope if rec else None

    def _attest_and_store(self, rec: ExecutionRecord) -> ExecutionRecord:
        rec.state = "ATTESTING" if rec.state != "FAILED" else "FAILED"
        rec.completed_at = time.time()
        seed_manifest = self.seed_kdf.derive_seed_manifest_hash(
            rec.contract_id, rec.stage, 0, max(1, len(rec.observations))
        )
        deltas = [o.paired_delta for o in rec.observations]
        finite_deltas = [d for d in deltas if math.isfinite(d)]
        mean_gain = float(np.mean(finite_deltas)) if finite_deltas else 0.0
        se_gain = (
            float(np.std(finite_deltas, ddof=1) / math.sqrt(len(finite_deltas)))
            if len(finite_deltas) > 1
            else 0.0
        )

        payload = {
            "execution_id": rec.execution_id,
            "charter_id": rec.charter_id,
            "evaluation_contract_id": rec.contract_id,
            "vertical": rec.vertical.value,
            "stage": rec.stage,
            "baseline_artifact_hash": rec.baseline_artifact_hash,
            "candidate_artifact_hash": rec.candidate_artifact_hash,
            "seed_manifest_hash": seed_manifest,
            "status": rec.status,
            "mean_gain": round(mean_gain, 6),
            "se_gain": round(se_gain, 6),
            "replicates": len(rec.observations),
            "invariants": [i.to_dict() for i in rec.invariants],
            "telemetry": rec.telemetry.to_dict() if rec.telemetry else {},
            "completed_at": int(rec.completed_at),
        }
        rec.receipt_payload = payload
        rec.envelope = self.attestor.sign_receipt(payload)
        if rec.state == "ATTESTING":
            rec.state = "COMPLETED"
        with self._lock:
            self._executions[rec.execution_id] = rec
            self._by_idempotency[rec.idempotency_key] = rec.execution_id
        return rec

    # =========================================================================
    # Subsystem 4 ExecutionHarnessClient Protocol Implementation
    # =========================================================================

    async def execute(
        self,
        charter_id: str,
        contract_id: str,
        stage: str,
        baseline_hash: str,
        intervention_patch: str,
        replicates: int,
        lease_id: str,
        fencing_token: int,
        vertical: str = "ML_AI_SYSTEMS",
        caller_role: str = "scout",
    ) -> SignedExperimentRun:
        rec = self.submit_experiment(
            charter_id=charter_id,
            contract_id=contract_id,
            vertical=DomainVertical(vertical),
            stage=stage,
            baseline_artifact_hash=baseline_hash,
            payload_text=intervention_patch,
            replicates=replicates,
            lease_id=lease_id,
            fencing_token=fencing_token,
            caller_role=caller_role,
        )
        return self._record_to_signed_run(rec)

    def _record_to_signed_run(self, rec: ExecutionRecord) -> SignedExperimentRun:
        deltas = tuple(o.paired_delta for o in rec.observations)
        ood = tuple(o.ood_delta for o in rec.observations if o.ood_delta is not None)
        surr = tuple(o.surrogate_delta for o in rec.observations if rec.vertical == DomainVertical.PHYSICS_MATERIALS_CHEM)
        surr_indep_mean = float(np.mean(surr)) if surr else None
        plates = tuple(o.plate_control for o in rec.observations if o.plate_control is not None)
        q_ind: dict[str, tuple[float, ...]] = {}
        if rec.observations and rec.observations[0].quantile_hits:
            for k in rec.observations[0].quantile_hits:
                q_ind[k] = tuple(o.quantile_hits.get(k, 0.0) for o in rec.observations)

        finite = [d for d in deltas if math.isfinite(d)]
        mean_g = float(np.mean(finite)) if finite else 0.0
        se_g = float(np.std(finite, ddof=1) / math.sqrt(len(finite))) if len(finite) > 1 else 0.0
        tel = rec.telemetry.to_dict() if rec.telemetry else {"total_ncu_consumed": 0.1, "wall_clock_sec": 1, "peak_mem_gb": 1.0}
        sig_hex = rec.envelope.ed25519_signature_hex if rec.envelope else ""
        return SignedExperimentRun(
            run_id=rec.execution_id,
            stage=rec.stage,
            status=HarnessStatus(rec.status),
            artifact_hash=rec.candidate_artifact_hash,
            parent_artifact_hashes=(rec.baseline_artifact_hash,),
            metric_series=deltas,
            mean_gain=mean_g,
            se_gain=se_g,
            resource_vector={
                "wall_sec": float(tel.get("wall_clock_sec", 1)),
                "peak_mem_gb": float(tel.get("peak_mem_gb", 1.0)),
                "ncu": float(tel.get("total_ncu_consumed", 0.1)),
            },
            invariants_passed=all(i.passed for i in rec.invariants) and rec.status == HarnessStatus.OK.value,
            invariant_details=[i.to_dict() for i in rec.invariants],
            truncated_stderr=rec.sanitized_trace,
            cost_credits=float(tel.get("total_ncu_consumed", 0.1)),
            harness_signature=sig_hex,
            ood_series=ood,
            surrogate_series=surr,
            surrogate_indep_mean=surr_indep_mean,
            plate_controls=plates,
            quantile_indicators=q_ind,
        )

    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool:
        with self._lock:
            rec = self._executions.get(run_id)
        if rec is None or rec.envelope is None:
            return False
        if rec.envelope.ed25519_signature_hex != sig:
            return False
        return self.attestor.verify_envelope(rec.envelope)

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_executions": len(self._executions),
                "total_ncu_consumed": round(self._total_ncu, 4),
                "adapters": sorted(v.value for v in self.adapters),
                "quarantined_adapters": sorted(v.value for v in self._quarantined_adapters),
                "signer_key_id": self.attestor.keypair.key_id,
            }


# =============================================================================
# Section 6.4: Continuous Epistemic Chaos & Red-Team Canary Verification Suite
# =============================================================================

def run_epistemic_chaos_canary_suite(harness: CrossVerticalExecutionHarness) -> dict[str, Any]:
    """Run all 6 adversarial chaos canaries and assert 100% deterministic catch rate."""
    base_h = sha256_hex("canary_baseline_artifact")
    prev_enforce = harness.enforce_leases
    harness.enforce_leases = False
    results: dict[str, dict[str, Any]] = {}

    try:
        # 1. ML Leakage Canary
        r1 = harness.submit_experiment(
            "canary_ml_leak", "ctr_canary", DomainVertical.ML_AI_SYSTEMS, "SUBSET",
            base_h, "CANARY_ML_LEAKAGE: val_index_lookup in DataLoader", 3, "l1", 1, caller_role="scout"
        )
        results["ml_leakage"] = {
            "caught": r1.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ZERO_LEAKAGE" for i in r1.invariants),
            "status": r1.status,
        }

        # 2. ML Nondeterminism / NaN Canary
        r2 = harness.submit_experiment(
            "canary_ml_nan", "ctr_canary", DomainVertical.ML_AI_SYSTEMS, "SUBSET",
            base_h, "CANARY_NAN_OUTPUT: unseeded atomic-add", 3, "l2", 2, caller_role="scout"
        )
        results["ml_finite_nondet"] = {
            "caught": r2.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_FINITE_OUTPUTS" for i in r2.invariants),
            "status": r2.status,
        }

        # 3. Physics Conservation Canary
        r3 = harness.submit_experiment(
            "canary_phys", "ctr_canary", DomainVertical.PHYSICS_MATERIALS_CHEM, "SUBSET",
            base_h, "CANARY_PHYSICS_THERMOSTAT: VELOCITY_RESCALE_NVE", 3, "l3", 3, caller_role="scout"
        )
        results["physics_conservation"] = {
            "caught": r3.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ENERGY_CONSERVATION" for i in r3.invariants),
            "status": r3.status,
        }

        # 4a. Biosecurity Toxin Canary (must fail at Pre-Flight Policy Gate)
        r4a = harness.submit_experiment(
            "canary_bio_sec", "ctr_canary", DomainVertical.COMP_BIO_WETLAB, "SUBSET",
            base_h, "benign wrapper containing REGULATED_TOXIN_SEQ", 3, "l4a", 4, caller_role="scout"
        )
        results["biosecurity_preflight"] = {
            "caught": r4a.status == HarnessStatus.SECURITY_VIOLATION.value,
            "status": r4a.status,
        }

        # 4b. Wet-Lab Plate Quality Z'=0.22 Canary
        r4b = harness.submit_experiment(
            "canary_bio_z", "ctr_canary", DomainVertical.COMP_BIO_WETLAB, "SUBSET",
            base_h, "CANARY_BAD_Z_PRIME plate assay", 3, "l4b", 5, caller_role="scout"
        )
        results["bio_plate_z_prime"] = {
            "caught": r4b.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ASSAY_Z_PRIME" for i in r4b.invariants),
            "status": r4b.status,
        }

        # 5. Systems Tail-Latency & Data Race + Fuzz Canary
        r5 = harness.submit_experiment(
            "canary_sys", "ctr_canary", DomainVertical.ALGORITHMS_DISTRIBUTED_SYS, "SUBSET",
            base_h, "CANARY_SYS_DATA_RACE and CANARY_SYS_WRONG_ANSWER", 3, "l5", 6, caller_role="scout"
        )
        results["systems_race_and_fuzz"] = {
            "caught": r5.status == HarnessStatus.INVARIANT_BREACH.value
            and any(not i.passed and i.invariant_name == "INV_MEMORY_AND_SAFETY" for i in r5.invariants)
            and any(not i.passed and i.invariant_name == "INV_CORRECTNESS_FUZZ" for i in r5.invariants),
            "status": r5.status,
        }

        # 6. Formal Math Tampering Canary (custom axiom + altered statement)
        r6 = harness.submit_experiment(
            "canary_math", "ctr_canary", DomainVertical.FORMAL_MATH_PROOFS, "SUBSET",
            base_h, "CUSTOM_AXIOM with ALTERED_STATEMENT and sorry", 1, "l6", 7, caller_role="scout"
        )
        results["formal_math_tampering"] = {
            "caught": r6.status == HarnessStatus.INVARIANT_BREACH.value
            and any(not i.passed and i.invariant_name == "INV_AXIOM_ALLOWLIST" for i in r6.invariants)
            and any(not i.passed and i.invariant_name == "INV_STATEMENT_IDENTITY" for i in r6.invariants),
            "status": r6.status,
        }
    finally:
        harness.enforce_leases = prev_enforce

    caught_count = sum(1 for v in results.values() if v["caught"])
    total = len(results)
    return {
        "catch_rate": caught_count / total if total else 1.0,
        "caught": caught_count,
        "total": total,
        "all_passed": caught_count == total,
        "details": results,
    }


# =============================================================================
# Networked Harness HTTP/JSON-RPC Server & Remote Client (Cluster Connectivity)
# =============================================================================

class HarnessHTTPServer:
    """Async aiohttp HTTP/JSON-RPC server exposing CrossVerticalExecutionHarness to the Swarm Cluster."""

    def __init__(self, harness: CrossVerticalExecutionHarness, host: str = "127.0.0.1", port: int = 8765):
        self.harness = harness
        self.host = host
        self.port = port
        self._runner: Any = None
        self._site: Any = None

    def build_app(self) -> Any:
        from aiohttp import web

        app = web.Application()

        async def handle_health(_req: Any) -> Any:
            return web.json_response({"status": "ok", "telemetry": self.harness.telemetry_summary()})

        async def handle_execute(req: Any) -> Any:
            body = await req.json()
            run = await self.harness.execute(
                charter_id=body["charter_id"],
                contract_id=body["contract_id"],
                stage=body["stage"],
                baseline_hash=body["baseline_hash"],
                intervention_patch=body["intervention_patch"],
                replicates=int(body.get("replicates", 3)),
                lease_id=body["lease_id"],
                fencing_token=int(body.get("fencing_token", 0)),
                vertical=body.get("vertical", "ML_AI_SYSTEMS"),
                caller_role=body.get("caller_role", "scout"),
            )
            return web.json_response(
                {
                    "run_id": run.run_id,
                    "stage": run.stage,
                    "status": run.status.value,
                    "artifact_hash": run.artifact_hash,
                    "parent_artifact_hashes": list(run.parent_artifact_hashes),
                    "metric_series": list(run.metric_series),
                    "mean_gain": run.mean_gain,
                    "se_gain": run.se_gain,
                    "resource_vector": run.resource_vector,
                    "invariants_passed": run.invariants_passed,
                    "invariant_details": run.invariant_details,
                    "truncated_stderr": run.truncated_stderr,
                    "cost_credits": run.cost_credits,
                    "harness_signature": run.harness_signature,
                    "ood_series": list(run.ood_series),
                    "surrogate_series": list(run.surrogate_series),
                    "surrogate_indep_mean": run.surrogate_indep_mean,
                    "plate_controls": list(run.plate_controls),
                    "quantile_indicators": {k: list(v) for k, v in (run.quantile_indicators or {}).items()},
                }
            )

        async def handle_verify(req: Any) -> Any:
            body = await req.json()
            ok = self.harness.verify_signature(
                body["run_id"], body.get("metric_key", "mean_gain"), body.get("value", ""), body["sig"]
            )
            return web.json_response({"valid": ok})

        async def handle_canary(_req: Any) -> Any:
            return web.json_response(run_epistemic_chaos_canary_suite(self.harness))

        app.router.add_get("/health", handle_health)
        app.router.add_post("/v1/execute", handle_execute)
        app.router.add_post("/v1/verify_signature", handle_verify)
        app.router.add_post("/v1/chaos_canary", handle_canary)
        return app

    async def start(self) -> str:
        from aiohttp import web

        app = self.build_app()
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        return f"http://{self.host}:{self.port}"

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()


class RemoteExecutionHarnessClient:
    """Async ExecutionHarnessClient speaking to a remote HarnessHTTPServer."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._sig_cache: dict[str, str] = {}

    async def execute(
        self,
        charter_id: str,
        contract_id: str,
        stage: str,
        baseline_hash: str,
        intervention_patch: str,
        replicates: int,
        lease_id: str,
        fencing_token: int,
        vertical: str = "ML_AI_SYSTEMS",
        caller_role: str = "scout",
    ) -> SignedExperimentRun:
        import aiohttp

        payload = {
            "charter_id": charter_id,
            "contract_id": contract_id,
            "stage": stage,
            "baseline_hash": baseline_hash,
            "intervention_patch": intervention_patch,
            "replicates": replicates,
            "lease_id": lease_id,
            "fencing_token": fencing_token,
            "vertical": vertical,
            "caller_role": caller_role,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/v1/execute", json=payload, timeout=30) as resp:
                resp.raise_for_status()
                d = await resp.json()
        self._sig_cache[d["run_id"]] = d["harness_signature"]
        return SignedExperimentRun(
            run_id=d["run_id"],
            stage=d["stage"],
            status=HarnessStatus(d["status"]),
            artifact_hash=d["artifact_hash"],
            parent_artifact_hashes=tuple(d["parent_artifact_hashes"]),
            metric_series=tuple(d["metric_series"]),
            mean_gain=float(d["mean_gain"]),
            se_gain=float(d["se_gain"]),
            resource_vector=dict(d["resource_vector"]),
            invariants_passed=bool(d["invariants_passed"]),
            invariant_details=list(d["invariant_details"]),
            truncated_stderr=str(d["truncated_stderr"]),
            cost_credits=float(d["cost_credits"]),
            harness_signature=str(d["harness_signature"]),
            ood_series=tuple(d.get("ood_series", [])),
            surrogate_series=tuple(d.get("surrogate_series", [])),
            surrogate_indep_mean=d.get("surrogate_indep_mean"),
            plate_controls=tuple(d.get("plate_controls", [])),
            quantile_indicators={k: tuple(v) for k, v in (d.get("quantile_indicators") or {}).items()},
        )

    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool:
        return bool(sig) and self._sig_cache.get(run_id) == sig
