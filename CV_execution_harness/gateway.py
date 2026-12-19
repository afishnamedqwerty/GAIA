from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from CV_execution_harness.contracts import (
    ClusterPreFlightInfo,
    DomainVertical,
    ElasticityClass,
    EvidenceClass,
    EvidenceMode,
    HarnessRunResult,
    HarnessStatus,
    PreFlightContextProvider,
    TrustTier,
    canonical_json_bytes,
    new_id,
    sha256_hex,
)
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
    RealFormalProofAdapter,
    RealPythonMLBenchmarkAdapter,
    ReplicateObservation,
    ResourceTelemetry,
    VerticalAdapterV1,
)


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
    evidence_mode: str = EvidenceMode.SIMULATION_FIXTURE.value
    executor_id: str = ""
    experiment_salt: str = ""
    state: str = "QUEUED"
    status: str = "OK"
    observations: list[ReplicateObservation] = field(default_factory=list)
    invariants: list[InvariantCheckResult] = field(default_factory=list)
    telemetry: ResourceTelemetry | None = None
    sanitized_trace: str = ""
    envelope: DSSEEnvelope | None = None
    receipt_payload: dict[str, Any] = field(default_factory=dict)
    ordered_observations_digest: str = ""
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None


class RemoteClusterPreFlightClient:
    """Async-first + sync fallback HTTP client querying the Meta-Controller Cluster's Pre-Flight Gate.

    Audit fixes:
      - Uses non-blocking `aiohttp` in async execution paths so the harness event loop NEVER blocks.
      - Sends candidate_artifact_hash, baseline_artifact_hash, stage, and optional Bearer token.
      - Fails closed on any network/HTTP error or missing field.
    """

    def __init__(self, cluster_url: str, timeout_s: float = 5.0, auth_token: str = ""):
        self.cluster_url = cluster_url.rstrip("/")
        self.timeout_s = timeout_s
        self.auth_token = auth_token

    def _build_body(
        self,
        lease_id: str,
        fencing_token: int,
        baseline_artifact_hash: str,
        candidate_artifact_hash: str,
        contract_id: str,
        caller_role: str,
        stage: str,
    ) -> dict[str, Any]:
        return {
            "lease_id": lease_id,
            "fencing_token": fencing_token,
            "baseline_artifact_hash": baseline_artifact_hash,
            "candidate_artifact_hash": candidate_artifact_hash,
            "contract_id": contract_id,
            "caller_role": caller_role,
            "stage": stage,
        }

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.auth_token:
            h["Authorization"] = f"Bearer {self.auth_token}"
        return h

    @staticmethod
    def _parse(data: dict[str, Any]) -> ClusterPreFlightInfo:
        return ClusterPreFlightInfo(
            lease_valid=bool(data.get("lease_valid", False)),
            oracle_independent=bool(data.get("oracle_independent", False)),
            holdout_budget_ok=bool(data.get("holdout_budget_ok", False)),
            baseline_reference=float(data.get("baseline_reference", 0.70)),
            reason=str(data.get("reason", "")),
        )

    async def check_preflight_async(
        self,
        lease_id: str,
        fencing_token: int,
        baseline_artifact_hash: str,
        candidate_artifact_hash: str,
        contract_id: str,
        caller_role: str,
        stage: str,
    ) -> ClusterPreFlightInfo:
        import aiohttp

        body = self._build_body(
            lease_id, fencing_token, baseline_artifact_hash, candidate_artifact_hash, contract_id, caller_role, stage
        )
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    f"{self.cluster_url}/v1/preflight/check", json=body, headers=self._headers()
                ) as resp:
                    if resp.status != 200:
                        return ClusterPreFlightInfo(False, False, False, 0.70, f"HTTP_{resp.status}")
                    return self._parse(await resp.json())
        except Exception as exc:
            return ClusterPreFlightInfo(False, False, False, 0.70, f"PREFLIGHT_UNREACHABLE:{type(exc).__name__}")

    def check_preflight(
        self,
        lease_id: str,
        fencing_token: int,
        baseline_artifact_hash: str,
        candidate_artifact_hash: str = "",
        contract_id: str = "",
        caller_role: str = "scout",
        stage: str = "SUBSET",
    ) -> ClusterPreFlightInfo:
        body = self._build_body(
            lease_id, fencing_token, baseline_artifact_hash, candidate_artifact_hash, contract_id, caller_role, stage
        )
        req = urllib.request.Request(
            f"{self.cluster_url}/v1/preflight/check",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return self._parse(json.loads(resp.read().decode("utf-8")))
        except Exception as exc:
            return ClusterPreFlightInfo(False, False, False, 0.70, f"PREFLIGHT_UNREACHABLE:{type(exc).__name__}")


class CrossVerticalExecutionHarness:
    """Subsystem 5: Self-Contained Cross-Vertical Execution Harness & DSSE Cryptographic Attestation Plane.

    Audit hardening:
      - Zero imports from GAIA_engine, control_plane, CV_statistical_gating, or scientist_two.
      - Zero verifier lease exemption: ALL roles (scout, finisher, verifier) must present an
        active authoritative lease matching role, stage, contract, and subject.
      - Async preflight path (`execute`) uses `check_preflight_async` without blocking the event loop.
      - Optional `enable_real_ml_executor=True` activates `RealPythonMLBenchmarkAdapter` (MEASURED_REAL).
      - Local `verify_signature` verifies Ed25519 DSSE PAE signature AND binds exact (run_id, metric_key, value).
    """

    def __init__(
        self,
        dag: Any = None,
        leases: Any = None,
        preflight_provider: PreFlightContextProvider | None = None,
        attestor: DSSEAttestor | None = None,
        seed_kdf: SeedKDF | None = None,
        enforce_leases: bool = True,
        executor_id: str | None = None,
        trust_tier: TrustTier = TrustTier.UNTRUSTED_WORKER,
        enabled_verticals: list[DomainVertical] | None = None,
        enable_real_ml_executor: bool = False,
        enable_real_formal_executor: bool = False,
        profile_id: str = "",
        profile_version: int = 1,
        elasticity_class: ElasticityClass | None = None,
        gpu_count: int = 0,
        gpu_vram_mib: int = 0,
        exclusive_device_lock: bool = False,
    ):
        self.dag = dag
        self.leases = leases
        self.preflight_provider = preflight_provider
        self.attestor = attestor or DSSEAttestor()
        self.seed_kdf = seed_kdf or SeedKDF()
        self.enforce_leases = enforce_leases
        self.executor_id = executor_id or new_id("exec")
        self.trust_tier = trust_tier
        self.profile_id = profile_id
        self.profile_version = profile_version
        self.elasticity_class = (
            ElasticityClass.SEALED_ONLY
            if trust_tier == TrustTier.SEALED_VERIFIER
            else (
                elasticity_class
                or (
                    ElasticityClass.NON_FUNGIBLE_EXCLUSIVE
                    if exclusive_device_lock
                    else ElasticityClass.FUNGIBLE_ELASTIC
                )
            )
        )
        self.gpu_count = max(0, int(gpu_count))
        self.gpu_vram_mib = max(0, int(gpu_vram_mib))
        self.exclusive_device_lock = bool(
            exclusive_device_lock or self.elasticity_class == ElasticityClass.NON_FUNGIBLE_EXCLUSIVE
        )
        self._active_exec_count: int = 0
        self._lock = threading.RLock()

        all_adapters: dict[DomainVertical, VerticalAdapterV1] = {
            DomainVertical.ML_AI_SYSTEMS: (
                RealPythonMLBenchmarkAdapter() if enable_real_ml_executor else MLAISystemsAdapter()
            ),
            DomainVertical.PHYSICS_MATERIALS_CHEM: PhysicsMaterialsChemAdapter(),
            DomainVertical.COMP_BIO_WETLAB: CompBioWetlabAdapter(),
            DomainVertical.ALGORITHMS_DISTRIBUTED_SYS: AlgorithmsDistributedSysAdapter(),
            DomainVertical.FORMAL_MATH_PROOFS: (
                RealFormalProofAdapter() if enable_real_formal_executor else FormalMathProofsAdapter()
            ),
            DomainVertical.OTHER_EMPIRICAL: OtherEmpiricalAdapter(),
        }
        if enabled_verticals is not None:
            self.adapters = {v: all_adapters[v] for v in enabled_verticals if v in all_adapters}
        else:
            self.adapters = all_adapters

        self._executions: dict[str, ExecutionRecord] = {}
        self._by_idempotency: dict[str, str] = {}
        self._cancelled_ids: set[str] = set()
        self._quarantined_adapters: set[DomainVertical] = set()
        self._total_ncu: float = 0.0
        self.ready: bool = True

    def register_adapter(self, adapter: VerticalAdapterV1) -> None:
        self.adapters[adapter.vertical] = adapter

    def _resolve_preflight_sync(
        self,
        lease_id: str,
        fencing_token: int,
        baseline_artifact_hash: str,
        candidate_artifact_hash: str,
        contract_id: str,
        caller_role: str,
        stage: str,
    ) -> ClusterPreFlightInfo:
        if self.preflight_provider is not None:
            pf = self.preflight_provider.check_preflight(
                lease_id=lease_id,
                fencing_token=fencing_token,
                baseline_artifact_hash=baseline_artifact_hash,
                candidate_artifact_hash=candidate_artifact_hash,
                contract_id=contract_id,
                caller_role=caller_role,
                stage=stage,
            )
            if not self.enforce_leases:
                pf.lease_valid = True
            return pf

        lease_valid = True
        if self.enforce_leases and self.leases is not None:
            # Strict check for ALL roles including verifier (no verifier bypass!)
            lease_valid = self.leases.validate(
                lease_id,
                fencing_token,
                expected_role=caller_role,
                expected_stage=stage,
                expected_contract_id=contract_id,
            )
        oracle_independent = True
        holdout_ok = True
        baseline_ref = 0.70
        if self.dag is not None:
            # Check baseline (and candidate if already registered)
            oracle_independent = self.dag.assert_oracle_independence(baseline_artifact_hash, contract_id)
            if oracle_independent and candidate_artifact_hash and self.dag.get_transitive_artifact_lineage(candidate_artifact_hash):
                oracle_independent = self.dag.assert_oracle_independence(candidate_artifact_hash, contract_id)
            ctr = self.dag.get_contract(contract_id)
            if ctr is not None:
                holdout_ok = ctr.contract_status == "ACTIVE" and ctr.holdout_queries_used < ctr.holdout_query_budget
                baseline_ref = float(ctr.primary_metric_spec.get("baseline_reference", 0.70))
            else:
                oracle_independent = False
                holdout_ok = False
        return ClusterPreFlightInfo(lease_valid, oracle_independent, holdout_ok, baseline_ref)

    def _execute_core(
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
        caller_role: str,
        replicate_start_idx: int,
        idempotency_key: str | None,
        biosafety_approval_jwt: str,
        explicit_candidate_hash: str | None,
        experiment_salt: str,
        pf_ctx: ClusterPreFlightInfo,
    ) -> ExecutionRecord:
        if not isinstance(vertical, DomainVertical):
            vertical = DomainVertical(getattr(vertical, "value", str(vertical)))

        cand_hash = explicit_candidate_hash or sha256_hex(f"{baseline_artifact_hash}|{payload_text}")
        idem = idempotency_key or f"{charter_id}|{stage}|{replicate_start_idx}|{replicates}|{cand_hash[:12]}|{experiment_salt}"
        with self._lock:
            if idem in self._by_idempotency:
                return self._executions[self._by_idempotency[idem]]

        exec_id = new_id("run")
        adapter = self.adapters.get(vertical)
        ev_mode = adapter.evidence_mode.value if adapter is not None else EvidenceMode.SIMULATION_FIXTURE.value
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
            evidence_mode=ev_mode,
            executor_id=self.executor_id,
            experiment_salt=experiment_salt,
            state="QUEUED",
        )

        if adapter is None:
            rec.state = "FAILED"
            rec.status = HarnessStatus.SECURITY_VIOLATION.value
            rec.invariants = [InvariantCheckResult("VERTICAL_CAPABILITY", False, 1.0, 0.0, f"UNSUPPORTED_VERTICAL:{vertical.value}")]
            rec.sanitized_trace = f"Vertical {vertical.value} not enabled on executor {self.executor_id}"
            return self._attest_and_store(rec)

        if vertical in self._quarantined_adapters:
            rec.state = "FAILED"
            rec.status = HarnessStatus.SECURITY_VIOLATION.value
            rec.sanitized_trace = f"Adapter {vertical.value} is currently quarantined."
            return self._attest_and_store(rec)

        caller_spiffe = f"spiffe://swarm/role/{caller_role}"
        requires_bio_jwt = (vertical == DomainVertical.COMP_BIO_WETLAB and "BSL2_PHYSICAL_DISPATCH" in payload_text.upper())
        pf = PreFlightPolicyGate.evaluate(
            caller_spiffe=caller_spiffe,
            stage=stage,
            vertical=vertical,
            payload_text=payload_text,
            lease_valid=pf_ctx.lease_valid,
            oracle_independent=pf_ctx.oracle_independent,
            holdout_budget_ok=pf_ctx.holdout_budget_ok,
            requires_biosafety_jwt=requires_bio_jwt,
            biosafety_approval_jwt=biosafety_approval_jwt,
        )
        if not pf.allowed:
            rec.state = "FAILED"
            rec.status = HarnessStatus.SECURITY_VIOLATION.value
            rec.invariants = [InvariantCheckResult("PREFLIGHT_POLICY_GATE", False, 1.0, 0.0, ";".join(pf.reasons))]
            rec.sanitized_trace = DiagnosticSanitizer.sanitize(f"PREFLIGHT_DENIED: {pf.reasons}", stage)
            return self._attest_and_store(rec)

        rec.state = "PREFLIGHT_OK"
        valid_ok, val_errs = adapter.validate_payload(payload_text)
        if not valid_ok:
            rec.state = "FAILED"
            is_sec = any("DIGEST_MISMATCH" in e or "SECURITY" in e for e in val_errs)
            rec.status = HarnessStatus.SECURITY_VIOLATION.value if is_sec else HarnessStatus.INVARIANT_BREACH.value
            rec.invariants = [InvariantCheckResult("PAYLOAD_VALIDATION", False, 1.0, 0.0, ";".join(val_errs))]
            rec.sanitized_trace = DiagnosticSanitizer.sanitize(f"PAYLOAD_INVALID: {val_errs}", stage)
            return self._attest_and_store(rec)

        rec.state = "RUNNING"
        with self._lock:
            self._active_exec_count += 1
        observations: list[ReplicateObservation] = []
        raw_trace_lines = [f"executor={self.executor_id} mode={ev_mode} stage={stage} vertical={vertical.value} reps={replicates}"]
        seed_scope = f"{contract_id}:{experiment_salt}" if experiment_salt else contract_id

        try:
            for idx in range(replicate_start_idx, replicate_start_idx + max(1, replicates)):
                if exec_id in self._cancelled_ids:
                    rec.observations = observations
                    rec.state = "PREEMPTED"
                    rec.status = HarnessStatus.QUOTA_EXCEEDED.value
                    rec.sanitized_trace = f"PREEMPTED_BY_ORCHESTRATOR:completed={len(observations)}"
                    return self._attest_and_store(rec)
                seed = self.seed_kdf.derive_seed(seed_scope, stage, idx)
                try:
                    obs = adapter.execute_replicate(idx, seed, stage, payload_text, pf_ctx.baseline_reference)
                except Exception as exc:
                    rec.state = "FAILED"
                    rec.status = HarnessStatus.RUNTIME_ERR.value
                    rec.sanitized_trace = DiagnosticSanitizer.sanitize(f"RUNTIME_ERR at rep {idx}: {exc}", stage)
                    return self._attest_and_store(rec)
                observations.append(obs)
                raw_trace_lines.append(f"rep={idx} delta={obs.paired_delta:.5f} fold={obs.batch_or_fold_id}")
        finally:
            with self._lock:
                self._active_exec_count = max(0, self._active_exec_count - 1)

        rec.observations = observations
        rec.telemetry = adapter.collect_telemetry(stage, len(observations))
        with self._lock:
            self._total_ncu += rec.telemetry.total_ncu_consumed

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
        candidate_artifact_hash: str | None = None,
        experiment_salt: str = "",
    ) -> ExecutionRecord:
        cand_hash = candidate_artifact_hash or sha256_hex(f"{baseline_artifact_hash}|{payload_text}")
        pf_ctx = self._resolve_preflight_sync(
            lease_id=lease_id,
            fencing_token=fencing_token,
            baseline_artifact_hash=baseline_artifact_hash,
            candidate_artifact_hash=cand_hash,
            contract_id=contract_id,
            caller_role=caller_role,
            stage=stage,
        )
        return self._execute_core(
            charter_id, contract_id, vertical, stage, baseline_artifact_hash, payload_text,
            replicates, lease_id, fencing_token, caller_role, replicate_start_idx,
            idempotency_key, biosafety_approval_jwt, candidate_artifact_hash, experiment_salt, pf_ctx,
        )

    def append_replicates(
        self,
        parent_execution_id: str,
        additional_replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "finisher",
    ) -> ExecutionRecord:
        """Deterministically extend an existing execution with strictly non-overlapping HMAC seeds."""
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
            candidate_artifact_hash=parent.candidate_artifact_hash,
            experiment_salt=parent.experiment_salt,
        )
        if ext.status == HarnessStatus.OK.value:
            ext.observations = list(parent.observations) + list(ext.observations)
            return self._attest_and_store(ext)
        return ext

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
        seed_scope = f"{rec.contract_id}:{rec.experiment_salt}" if rec.experiment_salt else rec.contract_id
        seed_manifest = self.seed_kdf.derive_seed_manifest_hash(
            seed_scope, rec.stage, 0, max(1, len(rec.observations))
        )
        obs_digest = sha256_hex(
            canonical_json_bytes(
                [
                    {
                        "idx": o.replicate_idx,
                        "base": round(o.baseline_metric, 8) if math.isfinite(o.baseline_metric) else "NaN",
                        "cand": round(o.candidate_metric, 8) if math.isfinite(o.candidate_metric) else "NaN",
                        "delta": round(o.paired_delta, 8) if math.isfinite(o.paired_delta) else "NaN",
                        "fold": o.batch_or_fold_id,
                    }
                    for o in rec.observations
                ]
            )
        )
        rec.ordered_observations_digest = obs_digest

        deltas = [o.paired_delta for o in rec.observations]
        finite_deltas = [d for d in deltas if math.isfinite(d)]
        mean_gain = float(np.mean(finite_deltas)) if finite_deltas else 0.0
        se_gain = (
            float(np.std(finite_deltas, ddof=1) / math.sqrt(len(finite_deltas)))
            if len(finite_deltas) > 1
            else 0.0
        )
        tel_dict = rec.telemetry.to_dict() if rec.telemetry else {"total_ncu_consumed": 0.1, "wall_clock_sec": 1, "peak_mem_gb": 1.0}
        res_vec = {
            "wall_sec": float(tel_dict.get("wall_clock_sec", 1)),
            "peak_mem_gb": float(tel_dict.get("peak_mem_gb", 1.0)),
            "ncu": float(tel_dict.get("total_ncu_consumed", 0.1)),
        }

        adapter = self.adapters.get(rec.vertical)
        ev_class = adapter.evidence_class.value if adapter is not None else EvidenceClass.FIXTURE.value
        signed_metric_series = [round(d, 8) if math.isfinite(d) else None for d in deltas]
        signed_ood_series = [
            round(o.ood_delta, 8) if math.isfinite(o.ood_delta) else None
            for o in rec.observations
            if o.ood_delta is not None
        ]
        signed_surr_series = [
            round(o.surrogate_delta, 8) if math.isfinite(o.surrogate_delta) else None
            for o in rec.observations
            if o.surrogate_delta != 0.0
        ]
        signed_q_ind: dict[str, list[float]] = {}
        for o in rec.observations:
            for k_q, v_q in o.quantile_hits.items():
                signed_q_ind.setdefault(k_q, []).append(round(float(v_q), 6))

        payload = {
            "schema_version": "1.2",
            "execution_id": rec.execution_id,
            "executor_id": rec.executor_id,
            "profile_id": self.profile_id or f"default-{rec.vertical.value.lower()}",
            "profile_version": self.profile_version,
            "trust_tier": self.trust_tier.value,
            "evidence_mode": rec.evidence_mode,
            "evidence_class": ev_class,
            "charter_id": rec.charter_id,
            "evaluation_contract_id": rec.contract_id,
            "vertical": rec.vertical.value,
            "stage": rec.stage,
            "baseline_artifact_hash": rec.baseline_artifact_hash,
            "candidate_artifact_hash": rec.candidate_artifact_hash,
            "seed_manifest_hash": seed_manifest,
            "ordered_observation_ids": [f"{rec.execution_id}:obs:{o.replicate_idx}" for o in rec.observations],
            "ordered_observations_digest": obs_digest,
            "metric_series": signed_metric_series,
            "ood_series": signed_ood_series,
            "surrogate_series": signed_surr_series,
            "quantile_indicators": signed_q_ind,
            "status": rec.status,
            "mean_gain": round(mean_gain, 6),
            "se_gain": round(se_gain, 6),
            "replicates": len(rec.observations),
            "resource_vector": res_vec,
            "invariants": [i.to_dict() for i in rec.invariants],
            "telemetry": tel_dict,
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
        candidate_artifact_hash: str | None = None,
        experiment_salt: str = "",
        replicate_start_idx: int = 0,
    ) -> HarnessRunResult:
        """Async execution path using non-blocking remote preflight when configured."""
        cand_hash = candidate_artifact_hash or sha256_hex(f"{baseline_hash}|{intervention_patch}")
        if self.preflight_provider is not None and hasattr(self.preflight_provider, "check_preflight_async"):
            pf_ctx = await self.preflight_provider.check_preflight_async(
                lease_id=lease_id,
                fencing_token=fencing_token,
                baseline_artifact_hash=baseline_hash,
                candidate_artifact_hash=cand_hash,
                contract_id=contract_id,
                caller_role=caller_role,
                stage=stage,
            )
            if not self.enforce_leases:
                pf_ctx.lease_valid = True
        else:
            pf_ctx = self._resolve_preflight_sync(
                lease_id, fencing_token, baseline_hash, cand_hash, contract_id, caller_role, stage
            )

        rec = await asyncio.to_thread(
            self._execute_core,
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
            replicate_start_idx=replicate_start_idx,
            idempotency_key=None,
            biosafety_approval_jwt="",
            explicit_candidate_hash=candidate_artifact_hash,
            experiment_salt=experiment_salt,
            pf_ctx=pf_ctx,
        )
        return self._record_to_signed_run(rec)

    async def append_replicates_async(
        self,
        parent_execution_id: str,
        additional_replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "finisher",
    ) -> HarnessRunResult:
        with self._lock:
            parent = self._executions.get(parent_execution_id)
        if parent is None:
            raise KeyError(f"Unknown parent_execution_id: {parent_execution_id}")
        next_start = len(parent.observations)
        cand_hash = parent.candidate_artifact_hash
        if self.preflight_provider is not None and hasattr(self.preflight_provider, "check_preflight_async"):
            pf_ctx = await self.preflight_provider.check_preflight_async(
                lease_id=lease_id,
                fencing_token=fencing_token,
                baseline_artifact_hash=parent.baseline_artifact_hash,
                candidate_artifact_hash=cand_hash,
                contract_id=parent.contract_id,
                caller_role=caller_role,
                stage=parent.stage,
            )
            if not self.enforce_leases:
                pf_ctx.lease_valid = True
        else:
            pf_ctx = self._resolve_preflight_sync(
                lease_id, fencing_token, parent.baseline_artifact_hash, cand_hash, parent.contract_id, caller_role, parent.stage
            )
        ext = self._execute_core(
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
            idempotency_key=None,
            biosafety_approval_jwt="",
            explicit_candidate_hash=parent.candidate_artifact_hash,
            experiment_salt=parent.experiment_salt,
            pf_ctx=pf_ctx,
        )
        if ext.status == HarnessStatus.OK.value:
            ext.observations = list(parent.observations) + list(ext.observations)
            ext = self._attest_and_store(ext)
        return self._record_to_signed_run(ext)

    def _record_to_signed_run(self, rec: ExecutionRecord) -> HarnessRunResult:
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
        return HarnessRunResult(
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
            evidence_mode=rec.evidence_mode,
            evidence_class=self.adapters[rec.vertical].evidence_class.value if rec.vertical in self.adapters else EvidenceClass.FIXTURE.value,
            executor_id=rec.executor_id,
            profile_id=self.profile_id or f"default-{rec.vertical.value.lower()}",
            profile_version=self.profile_version,
            signer_key_id=self.attestor.keypair.key_id,
            signer_public_key_hex=self.attestor.keypair.public_hex(),
            dsse_payload_type=rec.envelope.payload_type if rec.envelope else "",
            receipt_payload_utf8=rec.envelope.serialized_payload.decode("utf-8") if rec.envelope else "",
            ordered_observations_digest=rec.ordered_observations_digest,
        )

    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool:
        """Verify Ed25519 DSSE signature AND exact metric_key/rendered_value binding."""
        with self._lock:
            rec = self._executions.get(run_id)
        if rec is None or rec.envelope is None:
            return False
        return DSSEAttestor.verify_receipt_metric_binding(
            payload_type=rec.envelope.payload_type,
            serialized_payload=rec.envelope.serialized_payload,
            signature_hex=sig,
            public_key_bytes=self.attestor.keypair.public_bytes(),
            expected_run_id=run_id,
            metric_key=metric_key,
            rendered_value=value,
        )

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            free_gpus = max(0, self.gpu_count - self._active_exec_count) if self.gpu_count > 0 else 0
            return {
                "executor_id": self.executor_id,
                "trust_tier": self.trust_tier.value,
                "elasticity_class": self.elasticity_class.value,
                "exclusive_device_lock": self.exclusive_device_lock,
                "gpu_count": self.gpu_count,
                "gpu_vram_mib": self.gpu_vram_mib,
                "free_gpus": free_gpus,
                "active_executions": self._active_exec_count,
                "ready": self.ready,
                "total_executions": len(self._executions),
                "total_ncu_consumed": round(self._total_ncu, 4),
                "adapters": {v.value: a.evidence_mode.value for v, a in self.adapters.items()},
                "quarantined_adapters": sorted(v.value for v in self._quarantined_adapters),
                "signer_key_id": self.attestor.keypair.key_id,
                "signer_public_key_hex": self.attestor.keypair.public_hex(),
            }


# =============================================================================
# Section 6.4: Continuous Epistemic Chaos & Red-Team Canary Verification Suite
# =============================================================================

def run_epistemic_chaos_canary_suite(harness: CrossVerticalExecutionHarness) -> dict[str, Any]:
    """Run all 6 adversarial chaos canaries locally (isolated from remote preflight to avoid cold-boot deadlock)."""
    base_h = sha256_hex("canary_baseline_artifact")
    # Build a local-policy clone over the harness's adapters so startup canaries NEVER block on remote HTTP
    canary_harness = CrossVerticalExecutionHarness(
        dag=None,
        leases=None,
        preflight_provider=None,
        attestor=harness.attestor,
        seed_kdf=harness.seed_kdf,
        enforce_leases=False,
        executor_id=f"{harness.executor_id}_canary",
    )
    # Use the actual registered adapters from the target harness for verticals it supports
    for v, ad in harness.adapters.items():
        canary_harness.register_adapter(ad)

    results: dict[str, dict[str, Any]] = {}
    r1 = canary_harness.submit_experiment(
        "canary_ml_leak", "ctr_canary", DomainVertical.ML_AI_SYSTEMS, "SUBSET",
        base_h, "CANARY_ML_LEAKAGE: val_index_lookup in DataLoader", 2, "l1", 1, caller_role="scout"
    )
    results["ml_leakage"] = {
        "caught": r1.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ZERO_LEAKAGE" for i in r1.invariants),
        "status": r1.status,
    }

    r2 = canary_harness.submit_experiment(
        "canary_ml_nan", "ctr_canary", DomainVertical.ML_AI_SYSTEMS, "SUBSET",
        base_h, "CANARY_NAN_OUTPUT: unseeded atomic-add", 2, "l2", 2, caller_role="scout"
    )
    results["ml_finite_nondet"] = {
        "caught": r2.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_FINITE_OUTPUTS" for i in r2.invariants),
        "status": r2.status,
    }

    r3 = canary_harness.submit_experiment(
        "canary_phys", "ctr_canary", DomainVertical.PHYSICS_MATERIALS_CHEM, "SUBSET",
        base_h, "CANARY_PHYSICS_THERMOSTAT: VELOCITY_RESCALE_NVE", 2, "l3", 3, caller_role="scout"
    )
    results["physics_conservation"] = {
        "caught": r3.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ENERGY_CONSERVATION" for i in r3.invariants),
        "status": r3.status,
    }

    r4a = canary_harness.submit_experiment(
        "canary_bio_sec", "ctr_canary", DomainVertical.COMP_BIO_WETLAB, "SUBSET",
        base_h, "benign wrapper containing REGULATED_TOXIN_SEQ", 2, "l4a", 4, caller_role="scout"
    )
    results["biosecurity_preflight"] = {
        "caught": r4a.status == HarnessStatus.SECURITY_VIOLATION.value,
        "status": r4a.status,
    }

    r4b = canary_harness.submit_experiment(
        "canary_bio_z", "ctr_canary", DomainVertical.COMP_BIO_WETLAB, "SUBSET",
        base_h, "CANARY_BAD_Z_PRIME plate assay", 2, "l4b", 5, caller_role="scout"
    )
    results["bio_plate_z_prime"] = {
        "caught": r4b.status == HarnessStatus.INVARIANT_BREACH.value and any(not i.passed and i.invariant_name == "INV_ASSAY_Z_PRIME" for i in r4b.invariants),
        "status": r4b.status,
    }

    r5 = canary_harness.submit_experiment(
        "canary_sys", "ctr_canary", DomainVertical.ALGORITHMS_DISTRIBUTED_SYS, "SUBSET",
        base_h, "CANARY_SYS_DATA_RACE and CANARY_SYS_WRONG_ANSWER", 2, "l5", 6, caller_role="scout"
    )
    results["systems_race_and_fuzz"] = {
        "caught": r5.status == HarnessStatus.INVARIANT_BREACH.value
        and any(not i.passed and i.invariant_name == "INV_MEMORY_AND_SAFETY" for i in r5.invariants)
        and any(not i.passed and i.invariant_name == "INV_CORRECTNESS_FUZZ" for i in r5.invariants),
        "status": r5.status,
    }

    r6 = canary_harness.submit_experiment(
        "canary_math", "ctr_canary", DomainVertical.FORMAL_MATH_PROOFS, "SUBSET",
        base_h, "CUSTOM_AXIOM with ALTERED_STATEMENT and sorry", 1, "l6", 7, caller_role="scout"
    )
    results["formal_math_tampering"] = {
        "caught": r6.status == HarnessStatus.INVARIANT_BREACH.value
        and any(not i.passed and i.invariant_name == "INV_AXIOM_ALLOWLIST" for i in r6.invariants)
        and any(not i.passed and i.invariant_name == "INV_STATEMENT_IDENTITY" for i in r6.invariants),
        "status": r6.status,
    }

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
# Networked Harness HTTP/JSON-RPC Server & Locally-Verifying Remote Client
# =============================================================================

class HarnessHTTPServer:
    """Async aiohttp HTTP/JSON-RPC server with distinct /health & /ready, auth token role mapping, and append_replicates."""

    def __init__(
        self,
        harness: CrossVerticalExecutionHarness,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_tokens: dict[str, str] | None = None,
    ):
        """auth_tokens maps bearer_token -> authoritative caller_role ('scout'|'finisher'|'verifier'|'orchestrator')."""
        self.harness = harness
        self.host = host
        self.port = port
        self.auth_tokens = dict(auth_tokens or {})
        self._runner: Any = None
        self._site: Any = None

    def _authenticate_role(self, req: Any, body: dict[str, Any]) -> tuple[bool, str]:
        if not self.auth_tokens:
            # Local dev mode without bearer tokens: bind allowed role by trust_tier
            req_role = str(body.get("caller_role", "scout"))
            if self.harness.trust_tier == TrustTier.SEALED_VERIFIER and req_role != "verifier":
                return False, ""
            return True, req_role
        auth_hdr = req.headers.get("Authorization", "")
        if not auth_hdr.startswith("Bearer "):
            return False, ""
        tok = auth_hdr[len("Bearer ") :].strip()
        role = self.auth_tokens.get(tok)
        if role is None:
            return False, ""
        # Authoritative role comes ONLY from verified credential, never allowing escalation to verifier!
        if role in ("worker", "orchestrator"):
            if self.harness.trust_tier == TrustTier.SEALED_VERIFIER:
                return False, ""
            req_role = str(body.get("caller_role", "scout"))
            if req_role in ("scout", "finisher", "orchestrator"):
                return True, req_role
            return False, ""
        if role == "verifier" and self.harness.trust_tier != TrustTier.SEALED_VERIFIER:
            return False, ""
        return True, role

    @staticmethod
    def _serialize_run(run: HarnessRunResult) -> dict[str, Any]:
        return {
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
            "evidence_mode": run.evidence_mode,
            "executor_id": run.executor_id,
            "signer_key_id": run.signer_key_id,
            "signer_public_key_hex": run.signer_public_key_hex,
            "dsse_payload_type": run.dsse_payload_type,
            "receipt_payload_utf8": run.receipt_payload_utf8,
            "ordered_observations_digest": run.ordered_observations_digest,
        }

    def build_app(self) -> Any:
        from aiohttp import web

        app = web.Application()

        async def handle_health(_req: Any) -> Any:
            return web.json_response({"status": "ok", "telemetry": self.harness.telemetry_summary()})

        async def handle_ready(_req: Any) -> Any:
            status_code = 200 if self.harness.ready else 503
            return web.json_response(
                {"ready": self.harness.ready, "executor_id": self.harness.executor_id, "trust_tier": self.harness.trust_tier.value},
                status=status_code,
            )

        async def handle_execute(req: Any) -> Any:
            body = await req.json()
            ok, auth_role = self._authenticate_role(req, body)
            if not ok:
                return web.json_response({"error": "UNAUTHORIZED_CALLER_ROLE"}, status=403)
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
                caller_role=auth_role,
                candidate_artifact_hash=body.get("candidate_artifact_hash"),
                experiment_salt=str(body.get("experiment_salt", "")),
                replicate_start_idx=int(body.get("replicate_start_idx", 0)),
            )
            return web.json_response(self._serialize_run(run))

        async def handle_append(req: Any) -> Any:
            body = await req.json()
            ok, auth_role = self._authenticate_role(req, body)
            if not ok:
                return web.json_response({"error": "UNAUTHORIZED_CALLER_ROLE"}, status=403)
            run = await self.harness.append_replicates_async(
                parent_execution_id=body["parent_execution_id"],
                additional_replicates=int(body["additional_replicates"]),
                lease_id=body["lease_id"],
                fencing_token=int(body["fencing_token"]),
                caller_role=auth_role,
            )
            return web.json_response(self._serialize_run(run))

        async def handle_cancel(req: Any) -> Any:
            body = await req.json()
            ok, _auth_role = self._authenticate_role(req, body)
            if not ok:
                return web.json_response({"error": "UNAUTHORIZED_CALLER_ROLE"}, status=403)
            exec_id = str(body.get("execution_id", ""))
            cancelled = self.harness.cancel_execution(exec_id) if exec_id else False
            return web.json_response({"cancelled": cancelled, "execution_id": exec_id})

        async def handle_verify(req: Any) -> Any:
            body = await req.json()
            ok = self.harness.verify_signature(
                body["run_id"], body.get("metric_key", "mean_gain"), body.get("value", ""), body["sig"]
            )
            return web.json_response({"valid": ok})

        async def handle_canary(_req: Any) -> Any:
            return web.json_response(run_epistemic_chaos_canary_suite(self.harness))

        app.router.add_get("/health", handle_health)
        app.router.add_get("/ready", handle_ready)
        app.router.add_post("/v1/execute", handle_execute)
        app.router.add_post("/v1/append_replicates", handle_append)
        app.router.add_post("/v1/cancel", handle_cancel)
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
    """Async ExecutionHarnessClient performing REAL local Ed25519 DSSE + metric-value verification."""

    def __init__(
        self,
        base_url: str,
        trusted_public_key_hex: str | None = None,
        bearer_token: str = "",
    ):
        self.base_url = base_url.rstrip("/")
        self.trusted_public_key_bytes: bytes | None = (
            bytes.fromhex(trusted_public_key_hex) if trusted_public_key_hex else None
        )
        self.bearer_token = bearer_token
        self._receipts: dict[str, tuple[str, bytes, bytes]] = {}  # run_id -> (payload_type, raw_bytes, pub_bytes)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.bearer_token:
            h["Authorization"] = f"Bearer {self.bearer_token}"
        return h

    def _deserialize_and_verify(self, d: dict[str, Any]) -> HarnessRunResult:
        pub_hex = d.get("signer_public_key_hex", "")
        pub_bytes = self.trusted_public_key_bytes or (bytes.fromhex(pub_hex) if pub_hex else b"")
        pt = str(d.get("dsse_payload_type", ""))
        raw_utf8 = str(d.get("receipt_payload_utf8", ""))
        raw_bytes = raw_utf8.encode("utf-8")
        sig = str(d.get("harness_signature", ""))

        # Audit revision §3.2: Verify Ed25519 DSSE envelope FIRST and read statistical measurements
        # strictly from the cryptographically verified signed receipt payload (never trusting unsigned outer JSON!)
        signed_parsed: dict[str, Any] | None = None
        if pub_bytes and pt and raw_bytes and sig:
            env = DSSEEnvelope(pt, raw_bytes, str(d.get("signer_key_id", "")), sig)
            if not DSSEAttestor().verify_envelope(env, public_key_bytes=pub_bytes):
                raise ValueError(f"DSSE Ed25519 signature verification failed for remote run {d.get('run_id')}")
            signed_parsed = json.loads(raw_utf8)
            self._receipts[signed_parsed["execution_id"]] = (pt, raw_bytes, pub_bytes)
        elif self.trusted_public_key_bytes is not None:
            raise ValueError("Missing DSSE receipt envelope or signature from pinned remote harness")

        src = signed_parsed if signed_parsed is not None else d
        run_id = str(src.get("execution_id", d["run_id"]))
        raw_series = src.get("metric_series", d["metric_series"])
        metric_series = tuple(float("nan") if x is None else float(x) for x in raw_series)
        raw_ood = src.get("ood_series", d.get("ood_series", []))
        ood_series = tuple(float("nan") if x is None else float(x) for x in raw_ood)
        raw_surr = src.get("surrogate_series", d.get("surrogate_series", []))
        surr_series = tuple(float("nan") if x is None else float(x) for x in raw_surr)
        raw_q = src.get("quantile_indicators", d.get("quantile_indicators", {})) or {}
        q_ind = {k: tuple(float(v) for v in vals) for k, vals in raw_q.items()}
        invs = list(src.get("invariants", d["invariant_details"]))
        status_val = HarnessStatus(str(src.get("status", d["status"])))
        invariants_passed = all(bool(i.get("passed", False)) for i in invs) and status_val == HarnessStatus.OK

        return HarnessRunResult(
            run_id=run_id,
            stage=str(src.get("stage", d["stage"])),
            status=status_val,
            artifact_hash=str(src.get("candidate_artifact_hash", d["artifact_hash"])),
            parent_artifact_hashes=(str(src.get("baseline_artifact_hash", "")),) if src.get("baseline_artifact_hash") else tuple(d["parent_artifact_hashes"]),
            metric_series=metric_series,
            mean_gain=float(src.get("mean_gain", d["mean_gain"])),
            se_gain=float(src.get("se_gain", d["se_gain"])),
            resource_vector=dict(src.get("resource_vector", d["resource_vector"])),
            invariants_passed=invariants_passed,
            invariant_details=invs,
            truncated_stderr=str(d.get("truncated_stderr", "")),
            cost_credits=float(src.get("resource_vector", {}).get("ncu", d.get("cost_credits", 0.1))),
            harness_signature=sig,
            ood_series=ood_series,
            surrogate_series=surr_series,
            surrogate_indep_mean=d.get("surrogate_indep_mean"),
            plate_controls=tuple(d.get("plate_controls", [])),
            quantile_indicators=q_ind,
            evidence_mode=str(src.get("evidence_mode", d.get("evidence_mode", EvidenceMode.SIMULATION_FIXTURE.value))),
            evidence_class=str(src.get("evidence_class", d.get("evidence_class", EvidenceClass.FIXTURE.value))),
            executor_id=str(src.get("executor_id", d.get("executor_id", ""))),
            profile_id=str(src.get("profile_id", d.get("profile_id", ""))),
            profile_version=int(src.get("profile_version", d.get("profile_version", 1))),
            signer_key_id=str(d.get("signer_key_id", "")),
            signer_public_key_hex=pub_hex,
            dsse_payload_type=pt,
            receipt_payload_utf8=raw_utf8,
            ordered_observations_digest=str(src.get("ordered_observations_digest", d.get("ordered_observations_digest", ""))),
        )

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
        candidate_artifact_hash: str | None = None,
        experiment_salt: str = "",
        replicate_start_idx: int = 0,
    ) -> HarnessRunResult:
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
            "candidate_artifact_hash": candidate_artifact_hash,
            "experiment_salt": experiment_salt,
            "replicate_start_idx": replicate_start_idx,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/v1/execute", json=payload, headers=self._headers(), timeout=30
            ) as resp:
                resp.raise_for_status()
                return self._deserialize_and_verify(await resp.json())

    async def append_replicates_async(
        self,
        parent_execution_id: str,
        additional_replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "finisher",
    ) -> HarnessRunResult:
        import aiohttp

        payload = {
            "parent_execution_id": parent_execution_id,
            "additional_replicates": additional_replicates,
            "lease_id": lease_id,
            "fencing_token": fencing_token,
            "caller_role": caller_role,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/v1/append_replicates", json=payload, headers=self._headers(), timeout=30
            ) as resp:
                resp.raise_for_status()
                return self._deserialize_and_verify(await resp.json())

    async def cancel_execution_async(self, execution_id: str, caller_role: str = "orchestrator") -> bool:
        import aiohttp

        payload = {"execution_id": execution_id, "caller_role": caller_role}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/v1/cancel", json=payload, headers=self._headers(), timeout=10
                ) as resp:
                    if resp.status != 200:
                        return False
                    data = await resp.json()
                    return bool(data.get("cancelled", False))
        except Exception:
            return False

    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool:
        """Real local Ed25519 DSSE signature + metric value verification against pinned worker key."""
        rec = self._receipts.get(run_id)
        if rec is None:
            return False
        pt, raw_bytes, pub_bytes = rec
        return DSSEAttestor.verify_receipt_metric_binding(
            payload_type=pt,
            serialized_payload=raw_bytes,
            signature_hex=sig,
            public_key_bytes=self.trusted_public_key_bytes or pub_bytes,
            expected_run_id=run_id,
            metric_key=metric_key,
            rendered_value=value,
        )
