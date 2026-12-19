from __future__ import annotations

import heapq
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from GAIA_engine.models import (
    BranchCheckpoint,
    CapabilityProfile,
    DomainVertical,
    ElasticityClass,
    StagePriority,
    canonical_json_bytes,
    new_id,
    sha256_hex,
)
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from control_plane.meta_controller.credit_ledger import CreditQuotaLedger


@dataclass
class DSecGPUShiftPlan:
    """PID-coupled GPU role allocation plan for Class A fungible GPU pools.

    Strictly leaves Class B (NON_FUNGIBLE_EXCLUSIVE) and Class C (SEALED_ONLY)
    hardware untouched while dynamically shifting Class A GPUs between LLM inference
    and experiment execution in lockstep with Tier-B Anti-Windup PID f_scout.
    """
    timestamp: float
    total_class_a_gpus: int
    total_class_b_devices: int
    total_class_c_sealed_gpus: int
    aggregate_pid_f_scout: float
    target_llm_inference_gpus: int
    target_experiment_worker_gpus: int
    class_a_reserved_gpus: int
    class_a_utilization_ratio: float
    per_host_assignments: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "total_class_a_gpus": self.total_class_a_gpus,
            "total_class_b_devices": self.total_class_b_devices,
            "total_class_c_sealed_gpus": self.total_class_c_sealed_gpus,
            "aggregate_pid_f_scout": round(self.aggregate_pid_f_scout, 4),
            "target_llm_inference_gpus": self.target_llm_inference_gpus,
            "target_experiment_worker_gpus": self.target_experiment_worker_gpus,
            "class_a_reserved_gpus": self.class_a_reserved_gpus,
            "class_a_utilization_ratio": round(self.class_a_utilization_ratio, 4),
            "per_host_assignments": self.per_host_assignments,
        }


@dataclass(order=True)
class QueuedStageWork:
    """Priority-ordered stage job waiting for elastic placement."""
    priority: int
    enqueued_at: float
    seq: int
    work_id: str = field(compare=False)
    charter_id: str = field(compare=False)
    topic_id: str = field(compare=False)
    vertical: DomainVertical = field(compare=False)
    stage: str = field(compare=False)
    orchestrator_id: str = field(compare=False)
    ownership_epoch: int = field(compare=False)
    lease_id: str = field(compare=False)
    fencing_token: int = field(compare=False)
    replicate_start_idx: int = field(compare=False, default=0)
    replicates_remaining: int = field(compare=False, default=3)
    preemptible: bool = field(compare=False, default=False)
    payload: dict[str, Any] = field(compare=False, default_factory=dict)


@dataclass
class PreemptedBranchCheckpoint:
    """Durable resume record for a P4 backfill Scout evicted by higher-priority Class A work."""
    attempt_id: str
    charter_id: str
    orchestrator_id: str
    topic_id: str
    vertical: DomainVertical
    lease_id: str
    fencing_token: int
    stage: str
    completed_replicates: int
    total_replicates: int
    partial_metric_series: tuple[float, ...] = ()
    partial_ncu_spent: float = 0.0
    refunded_ncu: float = 0.0
    preempted_by_attempt_id: str = ""
    preempted_at: float = field(default_factory=time.time)
    resumed: bool = False


@dataclass
class ExternalDeviceBatchItem:
    """One branch parked in WAITING_FOR_EXTERNAL_DEVICE awaiting physical batch execution."""
    branch_id: str
    charter_id: str
    orchestrator_id: str
    topic_id: str
    vertical: DomainVertical
    profile_id: str
    lease_id: str
    fencing_token: int
    candidate_artifact_hash: str
    protocol_payload: str
    enqueued_at: float = field(default_factory=time.time)


@dataclass
class ExternalDeviceBatch:
    """Physical batch (e.g., 96-well Comp-Bio assay plate or Franka-arm trajectory window)."""
    batch_id: str
    vertical: DomainVertical
    profile_id: str
    capacity_limit: int
    items: list[ExternalDeviceBatchItem] = field(default_factory=list)
    state: str = "PACKING"  # PACKING | DISPATCHED | COMPLETED
    created_at: float = field(default_factory=time.time)
    dispatched_at: float | None = None
    completed_at: float | None = None


def partition_replicates(
    total_replicates: int,
    worker_count: int,
    replicate_start_idx: int = 0,
    min_chunk_size: int = 2,
) -> list[tuple[int, int]]:
    """Partition [replicate_start_idx, replicate_start_idx + total_replicates) into disjoint SeedKDF chunks.

    Returns a list of (chunk_start_idx, chunk_count) pairs summing strictly to total_replicates
    with zero overlapping indices.
    """
    n = max(1, int(total_replicates))
    w = max(1, int(worker_count))
    max_chunks = max(1, n // max(1, min_chunk_size))
    k = min(w, max_chunks)
    if k <= 1:
        return [(replicate_start_idx, n)]

    base = n // k
    rem = n % k
    chunks: list[tuple[int, int]] = []
    cur = replicate_start_idx
    for i in range(k):
        cnt = base + (1 if i < rem else 0)
        if cnt > 0:
            chunks.append((cur, cnt))
            cur += cnt
    return chunks


def merge_fanout_chunk_results(
    chunk_results: Sequence[tuple[int, Any]],
) -> dict[str, Any]:
    """Deterministically merge disjoint SeedKDF replicate chunks in strict ascending replicate_idx order.

    Every chunk has already been individually Ed25519 DSSE-verified by its RemoteExecutionHarnessClient
    (or embedded harness). Merging strictly by ascending `chunk_start_idx` guarantees that the combined
    observation sequence, `ordered_observations_digest`, `mean_gain`, and `se_gain` are invariant to
    async worker completion order (no statistical order-dependent drift!).
    """
    if not chunk_results:
        raise ValueError("Cannot merge empty fan-out chunk results")

    ordered = sorted(chunk_results, key=lambda pair: pair[0])
    merged_metrics: list[float] = []
    merged_ood: list[float] = []
    merged_surr: list[float] = []
    merged_plates: list[dict[str, float]] = []
    merged_q_ind: dict[str, list[float]] = {}
    merged_invs: list[dict[str, Any]] = []
    chunk_provenance: list[dict[str, Any]] = []

    total_ncu = 0.0
    max_wall_sec = 0.0
    max_peak_mem = 0.0
    all_invariants_passed = True
    any_non_ok_status = None
    stderr_parts: list[str] = []

    expected_next_idx = ordered[0][0]
    for start_idx, run in ordered:
        if start_idx != expected_next_idx:
            raise ValueError(
                f"FANOUT_INDEX_GAP_OR_OVERLAP: expected replicate_start_idx={expected_next_idx}, got {start_idx}"
            )
        series = list(run.metric_series)
        expected_next_idx = start_idx + len(series)
        merged_metrics.extend(series)
        merged_ood.extend(list(getattr(run, "ood_series", ()) or ()))
        merged_surr.extend(list(getattr(run, "surrogate_series", ()) or ()))
        merged_plates.extend(list(getattr(run, "plate_controls", ()) or ()))
        for qk, qv in (getattr(run, "quantile_indicators", None) or {}).items():
            merged_q_ind.setdefault(qk, []).extend(list(qv))
        merged_invs.extend(list(getattr(run, "invariant_details", ()) or ()))
        if not bool(getattr(run, "invariants_passed", False)):
            all_invariants_passed = False
        st = getattr(run, "status", None)
        st_val = st.value if hasattr(st, "value") else str(st)
        if st_val != "OK" and any_non_ok_status is None:
            any_non_ok_status = st
        rv = getattr(run, "resource_vector", {}) or {}
        total_ncu += float(getattr(run, "cost_credits", rv.get("ncu", 0.0)))
        max_wall_sec = max(max_wall_sec, float(rv.get("wall_sec", 0.0)))
        max_peak_mem = max(max_peak_mem, float(rv.get("peak_mem_gb", 0.0)))
        if getattr(run, "truncated_stderr", ""):
            stderr_parts.append(f"[chunk@{start_idx}:{getattr(run, 'executor_id', '')}] {run.truncated_stderr}")
        chunk_provenance.append(
            {
                "chunk_start_idx": start_idx,
                "replicates": len(series),
                "run_id": run.run_id,
                "executor_id": getattr(run, "executor_id", ""),
                "signer_key_id": getattr(run, "signer_key_id", ""),
                "ordered_observations_digest": getattr(run, "ordered_observations_digest", ""),
                "harness_signature": getattr(run, "harness_signature", ""),
            }
        )

    finite = [d for d in merged_metrics if math.isfinite(d)]
    mean_gain = float(np.mean(finite)) if finite else 0.0
    se_gain = float(np.std(finite, ddof=1) / math.sqrt(len(finite))) if len(finite) > 1 else 0.0
    combined_obs_digest = sha256_hex(
        canonical_json_bytes(
            {
                "fanout_chunks": [
                    {
                        "start_idx": c["chunk_start_idx"],
                        "replicates": c["replicates"],
                        "chunk_digest": c["ordered_observations_digest"],
                        "run_id": c["run_id"],
                    }
                    for c in chunk_provenance
                ],
                "ordered_deltas": [round(x, 8) if math.isfinite(x) else "NaN" for x in merged_metrics],
            }
        )
    )
    surr_indep_mean = float(np.mean(merged_surr)) if merged_surr else None

    return {
        "metric_series": tuple(merged_metrics),
        "mean_gain": mean_gain,
        "se_gain": se_gain,
        "ood_series": tuple(merged_ood),
        "surrogate_series": tuple(merged_surr),
        "surrogate_indep_mean": surr_indep_mean,
        "plate_controls": tuple(merged_plates),
        "quantile_indicators": {k: tuple(v) for k, v in merged_q_ind.items()},
        "invariants_passed": all_invariants_passed and any_non_ok_status is None,
        "invariant_details": merged_invs,
        "status": any_non_ok_status or ordered[0][1].status,
        "resource_vector": {
            "wall_sec": max_wall_sec,
            "peak_mem_gb": max_peak_mem,
            "ncu": round(total_ncu, 6),
            "fanout_workers": float(len(ordered)),
        },
        "cost_credits": round(total_ncu, 6),
        "truncated_stderr": "\n".join(stderr_parts)[:16_000],
        "ordered_observations_digest": combined_obs_digest,
        "chunk_provenance": chunk_provenance,
    }


class ElasticStageScheduler:
    """DSec-Style Work-Conserving Elastic Scheduler integrated under GAIA's Coasean Control Plane.

    Responsibilities:
      1. Priority stage queue (P1 VERIFIER -> P2 FINISHER/BAND1 -> P3 NORMAL_SCOUT -> P4 BACKFILL_SCOUT)
         with zero-downtime topic ownership rebinding on Shi-Malik spectral splits.
      2. Preemption accounting & deterministic checkpointing for evicted P4 backfill Scouts:
         settles actual consumed NCU with optional spot discount, refunds unused NCU, and NEVER
         corrupts NIG Thompson Sampling posteriors, FALSIFIED_PATH counts, or e-LOND indices.
      3. Class B NON_FUNGIBLE_EXCLUSIVE physical batch packing & async WAITING_FOR_EXTERNAL_DEVICE parking
         so slow wet-lab / robotics devices consume 0 Class A GPU slots and never wind down Tier-B PID.
      4. PID-coupled DSec GPU role-shifting plan (`compute_gpu_shift_plan`) across Class A GPU nodes.
    """

    def __init__(
        self,
        dag: EpistemicDAG,
        ledger: CreditQuotaLedger,
        backfill_ncu_discount: float = 0.50,
        default_class_b_batch_size: int = 4,
    ):
        self.dag = dag
        self.ledger = ledger
        self.backfill_ncu_discount = min(1.0, max(0.1, float(backfill_ncu_discount)))
        self.default_class_b_batch_size = max(1, int(default_class_b_batch_size))
        self._lock = threading.RLock()
        self._seq: int = 0
        self._queue: list[QueuedStageWork] = []
        self._preempted_checkpoints: dict[str, PreemptedBranchCheckpoint] = {}  # charter_id -> checkpoint
        self._external_batches: dict[str, ExternalDeviceBatch] = {}  # batch_id -> ExternalDeviceBatch
        self._active_packing_batch_by_key: dict[tuple[str, str], str] = {}  # (vertical, profile_id) -> batch_id
        self._parked_by_orchestrator: dict[str, set[str]] = {}  # orchestrator_id -> set(branch_id)
        self._total_preemptions: int = 0
        self._total_resumes: int = 0
        self._total_fanout_dispatches: int = 0
        self._total_split_rebinds: int = 0

    # =========================================================================
    # 1. Priority Queue + Shi-Malik Zero-Downtime Ownership Rebinding
    # =========================================================================

    def enqueue_stage_work(
        self,
        charter_id: str,
        topic_id: str,
        vertical: DomainVertical,
        stage: str,
        orchestrator_id: str,
        ownership_epoch: int,
        lease_id: str,
        fencing_token: int,
        priority: int = int(StagePriority.P3_NORMAL_SCOUT),
        replicate_start_idx: int = 0,
        replicates_remaining: int = 3,
        preemptible: bool | None = None,
        payload: dict[str, Any] | None = None,
    ) -> QueuedStageWork:
        with self._lock:
            self._seq += 1
            eff_preempt = (
                bool(preemptible)
                if preemptible is not None
                else (int(priority) >= int(StagePriority.P4_BACKFILL_SCOUT))
            )
            item = QueuedStageWork(
                priority=int(priority),
                enqueued_at=time.time(),
                seq=self._seq,
                work_id=new_id("qwork"),
                charter_id=charter_id,
                topic_id=topic_id,
                vertical=vertical,
                stage=stage,
                orchestrator_id=orchestrator_id,
                ownership_epoch=ownership_epoch,
                lease_id=lease_id,
                fencing_token=fencing_token,
                replicate_start_idx=replicate_start_idx,
                replicates_remaining=replicates_remaining,
                preemptible=eff_preempt,
                payload=dict(payload or {}),
            )
            heapq.heappush(self._queue, item)
            return item

    def pop_next_stage_work(self) -> QueuedStageWork | None:
        with self._lock:
            if not self._queue:
                return None
            return heapq.heappop(self._queue)

    def peek_queue(self) -> list[QueuedStageWork]:
        with self._lock:
            return sorted(self._queue)

    def rebind_on_spectral_split(
        self,
        transfer_topics: Sequence[str],
        new_orchestrator_id: str,
        new_ownership_epoch: int,
    ) -> int:
        """Zero-downtime ownership rebind of queued (not-yet-running) stage work after Shi-Malik bisection."""
        tset = set(transfer_topics)
        if not tset:
            return 0
        rebound = 0
        with self._lock:
            for item in self._queue:
                if item.topic_id in tset:
                    item.orchestrator_id = new_orchestrator_id
                    item.ownership_epoch = new_ownership_epoch
                    rebound += 1
            for cp in self._preempted_checkpoints.values():
                if not cp.resumed and cp.topic_id in tset:
                    cp.orchestrator_id = new_orchestrator_id
                    rebound += 1
            # Rebind parked external device tracking without disturbing physical lab batches
            for batch in self._external_batches.values():
                if batch.state == "COMPLETED":
                    continue
                for b_item in batch.items:
                    if b_item.topic_id in tset and b_item.orchestrator_id != new_orchestrator_id:
                        old_oid = b_item.orchestrator_id
                        if old_oid in self._parked_by_orchestrator:
                            self._parked_by_orchestrator[old_oid].discard(b_item.branch_id)
                        b_item.orchestrator_id = new_orchestrator_id
                        self._parked_by_orchestrator.setdefault(new_orchestrator_id, set()).add(b_item.branch_id)
                        rebound += 1
            self._total_split_rebinds += rebound
        return rebound

    # =========================================================================
    # 2. Preemption Checkpointing & NCU-Safe Requeue (Never Poisons NIG/e-LOND)
    # =========================================================================

    def record_preemption(
        self,
        control_epoch: int,
        attempt_id: str,
        charter_id: str,
        orchestrator_id: str,
        topic_id: str,
        vertical: DomainVertical,
        lease_id: str,
        fencing_token: int,
        stage: str,
        completed_replicates: int,
        total_replicates: int,
        partial_metric_series: Sequence[float] = (),
        raw_ncu_spent: float = 0.0,
        preempted_by_attempt_id: str = "",
        apply_backfill_discount: bool = True,
        requeue_priority: int = int(StagePriority.P3_NORMAL_SCOUT),
    ) -> PreemptedBranchCheckpoint:
        """Checkpoint an evicted P4 backfill Scout, settle discounted NCU, refund remainder, and requeue.

        Guardrail: Preemption is strictly an infrastructure event — it NEVER marks FALSIFIED_PATH,
        NEVER alters NIG Thompson Sampling posteriors, and NEVER debits e-LOND alpha-wealth.
        """
        billed_ncu = max(0.0, float(raw_ncu_spent)) * (
            self.backfill_ncu_discount if apply_backfill_discount else 1.0
        )
        self.ledger.debit_execution(
            control_epoch, charter_id, billed_ncu, f"preempt_partial:{attempt_id}"
        )
        refunded = self.ledger.settle_and_refund_charter(control_epoch, charter_id)

        cp = PreemptedBranchCheckpoint(
            attempt_id=attempt_id,
            charter_id=charter_id,
            orchestrator_id=orchestrator_id,
            topic_id=topic_id,
            vertical=vertical,
            lease_id=lease_id,
            fencing_token=fencing_token,
            stage=stage,
            completed_replicates=max(0, int(completed_replicates)),
            total_replicates=max(1, int(total_replicates)),
            partial_metric_series=tuple(float(x) for x in partial_metric_series),
            partial_ncu_spent=billed_ncu,
            refunded_ncu=refunded,
            preempted_by_attempt_id=preempted_by_attempt_id,
        )
        with self._lock:
            self._preempted_checkpoints[charter_id] = cp
            self._total_preemptions += 1

        remaining = max(0, cp.total_replicates - cp.completed_replicates)
        self.dag.save_branch_checkpoint(
            BranchCheckpoint(
                branch_id=f"br_{charter_id}",
                charter_id=charter_id,
                topic_id=topic_id,
                topic_revision=1,
                vertical=vertical,
                stage_state="PREEMPTED_CHECKPOINTED",
                charter_payload={
                    "charter_id": charter_id,
                    "orchestrator_id": orchestrator_id,
                    "stage": stage,
                    "completed_replicates": cp.completed_replicates,
                    "total_replicates": cp.total_replicates,
                    "next_replicate_start_idx": cp.completed_replicates,
                    "partial_metric_series": list(cp.partial_metric_series),
                    "preempted_by": preempted_by_attempt_id,
                },
            )
        )
        if remaining > 0:
            self.enqueue_stage_work(
                charter_id=charter_id,
                topic_id=topic_id,
                vertical=vertical,
                stage=stage,
                orchestrator_id=orchestrator_id,
                ownership_epoch=1,
                lease_id=lease_id,
                fencing_token=fencing_token,
                priority=requeue_priority,
                replicate_start_idx=cp.completed_replicates,
                replicates_remaining=remaining,
                preemptible=(requeue_priority >= int(StagePriority.P4_BACKFILL_SCOUT)),
                payload={"resumed_from_preemption": True, "partial_count": cp.completed_replicates},
            )
        return cp

    def pop_preempted_checkpoint(self, charter_id: str) -> PreemptedBranchCheckpoint | None:
        with self._lock:
            cp = self._preempted_checkpoints.get(charter_id)
            if cp is not None and not cp.resumed:
                cp.resumed = True
                self._total_resumes += 1
                return cp
            return None

    # =========================================================================
    # 3. Class B Non-Fungible Physical Batch Packing & Async Parking
    # =========================================================================

    def park_for_external_device(
        self,
        branch_id: str,
        charter_id: str,
        orchestrator_id: str,
        topic_id: str,
        vertical: DomainVertical,
        profile_id: str,
        lease_id: str,
        fencing_token: int,
        candidate_artifact_hash: str,
        protocol_payload: str,
        batch_capacity: int | None = None,
    ) -> ExternalDeviceBatch:
        """Park a Class B branch in WAITING_FOR_EXTERNAL_DEVICE without holding any Class A GPU slots.

        Packs multiple ready candidates for the same physical apparatus (e.g., 96-well Comp-Bio assay
        plate or Franka-arm robot window) into one batch and persists durable checkpoint state.
        """
        cap = max(1, int(batch_capacity or self.default_class_b_batch_size))
        key = (vertical.value, profile_id)
        item = ExternalDeviceBatchItem(
            branch_id=branch_id,
            charter_id=charter_id,
            orchestrator_id=orchestrator_id,
            topic_id=topic_id,
            vertical=vertical,
            profile_id=profile_id,
            lease_id=lease_id,
            fencing_token=fencing_token,
            candidate_artifact_hash=candidate_artifact_hash,
            protocol_payload=protocol_payload,
        )
        with self._lock:
            bid = self._active_packing_batch_by_key.get(key)
            batch = self._external_batches.get(bid) if bid else None
            if batch is None or batch.state != "PACKING" or len(batch.items) >= batch.capacity_limit:
                bid = new_id("physbatch")
                batch = ExternalDeviceBatch(
                    batch_id=bid,
                    vertical=vertical,
                    profile_id=profile_id,
                    capacity_limit=cap,
                )
                self._external_batches[bid] = batch
                self._active_packing_batch_by_key[key] = bid
            batch.items.append(item)
            self._parked_by_orchestrator.setdefault(orchestrator_id, set()).add(branch_id)

        self.dag.save_branch_checkpoint(
            BranchCheckpoint(
                branch_id=branch_id,
                charter_id=charter_id,
                topic_id=topic_id,
                topic_revision=1,
                vertical=vertical,
                stage_state="WAITING_FOR_EXTERNAL_DEVICE",
                charter_payload={
                    "charter_id": charter_id,
                    "orchestrator_id": orchestrator_id,
                    "profile_id": profile_id,
                    "physical_batch_id": batch.batch_id,
                    "candidate_artifact_hash": candidate_artifact_hash,
                },
            )
        )
        return batch

    def dispatch_ready_external_batches(
        self,
        vertical: DomainVertical | None = None,
        force_flush: bool = False,
    ) -> list[ExternalDeviceBatch]:
        """Mark full (or force-flushed) physical batches as DISPATCHED for dedicated Class B execution."""
        dispatched: list[ExternalDeviceBatch] = []
        now = time.time()
        with self._lock:
            for batch in self._external_batches.values():
                if batch.state != "PACKING" or not batch.items:
                    continue
                if vertical is not None and batch.vertical != vertical:
                    continue
                if force_flush or len(batch.items) >= batch.capacity_limit:
                    batch.state = "DISPATCHED"
                    batch.dispatched_at = now
                    key = (batch.vertical.value, batch.profile_id)
                    if self._active_packing_batch_by_key.get(key) == batch.batch_id:
                        self._active_packing_batch_by_key.pop(key, None)
                    dispatched.append(batch)
        return dispatched

    def complete_external_batch(self, batch_id: str) -> list[ExternalDeviceBatchItem]:
        """Release parked branch tracking once the physical apparatus returns signed QC / Z'-factor data."""
        with self._lock:
            batch = self._external_batches.get(batch_id)
            if batch is None:
                return []
            batch.state = "COMPLETED"
            batch.completed_at = time.time()
            items = list(batch.items)
            for it in items:
                if it.orchestrator_id in self._parked_by_orchestrator:
                    self._parked_by_orchestrator[it.orchestrator_id].discard(it.branch_id)
        return items

    def parked_external_count(self, orchestrator_id: str | None = None) -> int:
        with self._lock:
            if orchestrator_id is not None:
                return len(self._parked_by_orchestrator.get(orchestrator_id, set()))
            return sum(len(s) for s in self._parked_by_orchestrator.values())

    def record_fanout_dispatch(self) -> None:
        with self._lock:
            self._total_fanout_dispatches += 1

    # =========================================================================
    # 4. DSec PID-Coupled GPU Role Shifting Plan (Class A Only!)
    # =========================================================================

    def compute_gpu_shift_plan(
        self,
        enrolled_profiles: dict[str, CapabilityProfile],
        orchestrators: dict[str, Any],
    ) -> DSecGPUShiftPlan:
        """Compute live LLM-inference vs Experiment-worker GPU allocation driven by Tier-B PID f_scout.

        Strict isolation:
          - Class A (`FUNGIBLE_ELASTIC`) GPU hosts participate in dynamic LLM <-> Worker role shifting.
          - Class B (`NON_FUNGIBLE_EXCLUSIVE`) devices stay permanently in `DEDICATED_LAB`.
          - Class C (`SEALED_ONLY`) GPUs stay permanently in `SEALED_VERIFIER`.
        """
        now = time.time()
        # Deduplicate physical hosts by harness_id (a host can expose multiple vertical profiles)
        hosts: dict[str, CapabilityProfile] = {}
        for prof in enrolled_profiles.values():
            if prof.revoked or not prof.approved or not prof.ready:
                continue
            if (prof.last_heartbeat + prof.ttl_s) <= now:
                continue
            prev = hosts.get(prof.harness_id)
            if prev is None or prof.gpu_count > prev.gpu_count:
                hosts[prof.harness_id] = prof

        class_a_hosts: list[CapabilityProfile] = []
        class_b_count = 0
        class_c_gpus = 0
        for h in hosts.values():
            if h.trust_tier == "SEALED_VERIFIER" or h.elasticity_class == ElasticityClass.SEALED_ONLY:
                class_c_gpus += max(0, int(h.gpu_count))
            elif h.elasticity_class == ElasticityClass.NON_FUNGIBLE_EXCLUSIVE or h.exclusive_device_lock:
                class_b_count += 1
            else:
                class_a_hosts.append(h)

        # Compute aggregate Class A Tier-B PID f_scout (weighted by NCU balance, excluding Class B waits)
        f_vals: list[tuple[float, float]] = []
        for co in orchestrators.values():
            if co.vertical in (DomainVertical.COMP_BIO_WETLAB, DomainVertical.ALGORITHMS_DISTRIBUTED_SYS):
                # Class B verticals use Class A only for in-silico screening; include lightly weighted
                weight = max(0.25, self.ledger.balance(co.orchestrator_id) * 0.25)
            else:
                weight = max(1.0, self.ledger.balance(co.orchestrator_id))
            f_vals.append((float(co.pid.f_scout), weight))

        if f_vals:
            w_sum = sum(w for _, w in f_vals)
            agg_f_scout = sum(f * w for f, w in f_vals) / max(1e-9, w_sum)
        else:
            agg_f_scout = 0.30
        agg_f_scout = min(0.50, max(0.15, agg_f_scout))

        total_a_gpus = sum(max(0, int(h.gpu_count)) for h in class_a_hosts)
        if total_a_gpus == 0:
            target_llm = 0
            target_exec = 0
        elif total_a_gpus == 1:
            target_llm = 0
            target_exec = 1
        else:
            # Keep >= 1 LLM inference GPU and >= 1 experiment GPU when >= 2 Class A GPUs exist
            target_llm = max(1, min(total_a_gpus - 1, int(round(total_a_gpus * agg_f_scout))))
            target_exec = total_a_gpus - target_llm

        reserved_a_gpus = 0
        per_host: dict[str, dict[str, Any]] = {}
        remaining_llm = target_llm
        for h in sorted(class_a_hosts, key=lambda p: (p.gpu_count, p.harness_id), reverse=True):
            util = self.dag.get_host_utilization(h.harness_id)
            res_g = int(util["gpus_reserved"])
            reserved_a_gpus += res_g
            free_g = max(0, int(h.gpu_count) - res_g)
            # Only shift currently unreserved GPUs into LLM inference so running experiments are never disrupted
            assign_llm = min(remaining_llm, free_g) if h.gpu_count > 0 else 0
            remaining_llm -= assign_llm
            assign_exec = max(0, int(h.gpu_count) - assign_llm)
            per_host[h.harness_id] = {
                "elasticity_class": h.elasticity_class.value,
                "total_gpus": int(h.gpu_count),
                "reserved_gpus": res_g,
                "llm_inference_gpus": assign_llm,
                "experiment_worker_gpus": assign_exec,
                "active_slots": util["active_slots"],
                "preemptible_slots": util["preemptible_slots"],
            }

        util_ratio = (reserved_a_gpus / total_a_gpus) if total_a_gpus > 0 else 0.0
        return DSecGPUShiftPlan(
            timestamp=now,
            total_class_a_gpus=total_a_gpus,
            total_class_b_devices=class_b_count,
            total_class_c_sealed_gpus=class_c_gpus,
            aggregate_pid_f_scout=agg_f_scout,
            target_llm_inference_gpus=target_llm,
            target_experiment_worker_gpus=target_exec,
            class_a_reserved_gpus=reserved_a_gpus,
            class_a_utilization_ratio=util_ratio,
            per_host_assignments=per_host,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_prio: dict[str, int] = {}
            for item in self._queue:
                k = f"P{item.priority}"
                by_prio[k] = by_prio.get(k, 0) + 1
            return {
                "queued_stage_jobs": len(self._queue),
                "queued_by_priority": by_prio,
                "pending_preempted_checkpoints": sum(1 for cp in self._preempted_checkpoints.values() if not cp.resumed),
                "total_preemptions": self._total_preemptions,
                "total_resumes": self._total_resumes,
                "total_fanout_dispatches": self._total_fanout_dispatches,
                "total_split_rebinds": self._total_split_rebinds,
                "parked_external_device_branches": sum(len(s) for s in self._parked_by_orchestrator.values()),
                "external_batches": {
                    bid: {
                        "vertical": b.vertical.value,
                        "profile_id": b.profile_id,
                        "state": b.state,
                        "size": len(b.items),
                        "capacity": b.capacity_limit,
                    }
                    for bid, b in self._external_batches.items()
                },
            }
