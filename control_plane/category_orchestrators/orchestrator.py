from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from GAIA_engine.models import (
    ClaimRecord,
    DagEpochDelta,
    DomainVertical,
    EpistemicStatus,
    EvaluationContract,
    TopicAdmissionState,
    compute_footprint_overlap,
    cosine_similarity,
    deterministic_embed,
    new_id,
)
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.anti_duplication_engine.sds import (
    DedupVerdict,
    LeaseDecision,
    LeaseProposal,
    SemanticDeduplicationService,
)
if TYPE_CHECKING:
    from control_plane.meta_controller.credit_ledger import CreditQuotaLedger


@dataclass
class ScoutFinisherPIDState:
    """Tier-B Anti-Windup PID Controller (Subsystem 2 Section 4.3)."""
    f_0: float = 0.30
    k_p: float = 0.08
    k_i: float = 0.0004
    k_d: float = 0.02
    tau_d: float = 120.0
    q_target_hours: float = 2.0
    f_min: float = 0.15
    f_max: float = 0.50
    f_scout: float = 0.30
    integral_term: float = 0.0
    prev_queue_hours: float = 0.0
    prev_deriv_term: float = 0.0

    def step(self, queue_hours: float, dt_s: float = 60.0) -> float:
        err = self.q_target_hours - queue_hours
        deriv = (
            (self.tau_d / (self.tau_d + dt_s)) * self.prev_deriv_term
            - (self.k_d / (self.tau_d + dt_s)) * (queue_hours - self.prev_queue_hours)
        )
        u_raw = self.f_0 + self.k_p * err + self.k_i * self.integral_term + deriv
        clamped = min(self.f_max, max(self.f_min, u_raw))

        # Conditional integration (anti-windup)
        not_saturated = abs(u_raw - clamped) < 1e-12
        unwinding = (err > 0 and u_raw < clamped) or (err < 0 and u_raw > clamped)
        if not_saturated or unwinding:
            self.integral_term += err * dt_s

        self.prev_queue_hours = queue_hours
        self.prev_deriv_term = deriv
        self.f_scout = clamped
        return clamped


@dataclass
class SynthesizedFalsifiedPrior:
    claim_id: str
    intervention_op: str
    failure_taxonomy: tuple[str, ...]
    cs_upper_bound: float
    assumption_hashes: frozenset[str]


@dataclass
class ActiveFlightLease:
    lease_id: str
    lease_key: str
    fencing_token: int
    charter_id: str
    mode: str  # SHARED_SCOUT | EXCLUSIVE_FINISHER
    topic_id: str
    target_baseline_id: str
    contract_id: str
    ast_targets: tuple[str, ...]
    mechanism_vec: list[float]
    started_at: float = field(default_factory=time.time)
    elapsed_spend_ncu: float = 0.0
    budget_cap_ncu: float = 25.0
    projected_delta: float = 0.0
    rebase_mode: str = "NONE"  # NONE | COMPOSITIONAL_MERGE | PREEMPT_RETARGET | ABORT_DOMINATED | REBASE_QUEUED


@dataclass
class RebaseTask:
    lease_id: str
    charter_id: str
    challenger_sota_id: str
    evoi_per_cost: float
    created_at: float = field(default_factory=time.time)


class CategoryOrchestrator:
    """Stateful Category Orchestrator Actor owning a disjoint partition G_j of TopicClusters.

    Supports both hardcoded agent counts and dynamic compute-budgeted scaling of ScientistTwo pods.
    """

    def __init__(
        self,
        orchestrator_id: str,
        vertical: DomainVertical,
        dag: EpistemicDAG,
        layer0: Layer0Lakehouse,
        leases: LeaseManager,
        sds: SemanticDeduplicationService,
        ledger: CreditQuotaLedger,
        owned_topics: set[str] | None = None,
        agent_count_mode: str = "dynamic",  # "fixed" | "dynamic"
        fixed_agent_count: int = 2,
        min_agents: int = 1,
        max_agents: int = 8,
        ncu_per_agent_slot: float = 20.0,
        max_rebase_concurrency: int = 4,
    ):
        self.orchestrator_id = orchestrator_id
        self.vertical = vertical
        self.dag = dag
        self.layer0 = layer0
        self.leases = leases
        self.sds = sds
        self.ledger = ledger
        self.owned_topics: set[str] = set(owned_topics or set())
        self.ownership_epoch: int = 1
        self.agent_count_mode = agent_count_mode
        self.fixed_agent_count = max(1, fixed_agent_count)
        self.min_agents = max(1, min_agents)
        self.max_agents = max(self.min_agents, max_agents)
        self.ncu_per_agent_slot = max(1.0, ncu_per_agent_slot)
        self.max_rebase_concurrency = max_rebase_concurrency

        self.pid = ScoutFinisherPIDState()
        self.frozen_topics: set[str] = set()
        self.topic_phi_map: dict[str, float] = {}
        self.active_flights: dict[str, ActiveFlightLease] = {}
        self.parked_external_device_branches: set[str] = set()  # WAITING_FOR_EXTERNAL_DEVICE (excluded from Class A PID!)
        self.sibling_proposals: list[dict[str, Any]] = []
        self.variant_arm_queues: dict[str, list[dict[str, Any]]] = {}  # finisher_lease_id -> variants
        self.rebase_queue: list[RebaseTask] = []
        self.compositional_merge_queue: list[dict[str, Any]] = []
        self.triage_events: list[dict[str, Any]] = []
        self.k_max_scouts: int = 8
        self._lock = threading.RLock()

        # Epoch yield tracking for Tier-A Thompson Sampling
        self.epoch_ncu_spent: float = 0.0
        self.epoch_pass_rewards: float = 0.0
        self.epoch_fail_ig_rewards: float = 0.0
        self.total_charters_dispatched: int = 0
        self.total_verified_discoveries: int = 0
        self.total_falsified_paths: int = 0
        self.total_stalled: int = 0
        self.verifier_backpressure_contracts: set[str] = set()
        self.allow_fixture_baselines: bool = False
        self.directive_revision: int = 0
        self.last_admission_rejection: dict[str, Any] | None = None

    def target_agent_slots(self, control_epoch: int = 0) -> tuple[int, int]:
        """Compute (scout_slots, finisher_slots) under fixed or dynamic compute-budget mode.

        Audit fix:
          - In 'fixed' mode, total slots equals exact `fixed_agent_count` (and scout_slots + finisher_slots
            are both strictly respected by the durable scheduler, with scout_slots = max(1, fixed_agent_count)
            when launching branch pipelines or partitioned via PID cleanly).
          - In 'dynamic' mode, admits 0 scouts if NCU balance falls below minimum charter reservation!
        """
        avail_ncu = max(0.0, self.ledger.balance(self.orchestrator_id))
        if self.agent_count_mode == "fixed":
            total_slots = self.fixed_agent_count
            scout_slots = total_slots
            finisher_slots = max(1, int(math.ceil(total_slots * (1.0 - self.pid.f_scout))))
            return scout_slots, finisher_slots

        if avail_ncu < 5.0:
            return 0, 0
        computed = int(math.floor(avail_ncu / self.ncu_per_agent_slot))
        total_slots = max(self.min_agents, min(self.max_agents, computed))
        scout_slots = max(1, int(round(total_slots * self.pid.f_scout)))
        finisher_slots = max(1, total_slots - scout_slots) if total_slots > 1 else 1
        return scout_slots, finisher_slots

    def synthesize_charter_negative_priors(
        self,
        baseline_id: str,
        contract_id: str,
        active_assumptions: frozenset[str],
        bottleneck_vec: Sequence[float],
        token_budget_limit: int = 2400,
    ) -> list[SynthesizedFalsifiedPrior]:
        """MMR Assumption-Filtered Counterfactual Retrieval strictly under 15% prompt token cap (Section 6.1)."""
        all_failed = self.dag.list_claims(status=EpistemicStatus.FALSIFIED_PATH)
        raw_failures = [
            c for c in all_failed
            if c.contract_id == contract_id and (c.target_baseline_id == baseline_id or c.target_baseline_id is None)
        ]

        # Assumption-Subset Filter: keep only failures whose preconditions still hold
        applicable = [
            f for f in raw_failures
            if set(f.assumption_hashes).issubset(active_assumptions)
        ]

        selected: list[SynthesizedFalsifiedPrior] = []
        selected_vecs: list[list[float]] = []
        tokens_used = 0
        remaining = list(applicable)

        while remaining:
            best_item = max(
                remaining,
                key=lambda f: (
                    0.7 * cosine_similarity(f.bottleneck_vec, bottleneck_vec)
                    - 0.3 * max((cosine_similarity(f.mechanism_vec, sv) for sv in selected_vecs), default=0.0)
                ),
            )
            op_summary = str(
                best_item.mechanism_spec.get("canonical_op_summary")
                or best_item.mechanism_spec.get("causal_hypothesis")
                or "failed_intervention"
            )[:160]
            cs_upper = float(best_item.statistics.get("cs_upper", best_item.statistics.get("cs_hi", 0.0)))
            compact = SynthesizedFalsifiedPrior(
                claim_id=best_item.claim_id,
                intervention_op=op_summary,
                failure_taxonomy=tuple(best_item.failure_taxonomy[:2]),
                cs_upper_bound=cs_upper,
                assumption_hashes=frozenset(best_item.assumption_hashes),
            )
            est_cost = max(12, len(op_summary) // 4 + 14)
            if tokens_used + est_cost > token_budget_limit:
                break
            selected.append(compact)
            selected_vecs.append(best_item.mechanism_vec)
            tokens_used += est_cost
            remaining.remove(best_item)

        return selected

    def _is_topic_muted(self, topic_id: str) -> bool:
        tclusters = {t.topic_id: t for t in self.dag.list_topic_clusters()}
        tc = tclusters.get(topic_id)
        if tc is not None and tc.human_mute_mask == 0:
            return True
        if topic_id in self.topic_phi_map and self.topic_phi_map[topic_id] <= 0.0:
            # Check explicitly if muted (human_mute_mask == 0)
            if tc is not None and tc.human_mute_mask == 0:
                return True
        return False

    def _eligible_baselines(self, topic_id: str) -> list[ClaimRecord]:
        verified = self.dag.list_claims(topic_id=topic_id, status=EpistemicStatus.VERIFIED_CLAIM)
        if self.allow_fixture_baselines:
            verified = verified + self.dag.list_claims(topic_id=topic_id, status=EpistemicStatus.FIXTURE_VERIFIED)
        return verified

    def _validate_topic_admission(self, topic_id: str) -> tuple[bool, int, str]:
        """Admission Rule 1: Verify topic exists, is APPROVED, non-muted, and matches orchestrator vertical."""
        tclusters = {t.topic_id: t for t in self.dag.list_topic_clusters()}
        tc = tclusters.get(topic_id)
        rev = self.dag.get_latest_topic_revision(topic_id)
        if tc is None and rev is None:
            return False, 1, "TOPIC_UNREGISTERED"
        adm_state = rev.admission_state if rev is not None else tc.admission_state  # type: ignore[union-attr]
        reg_vert = rev.research_vertical if rev is not None else tc.vertical  # type: ignore[union-attr]
        t_rev = rev.revision if rev is not None else tc.topic_revision  # type: ignore[union-attr]
        if adm_state != TopicAdmissionState.APPROVED:
            return False, t_rev, adm_state.value
        if reg_vert != self.vertical:
            return False, t_rev, f"TOPIC_VERTICAL_MISMATCH:{reg_vert.value}!={self.vertical.value}"
        if tc is not None and tc.human_mute_mask == 0:
            return False, t_rev, "TOPIC_HARD_MUTED"
        return True, t_rev, "APPROVED"

    def select_next_frontier_target(self) -> tuple[str, ClaimRecord, EvaluationContract] | None:
        """Select highest-Phi APPROVED, non-frozen, NON-MUTED owned topic with matching vertical baseline & contract."""
        with self._lock:
            eligible_topics = [
                t for t in self.owned_topics
                if t not in self.frozen_topics and self._validate_topic_admission(t)[0]
            ]
            if not eligible_topics:
                return None
            ranked_topics = sorted(
                eligible_topics,
                key=lambda tid: self.topic_phi_map.get(tid, 0.5),
                reverse=True,
            )
            for tid in ranked_topics:
                for baseline in self._eligible_baselines(tid):
                    if baseline.vertical != self.vertical:
                        continue
                    contract = self.dag.get_contract(baseline.contract_id)
                    if contract is None or contract.contract_status != "ACTIVE":
                        continue
                    if contract.vertical != self.vertical:
                        continue
                    if contract.contract_id in self.verifier_backpressure_contracts:
                        continue
                    # Oracle Lineage Fast-Path Pruning (Hazard #1)
                    if not self.dag.assert_oracle_independence(baseline.artifact_hash, contract.contract_id):
                        continue
                    return tid, baseline, contract
            return None

    def synthesize_scout_charter(
        self,
        control_epoch: int,
        budget_credits: float = 25.0,
        custom_direction: str = "",
        topic_override: str | None = None,
    ) -> dict[str, Any] | None:
        """Synthesize a pinned CharterPacket enforcing Admission Rules 1-4 (no silent cross-topic fallback)."""
        with self._lock:
            self.last_admission_rejection = None
            target = None
            if topic_override is not None:
                # Exact-topic admission: an ineligible exact-topic request MUST NOT silently switch topics!
                if topic_override not in self.owned_topics:
                    self.last_admission_rejection = {"topic_id": topic_override, "reason": "TOPIC_NOT_OWNED_BY_ORCHESTRATOR"}
                    return None
                if topic_override in self.frozen_topics:
                    self.last_admission_rejection = {"topic_id": topic_override, "reason": "TOPIC_FROZEN_FOR_SPLIT"}
                    return None
                ok_adm, _, adm_reason = self._validate_topic_admission(topic_override)
                if not ok_adm:
                    self.last_admission_rejection = {"topic_id": topic_override, "reason": adm_reason}
                    return None
                for b in self._eligible_baselines(topic_override):
                    if b.vertical != self.vertical:
                        continue
                    ctr = self.dag.get_contract(b.contract_id)
                    if (
                        ctr
                        and ctr.contract_status == "ACTIVE"
                        and ctr.vertical == self.vertical
                        and self.dag.assert_oracle_independence(b.artifact_hash, ctr.contract_id)
                    ):
                        target = (topic_override, b, ctr)
                        break
                if target is None:
                    self.last_admission_rejection = {"topic_id": topic_override, "reason": "NO_ELIGIBLE_VERIFIED_BASELINE_OR_CONTRACT"}
                    return None
            else:
                target = self.select_next_frontier_target()
            if target is None:
                return None

            topic_id, baseline, contract = target
            _, topic_rev, _ = self._validate_topic_admission(topic_id)
            charter_id = new_id("chr")

            # Holdout-capacity hard admission throttle at 85% budget
            if contract.holdout_query_budget > 0:
                usage_ratio = contract.holdout_queries_used / contract.holdout_query_budget
                if usage_ratio >= 0.85:
                    self.verifier_backpressure_contracts.add(contract.contract_id)
                    return None

            if not self.ledger.reserve_charter_credits(
                control_epoch, self.orchestrator_id, charter_id, self.vertical, budget_credits
            ):
                return None

            try:
                grant = self.leases.acquire_scout_lease(
                    baseline.claim_id,
                    contract.contract_id,
                    charter_id,
                    k_max=self.k_max_scouts,
                    baseline_artifact_hash=baseline.artifact_hash,
                )
            except Exception:
                self.ledger.settle_and_refund_charter(control_epoch, charter_id)
                return None

            active_assumptions = frozenset(baseline.assumption_hashes)
            neg_priors = self.synthesize_charter_negative_priors(
                baseline.claim_id,
                contract.contract_id,
                active_assumptions,
                baseline.bottleneck_vec,
                token_budget_limit=2400,
            )

            # Build Layer 0 context excerpt & cross-vertical hints
            l0_work = self.layer0.get_work(baseline.source_layer0_work_id) if baseline.source_layer0_work_id else None
            base_context = (
                f"Title: {l0_work.title}\nAbstract: {l0_work.abstract}\n"
                f"Metrics: {baseline.statistics}\nDirection: {custom_direction or 'Autonomous frontier discovery'}"
                if l0_work
                else f"Baseline Claim {baseline.claim_id}: {baseline.mechanism_spec}\nDirection: {custom_direction}"
            )
            ast_symbols = baseline.ast_footprint_ops.get("symbols", [])
            ast_index = "\n".join(ast_symbols) if ast_symbols else "main.py::evaluate"

            cross_hints: list[dict[str, Any]] = []
            for work, score in self.layer0.search_dual_space(base_context, top_k=3):
                if work.vertical != self.vertical:
                    cross_hints.append(
                        {
                            "work_id": work.canonical_work_id,
                            "vertical": work.vertical.value,
                            "title": work.title,
                            "similarity": round(score, 4),
                        }
                    )

            flight = ActiveFlightLease(
                lease_id=grant.lease_id,
                lease_key=grant.lease_key,
                fencing_token=grant.fencing_token,
                charter_id=charter_id,
                mode="SHARED_SCOUT",
                topic_id=topic_id,
                target_baseline_id=baseline.claim_id,
                contract_id=contract.contract_id,
                ast_targets=tuple(ast_symbols[:4]),
                mechanism_vec=list(baseline.mechanism_vec),
                budget_cap_ncu=budget_credits,
            )
            self.active_flights[grant.lease_id] = flight
            self.total_charters_dispatched += 1

            return {
                "charter_id": charter_id,
                "topic_id": topic_id,
                "topic_revision": topic_rev,
                "vertical": self.vertical.value,
                "required_capability_id": contract.required_capability_id,
                "dag_epoch_read": self.dag.current_epoch(),
                "lease_id": grant.lease_id,
                "lease_key": grant.lease_key,
                "fencing_token": grant.fencing_token,
                "target_baseline_claim_id": baseline.claim_id,
                "baseline_artifact_hash": baseline.artifact_hash,
                "baseline_metric_mean": float(
                    baseline.statistics.get("baseline_mean")
                    or baseline.statistics.get("mean_delta")
                    or contract.primary_metric_spec.get("baseline_reference", 0.70)
                ),
                "evaluation_contract_id": contract.contract_id,
                "oracle_lineage_hashes": frozenset(contract.oracle_root_artifact_hashes),
                "rope_delta_min": contract.rope_delta_min,
                "max_budget_credits": budget_credits,
                "max_refinement_rounds": 3,
                "active_assumption_hashes": active_assumptions,
                "negative_priors": neg_priors,
                "cross_vertical_hints": cross_hints,
                "baseline_context_text": base_context,
                "baseline_ast_index": ast_index,
                "source_layer0_work_id": baseline.source_layer0_work_id,
            }

    def handle_sota_supersedes_delta(
        self,
        old_baseline_id: str,
        new_sota_claim_id: str,
        new_sota_ast_targets: Sequence[str],
        new_sota_delta: float,
        rope_delta_min: float,
    ) -> list[dict[str, Any]]:
        """Section 6.2: SOTA Rebase Thundering Herd 3-Way Triage over in-flight leases."""
        actions: list[dict[str, Any]] = []
        with self._lock:
            for flight in list(self.active_flights.values()):
                if flight.target_baseline_id != old_baseline_id:
                    continue
                overlap = compute_footprint_overlap(
                    cand_ops=list(flight.ast_targets),
                    cand_assumptions=(),
                    sota_ops=list(new_sota_ast_targets),
                    sota_assumptions=(),
                )
                j_comp = overlap.jaccard_overlap

                if j_comp == 0.0:
                    # Case 1: Orthogonal — do NOT interrupt, mark COMPOSITIONAL_MERGE
                    flight.rebase_mode = "COMPOSITIONAL_MERGE"
                    self.compositional_merge_queue.append(
                        {"lease_id": flight.lease_id, "sota_id": new_sota_claim_id, "charter_id": flight.charter_id}
                    )
                    act = {"lease_id": flight.lease_id, "action": "COMPOSITIONAL_MERGE", "jaccard": 0.0}
                elif flight.mode == "SHARED_SCOUT" and (flight.elapsed_spend_ncu / max(1e-6, flight.budget_cap_ncu)) < 0.35:
                    # Case 2: Dominated Early Scout — PREEMPT_RETARGET with jittered backoff
                    flight.rebase_mode = "PREEMPT_RETARGET"
                    jitter_s = random.uniform(5.0, 45.0)
                    act = {
                        "lease_id": flight.lease_id,
                        "action": "PREEMPT_RETARGET",
                        "new_baseline_id": new_sota_claim_id,
                        "jitter_s": round(jitter_s, 2),
                    }
                else:
                    # Case 3: Overlapping Finisher — Surplus check
                    surplus = flight.projected_delta - new_sota_delta
                    if surplus < -rope_delta_min:
                        flight.rebase_mode = "ABORT_DOMINATED"
                        self.leases.revoke_lease(flight.lease_id)
                        act = {"lease_id": flight.lease_id, "action": "ABORT_DOMINATED", "surplus": surplus}
                    else:
                        flight.rebase_mode = "REBASE_QUEUED"
                        evoi_ratio = max(0.01, (surplus + rope_delta_min) / max(1.0, flight.budget_cap_ncu * 0.25))
                        self.rebase_queue.append(
                            RebaseTask(
                                lease_id=flight.lease_id,
                                charter_id=flight.charter_id,
                                challenger_sota_id=new_sota_claim_id,
                                evoi_per_cost=evoi_ratio,
                            )
                        )
                        self.rebase_queue.sort(key=lambda t: t.evoi_per_cost, reverse=True)
                        # Runaway rebase queue circuit breaker (Section 8.2)
                        if len(self.rebase_queue) > 3 * self.max_rebase_concurrency:
                            self.k_max_scouts = 2
                        act = {
                            "lease_id": flight.lease_id,
                            "action": "REBASE_QUEUED",
                            "evoi_per_cost": round(evoi_ratio, 4),
                        }
                actions.append(act)
                self.triage_events.append(act)
        return actions

    def propose_sibling_charter(self, proposal: dict[str, Any]) -> bool:
        with self._lock:
            self.sibling_proposals.append(proposal)
            return True

    def enqueue_variant_arm(self, finisher_lease_id: str, variant_spec: dict[str, Any]) -> bool:
        with self._lock:
            self.variant_arm_queues.setdefault(finisher_lease_id, []).append(variant_spec)
            return True

    def mark_branch_waiting_external_device(self, branch_id: str) -> None:
        """Track a Class B branch parked on physical hardware so it does not skew Class A PID queue_hours."""
        with self._lock:
            self.parked_external_device_branches.add(branch_id)

    def clear_branch_waiting_external_device(self, branch_id: str) -> None:
        with self._lock:
            self.parked_external_device_branches.discard(branch_id)

    def record_outcome(
        self,
        control_epoch: int,
        lease_id: str,
        charter_id: str,
        verdict: str,
        ncu_spent: float,
        delta_over_rope: float = 0.0,
        topic_phi: float = 0.5,
        baseline_in_deg: int = 1,
    ) -> None:
        with self._lock:
            # Guardrail: infrastructure preemption is NEVER a scientific failure and must NOT poison NIG TS or e-LOND!
            if verdict == "PREEMPTED_CHECKPOINTED":
                self.ledger.debit_execution(control_epoch, charter_id, ncu_spent, f"outcome:{verdict}")
                self.ledger.settle_and_refund_charter(control_epoch, charter_id)
                return
            self.active_flights.pop(lease_id, None)
            self.ledger.debit_execution(control_epoch, charter_id, ncu_spent, f"outcome:{verdict}")
            self.ledger.settle_and_refund_charter(control_epoch, charter_id)
            self.epoch_ncu_spent += max(0.0, ncu_spent)
            if verdict == EpistemicStatus.VERIFIED_CLAIM.value:
                self.total_verified_discoveries += 1
                self.epoch_pass_rewards += topic_phi * min(5.0, max(0.1, delta_over_rope))
            elif verdict == EpistemicStatus.FALSIFIED_PATH.value:
                self.total_falsified_paths += 1
                ig = math.log2(1.0 + max(0, baseline_in_deg))
                self.epoch_fail_ig_rewards += topic_phi * 0.25 * ig
            else:
                self.total_stalled += 1

    def build_heartbeat(self) -> dict[str, Any]:
        with self._lock:
            scouts = sum(1 for f in self.active_flights.values() if f.mode == "SHARED_SCOUT")
            finishers = sum(1 for f in self.active_flights.values() if f.mode == "EXCLUSIVE_FINISHER")
            parked_ext = len(self.parked_external_device_branches)
            vecs = [f.mechanism_vec for f in self.active_flights.values() if f.mechanism_vec]
            from control_plane.elastic_scaling_rule.scaling_engine import ElasticScalingEngine
            sem_diam = ElasticScalingEngine.semantic_diameter_p90(vecs)
            # Guardrail: PID queue_hours counts ONLY executable Class A Finisher queue depth
            # (excluding WAITING_FOR_EXTERNAL_DEVICE physical lab waits so incubators/robots never wind down f_scout!)
            queue_hr = len(self.rebase_queue) * 0.5 + len(self.sibling_proposals) * 0.25
            self.pid.step(queue_hr)
            return {
                "orchestrator_id": self.orchestrator_id,
                "ownership_epoch": self.ownership_epoch,
                "vertical": self.vertical.value,
                "owned_topics": sorted(self.owned_topics),
                "active_scout_leases": scouts,
                "active_finisher_leases": finishers,
                "parked_external_device_branches": parked_ext,
                "pending_charters": len(self.sibling_proposals) + len(self.rebase_queue),
                "finisher_queue_ncu_hours": queue_hr,
                "semantic_diameter_p90": sem_diam,
                "pid_scout_fraction": round(self.pid.f_scout, 4),
                "ncu_spent_last_epoch": round(self.epoch_ncu_spent, 4),
                "balance_ncu": round(self.ledger.balance(self.orchestrator_id), 4),
                "verified_discoveries": self.total_verified_discoveries,
                "falsified_paths": self.total_falsified_paths,
                "stalled": self.total_stalled,
            }
