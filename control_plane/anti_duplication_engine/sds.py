from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from GAIA_engine.models import (
    ClaimRecord,
    DomainVertical,
    EpistemicStatus,
    LeaseError,
    canonical_json_bytes,
    cosine_similarity,
    new_id,
)
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager


class DedupVerdict(str, Enum):
    ALLOW_ORTHOGONAL = "ALLOW_ORTHOGONAL"
    ALLOW_REOPEN = "ALLOW_REOPEN"
    DEDUP_KILL = "DEDUP_KILL"
    MERGE_VARIANT = "MERGE_VARIANT"
    REJECT_STALE_OWNERSHIP = "REJECT_STALE_OWNERSHIP"
    REJECT_ORACLE_CYCLE = "REJECT_ORACLE_CYCLE"
    REJECT_ORACLE_EXHAUSTED = "REJECT_ORACLE_EXHAUSTED"


@dataclass
class LeaseProposal:
    orchestrator_id: str
    ownership_epoch: int
    topic_id: str
    vertical: DomainVertical
    requested_mode: str  # SHARED_SCOUT | EXCLUSIVE_FINISHER | REOPEN_LEASE
    target_baseline_claim_id: str
    evaluation_contract_id: str
    dag_epoch_read: int
    bottleneck_vec: list[float]
    mechanism_vec: list[float]
    mechanism_spec: dict[str, Any]
    active_assumption_hashes: frozenset[str]
    charter_id: str = field(default_factory=lambda: new_id("chr"))
    candidate_artifact_hash: str | None = None
    reopen_witness_claim_id: str | None = None
    mechanism_canonical_key: str | None = None
    k_max_scouts: int = 8


@dataclass
class LeaseDecision:
    verdict: DedupVerdict
    resolved_at_tier: int
    lease_id: str | None = None
    lease_key: str | None = None
    fencing_token: int = 0
    colliding_entity_id: str | None = None
    adjudicator_rationale: str = ""


@dataclass
class _PendingIntent:
    proposal_id: str
    vertical: DomainVertical
    canonical_key: str
    lease_id: str
    mode: str
    target_baseline_id: str
    contract_id: str
    bottleneck_vec: list[float]
    mechanism_vec: list[float]
    mechanism_spec: dict[str, Any]
    assumptions: frozenset[str]
    created_at: float


class SemanticDeduplicationService:
    """3-Tier Semantic Anti-Duplication Engine (SDS) with Linearizable Bucket Locking (Subsystem 2 Section 5).

    Eliminates TOCTOU races via:
      - IVF Coarse Centroid Quantizer (top-2 nearest centroids) + sorted etcd bucket locks
      - Pending-Intent Ring Buffer (120s HNSW lag immunity)
      - Tier 1: Exact Structural Key (Canonical Structural Normal Form + BLAKE2b)
      - Tier 2: Dual-Space Vector Index (Index M theta_m=0.82, Index B theta_b=0.85) + Assumption-Relaxation Bypass
      - Tier 3: Causal/AST Structural Adjudicator (DEDUP_KILL | MERGE_VARIANT | ALLOW_ORTHOGONAL | ALLOW_REOPEN)
    """

    def __init__(
        self,
        dag: EpistemicDAG,
        lease_manager: LeaseManager,
        ownership_validator: Callable[[str, str, int], bool] | None = None,
        theta_m: float = 0.82,
        theta_b: float = 0.85,
        num_ivf_centroids: int = 256,
        ring_buffer_ttl_s: float = 120.0,
    ):
        self.dag = dag
        self.leases = lease_manager
        self.ownership_validator = ownership_validator
        self.theta_m = theta_m
        self.theta_b = theta_b
        self.num_ivf_centroids = num_ivf_centroids
        self.ring_buffer_ttl_s = ring_buffer_ttl_s
        self._lock = threading.RLock()
        self._pending_ring: deque[_PendingIntent] = deque(maxlen=4096)
        self._active_by_key: dict[str, _PendingIntent] = {}
        # Deterministic spherical coarse IVF centroids in R^1536 (concatenated [b; m])
        rng = np.random.default_rng(20260919)
        raw_c = rng.standard_normal((num_ivf_centroids, 1536))
        self._centroids = raw_c / np.linalg.norm(raw_c, axis=1, keepdims=True)
        # Metrics
        self.total_evaluated = 0
        self.tier_counts = {1: 0, 2: 0, 3: 0}
        self.dedup_kills = 0
        self.variant_merges = 0

    @staticmethod
    def compute_tier1_canonical_key(
        target_baseline_id: str,
        contract_id: str,
        mechanism_spec: dict[str, Any],
        active_assumptions: frozenset[str],
    ) -> str:
        """Canonical Structural Normal Form + BLAKE2b digest (Tier 1)."""
        ast_targets = sorted(str(x).strip() for x in mechanism_spec.get("ast_targets", []))
        ops = sorted(str(x).strip() for x in mechanism_spec.get("expected_components", []))
        canonical_op = " ".join(str(mechanism_spec.get("canonical_op_summary") or mechanism_spec.get("causal_hypothesis", "")).lower().split())
        norm_form = {
            "baseline": target_baseline_id,
            "contract": contract_id,
            "ast_targets": ast_targets,
            "ops": ops,
            "canonical_op": canonical_op,
            "assumptions": sorted(active_assumptions),
        }
        return hashlib.blake2b(canonical_json_bytes(norm_form), digest_size=32).hexdigest()

    def _top2_ivf_centroids(self, b_vec: Sequence[float], m_vec: Sequence[float]) -> list[int]:
        vb = np.asarray(b_vec, dtype=np.float64)
        vm = np.asarray(m_vec, dtype=np.float64)
        if vb.shape[0] != 768:
            vb = np.resize(vb, 768)
        if vm.shape[0] != 768:
            vm = np.resize(vm, 768)
        concat = np.concatenate([vb, vm])
        norm = float(np.linalg.norm(concat))
        if norm > 1e-12:
            concat = concat / norm
        sims = self._centroids @ concat
        top2 = np.argpartition(sims, -2)[-2:]
        return sorted(int(i) for i in top2)

    def _prune_ring_buffer(self) -> None:
        cutoff = time.time() - self.ring_buffer_ttl_s
        while self._pending_ring and self._pending_ring[0].created_at < cutoff:
            old = self._pending_ring.popleft()
            if self._active_by_key.get(old.canonical_key) is old:
                del self._active_by_key[old.canonical_key]

    def evaluate_and_acquire_lease(self, prop: LeaseProposal) -> LeaseDecision:
        """Atomic two-phase check + coarse bucket lock + Tier 1-3 adjudication + etcd lease grant."""
        self.total_evaluated += 1

        # 0. Pre-flight Ownership, Oracle Independence & Holdout Budget Guards
        if self.ownership_validator is not None:
            if not self.ownership_validator(prop.topic_id, prop.orchestrator_id, prop.ownership_epoch):
                return LeaseDecision(
                    verdict=DedupVerdict.REJECT_STALE_OWNERSHIP,
                    resolved_at_tier=1,
                    adjudicator_rationale="ERR_STALE_OWNERSHIP_EPOCH",
                )

        if prop.candidate_artifact_hash:
            if not self.dag.assert_oracle_independence(prop.candidate_artifact_hash, prop.evaluation_contract_id):
                return LeaseDecision(
                    verdict=DedupVerdict.REJECT_ORACLE_CYCLE,
                    resolved_at_tier=1,
                    adjudicator_rationale="Candidate artifact shares epistemic ancestry with contract oracle",
                )

        contract = self.dag.get_contract(prop.evaluation_contract_id)
        if contract is not None:
            if contract.contract_status != "ACTIVE" or contract.holdout_queries_used >= contract.holdout_query_budget:
                return LeaseDecision(
                    verdict=DedupVerdict.REJECT_ORACLE_EXHAUSTED,
                    resolved_at_tier=1,
                    adjudicator_rationale="Sealed holdout query budget exhausted",
                )

        k1 = prop.mechanism_canonical_key or self.compute_tier1_canonical_key(
            prop.target_baseline_claim_id,
            prop.evaluation_contract_id,
            prop.mechanism_spec,
            prop.active_assumption_hashes,
        )

        # Acquire sorted coarse IVF centroid provisional reservation locks
        centroids = self._top2_ivf_centroids(prop.bottleneck_vec, prop.mechanism_vec)
        prop_id = prop.charter_id
        acquired_bucket = False
        for _ in range(10):
            if self.leases.acquire_bucket_locks(prop.vertical.value, centroids, prop_id, ttl_s=5.0):
                acquired_bucket = True
                break
            time.sleep(0.01)

        if not acquired_bucket:
            return LeaseDecision(
                verdict=DedupVerdict.DEDUP_KILL,
                resolved_at_tier=1,
                adjudicator_rationale="Bucket lock contention retry exhausted",
            )

        try:
            with self._lock:
                self._prune_ring_buffer()

                # ---------------- TIER 1: Exact Structural Key (<5ms) ----------------
                active_hit = self._active_by_key.get(k1)
                if active_hit is not None:
                    self.tier_counts[1] += 1
                    self.dedup_kills += 1
                    return LeaseDecision(
                        verdict=DedupVerdict.DEDUP_KILL,
                        resolved_at_tier=1,
                        colliding_entity_id=active_hit.lease_id,
                        adjudicator_rationale="Tier-1 exact key collision with active in-flight lease",
                    )

                db_hit = self.dag.find_claim_by_canonical_key(k1)
                if db_hit is not None:
                    self.tier_counts[1] += 1
                    if db_hit.status == EpistemicStatus.VERIFIED_CLAIM:
                        self.dedup_kills += 1
                        return LeaseDecision(
                            verdict=DedupVerdict.DEDUP_KILL,
                            resolved_at_tier=1,
                            colliding_entity_id=db_hit.claim_id,
                            adjudicator_rationale="Tier-1 exact key already VERIFIED_CLAIM",
                        )
                    if db_hit.status == EpistemicStatus.FALSIFIED_PATH:
                        if prop.reopen_witness_claim_id and self.dag.verify_reopen_witness(
                            db_hit.claim_id, prop.reopen_witness_claim_id
                        ):
                            return self._grant_lease(prop, k1, DedupVerdict.ALLOW_REOPEN, 1, db_hit.claim_id)
                        self.dedup_kills += 1
                        return LeaseDecision(
                            verdict=DedupVerdict.DEDUP_KILL,
                            resolved_at_tier=1,
                            colliding_entity_id=db_hit.claim_id,
                            adjudicator_rationale="Tier-1 exact key matches FALSIFIED_PATH without valid reopen witness",
                        )

                # ---------------- TIER 2: Dual-Space Vector Index (<50ms) ----------------
                collisions: list[tuple[float, dict[str, Any]]] = []

                # Scan Pending-Intent Ring Buffer (eliminates HNSW indexing lag)
                for intent in self._pending_ring:
                    if intent.vertical != prop.vertical:
                        continue
                    sim_m = cosine_similarity(prop.mechanism_vec, intent.mechanism_vec)
                    if sim_m >= self.theta_m:
                        sim_b = cosine_similarity(prop.bottleneck_vec, intent.bottleneck_vec)
                        if sim_b >= self.theta_b:
                            collisions.append(
                                (
                                    sim_m * sim_b,
                                    {
                                        "entity_id": intent.lease_id,
                                        "kind": "ACTIVE_LEASE",
                                        "mode": intent.mode,
                                        "status": "ACTIVE",
                                        "mechanism_spec": intent.mechanism_spec,
                                        "assumptions": intent.assumptions,
                                        "sim_m": sim_m,
                                        "sim_b": sim_b,
                                        "assumption_shifted": False,
                                    },
                                )
                            )

                # Scan Layer 1 claims in same vertical
                for cl in self.dag.list_claims(vertical=prop.vertical):
                    if cl.status in (EpistemicStatus.EXTERNAL_UNREPRODUCED, EpistemicStatus.RETRACTED):
                        continue
                    sim_m = cosine_similarity(prop.mechanism_vec, cl.mechanism_vec)
                    if sim_m < self.theta_m:
                        continue
                    sim_b = cosine_similarity(prop.bottleneck_vec, cl.bottleneck_vec)
                    if sim_b < self.theta_b:
                        continue
                    assumption_shifted = False
                    if cl.status == EpistemicStatus.FALSIFIED_PATH:
                        # Assumption-Relaxation Bypass
                        if not set(cl.assumption_hashes).issubset(prop.active_assumption_hashes):
                            assumption_shifted = True
                    collisions.append(
                        (
                            sim_m * sim_b,
                            {
                                "entity_id": cl.claim_id,
                                "kind": "DAG_CLAIM",
                                "mode": "CLAIM",
                                "status": cl.status.value,
                                "mechanism_spec": cl.mechanism_spec,
                                "assumptions": frozenset(cl.assumption_hashes),
                                "sim_m": sim_m,
                                "sim_b": sim_b,
                                "assumption_shifted": assumption_shifted,
                            },
                        )
                    )

                if not collisions:
                    self.tier_counts[2] += 1
                    return self._grant_lease(prop, k1, DedupVerdict.ALLOW_ORTHOGONAL, 2)

                # ---------------- TIER 3: Causal/AST Structural Adjudicator ----------------
                self.tier_counts[3] += 1
                collisions.sort(key=lambda item: item[0], reverse=True)
                top5 = [c for _, c in collisions[:5]]
                verdict, hit_id, rationale = self._tier3_adjudicate(prop, top5)

                if verdict in (DedupVerdict.ALLOW_ORTHOGONAL, DedupVerdict.ALLOW_REOPEN):
                    return self._grant_lease(prop, k1, verdict, 3, hit_id, rationale)
                if verdict == DedupVerdict.DEDUP_KILL:
                    self.dedup_kills += 1
                elif verdict == DedupVerdict.MERGE_VARIANT:
                    self.variant_merges += 1
                return LeaseDecision(
                    verdict=verdict,
                    resolved_at_tier=3,
                    colliding_entity_id=hit_id,
                    adjudicator_rationale=rationale,
                )
        finally:
            self.leases.release_bucket_locks(prop.vertical.value, centroids, prop_id)

    def _tier3_adjudicate(
        self, prop: LeaseProposal, top_collisions: list[dict[str, Any]]
    ) -> tuple[DedupVerdict, str | None, str]:
        """Deterministic Causal/AST Structural Adjudicator."""
        cand_targets = set(prop.mechanism_spec.get("ast_targets", []))
        cand_comps = set(prop.mechanism_spec.get("expected_components", []))
        cand_hparams = dict(prop.mechanism_spec.get("hyperparameters", {}))

        for hit in top_collisions:
            if hit["assumption_shifted"]:
                # Candidate relaxes a governing assumption of a prior FALSIFIED_PATH
                continue

            hit_spec = hit["mechanism_spec"]
            hit_targets = set(hit_spec.get("ast_targets", []))
            hit_comps = set(hit_spec.get("expected_components", []))
            hit_hparams = dict(hit_spec.get("hyperparameters", {}))

            # Distinct AST/component subsystems -> orthogonal mechanism!
            if cand_targets and hit_targets and (cand_targets & hit_targets) == set():
                continue

            comp_union = cand_comps | hit_comps
            comp_jaccard = (len(cand_comps & hit_comps) / len(comp_union)) if comp_union else 1.0

            if hit["status"] == EpistemicStatus.FALSIFIED_PATH.value:
                if prop.reopen_witness_claim_id and self.dag.verify_reopen_witness(
                    hit["entity_id"], prop.reopen_witness_claim_id
                ):
                    return (
                        DedupVerdict.ALLOW_REOPEN,
                        hit["entity_id"],
                        "Tier-3 confirmed newer witness invalidates prior failure precondition",
                    )
                if comp_jaccard >= 0.70 or hit["sim_m"] >= 0.90:
                    return (
                        DedupVerdict.DEDUP_KILL,
                        hit["entity_id"],
                        f"Tier-3 equivalent intervention to valid FALSIFIED_PATH (sim_m={hit['sim_m']:.3f})",
                    )

            if hit["kind"] == "ACTIVE_LEASE" and hit["mode"] == "EXCLUSIVE_FINISHER":
                # Same core mechanism, different hyperparameter regime -> MERGE_VARIANT
                if cand_hparams != hit_hparams and comp_jaccard >= 0.60:
                    return (
                        DedupVerdict.MERGE_VARIANT,
                        hit["entity_id"],
                        "Tier-3 same core mechanism with distinct hyperparameter arm; route to owning Finisher",
                    )
                return (
                    DedupVerdict.DEDUP_KILL,
                    hit["entity_id"],
                    f"Tier-3 duplicates active EXCLUSIVE_FINISHER (sim_m={hit['sim_m']:.3f})",
                )

            if comp_jaccard >= 0.75 or (hit["sim_m"] >= 0.92 and hit["sim_b"] >= 0.90):
                return (
                    DedupVerdict.DEDUP_KILL,
                    hit["entity_id"],
                    f"Tier-3 causal equivalence detected (sim_m={hit['sim_m']:.3f}, comp_jacc={comp_jaccard:.2f})",
                )

        return (
            DedupVerdict.ALLOW_ORTHOGONAL,
            None,
            "Tier-3 verified distinct causal variables or relaxed assumptions",
        )

    def _grant_lease(
        self,
        prop: LeaseProposal,
        k1: str,
        verdict: DedupVerdict,
        tier: int,
        reopen_target_id: str | None = None,
        rationale: str = "",
    ) -> LeaseDecision:
        try:
            if verdict == DedupVerdict.ALLOW_REOPEN and reopen_target_id and prop.reopen_witness_claim_id:
                grant = self.leases.acquire_reopen_lease(
                    reopen_target_id, prop.reopen_witness_claim_id, prop.charter_id
                )
            elif prop.requested_mode == "EXCLUSIVE_FINISHER":
                grant = self.leases.acquire_finisher_lease(
                    prop.target_baseline_claim_id,
                    prop.evaluation_contract_id,
                    k1,
                    prop.charter_id,
                )
            else:
                grant = self.leases.acquire_scout_lease(
                    prop.target_baseline_claim_id,
                    prop.evaluation_contract_id,
                    prop.charter_id,
                    k_max=prop.k_max_scouts,
                )
        except LeaseError as exc:
            return LeaseDecision(
                verdict=DedupVerdict.DEDUP_KILL,
                resolved_at_tier=tier,
                adjudicator_rationale=f"Lease acquisition denied: {exc}",
            )

        intent = _PendingIntent(
            proposal_id=prop.charter_id,
            vertical=prop.vertical,
            canonical_key=k1,
            lease_id=grant.lease_id,
            mode=grant.mode,
            target_baseline_id=prop.target_baseline_claim_id,
            contract_id=prop.evaluation_contract_id,
            bottleneck_vec=list(prop.bottleneck_vec),
            mechanism_vec=list(prop.mechanism_vec),
            mechanism_spec=dict(prop.mechanism_spec),
            assumptions=prop.active_assumption_hashes,
            created_at=time.time(),
        )
        self._pending_ring.append(intent)
        self._active_by_key[k1] = intent
        return LeaseDecision(
            verdict=verdict,
            resolved_at_tier=tier,
            lease_id=grant.lease_id,
            lease_key=grant.lease_key,
            fencing_token=grant.fencing_token,
            colliding_entity_id=reopen_target_id,
            adjudicator_rationale=rationale or f"Approved at Tier {tier}",
        )

    def release_intent(self, lease_id: str, fencing_token: int) -> None:
        with self._lock:
            self.leases.release_lease(lease_id, fencing_token)
            for k, v in list(self._active_by_key.items()):
                if v.lease_id == lease_id:
                    del self._active_by_key[k]
