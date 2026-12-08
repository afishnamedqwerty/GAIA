from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from GAIA_engine.models import DomainVertical, TopicCluster, new_id
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.anti_duplication_engine.sds import SemanticDeduplicationService
from control_plane.category_orchestrators.orchestrator import CategoryOrchestrator
from control_plane.elastic_scaling_rule.scaling_engine import (
    ElasticScalingEngine,
    OrchestratorTopologyState,
)
from control_plane.meta_controller.credit_ledger import CreditQuotaLedger, HumanDirective
from control_plane.meta_controller.potential_field import PriorityPotentialEngine


@dataclass
class NIGPosterior:
    """Conjugate Discounted Normal-Inverse-Gamma posterior for Tier-A Thompson Sampling."""
    mu: float = 0.5
    kappa: float = 1.0
    alpha: float = 2.0
    beta: float = 1.0
    kappa0: float = 0.5
    alpha0: float = 1.5
    beta0: float = 0.5
    gamma_ts: float = 0.92

    def update(self, r_obs: float) -> None:
        kp = max(self.kappa0, self.gamma_ts * self.kappa)
        ap = max(self.alpha0, self.gamma_ts * self.alpha)
        bp = max(self.beta0, self.gamma_ts * self.beta)
        self.kappa = kp + 1.0
        new_mu = (kp * self.mu + r_obs) / (kp + 1.0)
        self.alpha = ap + 0.5
        self.beta = bp + (kp / (2.0 * (kp + 1.0))) * ((r_obs - self.mu) ** 2)
        self.mu = new_mu

    def sample_theta(self, rng: np.random.Generator) -> float:
        # Inv-Gamma(alpha, beta) = 1 / Gamma(alpha, scale=1/beta)
        g_draw = float(rng.gamma(shape=max(0.5, self.alpha), scale=1.0 / max(1e-6, self.beta)))
        sigma2 = 1.0 / max(1e-9, g_draw)
        std = math.sqrt(sigma2 / max(1e-6, self.kappa))
        return float(rng.normal(self.mu, std))


class GlobalMetaController:
    """Global Meta-Controller (GMC) for Subsystem 2 Coasean Control Plane.

    Manages:
      - Asynchronous Human Steering Directives & Priority Potential Field Phi(v, t)
      - Exclusive topic ownership map with ownership_epoch fencing
      - Tier-A Vertical-Stratified Discounted Thompson Sampling + 20% Exploration Floor + e-LOND coupling
      - Spectral Elastic Scaling (split/merge) & explicit operator spin-up of parallel Category Orchestrators
    """

    def __init__(
        self,
        dag: EpistemicDAG,
        layer0: Layer0Lakehouse,
        leases: LeaseManager,
        global_epoch_budget_ncu: float = 1000.0,
        exploration_floor_ratio: float = 0.20,
        softmax_temp: float = 0.75,
        fdr_alpha_lookup: Callable[[DomainVertical], float] | None = None,
        seed: int = 2026,
    ):
        self.dag = dag
        self.layer0 = layer0
        self.leases = leases
        self.global_epoch_budget_ncu = global_epoch_budget_ncu
        self.exploration_floor_ratio = exploration_floor_ratio
        self.softmax_temp = softmax_temp
        self.fdr_alpha_lookup = fdr_alpha_lookup
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()

        self.ledger = CreditQuotaLedger(db_path=dag.db_path)
        self.potential_engine = PriorityPotentialEngine(dag=dag, layer0=layer0)
        self.scaling_engine = ElasticScalingEngine()
        self.sds = SemanticDeduplicationService(
            dag=dag,
            lease_manager=leases,
            ownership_validator=self.validate_topic_ownership,
        )

        self.control_epoch: int = 0
        self.topology_epoch: int = 1
        self.directive_revision: int = 0
        self.directives: dict[str, HumanDirective] = {}
        self.orchestrators: dict[str, CategoryOrchestrator] = {}
        self.topology_states: dict[str, OrchestratorTopologyState] = {}
        self.posteriors: dict[str, NIGPosterior] = {}
        self.topic_ownership: dict[str, tuple[str, int]] = {}
        self.vertical_cost_velocity: dict[DomainVertical, float] = {v: 1.0 for v in DomainVertical}
        self.connected_harnesses: dict[str, dict[str, Any]] = {}
        self._init_cp_db()

    def _cp_connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.dag.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_cp_db(self) -> None:
        with self._lock, self._cp_connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cp_meta_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    control_epoch INTEGER NOT NULL DEFAULT 0,
                    topology_epoch INTEGER NOT NULL DEFAULT 1,
                    directive_revision INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO cp_meta_state (id, control_epoch, topology_epoch, directive_revision) VALUES (1, 0, 1, 0);

                CREATE TABLE IF NOT EXISTS cp_human_directives (
                    directive_id TEXT PRIMARY KEY,
                    operator_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    boost_weight REAL NOT NULL,
                    hard_mute INTEGER NOT NULL DEFAULT 0,
                    half_life_hours INTEGER NOT NULL DEFAULT 0,
                    rationale TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    revoked_at REAL
                );

                CREATE TABLE IF NOT EXISTS cp_orchestrator_registry (
                    orchestrator_id TEXT PRIMARY KEY,
                    vertical TEXT NOT NULL,
                    ownership_epoch INTEGER NOT NULL DEFAULT 1,
                    owned_topics_json TEXT NOT NULL,
                    agent_count_mode TEXT NOT NULL DEFAULT 'dynamic',
                    fixed_agent_count INTEGER NOT NULL DEFAULT 2,
                    nig_mu REAL NOT NULL DEFAULT 0.5,
                    nig_kappa REAL NOT NULL DEFAULT 1.0,
                    nig_alpha REAL NOT NULL DEFAULT 2.0,
                    nig_beta REAL NOT NULL DEFAULT 1.0,
                    pid_scout_fraction REAL NOT NULL DEFAULT 0.30,
                    pid_integral_term REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL
                );
                """
            )
            ms = conn.execute("SELECT * FROM cp_meta_state WHERE id = 1").fetchone()
            if ms:
                self.control_epoch = int(ms["control_epoch"])
                self.topology_epoch = int(ms["topology_epoch"])
                self.directive_revision = int(ms["directive_revision"])
            for r in conn.execute("SELECT * FROM cp_human_directives WHERE revoked_at IS NULL").fetchall():
                d = HumanDirective(
                    directive_id=r["directive_id"],
                    operator_id=r["operator_id"],
                    target_node_id=r["target_node_id"],
                    boost_weight=float(r["boost_weight"]),
                    hard_mute=bool(r["hard_mute"]),
                    half_life_hours=int(r["half_life_hours"]),
                    rationale=r["rationale"],
                    created_at=float(r["created_at"]),
                    revoked_at=r["revoked_at"],
                )
                self.directives[d.directive_id] = d
            for r in conn.execute("SELECT * FROM cp_orchestrator_registry").fetchall():
                oid = r["orchestrator_id"]
                vert = DomainVertical(r["vertical"])
                topics = set(json.loads(r["owned_topics_json"]))
                co = CategoryOrchestrator(
                    orchestrator_id=oid,
                    vertical=vert,
                    dag=self.dag,
                    layer0=self.layer0,
                    leases=self.leases,
                    sds=self.sds,
                    ledger=self.ledger,
                    owned_topics=topics,
                    agent_count_mode=r["agent_count_mode"],
                    fixed_agent_count=int(r["fixed_agent_count"]),
                )
                co.ownership_epoch = int(r["ownership_epoch"])
                co.pid.f_scout = float(r["pid_scout_fraction"])
                co.pid.integral_term = float(r["pid_integral_term"])
                self.orchestrators[oid] = co
                self.topology_states[oid] = OrchestratorTopologyState(
                    orchestrator_id=oid, vertical=vert.value, ownership_epoch=co.ownership_epoch, owned_topics=set(topics)
                )
                self.posteriors[oid] = NIGPosterior(
                    mu=float(r["nig_mu"]), kappa=float(r["nig_kappa"]), alpha=float(r["nig_alpha"]), beta=float(r["nig_beta"])
                )
                for tid in topics:
                    self.topic_ownership[tid] = (oid, co.ownership_epoch)

    def _persist_orchestrator(self, oid: str) -> None:
        co = self.orchestrators.get(oid)
        post = self.posteriors.get(oid)
        if co is None or post is None:
            return
        with self._cp_connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO cp_orchestrator_registry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    oid, co.vertical.value, co.ownership_epoch, json.dumps(sorted(co.owned_topics)),
                    co.agent_count_mode, co.fixed_agent_count, post.mu, post.kappa, post.alpha, post.beta,
                    co.pid.f_scout, co.pid.integral_term, time.time(),
                ),
            )
            conn.execute("COMMIT")

    def _persist_meta_state(self) -> None:
        with self._cp_connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE cp_meta_state SET control_epoch = ?, topology_epoch = ?, directive_revision = ? WHERE id = 1",
                (self.control_epoch, self.topology_epoch, self.directive_revision),
            )
            conn.execute("COMMIT")

    # =========================================================================
    # Ownership & Orchestrator Fleet Management
    # =========================================================================

    def validate_topic_ownership(self, topic_id: str, orchestrator_id: str, ownership_epoch: int) -> bool:
        with self._lock:
            owner = self.topic_ownership.get(topic_id)
            if owner is None:
                return True
            return owner[0] == orchestrator_id and owner[1] == ownership_epoch

    def spawn_orchestrator(
        self,
        vertical: DomainVertical,
        topics: list[str] | None = None,
        orchestrator_id: str | None = None,
        agent_count_mode: str = "dynamic",
        fixed_agent_count: int = 2,
        min_agents: int = 1,
        max_agents: int = 8,
        initial_ncu_grant: float = 150.0,
        transfer_ownership: bool = False,
    ) -> CategoryOrchestrator:
        """Spin up a new Category Orchestrator; explicit transfer_ownership required to take already-owned topics."""
        with self._lock:
            oid = orchestrator_id or new_id(f"co_{vertical.value[:4].lower()}")
            assigned: set[str] = set()
            touched_old: set[str] = set()
            for tid in (topics or []):
                existing_topics = {t.topic_id for t in self.dag.list_topic_clusters()}
                if tid not in existing_topics:
                    self.dag.upsert_topic_cluster(TopicCluster(topic_id=tid, vertical=vertical))
                prev = self.topic_ownership.get(tid)
                if prev and prev[0] in self.orchestrators and prev[0] != oid:
                    if not transfer_ownership:
                        raise ValueError(
                            f"Topic '{tid}' is already owned by orchestrator '{prev[0]}'. "
                            "Pass transfer_ownership=True for an audited ownership transfer."
                        )
                    old_co = self.orchestrators[prev[0]]
                    old_co.owned_topics.discard(tid)
                    self.topology_states[prev[0]].owned_topics.discard(tid)
                    touched_old.add(prev[0])
                new_epoch = (prev[1] + 1) if prev else 1
                self.topic_ownership[tid] = (oid, new_epoch)
                assigned.add(tid)

            co = CategoryOrchestrator(
                orchestrator_id=oid,
                vertical=vertical,
                dag=self.dag,
                layer0=self.layer0,
                leases=self.leases,
                sds=self.sds,
                ledger=self.ledger,
                owned_topics=assigned,
                agent_count_mode=agent_count_mode,
                fixed_agent_count=fixed_agent_count,
                min_agents=min_agents,
                max_agents=max_agents,
            )
            co.ownership_epoch = max((self.topic_ownership[t][1] for t in assigned), default=1)
            self.orchestrators[oid] = co
            self.topology_states[oid] = OrchestratorTopologyState(
                orchestrator_id=oid,
                vertical=vertical.value,
                ownership_epoch=co.ownership_epoch,
                owned_topics=set(assigned),
            )
            self.posteriors[oid] = NIGPosterior()
            if initial_ncu_grant > 0:
                self.ledger.grant_epoch_credits(
                    self.control_epoch, oid, vertical, initial_ncu_grant, is_exploration_floor=True
                )
            for tid in assigned:
                self.dag.upsert_topic_cluster(
                    TopicCluster(topic_id=tid, vertical=vertical, assigned_orchestrator_id=oid)
                )
            self._persist_orchestrator(oid)
            for old_id in touched_old:
                self._persist_orchestrator(old_id)
            return co

    def assign_unowned_topics(self) -> dict[str, str]:
        """Auto-assign any Layer 1 topics lacking an active orchestrator (spawning COs per vertical)."""
        assigned_map: dict[str, str] = {}
        with self._lock:
            for tc in self.dag.list_topic_clusters():
                if tc.topic_id in self.topic_ownership and self.topic_ownership[tc.topic_id][0] in self.orchestrators:
                    continue
                # Find least-loaded CO in same vertical
                same_v = [co for co in self.orchestrators.values() if co.vertical == tc.vertical]
                if same_v:
                    target_co = min(same_v, key=lambda c: len(c.owned_topics))
                    target_co.owned_topics.add(tc.topic_id)
                    self.topology_states[target_co.orchestrator_id].owned_topics.add(tc.topic_id)
                    self.topic_ownership[tc.topic_id] = (target_co.orchestrator_id, target_co.ownership_epoch)
                    tc.assigned_orchestrator_id = target_co.orchestrator_id
                    self.dag.upsert_topic_cluster(tc)
                    assigned_map[tc.topic_id] = target_co.orchestrator_id
                else:
                    co = self.spawn_orchestrator(tc.vertical, topics=[tc.topic_id])
                    assigned_map[tc.topic_id] = co.orchestrator_id
        return assigned_map

    # =========================================================================
    # Human Steering Directives (Non-Blocking Asynchronous Control)
    # =========================================================================

    def upsert_human_directive(
        self,
        target_node_id: str,
        boost_weight: float = 1.0,
        hard_mute: bool = False,
        half_life_hours: int = 0,
        operator_id: str = "human_operator",
        rationale: str = "",
        directive_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            did = directive_id or new_id("dir")
            directive = HumanDirective(
                directive_id=did,
                operator_id=operator_id,
                target_node_id=target_node_id,
                boost_weight=max(0.0, boost_weight),
                hard_mute=hard_mute,
                half_life_hours=half_life_hours,
                rationale=rationale,
            )
            self.directive_revision += 1
            self.directives[did] = directive
            with self._cp_connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT OR REPLACE INTO cp_human_directives VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        did, operator_id, target_node_id, directive.boost_weight,
                        1 if hard_mute else 0, half_life_hours, rationale, directive.created_at, None,
                    ),
                )
                conn.execute("COMMIT")
            self._persist_meta_state()
            potentials = self.potential_engine.compute_potentials(list(self.directives.values()))
            for co in self.orchestrators.values():
                co.topic_phi_map = {t: potentials.get(t, 0.0) for t in co.owned_topics}
                co.directive_revision = self.directive_revision
            return {
                "accepted": True,
                "directive_id": did,
                "directive_revision": self.directive_revision,
                "applied_control_epoch": self.control_epoch,
                "post_push_potential_phi": potentials.get(target_node_id, 0.0),
            }

    # =========================================================================
    # Tier-A Budget Epoch Allocation + Spectral Topology Rebalance
    # =========================================================================

    def _compute_eta_fdr(self, vertical: DomainVertical) -> float:
        """e-LOND Alpha-Wealth Coupling Factor eta_fdr in [0.25, 1.0] (Section 4.2)."""
        alpha_base = 0.01
        alpha_k = alpha_base
        if self.fdr_alpha_lookup is not None:
            try:
                alpha_k = max(1e-12, min(0.5, float(self.fdr_alpha_lookup(vertical))))
            except Exception:
                alpha_k = alpha_base
        ratio = math.log(1.0 / alpha_base) / max(1e-6, math.log(1.0 / alpha_k))
        return float(min(1.0, max(0.25, ratio)))

    def run_control_epoch(self) -> dict[str, Any]:
        """Execute one GMC control epoch: recompute Phi, update NIG posteriors, allocate NCUs, check splits."""
        with self._lock:
            self.control_epoch += 1
            self.assign_unowned_topics()
            potentials = self.potential_engine.compute_potentials(list(self.directives.values()))

            if not self.orchestrators:
                return {"control_epoch": self.control_epoch, "allocations": {}, "splits": []}

            # 1. Update NIG posteriors from realized epoch yield
            for oid, co in self.orchestrators.items():
                psi_v = self.vertical_cost_velocity.get(co.vertical, 1.0)
                r_obs = (psi_v / (co.epoch_ncu_spent + 1.0)) * (co.epoch_pass_rewards + co.epoch_fail_ig_rewards)
                self.posteriors[oid].update(r_obs)
                co.epoch_ncu_spent = 0.0
                co.epoch_pass_rewards = 0.0
                co.epoch_fail_ig_rewards = 0.0

            # 2. Band 1: Hard Vertical Exploration & Floor Band (20% B_total)
            b_floor = self.exploration_floor_ratio * self.global_epoch_budget_ncu
            b_adapt = self.global_epoch_budget_ncu - b_floor
            active_verticals = sorted({co.vertical for co in self.orchestrators.values()}, key=lambda v: v.value)
            b_min_per_v = (b_floor * 0.5) / max(1, len(active_verticals))
            rem_floor = b_floor - b_min_per_v * len(active_verticals)

            vert_phi_sum: dict[DomainVertical, float] = {}
            for v in active_verticals:
                vert_phi_sum[v] = sum(
                    potentials.get(t, 0.1)
                    for co in self.orchestrators.values()
                    if co.vertical == v
                    for t in co.owned_topics
                )
            total_v_phi = sum(vert_phi_sum.values()) or 1.0

            allocations: dict[str, float] = {oid: 0.0 for oid in self.orchestrators}
            for v in active_verticals:
                v_floor = b_min_per_v + rem_floor * (vert_phi_sum[v] / total_v_phi)
                v_cos = [co for co in self.orchestrators.values() if co.vertical == v]
                per_co_floor = v_floor / max(1, len(v_cos))
                for co in v_cos:
                    self.ledger.grant_epoch_credits(
                        self.control_epoch, co.orchestrator_id, v, per_co_floor, is_exploration_floor=True
                    )
                    allocations[co.orchestrator_id] += per_co_floor

            # 3. Band 2: Adaptive Thompson Sampling Exploitation Band with e-LOND Coupling
            scores: dict[str, float] = {}
            for oid, co in self.orchestrators.items():
                theta = self.posteriors[oid].sample_theta(self._rng)
                eta_fdr = self._compute_eta_fdr(co.vertical)
                scores[oid] = eta_fdr * math.exp(min(15.0, max(-15.0, theta / self.softmax_temp)))
            score_sum = sum(scores.values()) or 1.0

            # Enforce per-vertical adaptive cap (50% B_adapt) if >= 2 active verticals (Section 8.2)
            for oid, co in self.orchestrators.items():
                share = b_adapt * (scores[oid] / score_sum)
                if len(active_verticals) >= 2:
                    share = min(share, 0.50 * b_adapt)
                self.ledger.grant_epoch_credits(
                    self.control_epoch, oid, co.vertical, share, is_exploration_floor=False
                )
                allocations[oid] += share
                co.topic_phi_map = {t: potentials.get(t, 0.0) for t in co.owned_topics}

            # 4. Evaluate Coordination Load & Hysteresis for Spectral Splits
            splits_executed: list[dict[str, Any]] = []
            for oid, co in list(self.orchestrators.items()):
                hb = co.build_heartbeat()
                load_j = self.scaling_engine.compute_load(
                    active_leases=hb["active_scout_leases"] + hb["active_finisher_leases"],
                    pending_charters=hb["pending_charters"],
                    semantic_diam_p90=hb["semantic_diameter_p90"],
                )
                topo = self.topology_states[oid]
                cmd = self.scaling_engine.evaluate_hysteresis(topo, load_j)
                if cmd == "SPLIT_READY":
                    split_info = self.execute_zero_downtime_split(oid)
                    if split_info:
                        splits_executed.append(split_info)

            self._persist_meta_state()
            for oid in self.orchestrators:
                self._persist_orchestrator(oid)
            return {
                "control_epoch": self.control_epoch,
                "allocations": {k: round(v, 3) for k, v in allocations.items()},
                "topic_potentials": {k: round(v, 4) for k, v in potentials.items()},
                "oracle_rotations_requested": self.potential_engine.pop_oracle_rotation_requests(),
                "splits": splits_executed,
            }

    def execute_zero_downtime_split(self, source_orch_id: str) -> dict[str, Any] | None:
        """Section 3.3: Shi-Malik Spectral Bisection + Zero-Downtime Ownership Transfer Protocol."""
        with self._lock:
            src_co = self.orchestrators.get(source_orch_id)
            if src_co is None or len(src_co.owned_topics) < 2:
                return None

            topics = sorted(src_co.owned_topics)
            # Compute topic centroids from Layer 1 claims
            centroids: dict[str, list[float]] = {}
            contracts_by_topic: dict[str, set[str]] = {}
            for tid in topics:
                tclaims = self.dag.list_claims(topic_id=tid)
                contracts_by_topic[tid] = {c.contract_id for c in tclaims}
                if tclaims:
                    mean_v = np.mean([c.bottleneck_vec for c in tclaims], axis=0)
                    centroids[tid] = mean_v.tolist()

            plan = self.scaling_engine.compute_shi_malik_bisection(
                orchestrator_id=source_orch_id,
                topics=topics,
                topic_contracts=contracts_by_topic,
                topic_centroids=centroids,
            )
            if not plan.transfer_topics:
                return None

            # Step 1: Freeze issuance on transferred topics
            self.topology_epoch += 1
            src_co.frozen_topics.update(plan.transfer_topics)

            # Step 2: Spawn sibling orchestrator & atomic ownership CAS + credit split
            sibling = self.spawn_orchestrator(
                vertical=src_co.vertical,
                topics=plan.transfer_topics,
                agent_count_mode=src_co.agent_count_mode,
                fixed_agent_count=src_co.fixed_agent_count,
                min_agents=src_co.min_agents,
                max_agents=src_co.max_agents,
                initial_ncu_grant=0.0,
                transfer_ownership=True,
            )
            frac = len(plan.transfer_topics) / max(1, len(topics))
            transferred_ncu = self.ledger.transfer_on_split(
                self.control_epoch, source_orch_id, sibling.orchestrator_id, src_co.vertical, frac
            )
            src_co.frozen_topics.difference_update(plan.transfer_topics)
            self.topology_states[source_orch_id].state = "NOMINAL"
            self.topology_states[source_orch_id].high_load_ticks = 0

            return {
                "topology_epoch": self.topology_epoch,
                "source_orchestrator": source_orch_id,
                "new_orchestrator": sibling.orchestrator_id,
                "kept_topics": plan.keep_topics,
                "transferred_topics": plan.transfer_topics,
                "transferred_ncu": round(transferred_ncu, 3),
                "normalized_cut": plan.normalized_cut,
            }

    def register_harness_node(
        self,
        harness_id: str,
        endpoint_url: str,
        verticals: list[str],
        trust_tier: str = "UNTRUSTED_WORKER",
        public_key_hex: str = "",
        signer_key_id: str = "",
        evidence_modes: dict[str, str] | None = None,
        ttl_s: float = 90.0,
    ) -> dict[str, Any]:
        """Capability-indexed Executor Fleet Registry (supports heterogeneous multi-machine routing & verifier isolation)."""
        now = time.time()
        with self._lock:
            self.connected_harnesses[harness_id] = {
                "harness_id": harness_id,
                "endpoint_url": endpoint_url,
                "verticals": sorted(set(verticals)),
                "trust_tier": trust_tier,
                "public_key_hex": public_key_hex,
                "signer_key_id": signer_key_id,
                "evidence_modes": dict(evidence_modes or {}),
                "last_heartbeat": now,
                "expires_at": now + ttl_s,
                "status": "CONNECTED",
            }
            return self.connected_harnesses[harness_id]

    def select_harness_for_job(
        self,
        vertical: str,
        trust_tier: str = "UNTRUSTED_WORKER",
        require_measured: bool = False,
    ) -> dict[str, Any] | None:
        """Select a live, non-expired enrolled harness matching (vertical, trust_tier[, MEASURED_REAL])."""
        now = time.time()
        with self._lock:
            candidates = [
                h for h in self.connected_harnesses.values()
                if h.get("expires_at", 0.0) > now
                and h.get("trust_tier", "UNTRUSTED_WORKER") == trust_tier
                and vertical in h.get("verticals", [])
                and (
                    not require_measured
                    or h.get("evidence_modes", {}).get(vertical) == "MEASURED_REAL"
                )
            ]
            if not candidates:
                return None
            # Prefer MEASURED_REAL over SIMULATION_FIXTURE, then freshest heartbeat
            candidates.sort(
                key=lambda h: (
                    1 if h.get("evidence_modes", {}).get(vertical) == "MEASURED_REAL" else 0,
                    h.get("last_heartbeat", 0.0),
                ),
                reverse=True,
            )
            return candidates[0]

    def cluster_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "control_epoch": self.control_epoch,
                "topology_epoch": self.topology_epoch,
                "orchestrator_count": len(self.orchestrators),
                "orchestrators": {oid: co.build_heartbeat() for oid, co in self.orchestrators.items()},
                "active_directives": len([d for d in self.directives.values() if d.revoked_at is None]),
                "connected_harnesses": dict(self.connected_harnesses),
                "sds_metrics": {
                    "total_evaluated": self.sds.total_evaluated,
                    "tier_counts": dict(self.sds.tier_counts),
                    "dedup_kills": self.sds.dedup_kills,
                    "variant_merges": self.sds.variant_merges,
                },
                "dag_summary": self.dag.summary_stats(),
                "lease_stats": self.leases.snapshot_stats(),
            }
