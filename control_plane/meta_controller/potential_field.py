from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

import numpy as np

from GAIA_engine.models import DomainVertical, EdgeKind, EpistemicStatus
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from control_plane.meta_controller.credit_ledger import HumanDirective


class DynamicForwardPushPPR:
    """Andersen-Chung-Lang Incremental Forward-Push Personalized PageRank (Subsystem 2 Section 2.1).

    Maintains p + PPR(r) = p*_human over composite frontier graph W_t:
      W_t(u, v) = w_cite * A_cite + w_derive * A_derive + w_analog * A_analog
    """

    def __init__(
        self,
        alpha_tp: float = 0.20,
        eps_push: float = 1e-6,
        w_cite: float = 0.35,
        w_derive: float = 0.50,
        w_analog: float = 0.15,
    ):
        self.alpha_tp = alpha_tp
        self.eps_push = eps_push
        self.w_cite = w_cite
        self.w_derive = w_derive
        self.w_analog = w_analog
        self.adj: dict[str, dict[str, float]] = {}
        self.out_deg: dict[str, float] = {}
        self.p: dict[str, float] = {}
        self.r: dict[str, float] = {}

    def add_node(self, node_id: str) -> None:
        if node_id not in self.adj:
            self.adj[node_id] = {}
            self.out_deg[node_id] = 0.0
            self.p.setdefault(node_id, 0.0)
            self.r.setdefault(node_id, 0.0)

    def add_weighted_edge(self, u: str, v: str, weight: float) -> None:
        self.add_node(u)
        self.add_node(v)
        prev = self.adj[u].get(v, 0.0)
        self.adj[u][v] = prev + weight
        self.out_deg[u] += weight

    def recompute_from_preference(self, h_vec: dict[str, float]) -> dict[str, float]:
        """Run forward-push from normalized human preference vector h_tilde."""
        for u in list(self.adj.keys()):
            self.p[u] = 0.0
            self.r[u] = 0.0
        for u in h_vec:
            self.add_node(u)

        total_h = sum(max(0.0, val) for val in h_vec.values())
        if total_h <= 1e-12:
            # Uniform prior across known nodes if no human boosts set yet
            n = max(1, len(self.adj))
            for u in self.adj:
                self.r[u] = 1.0 / n
        else:
            for u, val in h_vec.items():
                if val > 0.0:
                    self.r[u] = val / total_h

        self._run_push_loop()
        return dict(self.p)

    def apply_delta(self, node_id: str, delta_r: float) -> dict[str, float]:
        """Incremental local push when a human tweaks a single boost slider."""
        self.add_node(node_id)
        self.r[node_id] = self.r.get(node_id, 0.0) + delta_r
        self._run_push_loop()
        return dict(self.p)

    def _run_push_loop(self, max_pushes: int = 50_000) -> int:
        q: deque[str] = deque()
        in_q: set[str] = set()
        for u, rv in self.r.items():
            deg = max(1.0, self.out_deg.get(u, 0.0))
            if abs(rv) / deg > self.eps_push:
                q.append(u)
                in_q.add(u)

        pushes = 0
        while q and pushes < max_pushes:
            u = q.popleft()
            in_q.discard(u)
            ru = self.r.get(u, 0.0)
            deg = self.out_deg.get(u, 0.0)
            eff_deg = max(1.0, deg)
            if abs(ru) / eff_deg <= self.eps_push:
                continue
            pushes += 1
            self.p[u] = self.p.get(u, 0.0) + self.alpha_tp * ru
            rem = (1.0 - self.alpha_tp) * ru
            self.r[u] = 0.0
            if deg > 0.0:
                for v, w in self.adj[u].items():
                    self.r[v] = self.r.get(v, 0.0) + rem * (w / deg)
                    v_deg = max(1.0, self.out_deg.get(v, 0.0))
                    if abs(self.r[v]) / v_deg > self.eps_push and v not in in_q:
                        q.append(v)
                        in_q.add(v)
            else:
                # Dangling node absorbs remaining mass into self teleportation
                self.p[u] += rem
        return pushes


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _mad_normalize(values: dict[str, float]) -> dict[str, float]:
    """Robust per-vertical MAD + logistic squashing into (0, 1)."""
    if not values:
        return {}
    arr = np.asarray(list(values.values()), dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad + 1e-6
    return {k: _sigmoid((v - med) / scale) for k, v in values.items()}


class PriorityPotentialEngine:
    """Computes temporally damped Priority Potential Field Phi(v, t) across TopicClusters."""

    def __init__(
        self,
        dag: EpistemicDAG,
        layer0: Layer0Lakehouse | None = None,
        lambdas: tuple[float, float, float, float] = (0.45, 0.25, 0.20, 0.30),
        gamma_phi: float = 0.35,
        tau_mom_s: float = 86400.0 * 7,
        tau_sat_s: float = 86400.0 * 14,
        kappa_sat: float = 0.45,
    ):
        self.dag = dag
        self.layer0 = layer0
        self.lambda1, self.lambda2, self.lambda3, self.lambda4 = lambdas
        self.gamma_phi = gamma_phi
        self.tau_mom_s = tau_mom_s
        self.tau_sat_s = tau_sat_s
        self.kappa_sat = kappa_sat
        self.ppr = DynamicForwardPushPPR()
        self._prev_phi: dict[str, float] = {}
        self._oracle_rotation_requests: set[str] = set()

    def _rebuild_frontier_graph(self) -> None:
        self.ppr = DynamicForwardPushPPR()
        topics = self.dag.list_topic_clusters()
        for t in topics:
            self.ppr.add_node(t.topic_id)
            if t.parent_topic_id:
                self.ppr.add_weighted_edge(t.parent_topic_id, t.topic_id, self.ppr.w_derive)
                self.ppr.add_weighted_edge(t.topic_id, t.parent_topic_id, self.ppr.w_cite)

        claim_topic: dict[str, str] = {}
        for cl in self.dag.list_claims():
            claim_topic[cl.claim_id] = cl.topic_id

        for edge in self.dag.list_edges():
            u = claim_topic.get(edge.src_claim_id)
            v = claim_topic.get(edge.dst_claim_id)
            if u and v and u != v:
                w = self.ppr.w_analog if edge.kind == EdgeKind.ANALOGOUS_TO else self.ppr.w_derive
                self.ppr.add_weighted_edge(u, v, w)

        if self.layer0 is not None:
            for work in self.layer0.list_works():
                src_t = work.openalex_topic_id
                for dst_wid, _ in self.layer0.csr.out_neighbors(work.canonical_work_id):
                    dst_w = self.layer0.get_work(dst_wid)
                    if dst_w and dst_w.openalex_topic_id != src_t:
                        self.ppr.add_weighted_edge(src_t, dst_w.openalex_topic_id, self.ppr.w_cite)

    def compute_potentials(
        self,
        directives: list[HumanDirective],
        now: float | None = None,
    ) -> dict[str, float]:
        ts = now if now is not None else time.time()
        self._rebuild_frontier_graph()
        topics = self.dag.list_topic_clusters()
        if not topics:
            return {}

        # Aggregate human boost weights & mute masks
        h_vec: dict[str, float] = {}
        mute_mask: dict[str, int] = {}
        for t in topics:
            h_vec[t.topic_id] = max(0.0, t.human_boost_weight)
            mute_mask[t.topic_id] = t.human_mute_mask
        for d in directives:
            if d.revoked_at is not None:
                continue
            if d.hard_mute:
                mute_mask[d.target_node_id] = 0
                h_vec[d.target_node_id] = 0.0
            else:
                h_vec[d.target_node_id] = h_vec.get(d.target_node_id, 0.0) + d.effective_boost(ts)

        p_human = self.ppr.recompute_from_preference(h_vec)

        # Gather per-topic U(v,t), M(v,t), S(v,t), omega_oracle(v,t)
        all_claims = self.dag.list_claims()
        claims_by_topic: dict[str, list[Any]] = {}
        for c in all_claims:
            claims_by_topic.setdefault(c.topic_id, []).append(c)

        in_edges_count: dict[str, int] = {}
        invalidated_falsified: set[str] = set()
        for e in self.dag.list_edges():
            in_edges_count[e.dst_claim_id] = in_edges_count.get(e.dst_claim_id, 0) + 1
            if e.kind == EdgeKind.INVALIDATED_BY:
                invalidated_falsified.add(e.src_claim_id)

        raw_u_by_vert: dict[DomainVertical, dict[str, float]] = {}
        raw_m_by_vert: dict[DomainVertical, dict[str, float]] = {}
        raw_p_by_vert: dict[DomainVertical, dict[str, float]] = {}
        sat_map: dict[str, float] = {}
        omega_map: dict[str, float] = {}

        for t in topics:
            tclaims = claims_by_topic.get(t.topic_id, [])
            # Epistemic Uncertainty U(v, t)
            u_val = 0.0
            unsolved = 0
            for c in tclaims:
                if c.status == EpistemicStatus.OPEN_CONJECTURE:
                    cs_lo = float(c.statistics.get("cs_lo", c.statistics.get("cs_lower", 0.0)))
                    cs_hi = float(c.statistics.get("cs_hi", c.statistics.get("cs_upper", 0.1)))
                    contract = self.dag.get_contract(c.contract_id)
                    d_min = max(1e-4, contract.rope_delta_min if contract else 0.02)
                    deg = max(1, in_edges_count.get(c.claim_id, 1))
                    u_val += ((cs_hi - cs_lo) / (2.0 * d_min)) * math.sqrt(deg)
                elif c.status in (EpistemicStatus.EXTERNAL_UNREPRODUCED, EpistemicStatus.VERIFIED_CLAIM):
                    unsolved += 1
            u_val += 0.35 * unsolved

            # Breakthrough Momentum M(v, t)
            m_val = 0.0
            for c in tclaims:
                if c.status == EpistemicStatus.VERIFIED_CLAIM:
                    delta_hat = float(c.statistics.get("mean_delta", c.statistics.get("baseline_mean", 0.02)))
                    contract = self.dag.get_contract(c.contract_id)
                    d_min = max(1e-4, contract.rope_delta_min if contract else 0.02)
                    age_s = max(0.0, float(c.statistics.get("age_s", 0.0)))
                    m_val += math.exp(-age_s / self.tau_mom_s) * max(0.0, delta_hat / d_min)
            if self.layer0 is not None:
                l0_count = len(self.layer0.list_works(topic_id=t.topic_id))
                m_val += 0.25 * math.log1p(l0_count)

            # Assumption-Scoped Saturation S(v, t)
            fail_sum = 0.0
            for c in tclaims:
                if c.status == EpistemicStatus.FALSIFIED_PATH and c.claim_id not in invalidated_falsified:
                    age_s = max(0.0, float(c.statistics.get("age_s", 0.0)))
                    fail_sum += math.exp(-age_s / self.tau_sat_s)
            sat_map[t.topic_id] = 1.0 - math.exp(-self.kappa_sat * fail_sum)

            # Holdout-Capacity Attenuation omega_oracle(v, t)
            contract_ids = {c.contract_id for c in tclaims}
            rho_q = 1.0
            if contract_ids:
                fracs: list[float] = []
                for cid in contract_ids:
                    ctr = self.dag.get_contract(cid)
                    if ctr and ctr.holdout_query_budget > 0:
                        rem = max(0.0, 1.0 - ctr.holdout_queries_used / ctr.holdout_query_budget)
                        fracs.append(rem)
                        if rem <= 0.05:
                            self._oracle_rotation_requests.add(cid)
                if fracs:
                    rho_q = max(fracs)
            if rho_q >= 0.30:
                omega = 1.0
            elif rho_q > 0.05:
                omega = (rho_q / 0.30) ** 2
            else:
                omega = 0.0
            omega_map[t.topic_id] = omega

            raw_u_by_vert.setdefault(t.vertical, {})[t.topic_id] = u_val
            raw_m_by_vert.setdefault(t.vertical, {})[t.topic_id] = m_val
            raw_p_by_vert.setdefault(t.vertical, {})[t.topic_id] = p_human.get(t.topic_id, 0.0)

        norm_u: dict[str, float] = {}
        norm_m: dict[str, float] = {}
        norm_p: dict[str, float] = {}
        for vert in raw_u_by_vert:
            norm_u.update(_mad_normalize(raw_u_by_vert[vert]))
            norm_m.update(_mad_normalize(raw_m_by_vert[vert]))
            # Preserve direct boost sensitivity while normalizing
            p_vals = raw_p_by_vert[vert]
            p_max = max(p_vals.values()) if p_vals else 1.0
            if p_max > 1e-12:
                for tid, pv in p_vals.items():
                    norm_p[tid] = pv / p_max
            else:
                for tid in p_vals:
                    norm_p[tid] = 0.5

        out_phi: dict[str, float] = {}
        curr_epoch = self.dag.current_epoch()
        for t in topics:
            tid = t.topic_id
            m_v = float(mute_mask.get(tid, 1))
            raw_phi = m_v * omega_map[tid] * max(
                0.0,
                self.lambda1 * norm_p.get(tid, 0.0)
                + self.lambda2 * norm_u.get(tid, 0.5)
                + self.lambda3 * norm_m.get(tid, 0.5)
                - self.lambda4 * sat_map.get(tid, 0.0),
            )
            prev = self._prev_phi.get(tid, raw_phi)
            if m_v == 0.0 or omega_map[tid] == 0.0:
                phi = 0.0
            else:
                phi = (1.0 - self.gamma_phi) * prev + self.gamma_phi * raw_phi
            self._prev_phi[tid] = phi
            out_phi[tid] = phi
            t.priority_potential = phi
            t.saturation_score = sat_map[tid]
            t.human_mute_mask = int(m_v)
            t.updated_epoch = curr_epoch
            self.dag.upsert_topic_cluster(t)

        return out_phi

    def pop_oracle_rotation_requests(self) -> list[str]:
        reqs = sorted(self._oracle_rotation_requests)
        self._oracle_rotation_requests.clear()
        return reqs
