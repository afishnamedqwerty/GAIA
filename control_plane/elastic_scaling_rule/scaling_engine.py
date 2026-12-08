from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from GAIA_engine.models import cosine_similarity


@dataclass
class OrchestratorTopologyState:
    orchestrator_id: str
    vertical: str
    state: str = "NOMINAL"  # NOMINAL | SPLIT_PENDING | SPLITTING | MERGE_PENDING | DRAINING | TERMINATED
    ownership_epoch: int = 1
    owned_topics: set[str] = field(default_factory=set)
    high_load_ticks: int = 0
    low_load_ticks: int = 0
    last_load: float = 0.0


@dataclass
class SpectralSplitPlan:
    source_orchestrator_id: str
    keep_topics: list[str]
    transfer_topics: list[str]
    normalized_cut: float
    intra_topic_sharded: bool = False


class ElasticScalingEngine:
    """Coordination Load Metric, Hysteresis State Machine & Shi-Malik Spectral Bisection (Subsystem 2 Section 3)."""

    def __init__(
        self,
        l_split: float = 48.0,
        l_merge_ratio: float = 0.55,
        h_up: int = 3,
        h_down: int = 6,
        eta_q: float = 0.75,
        eta_d: float = 12.0,
        rho_bal: float = 0.25,
    ):
        self.l_split = l_split
        self.l_merge = l_split * l_merge_ratio
        self.h_up = h_up
        self.h_down = h_down
        self.eta_q = eta_q
        self.eta_d = eta_d
        self.rho_bal = rho_bal

    @staticmethod
    def semantic_diameter_p90(mechanism_vecs: Sequence[Sequence[float]], max_sample: int = 128) -> float:
        """90th-percentile pairwise cosine distance over up to M=128 active charter embeddings."""
        vecs = list(mechanism_vecs[:max_sample])
        n = len(vecs)
        if n < 2:
            return 0.0
        mat = np.asarray(vecs, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = mat / norms
        sim = unit @ unit.T
        tri_u = sim[np.triu_indices(n, k=1)]
        dists = np.clip(1.0 - tri_u, 0.0, 2.0)
        return float(np.percentile(dists, 90))

    def compute_load(
        self,
        active_leases: int,
        pending_charters: int,
        semantic_diam_p90: float,
    ) -> float:
        return float(active_leases) + self.eta_q * float(pending_charters) + self.eta_d * float(semantic_diam_p90)

    def evaluate_hysteresis(
        self,
        topo: OrchestratorTopologyState,
        load_j: float,
        sibling_low_load_exists: bool = False,
    ) -> str:
        """Update hysteresis counters and return topology command: NONE | SPLIT_READY | MERGE_READY."""
        topo.last_load = load_j
        if load_j > self.l_split and len(topo.owned_topics) >= 2:
            topo.high_load_ticks += 1
            topo.low_load_ticks = 0
            if topo.high_load_ticks >= self.h_up:
                topo.state = "SPLIT_PENDING"
                return "SPLIT_READY"
        elif sibling_low_load_exists and load_j < self.l_merge:
            topo.low_load_ticks += 1
            topo.high_load_ticks = 0
            if topo.low_load_ticks >= self.h_down:
                topo.state = "MERGE_PENDING"
                return "MERGE_READY"
        else:
            topo.high_load_ticks = 0
            topo.low_load_ticks = 0
            if topo.state in ("SPLIT_PENDING", "MERGE_PENDING"):
                topo.state = "NOMINAL"
        return "NONE"

    def compute_shi_malik_bisection(
        self,
        orchestrator_id: str,
        topics: list[str],
        cross_edges: dict[tuple[str, str], float] | None = None,
        topic_contracts: dict[str, set[str]] | None = None,
        topic_centroids: dict[str, Sequence[float]] | None = None,
        weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
    ) -> SpectralSplitPlan:
        """Exact Shi-Malik normalized cut relaxation using L_sym = I - D^{-1/2} W D^{-1/2} and y_2 = D^{-1/2} v_2."""
        m = len(topics)
        if m <= 1:
            return SpectralSplitPlan(
                source_orchestrator_id=orchestrator_id,
                keep_topics=list(topics),
                transfer_topics=[],
                normalized_cut=0.0,
                intra_topic_sharded=True,
            )
        if m == 2:
            return SpectralSplitPlan(
                source_orchestrator_id=orchestrator_id,
                keep_topics=[topics[0]],
                transfer_topics=[topics[1]],
                normalized_cut=1.0,
                intra_topic_sharded=False,
            )

        cross_edges = cross_edges or {}
        topic_contracts = topic_contracts or {}
        topic_centroids = topic_centroids or {}
        a1, a2, a3 = weights

        deg_raw = {t: 1.0 for t in topics}
        for (u, v), cnt in cross_edges.items():
            if u in deg_raw:
                deg_raw[u] += cnt
            if v in deg_raw:
                deg_raw[v] += cnt

        W = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                ta, tb = topics[i], topics[j]
                ce = cross_edges.get((ta, tb), 0.0) + cross_edges.get((tb, ta), 0.0)
                t1 = a1 * (ce / np.sqrt(deg_raw[ta] * deg_raw[tb]))

                ca = topic_contracts.get(ta, set())
                cb = topic_contracts.get(tb, set())
                union_c = len(ca | cb)
                t2 = a2 * (len(ca & cb) / union_c) if union_c > 0 else 0.0

                ea = topic_centroids.get(ta)
                eb = topic_centroids.get(tb)
                t3 = a3 * max(0.0, cosine_similarity(ea, eb)) if (ea is not None and eb is not None) else 0.0

                w_ij = max(1e-6, t1 + t2 + t3)
                W[i, j] = w_ij
                W[j, i] = w_ij

        d = W.sum(axis=1)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        D_inv_sqrt = np.diag(inv_sqrt_d)
        L_sym = np.eye(m) - D_inv_sqrt @ W @ D_inv_sqrt
        eigvals, eigvecs = np.linalg.eigh(L_sym)
        # Second-smallest eigenpair
        v2 = eigvecs[:, 1]
        y2 = inv_sqrt_d * v2

        order = list(np.argsort(y2))
        total_vol = float(d.sum())
        best_ncut = float("inf")
        best_r: int | None = None

        for r in range(1, m):
            A = order[:r]
            B = order[r:]
            vol_a = float(d[A].sum())
            vol_b = float(d[B].sum())
            if min(vol_a, vol_b) < self.rho_bal * total_vol:
                continue
            cut_ab = float(W[np.ix_(A, B)].sum())
            ncut = cut_ab * (1.0 / max(vol_a, 1e-12) + 1.0 / max(vol_b, 1e-12))
            if ncut < best_ncut:
                best_ncut = ncut
                best_r = r

        if best_r is None:
            # Fallback balanced split at midpoint (or signal intra-topic sharding)
            mid = m // 2
            return SpectralSplitPlan(
                source_orchestrator_id=orchestrator_id,
                keep_topics=[topics[i] for i in order[:mid]],
                transfer_topics=[topics[i] for i in order[mid:]],
                normalized_cut=float("inf"),
                intra_topic_sharded=True,
            )

        return SpectralSplitPlan(
            source_orchestrator_id=orchestrator_id,
            keep_topics=[topics[i] for i in order[:best_r]],
            transfer_topics=[topics[i] for i in order[best_r:]],
            normalized_cut=best_ncut,
            intra_topic_sharded=False,
        )
