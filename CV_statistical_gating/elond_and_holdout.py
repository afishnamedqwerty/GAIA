from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from GAIA_engine.models import DomainVertical, new_id


class ShardState(str, Enum):
    ACTIVE_EXACT = "ACTIVE_EXACT"
    ACTIVE_THRESHOLDOUT = "ACTIVE_THRESHOLDOUT"
    ROTATING_PROVISIONING = "ROTATING_PROVISIONING"
    EXHAUSTED_RETIRED = "EXHAUSTED_RETIRED"


def compute_gamma_norm_const(k0: int = 50, n_terms: int = 200_000) -> float:
    """Numerical upper bound for Z_gamma = sum_{j=1}^inf 1 / ((j+k0) * ln(j+k0+1)^2)."""
    # Exact integral tail bound from N to infinity is 1 / ln(N + k0 + 1)
    j = np.arange(1, n_terms + 1, dtype=np.float64)
    vals = 1.0 / ((j + k0) * (np.log(j + k0 + 1.0) ** 2))
    tail = 1.0 / math.log(n_terms + k0 + 1.0)
    return float(vals.sum() + tail)


DEFAULT_GAMMA_NORM_CONST = compute_gamma_norm_const(k0=50)


@dataclass
class VerticalELondStream:
    vertical: DomainVertical
    alpha_global: float
    vertical_weight_w: float
    gamma_k0: int = 50
    gamma_norm_const: float = DEFAULT_GAMMA_NORM_CONST
    next_test_index_k: int = 1
    verified_discoveries_r: int = 0
    retracted_count: int = 0
    frozen_multiplier: bool = False

    def gamma_k(self, k: int) -> float:
        return 1.0 / (self.gamma_norm_const * (k + self.gamma_k0) * (math.log(k + self.gamma_k0 + 1.0) ** 2))

    def peek_alpha_k(self) -> float:
        r_eff = max(0, self.verified_discoveries_r)
        return min(
            0.25,
            self.vertical_weight_w * self.alpha_global * self.gamma_k(self.next_test_index_k) * (r_eff + 1),
        )


class PartitionedELondController:
    """Starvation-Proof Vertical-Partitioned e-LOND Online Multiple-Testing Controller (Section 4).

    Guarantees FDR_global <= alpha_global under arbitrary cross-branch dependence
    with zero cross-vertical starvation.
    """

    def __init__(
        self,
        alpha_global: float = 0.01,
        vertical_weights: dict[DomainVertical, float] | None = None,
    ):
        self.alpha_global = alpha_global
        self._lock = threading.RLock()
        empirical_verticals = [v for v in DomainVertical if v != DomainVertical.FORMAL_MATH_PROOFS]
        if vertical_weights is None:
            w_each = 1.0 / len(empirical_verticals)
            weights = {v: w_each for v in empirical_verticals}
        else:
            total = sum(v for k, v in vertical_weights.items() if k != DomainVertical.FORMAL_MATH_PROOFS)
            weights = {
                v: vertical_weights.get(v, 0.0) / max(1e-12, total)
                for v in empirical_verticals
            }

        self.streams: dict[DomainVertical, VerticalELondStream] = {
            v: VerticalELondStream(
                vertical=v,
                alpha_global=alpha_global,
                vertical_weight_w=weights[v],
            )
            for v in empirical_verticals
        }

    def peek_current_alpha(self, vertical: DomainVertical) -> float:
        if vertical == DomainVertical.FORMAL_MATH_PROOFS:
            return 1.0
        with self._lock:
            return self.streams[vertical].peek_alpha_k()

    def test_and_commit(
        self,
        vertical: DomainVertical,
        e_value: float,
        is_rebase_aborted_prior: bool = False,
    ) -> dict[str, Any]:
        """Atomically assign monotonic test index k_v, evaluate E >= 1/alpha_{v,k}, and update R_v."""
        # Formal proofs carry zero statistical Type-I error and bypass e-LOND debit completely
        if vertical == DomainVertical.FORMAL_MATH_PROOFS:
            passed = math.isinf(e_value) or e_value > 1e9
            return {
                "passed_fdr": passed,
                "elond_test_index_k": 0,
                "elond_alpha_k": 1.0,
                "required_e_value": 1.0,
                "discoveries_r": 0,
                "zero_debit": True,
            }

        # Rebase Double-Debit Prevention (Section 4.2)
        if is_rebase_aborted_prior:
            return {
                "passed_fdr": False,
                "elond_test_index_k": 0,
                "elond_alpha_k": self.peek_current_alpha(vertical),
                "required_e_value": float("inf"),
                "discoveries_r": self.streams[vertical].verified_discoveries_r,
                "zero_debit": True,
            }

        with self._lock:
            st = self.streams[vertical]
            k = st.next_test_index_k
            r_prev = st.verified_discoveries_r
            alpha_k = min(
                0.25,
                st.vertical_weight_w * st.alpha_global * st.gamma_k(k) * (r_prev + 1),
            )
            req_e = 1.0 / max(1e-18, alpha_k)
            passed = e_value >= req_e
            st.next_test_index_k += 1
            if passed:
                if st.frozen_multiplier:
                    st.frozen_multiplier = False
                else:
                    st.verified_discoveries_r += 1
            return {
                "passed_fdr": passed,
                "elond_test_index_k": k,
                "elond_alpha_k": alpha_k,
                "required_e_value": req_e,
                "discoveries_r": st.verified_discoveries_r,
                "zero_debit": False,
            }

    def record_retraction(self, vertical: DomainVertical) -> dict[str, Any]:
        """Post-hoc retraction penalty (Section 4.2): decrement R and freeze multiplier until next valid commit."""
        if vertical == DomainVertical.FORMAL_MATH_PROOFS:
            return {"vertical": vertical.value, "discoveries_r": 0, "retracted_count": 0}
        with self._lock:
            st = self.streams[vertical]
            st.retracted_count += 1
            st.verified_discoveries_r = max(0, st.verified_discoveries_r - 1)
            st.frozen_multiplier = True
            return {
                "vertical": vertical.value,
                "discoveries_r": st.verified_discoveries_r,
                "retracted_count": st.retracted_count,
                "frozen_multiplier": st.frozen_multiplier,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                v.value: {
                    "weight_w": round(st.vertical_weight_w, 4),
                    "next_k": st.next_test_index_k,
                    "discoveries_r": st.verified_discoveries_r,
                    "retracted": st.retracted_count,
                    "current_alpha_k": st.peek_alpha_k(),
                    "required_e_value": 1.0 / max(1e-18, st.peek_alpha_k()),
                }
                for v, st in self.streams.items()
            }


@dataclass
class HoldoutShardBudget:
    shard_id: str
    contract_id: str
    sample_size_n: int
    metric_width_w: float
    tolerance_tau_gen: float
    dp_sigma: float
    dp_delta: float
    exact_query_limit: int
    max_total_queries_m: int
    max_dp_triggers_b: int
    queries_used_m: int = 0
    dp_triggers_used_b: int = 0
    gamma_offset: float = 0.0
    state: ShardState = ShardState.ACTIVE_EXACT
    shard_fingerprints: frozenset[str] = frozenset()


class HoldoutVault:
    """Dual-Budget Thresholdout + Renyi DP Holdout Vault (Subsystem 3 Section 5).

    Enforces:
      - Regime 1 (ACTIVE_EXACT): exact evaluation while m_s <= M_exact
      - Regime 2 (ACTIVE_THRESHOLDOUT): Sparse Vector Technique / Thresholdout protecting against adaptive overfitting
      - Automated shard lifecycle transitions: ACTIVE_EXACT -> ACTIVE_THRESHOLDOUT -> ROTATING_PROVISIONING -> EXHAUSTED_RETIRED
      - Zero-Feedback Confinement: never exposes raw holdout delta or branch firing to ScientistTwo pods
    """

    def __init__(self, seed: int = 99123):
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()
        self.shards: dict[str, HoldoutShardBudget] = {}  # contract_id -> active shard
        self.retired_shards: list[HoldoutShardBudget] = []

    def provision_shard(
        self,
        contract_id: str,
        sample_size_n: int = 2000,
        metric_width_w: float = 1.0,
        tolerance_tau_gen: float = 0.04,
        dp_delta: float = 1e-6,
        shard_fingerprints: frozenset[str] | None = None,
    ) -> HoldoutShardBudget:
        with self._lock:
            sigma_dp = tolerance_tau_gen / 8.0
            if sample_size_n < 200:
                m_exact = max(5, sample_size_n // 5)
                b_max = max(2, m_exact // 2)
                m_max = m_exact
            else:
                m_exact = min(150, max(25, int(math.floor(0.15 * sample_size_n * (tolerance_tau_gen ** 2)))))
                b_max = max(
                    10,
                    int(math.floor((sample_size_n ** 2) * (tolerance_tau_gen ** 4) / (8192.0 * (metric_width_w ** 2) * math.log(2.0 / dp_delta)))),
                )
                m_max = max(
                    m_exact + 25,
                    min(10 * b_max, int(math.floor((sample_size_n ** 2) * (tolerance_tau_gen ** 4) / (64.0 * (metric_width_w ** 2))))),
                )

            gamma_0 = float(self._rng.laplace(0.0, 2.0 * sigma_dp))
            shard = HoldoutShardBudget(
                shard_id=new_id("shd"),
                contract_id=contract_id,
                sample_size_n=sample_size_n,
                metric_width_w=metric_width_w,
                tolerance_tau_gen=tolerance_tau_gen,
                dp_sigma=sigma_dp,
                dp_delta=dp_delta,
                exact_query_limit=m_exact,
                max_total_queries_m=m_max,
                max_dp_triggers_b=b_max,
                gamma_offset=gamma_0,
                state=ShardState.ACTIVE_EXACT,
                shard_fingerprints=shard_fingerprints or frozenset(),
            )
            old = self.shards.get(contract_id)
            if old is not None:
                old.state = ShardState.EXHAUSTED_RETIRED
                self.retired_shards.append(old)
            self.shards[contract_id] = shard
            return shard

    def reserve_query(self, contract_id: str) -> tuple[bool, bool, ShardState]:
        """Check availability and whether Thresholdout is active without leaking internal counters."""
        with self._lock:
            shard = self.shards.get(contract_id)
            if shard is None:
                shard = self.provision_shard(contract_id)
            if shard.state == ShardState.EXHAUSTED_RETIRED or shard.queries_used_m >= shard.max_total_queries_m or shard.dp_triggers_used_b >= shard.max_dp_triggers_b:
                shard.state = ShardState.EXHAUSTED_RETIRED
                return False, True, shard.state
            use_thresholdout = shard.queries_used_m >= shard.exact_query_limit
            return True, use_thresholdout, shard.state

    def evaluate_holdout_query(
        self,
        contract_id: str,
        val_mean_delta: float,
        holdout_mean_delta: float,
        candidate_fingerprints: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Evaluate sealed holdout query inside enclave; updates dual counters and shard state."""
        with self._lock:
            shard = self.shards.get(contract_id)
            if shard is None:
                shard = self.provision_shard(contract_id)

            if candidate_fingerprints and (candidate_fingerprints & shard.shard_fingerprints):
                return {
                    "allowed": False,
                    "error": "SECURITY_VIOLATION: ORACLE_LINEAGE_CONTAMINATION",
                    "shard_state": shard.state.value,
                }

            if shard.state == ShardState.EXHAUSTED_RETIRED or shard.queries_used_m >= shard.max_total_queries_m or shard.dp_triggers_used_b >= shard.max_dp_triggers_b:
                shard.state = ShardState.EXHAUSTED_RETIRED
                return {
                    "allowed": False,
                    "error": "ORACLE_EXHAUSTED",
                    "shard_state": shard.state.value,
                }

            shard.queries_used_m += 1

            # Regime 1: Exact Low-Leakage Window
            if shard.queries_used_m <= shard.exact_query_limit:
                released_delta = holdout_mean_delta
                dp_margin = 0.0
                branch = "EXACT"
            else:
                # Regime 2: Calibrated Thresholdout Window
                if shard.state == ShardState.ACTIVE_EXACT:
                    shard.state = ShardState.ACTIVE_THRESHOLDOUT
                T = 4.0 * shard.dp_sigma
                eta_q = float(self._rng.laplace(0.0, 4.0 * shard.dp_sigma))
                if abs(val_mean_delta - holdout_mean_delta) <= T + shard.gamma_offset + eta_q:
                    # Branch 1: Consistent — zero DP trigger budget spent
                    released_delta = val_mean_delta
                    dp_margin = 0.0
                    branch = "THRESHOLDOUT_CONSISTENT"
                else:
                    # Branch 2: Divergent — overfitting detected, debit b_s & add Laplace noise + tail margin
                    xi_q = float(self._rng.laplace(0.0, shard.dp_sigma))
                    released_delta = holdout_mean_delta + xi_q
                    shard.gamma_offset = float(self._rng.laplace(0.0, 2.0 * shard.dp_sigma))
                    shard.dp_triggers_used_b += 1
                    dp_margin = shard.dp_sigma * math.log(2.0 / 0.01)
                    branch = "THRESHOLDOUT_DIVERGENT"

            # Update lifecycle state machine
            if shard.dp_triggers_used_b >= shard.max_dp_triggers_b or shard.queries_used_m >= shard.max_total_queries_m:
                shard.state = ShardState.EXHAUSTED_RETIRED
            elif (
                shard.dp_triggers_used_b >= int(0.8 * shard.max_dp_triggers_b)
                or shard.queries_used_m >= int(0.8 * shard.max_total_queries_m)
            ):
                shard.state = ShardState.ROTATING_PROVISIONING

            return {
                "allowed": True,
                "shard_id": shard.shard_id,
                "shard_state": shard.state.value,
                "released_delta": released_delta,
                "dp_margin": dp_margin,
                # Internal enclave diagnostics (never sent to ScientistTwo pods!)
                "_enclave_branch": branch,
                "_queries_used": shard.queries_used_m,
                "_dp_triggers_used": shard.dp_triggers_used_b,
            }
