from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from GAIA_engine.models import DomainVertical, new_id


class ShardState(str, Enum):
    ACTIVE_EXACT = "ACTIVE_EXACT"
    ACTIVE_THRESHOLDOUT = "ACTIVE_THRESHOLDOUT"
    ROTATING_PROVISIONING = "ROTATING_PROVISIONING"
    EXHAUSTED_RETIRED = "EXHAUSTED_RETIRED"


def compute_gamma_norm_const(k0: int = 50, n_terms: int = 200_000) -> float:
    """Certified upper bound for Z_gamma = sum_{j=1}^inf 1 / ((j+k0) * ln(j+k0+1)^2)."""
    j = np.arange(1, n_terms + 1, dtype=np.float64)
    vals = 1.0 / ((j + k0) * (np.log(j + k0 + 1.0) ** 2))
    tail = 1.0 / math.log(n_terms + k0 + 1.0)
    return float(vals.sum() + tail)


DEFAULT_GAMMA_NORM_CONST = compute_gamma_norm_const(k0=50)


@dataclass
class VerticalELondStream:
    """Warm-Start Heavy-Tailed e-LOND spending stream.

    Power-calibrated convex mixture spending sequence:
        gamma_k = p_warm * (1 - rho) * rho^(k-1) + (1 - p_warm) * [1 / (Z_50 * (k+50) * ln^2(k+51))]

    Mathematical invariant:
        sum_{k=1}^inf gamma_k = p_warm * 1 + (1 - p_warm) * 1 <= 1.0  (EXACT global FDR <= alpha_global!)
    Power gain:
        gamma_1 ~ 0.1275 (25x stronger initial power vs. 0.0051, lowering 1/alpha_{v,1} from ~98,000 to ~3,921),
        while preserving the heavy-tailed poly-log tail for deep-horizon operation (k = 5,000+).
    """
    vertical: DomainVertical
    alpha_global: float
    vertical_weight_w: float
    gamma_k0: int = 50
    gamma_norm_const: float = DEFAULT_GAMMA_NORM_CONST
    warm_mix_p: float = 0.50
    warm_rho: float = 0.75
    next_test_index_k: int = 1
    verified_discoveries_r: int = 0
    retracted_count: int = 0
    frozen_multiplier: bool = False

    def gamma_k(self, k: int) -> float:
        warm = (1.0 - self.warm_rho) * (self.warm_rho ** max(0, k - 1))
        tail = 1.0 / (self.gamma_norm_const * (k + self.gamma_k0) * (math.log(k + self.gamma_k0 + 1.0) ** 2))
        return self.warm_mix_p * warm + (1.0 - self.warm_mix_p) * tail

    def peek_alpha_k(self) -> float:
        r_eff = max(0, self.verified_discoveries_r)
        return min(
            0.25,
            self.vertical_weight_w * self.alpha_global * self.gamma_k(self.next_test_index_k) * (r_eff + 1),
        )


class PartitionedELondController:
    """Durable Starvation-Proof Vertical-Partitioned e-LOND Controller (Section 4).

    Persists vertical streams in SQLite (s3_fdr_vertical_ledgers) so restarts and failovers
    preserve exact monotonic test indices k_v and discovery counts R_v without resetting alpha-wealth.
    """

    def __init__(
        self,
        alpha_global: float = 0.01,
        vertical_weights: dict[DomainVertical, float] | None = None,
        db_path: str | Path | None = None,
    ):
        self.alpha_global = alpha_global
        self.db_path = Path(db_path) if db_path is not None else None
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
        if self.db_path is not None:
            self._init_and_hydrate_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_and_hydrate_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS s3_fdr_vertical_ledgers (
                    vertical TEXT PRIMARY KEY,
                    alpha_global REAL NOT NULL,
                    vertical_weight_w REAL NOT NULL,
                    gamma_k0 INTEGER NOT NULL DEFAULT 50,
                    gamma_norm_const REAL NOT NULL,
                    warm_mix_p REAL NOT NULL DEFAULT 0.50,
                    warm_rho REAL NOT NULL DEFAULT 0.75,
                    next_test_index_k INTEGER NOT NULL DEFAULT 1,
                    verified_discoveries_r INTEGER NOT NULL DEFAULT 0,
                    retracted_count INTEGER NOT NULL DEFAULT 0,
                    frozen_multiplier INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            now = time.time()
            for v, st in self.streams.items():
                row = conn.execute(
                    "SELECT * FROM s3_fdr_vertical_ledgers WHERE vertical = ?", (v.value,)
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO s3_fdr_vertical_ledgers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            v.value, st.alpha_global, st.vertical_weight_w, st.gamma_k0,
                            st.gamma_norm_const, st.warm_mix_p, st.warm_rho,
                            st.next_test_index_k, st.verified_discoveries_r,
                            st.retracted_count, 1 if st.frozen_multiplier else 0, now,
                        ),
                    )
                else:
                    st.alpha_global = float(row["alpha_global"])
                    st.vertical_weight_w = float(row["vertical_weight_w"])
                    st.gamma_k0 = int(row["gamma_k0"])
                    st.gamma_norm_const = float(row["gamma_norm_const"])
                    st.warm_mix_p = float(row["warm_mix_p"])
                    st.warm_rho = float(row["warm_rho"])
                    st.next_test_index_k = int(row["next_test_index_k"])
                    st.verified_discoveries_r = int(row["verified_discoveries_r"])
                    st.retracted_count = int(row["retracted_count"])
                    st.frozen_multiplier = bool(row["frozen_multiplier"])

    def _persist_stream(self, st: VerticalELondStream) -> None:
        if self.db_path is None:
            return
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE s3_fdr_vertical_ledgers
                    SET next_test_index_k = ?, verified_discoveries_r = ?,
                        retracted_count = ?, frozen_multiplier = ?, updated_at = ?
                    WHERE vertical = ?
                    """,
                    (
                        st.next_test_index_k, st.verified_discoveries_r,
                        st.retracted_count, 1 if st.frozen_multiplier else 0,
                        time.time(), st.vertical.value,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def peek_current_alpha(self, vertical: DomainVertical) -> float:
        if vertical == DomainVertical.FORMAL_MATH_PROOFS:
            return 1.0
        with self._lock:
            if self.db_path is not None:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT next_test_index_k, verified_discoveries_r, retracted_count, frozen_multiplier "
                        "FROM s3_fdr_vertical_ledgers WHERE vertical = ?",
                        (vertical.value,),
                    ).fetchone()
                    if row is not None:
                        st = self.streams[vertical]
                        st.next_test_index_k = int(row["next_test_index_k"])
                        st.verified_discoveries_r = int(row["verified_discoveries_r"])
                        st.retracted_count = int(row["retracted_count"])
                        st.frozen_multiplier = bool(row["frozen_multiplier"])
            return self.streams[vertical].peek_alpha_k()

    def test_and_commit(
        self,
        vertical: DomainVertical,
        e_value: float,
        is_rebase_aborted_prior: bool = False,
        record_discovery_if_passed: bool = True,
    ) -> dict[str, Any]:
        """Atomically assign durable monotonic test index k_v via ONE authoritative SQLite transaction."""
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
            if self.db_path is not None:
                # Single serialized transactional authority: read-evaluate-increment-commit in ONE BEGIN IMMEDIATE tx!
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        row = conn.execute(
                            "SELECT * FROM s3_fdr_vertical_ledgers WHERE vertical = ?", (vertical.value,)
                        ).fetchone()
                        if row is not None:
                            st.next_test_index_k = int(row["next_test_index_k"])
                            st.verified_discoveries_r = int(row["verified_discoveries_r"])
                            st.retracted_count = int(row["retracted_count"])
                            st.frozen_multiplier = bool(row["frozen_multiplier"])
                        k = st.next_test_index_k
                        r_prev = st.verified_discoveries_r
                        alpha_k = min(
                            0.25,
                            st.vertical_weight_w * st.alpha_global * st.gamma_k(k) * (r_prev + 1),
                        )
                        req_e = 1.0 / max(1e-18, alpha_k)
                        passed = e_value >= req_e
                        st.next_test_index_k = k + 1
                        if passed and record_discovery_if_passed:
                            if st.frozen_multiplier:
                                st.frozen_multiplier = False
                            else:
                                st.verified_discoveries_r = r_prev + 1
                        conn.execute(
                            """
                            UPDATE s3_fdr_vertical_ledgers
                            SET next_test_index_k = ?, verified_discoveries_r = ?,
                                retracted_count = ?, frozen_multiplier = ?, updated_at = ?
                            WHERE vertical = ?
                            """,
                            (
                                st.next_test_index_k,
                                st.verified_discoveries_r,
                                st.retracted_count,
                                1 if st.frozen_multiplier else 0,
                                time.time(),
                                vertical.value,
                            ),
                        )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
            else:
                k = st.next_test_index_k
                r_prev = st.verified_discoveries_r
                alpha_k = min(
                    0.25,
                    st.vertical_weight_w * st.alpha_global * st.gamma_k(k) * (r_prev + 1),
                )
                req_e = 1.0 / max(1e-18, alpha_k)
                passed = e_value >= req_e
                st.next_test_index_k += 1
                if passed and record_discovery_if_passed:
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
        if vertical == DomainVertical.FORMAL_MATH_PROOFS:
            return {"vertical": vertical.value, "discoveries_r": 0, "retracted_count": 0}
        with self._lock:
            st = self.streams[vertical]
            st.retracted_count += 1
            st.verified_discoveries_r = max(0, st.verified_discoveries_r - 1)
            st.frozen_multiplier = True
            self._persist_stream(st)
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
    """Durable Dual-Budget Reusable DP Holdout Vault (Thresholdout + Renyi DP, Subsystem 3 Section 5).

    Audit hardening:
      - Persists all shard counters (queries_used_m, dp_triggers_used_b, gamma_offset, state) in SQLite.
      - Supports atomic pre-execution debit (debit_before_access) so retries and post-access failures
        always consume holdout budget.
      - Applies Thresholdout directly to the released statistic used for the verdict (never leaking
        unperturbed holdout metrics outside the enclave).
    """

    def __init__(self, seed: int = 99123, db_path: str | Path | None = None):
        self._rng = np.random.default_rng(seed)
        self.db_path = Path(db_path) if db_path is not None else None
        self._lock = threading.RLock()
        self.shards: dict[str, HoldoutShardBudget] = {}
        self.retired_shards: list[HoldoutShardBudget] = []
        if self.db_path is not None:
            self._init_and_hydrate_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_and_hydrate_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS s3_holdout_shard_budgets (
                    shard_id TEXT PRIMARY KEY,
                    contract_id TEXT NOT NULL,
                    shard_state TEXT NOT NULL,
                    sample_size_n INTEGER NOT NULL,
                    metric_width_w REAL NOT NULL,
                    tolerance_tau_gen REAL NOT NULL,
                    dp_sigma REAL NOT NULL,
                    dp_delta REAL NOT NULL,
                    exact_query_limit INTEGER NOT NULL,
                    max_total_queries_m INTEGER NOT NULL,
                    max_dp_triggers_b INTEGER NOT NULL,
                    queries_used_m INTEGER NOT NULL,
                    dp_triggers_used_b INTEGER NOT NULL,
                    gamma_offset REAL NOT NULL,
                    shard_fingerprints_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS s3_holdout_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    contract_id TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'RESERVED',
                    use_thresholdout INTEGER NOT NULL DEFAULT 0,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS s3_disclosure_events (
                    event_id TEXT PRIMARY KEY,
                    reservation_id TEXT,
                    contract_id TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    branch TEXT NOT NULL,
                    released_delta REAL NOT NULL,
                    dp_margin REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            for row in conn.execute("SELECT * FROM s3_holdout_shard_budgets").fetchall():
                sh = HoldoutShardBudget(
                    shard_id=row["shard_id"],
                    contract_id=row["contract_id"],
                    sample_size_n=int(row["sample_size_n"]),
                    metric_width_w=float(row["metric_width_w"]),
                    tolerance_tau_gen=float(row["tolerance_tau_gen"]),
                    dp_sigma=float(row["dp_sigma"]),
                    dp_delta=float(row["dp_delta"]),
                    exact_query_limit=int(row["exact_query_limit"]),
                    max_total_queries_m=int(row["max_total_queries_m"]),
                    max_dp_triggers_b=int(row["max_dp_triggers_b"]),
                    queries_used_m=int(row["queries_used_m"]),
                    dp_triggers_used_b=int(row["dp_triggers_used_b"]),
                    gamma_offset=float(row["gamma_offset"]),
                    state=ShardState(row["shard_state"]),
                    shard_fingerprints=frozenset(json.loads(row["shard_fingerprints_json"])),
                )
                if bool(row["is_active"]):
                    self.shards[sh.contract_id] = sh
                else:
                    self.retired_shards.append(sh)

    def _persist_shard(self, sh: HoldoutShardBudget, is_active: bool = True) -> None:
        if self.db_path is None:
            return
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO s3_holdout_shard_budgets VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        sh.shard_id, sh.contract_id, sh.state.value, sh.sample_size_n,
                        sh.metric_width_w, sh.tolerance_tau_gen, sh.dp_sigma, sh.dp_delta,
                        sh.exact_query_limit, sh.max_total_queries_m, sh.max_dp_triggers_b,
                        sh.queries_used_m, sh.dp_triggers_used_b, sh.gamma_offset,
                        json.dumps(sorted(sh.shard_fingerprints)), 1 if is_active else 0, time.time(),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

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
                self._persist_shard(old, is_active=False)
            self.shards[contract_id] = shard
            self._persist_shard(shard, is_active=True)
            return shard

    def _sync_contract_holdout_tx(self, conn: sqlite3.Connection, contract_id: str, used: int, use_thresh: bool) -> bool:
        """Atomically mirror spend into evaluation_contracts inside the SAME SQLite transaction (no dual-store split)."""
        has_ec = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='evaluation_contracts'"
        ).fetchone()
        if has_ec is None:
            return True
        row = conn.execute(
            "SELECT holdout_queries_used, holdout_query_budget, contract_status FROM evaluation_contracts WHERE contract_id = ?",
            (contract_id,),
        ).fetchone()
        if row is None:
            return True
        ec_used = int(row["holdout_queries_used"])
        ec_budget = int(row["holdout_query_budget"])
        if row["contract_status"] == "ORACLE_EXHAUSTED" or ec_used >= ec_budget:
            return False
        new_used = max(used, ec_used + 1)
        new_status = "ORACLE_EXHAUSTED" if new_used >= ec_budget else "ACTIVE"
        conn.execute(
            """
            UPDATE evaluation_contracts
            SET holdout_queries_used = ?,
                thresholdout_active = ?,
                contract_status = ?
            WHERE contract_id = ?
            """,
            (new_used, 1 if use_thresh else 0, new_status, contract_id),
        )
        return True

    def create_holdout_reservation(
        self,
        contract_id: str,
        attempt_id: str = "",
        ttl_s: float = 600.0,
    ) -> dict[str, Any]:
        """Single authoritative transactional holdout reservation & debit path (handles last available slot cleanly)."""
        now = time.time()
        att = attempt_id or new_id("att")
        with self._lock:
            shard = self.shards.get(contract_id)
            if shard is None:
                shard = self.provision_shard(contract_id)

            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        row = conn.execute(
                            "SELECT * FROM s3_holdout_shard_budgets WHERE contract_id = ? AND is_active = 1",
                            (contract_id,),
                        ).fetchone()
                        if row is not None:
                            shard.queries_used_m = int(row["queries_used_m"])
                            shard.dp_triggers_used_b = int(row["dp_triggers_used_b"])
                            shard.gamma_offset = float(row["gamma_offset"])
                            shard.state = ShardState(row["shard_state"])

                        # Last-slot invariant: queries_used_m < max_total_queries_m permits reserving the final slot!
                        if (
                            shard.queries_used_m >= shard.max_total_queries_m
                            or shard.dp_triggers_used_b >= shard.max_dp_triggers_b
                        ):
                            shard.state = ShardState.EXHAUSTED_RETIRED
                            conn.execute(
                                "UPDATE s3_holdout_shard_budgets SET shard_state = ?, updated_at = ? WHERE shard_id = ?",
                                (shard.state.value, now, shard.shard_id),
                            )
                            conn.execute("COMMIT")
                            return {"allowed": False, "error": "ORACLE_EXHAUSTED", "reservation_id": None, "use_thresholdout": True}

                        new_used = shard.queries_used_m + 1
                        use_thresh = new_used > shard.exact_query_limit
                        if not self._sync_contract_holdout_tx(conn, contract_id, new_used, use_thresh):
                            conn.execute("ROLLBACK")
                            return {"allowed": False, "error": "ORACLE_EXHAUSTED", "reservation_id": None, "use_thresholdout": True}

                        shard.queries_used_m = new_used
                        if new_used > shard.exact_query_limit and shard.state == ShardState.ACTIVE_EXACT:
                            shard.state = ShardState.ACTIVE_THRESHOLDOUT
                        if new_used >= shard.max_total_queries_m:
                            shard.state = ShardState.EXHAUSTED_RETIRED
                        elif new_used >= int(0.8 * shard.max_total_queries_m):
                            shard.state = ShardState.ROTATING_PROVISIONING

                        res_id = new_id("hres")
                        conn.execute(
                            """
                            UPDATE s3_holdout_shard_budgets
                            SET queries_used_m = ?, shard_state = ?, updated_at = ?
                            WHERE shard_id = ?
                            """,
                            (shard.queries_used_m, shard.state.value, now, shard.shard_id),
                        )
                        conn.execute(
                            """
                            INSERT INTO s3_holdout_reservations
                            (reservation_id, contract_id, shard_id, attempt_id, status, use_thresholdout, expires_at, created_at, updated_at)
                            VALUES (?, ?, ?, ?, 'RESERVED', ?, ?, ?, ?)
                            """,
                            (res_id, contract_id, shard.shard_id, att, 1 if use_thresh else 0, now + ttl_s, now, now),
                        )
                        conn.execute("COMMIT")
                        return {
                            "allowed": True,
                            "reservation_id": res_id,
                            "shard_id": shard.shard_id,
                            "use_thresholdout": use_thresh,
                            "shard_state": shard.state.value,
                            "queries_used_m": shard.queries_used_m,
                            "max_total_queries_m": shard.max_total_queries_m,
                        }
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise

            # In-memory fallback when db_path is None
            if shard.queries_used_m >= shard.max_total_queries_m or shard.dp_triggers_used_b >= shard.max_dp_triggers_b:
                shard.state = ShardState.EXHAUSTED_RETIRED
                return {"allowed": False, "error": "ORACLE_EXHAUSTED", "reservation_id": None, "use_thresholdout": True}
            shard.queries_used_m += 1
            use_thresh = shard.queries_used_m > shard.exact_query_limit
            if shard.queries_used_m >= shard.max_total_queries_m:
                shard.state = ShardState.EXHAUSTED_RETIRED
            elif use_thresh and shard.state == ShardState.ACTIVE_EXACT:
                shard.state = ShardState.ACTIVE_THRESHOLDOUT
            return {
                "allowed": True,
                "reservation_id": new_id("hres"),
                "shard_id": shard.shard_id,
                "use_thresholdout": use_thresh,
                "shard_state": shard.state.value,
                "queries_used_m": shard.queries_used_m,
                "max_total_queries_m": shard.max_total_queries_m,
            }

    def reserve_query(self, contract_id: str, debit_immediately: bool = False) -> tuple[bool, bool, ShardState]:
        """Check availability and optionally atomically reserve/debit queries_used_m BEFORE sealed execution."""
        if debit_immediately:
            res = self.create_holdout_reservation(contract_id)
            st = ShardState(res.get("shard_state", ShardState.EXHAUSTED_RETIRED.value))
            return bool(res["allowed"]), bool(res.get("use_thresholdout", True)), st
        with self._lock:
            shard = self.shards.get(contract_id)
            if shard is None:
                shard = self.provision_shard(contract_id)
            if (
                shard.state == ShardState.EXHAUSTED_RETIRED
                or shard.queries_used_m >= shard.max_total_queries_m
                or shard.dp_triggers_used_b >= shard.max_dp_triggers_b
            ):
                shard.state = ShardState.EXHAUSTED_RETIRED
                self._persist_shard(shard, is_active=True)
                return False, True, shard.state
            return True, shard.queries_used_m >= shard.exact_query_limit, shard.state

    def evaluate_holdout_query(
        self,
        contract_id: str,
        val_mean_delta: float,
        holdout_mean_delta: float,
        candidate_fingerprints: frozenset[str] = frozenset(),
        already_debited: bool = False,
        reservation_id: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate holdout query inside enclave; records append-only DisclosureEvent & transitions reservation."""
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

            if not already_debited:
                res = self.create_holdout_reservation(contract_id)
                if not res["allowed"]:
                    return {
                        "allowed": False,
                        "error": "ORACLE_EXHAUSTED",
                        "shard_state": shard.state.value,
                    }
                reservation_id = reservation_id or res.get("reservation_id")
            else:
                # Owning reservation already debited the slot (including the last available slot!)
                if shard.dp_triggers_used_b >= shard.max_dp_triggers_b:
                    shard.state = ShardState.EXHAUSTED_RETIRED
                    self._persist_shard(shard, is_active=True)
                    return {
                        "allowed": False,
                        "error": "ORACLE_EXHAUSTED",
                        "shard_state": shard.state.value,
                    }

            # Regime 1: Exact Low-Leakage Window
            if shard.queries_used_m <= shard.exact_query_limit:
                released_delta = holdout_mean_delta
                dp_margin = 0.0
                branch = "EXACT"
            else:
                # Regime 2: Calibrated Reusable DP Thresholdout Window
                if shard.state == ShardState.ACTIVE_EXACT:
                    shard.state = ShardState.ACTIVE_THRESHOLDOUT
                T = 4.0 * shard.dp_sigma
                eta_q = float(self._rng.laplace(0.0, 4.0 * shard.dp_sigma))
                if abs(val_mean_delta - holdout_mean_delta) <= T + shard.gamma_offset + eta_q:
                    released_delta = val_mean_delta
                    dp_margin = 0.0
                    branch = "THRESHOLDOUT_CONSISTENT"
                else:
                    xi_q = float(self._rng.laplace(0.0, shard.dp_sigma))
                    released_delta = holdout_mean_delta + xi_q
                    shard.gamma_offset = float(self._rng.laplace(0.0, 2.0 * shard.dp_sigma))
                    shard.dp_triggers_used_b += 1
                    dp_margin = shard.dp_sigma * math.log(2.0 / 0.01)
                    branch = "THRESHOLDOUT_DIVERGENT"

            if shard.dp_triggers_used_b >= shard.max_dp_triggers_b or shard.queries_used_m >= shard.max_total_queries_m:
                shard.state = ShardState.EXHAUSTED_RETIRED
            elif (
                shard.dp_triggers_used_b >= int(0.8 * shard.max_dp_triggers_b)
                or shard.queries_used_m >= int(0.8 * shard.max_total_queries_m)
            ):
                shard.state = ShardState.ROTATING_PROVISIONING

            self._persist_shard(shard, is_active=True)
            if self.db_path is not None:
                now = time.time()
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        if reservation_id:
                            conn.execute(
                                "UPDATE s3_holdout_reservations SET status = 'CONSUMED', updated_at = ? WHERE reservation_id = ?",
                                (now, reservation_id),
                            )
                        conn.execute(
                            """
                            INSERT INTO s3_disclosure_events
                            (event_id, reservation_id, contract_id, shard_id, branch, released_delta, dp_margin, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (new_id("disc"), reservation_id, contract_id, shard.shard_id, branch, float(released_delta), float(dp_margin), now),
                        )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
            return {
                "allowed": True,
                "shard_id": shard.shard_id,
                "reservation_id": reservation_id,
                "shard_state": shard.state.value,
                "released_delta": released_delta,
                "dp_margin": dp_margin,
                "thresholdout_active": branch != "EXACT",
                "_enclave_branch": branch,
                "_queries_used": shard.queries_used_m,
                "_dp_triggers_used": shard.dp_triggers_used_b,
            }
