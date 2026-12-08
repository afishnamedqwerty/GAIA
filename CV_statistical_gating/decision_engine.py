from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from GAIA_engine.models import (
    DomainVertical,
    Ed25519KeyPair,
    EpistemicStatus,
    canonical_json_bytes,
    new_id,
)
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from CV_statistical_gating.elond_and_holdout import HoldoutVault, PartitionedELondController, ShardState
from CV_statistical_gating.eprocesses import EProcessFamily, EProcessResult, RunningEProcess
from CV_statistical_gating.vertical_adapters import (
    CrossVerticalAdapterRegistry,
    VerticalObservationBundle,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@dataclass
class AblationGateOutcome:
    passed: bool
    confounded_fail: bool
    attribution_ratio: float
    mech_cs_lower: float
    components_to_prune: list[str]
    component_stats: dict[str, dict[str, float]]
    diagnostic_codes: list[str]


@dataclass
class ParetoGateOutcome:
    feasible: bool
    supersedes_baseline: bool
    expands_frontier: bool
    hypervolume_gain: float
    status: str  # SUPERSEDES | FRONTIER_EXPAND | PARETO_DOMINATED | CEILING_BREACH
    violated_ceilings: list[str]


@dataclass
class TerminationAssessment:
    should_terminate: bool
    contraction_efficiency_eta: float
    evoi_per_credit: float
    p_pass: float
    reasons: list[str]


@dataclass
class GateDecision:
    verdict_id: str
    verdict: str  # PROMOTE | PASS_LOCAL | VERIFIED_CLAIM | FALSIFIED_PATH | INCONCLUSIVE | UNDERDETERMINED_STALLED | ORACLE_EXHAUSTED
    log_e_efficacy: float
    log_e_futility: float
    e_value: float
    cs_lower: float
    cs_upper: float
    effect_mean: float
    replicates: int
    continue_refinement: bool = False
    contraction_efficiency_eta: float = 1.0
    evoi_per_credit: float = 1.0
    components_to_prune: list[str] = field(default_factory=list)
    diagnostic_codes: list[str] = field(default_factory=list)
    elond_test_index_k: int | None = None
    elond_alpha_k: float | None = None
    pareto_supersedes_baseline: bool = False
    reproduction_divergence: float = 0.0
    s3_enclave_signature: str = ""
    thresholdout_active: bool = False

    def confined_verdict_only(self) -> dict[str, Any]:
        """Zero-Feedback Confinement view safe for untrusted Scout/Finisher pods (<=1.58 bits)."""
        return {
            "verdict_id": self.verdict_id,
            "verdict": self.verdict,
            "s3_enclave_signature": self.s3_enclave_signature,
        }


class StatisticalGatingEngine:
    """Subsystem 3: Durable Cross-Vertical Statistical Gating & Holdout Protection Engine (S3-SGHP)."""

    def __init__(
        self,
        dag: EpistemicDAG | None = None,
        db_path: str | Path | None = None,
        alpha_global: float = 0.01,
        vertical_weights: dict[DomainVertical, float] | None = None,
        enclave_key: Ed25519KeyPair | None = None,
        rho_promo: float = 0.50,
        alpha_futility: float = 0.05,
        gamma_attr: float = 0.60,
        gamma_attr_fail: float = 0.25,
        gamma_prune: float = 0.05,
        tau_evoi: float = 0.005,
    ):
        self.dag = dag
        resolved_db = Path(db_path) if db_path is not None else (dag.db_path if dag is not None else None)
        self.db_path = resolved_db
        self.elond = PartitionedELondController(
            alpha_global=alpha_global, vertical_weights=vertical_weights, db_path=resolved_db
        )
        self.vault = HoldoutVault(db_path=resolved_db)
        self.enclave_key = enclave_key or Ed25519KeyPair.from_seed("s3_sghp_enclave_v1", "gaia-s3-enclave-seed")
        self.rho_promo = rho_promo
        self.alpha_futility = alpha_futility
        self.gamma_attr = gamma_attr
        self.gamma_attr_fail = gamma_attr_fail
        self.gamma_prune = gamma_prune
        self.tau_evoi = tau_evoi

        self._lock = threading.RLock()
        self._checkpoints: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.audit_log: list[dict[str, Any]] = []
        if self.db_path is not None:
            self._init_audit_tables()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_audit_tables(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS s3_eprocess_checkpoints (
                    charter_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    component_key TEXT NOT NULL,
                    prev_half_width REAL,
                    prev_replicates INTEGER NOT NULL DEFAULT 0,
                    consecutive_stalls INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (charter_id, stage, component_key)
                );
                CREATE TABLE IF NOT EXISTS s3_gate_verdict_audit_log (
                    verdict_id TEXT PRIMARY KEY,
                    charter_id TEXT NOT NULL,
                    contract_id TEXT NOT NULL,
                    vertical TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    elond_k INTEGER,
                    elond_alpha REAL,
                    observed_e REAL,
                    cs_lo REAL,
                    cs_hi REAL,
                    sig TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            for r in conn.execute("SELECT * FROM s3_eprocess_checkpoints").fetchall():
                self._checkpoints[(r["charter_id"], r["stage"], r["component_key"])] = {
                    "prev_half_width": r["prev_half_width"],
                    "prev_replicates": int(r["prev_replicates"]),
                    "consecutive_stalls": int(r["consecutive_stalls"]),
                }

    def _sign_decision(self, payload: dict[str, Any]) -> str:
        return self.enclave_key.sign_hex(canonical_json_bytes(payload))

    # =========================================================================
    # 1. Causal Ablation Attribution & Anti-Bloat Pruning Gate (Section 6.2)
    # =========================================================================

    def evaluate_ablation_gate(
        self,
        full_deltas: Sequence[float],
        scaffold_only_deltas: Sequence[float],
        loo_deltas_by_component: dict[str, Sequence[float]],
        alpha_attr: float = 0.05,
        alpha_prune: float = 0.10,
    ) -> AblationGateOutcome:
        codes: list[str] = []
        full_arr = np.asarray(full_deltas, dtype=np.float64)
        scaf_arr = np.asarray(scaffold_only_deltas, dtype=np.float64)
        n = min(len(full_arr), len(scaf_arr))
        if n == 0:
            return AblationGateOutcome(False, True, 0.0, -1.0, [], {}, ["ABLATION_EMPTY"])

        mean_full = float(np.mean(full_arr))
        mech_pair = (full_arr[:n] - scaf_arr[:n]).tolist()
        ep_mech = RunningEProcess(EProcessFamily.SELF_NORMALIZED_SYMMETRIC, rope_delta_min=0.0)
        mech_res = ep_mech.update(mech_pair, alpha=alpha_attr)

        attr_ratio = (mech_res.mean_delta / mean_full) if abs(mean_full) > 1e-12 else 0.0

        # Immediate confounder short-circuit
        if attr_ratio < self.gamma_attr_fail:
            codes.append("ABLATION_CONFOUNDED_ENGINEERING")
            return AblationGateOutcome(
                passed=False,
                confounded_fail=True,
                attribution_ratio=attr_ratio,
                mech_cs_lower=mech_res.cs_lower,
                components_to_prune=[],
                component_stats={},
                diagnostic_codes=codes,
            )

        # Audit fix: remove small-sample positive-mean exception; require anytime-valid CS lower bound > 0
        passed_attr = (attr_ratio >= self.gamma_attr) and (mech_res.cs_lower > 0.0)
        if not passed_attr:
            codes.append("ABLATION_ATTRIBUTION_UNCERTAIN_OR_WEAK")

        # Component Parsimony (Leave-One-Out marginal contribution)
        prune_list: list[str] = []
        comp_stats: dict[str, dict[str, float]] = {}
        for comp_id, loo_vals in loo_deltas_by_component.items():
            loo_arr = np.asarray(loo_vals, dtype=np.float64)
            m = min(len(full_arr), len(loo_arr))
            if m == 0:
                continue
            marginal = (full_arr[:m] - loo_arr[:m]).tolist()
            ep_c = RunningEProcess(EProcessFamily.SELF_NORMALIZED_SYMMETRIC, rope_delta_min=0.0)
            c_res = ep_c.update(marginal, alpha=alpha_prune)
            comp_stats[comp_id] = {
                "mean_marginal": c_res.mean_delta,
                "cs_lower": c_res.cs_lower,
                "cs_upper": c_res.cs_upper,
            }
            if c_res.cs_upper < self.gamma_prune * mean_full:
                prune_list.append(comp_id)
                codes.append(f"PRUNE_DEAD_WEIGHT:{comp_id}")

        return AblationGateOutcome(
            passed=passed_attr,
            confounded_fail=False,
            attribution_ratio=attr_ratio,
            mech_cs_lower=mech_res.cs_lower,
            components_to_prune=prune_list,
            component_stats=comp_stats,
            diagnostic_codes=codes,
        )

    # =========================================================================
    # 2. Multi-Objective Pareto Dominance & Hypervolume Gate (Section 6.3)
    # =========================================================================

    def evaluate_pareto_dominance(
        self,
        primary_cs_lower: float,
        rope_delta_min: float,
        candidate_resources: dict[str, float],
        baseline_resources: dict[str, float],
        resource_ceilings: dict[str, float],
        frontier_points: list[tuple[float, dict[str, float]]] | None = None,
        eps_tol: float = 0.02,
        delta_hv_min: float = 0.01,
    ) -> ParetoGateOutcome:
        # Hard Ceiling Check
        violated: list[str] = []
        for r_name, ceiling in resource_ceilings.items():
            # Map common keys like max_wall_sec -> wall_sec
            key = r_name[4:] if r_name.startswith("max_") else r_name
            val = candidate_resources.get(key, candidate_resources.get(r_name, 0.0))
            if val > ceiling:
                violated.append(f"{key}:{val:.3f}>{ceiling:.3f}")
        if violated:
            return ParetoGateOutcome(
                feasible=False,
                supersedes_baseline=False,
                expands_frontier=False,
                hypervolume_gain=0.0,
                status="CEILING_BREACH",
                violated_ceilings=violated,
            )

        # Strict dominance check over baseline
        strict_res_ok = True
        for key, b_val in baseline_resources.items():
            c_val = candidate_resources.get(key, b_val)
            if b_val > 0 and c_val > b_val * (1.0 + eps_tol):
                strict_res_ok = False
                break
        if primary_cs_lower > rope_delta_min and strict_res_ok:
            return ParetoGateOutcome(
                feasible=True,
                supersedes_baseline=True,
                expands_frontier=True,
                hypervolume_gain=max(delta_hv_min, primary_cs_lower),
                status="SUPERSEDES",
                violated_ceilings=[],
            )

        # Check non-dominated frontier expansion via normalized 2D/kD hypervolume proxy
        frontier = frontier_points or []
        cand_cost = sum(
            candidate_resources.get(k, 0.0) / max(1e-6, resource_ceilings.get(f"max_{k}", resource_ceilings.get(k, 1.0)))
            for k in candidate_resources
        )
        dominated = False
        best_existing_hv = 0.0
        for f_score, f_res in frontier:
            f_cost = sum(
                f_res.get(k, 0.0) / max(1e-6, resource_ceilings.get(f"max_{k}", resource_ceilings.get(k, 1.0)))
                for k in candidate_resources
            )
            best_existing_hv = max(best_existing_hv, max(0.0, f_score) * max(0.01, 1.0 - min(0.99, f_cost)))
            if f_score >= primary_cs_lower and f_cost <= cand_cost:
                dominated = True
                break

        cand_hv = max(0.0, primary_cs_lower) * max(0.01, 1.0 - min(0.99, cand_cost))
        hv_gain = max(0.0, cand_hv - best_existing_hv) / max(1e-6, best_existing_hv + 0.1)
        if not dominated and primary_cs_lower > 0 and hv_gain >= delta_hv_min:
            return ParetoGateOutcome(
                feasible=True,
                supersedes_baseline=False,
                expands_frontier=True,
                hypervolume_gain=hv_gain,
                status="FRONTIER_EXPAND",
                violated_ceilings=[],
            )

        return ParetoGateOutcome(
            feasible=True,
            supersedes_baseline=False,
            expands_frontier=False,
            hypervolume_gain=hv_gain,
            status="PARETO_DOMINATED",
            violated_ceilings=[],
        )

    # =========================================================================
    # 3. INCONCLUSIVE Termination Engine: TTL + Contraction eta_r + EVOI (Section 6.4)
    # =========================================================================

    def evaluate_inconclusive_termination(
        self,
        charter_id: str,
        stage: str,
        refinement_round: int,
        max_rounds: int,
        cumulative_spend: float,
        next_round_cost: float,
        max_budget: float,
        mean_delta: float,
        se_delta: float,
        n_replicates: int,
        cs_lower: float,
        cs_upper: float,
        rope_delta_min: float,
        topic_priority_phi: float,
        next_delta_n: int = 5,
    ) -> TerminationAssessment:
        reasons: list[str] = []
        half_width = max(1e-9, (cs_upper - cs_lower) / 2.0)

        # Predicate 1: Hard Budget / Round TTL
        if refinement_round >= max_rounds:
            reasons.append("TTL_MAX_ROUNDS_REACHED")
        if cumulative_spend + next_round_cost > max_budget:
            reasons.append("TTL_BUDGET_EXCEEDED")

        # Predicate 2: Efficiency-Normalized Variance Contraction Stall
        ck_key = (charter_id, stage, "PRIMARY")
        with self._lock:
            prev = self._checkpoints.get(ck_key, {})
            prev_w = prev.get("prev_half_width")
            prev_n = prev.get("prev_replicates", 0)
            stalls = int(prev.get("consecutive_stalls", 0))

            eta_r = 1.0
            if prev_w is not None and prev_w > 1e-9 and n_replicates > prev_n > 0:
                denom = 1.0 - math.sqrt(prev_n / n_replicates)
                if denom > 1e-6:
                    eta_r = (1.0 - (half_width / prev_w)) / denom
                if eta_r < 0.35:
                    stalls += 1
                else:
                    stalls = 0
            self._checkpoints[ck_key] = {
                "prev_half_width": half_width,
                "prev_replicates": n_replicates,
                "consecutive_stalls": stalls,
            }
            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT OR REPLACE INTO s3_eprocess_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (charter_id, stage, "PRIMARY", half_width, n_replicates, stalls, time.time()),
                    )
                    conn.execute("COMMIT")

        if stalls >= 2:
            reasons.append(f"VARIANCE_CONTRACTION_STALL:eta={eta_r:.3f}")

        # Predicate 3: Expected Value of Information (EVOI) Cutoff
        sigma_hat = max(1e-4, se_delta * math.sqrt(max(1, n_replicates)))
        sigma0_sq = max(0.04, (2.0 * max(rope_delta_min, 0.05)) ** 2)
        obs_var = (sigma_hat ** 2) / max(1, n_replicates)
        post_var = 1.0 / (1.0 / sigma0_sq + 1.0 / max(1e-9, obs_var))
        mu_post = post_var * (mean_delta / max(1e-9, obs_var))
        sigma_post = math.sqrt(post_var)

        n_future = n_replicates + max(1, next_delta_n)
        z_eff = 1.96
        theta_req = rope_delta_min + z_eff * (sigma_hat / math.sqrt(n_future))
        pred_sd = math.sqrt(post_var + (sigma_hat ** 2) / n_future)
        z_score = (theta_req - mu_post) / max(1e-9, pred_sd)
        p_pass = max(0.0, min(1.0, 1.0 - _norm_cdf(z_score)))

        # Truncated normal conditional excess E[(theta - delta_min) / delta_min | theta > theta_req]
        if p_pass > 1e-9:
            alpha_t = (theta_req - mu_post) / max(1e-9, sigma_post)
            mills = _norm_pdf(alpha_t) / max(1e-9, 1.0 - _norm_cdf(alpha_t))
            cond_mean = mu_post + sigma_post * min(5.0, mills)
            rel_gain = max(0.0, (cond_mean - rope_delta_min) / max(1e-4, rope_delta_min))
        else:
            rel_gain = 0.0

        evoi = max(0.05, topic_priority_phi) * p_pass * rel_gain
        evoi_per_credit = evoi / max(0.1, next_round_cost)
        if evoi_per_credit < self.tau_evoi and refinement_round >= 1:
            reasons.append(f"EVOI_BELOW_CUTOFF:{evoi_per_credit:.5f}<{self.tau_evoi}")

        return TerminationAssessment(
            should_terminate=len(reasons) > 0,
            contraction_efficiency_eta=eta_r,
            evoi_per_credit=evoi_per_credit,
            p_pass=p_pass,
            reasons=reasons,
        )

    # =========================================================================
    # 4. Incremental Gate (Scout SUBSET / Finisher FULL_SET)
    # =========================================================================

    def evaluate_incremental_gate(
        self,
        charter_id: str,
        contract_id: str,
        obs: VerticalObservationBundle,
        stage: str,
        rope_delta_min: float,
        refinement_round: int = 1,
        max_rounds: int | None = None,
        cumulative_spend: float = 1.0,
        next_round_cost: float = 2.0,
        max_budget: float = 25.0,
        topic_priority_phi: float = 0.5,
        resource_metrics: dict[str, float] | None = None,
        resource_ceilings: dict[str, float] | None = None,
        family_override: EProcessFamily | None = None,
    ) -> GateDecision:
        verdict_id = new_id("vrd")
        diag: list[str] = []

        # Hard invariant check first -> immediate FAIL without spending FDR
        if not obs.invariants_passed:
            diag.extend(obs.failed_invariants or ["HARD_INVARIANT_BREACH"])
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, stage,
                verdict=EpistemicStatus.FALSIFIED_PATH.value,
                log_e_pos=-700.0, log_e_neg=700.0, e_val=0.0,
                cs_lo=-1.0, cs_hi=0.0, mean_d=0.0, reps=len(obs.paired_deltas),
                diag=diag,
            )

        # Hard resource ceiling check
        if resource_metrics and resource_ceilings:
            pareto_pre = self.evaluate_pareto_dominance(
                primary_cs_lower=0.0,
                rope_delta_min=rope_delta_min,
                candidate_resources=resource_metrics,
                baseline_resources={},
                resource_ceilings=resource_ceilings,
            )
            if not pareto_pre.feasible:
                diag.append("PARETO_RESOURCE_CEILING_BREACH")
                diag.extend(pareto_pre.violated_ceilings)
                return self._finalize_decision(
                    verdict_id, charter_id, contract_id, obs.vertical, stage,
                    verdict=EpistemicStatus.FALSIFIED_PATH.value,
                    log_e_pos=-700.0, log_e_neg=700.0, e_val=0.0,
                    cs_lo=-1.0, cs_hi=0.0, mean_d=0.0, reps=len(obs.paired_deltas),
                    diag=diag,
                )

        alpha_stage = 0.10 if stage == "SUBSET" else 0.05
        adapted = CrossVerticalAdapterRegistry.evaluate_vertical(
            obs=obs,
            rope_delta_min=rope_delta_min,
            alpha=alpha_stage,
            family_override=family_override,
        )
        diag.extend(adapted.diagnostic_notes)
        res = adapted.primary_result

        if adapted.incomplete_endpoints:
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, stage,
                verdict="INCONCLUSIVE",
                log_e_pos=0.0, log_e_neg=0.0, e_val=1.0,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                continue_refinement=True,
                diag=diag,
            )

        # Formal Math binary shortcut
        if obs.vertical == DomainVertical.FORMAL_MATH_PROOFS:
            if math.isinf(res.e_efficacy):
                v_str = "PROMOTE" if stage == "SUBSET" else "PASS_LOCAL"
            else:
                v_str = EpistemicStatus.FALSIFIED_PATH.value
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, stage,
                verdict=v_str,
                log_e_pos=res.log_e_efficacy, log_e_neg=res.log_e_futility, e_val=res.e_efficacy,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                diag=diag,
            )

        # Futility check -> FAIL (FALSIFIED_PATH)
        futility_e_thresh = 1.0 / self.alpha_futility
        if res.cs_upper < rope_delta_min or res.e_futility >= futility_e_thresh:
            diag.append("FUTILITY_PROVEN")
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, stage,
                verdict=EpistemicStatus.FALSIFIED_PATH.value,
                log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                diag=diag,
            )

        # Stage-specific promotion / local pass predicates (Table 6.1)
        if stage == "SUBSET":
            if res.cs_upper > rope_delta_min and res.mean_delta >= self.rho_promo * rope_delta_min:
                diag.append("SUBSET_PROMOTE_CLEARED")
                return self._finalize_decision(
                    verdict_id, charter_id, contract_id, obs.vertical, stage,
                    verdict="PROMOTE",
                    log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
                    cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                    diag=diag,
                )
        else:
            # FULL_SET local pass: lower CS clears ROPE OR strong local e-value >= 1/0.05 = 20.0
            if (res.cs_lower > rope_delta_min) or (adapted.combined_e_value >= 20.0 and res.mean_delta > rope_delta_min):
                diag.append("FULLSET_PASS_LOCAL_CLEARED")
                return self._finalize_decision(
                    verdict_id, charter_id, contract_id, obs.vertical, stage,
                    verdict="PASS_LOCAL",
                    log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
                    cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                    diag=diag,
                )

        # Otherwise INCONCLUSIVE -> evaluate Termination Engine (Section 6.4)
        r_max = max_rounds if max_rounds is not None else (3 if stage == "SUBSET" else 2)
        term = self.evaluate_inconclusive_termination(
            charter_id=charter_id,
            stage=stage,
            refinement_round=refinement_round,
            max_rounds=r_max,
            cumulative_spend=cumulative_spend,
            next_round_cost=next_round_cost,
            max_budget=max_budget,
            mean_delta=res.mean_delta,
            se_delta=res.se_delta,
            n_replicates=res.replicates,
            cs_lower=res.cs_lower,
            cs_upper=res.cs_upper,
            rope_delta_min=rope_delta_min,
            topic_priority_phi=topic_priority_phi,
        )
        diag.extend(term.reasons)
        verdict = EpistemicStatus.UNDERDETERMINED_STALLED.value if term.should_terminate else "INCONCLUSIVE"
        return self._finalize_decision(
            verdict_id, charter_id, contract_id, obs.vertical, stage,
            verdict=verdict,
            log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
            cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
            continue_refinement=not term.should_terminate,
            eta=term.contraction_efficiency_eta,
            evoi=term.evoi_per_credit,
            diag=diag,
        )

    # =========================================================================
    # 5. Zero-Context Verifier Enclave Certification (Six Conjunctive Gates)
    # =========================================================================

    def reserve_and_debit_holdout_before_access(self, contract_id: str) -> tuple[bool, bool]:
        """Atomically debit holdout query BEFORE sealed execution across both Vault and Layer 1 contract."""
        vault_ok, use_thresh, _ = self.vault.reserve_query(contract_id, debit_immediately=True)
        if not vault_ok:
            return False, True
        if self.dag is not None:
            dag_ok, _, _, dag_thresh = self.dag.debit_contract_holdout_atomic(contract_id)
            if not dag_ok:
                return False, True
            use_thresh = use_thresh or dag_thresh
        return True, use_thresh

    def certify_verifier_verdict(
        self,
        charter_id: str,
        contract_id: str,
        candidate_artifact_hash: str,
        obs: VerticalObservationBundle,
        rope_delta_min: float,
        finisher_reported_mean: float,
        finisher_reported_se: float,
        resource_metrics: dict[str, float] | None = None,
        baseline_resources: dict[str, float] | None = None,
        resource_ceilings: dict[str, float] | None = None,
        ablation_passed: bool = True,
        is_head_to_head_rebase: bool = False,
        family_override: EProcessFamily | None = None,
        holdout_already_debited: bool = False,
    ) -> GateDecision:
        verdict_id = new_id("vcert")
        diag: list[str] = []

        # Gate 1: Fail-Closed Oracle Independence Invariant (operational security incident, NOT scientific falsification!)
        if self.dag is not None and not self.dag.assert_oracle_independence(candidate_artifact_hash, contract_id):
            diag.append("SECURITY_VIOLATION:ORACLE_LINEAGE_CONTAMINATION")
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict=EpistemicStatus.OPERATIONAL_BLOCKED.value,
                log_e_pos=-700.0, log_e_neg=700.0, e_val=0.0,
                cs_lo=-1.0, cs_hi=0.0, mean_d=0.0, reps=len(obs.paired_deltas),
                diag=diag,
            )

        # Gate 2: Hard Domain Invariants
        if not obs.invariants_passed:
            diag.extend(obs.failed_invariants or ["VERIFIER_INVARIANT_BREACH"])
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict=EpistemicStatus.FALSIFIED_PATH.value,
                log_e_pos=-700.0, log_e_neg=700.0, e_val=0.0,
                cs_lo=-1.0, cs_hi=0.0, mean_d=0.0, reps=len(obs.paired_deltas),
                diag=diag,
            )

        # Gate 3: Reusable DP Holdout Vault (Thresholdout + Renyi DP)
        holdout_raw_mean = float(np.mean(obs.paired_deltas)) if obs.paired_deltas else 0.0
        vault_res = self.vault.evaluate_holdout_query(
            contract_id=contract_id,
            val_mean_delta=finisher_reported_mean,
            holdout_mean_delta=holdout_raw_mean,
            already_debited=holdout_already_debited,
        )
        if not vault_res["allowed"]:
            diag.append(vault_res.get("error", "ORACLE_EXHAUSTED"))
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict="ORACLE_EXHAUSTED",
                log_e_pos=0.0, log_e_neg=0.0, e_val=1.0,
                cs_lo=0.0, cs_hi=0.0, mean_d=0.0, reps=len(obs.paired_deltas),
                diag=diag,
            )

        dp_margin = float(vault_res.get("dp_margin", 0.0))
        thresh_active = bool(vault_res.get("thresholdout_active", False))
        effective_rope = rope_delta_min + dp_margin

        # When Thresholdout is active, center observations on the DP-released estimate so
        # the e-process and CS strictly reflect the privatized Thresholdout release!
        eval_obs = obs
        if thresh_active and obs.paired_deltas and obs.vertical != DomainVertical.FORMAL_MATH_PROOFS:
            shift = float(vault_res["released_delta"]) - holdout_raw_mean
            eval_obs = VerticalObservationBundle(
                vertical=obs.vertical,
                paired_deltas=[d + shift for d in obs.paired_deltas],
                ood_deltas=[d + shift for d in obs.ood_deltas],
                cluster_ids=list(obs.cluster_ids),
                surrogate_deltas=list(obs.surrogate_deltas),
                surrogate_indep_mean=obs.surrogate_indep_mean,
                surrogate_indep_n=obs.surrogate_indep_n,
                surrogate_indep_var=obs.surrogate_indep_var,
                plate_controls=list(obs.plate_controls),
                quantile_indicators=dict(obs.quantile_indicators),
                require_ood=obs.require_ood,
                require_quantiles=obs.require_quantiles,
                min_quantile_samples=obs.min_quantile_samples,
                kernel_passed=obs.kernel_passed,
                invariants_passed=obs.invariants_passed,
                failed_invariants=list(obs.failed_invariants),
            )
            diag.append("THRESHOLDOUT_DP_RELEASE_APPLIED")

        alpha_k_peek = self.elond.peek_current_alpha(obs.vertical)
        adapted = CrossVerticalAdapterRegistry.evaluate_vertical(
            obs=eval_obs,
            rope_delta_min=effective_rope,
            alpha=min(0.05, max(1e-6, alpha_k_peek)),
            family_override=family_override,
        )
        res = adapted.primary_result
        diag.extend(adapted.diagnostic_notes)

        if adapted.incomplete_endpoints:
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict=EpistemicStatus.UNDERDETERMINED_STALLED.value,
                log_e_pos=0.0, log_e_neg=0.0, e_val=1.0,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                diag=diag,
                thresholdout_active=thresh_active,
            )

        # Gate 4: Reproduction Divergence Audit
        divergence = abs(res.mean_delta - finisher_reported_mean)
        pooled_se = math.sqrt(res.se_delta ** 2 + finisher_reported_se ** 2)
        tolerance = max(0.15 * abs(finisher_reported_mean), 2.0 * pooled_se, 0.02)
        if not is_head_to_head_rebase and obs.vertical != DomainVertical.FORMAL_MATH_PROOFS and divergence > tolerance:
            diag.append(f"REPRODUCTION_DIVERGENCE:{divergence:.4f}>{tolerance:.4f}")
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict=EpistemicStatus.OPERATIONAL_BLOCKED.value,
                log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                repro_div=divergence, diag=diag, thresholdout_active=thresh_active,
            )

        # Gate 5: Pareto Dominance & Ablation Attribution Gate
        pareto = self.evaluate_pareto_dominance(
            primary_cs_lower=max(res.cs_lower, res.mean_delta if obs.vertical == DomainVertical.FORMAL_MATH_PROOFS else res.cs_lower),
            rope_delta_min=rope_delta_min,
            candidate_resources=resource_metrics or {},
            baseline_resources=baseline_resources or {},
            resource_ceilings=resource_ceilings or {},
        )
        if not pareto.feasible or not ablation_passed:
            if not pareto.feasible:
                diag.append("PARETO_INFEASIBLE")
            if not ablation_passed:
                diag.append("ABLATION_GATE_FAILED")
            return self._finalize_decision(
                verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
                verdict=EpistemicStatus.FALSIFIED_PATH.value,
                log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
                cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
                repro_div=divergence, diag=diag, thresholdout_active=thresh_active,
            )

        # Gate 6: Partitioned Online e-LOND Multiple-Testing Commit + ROPE
        # Audit fix: verify ROPE conjunction BEFORE crediting discovery R_v!
        rope_ok = (res.cs_lower > rope_delta_min) or (
            obs.vertical == DomainVertical.FORMAL_MATH_PROOFS and math.isinf(res.e_efficacy)
        ) or (res.mean_delta > effective_rope)
        elond_res = self.elond.test_and_commit(
            obs.vertical,
            adapted.combined_e_value,
            record_discovery_if_passed=rope_ok,
        )
        passed_all = bool(elond_res["passed_fdr"]) and rope_ok

        # Audit fix: distinguish scientific futility (cs_upper < rope) from insufficient evidence (UNDERDETERMINED_STALLED)!
        if passed_all:
            verdict = EpistemicStatus.VERIFIED_CLAIM.value
            diag.append("ALL_SIX_CONJUNCTIVE_GATES_PASSED")
        elif res.cs_upper < rope_delta_min or res.e_futility >= (1.0 / self.alpha_futility):
            verdict = EpistemicStatus.FALSIFIED_PATH.value
            diag.append("SEALED_FUTILITY_PROVEN")
        else:
            verdict = EpistemicStatus.UNDERDETERMINED_STALLED.value
            diag.append(f"SEALED_INCONCLUSIVE:E={adapted.combined_e_value:.2f}<req={elond_res['required_e_value']:.2f}")

        return self._finalize_decision(
            verdict_id, charter_id, contract_id, obs.vertical, "VERIFIER_SEALED",
            verdict=verdict,
            log_e_pos=adapted.combined_log_e, log_e_neg=res.log_e_futility, e_val=adapted.combined_e_value,
            cs_lo=res.cs_lower, cs_hi=res.cs_upper, mean_d=res.mean_delta, reps=res.replicates,
            elond_k=elond_res["elond_test_index_k"],
            elond_alpha=elond_res["elond_alpha_k"],
            pareto_supersedes=pareto.supersedes_baseline,
            repro_div=divergence,
            diag=diag,
            thresholdout_active=thresh_active,
        )

    def _finalize_decision(
        self,
        verdict_id: str,
        charter_id: str,
        contract_id: str,
        vertical: DomainVertical,
        stage: str,
        verdict: str,
        log_e_pos: float,
        log_e_neg: float,
        e_val: float,
        cs_lo: float,
        cs_hi: float,
        mean_d: float,
        reps: int,
        continue_refinement: bool = False,
        eta: float = 1.0,
        evoi: float = 1.0,
        elond_k: int | None = None,
        elond_alpha: float | None = None,
        pareto_supersedes: bool = False,
        repro_div: float = 0.0,
        diag: list[str] | None = None,
        thresholdout_active: bool = False,
    ) -> GateDecision:
        now = time.time()
        sign_obj = {
            "verdict_id": verdict_id,
            "charter_id": charter_id,
            "contract_id": contract_id,
            "vertical": vertical.value,
            "stage": stage,
            "verdict": verdict,
            "elond_k": elond_k,
            "elond_alpha": elond_alpha,
            "pareto_supersedes": pareto_supersedes,
            "timestamp": int(now),
        }
        sig = self._sign_decision(sign_obj)
        with self._lock:
            self.audit_log.append({**sign_obj, "observed_e": e_val, "cs_lo": cs_lo, "cs_hi": cs_hi, "sig": sig})
            if self.db_path is not None:
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT OR REPLACE INTO s3_gate_verdict_audit_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            verdict_id, charter_id, contract_id, vertical.value, stage, verdict,
                            elond_k, elond_alpha, min(1e12, e_val) if math.isfinite(e_val) else 1e12,
                            cs_lo, cs_hi, sig, now,
                        ),
                    )
                    conn.execute("COMMIT")
        return GateDecision(
            verdict_id=verdict_id,
            verdict=verdict,
            log_e_efficacy=log_e_pos,
            log_e_futility=log_e_neg,
            e_value=e_val,
            cs_lower=cs_lo,
            cs_upper=cs_hi,
            effect_mean=mean_d,
            replicates=reps,
            continue_refinement=continue_refinement,
            contraction_efficiency_eta=eta,
            evoi_per_credit=evoi,
            diagnostic_codes=list(diag or []),
            elond_test_index_k=elond_k,
            elond_alpha_k=elond_alpha,
            pareto_supersedes_baseline=pareto_supersedes,
            reproduction_divergence=repro_div,
            s3_enclave_signature=sig,
            thresholdout_active=thresholdout_active,
        )
