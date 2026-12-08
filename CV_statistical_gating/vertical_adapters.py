from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from GAIA_engine.models import DomainVertical
from CV_statistical_gating.eprocesses import EProcessFamily, EProcessResult, RunningEProcess


@dataclass
class VerticalObservationBundle:
    vertical: DomainVertical
    paired_deltas: list[float]
    ood_deltas: list[float] = field(default_factory=list)
    cluster_ids: list[str] = field(default_factory=list)
    # Physics multi-fidelity control variate fields
    surrogate_deltas: list[float] = field(default_factory=list)
    surrogate_indep_mean: float | None = None
    surrogate_indep_n: int = 200
    surrogate_indep_var: float = 0.0
    # Comp-Bio wet-lab plate Z'-factor fields
    plate_controls: list[dict[str, float]] = field(default_factory=list)  # [{mu_pos, sd_pos, mu_neg, sd_neg}]
    # Systems multi-quantile fields
    quantile_indicators: dict[str, list[float]] = field(default_factory=dict)
    # Mandatory endpoint contracts (fail incomplete rather than silently dropping)
    require_ood: bool = False
    require_quantiles: tuple[str, ...] = ()
    min_quantile_samples: int = 50
    # Formal math proof kernel fields
    kernel_passed: bool | None = None
    invariants_passed: bool = True
    failed_invariants: list[str] = field(default_factory=list)


@dataclass
class AdaptedStatOutcome:
    effective_deltas: list[float]
    primary_result: EProcessResult
    ood_result: EProcessResult | None = None
    combined_log_e: float = 0.0
    combined_e_value: float = 1.0
    consumes_fdr_budget: bool = True
    rejected_plates: int = 0
    control_variate_beta_last: float | None = None
    incomplete_endpoints: bool = False
    diagnostic_notes: list[str] = field(default_factory=list)


def compute_plate_z_prime(mu_pos: float, sd_pos: float, mu_neg: float, sd_neg: float) -> float:
    denom = abs(mu_pos - mu_neg)
    if denom < 1e-12:
        return -10.0
    return 1.0 - (3.0 * (abs(sd_pos) + abs(sd_neg))) / denom


def transform_physics_control_variates(
    high_fidelity_deltas: Sequence[float],
    surrogate_deltas: Sequence[float],
    surrogate_indep_mean: float,
    eps_reg: float = 1e-4,
) -> tuple[list[float], float]:
    """Section 3.2: Sequential Multi-Fidelity Control Variates (strictly F_{j-1}-measurable beta_hat).

    D_j = Delta_{H,j} - beta_{j-1} * (Delta_{S,j} - bar_Delta_{S, indep})
    Guarantees E[D_j | F_{j-1}] = E[Delta_{H,j}] identically even under arbitrary surrogate bias.
    """
    n = min(len(high_fidelity_deltas), len(surrogate_deltas))
    if n == 0:
        return list(high_fidelity_deltas), 0.0

    transformed: list[float] = []
    hist_h: list[float] = []
    hist_s: list[float] = []
    beta = 0.0

    for j in range(n):
        dh = float(high_fidelity_deltas[j])
        ds = float(surrogate_deltas[j])
        if j < 2:
            beta = 0.0
        else:
            arr_h = np.asarray(hist_h, dtype=np.float64)
            arr_s = np.asarray(hist_s, dtype=np.float64)
            cov_hs = float(np.mean((arr_h - arr_h.mean()) * (arr_s - arr_s.mean())))
            var_s = float(np.var(arr_s))
            beta = cov_hs / (var_s + eps_reg)
            beta = max(-5.0, min(5.0, beta))

        dj = dh - beta * (ds - surrogate_indep_mean)
        transformed.append(dj)
        hist_h.append(dh)
        hist_s.append(ds)

    return transformed, beta


class CrossVerticalAdapterRegistry:
    """Deterministic statistical estimator adapters for all five primary verticals + OTHER_EMPIRICAL."""

    @staticmethod
    def evaluate_vertical(
        obs: VerticalObservationBundle,
        rope_delta_min: float,
        alpha: float = 0.05,
        family_override: EProcessFamily | None = None,
        bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> AdaptedStatOutcome:
        notes: list[str] = []

        # 1. FORMAL_MATH_PROOFS: Deterministic Proof-Kernel Gate (Zero FDR debit)
        if obs.vertical == DomainVertical.FORMAL_MATH_PROOFS:
            passed = (
                obs.kernel_passed
                if obs.kernel_passed is not None
                else (len(obs.paired_deltas) > 0 and all(x >= 1.0 for x in obs.paired_deltas))
            )
            ep = RunningEProcess(EProcessFamily.DETERMINISTIC_KERNEL, rope_delta_min=rope_delta_min)
            res = ep.update([1.0 if passed else 0.0], alpha=alpha)
            return AdaptedStatOutcome(
                effective_deltas=[1.0 if passed else 0.0],
                primary_result=res,
                combined_log_e=res.log_e_efficacy,
                combined_e_value=res.e_efficacy,
                consumes_fdr_budget=False,
                diagnostic_notes=["FORMAL_KERNEL_ZERO_FDR_DEBIT"],
            )

        # 2. ML_AI_SYSTEMS: Hierarchical cluster-paired + ID/OOD conjunction
        if obs.vertical == DomainVertical.ML_AI_SYSTEMS:
            deltas = list(obs.paired_deltas)
            if obs.cluster_ids and len(obs.cluster_ids) == len(deltas):
                by_cluster: dict[str, list[float]] = {}
                for cid, val in zip(obs.cluster_ids, deltas):
                    by_cluster.setdefault(cid, []).append(val)
                if len(by_cluster) > 1:
                    deltas = [float(np.mean(vals)) for _, vals in sorted(by_cluster.items())]
                    notes.append(f"CLUSTER_AGGREGATED:{len(deltas)}")

            # Variance-adaptive anytime-valid e-process for paired ML deltas (retains BETTING_ONS via family_override)
            fam = family_override or EProcessFamily.SELF_NORMALIZED_SYMMETRIC
            ep_id = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds)
            res_id = ep_id.update(deltas, alpha=alpha)

            res_ood: EProcessResult | None = None
            comb_log_e = res_id.log_e_efficacy
            comb_e = res_id.e_efficacy
            incomplete = False
            if obs.require_ood and not obs.ood_deltas:
                incomplete = True
                notes.append("INCOMPLETE_ENDPOINT:MISSING_MANDATORY_OOD")
                comb_log_e = 0.0
                comb_e = 1.0
            elif obs.ood_deltas:
                ep_ood = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds)
                res_ood = ep_ood.update(obs.ood_deltas, alpha=alpha)
                comb_log_e = min(res_id.log_e_efficacy, res_ood.log_e_efficacy)
                comb_e = min(res_id.e_efficacy, res_ood.e_efficacy)
                notes.append("ML_ID_OOD_CONJUNCTION_APPLIED")

            return AdaptedStatOutcome(
                effective_deltas=deltas,
                primary_result=res_id,
                ood_result=res_ood,
                combined_log_e=comb_log_e,
                combined_e_value=comb_e,
                consumes_fdr_budget=True,
                incomplete_endpoints=incomplete,
                diagnostic_notes=notes,
            )

        # 3. PHYSICS_MATERIALS_CHEM: Sequential Multi-Fidelity Control Variates + Surrogate Mean Variance Propagation
        if obs.vertical == DomainVertical.PHYSICS_MATERIALS_CHEM:
            beta_last: float | None = None
            if obs.surrogate_deltas and obs.surrogate_indep_mean is not None:
                eff_deltas, beta_last = transform_physics_control_variates(
                    obs.paired_deltas, obs.surrogate_deltas, obs.surrogate_indep_mean
                )
                notes.append(f"MULTIFIDELITY_CV_BETA={beta_last:.4f}")
            else:
                eff_deltas = list(obs.paired_deltas)
            fam = family_override or EProcessFamily.SELF_NORMALIZED_SYMMETRIC
            ep = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds)
            res = ep.update(eff_deltas, alpha=alpha)
            if beta_last is not None and obs.surrogate_indep_n > 0 and obs.surrogate_indep_var > 0.0:
                extra_var = (beta_last ** 2) * (obs.surrogate_indep_var / obs.surrogate_indep_n)
                res.se_delta = math.sqrt(res.se_delta ** 2 + extra_var)
                notes.append(f"CV_INDEP_SE_PROPAGATED:{math.sqrt(extra_var):.5f}")
            return AdaptedStatOutcome(
                effective_deltas=eff_deltas,
                primary_result=res,
                combined_log_e=res.log_e_efficacy,
                combined_e_value=res.e_efficacy,
                consumes_fdr_budget=True,
                control_variate_beta_last=beta_last,
                diagnostic_notes=notes,
            )

        # 4. COMP_BIO_WETLAB: Plate Z'-factor Quality Gate + Blocked Contrast Aggregation
        if obs.vertical == DomainVertical.COMP_BIO_WETLAB:
            valid_deltas: list[float] = []
            rejected = 0
            if obs.plate_controls and len(obs.plate_controls) == len(obs.paired_deltas):
                for d, ctrl in zip(obs.paired_deltas, obs.plate_controls):
                    z_p = compute_plate_z_prime(
                        ctrl.get("mu_pos", 1.0),
                        ctrl.get("sd_pos", 0.05),
                        ctrl.get("mu_neg", 0.0),
                        ctrl.get("sd_neg", 0.05),
                    )
                    if z_p >= 0.50:
                        valid_deltas.append(d)
                    else:
                        rejected += 1
                notes.append(f"PLATES_VALID={len(valid_deltas)},REJECTED={rejected}")
            else:
                valid_deltas = list(obs.paired_deltas)

            fam = family_override or EProcessFamily.CATONI_HEAVY_TAIL
            v_bound = max(0.005, 2.0 * (rope_delta_min ** 2))
            ep = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds, variance_bound=v_bound)
            res = ep.update(valid_deltas, alpha=alpha)
            return AdaptedStatOutcome(
                effective_deltas=valid_deltas,
                primary_result=res,
                combined_log_e=res.log_e_efficacy,
                combined_e_value=res.e_efficacy,
                consumes_fdr_budget=True,
                rejected_plates=rejected,
                diagnostic_notes=notes,
            )

        # 5. ALGORITHMS_DISTRIBUTED_SYS: Multi-Quantile Conjunction Gate with Mandatory Endpoint Enforcement
        if obs.vertical == DomainVertical.ALGORITHMS_DISTRIBUTED_SYS:
            fam = family_override or EProcessFamily.SELF_NORMALIZED_SYMMETRIC
            ep_main = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds)
            res_main = ep_main.update(obs.paired_deltas, alpha=alpha)
            comb_log_e = res_main.log_e_efficacy
            comb_e = res_main.e_efficacy
            incomplete = False

            for req_q in obs.require_quantiles:
                z_list = obs.quantile_indicators.get(req_q, [])
                if len(z_list) < obs.min_quantile_samples:
                    incomplete = True
                    notes.append(f"INCOMPLETE_ENDPOINT:QUANTILE_{req_q}_SAMPLES={len(z_list)}<{obs.min_quantile_samples}")

            if incomplete:
                comb_log_e = 0.0
                comb_e = 1.0
            elif obs.quantile_indicators:
                q_log_es: list[float] = []
                q_es: list[float] = []
                tau_map = {"p50": 0.50, "p90": 0.90, "p95": 0.95, "p99": 0.99}
                for q_name, z_list in obs.quantile_indicators.items():
                    if len(z_list) < obs.min_quantile_samples:
                        continue
                    tau = tau_map.get(q_name.lower(), 0.95)
                    q_ep = RunningEProcess(EProcessFamily.QUANTILE_BETTING, rope_delta_min=tau, quantile_tau=tau)
                    q_res = q_ep.update(z_list, alpha=alpha)
                    q_log_es.append(q_res.log_e_efficacy)
                    q_es.append(q_res.e_efficacy)
                if q_log_es:
                    comb_log_e = min(comb_log_e, min(q_log_es))
                    comb_e = min(comb_e, min(q_es))
                    notes.append(f"MULTI_QUANTILE_CONJUNCTION:{sorted(obs.quantile_indicators.keys())}")

            return AdaptedStatOutcome(
                effective_deltas=list(obs.paired_deltas),
                primary_result=res_main,
                combined_log_e=comb_log_e,
                combined_e_value=comb_e,
                consumes_fdr_budget=True,
                incomplete_endpoints=incomplete,
                diagnostic_notes=notes,
            )

        # 6. OTHER_EMPIRICAL default
        fam = family_override or EProcessFamily.SELF_NORMALIZED_SYMMETRIC
        ep = RunningEProcess(fam, rope_delta_min=rope_delta_min, bounds=bounds)
        res = ep.update(obs.paired_deltas, alpha=alpha)
        return AdaptedStatOutcome(
            effective_deltas=list(obs.paired_deltas),
            primary_result=res,
            combined_log_e=res.log_e_efficacy,
            combined_e_value=res.e_efficacy,
            consumes_fdr_budget=True,
            diagnostic_notes=notes,
        )
