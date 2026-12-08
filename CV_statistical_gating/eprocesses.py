from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np


class EProcessFamily(str, Enum):
    BETTING_ONS = "BETTING_ONS"
    SELF_NORMALIZED_SYMMETRIC = "SELF_NORMALIZED_SYMMETRIC"
    CATONI_HEAVY_TAIL = "CATONI_HEAVY_TAIL"
    QUANTILE_BETTING = "QUANTILE_BETTING"
    DETERMINISTIC_KERNEL = "DETERMINISTIC_KERNEL"


@dataclass
class EProcessResult:
    family: EProcessFamily
    replicates: int
    mean_delta: float
    se_delta: float
    log_e_efficacy: float
    log_e_futility: float
    e_efficacy: float
    e_futility: float
    cs_lower: float
    cs_upper: float
    clipped_observations: int = 0
    intersection_empty_audit: bool = False


def _safe_exp(log_val: float) -> float:
    if math.isinf(log_val):
        return float("inf") if log_val > 0 else 0.0
    if log_val > 700.0:
        return float("inf")
    if log_val < -700.0:
        return 0.0
    return math.exp(log_val)


def _catoni_phi(u: float) -> float:
    if u >= 0.0:
        return math.log1p(u + 0.5 * u * u)
    return -math.log1p(-u + 0.5 * u * u)


def eval_betting_ons_log_e(
    deltas: Sequence[float],
    m: float,
    bounds: tuple[float, float] = (-1.0, 1.0),
    c_cap: float = 0.75,
) -> float:
    """Family A: Waudby-Smith & Ramdas Predictable Plug-in Betting Martingale with ONS updates.

    Tests H0+: E[clip(D_i, a, b)] <= m against H1+: E[clip(D_i, a, b)] > m.
    Returns log(E_t^+(m)) in numerically stable log-space.
    """
    a, b = bounds
    width = max(1e-9, b - a)
    mu0 = (m - a) / width
    if mu0 <= 1e-9:
        return 0.0
    if mu0 >= 1.0 - 1e-9:
        return -50.0

    lam = 0.0
    A = 0.01
    log_e = 0.0
    ons_step = 2.0 / (2.0 - math.log(3.0))
    lam_max = c_cap / mu0

    for d in deltas:
        z = min(1.0, max(0.0, (float(d) - a) / width))
        diff = z - mu0
        factor = 1.0 + lam * diff
        if factor <= 1e-12:
            return -700.0
        log_e += math.log(factor)
        g = -diff / factor
        A += g * g
        lam = min(lam_max, max(0.0, lam - ons_step * (g / A)))

    return max(-700.0, min(700.0, log_e))


def eval_self_normalized_symmetric_log_e(
    deltas: Sequence[float],
    m: float,
    rho0: float = 1e-3,
    lam_max: float = 20.0,
) -> float:
    """Family B: One-Sided Self-Normalized Symmetric e-Process (unbounded, unknown variance)."""
    log_e = 0.0
    sum_d = 0.0
    sum_sq_dev = 0.0

    for idx, raw_d in enumerate(deltas):
        d = float(raw_d)
        if idx == 0:
            lam = 0.0
        else:
            mu_hat = sum_d / idx
            nu_hat = sum_sq_dev / idx
            raw_lam = max(0.0, mu_hat - m) / (nu_hat + rho0)
            lam = min(lam_max, max(0.0, raw_lam))

        dev = d - m
        log_e += lam * dev - 0.5 * (lam * dev) ** 2
        sum_d += d
        sum_sq_dev += dev * dev

    return max(-700.0, min(700.0, log_e))


def eval_catoni_heavy_tail_log_e(
    deltas: Sequence[float],
    m: float,
    variance_bound: float = 1.0,
    second_moment_bound: float | None = None,
    lam_max: float = 5.0,
) -> float:
    """Family C: Catoni Heavy-Tailed e-Process using a certified second-moment bound v_tot.

    When second_moment_bound is supplied, uses it directly as the certified upper bound on
    E[(D_i - m)^2 | F_{i-1}]. Otherwise uses a conservative envelope over variance_bound + (m)^2.
    """
    v_cert = max(1e-6, float(second_moment_bound if second_moment_bound is not None else variance_bound))
    log_e = 0.0
    sum_d = 0.0

    for idx, raw_d in enumerate(deltas):
        d = float(raw_d)
        if idx == 0:
            lam = 0.0
            mu_hat = m
        else:
            mu_hat = sum_d / idx
            # Conservative certified second-moment envelope (never smaller than v_cert)
            v_tot = v_cert + max(0.0, (mu_hat - m) ** 2)
            lam = min(lam_max, max(0.0, (mu_hat - m) / max(1e-6, v_tot)))

        u = lam * (d - m)
        denom = 1.0 + 0.5 * (lam * lam) * (v_cert + (mu_hat - m) ** 2)
        log_e += _catoni_phi(u) - math.log(denom)
        sum_d += d

    return max(-700.0, min(700.0, log_e))


def eval_quantile_betting_log_e(
    indicators_z: Sequence[float],
    m: float | None = None,
    tau: float = 0.95,
) -> float:
    """Family D: Tail Quantile Betting e-Process properly honoring candidate threshold m during CS inversion.

    Tests H0+: P(Z_i = 1) <= m_eff where m_eff = m (if provided in (0,1)) else tau.
    """
    m_eff = tau if m is None else float(m)
    return eval_betting_ons_log_e(indicators_z, m=m_eff, bounds=(0.0, 1.0), c_cap=0.75)


def compute_log_e_one_sided(
    family: EProcessFamily,
    deltas: Sequence[float],
    m: float,
    bounds: tuple[float, float] = (-1.0, 1.0),
    variance_bound: float = 1.0,
    quantile_tau: float = 0.95,
) -> float:
    if family == EProcessFamily.BETTING_ONS:
        return eval_betting_ons_log_e(deltas, m=m, bounds=bounds)
    if family == EProcessFamily.SELF_NORMALIZED_SYMMETRIC:
        return eval_self_normalized_symmetric_log_e(deltas, m=m)
    if family == EProcessFamily.CATONI_HEAVY_TAIL:
        return eval_catoni_heavy_tail_log_e(deltas, m=m, variance_bound=variance_bound)
    if family == EProcessFamily.QUANTILE_BETTING:
        return eval_quantile_betting_log_e(deltas, m=m, tau=quantile_tau)
    if family == EProcessFamily.DETERMINISTIC_KERNEL:
        if not deltas:
            return 0.0
        return float("inf") if all(d >= 1.0 for d in deltas) else -700.0
    raise ValueError(f"Unknown EProcessFamily: {family}")


def compute_required_replicates(
    family: EProcessFamily,
    expected_delta: float,
    rope_delta_min: float,
    noise_std: float,
    target_alpha: float,
    quantile_tau: float = 0.95,
    bounds: tuple[float, float] = (-1.0, 1.0),
) -> int:
    """Power Calibration Calculator: minimum powered replicate count n_req to clear E >= 1 / target_alpha.

    Eliminates underpowered fixed replicate counts across heterogeneous verticals & e-LOND hurdles.
    """
    if family == EProcessFamily.DETERMINISTIC_KERNEL:
        return 1
    target_nats = math.log(1.0 / max(1e-12, target_alpha))
    margin = max(1e-4, expected_delta - rope_delta_min)

    if family == EProcessFamily.QUANTILE_BETTING:
        # Per-hit log-growth of capped c=0.75 bet at null prob tau when true hit prob -> 1.0
        max_lam = 0.75 / max(1e-4, quantile_tau)
        per_hit = math.log(1.0 + max_lam * max(1e-4, 1.0 - quantile_tau))
        return max(30, int(math.ceil(1.25 * target_nats / max(1e-6, per_hit))))

    if family == EProcessFamily.SELF_NORMALIZED_SYMMETRIC:
        # Expected growth per replicate ~ min(0.45, 0.5 * (margin^2) / (margin^2 + noise_std^2))
        per_rep = min(0.42, 0.5 * (margin ** 2) / max(1e-9, margin ** 2 + noise_std ** 2))
        return max(12, int(math.ceil(1.30 * target_nats / max(1e-4, per_rep))) + 2)

    if family == EProcessFamily.BETTING_ONS:
        width = max(1e-6, bounds[1] - bounds[0])
        z_margin = margin / width
        z_sd = max(1e-4, noise_std / width)
        per_rep = min(0.40, 0.45 * (z_margin ** 2) / max(1e-9, z_margin ** 2 + z_sd ** 2))
        return max(12, int(math.ceil(1.35 * target_nats / max(1e-4, per_rep))) + 2)

    # CATONI_HEAVY_TAIL
    per_rep = min(0.35, 0.40 * (margin ** 2) / max(1e-9, margin ** 2 + 1.5 * noise_std ** 2))
    return max(12, int(math.ceil(1.35 * target_nats / max(1e-4, per_rep))) + 2)


class RunningEProcess:
    """Stateful anytime-valid e-process with Running-Intersection Confidence Sequences (Section 2.3)."""

    def __init__(
        self,
        family: EProcessFamily,
        rope_delta_min: float = 0.02,
        bounds: tuple[float, float] = (-1.0, 1.0),
        variance_bound: float = 1.0,
        quantile_tau: float = 0.95,
    ):
        self.family = family
        self.rope_delta_min = rope_delta_min
        self.bounds = bounds
        self.variance_bound = variance_bound
        self.quantile_tau = quantile_tau
        self.observations: list[float] = []
        self.running_cs_lower: float = -1e9
        self.running_cs_upper: float = 1e9
        self.prev_half_width: float | None = None
        self.prev_replicates: int = 0
        self.consecutive_stalls: int = 0

    def update(self, new_deltas: Sequence[float], alpha: float = 0.05) -> EProcessResult:
        self.observations.extend(float(x) for x in new_deltas)
        return self.evaluate(alpha=alpha)

    def evaluate(self, alpha: float = 0.05) -> EProcessResult:
        n = len(self.observations)
        if n == 0:
            return EProcessResult(
                family=self.family,
                replicates=0,
                mean_delta=0.0,
                se_delta=1.0,
                log_e_efficacy=0.0,
                log_e_futility=0.0,
                e_efficacy=1.0,
                e_futility=1.0,
                cs_lower=self.running_cs_lower,
                cs_upper=self.running_cs_upper,
            )

        arr = np.asarray(self.observations, dtype=np.float64)
        clipped_count = 0
        if self.family == EProcessFamily.BETTING_ONS:
            a, b = self.bounds
            clipped_arr = np.clip(arr, a, b)
            clipped_count = int(np.sum((arr < a) | (arr > b)))
            # Report mean of the exact clipped estimand tested by BETTING_ONS
            mean_d = float(np.mean(clipped_arr))
            std_d = float(np.std(clipped_arr, ddof=1)) if n > 1 else 0.0
        else:
            mean_d = float(np.mean(arr))
            std_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se_d = std_d / math.sqrt(n) if n > 1 else 0.0

        if self.family == EProcessFamily.DETERMINISTIC_KERNEL:
            passed = all(x >= 1.0 for x in self.observations)
            if passed:
                self.running_cs_lower = 1.0
                self.running_cs_upper = 1.0
                return EProcessResult(
                    family=self.family,
                    replicates=n,
                    mean_delta=1.0,
                    se_delta=0.0,
                    log_e_efficacy=float("inf"),
                    log_e_futility=-700.0,
                    e_efficacy=float("inf"),
                    e_futility=0.0,
                    cs_lower=1.0,
                    cs_upper=1.0,
                )
            return EProcessResult(
                family=self.family,
                replicates=n,
                mean_delta=0.0,
                se_delta=0.0,
                log_e_efficacy=-700.0,
                log_e_futility=float("inf"),
                e_efficacy=0.0,
                e_futility=float("inf"),
                cs_lower=0.0,
                cs_upper=0.0,
            )

        m_test = self.quantile_tau if self.family == EProcessFamily.QUANTILE_BETTING else self.rope_delta_min
        log_e_pos = compute_log_e_one_sided(
            self.family,
            self.observations,
            m=m_test,
            bounds=self.bounds,
            variance_bound=self.variance_bound,
            quantile_tau=self.quantile_tau,
        )
        if self.family == EProcessFamily.QUANTILE_BETTING:
            # Futility for Bernoulli indicators Z_i in [0, 1] uses 1 - Z_i against 1 - tau
            neg_obs = [1.0 - x for x in self.observations]
            log_e_neg = eval_betting_ons_log_e(neg_obs, m=1.0 - m_test, bounds=(0.0, 1.0))
        else:
            neg_obs = [-x for x in self.observations]
            neg_bounds = (-self.bounds[1], -self.bounds[0])
            log_e_neg = compute_log_e_one_sided(
                self.family,
                neg_obs,
                m=-m_test,
                bounds=neg_bounds,
                variance_bound=self.variance_bound,
                quantile_tau=1.0 - self.quantile_tau,
            )

        raw_lo, raw_hi = self._invert_confidence_sequence(alpha=alpha, mean_d=mean_d, std_d=std_d)
        new_lo = max(self.running_cs_lower, raw_lo)
        new_hi = min(self.running_cs_upper, raw_hi)
        intersection_empty = False
        if new_lo > new_hi:
            # Explicit audit flag rather than silent coverage reset!
            intersection_empty = True
            self.running_cs_lower = min(raw_lo, raw_hi)
            self.running_cs_upper = max(raw_lo, raw_hi)
        else:
            self.running_cs_lower = new_lo
            self.running_cs_upper = new_hi

        return EProcessResult(
            family=self.family,
            replicates=n,
            mean_delta=mean_d,
            se_delta=se_d,
            log_e_efficacy=log_e_pos,
            log_e_futility=log_e_neg,
            e_efficacy=_safe_exp(log_e_pos),
            e_futility=_safe_exp(log_e_neg),
            cs_lower=self.running_cs_lower,
            cs_upper=self.running_cs_upper,
            clipped_observations=clipped_count,
            intersection_empty_audit=intersection_empty,
        )

    def _invert_confidence_sequence(self, alpha: float, mean_d: float, std_d: float) -> tuple[float, float]:
        log_thresh = math.log(2.0 / max(1e-12, alpha))
        tol = 1e-5 * max(self.rope_delta_min, 1e-3)

        if self.family == EProcessFamily.BETTING_ONS:
            dom_lo, dom_hi = self.bounds
        elif self.family == EProcessFamily.QUANTILE_BETTING:
            dom_lo, dom_hi = 0.0, 1.0
        else:
            span = max(2.0, 12.0 * max(std_d, abs(mean_d), 0.1))
            dom_lo, dom_hi = mean_d - span, mean_d + span

        # Lower CS bound: inf { m : log E_t^+(m) < log(2/alpha) }
        lo_l, hi_l = dom_lo, min(dom_hi, mean_d)
        if compute_log_e_one_sided(self.family, self.observations, lo_l, self.bounds, self.variance_bound, self.quantile_tau) < log_thresh:
            cs_lo = lo_l
        else:
            for _ in range(42):
                mid = 0.5 * (lo_l + hi_l)
                val = compute_log_e_one_sided(
                    self.family, self.observations, mid, self.bounds, self.variance_bound, self.quantile_tau
                )
                if val >= log_thresh:
                    lo_l = mid
                else:
                    hi_l = mid
                if (hi_l - lo_l) <= tol:
                    break
            cs_lo = hi_l

        # Upper CS bound: sup { m : log E_t^-(m) < log(2/alpha) }
        lo_u, hi_u = max(dom_lo, mean_d), dom_hi
        if self.family == EProcessFamily.QUANTILE_BETTING:
            comp_obs = [1.0 - x for x in self.observations]
            if eval_betting_ons_log_e(comp_obs, 1.0 - hi_u, (0.0, 1.0)) < log_thresh:
                cs_hi = hi_u
            else:
                for _ in range(42):
                    mid = 0.5 * (lo_u + hi_u)
                    if eval_betting_ons_log_e(comp_obs, 1.0 - mid, (0.0, 1.0)) >= log_thresh:
                        hi_u = mid
                    else:
                        lo_u = mid
                    if (hi_u - lo_u) <= tol:
                        break
                cs_hi = lo_u
        else:
            neg_obs = [-x for x in self.observations]
            neg_bounds = (-self.bounds[1], -self.bounds[0])
            if compute_log_e_one_sided(self.family, neg_obs, -hi_u, neg_bounds, self.variance_bound, 1.0 - self.quantile_tau) < log_thresh:
                cs_hi = hi_u
            else:
                for _ in range(42):
                    mid = 0.5 * (lo_u + hi_u)
                    val = compute_log_e_one_sided(
                        self.family, neg_obs, -mid, neg_bounds, self.variance_bound, 1.0 - self.quantile_tau
                    )
                    if val >= log_thresh:
                        hi_u = mid
                    else:
                        lo_u = mid
                    if (hi_u - lo_u) <= tol:
                        break
                cs_hi = lo_u

        return cs_lo, cs_hi
