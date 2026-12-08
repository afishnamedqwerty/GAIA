from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Protocol


# =============================================================================
# 1. Domain Types, Wire Models & Exceptions (Subsystem 4 Section 6)
# =============================================================================

class EpistemicVerdict(str, Enum):
    PROMOTE = "PROMOTE"
    PASS_LOCAL = "PASS_LOCAL"
    VERIFIED_CLAIM = "VERIFIED_CLAIM"
    FIXTURE_VERIFIED = "FIXTURE_VERIFIED"
    FALSIFIED_PATH = "FALSIFIED_PATH"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNDERDETERMINED_STALLED = "UNDERDETERMINED_STALLED"
    OPERATIONAL_BLOCKED = "OPERATIONAL_BLOCKED"
    REBASE_REQUIRED = "REBASE_REQUIRED"
    ORACLE_EXHAUSTED = "ORACLE_EXHAUSTED"


class DedupAction(str, Enum):
    DEDUP_KILL = "DEDUP_KILL"
    MERGE_VARIANT = "MERGE_VARIANT"
    ALLOW_ORTHOGONAL = "ALLOW_ORTHOGONAL"


class MetaDisposition(str, Enum):
    ACCEPT = "ACCEPT"
    MINOR_REVISE = "MINOR_REVISE"
    MAJOR_PIVOT = "MAJOR_PIVOT"
    REJECT = "REJECT"


class HarnessStatus(str, Enum):
    OK = "OK"
    RUNTIME_ERR = "RUNTIME_ERR"
    INVARIANT_BREACH = "INVARIANT_BREACH"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"


class FencingRevokedError(RuntimeError):
    """Raised immediately when etcd lease renewal fails or fencing token is superseded."""


class BudgetExhaustedError(RuntimeError):
    """Raised when charter compute/token credits reach zero."""


class MetricHallucinationError(ValueError):
    """Raised when ungrounded numeric literals appear in compiled Results/Tables."""


@dataclass(frozen=True)
class FalsifiedPrior:
    claim_id: str
    intervention_op: str
    failure_taxonomy: tuple[str, ...]
    cs_upper_bound: float
    assumption_hashes: frozenset[str]


@dataclass(frozen=True)
class CharterPacket:
    charter_id: str
    topic_id: str
    vertical: str
    dag_epoch_read: int
    lease_id: str
    fencing_token: int
    target_baseline_claim_id: str
    baseline_artifact_hash: str
    baseline_metric_mean: float
    evaluation_contract_id: str
    oracle_lineage_hashes: frozenset[str]
    rope_delta_min: float
    max_budget_credits: float
    max_refinement_rounds: int
    active_assumption_hashes: frozenset[str]
    negative_priors: tuple[FalsifiedPrior, ...]
    cross_vertical_hints: tuple[dict[str, Any], ...]
    baseline_context_text: str
    baseline_ast_index: str
    lease_key: str = ""
    source_layer0_work_id: str | None = None


@dataclass
class MechanismSpec:
    bottleneck_ref: str
    causal_hypothesis: str
    ast_targets: tuple[str, ...]
    intervention_plan: str
    expected_components: tuple[str, ...]
    bottleneck_vec: list[float]
    mechanism_vec: list[float]

    def canonical_key(self, baseline_id: str, contract_id: str) -> str:
        payload = f"{baseline_id}|{contract_id}|{'|'.join(sorted(self.ast_targets))}|{'|'.join(sorted(self.expected_components))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class SignedExperimentRun:
    run_id: str
    stage: str
    status: HarnessStatus
    artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    metric_series: tuple[float, ...]
    mean_gain: float
    se_gain: float
    resource_vector: dict[str, float]
    invariants_passed: bool
    invariant_details: list[dict[str, Any]]
    truncated_stderr: str
    cost_credits: float
    harness_signature: str
    ood_series: tuple[float, ...] = ()
    surrogate_series: tuple[float, ...] = ()
    surrogate_indep_mean: float | None = None
    plate_controls: tuple[dict[str, float], ...] = ()
    quantile_indicators: dict[str, tuple[float, ...]] = None  # type: ignore[assignment]
    evidence_mode: str = "SIMULATION_FIXTURE"
    executor_id: str = ""
    signer_key_id: str = ""
    signer_public_key_hex: str = ""
    dsse_payload_type: str = ""
    receipt_payload_utf8: str = ""
    ordered_observations_digest: str = ""


@dataclass
class SAVIGateResult:
    verdict: EpistemicVerdict
    e_value: float
    cs_lower: float
    cs_upper: float
    effect_mean: float
    replicates: int
    continue_refinement: bool = False
    termination_reason: str = ""
    elond_test_index_k: int | None = None
    elond_alpha_k: float | None = None
    pareto_supersedes: bool = True
    thresholdout_active: bool = False


@dataclass
class ScoutCheckpoint:
    charter_id: str
    dag_epoch_read: int
    candidate_artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    mechanism: MechanismSpec
    subset_run: SignedExperimentRun
    subset_savi: SAVIGateResult
    compressed_trace: str
    active_patch: str = ""


@dataclass
class ClaimToLogBinding:
    macro_token: str
    run_id: str
    metric_key: str
    rendered_value: str
    harness_signature: str


@dataclass
class FinisherBundle:
    charter_id: str
    topic_id: str
    vertical: str
    lease_id: str
    fencing_token: int
    dag_epoch_read: int
    target_baseline_claim_id: str
    evaluation_contract_id: str
    final_artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    lockfile_hash: str
    manuscript_tex: str
    manuscript_pdf_hash: str
    mechanism: MechanismSpec
    fullset_run: SignedExperimentRun
    fullset_savi: SAVIGateResult
    ablation_report: dict[str, Any]
    metric_bindings: tuple[ClaimToLogBinding, ...]
    rebase_mode: str = "NONE"  # NONE | COMPOSITIONAL_MERGE | HEAD_TO_HEAD_VERIFIER
    lease_key: str = ""
    manuscript_pdf_bytes: bytes = b""
    final_patch: str = ""
    active_assumption_hashes: frozenset[str] = frozenset()
    source_layer0_work_id: str | None = None
    baseline_artifact_hash: str = ""
    evidence_mode: str = "SIMULATION_FIXTURE"
    verifier_lease_id: str = ""
    verifier_lease_key: str = ""
    verifier_fencing_token: int = 0
    bundle_digest: str = ""
    lockfile_content: str = ""


@dataclass
class VerifierAttestation:
    charter_id: str
    final_artifact_hash: str
    dag_epoch_verified: int
    verdict: EpistemicVerdict
    sealed_savi: SAVIGateResult
    reproduction_divergence: float
    failure_taxonomy: tuple[str, ...]
    ed25519_signature: str
    verifier_key_id: str = "tier4c_verifier_hsm_v1"
    canonical_payload: bytes = b""
    committed_claim_id: str | None = None
    committed_dag_epoch: int | None = None


# =============================================================================
# 2. Cross-Subsystem Client Protocols
# =============================================================================

class LeaseManagerClient(Protocol):
    async def renew(self, lease_id: str, fencing_token: int) -> bool: ...
    async def upgrade_to_exclusive(self, charter: CharterPacket, checkpoint: ScoutCheckpoint) -> tuple[str, str, int]: ...
    async def transfer_to_verifier(
        self,
        finisher_lease_id: str,
        finisher_fencing_token: int,
        bundle_digest: str,
        candidate_artifact_hash: str,
        baseline_artifact_hash: str,
        contract_id: str,
    ) -> tuple[str, str, int]: ...
    async def release(self, lease_id: str, fencing_token: int) -> None: ...


class AntiDedupClient(Protocol):
    async def check_proposal(
        self, charter: CharterPacket, canonical_key: str, mechanism: MechanismSpec, assumptions: frozenset[str]
    ) -> tuple[DedupAction, str | None]: ...


class StatGateClient(Protocol):
    async def eval_subset(
        self, charter: CharterPacket, run: SignedExperimentRun, rope_delta: float, round_idx: int
    ) -> SAVIGateResult: ...
    async def eval_fullset(
        self, charter: CharterPacket, run: SignedExperimentRun, rope_delta: float, round_idx: int,
        prev_width: float | None, next_cost: float, topic_id: str
    ) -> SAVIGateResult: ...
    async def eval_ablation_component(
        self, full_run: SignedExperimentRun, ablated_run: SignedExperimentRun
    ) -> SAVIGateResult: ...
    async def reserve_holdout_query(self, contract_id: str) -> tuple[bool, bool]: ...
    async def commit_elond_verdict(
        self, vertical: str, contract_id: str, candidate_artifact_hash: str,
        sealed_run: SignedExperimentRun, finisher_mean: float, finisher_se: float,
        use_thresholdout: bool, rope_delta: float, is_rebase: bool = False
    ) -> SAVIGateResult: ...


class ExecutionHarnessClient(Protocol):
    async def execute(
        self, charter_id: str, contract_id: str, stage: str,
        baseline_hash: str, intervention_patch: str, replicates: int,
        lease_id: str, fencing_token: int, vertical: str = "ML_AI_SYSTEMS",
        caller_role: str = "scout", candidate_artifact_hash: str | None = None,
        experiment_salt: str = "", replicate_start_idx: int = 0,
    ) -> SignedExperimentRun: ...
    async def append_replicates_async(
        self, parent_execution_id: str, additional_replicates: int,
        lease_id: str, fencing_token: int, caller_role: str = "finisher",
    ) -> SignedExperimentRun: ...
    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool: ...


class DAGCommitClient(Protocol):
    async def stage_candidate_artifact(self, bundle: FinisherBundle) -> None: ...
    async def get_transitive_artifact_lineage(self, artifact_hash: str) -> frozenset[str]: ...
    async def verify_layer0_citations(self, citation_keys: list[str]) -> list[str]: ...
    async def commit_falsified(
        self, charter: CharterPacket, taxonomy: list[str], stats: dict[str, Any], mechanism: MechanismSpec | None = None
    ) -> None: ...
    async def commit_stalled(
        self, charter: CharterPacket, reason: str, stats: dict[str, Any], mechanism: MechanismSpec | None = None
    ) -> None: ...
    async def commit_operational_incident(
        self, charter: CharterPacket, reason: str, stats: dict[str, Any], mechanism: MechanismSpec | None = None
    ) -> None: ...
    async def get_superseding_claim(self, claim_id: str, since_epoch: int) -> dict[str, Any] | None: ...
    async def commit_attestation(self, attestation: VerifierAttestation, bundle: FinisherBundle) -> tuple[str, int]: ...


class EventBusClient(Protocol):
    async def publish_sibling_proposal(self, topic_id: str, parent_charter_id: str, spec: MechanismSpec) -> None: ...
    async def publish_child_charter(self, topic_id: str, parent_charter_id: str, critique: str) -> None: ...
    async def enqueue_finisher(
        self, charter: CharterPacket, checkpoint: ScoutCheckpoint, lease_id: str, lease_key: str, fencing_token: int
    ) -> None: ...
    async def dispatch_verifier(self, bundle: FinisherBundle) -> None: ...


class LLMRouter(Protocol):
    async def complete_json(
        self, tier: str, role: str, prompt: str, schema: dict[str, Any]
    ) -> tuple[dict[str, Any], float]: ...


# =============================================================================
# 3. Fencing Guard, Budget Tracker, Context Packer & SwarmCCRPrimitive
# =============================================================================

class FencingLeaseGuard:
    """Background lease heartbeat enforcing split-brain safety across async stages."""

    def __init__(self, client: LeaseManagerClient, lease_id: str, fencing_token: int, interval_s: float = 30.0):
        self._client = client
        self.lease_id = lease_id
        self.fencing_token = fencing_token
        self._interval_s = interval_s
        self._revoked = False
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def assert_valid(self) -> None:
        if self._revoked:
            raise FencingRevokedError(f"Lease {self.lease_id} (token={self.fencing_token}) revoked.")

    async def _heartbeat_loop(self) -> None:
        consecutive_misses = 0
        while True:
            await asyncio.sleep(self._interval_s)
            try:
                ok = await self._client.renew(self.lease_id, self.fencing_token)
                if ok:
                    consecutive_misses = 0
                else:
                    consecutive_misses += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                consecutive_misses += 1
            if consecutive_misses >= 2:
                self._revoked = True
                return


class BudgetLedger:
    def __init__(self, max_credits: float):
        self.max_credits = max_credits
        self.spent_credits = 0.0

    def debit(self, amount: float) -> None:
        self.spent_credits += max(0.0, amount)
        if self.spent_credits > self.max_credits:
            raise BudgetExhaustedError(f"Spent {self.spent_credits:.2f} > cap {self.max_credits:.2f}")

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_credits - self.spent_credits)


class ContextBudgetPacker:
    """Enforces Hazard #4 mitigation: Assumption-filtered priors <= 15% of Stage 1 prompt window."""

    def __init__(self, max_tokens: int = 64_000):
        self.max_tokens = max_tokens

    @staticmethod
    def _approx_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    @staticmethod
    def _truncate(text: str, token_cap: int) -> str:
        char_cap = token_cap * 4
        return text[:char_cap] if len(text) > char_cap else text

    def build_stage1_context(self, charter: CharterPacket) -> str:
        baseline_cap = int(self.max_tokens * 0.40)
        ast_cap = int(self.max_tokens * 0.20)
        prior_cap = int(self.max_tokens * 0.15)
        hint_cap = int(self.max_tokens * 0.10)

        applicable_priors = [
            p for p in charter.negative_priors
            if p.assumption_hashes.issubset(charter.active_assumption_hashes)
        ]
        prior_lines: list[str] = []
        used_prior_tokens = 0
        for p in sorted(applicable_priors, key=lambda x: x.cs_upper_bound):
            line = (
                f"- OP={p.intervention_op} | MODE={','.join(p.failure_taxonomy)} "
                f"| CS_UPPER={p.cs_upper_bound:.4f}"
            )
            toks = self._approx_tokens(line)
            if used_prior_tokens + toks > prior_cap:
                break
            prior_lines.append(line)
            used_prior_tokens += toks

        return "\n\n".join(
            [
                "## BASELINE & CONTRACT\n" + self._truncate(charter.baseline_context_text, baseline_cap),
                "## BASELINE AST INDEX\n" + self._truncate(charter.baseline_ast_index, ast_cap),
                "## DO-NOT-REPEAT FALSIFIED PRIORS (ASSUMPTION-SCOPED)\n" + ("\n".join(prior_lines) or "None"),
                "## CROSS-VERTICAL ANALOGIES\n" + self._truncate(json.dumps(list(charter.cross_vertical_hints)), hint_cap),
            ]
        )


class SwarmCCRPrimitive:
    """Refactored ScientistTwo (candidate, critic, refine) primitive with fencing & budget safety."""

    def __init__(self, llm: LLMRouter, guard: FencingLeaseGuard, ledger: BudgetLedger):
        self.llm = llm
        self.guard = guard
        self.ledger = ledger

    async def execute(
        self,
        stage_name: str,
        tier: str,
        initial_prompt: str,
        candidate_schema: dict[str, Any],
        critic_prompt_fn: Callable[[dict[str, Any]], str],
        refine_prompt_fn: Callable[[dict[str, Any], str], str],
        max_rounds: int = 3,
    ) -> dict[str, Any] | None:
        self.guard.assert_valid()
        candidate, cost = await self.llm.complete_json(tier, f"{stage_name}_candidate", initial_prompt, candidate_schema)
        self.ledger.debit(cost)

        critic_schema = {"verdict": "accept|refine|reject", "feedback": "string"}
        for _ in range(max_rounds):
            self.guard.assert_valid()
            critique, c_cost = await self.llm.complete_json(
                "MODEL_TIER_FAST", f"{stage_name}_critic", critic_prompt_fn(candidate), critic_schema
            )
            self.ledger.debit(c_cost)
            verdict = critique.get("verdict")
            if verdict == "accept":
                return candidate
            if verdict == "reject":
                return None
            self.guard.assert_valid()
            candidate, r_cost = await self.llm.complete_json(
                tier, f"{stage_name}_refine", refine_prompt_fn(candidate, critique.get("feedback", "")), candidate_schema
            )
            self.ledger.debit(r_cost)
        return candidate
