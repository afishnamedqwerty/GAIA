from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any, Callable

from scientist_two.manuscript_compiler import GroundedManuscriptCompiler
from scientist_two.types_and_guards import (
    AntiDedupClient,
    BudgetLedger,
    CharterPacket,
    ContextBudgetPacker,
    DAGCommitClient,
    DedupAction,
    EpistemicVerdict,
    EventBusClient,
    ExecutionHarnessClient,
    FencingLeaseGuard,
    FinisherBundle,
    HarnessStatus,
    LLMRouter,
    LeaseManagerClient,
    MechanismSpec,
    MetaDisposition,
    SAVIGateResult,
    ScoutCheckpoint,
    SignedExperimentRun,
    StatGateClient,
    SwarmCCRPrimitive,
    VerifierAttestation,
)


# =============================================================================
# Tier 4A: Scout Pod Runtime (§3.1 + §3.2-Subset + Anti-Dedup Pre-Gate)
# =============================================================================

class ScoutPodRuntime:
    def __init__(
        self,
        llm: LLMRouter,
        leases: LeaseManagerClient,
        dedup: AntiDedupClient,
        stats: StatGateClient,
        harness: ExecutionHarnessClient,
        dag: DAGCommitClient,
        bus: EventBusClient,
    ):
        self.llm, self.leases, self.dedup = llm, leases, dedup
        self.stats, self.harness, self.dag, self.bus = stats, harness, dag, bus
        self.packer = ContextBudgetPacker()

    async def run(self, charter: CharterPacket) -> tuple[EpistemicVerdict, dict[str, Any]]:
        guard = FencingLeaseGuard(self.leases, charter.lease_id, charter.fencing_token)
        ledger = BudgetLedger(charter.max_budget_credits)
        ccr = SwarmCCRPrimitive(self.llm, guard, ledger)
        await guard.start()

        try:
            # Verify Oracle Independence on parent baseline before spending tokens
            lineage = await self.dag.get_transitive_artifact_lineage(charter.baseline_artifact_hash)
            if lineage & charter.oracle_lineage_hashes:
                await self.dag.commit_falsified(charter, ["ORACLE_CONTAMINATION"], {"cost_usd": ledger.spent_credits})
                return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits, "reason": "ORACLE_CONTAMINATION"}

            # Stage 1 (§3.1): Limitation Mining + Seed Synthesis
            stage1_ctx = self.packer.build_stage1_context(charter)
            limitations = await ccr.execute(
                "limitation",
                "MODEL_TIER_FAST",
                f"Identify bottlenecks:\n{stage1_ctx}",
                {"limitations": "list"},
                lambda c: f"Can these guide novel improvements without violating assumptions?\n{c}",
                lambda c, fb: f"Refine limitations given feedback: {fb}\nCurrent: {c}",
            )
            if not limitations:
                await self.dag.commit_stalled(charter, "NO_ACTIONABLE_LIMITATION", {"cost_usd": ledger.spent_credits})
                return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}

            # Anti-Duplication Pre-Gate loop (max 3 orthogonal resampling attempts)
            mechanism: MechanismSpec | None = None
            exclusions: list[str] = []
            for _ in range(3):
                seed_dict = await ccr.execute(
                    "seed_idea",
                    "MODEL_TIER_FAST",
                    f"Generate orthogonal seed mechanism.\nLimitations:{limitations}\nExclude:{exclusions}",
                    {
                        "bottleneck_ref": "str",
                        "causal_hypothesis": "str",
                        "ast_targets": "list",
                        "intervention_plan": "str",
                        "expected_components": "list",
                        "bottleneck_vec": "list",
                        "mechanism_vec": "list",
                    },
                    lambda c: f"Verify novelty and falsifiability:\n{c}",
                    lambda c, fb: f"Improve novelty per feedback: {fb}\nCurrent: {c}",
                )
                if not seed_dict:
                    break
                cand = MechanismSpec(
                    bottleneck_ref=seed_dict["bottleneck_ref"],
                    causal_hypothesis=seed_dict["causal_hypothesis"],
                    ast_targets=tuple(seed_dict["ast_targets"]),
                    intervention_plan=seed_dict["intervention_plan"],
                    expected_components=tuple(seed_dict["expected_components"]),
                    bottleneck_vec=seed_dict["bottleneck_vec"],
                    mechanism_vec=seed_dict["mechanism_vec"],
                )
                key = cand.canonical_key(charter.target_baseline_claim_id, charter.evaluation_contract_id)
                action, hit_id = await self.dedup.check_proposal(charter, key, cand, charter.active_assumption_hashes)
                if action == DedupAction.ALLOW_ORTHOGONAL:
                    mechanism = cand
                    break
                if action == DedupAction.MERGE_VARIANT:
                    await self.bus.publish_sibling_proposal(charter.topic_id, charter.charter_id, cand)
                    return EpistemicVerdict.UNDERDETERMINED_STALLED, {
                        "cost_credits": ledger.spent_credits,
                        "reason": f"MERGED_VARIANT:{hit_id}",
                    }
                exclusions.append(f"Collided with {hit_id}: {cand.causal_hypothesis}")

            if mechanism is None:
                await self.dag.commit_stalled(charter, "DEDUP_EXHAUSTED", {"cost_usd": ledger.spent_credits})
                return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits, "reason": "DEDUP_EXHAUSTED"}

            # Stage 2 (§3.2-Subset): Baseline Reproduction & Subset Screening
            guard.assert_valid()
            base_run = await self.harness.execute(
                charter.charter_id,
                charter.evaluation_contract_id,
                "SUBSET",
                charter.baseline_artifact_hash,
                "BASELINE_REPRO",
                3,
                charter.lease_id,
                charter.fencing_token,
                vertical=charter.vertical,
                caller_role="scout",
            )
            ledger.debit(base_run.cost_credits)
            if base_run.status != HarnessStatus.OK or not base_run.invariants_passed:
                await self.dag.commit_stalled(charter, "BASELINE_REPRO_BROKEN", {"cost_usd": ledger.spent_credits}, mechanism)
                return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits, "reason": "BASELINE_REPRO_BROKEN"}

            patch_res, p_cost = await self.llm.complete_json(
                "MODEL_TIER_CODING",
                "subset_coder",
                f"Implement intervention patch:\n{mechanism}\nAST:\n{charter.baseline_ast_index}",
                {"patch": "string"},
            )
            ledger.debit(p_cost)
            patch = patch_res["patch"]

            eng_repairs = 0
            for round_idx in range(1, charter.max_refinement_rounds + 1):
                guard.assert_valid()
                sub_run = await self.harness.execute(
                    charter.charter_id,
                    charter.evaluation_contract_id,
                    "SUBSET",
                    charter.baseline_artifact_hash,
                    patch,
                    replicates=3 * round_idx,
                    lease_id=charter.lease_id,
                    fencing_token=charter.fencing_token,
                    vertical=charter.vertical,
                    caller_role="scout",
                )
                ledger.debit(sub_run.cost_credits)

                # Engineering-only LLM repair loop (capped at K_eng=4)
                if sub_run.status in (HarnessStatus.RUNTIME_ERR, HarnessStatus.INVARIANT_BREACH):
                    eng_repairs += 1
                    if eng_repairs > 4:
                        await self.dag.commit_falsified(
                            charter,
                            ["ENGINEERING_REPAIR_EXHAUSTED"],
                            {"cost_usd": ledger.spent_credits},
                            mechanism,
                        )
                        return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits}
                    fix_res, f_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING",
                        "eng_repair",
                        f"Fix runtime/invariant error.\nStderr:{sub_run.truncated_stderr}\nInvariants:{sub_run.invariant_details}\nPatch:{patch}",
                        {"patch": "string"},
                    )
                    ledger.debit(f_cost)
                    patch = fix_res["patch"]
                    continue

                savi = await self.stats.eval_subset(charter, sub_run, charter.rope_delta_min, round_idx)
                if savi.verdict == EpistemicVerdict.PROMOTE:
                    checkpoint = ScoutCheckpoint(
                        charter_id=charter.charter_id,
                        dag_epoch_read=charter.dag_epoch_read,
                        candidate_artifact_hash=sub_run.artifact_hash,
                        parent_artifact_hashes=sub_run.parent_artifact_hashes,
                        mechanism=mechanism,
                        subset_run=sub_run,
                        subset_savi=savi,
                        compressed_trace=sub_run.truncated_stderr[:16_000],
                        active_patch=patch,
                    )
                    ex_lease, ex_key, ex_token = await self.leases.upgrade_to_exclusive(charter, checkpoint)
                    await self.bus.enqueue_finisher(charter, checkpoint, ex_lease, ex_key, ex_token)
                    return EpistemicVerdict.PROMOTE, {
                        "cost_credits": ledger.spent_credits,
                        "checkpoint": checkpoint,
                        "finisher_lease_id": ex_lease,
                        "finisher_lease_key": ex_key,
                        "finisher_fencing_token": ex_token,
                    }

                if savi.verdict == EpistemicVerdict.FALSIFIED_PATH:
                    await self.dag.commit_falsified(
                        charter,
                        ["SUBSET_FUTILITY"],
                        {
                            "e_value": savi.e_value,
                            "cs_upper": savi.cs_upper,
                            "cs_lower": savi.cs_lower,
                            "replicates": savi.replicates,
                            "cost_usd": ledger.spent_credits,
                        },
                        mechanism,
                    )
                    return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits, "savi": savi}

                if not savi.continue_refinement:
                    await self.dag.commit_stalled(
                        charter,
                        savi.termination_reason or "SUBSET_STALLED",
                        {"cs_lower": savi.cs_lower, "cs_upper": savi.cs_upper, "cost_usd": ledger.spent_credits},
                        mechanism,
                    )
                    return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits, "savi": savi}

            await self.dag.commit_stalled(charter, "SUBSET_TTL_EXCEEDED", {"cost_usd": ledger.spent_credits}, mechanism)
            return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}
        finally:
            await guard.stop()
            await self.leases.release(charter.lease_id, charter.fencing_token)


# =============================================================================
# Tier 4B: Finisher Pod Runtime (§3.2-Full, §3.3, §3.4, §3.5, §3.6)
# =============================================================================

class FinisherPodRuntime:
    GAMMA_ATTR_PASS = 0.60
    GAMMA_ATTR_FAIL = 0.25
    GAMMA_PRUNE = 0.05
    FORK_DIVERGENCE_THRESHOLD = 0.65

    def __init__(
        self,
        llm: LLMRouter,
        leases: LeaseManagerClient,
        stats: StatGateClient,
        harness: ExecutionHarnessClient,
        dag: DAGCommitClient,
        bus: EventBusClient,
    ):
        self.llm, self.leases, self.stats = llm, leases, stats
        self.harness, self.dag, self.bus = harness, dag, bus
        self.compiler = GroundedManuscriptCompiler(dag)

    @staticmethod
    def _mechanism_divergence(evo: MechanismSpec, base: MechanismSpec) -> float:
        a, b = set(evo.ast_targets), set(base.ast_targets)
        jaccard_dist = 1.0 - (len(a & b) / max(1, len(a | b)))
        dot = sum(x * y for x, y in zip(evo.mechanism_vec, base.mechanism_vec))
        n1 = sum(x * x for x in evo.mechanism_vec) ** 0.5
        n2 = sum(y * y for y in base.mechanism_vec) ** 0.5
        cos_sim = dot / max(1e-9, n1 * n2)
        return jaccard_dist + (1.0 if cos_sim < 0.72 else 0.0)

    async def run(
        self,
        charter: CharterPacket,
        checkpoint: ScoutCheckpoint,
        lease_id: str,
        lease_key: str,
        fencing_token: int,
    ) -> tuple[EpistemicVerdict, dict[str, Any]]:
        guard = FencingLeaseGuard(self.leases, lease_id, fencing_token)
        ledger = BudgetLedger(charter.max_budget_credits * 3.0)
        await guard.start()
        signed_runs: dict[str, SignedExperimentRun] = {checkpoint.subset_run.run_id: checkpoint.subset_run}
        savi_map: dict[str, SAVIGateResult] = {checkpoint.subset_run.run_id: checkpoint.subset_savi}
        rebase_mode = "NONE"

        try:
            active_mech = checkpoint.mechanism
            active_patch = checkpoint.active_patch or f"ARTIFACT_REF:{checkpoint.candidate_artifact_hash}"
            meta_revision_count = 0
            lease_transferred = False
            experiment_salt = hashlib.sha256(f"init:{active_patch}".encode("utf-8")).hexdigest()[:12]

            while True:
                # Mid-flight SOTA preemption check (Hazard #5: AST Orthogonality Triage)
                superseding = await self.dag.get_superseding_claim(
                    charter.target_baseline_claim_id, charter.dag_epoch_read
                )
                if superseding:
                    overlap = set(superseding.get("ast_targets", [])) & set(active_mech.ast_targets)
                    rebase_mode = "COMPOSITIONAL_MERGE" if not overlap else "HEAD_TO_HEAD_VERIFIER"

                # Stage 2 (§3.2-FullSet): Append unique replicates for unchanged patch; new salt on code change
                prev_width: float | None = None
                full_run: SignedExperimentRun | None = None
                full_savi: SAVIGateResult | None = None
                last_exec_id: str | None = None
                last_exec_patch: str | None = None

                for r_idx in range(1, charter.max_refinement_rounds + 1):
                    guard.assert_valid()
                    if last_exec_id is not None and last_exec_patch == active_patch and hasattr(self.harness, "append_replicates_async"):
                        full_run = await self.harness.append_replicates_async(
                            parent_execution_id=last_exec_id,
                            additional_replicates=12,
                            lease_id=lease_id,
                            fencing_token=fencing_token,
                            caller_role="finisher",
                        )
                    else:
                        full_run = await self.harness.execute(
                            charter.charter_id,
                            charter.evaluation_contract_id,
                            "FULL_SET",
                            charter.baseline_artifact_hash,
                            active_patch,
                            replicates=12,
                            lease_id=lease_id,
                            fencing_token=fencing_token,
                            vertical=charter.vertical,
                            caller_role="finisher",
                            experiment_salt=experiment_salt,
                        )
                    ledger.debit(full_run.cost_credits)
                    if full_run.status != HarnessStatus.OK:
                        fix, cost = await self.llm.complete_json(
                            "MODEL_TIER_CODING",
                            "fullset_repair",
                            f"Repair error: {full_run.truncated_stderr}",
                            {"patch": "string"},
                        )
                        ledger.debit(cost)
                        active_patch = fix["patch"]
                        # New candidate code -> new experiment_salt & fresh seed namespace!
                        experiment_salt = hashlib.sha256(f"repair:{r_idx}:{active_patch}".encode("utf-8")).hexdigest()[:12]
                        last_exec_id = None
                        last_exec_patch = None
                        continue

                    last_exec_id = full_run.run_id
                    last_exec_patch = active_patch
                    full_savi = await self.stats.eval_fullset(
                        charter, full_run, charter.rope_delta_min, r_idx, prev_width, full_run.cost_credits, charter.topic_id
                    )
                    signed_runs[full_run.run_id] = full_run
                    savi_map[full_run.run_id] = full_savi
                    prev_width = (full_savi.cs_upper - full_savi.cs_lower) / 2.0

                    if full_savi.verdict == EpistemicVerdict.PASS_LOCAL:
                        break
                    if full_savi.verdict == EpistemicVerdict.FALSIFIED_PATH:
                        await self.dag.commit_falsified(
                            charter,
                            ["FULLSET_FUTILITY"],
                            {"e_value": full_savi.e_value, "cs_upper": full_savi.cs_upper, "cost_usd": ledger.spent_credits},
                            active_mech,
                        )
                        return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits}
                    if not full_savi.continue_refinement:
                        await self.dag.commit_stalled(
                            charter,
                            full_savi.termination_reason or "FULLSET_STALLED",
                            {"cs_lower": full_savi.cs_lower, "cost_usd": ledger.spent_credits},
                            active_mech,
                        )
                        return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}

                if full_run is None or full_savi is None or full_savi.verdict != EpistemicVerdict.PASS_LOCAL:
                    await self.dag.commit_stalled(charter, "FULLSET_TTL_EXCEEDED", {"cost_usd": ledger.spent_credits}, active_mech)
                    return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}

                # Stage 3 (§3.3): Trace-Driven Idea Evolution + Orthogonal Branch-Fork Hook
                evo_res, e_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST",
                    "idea_evolver",
                    f"Analyze full-set trace and propose refined/orthogonal evolutions:\n{full_run.truncated_stderr}",
                    {"proposals": "list"},
                )
                ledger.debit(e_cost)
                forked_siblings = 0
                for p in evo_res.get("proposals", []):
                    evo_mech = MechanismSpec(
                        bottleneck_ref=p["bottleneck_ref"],
                        causal_hypothesis=p["causal_hypothesis"],
                        ast_targets=tuple(p["ast_targets"]),
                        intervention_plan=p["intervention_plan"],
                        expected_components=tuple(p["expected_components"]),
                        bottleneck_vec=p["bottleneck_vec"],
                        mechanism_vec=p["mechanism_vec"],
                    )
                    if self._mechanism_divergence(evo_mech, active_mech) > self.FORK_DIVERGENCE_THRESHOLD:
                        await self.bus.publish_sibling_proposal(charter.topic_id, charter.charter_id, evo_mech)
                        forked_siblings += 1

                # Stage 4 (§3.4): Concurrent LOO Ablations + Quantitative Pruning Contract
                guard.assert_valid()
                ctrl_run = await self.harness.execute(
                    charter.charter_id,
                    charter.evaluation_contract_id,
                    "ABLATION",
                    charter.baseline_artifact_hash,
                    f"CTRL_HYPERPARAMS_ONLY:{full_run.artifact_hash}",
                    replicates=6,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    vertical=charter.vertical,
                    caller_role="finisher",
                )
                ledger.debit(ctrl_run.cost_credits)
                signed_runs[ctrl_run.run_id] = ctrl_run

                mech_attr_gain = full_run.mean_gain - ctrl_run.mean_gain
                if full_run.mean_gain > 0 and mech_attr_gain < self.GAMMA_ATTR_FAIL * full_run.mean_gain:
                    await self.dag.commit_falsified(
                        charter,
                        ["ABLATION_NON_ATTRIBUTABLE"],
                        {"full_gain": full_run.mean_gain, "ctrl_gain": ctrl_run.mean_gain, "cost_usd": ledger.spent_credits},
                        active_mech,
                    )
                    return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits}

                ablation_tasks = [
                    self.harness.execute(
                        charter.charter_id,
                        charter.evaluation_contract_id,
                        "ABLATION",
                        charter.baseline_artifact_hash,
                        f"LOO_DISABLE:{comp}:{full_run.artifact_hash}",
                        replicates=6,
                        lease_id=lease_id,
                        fencing_token=fencing_token,
                        vertical=charter.vertical,
                        caller_role="finisher",
                    )
                    for comp in active_mech.expected_components
                ]
                loo_runs = await asyncio.gather(*ablation_tasks) if ablation_tasks else []
                redundant_components: list[str] = []
                ablation_report: dict[str, Any] = {
                    "ctrl_gain": ctrl_run.mean_gain,
                    "mech_attr_ratio": mech_attr_gain / max(1e-9, full_run.mean_gain),
                    "components": {},
                }

                for comp, loo_run in zip(active_mech.expected_components, loo_runs):
                    ledger.debit(loo_run.cost_credits)
                    signed_runs[loo_run.run_id] = loo_run
                    comp_savi = await self.stats.eval_ablation_component(full_run, loo_run)
                    savi_map[loo_run.run_id] = comp_savi
                    ablation_report["components"][comp] = {
                        "cs_lower": comp_savi.cs_lower,
                        "cs_upper": comp_savi.cs_upper,
                        "effect_mean": comp_savi.effect_mean,
                        "run_id": loo_run.run_id,
                    }
                    # Prune only if upper bound is strictly negligible (< gamma_prune * full_gain)
                    if comp_savi.cs_upper <= self.GAMMA_PRUNE * full_run.mean_gain:
                        redundant_components.append(comp)

                if redundant_components and len(redundant_components) < len(active_mech.expected_components):
                    prune_res, pr_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING",
                        "method_pruner",
                        f"Strip redundant components {redundant_components} from {active_patch}",
                        {"patch": "string", "remaining_components": "list"},
                    )
                    ledger.debit(pr_cost)
                    active_patch = prune_res["patch"]
                    active_mech.expected_components = tuple(prune_res["remaining_components"])
                    full_run = await self.harness.execute(
                        charter.charter_id,
                        charter.evaluation_contract_id,
                        "FULL_SET",
                        charter.baseline_artifact_hash,
                        active_patch,
                        replicates=6,
                        lease_id=lease_id,
                        fencing_token=fencing_token,
                        vertical=charter.vertical,
                        caller_role="finisher",
                    )
                    ledger.debit(full_run.cost_credits)
                    full_savi = await self.stats.eval_fullset(
                        charter, full_run, charter.rope_delta_min, 1, None, full_run.cost_credits, charter.topic_id
                    )
                    signed_runs[full_run.run_id] = full_run
                    savi_map[full_run.run_id] = full_savi
                    if full_savi.verdict != EpistemicVerdict.PASS_LOCAL:
                        await self.dag.commit_falsified(
                            charter, ["POST_PRUNE_REGRESSION"], {"e_value": full_savi.e_value}, active_mech
                        )
                        return EpistemicVerdict.FALSIFIED_PATH, {"cost_credits": ledger.spent_credits}

                # Stage 5 (§3.5): Claim-Grounded Manuscript + Simulated 4-Persona Peer Review + Bounded Rebuttal
                cite_hint = f"\nCitationKey:{charter.source_layer0_work_id}" if charter.source_layer0_work_id else ""
                draft_res, w_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST",
                    "manuscript_writer",
                    f"Draft LaTeX using ONLY \\metric{{run_id}}{{key}}, \\cs{{run_id}}{{key}}, \\evalue{{run_id}}{{key}} macros.\n"
                    f"PrimaryRun:{full_run.run_id}\nAllRuns:{list(signed_runs.keys())}\nAblation:{ablation_report}{cite_hint}",
                    {"tex_template": "string"},
                )
                ledger.debit(w_cost)
                hydrated_tex, pdf_bytes, pdf_hash, bindings = await self.compiler.compile_and_verify(
                    draft_res["tex_template"],
                    signed_runs,
                    savi_map,
                    title=f"GAIA Discovery: {active_mech.causal_hypothesis[:72]}",
                )

                review_tasks = [
                    self.llm.complete_json(
                        "MODEL_TIER_FAST",
                        f"reviewer_{persona}",
                        f"Critique as {persona}:\n{hydrated_tex}",
                        {"score": "float", "critiques": "list", "needs_supplementary_check": "bool"},
                    )
                    for persona in ("methodology", "statistics", "invariants", "limitations")
                ]
                reviews = await asyncio.gather(*review_tasks)
                for _, r_cost in reviews:
                    ledger.debit(r_cost)

                # Bounded rebuttal (at most 1 cycle)
                rebuttal_res, reb_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST",
                    "rebuttal_agent",
                    f"Respond to independent panel critiques:\n{[r[0] for r in reviews]}",
                    {"response": "string", "run_supplementary": "bool"},
                )
                ledger.debit(reb_cost)

                # Stage 6 (§3.6): Scope-Guarded Meta-Review (A_Meta)
                meta_res, m_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST",
                    "meta_reviewer",
                    f"Render Meta-Review disposition.\nReviews:{[r[0] for r in reviews]}\nRebuttal:{rebuttal_res}\nAblation:{ablation_report}",
                    {"disposition": "ACCEPT|MINOR_REVISE|MAJOR_PIVOT|REJECT", "ast_edit_pct": "float", "critique": "string"},
                )
                ledger.debit(m_cost)
                disposition = MetaDisposition(meta_res["disposition"])

                if disposition == MetaDisposition.ACCEPT:
                    lockfile_content = (
                        f"artifact_hash={full_run.artifact_hash}\n"
                        f"baseline_artifact_hash={charter.baseline_artifact_hash}\n"
                        f"contract_id={charter.evaluation_contract_id}\n"
                        f"vertical={charter.vertical}\n"
                        f"evidence_mode={getattr(full_run, 'evidence_mode', 'SIMULATION_FIXTURE')}\n"
                    )
                    real_lockfile_hash = hashlib.sha256(lockfile_content.encode("utf-8")).hexdigest()
                    bundle_digest = hashlib.sha256(
                        f"{charter.charter_id}|{full_run.artifact_hash}|{pdf_hash}|{real_lockfile_hash}".encode("utf-8")
                    ).hexdigest()

                    # Atomic Finisher -> Verifier lease handoff (solves audit.md Lease Handoff Paradox!)
                    v_lease_id, v_lease_key, v_fencing_token = await self.leases.transfer_to_verifier(
                        finisher_lease_id=lease_id,
                        finisher_fencing_token=fencing_token,
                        bundle_digest=bundle_digest,
                        candidate_artifact_hash=full_run.artifact_hash,
                        baseline_artifact_hash=charter.baseline_artifact_hash,
                        contract_id=charter.evaluation_contract_id,
                    )
                    lease_transferred = True

                    bundle = FinisherBundle(
                        charter_id=charter.charter_id,
                        topic_id=charter.topic_id,
                        vertical=charter.vertical,
                        lease_id=v_lease_id,
                        lease_key=v_lease_key,
                        fencing_token=v_fencing_token,
                        dag_epoch_read=charter.dag_epoch_read,
                        target_baseline_claim_id=charter.target_baseline_claim_id,
                        baseline_artifact_hash=charter.baseline_artifact_hash,
                        evaluation_contract_id=charter.evaluation_contract_id,
                        final_artifact_hash=full_run.artifact_hash,
                        parent_artifact_hashes=full_run.parent_artifact_hashes,
                        lockfile_hash=real_lockfile_hash,
                        lockfile_content=lockfile_content,
                        manuscript_tex=hydrated_tex,
                        manuscript_pdf_hash=pdf_hash,
                        manuscript_pdf_bytes=pdf_bytes,
                        final_patch=active_patch,
                        mechanism=active_mech,
                        fullset_run=full_run,
                        fullset_savi=full_savi,
                        ablation_report=ablation_report,
                        metric_bindings=bindings,
                        rebase_mode=rebase_mode,
                        active_assumption_hashes=charter.active_assumption_hashes,
                        source_layer0_work_id=charter.source_layer0_work_id,
                        evidence_mode=getattr(full_run, "evidence_mode", "SIMULATION_FIXTURE"),
                        verifier_lease_id=v_lease_id,
                        verifier_lease_key=v_lease_key,
                        verifier_fencing_token=v_fencing_token,
                        bundle_digest=bundle_digest,
                    )
                    await self.bus.dispatch_verifier(bundle)
                    return EpistemicVerdict.PASS_LOCAL, {
                        "cost_credits": ledger.spent_credits,
                        "bundle": bundle,
                        "forked_siblings": forked_siblings,
                    }

                if (
                    disposition == MetaDisposition.MINOR_REVISE
                    and meta_revision_count == 0
                    and float(meta_res.get("ast_edit_pct", 1.0)) <= 0.25
                ):
                    meta_revision_count += 1
                    rev, rev_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING",
                        "meta_refiner",
                        f"Apply bounded revision: {meta_res['critique']}",
                        {"patch": "string"},
                    )
                    ledger.debit(rev_cost)
                    active_patch = rev["patch"]
                    experiment_salt = hashlib.sha256(f"minor_rev:{meta_revision_count}:{active_patch}".encode("utf-8")).hexdigest()[:12]
                    continue

                if disposition == MetaDisposition.MAJOR_PIVOT:
                    await self.bus.publish_child_charter(charter.topic_id, charter.charter_id, meta_res["critique"])
                    await self.dag.commit_stalled(charter, "META_MAJOR_PIVOT_SPAWNED", {"cost_usd": ledger.spent_credits}, active_mech)
                    return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}

                # Audit fix: Meta-review rejection is a manuscript/workflow decision, NOT scientific falsification!
                await self.dag.commit_stalled(
                    charter,
                    "META_REVIEW_REJECTED",
                    {"critique": meta_res["critique"], "cost_usd": ledger.spent_credits},
                    active_mech,
                )
                return EpistemicVerdict.UNDERDETERMINED_STALLED, {"cost_credits": ledger.spent_credits}
        finally:
            await guard.stop()
            if not lease_transferred:
                await self.leases.release(lease_id, fencing_token)


# =============================================================================
# Tier 4C: Zero-Context Independent Verifier Service (Air-Gapped Trust Root)
# =============================================================================

class ZeroContextVerifierService:
    """Air-gapped verification service with zero LLM history, atomic verifier lease custody, and HSM Ed25519 signing."""

    def __init__(
        self,
        harness: ExecutionHarnessClient,
        stats: StatGateClient,
        dag: DAGCommitClient,
        hsm_sign_fn: Callable[[bytes], str],
        verifier_key_id: str = "tier4c_verifier_hsm_v1",
        leases: LeaseManagerClient | None = None,
    ):
        self.harness = harness
        self.stats = stats
        self.dag = dag
        self.hsm_sign_fn = hsm_sign_fn
        self.verifier_key_id = verifier_key_id
        self.leases = leases
        self._idempotency_cache: dict[tuple[str, str, str], VerifierAttestation] = {}

    async def audit_and_commit(
        self,
        bundle: FinisherBundle,
        oracle_lineage_hashes: frozenset[str],
        rope_delta_min: float,
    ) -> VerifierAttestation:
        idem_key = (bundle.charter_id, bundle.final_artifact_hash, bundle.evaluation_contract_id)
        if idem_key in self._idempotency_cache:
            return self._idempotency_cache[idem_key]

        v_lease_id = bundle.verifier_lease_id or bundle.lease_id
        v_token = bundle.verifier_fencing_token or bundle.fencing_token

        try:
            # Step 1: Cryptographic Claim-to-Log Manuscript Signature & Metric Value Audit
            for binding in bundle.metric_bindings:
                if not self.harness.verify_signature(
                    binding.run_id, binding.metric_key, binding.rendered_value, binding.harness_signature
                ):
                    return await self._finalize(
                        bundle, EpistemicVerdict.OPERATIONAL_BLOCKED, None, 0.0, ("MANUSCRIPT_SIGNATURE_TAMPER",), idem_key
                    )

            # Step 1.5: Stage candidate artifact & ancestry in Layer 1 BEFORE Oracle Independence & Verifier checks
            if hasattr(self.dag, "stage_candidate_artifact"):
                await self.dag.stage_candidate_artifact(bundle)

            # Step 2: Oracle Independence Lineage Audit on Candidate + Baseline (Hazard #1)
            lineage = await self.dag.get_transitive_artifact_lineage(bundle.final_artifact_hash)
            if lineage & oracle_lineage_hashes:
                return await self._finalize(
                    bundle, EpistemicVerdict.OPERATIONAL_BLOCKED, None, 0.0, ("ORACLE_CONTAMINATION",), idem_key
                )

            # Step 3: Atomic Pre-Execution Holdout Debit (Hazard #2 — counts retries & post-access failures!)
            allowed, use_thresholdout = await self.stats.reserve_holdout_query(bundle.evaluation_contract_id)
            if not allowed:
                return await self._finalize(
                    bundle, EpistemicVerdict.ORACLE_EXHAUSTED, None, 0.0, ("HOLDOUT_BUDGET_EXHAUSTED",), idem_key
                )

            # Step 4: Resolve Immutable Baseline Artifact SHA-256 (NEVER claim UUID!)
            eval_baseline_hash = bundle.baseline_artifact_hash or bundle.target_baseline_claim_id
            is_rebase = False
            superseding = await self.dag.get_superseding_claim(bundle.target_baseline_claim_id, bundle.dag_epoch_read)
            if superseding and bundle.rebase_mode == "HEAD_TO_HEAD_VERIFIER":
                eval_baseline_hash = superseding["artifact_hash"]
                is_rebase = True

            # Step 5: Clean-Room Sealed Oracle Execution bound to exact candidate_artifact_hash & VERIFIER_AUDIT lease
            sealed_stage = "REBASE_HEAD_TO_HEAD" if is_rebase else "VERIFIER_SEALED"
            sealed_run = await self.harness.execute(
                bundle.charter_id,
                bundle.evaluation_contract_id,
                sealed_stage,
                eval_baseline_hash,
                bundle.final_patch or f"ARTIFACT_PINNED:{bundle.final_artifact_hash}:{bundle.lockfile_hash}",
                replicates=max(36, bundle.fullset_savi.replicates),
                lease_id=v_lease_id,
                fencing_token=v_token,
                vertical=bundle.vertical,
                caller_role="verifier",
                candidate_artifact_hash=bundle.final_artifact_hash,
            )
            # Propagate actual measured evidence_mode from sealed verifier run
            bundle.evidence_mode = getattr(sealed_run, "evidence_mode", bundle.evidence_mode)

            if sealed_run.status != HarnessStatus.OK or not sealed_run.invariants_passed:
                return await self._finalize(
                    bundle, EpistemicVerdict.OPERATIONAL_BLOCKED, None, 0.0, ("VERIFIER_EXECUTION_OR_INVARIANT_FAIL",), idem_key,
                    obs_digest=getattr(sealed_run, "ordered_observations_digest", ""),
                )

            # Step 6: Reproduction Divergence Audit (3-sigma Welch tolerance; operational failure, NOT scientific falsification!)
            divergence = abs(sealed_run.mean_gain - bundle.fullset_run.mean_gain)
            pooled_se = (sealed_run.se_gain ** 2 + bundle.fullset_run.se_gain ** 2) ** 0.5
            tolerance = max(0.15 * abs(bundle.fullset_run.mean_gain), 3.0 * pooled_se, 0.025)
            if divergence > tolerance and not is_rebase and bundle.vertical != "FORMAL_MATH_PROOFS":
                return await self._finalize(
                    bundle, EpistemicVerdict.OPERATIONAL_BLOCKED, None, divergence, ("REPRODUCTION_DIVERGENCE_BREACH",), idem_key,
                    obs_digest=getattr(sealed_run, "ordered_observations_digest", ""),
                )

            # Step 7: Partitioned Online e-LOND Gate + Reusable DP Thresholdout + Complete Cryptographic Commit
            sealed_savi = await self.stats.commit_elond_verdict(
                bundle.vertical,
                bundle.evaluation_contract_id,
                bundle.final_artifact_hash,
                sealed_run,
                bundle.fullset_run.mean_gain,
                bundle.fullset_run.se_gain,
                use_thresholdout,
                rope_delta_min,
                is_rebase=is_rebase,
            )
            if sealed_savi.verdict == EpistemicVerdict.VERIFIED_CLAIM:
                verdict = EpistemicVerdict.VERIFIED_CLAIM
                taxonomy: tuple[str, ...] = ()
            elif sealed_savi.verdict == EpistemicVerdict.FALSIFIED_PATH:
                verdict = EpistemicVerdict.FALSIFIED_PATH
                taxonomy = ("SEALED_FUTILITY_PROVEN",)
            elif sealed_savi.verdict == EpistemicVerdict.OPERATIONAL_BLOCKED:
                verdict = EpistemicVerdict.OPERATIONAL_BLOCKED
                taxonomy = ("SEALED_OPERATIONAL_BLOCKED",)
            else:
                verdict = EpistemicVerdict.UNDERDETERMINED_STALLED
                taxonomy = ("SEALED_INCONCLUSIVE",)

            return await self._finalize(
                bundle, verdict, sealed_savi, divergence, taxonomy, idem_key,
                obs_digest=getattr(sealed_run, "ordered_observations_digest", ""),
            )
        finally:
            if self.leases is not None and v_lease_id:
                await self.leases.release(v_lease_id, v_token)

    async def _finalize(
        self,
        bundle: FinisherBundle,
        verdict: EpistemicVerdict,
        sealed_savi: SAVIGateResult | None,
        divergence: float,
        taxonomy: tuple[str, ...],
        idem_key: tuple[str, str, str],
        obs_digest: str = "",
    ) -> VerifierAttestation:
        savi_obj = sealed_savi or SAVIGateResult(verdict, 0.0, 0.0, 0.0, 0.0, 0)
        bindings_digest = hashlib.sha256(
            json.dumps(
                [
                    {"run_id": b.run_id, "key": b.metric_key, "val": b.rendered_value, "sig": b.harness_signature}
                    for b in bundle.metric_bindings
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        # Complete cryptographic subject binding (binds PDF, lockfile, contract, baseline, candidate, observations, mode)
        canonical_payload = json.dumps(
            {
                "schema_version": "1.1",
                "charter_id": bundle.charter_id,
                "evaluation_contract_id": bundle.evaluation_contract_id,
                "target_baseline_claim_id": bundle.target_baseline_claim_id,
                "baseline_artifact_hash": bundle.baseline_artifact_hash,
                "final_artifact_hash": bundle.final_artifact_hash,
                "lockfile_hash": bundle.lockfile_hash,
                "manuscript_pdf_hash": bundle.manuscript_pdf_hash,
                "metric_bindings_digest": bindings_digest,
                "ordered_observations_digest": obs_digest,
                "evidence_mode": bundle.evidence_mode,
                "verdict": verdict.value,
                "e_value": savi_obj.e_value if savi_obj.e_value < 1e12 else 1e12,
                "cs_lower": savi_obj.cs_lower,
                "divergence": divergence,
                "timestamp": int(time.time()),
            },
            sort_keys=True,
        ).encode("utf-8")

        attestation = VerifierAttestation(
            charter_id=bundle.charter_id,
            final_artifact_hash=bundle.final_artifact_hash,
            dag_epoch_verified=bundle.dag_epoch_read,
            verdict=verdict,
            sealed_savi=savi_obj,
            reproduction_divergence=divergence,
            failure_taxonomy=taxonomy,
            ed25519_signature=self.hsm_sign_fn(canonical_payload),
            verifier_key_id=self.verifier_key_id,
            canonical_payload=canonical_payload,
        )
        claim_id, epoch = await self.dag.commit_attestation(attestation, bundle)
        attestation.committed_claim_id = claim_id
        attestation.committed_dag_epoch = epoch
        self._idempotency_cache[idem_key] = attestation
        return attestation
