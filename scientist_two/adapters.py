from __future__ import annotations

import asyncio
from typing import Any

from GAIA_engine.models import (
    ArtifactKind,
    ArtifactRecord,
    ClaimRecord,
    DomainVertical,
    EpistemicStatus,
    new_id,
    sha256_hex,
)
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.anti_duplication_engine.sds import (
    DedupVerdict,
    LeaseProposal,
    SemanticDeduplicationService,
)
from control_plane.meta_controller.meta_controller import GlobalMetaController
from CV_statistical_gating.decision_engine import StatisticalGatingEngine
from CV_statistical_gating.vertical_adapters import VerticalObservationBundle
from scientist_two.types_and_guards import (
    CharterPacket,
    DedupAction,
    EpistemicVerdict,
    FinisherBundle,
    MechanismSpec,
    SAVIGateResult,
    ScoutCheckpoint,
    SignedExperimentRun,
    VerifierAttestation,
)


class Subsys1LeaseAdapter:
    def __init__(self, leases: LeaseManager):
        self.leases = leases

    async def renew(self, lease_id: str, fencing_token: int) -> bool:
        ok, _ = self.leases.heartbeat(lease_id, fencing_token)
        return ok

    async def upgrade_to_exclusive(self, charter: CharterPacket, checkpoint: ScoutCheckpoint) -> tuple[str, str, int]:
        cluster_id = checkpoint.mechanism.canonical_key(
            charter.target_baseline_claim_id, charter.evaluation_contract_id
        )
        grant = self.leases.acquire_finisher_lease(
            baseline_id=charter.target_baseline_claim_id,
            contract_id=charter.evaluation_contract_id,
            mechanism_cluster_id=cluster_id,
            charter_id=charter.charter_id,
        )
        return grant.lease_id, grant.lease_key, grant.fencing_token

    async def release(self, lease_id: str, fencing_token: int) -> None:
        self.leases.release_lease(lease_id, fencing_token)


class Subsys2AntiDedupAdapter:
    def __init__(self, sds: SemanticDeduplicationService, orchestrator_id: str, ownership_epoch: int):
        self.sds = sds
        self.orchestrator_id = orchestrator_id
        self.ownership_epoch = ownership_epoch

    async def check_proposal(
        self, charter: CharterPacket, canonical_key: str, mechanism: MechanismSpec, assumptions: frozenset[str]
    ) -> tuple[DedupAction, str | None]:
        prop = LeaseProposal(
            orchestrator_id=self.orchestrator_id,
            ownership_epoch=self.ownership_epoch,
            topic_id=charter.topic_id,
            vertical=DomainVertical(charter.vertical),
            requested_mode="SHARED_SCOUT",
            target_baseline_claim_id=charter.target_baseline_claim_id,
            evaluation_contract_id=charter.evaluation_contract_id,
            dag_epoch_read=charter.dag_epoch_read,
            bottleneck_vec=mechanism.bottleneck_vec,
            mechanism_vec=mechanism.mechanism_vec,
            mechanism_spec={
                "bottleneck_ref": mechanism.bottleneck_ref,
                "causal_hypothesis": mechanism.causal_hypothesis,
                "ast_targets": list(mechanism.ast_targets),
                "expected_components": list(mechanism.expected_components),
            },
            active_assumption_hashes=assumptions,
            charter_id=f"{charter.charter_id}_prop",
            mechanism_canonical_key=canonical_key,
        )
        dec = self.sds.evaluate_and_acquire_lease(prop)
        if dec.verdict in (DedupVerdict.ALLOW_ORTHOGONAL, DedupVerdict.ALLOW_REOPEN):
            if dec.lease_id:
                self.sds.release_intent(dec.lease_id, dec.fencing_token)
            return DedupAction.ALLOW_ORTHOGONAL, None
        if dec.verdict == DedupVerdict.MERGE_VARIANT:
            return DedupAction.MERGE_VARIANT, dec.colliding_entity_id
        return DedupAction.DEDUP_KILL, dec.colliding_entity_id


class Subsys3StatGateAdapter:
    def __init__(self, engine: StatisticalGatingEngine):
        self.engine = engine

    @staticmethod
    def _to_obs(vertical: str, run: SignedExperimentRun) -> VerticalObservationBundle:
        return VerticalObservationBundle(
            vertical=DomainVertical(vertical),
            paired_deltas=list(run.metric_series),
            ood_deltas=list(run.ood_series),
            surrogate_deltas=list(run.surrogate_series),
            surrogate_indep_mean=run.surrogate_indep_mean,
            plate_controls=list(run.plate_controls),
            quantile_indicators={k: list(v) for k, v in (run.quantile_indicators or {}).items()},
            kernel_passed=(run.invariants_passed and run.mean_gain >= 1.0) if vertical == "FORMAL_MATH_PROOFS" else None,
            invariants_passed=run.invariants_passed,
            failed_invariants=[str(d.get("invariant_name", "INV")) for d in run.invariant_details if not d.get("passed", True)],
        )

    async def eval_subset(
        self, charter: CharterPacket, run: SignedExperimentRun, rope_delta: float, round_idx: int
    ) -> SAVIGateResult:
        obs = self._to_obs(charter.vertical, run)
        dec = self.engine.evaluate_incremental_gate(
            charter_id=charter.charter_id,
            contract_id=charter.evaluation_contract_id,
            obs=obs,
            stage="SUBSET",
            rope_delta_min=rope_delta,
            refinement_round=round_idx,
            max_rounds=charter.max_refinement_rounds,
            max_budget=charter.max_budget_credits,
            resource_metrics=run.resource_vector,
        )
        return SAVIGateResult(
            verdict=EpistemicVerdict(dec.verdict),
            e_value=dec.e_value,
            cs_lower=dec.cs_lower,
            cs_upper=dec.cs_upper,
            effect_mean=dec.effect_mean,
            replicates=dec.replicates,
            continue_refinement=dec.continue_refinement,
            termination_reason=",".join(dec.diagnostic_codes),
        )

    async def eval_fullset(
        self,
        charter: CharterPacket,
        run: SignedExperimentRun,
        rope_delta: float,
        round_idx: int,
        prev_width: float | None,
        next_cost: float,
        topic_id: str,
    ) -> SAVIGateResult:
        obs = self._to_obs(charter.vertical, run)
        dec = self.engine.evaluate_incremental_gate(
            charter_id=charter.charter_id,
            contract_id=charter.evaluation_contract_id,
            obs=obs,
            stage="FULL_SET",
            rope_delta_min=rope_delta,
            refinement_round=round_idx,
            max_rounds=charter.max_refinement_rounds,
            next_round_cost=next_cost,
            max_budget=charter.max_budget_credits * 3.0,
            resource_metrics=run.resource_vector,
        )
        return SAVIGateResult(
            verdict=EpistemicVerdict(dec.verdict),
            e_value=dec.e_value,
            cs_lower=dec.cs_lower,
            cs_upper=dec.cs_upper,
            effect_mean=dec.effect_mean,
            replicates=dec.replicates,
            continue_refinement=dec.continue_refinement,
            termination_reason=",".join(dec.diagnostic_codes),
        )

    async def eval_ablation_component(
        self, full_run: SignedExperimentRun, ablated_run: SignedExperimentRun
    ) -> SAVIGateResult:
        out = self.engine.evaluate_ablation_gate(
            full_deltas=full_run.metric_series,
            scaffold_only_deltas=[0.0] * len(full_run.metric_series),
            loo_deltas_by_component={"comp": ablated_run.metric_series},
        )
        st = out.component_stats.get("comp", {"mean_marginal": 0.0, "cs_lower": 0.0, "cs_upper": 0.0})
        return SAVIGateResult(
            verdict=EpistemicVerdict.PASS_LOCAL,
            e_value=10.0,
            cs_lower=st["cs_lower"],
            cs_upper=st["cs_upper"],
            effect_mean=st["mean_marginal"],
            replicates=len(ablated_run.metric_series),
        )

    async def reserve_holdout_query(self, contract_id: str) -> tuple[bool, bool]:
        allowed, use_thresh, _ = self.engine.vault.reserve_query(contract_id)
        return allowed, use_thresh

    async def commit_elond_verdict(
        self,
        vertical: str,
        contract_id: str,
        candidate_artifact_hash: str,
        sealed_run: SignedExperimentRun,
        finisher_mean: float,
        finisher_se: float,
        use_thresholdout: bool,
        rope_delta: float,
        is_rebase: bool = False,
    ) -> SAVIGateResult:
        obs = self._to_obs(vertical, sealed_run)
        dec = self.engine.certify_verifier_verdict(
            charter_id=sealed_run.run_id,
            contract_id=contract_id,
            candidate_artifact_hash=candidate_artifact_hash,
            obs=obs,
            rope_delta_min=rope_delta,
            finisher_reported_mean=finisher_mean,
            finisher_reported_se=finisher_se,
            resource_metrics=sealed_run.resource_vector,
            is_head_to_head_rebase=is_rebase,
        )
        return SAVIGateResult(
            verdict=EpistemicVerdict(dec.verdict),
            e_value=dec.e_value,
            cs_lower=dec.cs_lower,
            cs_upper=dec.cs_upper,
            effect_mean=dec.effect_mean,
            replicates=dec.replicates,
            elond_test_index_k=dec.elond_test_index_k,
            elond_alpha_k=dec.elond_alpha_k,
            pareto_supersedes=dec.pareto_supersedes_baseline,
        )


class Subsys1DAGCommitAdapter:
    def __init__(self, dag: EpistemicDAG, layer0: Layer0Lakehouse, ingest_falsified: bool = True):
        self.dag = dag
        self.layer0 = layer0
        self.ingest_falsified = ingest_falsified

    async def get_transitive_artifact_lineage(self, artifact_hash: str) -> frozenset[str]:
        return self.dag.get_transitive_artifact_lineage(artifact_hash)

    async def verify_layer0_citations(self, citation_keys: list[str]) -> list[str]:
        return [k for k in citation_keys if not self.layer0.has_citation_key(k)]

    async def commit_falsified(
        self,
        charter: CharterPacket,
        taxonomy: list[str],
        stats: dict[str, Any],
        mechanism: MechanismSpec | None = None,
    ) -> None:
        if not self.ingest_falsified:
            return
        art_hash = sha256_hex(f"failed:{charter.charter_id}:{taxonomy}")
        self.dag.register_artifact_with_ancestry(
            ArtifactRecord(
                artifact_hash=art_hash,
                kind=ArtifactKind.EXEC_TRACE,
                storage_uri=f"cas://failed/{charter.charter_id}.json",
                parent_hashes=(charter.baseline_artifact_hash,),
            )
        )
        claim = ClaimRecord(
            claim_id=new_id("clm"),
            topic_id=charter.topic_id,
            vertical=DomainVertical(charter.vertical),
            status=EpistemicStatus.FALSIFIED_PATH,
            contract_id=charter.evaluation_contract_id,
            target_baseline_id=charter.target_baseline_claim_id,
            artifact_hash=art_hash,
            mechanism_canonical_key=(
                mechanism.canonical_key(charter.target_baseline_claim_id, charter.evaluation_contract_id)
                if mechanism
                else sha256_hex(charter.charter_id)
            ),
            bottleneck_vec=mechanism.bottleneck_vec if mechanism else [0.0] * 768,
            mechanism_vec=mechanism.mechanism_vec if mechanism else [0.0] * 768,
            mechanism_spec={
                "causal_hypothesis": mechanism.causal_hypothesis if mechanism else "falsified_branch",
                "ast_targets": list(mechanism.ast_targets) if mechanism else [],
            },
            ast_footprint_ops={"symbols": list(mechanism.ast_targets) if mechanism else [], "interfaces": [], "params": []},
            assumption_hashes=tuple(sorted(charter.active_assumption_hashes)),
            statistics=stats,
            failure_taxonomy=tuple(taxonomy),
            reopen_trigger_hashes=tuple(sorted(charter.active_assumption_hashes | {charter.target_baseline_claim_id})),
            dag_epoch_read=charter.dag_epoch_read,
            dag_epoch_commit=0,
        )
        self.dag.commit_falsified_path(claim)

    async def commit_stalled(
        self,
        charter: CharterPacket,
        reason: str,
        stats: dict[str, Any],
        mechanism: MechanismSpec | None = None,
    ) -> None:
        art_hash = sha256_hex(f"stalled:{charter.charter_id}:{reason}")
        self.dag.register_artifact_with_ancestry(
            ArtifactRecord(
                artifact_hash=art_hash,
                kind=ArtifactKind.EXEC_TRACE,
                storage_uri=f"cas://stalled/{charter.charter_id}.json",
                parent_hashes=(charter.baseline_artifact_hash,),
            )
        )
        claim = ClaimRecord(
            claim_id=new_id("clm"),
            topic_id=charter.topic_id,
            vertical=DomainVertical(charter.vertical),
            status=EpistemicStatus.UNDERDETERMINED_STALLED,
            contract_id=charter.evaluation_contract_id,
            target_baseline_id=charter.target_baseline_claim_id,
            artifact_hash=art_hash,
            mechanism_canonical_key=sha256_hex(f"stalled|{charter.charter_id}"),
            bottleneck_vec=mechanism.bottleneck_vec if mechanism else [0.0] * 768,
            mechanism_vec=mechanism.mechanism_vec if mechanism else [0.0] * 768,
            mechanism_spec={"reason": reason, "causal_hypothesis": mechanism.causal_hypothesis if mechanism else reason},
            assumption_hashes=tuple(sorted(charter.active_assumption_hashes)),
            statistics=stats,
            failure_taxonomy=(reason,),
            dag_epoch_read=charter.dag_epoch_read,
            dag_epoch_commit=0,
        )
        self.dag.commit_stalled_or_conjecture(claim, EpistemicStatus.UNDERDETERMINED_STALLED)

    async def get_superseding_claim(self, claim_id: str, since_epoch: int) -> dict[str, Any] | None:
        cl = self.dag.get_superseding_claim(claim_id, since_epoch)
        if cl is None:
            return None
        return {
            "claim_id": cl.claim_id,
            "artifact_hash": cl.artifact_hash,
            "ast_targets": cl.ast_footprint_ops.get("symbols", []),
        }

    async def commit_attestation(self, attestation: VerifierAttestation, bundle: FinisherBundle) -> tuple[str, int]:
        # Store code artifact & PDF manuscript artifact in CAS and register ancestry
        _, code_uri = self.layer0.cas.put_bytes(bundle.final_patch.encode("utf-8"), namespace="code", ext="patch")
        self.dag.register_artifact_with_ancestry(
            ArtifactRecord(
                artifact_hash=bundle.final_artifact_hash,
                kind=ArtifactKind.CODE_REPO,
                storage_uri=code_uri,
                lockfile_hash=bundle.lockfile_hash,
                ast_footprint_manifest={"symbols": list(bundle.mechanism.ast_targets)},
                parent_hashes=bundle.parent_artifact_hashes,
            )
        )
        pdf_hash = bundle.manuscript_pdf_hash
        if bundle.manuscript_pdf_bytes:
            pdf_hash, pdf_uri = self.layer0.cas.put_bytes(bundle.manuscript_pdf_bytes, namespace="manuscripts", ext="pdf")
            self.dag.register_artifact_with_ancestry(
                ArtifactRecord(
                    artifact_hash=pdf_hash,
                    kind=ArtifactKind.PDF_MANUSCRIPT,
                    storage_uri=pdf_uri,
                    parent_hashes=(bundle.final_artifact_hash,),
                )
            )

        claim = ClaimRecord(
            claim_id=new_id("clm"),
            topic_id=bundle.topic_id,
            vertical=DomainVertical(bundle.vertical),
            status=EpistemicStatus.VERIFIED_CLAIM
            if attestation.verdict == EpistemicVerdict.VERIFIED_CLAIM
            else EpistemicStatus.FALSIFIED_PATH,
            contract_id=bundle.evaluation_contract_id,
            target_baseline_id=bundle.target_baseline_claim_id,
            artifact_hash=bundle.final_artifact_hash,
            manuscript_pdf_hash=pdf_hash,
            mechanism_canonical_key=bundle.mechanism.canonical_key(
                bundle.target_baseline_claim_id, bundle.evaluation_contract_id
            ),
            bottleneck_vec=bundle.mechanism.bottleneck_vec,
            mechanism_vec=bundle.mechanism.mechanism_vec,
            mechanism_spec={
                "bottleneck_ref": bundle.mechanism.bottleneck_ref,
                "causal_hypothesis": bundle.mechanism.causal_hypothesis,
                "intervention_plan": bundle.mechanism.intervention_plan,
                "ast_targets": list(bundle.mechanism.ast_targets),
                "expected_components": list(bundle.mechanism.expected_components),
            },
            ast_footprint_ops={"symbols": list(bundle.mechanism.ast_targets), "interfaces": [], "params": []},
            assumption_hashes=tuple(sorted(bundle.active_assumption_hashes)),
            statistics={
                "e_value": attestation.sealed_savi.e_value if attestation.sealed_savi.e_value < 1e12 else 1e12,
                "cs_lo": attestation.sealed_savi.cs_lower,
                "cs_hi": attestation.sealed_savi.cs_upper,
                "mean_delta": attestation.sealed_savi.effect_mean,
                "n_rep": attestation.sealed_savi.replicates,
                "alpha_k": attestation.sealed_savi.elond_alpha_k,
            },
            ablation_attribution=bundle.ablation_report,
            failure_taxonomy=attestation.failure_taxonomy,
            reopen_trigger_hashes=tuple(sorted(bundle.active_assumption_hashes | {bundle.target_baseline_claim_id})),
            dag_epoch_read=bundle.dag_epoch_read,
            dag_epoch_commit=0,
            verifier_key_id=attestation.verifier_key_id,
            verifier_signature=attestation.ed25519_signature,
            reproduction_divergence=attestation.reproduction_divergence,
        )

        if attestation.verdict == EpistemicVerdict.VERIFIED_CLAIM:
            res = self.dag.commit_verified_bundle(
                claim=claim,
                lease_key=bundle.lease_key,
                fencing_token=bundle.fencing_token,
                attestation_payload=attestation.canonical_payload,
                attestation_signature_hex=attestation.ed25519_signature,
                verifier_key_id=attestation.verifier_key_id,
                supersedes_baseline=attestation.sealed_savi.pareto_supersedes,
            )
            # Project autonomous verified discovery back into Layer 0 (Subsystem 1 Section 2.1 #5)
            cited = [bundle.source_layer0_work_id] if bundle.source_layer0_work_id else []
            self.layer0.project_autonomous_work(
                claim_id=res.claim_id,
                title=f"Autonomous Discovery: {bundle.mechanism.causal_hypothesis[:96]}",
                abstract=bundle.mechanism.intervention_plan,
                topic_id=bundle.topic_id,
                vertical=DomainVertical(bundle.vertical),
                manuscript_tex=bundle.manuscript_tex,
                code_files={"intervention.patch": bundle.final_patch, "pyproject.toml": f"lock = '{bundle.lockfile_hash}'"},
                metrics={"mean_delta": attestation.sealed_savi.effect_mean},
                cited_work_ids=cited,
                assumptions=[{"hash": h} for h in sorted(bundle.active_assumption_hashes)],
                status_tag="VERIFIED_CLAIM",
            )
            return res.claim_id, res.dag_epoch

        res = self.dag.commit_falsified_path(claim, lease_key=bundle.lease_key, fencing_token=bundle.fencing_token)
        return res.claim_id, res.dag_epoch


class InMemorySwarmEventBus:
    """Async event bus routing sibling charters, Finisher checkpoints, and Verifier bundles."""

    def __init__(self, gmc: GlobalMetaController | None = None):
        self.gmc = gmc
        self.finisher_queue: asyncio.Queue[tuple[CharterPacket, ScoutCheckpoint, str, str, int]] = asyncio.Queue()
        self.verifier_queue: asyncio.Queue[FinisherBundle] = asyncio.Queue()
        self.sibling_events: list[dict[str, Any]] = []
        self.child_charter_events: list[dict[str, Any]] = []

    async def publish_sibling_proposal(self, topic_id: str, parent_charter_id: str, spec: MechanismSpec) -> None:
        evt = {
            "topic_id": topic_id,
            "parent_charter_id": parent_charter_id,
            "causal_hypothesis": spec.causal_hypothesis,
            "ast_targets": list(spec.ast_targets),
        }
        self.sibling_events.append(evt)
        if self.gmc is not None:
            owner = self.gmc.topic_ownership.get(topic_id)
            if owner and owner[0] in self.gmc.orchestrators:
                self.gmc.orchestrators[owner[0]].propose_sibling_charter(evt)

    async def publish_child_charter(self, topic_id: str, parent_charter_id: str, critique: str) -> None:
        self.child_charter_events.append(
            {"topic_id": topic_id, "parent_charter_id": parent_charter_id, "critique": critique}
        )

    async def enqueue_finisher(
        self, charter: CharterPacket, checkpoint: ScoutCheckpoint, lease_id: str, lease_key: str, fencing_token: int
    ) -> None:
        await self.finisher_queue.put((charter, checkpoint, lease_id, lease_key, fencing_token))

    async def dispatch_verifier(self, bundle: FinisherBundle) -> None:
        await self.verifier_queue.put(bundle)
