from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GAIA_engine.cluster import GAIASwarmCluster, MetaControllerHTTPServer
from GAIA_engine.formalgen import (
    ComponentLaw,
    FeasibilityStatus,
    LawProvenance,
    MechanismRevision,
    PredictionEvaluationLink,
    ProofDisposition,
    ProofObligation,
    TypedAdapterMap,
    TypedPort,
    compose_and_screen_mechanisms,
)
from GAIA_engine.models import (
    AcyclicityViolationError,
    ArtifactKind,
    ArtifactRecord,
    CapabilityMismatchError,
    CapabilityProfile,
    CapabilityRequirement,
    ClaimRecord,
    CrossVerticalOwnershipError,
    DomainVertical,
    Ed25519KeyPair,
    EdgeKind,
    ElasticityClass,
    EpistemicStatus,
    EvaluationContract,
    EvidenceClass,
    EvidenceMode,
    FixturePromotionBlockedError,
    OracleCycleViolationError,
    OracleExhaustedError,
    PlacementStatus,
    SourceOrigin,
    StagePriority,
    StaleFencingTokenError,
    TopicAdmissionState,
    TopicCluster,
    TopicRevision,
    WorkRecord,
    deterministic_embed,
    new_id,
    sha256_hex,
)
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.anti_duplication_engine.sds import DedupVerdict, LeaseProposal
from control_plane.category_orchestrators.orchestrator import ScoutFinisherPIDState
from control_plane.elastic_scaling_rule.scaling_engine import ElasticScalingEngine
from control_plane.meta_controller.meta_controller import GlobalMetaController
from CV_execution_harness.contracts import TrustTier
from CV_execution_harness.gateway import (
    CrossVerticalExecutionHarness,
    HarnessHTTPServer,
    RemoteClusterPreFlightClient,
    RemoteExecutionHarnessClient,
    run_epistemic_chaos_canary_suite,
)
from CV_execution_harness.security_and_crypto import SeedKDF
from CV_statistical_gating.decision_engine import StatisticalGatingEngine
from CV_statistical_gating.elond_and_holdout import (
    HoldoutVault,
    PartitionedELondController,
    ShardState,
    VerticalELondStream,
)
from CV_statistical_gating.eprocesses import (
    EProcessFamily,
    RunningEProcess,
    compute_required_replicates,
)
from CV_statistical_gating.vertical_adapters import (
    CrossVerticalAdapterRegistry,
    VerticalObservationBundle,
    compute_plate_z_prime,
    transform_physics_control_variates,
)
from scientist_two.llm_router import AutonomousResearchLLMRouter, OpenAICompatibleLLMRouter
from scientist_two.manuscript_compiler import GroundedManuscriptCompiler, render_latex_to_pdf_bytes
from scientist_two.types_and_guards import (
    CharterPacket,
    ContextBudgetPacker,
    EpistemicVerdict,
    FalsifiedPrior,
    HarnessStatus,
    MetricHallucinationError,
    SAVIGateResult,
    SignedExperimentRun,
)


# =============================================================================
# Subsystem 1 Tests: UIE & Two-Layer World Knowledge DAG
# =============================================================================

def test_subsystem1_bitemporal_entity_resolution_and_layer0(tmp_path: Path):
    l0 = Layer0Lakehouse(tmp_path / "l0")
    w1 = WorkRecord(
        raw_id="r1", source_origin=SourceOrigin.ARXIV,
        title="Sparse Attention Mechanisms", abstract="Efficient sparse kernels.",
        authors=["Alice Smith"], pub_year=2025, vertical=DomainVertical.ML_AI_SYSTEMS,
        doi="https://doi.org/10.48550/arXiv.2509.11111", arxiv_id_versioned="2509.11111v1",
        openalex_topic_id="T_ATTN",
    )
    w1_dup = WorkRecord(
        raw_id="r2", source_origin=SourceOrigin.OPENALEX,
        title="Sparse Attention Mechanisms", abstract="Efficient sparse kernels.",
        authors=["Alice Smith"], pub_year=2025, vertical=DomainVertical.ML_AI_SYSTEMS,
        doi="doi:10.48550/arxiv.2509.11111", openalex_id="W99999",
        openalex_topic_id="T_ATTN",
    )
    # Distinct arXiv v2 shares work_family_id but retains distinct canonical_work_id
    w1_v2 = WorkRecord(
        raw_id="r3", source_origin=SourceOrigin.ARXIV,
        title="Sparse Attention Mechanisms (v2)", abstract="Updated proofs.",
        authors=["Alice Smith"], pub_year=2025, vertical=DomainVertical.ML_AI_SYSTEMS,
        arxiv_id_versioned="2509.11111v2", openalex_topic_id="T_ATTN",
    )

    cw1, dup1 = l0.ingest_work(w1)
    cw2, dup2 = l0.ingest_work(w1_dup)
    cw3, dup3 = l0.ingest_work(w1_v2)

    assert not dup1
    assert dup2 and cw2.canonical_work_id == cw1.canonical_work_id
    assert not dup3 and cw3.canonical_work_id != cw1.canonical_work_id
    assert cw3.work_family_id == cw1.work_family_id


def test_subsystem1_invariants_i1_to_i6(tmp_path: Path):
    dag = EpistemicDAG(tmp_path / "dag.sqlite")
    leases = LeaseManager(dag)
    vkey = Ed25519KeyPair.from_seed("v1", "test-verifier-key")
    dag.register_verifier_public_key(vkey.key_id, vkey.public_bytes())

    dag.upsert_topic_cluster(TopicCluster(topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS))
    asm1 = dag.register_assumption({"precision": "fp16"}, DomainVertical.ML_AI_SYSTEMS)

    # Register foundational runtime + oracle root + clean artifact + contaminated artifact
    found_h = sha256_hex("cuda_12_4_base")
    oracle_h = sha256_hex("sealed_holdout_shard_1")
    clean_base_h = sha256_hex("clean_base_code")
    clean_cand_h = sha256_hex("clean_cand_code")
    tainted_h = sha256_hex("surrogate_trained_on_oracle")

    dag.register_artifact_with_ancestry(ArtifactRecord(found_h, ArtifactKind.FOUNDATIONAL_RUNTIME, "cas://f", is_foundational_runtime=True))
    dag.register_artifact_with_ancestry(ArtifactRecord(oracle_h, ArtifactKind.DATASET_SHARD, "kms://o", parent_hashes=(found_h,)))
    dag.register_artifact_with_ancestry(ArtifactRecord(clean_base_h, ArtifactKind.CODE_REPO, "cas://b", parent_hashes=(found_h,)))
    dag.register_artifact_with_ancestry(ArtifactRecord(clean_cand_h, ArtifactKind.CODE_REPO, "cas://c", parent_hashes=(clean_base_h,)))
    dag.register_artifact_with_ancestry(ArtifactRecord(tainted_h, ArtifactKind.MODEL_WEIGHTS, "cas://t", parent_hashes=(oracle_h,)))

    ctr = EvaluationContract(
        contract_id="ctr_1", vertical=DomainVertical.ML_AI_SYSTEMS,
        harness_image_digest="sha256:h", subset_oracle_uri="s://sub", sealed_oracle_shard_ref="kms://o",
        oracle_root_artifact_hashes=(oracle_h,), primary_metric_spec={"name": "acc"},
        rope_delta_min=0.02, pareto_constraints={}, invariants_spec={}, holdout_query_budget=2,
    )
    dag.register_evaluation_contract(ctr)

    # Invariant I2 (Fail-Closed): clean passes, tainted fails, unregistered fails, unknown contract fails
    assert dag.assert_oracle_independence(clean_cand_h, "ctr_1") is True
    assert dag.assert_oracle_independence(tainted_h, "ctr_1") is False
    assert dag.assert_oracle_independence(sha256_hex("unregistered_art"), "ctr_1") is False
    assert dag.assert_oracle_independence(clean_cand_h, "ctr_unknown") is False

    # Insert measured baseline claim
    base_claim = ClaimRecord(
        claim_id="clm_base", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", artifact_hash=clean_base_h,
        mechanism_canonical_key=sha256_hex("k_base"), bottleneck_vec=deterministic_embed("attn"),
        mechanism_vec=deterministic_embed("base"), mechanism_spec={"summary": "base"},
        ast_footprint_ops={"symbols": ["attn.py::base"]}, assumption_hashes=(asm1.canonical_hash,),
        statistics={"baseline_mean": 0.70}, dag_epoch_read=0, dag_epoch_commit=0,
        verifier_key_id=vkey.key_id, verifier_signature="ab" * 32,
        evidence_mode=EvidenceMode.MEASURED_REAL,
    )
    ep_base = dag.insert_claim_direct(base_claim)

    # Invariant I4: Fencing token preemption rejects stale commit; Fixture provenance blocked from VERIFIED_CLAIM
    g1 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_x", "chr_1")
    leases.revoke_lease(g1.lease_id)
    g2 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_x", "chr_2")
    assert g2.fencing_token > g1.fencing_token

    fixture_cand = ClaimRecord(
        claim_id="clm_fixture_blocked", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_fix"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("fix"),
        mechanism_spec={"summary": "fix"}, ast_footprint_ops={"symbols": ["attn.py::fix"]},
        assumption_hashes=(asm1.canonical_hash,), statistics={"mean_delta": 0.05},
        dag_epoch_read=ep_base, dag_epoch_commit=0,
        evidence_mode=EvidenceMode.SIMULATION_FIXTURE,
    )
    payload = b"attest:clm_c1"
    sig = vkey.sign_hex(payload)
    with pytest.raises(FixturePromotionBlockedError):
        dag.commit_verified_bundle(fixture_cand, g2.lease_key, g2.fencing_token, payload, sig, vkey.key_id)

    cand1 = ClaimRecord(
        claim_id="clm_c1", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_c1"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("c1"),
        mechanism_spec={"summary": "c1"}, ast_footprint_ops={"symbols": ["attn.py::head"]},
        assumption_hashes=(asm1.canonical_hash,), statistics={"mean_delta": 0.05},
        dag_epoch_read=ep_base, dag_epoch_commit=0,
        evidence_mode=EvidenceMode.MEASURED_REAL,
    )

    with pytest.raises(StaleFencingTokenError):
        dag.commit_verified_bundle(cand1, g1.lease_key, g1.fencing_token, payload, sig, vkey.key_id)

    # Valid measured commit succeeds (Case A)
    res_a = dag.commit_verified_bundle(cand1, g2.lease_key, g2.fencing_token, payload, sig, vkey.key_id)
    assert res_a.status == "COMMITTED"

    # Invariant I1: Attempting to add cyclic SUPERSEDES edge clm_base -> clm_c1 fails!
    with pytest.raises(AcyclicityViolationError):
        dag.add_edge("clm_base", "clm_c1", EdgeKind.SUPERSEDES)

    # Case B: Concurrent orthogonal SOTA commit triggers COMPOSITIONAL_MERGE_REQUIRED instead of abort
    g3 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_ortho", "chr_3")
    cand2 = ClaimRecord(
        claim_id="clm_c2_ortho", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_c2"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("c2"),
        mechanism_spec={"summary": "c2"}, ast_footprint_ops={"symbols": ["kv_cache.py::quant"]},
        assumption_hashes=(asm1.canonical_hash,), statistics={"mean_delta": 0.04},
        dag_epoch_read=ep_base, dag_epoch_commit=0,
        evidence_mode=EvidenceMode.MEASURED_REAL,
    )
    res_b = dag.commit_verified_bundle(cand2, g3.lease_key, g3.fencing_token, payload, sig, vkey.key_id)
    assert res_b.status == "COMMITTED_ORTHOGONAL_MERGE_QUEUED"

    # Invariant I5: Budget of 2 is now exhausted -> 3rd commit raises OracleExhaustedError until shard rotation
    g4 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_3", "chr_4")
    cand3 = ClaimRecord(
        claim_id="clm_c3", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_c3"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("c3"),
        mechanism_spec={"summary": "c3"}, ast_footprint_ops={"symbols": ["attn.py::head"]},
        assumption_hashes=(asm1.canonical_hash,), statistics={"mean_delta": 0.06},
        dag_epoch_read=ep_base, dag_epoch_commit=0,
        evidence_mode=EvidenceMode.MEASURED_REAL,
    )
    with pytest.raises(OracleExhaustedError):
        dag.commit_verified_bundle(cand3, g4.lease_key, g4.fencing_token, payload, sig, vkey.key_id)

    # Rotate shard -> Case C (overlapping symbol attn.py::head) dispatches HEAD_TO_HEAD_REBASE_DISPATCH
    dag.rotate_contract_oracle_shard("ctr_1", "kms://o_v2", [sha256_hex("sealed_shard_2")], new_budget=10)
    res_c = dag.commit_verified_bundle(cand3, g4.lease_key, g4.fencing_token, payload, sig, vkey.key_id)
    assert res_c.status == "REBASE_DISPATCHED"

    # Assumption Invalidation Cascade & Retraction Cascade
    f_claim = ClaimRecord(
        claim_id="clm_fail", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.FALSIFIED_PATH, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_fail"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("fail"),
        mechanism_spec={"causal_hypothesis": "naive fp16 scale"}, assumption_hashes=(asm1.canonical_hash,),
        reopen_trigger_hashes=(asm1.canonical_hash,), statistics={"cs_hi": -0.01},
        failure_taxonomy=("SUBSET_FUTILITY",), dag_epoch_read=ep_base, dag_epoch_commit=0,
    )
    dag.commit_falsified_path(f_claim)
    priors_before = dag.build_charter_context("clm_base", "ctr_1", {asm1.canonical_hash}, deterministic_embed("attn"))
    assert len(priors_before) == 1
    reopened = dag.invalidate_assumption(asm1.canonical_hash, "clm_c1")
    assert "clm_fail" in reopened
    priors_after = dag.build_charter_context("clm_base", "ctr_1", {asm1.canonical_hash}, deterministic_embed("attn"))
    assert len(priors_after) == 0  # Invalidated falsified path no longer poisons Scout prompts!


# =============================================================================
# Subsystem 2 Tests: Control Plane, Spectral Bisection, PID & 3-Tier SDS
# =============================================================================

def test_subsystem2_ppr_spectral_split_pid_and_sds(tmp_path: Path):
    cluster = GAIASwarmCluster(state_dir=tmp_path / "state")
    # Default ingestion leaves metadata-only external baselines as EXTERNAL_UNREPRODUCED
    cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1)
    assert len(cluster.dag.list_claims(topic_id="TOPIC_ML_ATTENTION", status=EpistemicStatus.VERIFIED_CLAIM)) == 0
    ext_claims = cluster.dag.list_claims(topic_id="TOPIC_ML_ATTENTION", status=EpistemicStatus.EXTERNAL_UNREPRODUCED)
    assert len(ext_claims) == 1

    # Human steering boost vs hard mute
    boost_res = cluster.gmc.upsert_human_directive("TOPIC_ML_ATTENTION", boost_weight=5.0)
    mute_res = cluster.gmc.upsert_human_directive("TOPIC_ML_QUANTIZATION", boost_weight=0.0, hard_mute=True)
    assert boost_res["post_push_potential_phi"] > 0.0
    assert mute_res["post_push_potential_phi"] == 0.0

    # Shi-Malik Spectral Bisection
    scaler = ElasticScalingEngine()
    topics = ["T_A1", "T_A2", "T_B1", "T_B2"]
    cross = {("T_A1", "T_A2"): 10.0, ("T_B1", "T_B2"): 10.0, ("T_A1", "T_B1"): 0.1}
    plan = scaler.compute_shi_malik_bisection("co_1", topics, cross_edges=cross)
    assert set(plan.keep_topics) in ({"T_A1", "T_A2"}, {"T_B1", "T_B2"})
    assert set(plan.keep_topics) | set(plan.transfer_topics) == set(topics)

    # Zero-downtime split execution on an orchestrator with 2 topics
    ml_co = next(co for co in cluster.gmc.orchestrators.values() if co.vertical == DomainVertical.ML_AI_SYSTEMS)
    if len(ml_co.owned_topics) >= 2:
        split_info = cluster.gmc.execute_zero_downtime_split(ml_co.orchestrator_id)
        assert split_info is not None
        assert len(split_info["transferred_topics"]) >= 1

    # Tier-B Anti-Windup PID bounds [0.15, 0.50]
    pid = ScoutFinisherPIDState()
    for _ in range(30):
        f_hi = pid.step(queue_hours=0.0)
        assert 0.15 <= f_hi <= 0.50
    for _ in range(30):
        f_lo = pid.step(queue_hours=20.0)
        assert 0.15 <= f_lo <= 0.50

    # 3-Tier SDS: identical proposal blocked at Tier-1; distinct mechanism allowed
    base = ext_claims[0]
    owner_id, owner_ep = cluster.gmc.topic_ownership["TOPIC_ML_ATTENTION"]
    prop1 = LeaseProposal(
        orchestrator_id=owner_id, ownership_epoch=owner_ep, topic_id="TOPIC_ML_ATTENTION",
        vertical=DomainVertical.ML_AI_SYSTEMS, requested_mode="SHARED_SCOUT",
        target_baseline_claim_id=base.claim_id, evaluation_contract_id=base.contract_id,
        dag_epoch_read=cluster.dag.current_epoch(),
        bottleneck_vec=deterministic_embed("kv cache bandwidth"),
        mechanism_vec=deterministic_embed("block sparse flash attention tiling"),
        mechanism_spec={"ast_targets": ["attn.py::tile"], "expected_components": ["tiling"]},
        active_assumption_hashes=frozenset(base.assumption_hashes),
    )
    d1 = cluster.gmc.sds.evaluate_and_acquire_lease(prop1)
    assert d1.verdict == DedupVerdict.ALLOW_ORTHOGONAL

    prop1_dup = LeaseProposal(**{**prop1.__dict__, "charter_id": new_id("chr")})
    d2 = cluster.gmc.sds.evaluate_and_acquire_lease(prop1_dup)
    assert d2.verdict == DedupVerdict.DEDUP_KILL and d2.resolved_at_tier == 1


# =============================================================================
# Subsystem 3 Tests: Anytime-Valid e-Processes, Control Variates, e-LOND & Vault
# =============================================================================

def test_subsystem3_anytime_peeking_validity_and_vertical_adapters():
    # 1. Adversarial Peeking Null Test across 400 null trajectories (H0: mu = 0.02)
    rng = np.random.default_rng(12345)
    alpha = 0.05
    false_positives = 0
    n_traj = 400
    for _ in range(n_traj):
        deltas = rng.normal(0.02, 0.08, size=30).tolist()
        ep = RunningEProcess(EProcessFamily.SELF_NORMALIZED_SYMMETRIC, rope_delta_min=0.02)
        peaked = False
        for t in range(1, len(deltas) + 1):
            res = ep.update([deltas[t - 1]], alpha=alpha)
            if res.e_efficacy >= 1.0 / alpha:
                peaked = True
                break
        if peaked:
            false_positives += 1
    assert false_positives / n_traj <= alpha + 0.02  # Anytime-valid supermartingale bound!

    # 2. Physics Multi-Fidelity Control Variates unbiasedness under +10 sigma surrogate bias
    rng2 = np.random.default_rng(777)
    noise = rng2.normal(0.0, 0.1, size=200)
    dh = 0.0 + noise + rng2.normal(0.0, 0.02, size=200)  # True null effect = 0
    ds = 1.0 + 0.95 * noise + rng2.normal(0.0, 0.02, size=200)  # Massive +10*sigma additive bias!
    indep_mean = 1.0  # Unbiased expectation of biased surrogate
    cv_deltas, beta = transform_physics_control_variates(dh.tolist(), ds.tolist(), indep_mean)
    assert abs(float(np.mean(cv_deltas))) < 0.03
    assert beta > 0.7  # Variance reduction factor achieved

    # 3. Comp-Bio Z'-factor plate quality gate rejects bad plates
    assert compute_plate_z_prime(1.0, 0.03, 0.0, 0.03) > 0.50
    assert compute_plate_z_prime(1.0, 0.13, 0.0, 0.13) < 0.50
    obs_bio = VerticalObservationBundle(
        vertical=DomainVertical.COMP_BIO_WETLAB,
        paired_deltas=[0.12, 0.14, 0.99],
        plate_controls=[
            {"mu_pos": 1.0, "sd_pos": 0.03, "mu_neg": 0.0, "sd_neg": 0.03},
            {"mu_pos": 1.0, "sd_pos": 0.03, "mu_neg": 0.0, "sd_neg": 0.03},
            {"mu_pos": 1.0, "sd_pos": 0.15, "mu_neg": 0.0, "sd_neg": 0.15},
        ],
    )
    bio_out = CrossVerticalAdapterRegistry.evaluate_vertical(obs_bio, rope_delta_min=0.05)
    assert bio_out.rejected_plates == 1 and len(bio_out.effective_deltas) == 2

    # 4. Starvation-proof e-LOND: 500 ML null tests do NOT change Wet-Lab's alpha_1!
    elond = PartitionedELondController(alpha_global=0.01)
    bio_alpha_before = elond.peek_current_alpha(DomainVertical.COMP_BIO_WETLAB)
    for _ in range(500):
        elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=0.5)
    assert elond.peek_current_alpha(DomainVertical.COMP_BIO_WETLAB) == bio_alpha_before
    # Formal math consumes zero FDR budget
    math_res = elond.test_and_commit(DomainVertical.FORMAL_MATH_PROOFS, e_value=float("inf"))
    assert math_res["passed_fdr"] is True and math_res["zero_debit"] is True

    # 5. Holdout Vault lifecycle transitions ACTIVE_EXACT -> ACTIVE_THRESHOLDOUT -> EXHAUSTED_RETIRED
    vault = HoldoutVault()
    sh = vault.provision_shard("ctr_tiny", sample_size_n=50, tolerance_tau_gen=0.05)
    assert sh.state == ShardState.ACTIVE_EXACT
    for _ in range(sh.max_total_queries_m):
        out = vault.evaluate_holdout_query("ctr_tiny", val_mean_delta=0.05, holdout_mean_delta=0.05)
        assert out["allowed"] is True
    exhausted = vault.evaluate_holdout_query("ctr_tiny", val_mean_delta=0.05, holdout_mean_delta=0.05)
    assert exhausted["allowed"] is False and exhausted["error"] == "ORACLE_EXHAUSTED"

    # 6. Ablation Attribution Confounder Rejection
    s3 = StatisticalGatingEngine()
    conf = s3.evaluate_ablation_gate(
        full_deltas=[0.10, 0.11, 0.09, 0.10],
        scaffold_only_deltas=[0.09, 0.10, 0.085, 0.095],
        loo_deltas_by_component={"c1": [0.10, 0.11, 0.09, 0.10]},
    )
    assert conf.confounded_fail is True and "ABLATION_CONFOUNDED_ENGINEERING" in conf.diagnostic_codes


# =============================================================================
# Subsystem 4 Tests: Context Packing, Zero-Hallucination Compiler & PDF
# =============================================================================

def test_subsystem4_context_packer_and_manuscript_compiler():
    # ContextBudgetPacker filters out priors whose assumptions don't hold
    packer = ContextBudgetPacker(max_tokens=1000)
    charter = CharterPacket(
        charter_id="c1", topic_id="T1", vertical="ML_AI_SYSTEMS", dag_epoch_read=1,
        lease_id="l1", fencing_token=1, target_baseline_claim_id="b1",
        baseline_artifact_hash="h1", baseline_metric_mean=0.7, evaluation_contract_id="ctr1",
        oracle_lineage_hashes=frozenset(), rope_delta_min=0.02, max_budget_credits=20.0,
        max_refinement_rounds=3, active_assumption_hashes=frozenset({"asm_A"}),
        negative_priors=(
            FalsifiedPrior("f1", "valid_prior_op", ("FUTILITY",), -0.01, frozenset({"asm_A"})),
            FalsifiedPrior("f2", "stale_assumption_op", ("FUTILITY",), -0.02, frozenset({"asm_B"})),
        ),
        cross_vertical_hints=(), baseline_context_text="base", baseline_ast_index="main.py",
    )
    ctx = packer.build_stage1_context(charter)
    assert "valid_prior_op" in ctx
    assert "stale_assumption_op" not in ctx

    # GroundedManuscriptCompiler rejects ungrounded float literals and builds valid PDF
    class _DummyDAG:
        async def verify_layer0_citations(self, keys: list[str]) -> list[str]:
            return [k for k in keys if k != "cw_valid"]

    compiler = GroundedManuscriptCompiler(_DummyDAG())  # type: ignore[arg-type]
    run = SignedExperimentRun(
        run_id="run_123", stage="FULL_SET", status=HarnessStatus.OK,
        artifact_hash="a1", parent_artifact_hashes=("b1",), metric_series=(0.08, 0.09),
        mean_gain=0.085, se_gain=0.005, resource_vector={"wall_sec": 10.0},
        invariants_passed=True, invariant_details=[], truncated_stderr="",
        cost_credits=1.0, harness_signature="sig_abc",
    )
    savi = SAVIGateResult(EpistemicVerdict.PASS_LOCAL, 55.0, 0.04, 0.12, 0.085, 6)

    bad_tex = r"\section{Results} We achieved 0.9923 accuracy without a macro."
    with pytest.raises(MetricHallucinationError):
        asyncio.run(compiler.compile_and_verify(bad_tex, {"run_123": run}, {"run_123": savi}))

    good_tex = r"\section{Results} Building on \cite{cw_valid}, gain is \metric{run_123}{mean_gain} with CS \cs{run_123}{mean_gain}."
    hydrated, pdf_bytes, pdf_hash, bindings = asyncio.run(
        compiler.compile_and_verify(good_tex, {"run_123": run}, {"run_123": savi}, title="Test Paper")
    )
    assert "0.0850" in hydrated and "[0.0400, 0.1200]" in hydrated
    assert pdf_bytes.startswith(b"%PDF-1.4") and b"%%EOF" in pdf_bytes
    assert len(bindings) == 2 and len(pdf_hash) == 64


# =============================================================================
# Subsystem 5 Tests: SPIFFE Policy, SeedKDF, Chaos Canaries & Remote Harness
# =============================================================================

def test_subsystem5_zero_cross_subsystem_imports():
    """Verify CV_execution_harness has zero Python imports from other GAIA subsystems (Option B isolation)."""
    import ast

    forbidden_roots = {"GAIA_engine", "control_plane", "CV_statistical_gating", "scientist_two"}
    harness_dir = ROOT / "CV_execution_harness"
    py_files = sorted(harness_dir.glob("*.py"))
    assert len(py_files) >= 5

    violations: list[str] = []
    for fpath in py_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden_roots:
                        violations.append(f"{fpath.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden_roots:
                    violations.append(f"{fpath.name}: from {node.module} import ...")

    assert violations == [], f"Cross-subsystem imports found in CV_execution_harness: {violations}"


def test_remote_harness_preflight_enforcement(tmp_path: Path):
    """Verify standalone remote harness validates leases & Oracle Independence against Meta-Controller HTTP API (including ZERO verifier bypass)."""
    async def _run() -> None:
        cluster = GAIASwarmCluster(state_dir=tmp_path / "pf_state", allow_fixture_promotion=True)
        cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, allow_fixture_baseline=True)
        mc_server = MetaControllerHTTPServer(cluster, host="127.0.0.1", port=18772)
        mc_url = await mc_server.start()

        try:
            base = cluster.dag.list_claims(topic_id="TOPIC_ML_ATTENTION", status=EpistemicStatus.FIXTURE_VERIFIED)[0]
            grant = cluster.leases.acquire_scout_lease(base.claim_id, base.contract_id, "chr_remote_pf", baseline_artifact_hash=base.artifact_hash)

            standalone_harness = CrossVerticalExecutionHarness(
                preflight_provider=RemoteClusterPreFlightClient(mc_url),
                enforce_leases=True,
                trust_tier=TrustTier.UNTRUSTED_WORKER,
            )
            verifier_harness = CrossVerticalExecutionHarness(
                preflight_provider=RemoteClusterPreFlightClient(mc_url),
                enforce_leases=True,
                trust_tier=TrustTier.SEALED_VERIFIER,
            )

            # 1. Forged/invalid lease is rejected remotely via /v1/preflight/check
            bad_rec = await standalone_harness.execute(
                "chr_forged", base.contract_id, "SUBSET",
                base.artifact_hash, "PATCH_V1:clean", 3, "lease_forged", 999999,
                vertical=DomainVertical.ML_AI_SYSTEMS.value, caller_role="scout",
            )
            assert bad_rec.status == HarnessStatus.SECURITY_VIOLATION

            # 2. Forged VERIFIER lease is ALSO rejected (zero caller_role == "verifier" bypass!)
            forged_ver = await verifier_harness.execute(
                "chr_forged_v", base.contract_id, "VERIFIER_SEALED",
                base.artifact_hash, "PATCH_V1:clean", 6, "lease_forged_v", 999999,
                vertical=DomainVertical.ML_AI_SYSTEMS.value, caller_role="verifier",
            )
            assert forged_ver.status == HarnessStatus.SECURITY_VIOLATION

            # 3. Active valid scout lease passes remote preflight and returns signed OK receipt
            ok_rec = await standalone_harness.execute(
                "chr_remote_pf", base.contract_id, "SUBSET",
                base.artifact_hash, "PATCH_V1:clean", 3, grant.lease_id, grant.fencing_token,
                vertical=DomainVertical.ML_AI_SYSTEMS.value, caller_role="scout",
            )
            assert ok_rec.status == HarnessStatus.OK
            ok_env = standalone_harness.get_signed_receipt(ok_rec.run_id)
            assert ok_env is not None and standalone_harness.attestor.verify_envelope(ok_env) is True

            # 4. After lease revocation, remote preflight blocks immediately
            cluster.leases.revoke_lease(grant.lease_id)
            revoked_rec = await standalone_harness.execute(
                "chr_remote_pf_2", base.contract_id, "SUBSET",
                base.artifact_hash, "PATCH_V1:after_revoke", 3, grant.lease_id, grant.fencing_token,
                vertical=DomainVertical.ML_AI_SYSTEMS.value, caller_role="scout",
            )
            assert revoked_rec.status == HarnessStatus.SECURITY_VIOLATION
        finally:
            await mc_server.stop()

    asyncio.run(_run())


def test_subsystem5_chaos_canaries_spiffe_and_seed_kdf():
    harness = CrossVerticalExecutionHarness(enforce_leases=False)

    # 1. 100% catch rate on all 6 Epistemic Chaos Canaries
    canary_report = run_epistemic_chaos_canary_suite(harness)
    assert canary_report["all_passed"] is True
    assert canary_report["catch_rate"] == 1.0

    # 2. SPIFFE Capability Matrix blocks Scout from invoking VERIFIER_SEALED
    denied = harness.submit_experiment(
        "c_spiffe", "ctr_1", DomainVertical.ML_AI_SYSTEMS, "VERIFIER_SEALED",
        sha256_hex("b"), "PATCH_V1:clean", 3, "l1", 1, caller_role="scout"
    )
    assert denied.status == HarnessStatus.SECURITY_VIOLATION.value

    # 3. SeedKDF determinism + AppendReplicates non-overlapping extension
    kdf = SeedKDF()
    assert kdf.derive_seed("ctr_1", "SUBSET", 0) == kdf.derive_seed("ctr_1", "SUBSET", 0)
    assert kdf.derive_seed("ctr_1", "SUBSET", 0) != kdf.derive_seed("ctr_1", "SUBSET", 1)
    r_init = harness.submit_experiment(
        "c_ext", "ctr_1", DomainVertical.ML_AI_SYSTEMS, "FULL_SET",
        sha256_hex("b"), "PATCH_V1:clean", 3, "l1", 1, caller_role="finisher"
    )
    r_ext = harness.append_replicates(r_init.execution_id, 4, "l1", 1, caller_role="finisher")
    assert len(r_ext.observations) == 7
    assert [o.replicate_idx for o in r_ext.observations] == [0, 1, 2, 3, 4, 5, 6]
    assert harness.attestor.verify_envelope(r_ext.envelope) is True


# =============================================================================
# Slice 1-4 Hardening Verification Tests (Audit Closure)
# =============================================================================

def test_slice1_live_measured_real_two_machine_transaction_and_tamper_rejection(tmp_path: Path):
    """Full live MEASURED_REAL end-to-end transaction across separate remote Worker + Sealed Verifier + Meta-Controller with remote preflight & Bearer auth."""
    async def _run() -> None:
        cluster = GAIASwarmCluster(
            state_dir=tmp_path / "measured_state",
            allow_fixture_promotion=False,  # Strict production mode: ONLY MEASURED_REAL can become VERIFIED_CLAIM!
            enable_real_ml_executor=True,
            auth_token="shared_cluster_secret",
        )
        mc_server = MetaControllerHTTPServer(cluster, host="127.0.0.1", port=18775)
        mc_url = await mc_server.start()

        # Separate UNTRUSTED_WORKER and SEALED_VERIFIER remote harness servers with distinct random Ed25519 keys
        worker_harness = CrossVerticalExecutionHarness(
            preflight_provider=RemoteClusterPreFlightClient(mc_url),
            enforce_leases=True,
            executor_id="remote_ml_worker_01",
            trust_tier=TrustTier.UNTRUSTED_WORKER,
            enable_real_ml_executor=True,
        )
        verifier_harness = CrossVerticalExecutionHarness(
            preflight_provider=RemoteClusterPreFlightClient(mc_url),
            enforce_leases=True,
            executor_id="remote_ml_verifier_01",
            trust_tier=TrustTier.SEALED_VERIFIER,
            enable_real_ml_executor=True,
        )
        assert worker_harness.attestor.keypair.public_bytes() != verifier_harness.attestor.keypair.public_bytes()

        w_server = HarnessHTTPServer(
            worker_harness, host="127.0.0.1", port=18766, auth_tokens={"shared_cluster_secret": "worker"}
        )
        v_server = HarnessHTTPServer(
            verifier_harness, host="127.0.0.1", port=18767, auth_tokens={"shared_cluster_secret": "verifier"}
        )
        w_url = await w_server.start()
        v_url = await v_server.start()

        try:
            import aiohttp

            # Register both remote nodes via HTTP API (also verify 0.0.0.0 is rejected!)
            w_tel = worker_harness.telemetry_summary()
            v_tel = verifier_harness.telemetry_summary()
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{mc_url}/v1/harnesses/register",
                    json={"harness_id": "bad_bind", "endpoint_url": "http://0.0.0.0:8765"},
                ) as resp:
                    assert resp.status == 400

                async with session.post(
                    f"{mc_url}/v1/harnesses/register",
                    json={
                        "harness_id": "remote_ml_worker_01",
                        "endpoint_url": w_url,
                        "supported_verticals": ["ML_AI_SYSTEMS"],
                        "trust_tier": "UNTRUSTED_WORKER",
                        "public_key_hex": w_tel["signer_public_key_hex"],
                        "signer_key_id": w_tel["signer_key_id"],
                        "evidence_modes": w_tel["adapters"],
                    },
                ) as resp:
                    assert resp.status == 200

                async with session.post(
                    f"{mc_url}/v1/harnesses/register",
                    json={
                        "harness_id": "remote_ml_verifier_01",
                        "endpoint_url": v_url,
                        "supported_verticals": ["ML_AI_SYSTEMS"],
                        "trust_tier": "SEALED_VERIFIER",
                        "public_key_hex": v_tel["signer_public_key_hex"],
                        "signer_key_id": v_tel["signer_key_id"],
                        "evidence_modes": v_tel["adapters"],
                    },
                ) as resp:
                    assert resp.status == 200

                # Verify /ready endpoint on remote harness
                async with session.get(f"{w_url}/ready") as resp:
                    assert resp.status == 200
                    ready_data = await resp.json()
                    assert ready_data["trust_tier"] == "UNTRUSTED_WORKER"

            # Ingest corpus with REAL measured baseline reproduction (executes isolated python3 -I subprocess!)
            ingest = cluster.ingest_from_blob(
                ROOT / "storage_blob", materialize_top_n=1, auto_reproduce=True
            )
            assert ingest["ingested_count"] == 6
            ml_bases = cluster.dag.list_claims(topic_id="TOPIC_ML_ATTENTION", status=EpistemicStatus.VERIFIED_CLAIM)
            assert len(ml_bases) == 1
            assert ml_bases[0].evidence_mode == EvidenceMode.MEASURED_REAL

            # Run a real ML_AI_SYSTEMS autonomous branch across remote worker + remote sealed verifier!
            cluster.gmc.run_control_epoch()
            ml_co = next(co for co in cluster.gmc.orchestrators.values() if co.vertical == DomainVertical.ML_AI_SYSTEMS)
            branch_res = await cluster.run_single_agent_pipeline(
                ml_co,
                custom_direction="Apply quadratic ridge interaction features",
                topic_override="TOPIC_ML_ATTENTION",
            )
            assert branch_res["verdict"] == "VERIFIED_CLAIM"
            assert branch_res["committed_claim_id"] is not None

            committed = cluster.dag.get_claim(branch_res["committed_claim_id"])
            assert committed is not None
            assert committed.status == EpistemicStatus.VERIFIED_CLAIM
            assert committed.evidence_mode == EvidenceMode.MEASURED_REAL

            # Verify remote worker receipt metric-tampering detection!
            assert len(worker_harness._executions) >= 2
            full_exec = next(r for r in worker_harness._executions.values() if r.stage == "FULL_SET")
            valid_sig = full_exec.envelope.ed25519_signature_hex
            valid_val = f"{float(full_exec.receipt_payload['mean_gain']):.4f}"
            assert cluster.harness_client.verify_signature(full_exec.execution_id, "mean_gain", valid_val, valid_sig) is True
            assert cluster.harness_client.verify_signature(full_exec.execution_id, "mean_gain", "9.9999", valid_sig) is False
        finally:
            await v_server.stop()
            await w_server.stop()
            await mc_server.stop()

    asyncio.run(_run())


def test_slice2_provenance_fencing_and_no_silent_llm_fallback(tmp_path: Path):
    """Verify fixture claims cannot become VERIFIED_CLAIM, fixture mode isolates to FIXTURE_VERIFIED, and OpenAI router fails closed."""
    # 1. No silent LLM fallback by default on provider error
    router = OpenAICompatibleLLMRouter(
        api_url="http://127.0.0.1:19998/v1/chat/completions",
        api_key="sk-invalid-test",
        fallback=AutonomousResearchLLMRouter(seed=1),
        allow_fixture_fallback=False,
    )
    with pytest.raises(RuntimeError, match="LLM_PROVIDER_UNAVAILABLE"):
        asyncio.run(router.complete_json("MODEL_TIER_FAST", "seed_idea_generator", "hello", {}))

    # 2. Isolated fixture mode promotes strictly to FIXTURE_VERIFIED (never canonical VERIFIED_CLAIM)
    async def _run_fixture_isolated() -> None:
        cluster = GAIASwarmCluster(
            state_dir=tmp_path / "fixture_isolated",
            allow_fixture_promotion=True,
            enable_real_ml_executor=False,
        )
        cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, allow_fixture_baseline=True)
        cycle = await cluster.run_swarm_cycle(max_parallel_per_orchestrator=1)
        assert cycle["canonical_verified_claims"] == 0
        assert cycle["fixture_verified_claims"] >= 3

    asyncio.run(_run_fixture_isolated())


def test_slice3_durable_elond_holdout_power_calibration_and_statistical_rigor(tmp_path: Path):
    """Verify warm-start e-LOND power calibration, QUANTILE_BETTING/BETTING_ONS fixes, SQLite restart durability, and operational isolation."""
    # 1. Warm-start e-LOND gamma_k sums strictly <= 1.0 and dramatically reduces initial 1/alpha_1 hurdle
    elond_mem = PartitionedELondController(alpha_global=0.01)
    ml_stream = elond_mem.streams[DomainVertical.ML_AI_SYSTEMS]
    gamma_sum = sum(ml_stream.gamma_k(k) for k in range(1, 5000))
    assert gamma_sum <= 1.0 + 1e-12
    alpha_1 = elond_mem.peek_current_alpha(DomainVertical.ML_AI_SYSTEMS)
    assert 1.0 / alpha_1 < 5000.0  # Was ~98,000 before warm-start calibration!
    req_n = compute_required_replicates(
        family=EProcessFamily.SELF_NORMALIZED_SYMMETRIC,
        expected_delta=0.08,
        rope_delta_min=0.02,
        noise_std=0.03,
        target_alpha=alpha_1,
    )
    assert 12 <= req_n <= 60

    # 2. QUANTILE_BETTING honors candidate m in CS inversion (no constant-m bug!)
    q_ep = RunningEProcess(EProcessFamily.QUANTILE_BETTING, rope_delta_min=0.0, quantile_tau=0.5)
    q_res = q_ep.update([0.0] * 25 + [1.0] * 25, alpha=0.05)
    assert q_res.cs_lower < 0.5 < q_res.cs_upper

    # 3. BETTING_ONS reports exact clipped estimand & clipped_observations count
    b_ep = RunningEProcess(EProcessFamily.BETTING_ONS, rope_delta_min=0.0, bounds=(-0.1, 0.1))
    b_res = b_ep.update([0.5, 0.5, 0.05, 0.05], alpha=0.05)
    assert b_res.clipped_observations == 2
    assert abs(b_res.mean_delta - 0.075) < 1e-6  # mean([0.1, 0.1, 0.05, 0.05]) = 0.075

    # 4. Restart durability across SQLite for e-LOND, HoldoutVault, LeaseManager, and GlobalMetaController!
    db_path = tmp_path / "durable_s1.sqlite"
    l0_dir = tmp_path / "durable_l0"
    dag1 = EpistemicDAG(db_path)
    l0_1 = Layer0Lakehouse(l0_dir)
    leases1 = LeaseManager(dag1)
    s3_1 = StatisticalGatingEngine(dag=dag1)
    gmc1 = GlobalMetaController(dag1, l0_1, leases1, fdr_alpha_lookup=s3_1.elond.peek_current_alpha)

    s3_1.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=5000.0)
    s3_1.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=0.5)
    s3_1.vault.provision_shard("ctr_persist", sample_size_n=100, tolerance_tau_gen=0.05)
    allowed_pre, _, _ = s3_1.vault.reserve_query("ctr_persist", debit_immediately=True)
    assert allowed_pre is True
    g_pers = leases1.acquire_scout_lease("clm_p", "ctr_persist", "chr_p")
    gmc1.upsert_human_directive("TOPIC_PERSIST", boost_weight=4.5, hard_mute=False, rationale="persist check")

    # Recreate completely fresh Python instances against the SAME SQLite database!
    dag2 = EpistemicDAG(db_path)
    l0_2 = Layer0Lakehouse(l0_dir)
    leases2 = LeaseManager(dag2)
    s3_2 = StatisticalGatingEngine(dag=dag2)
    gmc2 = GlobalMetaController(dag2, l0_2, leases2, fdr_alpha_lookup=s3_2.elond.peek_current_alpha)

    assert s3_2.elond.streams[DomainVertical.ML_AI_SYSTEMS].next_test_index_k == 3
    assert s3_2.elond.streams[DomainVertical.ML_AI_SYSTEMS].verified_discoveries_r == 1
    assert s3_2.vault.shards["ctr_persist"].queries_used_m == 1
    assert leases2.validate(g_pers.lease_id, g_pers.fencing_token) is True
    assert any(d.target_node_id == "TOPIC_PERSIST" and d.boost_weight == 4.5 for d in gmc2.directives.values())

    # 5. Operational incidents (OPERATIONAL_BLOCKED) never leak into FALSIFIED_PATH negative priors
    dag2.upsert_topic_cluster(TopicCluster(topic_id="T_OP", vertical=DomainVertical.ML_AI_SYSTEMS))
    op_ora = sha256_hex("op_ora_shard")
    op_art = sha256_hex("op_incident_art")
    dag2.register_artifact_with_ancestry(ArtifactRecord(op_ora, ArtifactKind.DATASET_SHARD, "kms://op_ora"))
    dag2.register_artifact_with_ancestry(ArtifactRecord(op_art, ArtifactKind.EXEC_TRACE, "cas://op"))
    dag2.register_evaluation_contract(
        EvaluationContract(
            contract_id="ctr_persist", vertical=DomainVertical.ML_AI_SYSTEMS,
            harness_image_digest="sha256:h", subset_oracle_uri="s://s", sealed_oracle_shard_ref="kms://op_ora",
            oracle_root_artifact_hashes=(op_ora,), primary_metric_spec={"name": "acc"},
            rope_delta_min=0.02, pareto_constraints={}, invariants_spec={}, holdout_query_budget=10,
        )
    )
    op_claim = ClaimRecord(
        claim_id="clm_op_blocked", topic_id="T_OP", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.OPERATIONAL_BLOCKED, contract_id="ctr_persist", target_baseline_id=None,
        artifact_hash=op_art, mechanism_canonical_key=sha256_hex("op_k"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("op"),
        mechanism_spec={"causal_hypothesis": "transient network timeout"},
        statistics={},
        failure_taxonomy=("ORACLE_EXHAUSTED",), dag_epoch_read=0, dag_epoch_commit=0,
    )
    dag2.commit_operational_incident(op_claim, "ORACLE_EXHAUSTED")
    priors = dag2.build_charter_context("clm_p", "ctr_persist", set(), deterministic_embed("attn"))
    assert len(priors) == 0


def test_slice4_outbox_no_rebasing_leak_multiprocess_layer0_hard_mute_and_multipage_pdf(tmp_path: Path):
    """Verify REBASING never leaks to Layer 0, multi-process Layer 0 sync works, hard_mute blocks dispatch, cold-boot chaos works, and PDFs paginate."""
    # 1. Multi-process Layer 0 snapshot sync
    l0_a = Layer0Lakehouse(tmp_path / "mp_l0")
    l0_b = Layer0Lakehouse(tmp_path / "mp_l0")
    w = WorkRecord(
        raw_id="mp_1", source_origin=SourceOrigin.ARXIV,
        title="Cross-Process Snapshot Sync Verification", abstract="Iceberg watermark test.",
        authors=["Bob"], pub_year=2026, vertical=DomainVertical.ML_AI_SYSTEMS,
        arxiv_id_versioned="2601.00001v1", openalex_topic_id="T_MP",
    )
    l0_b.ingest_work(w)
    # Already-open l0_a immediately detects new snapshot via _sync_if_stale()!
    assert len(l0_a.list_works()) == 1
    assert len(l0_a.search_dual_space("Iceberg watermark", top_k=3)) == 1

    # 2. REBASING claim does NOT project into Layer 0 via project_pending_outbox
    dag = EpistemicDAG(tmp_path / "outbox_dag.sqlite")
    leases = LeaseManager(dag)
    vkey = Ed25519KeyPair.from_seed("v_ob", "ob-key")
    dag.register_verifier_public_key(vkey.key_id, vkey.public_bytes())
    dag.upsert_topic_cluster(TopicCluster(topic_id="T_OB", vertical=DomainVertical.ML_AI_SYSTEMS))
    base_h = sha256_hex("ob_base")
    cand_h = sha256_hex("ob_cand")
    ora_h = sha256_hex("ob_ora")
    dag.register_artifact_with_ancestry(ArtifactRecord(base_h, ArtifactKind.CODE_REPO, "cas://b"))
    dag.register_artifact_with_ancestry(ArtifactRecord(cand_h, ArtifactKind.CODE_REPO, "cas://c", parent_hashes=(base_h,)))
    dag.register_artifact_with_ancestry(ArtifactRecord(ora_h, ArtifactKind.DATASET_SHARD, "kms://o"))
    dag.register_evaluation_contract(
        EvaluationContract(
            contract_id="ctr_ob", vertical=DomainVertical.ML_AI_SYSTEMS,
            harness_image_digest="sha256:h", subset_oracle_uri="s://s", sealed_oracle_shard_ref="kms://o",
            oracle_root_artifact_hashes=(ora_h,), primary_metric_spec={"name": "acc"},
            rope_delta_min=0.02, pareto_constraints={}, invariants_spec={}, holdout_query_budget=10,
        )
    )
    ep0 = dag.insert_claim_direct(
        ClaimRecord(
            claim_id="clm_ob_base", topic_id="T_OB", vertical=DomainVertical.ML_AI_SYSTEMS,
            status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_ob", artifact_hash=base_h,
            mechanism_canonical_key=sha256_hex("kb"), bottleneck_vec=deterministic_embed("b"),
            mechanism_vec=deterministic_embed("b"), mechanism_spec={}, ast_footprint_ops={"symbols": ["f.py::x"]},
            statistics={"baseline_mean": 0.70},
            dag_epoch_read=0, dag_epoch_commit=0, verifier_key_id=vkey.key_id, verifier_signature="aa" * 32,
            evidence_mode=EvidenceMode.MEASURED_REAL,
        )
    )
    payload = b"ob_attest"
    sig = vkey.sign_hex(payload)
    g1 = leases.acquire_finisher_lease("clm_ob_base", "ctr_ob", "c1", "chr1")
    c1 = ClaimRecord(
        claim_id="clm_ob_1", topic_id="T_OB", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_ob", target_baseline_id="clm_ob_base",
        artifact_hash=cand_h, mechanism_canonical_key=sha256_hex("k1"), bottleneck_vec=deterministic_embed("b"),
        mechanism_vec=deterministic_embed("c1"), mechanism_spec={}, ast_footprint_ops={"symbols": ["f.py::x"]},
        statistics={"mean_delta": 0.08},
        dag_epoch_read=ep0, dag_epoch_commit=0, evidence_mode=EvidenceMode.MEASURED_REAL,
    )
    dag.commit_verified_bundle(
        c1, g1.lease_key, g1.fencing_token, payload, sig, vkey.key_id,
        projection_payload={"title": "Confirmed Claim 1", "abstract": "confirmed", "vertical": "ML_AI_SYSTEMS"},
    )
    # Concurrent overlapping claim -> REBASING
    g2 = leases.acquire_finisher_lease("clm_ob_base", "ctr_ob", "c2", "chr2")
    c2 = ClaimRecord(
        claim_id="clm_ob_2_rebase", topic_id="T_OB", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_ob", target_baseline_id="clm_ob_base",
        artifact_hash=cand_h, mechanism_canonical_key=sha256_hex("k2"), bottleneck_vec=deterministic_embed("b"),
        mechanism_vec=deterministic_embed("c2"), mechanism_spec={}, ast_footprint_ops={"symbols": ["f.py::x"]},
        statistics={"mean_delta": 0.09},
        dag_epoch_read=ep0, dag_epoch_commit=0, evidence_mode=EvidenceMode.MEASURED_REAL,
    )
    r2 = dag.commit_verified_bundle(
        c2, g2.lease_key, g2.fencing_token, payload, sig, vkey.key_id,
        projection_payload={"title": "Unconfirmed Rebasing Claim", "abstract": "rebasing", "vertical": "ML_AI_SYSTEMS"},
    )
    assert r2.status == "REBASE_DISPATCHED"
    projected = dag.project_pending_outbox(l0_a)
    assert len(projected) == 1  # ONLY Confirmed Claim 1 was projected; REBASING claim did NOT leak!
    assert all("Unconfirmed Rebasing" not in w.title for w in l0_a.list_works())

    # 3. Strict hard_mute dispatch enforcement + fixed mode slot math
    cluster = GAIASwarmCluster(state_dir=tmp_path / "mute_state", allow_fixture_promotion=True)
    cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, allow_fixture_baseline=True)
    ml_co = next(co for co in cluster.gmc.orchestrators.values() if co.vertical == DomainVertical.ML_AI_SYSTEMS)
    ml_co.agent_count_mode = "fixed"
    ml_co.fixed_agent_count = 4
    s_slots, _ = ml_co.target_agent_slots()
    assert s_slots == 4  # Exact fixed slot count (not clipped to 1!)
    for tid in list(ml_co.owned_topics):
        cluster.gmc.upsert_human_directive(tid, boost_weight=0.0, hard_mute=True)
    assert ml_co.select_next_frontier_target() is None
    assert ml_co.synthesize_scout_charter(control_epoch=1) is None

    # 4. Cold-boot startup chaos canaries pass even with unreachable RemoteClusterPreFlightClient!
    dead_pf_harness = CrossVerticalExecutionHarness(
        preflight_provider=RemoteClusterPreFlightClient("http://127.0.0.1:19999"),
        enforce_leases=True,
    )
    chaos = run_epistemic_chaos_canary_suite(dead_pf_harness)
    assert chaos["all_passed"] is True and chaos["catch_rate"] == 1.0

    # 5. Multi-page PDF 1.4 pagination on long manuscript
    long_body = "\n".join(f"Line {i}: Empirical analysis of sparse attention scaling." for i in range(140))
    pdf = render_latex_to_pdf_bytes("Multi-Page GAIA Manuscript", long_body)
    assert pdf.startswith(b"%PDF-1.4") and b"%%EOF" in pdf
    assert b"/Count 4" in pdf or b"/Count 3" in pdf or b"/Count 2" in pdf
    assert b"-- Page 2 of " in pdf


# =============================================================================
# End-to-End Cluster & 3 Main Scripts Integration Tests
# =============================================================================

def test_end_to_end_autonomous_swarm_and_remote_harness(tmp_path: Path):
    async def _run() -> None:
        # Spin up standalone Execution Harness HTTP servers (worker + verifier) & Swarm Meta-Controller HTTP server
        remote_worker = CrossVerticalExecutionHarness(
            enforce_leases=False, trust_tier=TrustTier.UNTRUSTED_WORKER, enable_real_ml_executor=True
        )
        remote_verifier = CrossVerticalExecutionHarness(
            enforce_leases=False, trust_tier=TrustTier.SEALED_VERIFIER, enable_real_ml_executor=True
        )
        w_server = HarnessHTTPServer(remote_worker, host="127.0.0.1", port=18765)
        v_server = HarnessHTTPServer(remote_verifier, host="127.0.0.1", port=18768)
        w_url = await w_server.start()
        v_url = await v_server.start()

        cluster = GAIASwarmCluster(
            state_dir=tmp_path / "cluster_state",
            remote_harness_url=w_url,
            remote_verifier_url=v_url,
            allow_fixture_promotion=True,
            enable_real_ml_executor=True,
        )
        mc_server = MetaControllerHTTPServer(cluster, host="127.0.0.1", port=18770)
        mc_url = await mc_server.start()

        try:
            ingest = cluster.ingest_from_blob(
                ROOT / "storage_blob", materialize_top_n=1, auto_reproduce=True, allow_fixture_baseline=True
            )
            assert ingest["ingested_count"] == 6
            assert len(ingest["materialized_baseline_claims"]) == 6

            # Steer via Meta-Controller HTTP API & register remote worker/verifier nodes
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{mc_url}/v1/directives",
                    json={"target_node_id": "TOPIC_ML_ATTENTION", "boost_weight": 4.0},
                ) as resp:
                    assert resp.status == 200
                async with session.post(
                    f"{mc_url}/v1/harnesses/register",
                    json={
                        "harness_id": "remote_node_1",
                        "endpoint_url": w_url,
                        "trust_tier": "UNTRUSTED_WORKER",
                        "public_key_hex": remote_worker.telemetry_summary()["signer_public_key_hex"],
                    },
                ) as resp:
                    assert resp.status == 200

            # Run full autonomous swarm cycle (Scout 4A -> Finisher 4B -> Zero-Context Verifier 4C -> Layer 1 & Layer 0)
            cycle = await cluster.run_swarm_cycle(
                custom_direction="Maximize algorithmic efficiency across verticals",
                max_parallel_per_orchestrator=1,
            )
            assert cycle["branches_executed"] >= 5
            assert cycle["canonical_verified_claims"] >= 1  # Real measured ML_AI_SYSTEMS claim promoted canonically!
            assert cycle["verified_claims"] >= 3

            # Verify PDF manuscript & autonomous works were projected via transactional outbox into CAS + Layer 0
            l0_swarm = [w for w in cluster.layer0.list_works() if w.source_origin == SourceOrigin.AUTONOMOUS_SWARM]
            assert len(l0_swarm) == cycle["verified_claims"]
        finally:
            await mc_server.stop()
            await v_server.stop()
            await w_server.stop()

    asyncio.run(_run())


def test_three_main_cli_scripts(tmp_path: Path):
    state_dir = tmp_path / "cli_state"

    # 0. Verify --help works on all three Bash scripts
    for script_name in ("ingest_corpus.sh", "run_swarm.sh", "run_harness.sh"):
        hp = subprocess.run(
            ["bash", str(ROOT / "scripts" / script_name), "--help"],
            capture_output=True, text=True, check=True,
        )
        assert "Usage:" in hp.stdout

    # 1. Script 1: Universal Ingestion Engine Bash Script (with real reproduction + fixture fallback for non-ML verticals)
    p1 = subprocess.run(
        [
            str(ROOT / "scripts" / "ingest_corpus.sh"),
            "--state-dir", str(state_dir),
            "--blob-path", str(ROOT / "storage_blob"),
            "--auto-reproduce",
            "--allow-fixture-baseline",
        ],
        capture_output=True, text=True, check=True,
    )
    out1 = json.loads(p1.stdout)
    assert out1["layer0_total_works"] == 6
    assert out1["world_dag_summary"]["total_claims"] >= 6

    # 2. Script 3: CV Execution Harness Chaos Canaries Bash Script
    p3 = subprocess.run(
        [str(ROOT / "scripts" / "run_harness.sh"), "--run-chaos-canaries"],
        capture_output=True, text=True, check=True,
    )
    out3 = json.loads(p3.stdout)
    assert out3["all_passed"] is True and out3["catch_rate"] == 1.0

    # 3. Script 2: Swarm Research & Meta-Controller Customization Bash Script
    p2 = subprocess.run(
        [
            str(ROOT / "scripts" / "run_swarm.sh"),
            "--state-dir", str(state_dir),
            "--cycles", "1",
            "--api-port", "0",
            "--agent-mode", "fixed",
            "--agents-per-orch", "1",
            "--real-ml-executor",
            "--allow-fixture-mode",
            "--steer", "TOPIC_ML_ATTENTION:4.0",
            "--direction", "Prioritize sparse attention & formal proofs",
        ],
        capture_output=True, text=True, check=True,
    )
    out2 = json.loads(p2.stdout)
    assert out2["cycles_executed"] == 1
    assert out2["latest_cycle"]["canonical_verified_claims"] >= 1
    assert out2["latest_cycle"]["verified_claims"] >= 3


# =============================================================================
# Audit Revision P0/P1 Acceptance Tests (audit_revision.md §8.1 & §8.2)
# =============================================================================

def test_revision_p0_cross_vertical_ownership_and_topic_admission(tmp_path: Path):
    """Verify cross-vertical ownership rejection, WAITING_FOR_CLASSIFICATION gating, and no silent exact-topic fallback."""
    cluster = GAIASwarmCluster(state_dir=tmp_path / "adm_state", allow_fixture_promotion=True)
    cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, allow_fixture_baseline=True)

    # 1. ML orchestrator CANNOT own existing ALGORITHMS_DISTRIBUTED_SYS topic (fixes audit_revision.md §1.1 probe!)
    with pytest.raises(CrossVerticalOwnershipError, match="CROSS_VERTICAL_OWNERSHIP_VIOLATION"):
        cluster.gmc.spawn_orchestrator(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            topics=["TOPIC_SYS_CONSENSUS"],
            transfer_ownership=True,
        )

    # 2. Ambiguous topic in WAITING_FOR_CLASSIFICATION cannot be admitted or owned
    cluster.dag.register_topic_revision(
        TopicRevision(
            topic_id="TOPIC_AMBIGUOUS_NEW",
            revision=1,
            research_vertical=DomainVertical.ML_AI_SYSTEMS,
            admission_state=TopicAdmissionState.WAITING_FOR_CLASSIFICATION,
            classification_provenance="heuristic_unconfirmed",
        )
    )
    with pytest.raises(CrossVerticalOwnershipError, match="TOPIC_NOT_APPROVED"):
        cluster.gmc.spawn_orchestrator(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            topics=["TOPIC_AMBIGUOUS_NEW"],
        )

    # 3. Exact-topic charter synthesis NEVER silently switches to another topic when requested topic is muted/ineligible
    cluster.gmc.run_control_epoch()
    ml_co = next(co for co in cluster.gmc.orchestrators.values() if co.vertical == DomainVertical.ML_AI_SYSTEMS)
    cluster.gmc.upsert_human_directive("TOPIC_ML_QUANTIZATION", boost_weight=0.0, hard_mute=True)
    res_muted = ml_co.synthesize_scout_charter(control_epoch=1, topic_override="TOPIC_ML_QUANTIZATION")
    assert res_muted is None
    assert ml_co.last_admission_rejection is not None
    assert ml_co.last_admission_rejection["topic_id"] == "TOPIC_ML_QUANTIZATION"
    assert ml_co.last_admission_rejection["reason"] == "TOPIC_HARD_MUTED"


def test_revision_p0_capability_scheduler_three_exemplar_routes_and_limits(tmp_path: Path):
    """Verify hard-match capability placement across 3 exemplar routes, capacity limits, key rotation, and strict mode."""
    cluster = GAIASwarmCluster(state_dir=tmp_path / "cap_state", production_strict=True)

    # Enroll 3 distinct exemplar capability profiles (+ 1 unapproved + 1 fixture-only)
    cluster.gmc.enroll_capability_profile(
        CapabilityProfile(
            harness_id="gpu_ml_node_1", profile_id="ml-gpu-benchmark", profile_version=2,
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="UNTRUSTED_WORKER",
            endpoint_url="http://10.0.1.11:8765", adapter_version="1.1.0",
            supported_stages=("SUBSET", "FULL_SET", "ABLATION"),
            evidence_modes=("MEASURED_REAL",), hardware_class="gpu-h100", accelerator_class="nvidia-h100",
            isolation_class="kata-microvm", memory_mib=32768, cpu_cores=16, max_concurrency=1,
            data_policy_id="ml-public-v1", approved=True, public_key_hex="11" * 32, signer_key_id="k_ml_1",
        )
    )
    cluster.gmc.enroll_capability_profile(
        CapabilityProfile(
            harness_id="bio_qc_node_1", profile_id="compbio-microscopy-qc", profile_version=1,
            vertical=DomainVertical.COMP_BIO_WETLAB, trust_tier="UNTRUSTED_WORKER",
            endpoint_url="http://10.0.1.12:8765", adapter_version="1.0.0",
            supported_stages=("SUBSET", "FULL_SET"),
            evidence_modes=("MEASURED_REAL",), hardware_class="cpu-highmem",
            isolation_class="read-only-container", memory_mib=65536, cpu_cores=16, max_concurrency=2,
            data_policy_id="approved-offline-microscopy-v1", approved=True, public_key_hex="22" * 32,
        )
    )
    cluster.gmc.enroll_capability_profile(
        CapabilityProfile(
            harness_id="sys_lat_node_1", profile_id="systems-queue-latency", profile_version=3,
            vertical=DomainVertical.ALGORITHMS_DISTRIBUTED_SYS, trust_tier="UNTRUSTED_WORKER",
            endpoint_url="http://10.0.1.13:8765", adapter_version="1.0.0",
            supported_stages=("SUBSET", "FULL_SET"),
            evidence_modes=("MEASURED_REAL",), hardware_class="baremetal-xeon",
            isolation_class="isolated-benchmark-host", memory_mib=16384, cpu_cores=8, max_concurrency=2,
            data_policy_id="sys-bench-v1", approved=True, public_key_hex="33" * 32,
        )
    )
    cluster.gmc.enroll_capability_profile(
        CapabilityProfile(
            harness_id="ml_unapproved_fixture", profile_id="ml-gpu-benchmark", profile_version=2,
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="UNTRUSTED_WORKER",
            endpoint_url="http://10.0.1.99:8765", evidence_modes=("SIMULATION_FIXTURE",),
            hardware_class="gpu-h100", approved=False,
        )
    )

    # 1. Three exemplar routes deterministically land on their exact approved pools
    r_ml = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="UNTRUSTED_WORKER", stage="FULL_SET",
            profile_id="ml-gpu-benchmark", min_profile_version=2, required_hardware_class="gpu-h100",
            min_memory_mib=16384, required_data_policy_id="ml-public-v1", require_measured=True,
        )
    )
    assert r_ml.status == PlacementStatus.LEASED and r_ml.harness_id == "gpu_ml_node_1"

    r_bio = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.COMP_BIO_WETLAB, trust_tier="UNTRUSTED_WORKER", stage="FULL_SET",
            profile_id="compbio-microscopy-qc", required_data_policy_id="approved-offline-microscopy-v1",
            require_measured=True,
        )
    )
    assert r_bio.status == PlacementStatus.LEASED and r_bio.harness_id == "bio_qc_node_1"

    r_sys = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ALGORITHMS_DISTRIBUTED_SYS, trust_tier="UNTRUSTED_WORKER", stage="FULL_SET",
            profile_id="systems-queue-latency", min_profile_version=3,
            required_isolation_class="isolated-benchmark-host", require_measured=True,
        )
    )
    assert r_sys.status == PlacementStatus.LEASED and r_sys.harness_id == "sys_lat_node_1"

    # 2. Capacity saturation -> WAITING_FOR_CAPACITY, then LEASED after release!
    r_ml_busy = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="UNTRUSTED_WORKER", stage="FULL_SET",
            profile_id="ml-gpu-benchmark", require_measured=True,
        )
    )
    assert r_ml_busy.status == PlacementStatus.WAITING_FOR_CAPACITY
    assert r_ml.reservation_id is not None
    cluster.dag.release_capacity_slot(r_ml.reservation_id)
    r_ml_after = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="UNTRUSTED_WORKER", stage="FULL_SET",
            profile_id="ml-gpu-benchmark", require_measured=True,
        )
    )
    assert r_ml_after.status == PlacementStatus.LEASED

    # 3. Missing hardware/policy/sealed pool -> WAITING_FOR_CAPABILITY (no silent downgrade!)
    r_no_sealed = cluster.gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS, trust_tier="SEALED_VERIFIER", stage="VERIFIER_SEALED",
            require_measured=True,
        )
    )
    assert r_no_sealed.status == PlacementStatus.WAITING_FOR_CAPABILITY

    # Production strict FleetRoutingHarnessClient refuses embedded fallback when no sealed pool exists
    with pytest.raises(CapabilityMismatchError, match="WAITING_FOR_CAPABILITY"):
        asyncio.run(
            cluster.harness_client.execute(
                "chr_strict", "ctr_strict", "VERIFIER_SEALED", sha256_hex("b"), "PATCH_V1", 3,
                "l1", 1, vertical="ML_AI_SYSTEMS", caller_role="verifier",
            )
        )

    # 4. Heartbeat/re-registration cannot escalate trust_tier or silently replace enrolled key; key rotation retains history
    with pytest.raises(PermissionError, match="cannot escalate trust_tier"):
        cluster.gmc.register_harness_node(
            "gpu_ml_node_1", "http://10.0.1.11:8765", ["ML_AI_SYSTEMS"], trust_tier="SEALED_VERIFIER"
        )
    new_v = cluster.gmc.rotate_harness_key("gpu_ml_node_1", "aa" * 32, "k_ml_2")
    assert new_v == 2
    prof = cluster.gmc.enrolled_profiles["gpu_ml_node_1:ml-gpu-benchmark"]
    assert prof.key_history[1] == "11" * 32 and prof.key_history[2] == "aa" * 32


def test_revision_p0_concurrent_elond_single_ledger_and_last_holdout_slot(tmp_path: Path):
    """Verify two live engines on one SQLite DB allocate distinct e-LOND k values and handle the LAST holdout slot."""
    db_path = tmp_path / "shared_s3.sqlite"
    dag = EpistemicDAG(db_path)
    gate_a = StatisticalGatingEngine(dag=dag)
    gate_b = StatisticalGatingEngine(dag=dag)

    # 1. Two independent live StatisticalGatingEngine instances allocate strictly distinct k = 1, 2, 3, 4
    r1 = gate_a.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=10.0)
    r2 = gate_b.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=10.0)
    r3 = gate_a.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=5000.0)
    r4 = gate_b.elond.test_and_commit(DomainVertical.ML_AI_SYSTEMS, e_value=10.0)
    assert [r1["elond_test_index_k"], r2["elond_test_index_k"], r3["elond_test_index_k"], r4["elond_test_index_k"]] == [1, 2, 3, 4]

    # 2. Single transactional holdout reservation handles LAST available slot cleanly!
    ora_h = sha256_hex("last_slot_oracle")
    dag.register_artifact_with_ancestry(ArtifactRecord(ora_h, ArtifactKind.DATASET_SHARD, "kms://last"))
    dag.register_evaluation_contract(
        EvaluationContract(
            contract_id="ctr_last_slot", vertical=DomainVertical.ML_AI_SYSTEMS,
            harness_image_digest="sha256:h", subset_oracle_uri="s://s", sealed_oracle_shard_ref="kms://last",
            oracle_root_artifact_hashes=(ora_h,), primary_metric_spec={"name": "acc"},
            rope_delta_min=0.02, pareto_constraints={}, invariants_spec={}, holdout_query_budget=2,
        )
    )
    gate_a.vault.provision_shard("ctr_last_slot", sample_size_n=50, tolerance_tau_gen=0.05)
    gate_a.vault.shards["ctr_last_slot"].max_total_queries_m = 2
    gate_a.vault._persist_shard(gate_a.vault.shards["ctr_last_slot"], is_active=True)

    res1 = gate_a.vault.create_holdout_reservation("ctr_last_slot", attempt_id="att_1")
    res2 = gate_a.vault.create_holdout_reservation("ctr_last_slot", attempt_id="att_2")  # LAST slot!
    res3 = gate_a.vault.create_holdout_reservation("ctr_last_slot", attempt_id="att_3")  # Exhausted!
    assert res1["allowed"] is True
    assert res2["allowed"] is True
    assert res3["allowed"] is False and res3["error"] == "ORACLE_EXHAUSTED"

    # Owning attempt that claimed the LAST slot can still evaluate and consume its reservation!
    ev2 = gate_a.vault.evaluate_holdout_query(
        "ctr_last_slot", val_mean_delta=0.10, holdout_mean_delta=0.10,
        already_debited=True, reservation_id=res2["reservation_id"],
    )
    assert ev2["allowed"] is True


def test_revision_p0_real_submitted_bytes_execution_and_signed_receipt_integrity(tmp_path: Path):
    """Verify RealPythonMLBenchmarkAdapter executes actual submitted candidate Python bytes and rejects digest mismatch."""
    harness = CrossVerticalExecutionHarness(enforce_leases=False, enable_real_ml_executor=True)
    base_h = sha256_hex("ml_real_bytes_base")

    # Candidate A: linear features only (weak accuracy gain ~0.0)
    cand_linear = "RIDGE_REG = 1.0\ndef transform_features(X):\n    return np.hstack([X, np.ones((len(X), 1))])\n"
    sha_lin = sha256_hex(cand_linear)

    # Candidate B: genuine quadratic interaction features (strong measured accuracy gain > +0.08!)
    cand_quad = (
        "RIDGE_REG = 0.5\n"
        "def transform_features(X):\n"
        "    return np.hstack([X, np.ones((len(X), 1)), (X[:, 0] * X[:, 1])[:, None], (X[:, 2] * X[:, 3])[:, None]])\n"
    )
    sha_quad = sha256_hex(cand_quad)

    r_lin = harness.submit_experiment(
        "c_lin", "ctr_bytes", DomainVertical.ML_AI_SYSTEMS, "FULL_SET",
        base_h, f"# SHA256:{sha_lin}\n{cand_linear}", 6, "l1", 1, caller_role="finisher",
    )
    r_quad = harness.submit_experiment(
        "c_quad", "ctr_bytes", DomainVertical.ML_AI_SYSTEMS, "FULL_SET",
        base_h, f"# SHA256:{sha_quad}\n{cand_quad}", 6, "l2", 2, caller_role="finisher",
    )
    assert r_lin.status == HarnessStatus.OK.value
    assert r_quad.status == HarnessStatus.OK.value
    assert abs(float(r_lin.receipt_payload["mean_gain"])) < 0.01
    assert float(r_quad.receipt_payload["mean_gain"]) > 0.08
    assert r_quad.receipt_payload["evidence_class"] == EvidenceClass.MEASURED_SYNTHETIC_BENCHMARK.value

    # Digest mismatch rejected BEFORE executing candidate bytes!
    bad_digest = "0" * 64
    r_bad = harness.submit_experiment(
        "c_bad", "ctr_bytes", DomainVertical.ML_AI_SYSTEMS, "FULL_SET",
        base_h, f"# SHA256:{bad_digest}\n{cand_quad}", 3, "l3", 3, caller_role="finisher",
    )
    assert r_bad.status == HarnessStatus.SECURITY_VIOLATION.value

    # RemoteExecutionHarnessClient reads metrics strictly from the verified signed DSSE payload, ignoring unsigned outer tamper!
    run_res = harness._record_to_signed_run(r_quad)
    wire = HarnessHTTPServer._serialize_run(run_res)
    wire["mean_gain"] = 0.9999  # Tamper unsigned outer JSON field!
    wire["metric_series"] = [0.9999] * 6
    client = RemoteExecutionHarnessClient("http://127.0.0.1:9999", trusted_public_key_hex=harness.attestor.keypair.public_hex())
    verified = client._deserialize_and_verify(wire)
    assert abs(verified.mean_gain - float(r_quad.receipt_payload["mean_gain"])) < 1e-6
    assert verified.mean_gain < 0.5


def test_revision_p1_formalgen_pilot_and_auxiliary_lean_routing(tmp_path: Path):
    """Verify FormalGen semantic port screening, feasibility witness, auxiliary Lean routing, unresolved proofs, and model mismatch separation."""
    # 1. Semantic port mismatch (equal unit 'Pa' does NOT imply equivalent meaning!) -> UNSAT
    mech_pressure = MechanismRevision(
        mechanism_id="mech_hydro", revision=1, vertical=DomainVertical.PHYSICS_MATERIALS_CHEM,
        name="Hydrostatic Compression Law", source_work_id="cw_1", source_span_id="sp_1",
        input_ports=(TypedPort("p_in", "volumetric_strain", "volumetric strain", "1", "1", domain_min=0.0, domain_max=0.2),),
        output_ports=(TypedPort("p_out", "hydrostatic_pressure", "isotropic hydrostatic pressure", "M L^-1 T^-2", "Pa", domain_min=1e5, domain_max=1e8),),
        component_laws=(ComponentLaw("law_bulk", "P = K * eps_v", LawProvenance.STANDARD),),
        parameter_domains={"temperature_K": (250.0, 400.0)},
    )
    mech_shear = MechanismRevision(
        mechanism_id="mech_shear", revision=1, vertical=DomainVertical.PHYSICS_MATERIALS_CHEM,
        name="Plastic Shear Yield", source_work_id="cw_2", source_span_id="sp_2",
        input_ports=(TypedPort("s_in", "shear_stress", "deviatoric shear stress", "M L^-1 T^-2", "Pa", domain_min=1e4, domain_max=1e7),),
        output_ports=(TypedPort("s_out", "plastic_strain_rate", "strain rate", "T^-1", "s^-1"),),
        component_laws=(ComponentLaw("law_yield", "eps_dot = A * tau^n", LawProvenance.REPORTED),),
        parameter_domains={"temperature_K": (300.0, 500.0)},
    )
    comp_bad = compose_and_screen_mechanisms(mech_pressure, mech_shear, port_wiring=[("p_out", "s_in")])
    assert comp_bad.feasibility_status == FeasibilityStatus.UNSAT
    assert any("SEMANTIC_QUANTITY_MISMATCH" in r for r in comp_bad.incompatibility_reasons)

    # 2. Valid typed composition with explicit TypedAdapterMap -> SAT + interior feasibility witness
    adapter = TypedAdapterMap(
        adapter_id="ad_mohr_coulomb", src_quantity_id="hydrostatic_pressure", dst_quantity_id="shear_stress",
        src_unit="Pa", dst_unit="Pa", scale_factor=0.25, offset=0.0, justified_by_law="Mohr-Coulomb mu=0.25",
    )
    comp_ok = compose_and_screen_mechanisms(
        mech_pressure, mech_shear, port_wiring=[("p_out", "s_in")], adapters={("p_out", "s_in"): adapter}
    )
    assert comp_ok.feasibility_status == FeasibilityStatus.SAT
    assert 300.0 <= comp_ok.feasibility_witness["temperature_K"] <= 400.0

    # 3. Auxiliary Lean obligation from a Physics branch routes to approved lean-formal-checker profile & keeps proof separate from empirical disagreement
    async def _run_formal() -> None:
        cluster = GAIASwarmCluster(
            state_dir=tmp_path / "fg_state", enable_real_formal_executor=True, allow_fixture_promotion=True
        )
        cluster.dag.store_mechanism_revision(mech_pressure)
        cluster.dag.store_mechanism_revision(mech_shear)
        cluster.dag.store_composition_revision(comp_bad)
        cluster.dag.store_composition_revision(comp_ok)

        # Enroll approved formal checker capability profile
        tel_w = cluster.embedded_harness.telemetry_summary()
        cluster.gmc.enroll_capability_profile(
            CapabilityProfile(
                harness_id="embedded_worker_01", profile_id="lean-formal-checker", profile_version=1,
                vertical=DomainVertical.FORMAL_MATH_PROOFS, trust_tier="UNTRUSTED_WORKER",
                endpoint_url="inproc://worker", supported_stages=("SUBSET", "FULL_SET"),
                evidence_modes=("MEASURED_REAL",), approved=True,
                public_key_hex=tel_w["signer_public_key_hex"], signer_key_id=tel_w["signer_key_id"],
            )
        )
        cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, allow_fixture_baseline=True)
        phys_base = cluster.dag.list_claims(topic_id="TOPIC_PHYS_ELECTROLYTES")[0]
        grant = cluster.leases.acquire_finisher_lease(
            phys_base.claim_id, phys_base.contract_id, "fg_cluster", "chr_phys_parent",
            baseline_artifact_hash=phys_base.artifact_hash,
        )

        # Dispatch valid theorem obligation
        obl_ok = ProofObligation(
            obligation_id="obl_mohr_monotonic", parent_composition_digest=comp_ok.digest,
            property_name="monotonic_shear_bound",
            frozen_statement="theorem mohr_bound (P : Real) (h : P >= 0) : 0.25 * P >= 0 := by linarith",
            model_definition_digest=comp_ok.digest, assumptions_digest=sha256_hex("T in [300, 400]"),
        )
        cert_ok, route_info = await cluster.dispatch_auxiliary_formal_obligation(
            obl_ok, obl_ok.frozen_statement, "chr_phys_parent", phys_base.contract_id,
            phys_base.artifact_hash, grant.lease_id, grant.fencing_token,
        )
        assert route_info["profile_id"] == "lean-formal-checker"
        assert cert_ok.disposition == ProofDisposition.VERIFIED

        # Dispatch unresolved obligation (contains 'sorry') -> UNRESOLVED (not VERIFIED!)
        obl_unres = ProofObligation(
            obligation_id="obl_hard_open", parent_composition_digest=comp_ok.digest,
            property_name="open_nonlinear_stability",
            frozen_statement="theorem hard_open : True := by sorry",
            model_definition_digest=comp_ok.digest, assumptions_digest=sha256_hex("open"),
        )
        cert_unres, _ = await cluster.dispatch_auxiliary_formal_obligation(
            obl_unres, obl_unres.frozen_statement, "chr_phys_parent", phys_base.contract_id,
            phys_base.artifact_hash, grant.lease_id, grant.fencing_token,
        )
        assert cert_unres.disposition == ProofDisposition.UNRESOLVED

        # Valid formal proof paired with empirically FALSIFIED_PATH prediction stays distinct in DAG!
        link = PredictionEvaluationLink(
            link_id=new_id("plink"), certificate_id=cert_ok.certificate_id,
            empirical_claim_id=phys_base.claim_id,
            prediction_summary="Linearized Mohr-Coulomb over-predicts yield at 390K",
            protocol_id="proto_triaxial_v1", formal_disposition=ProofDisposition.VERIFIED,
            empirical_status=EpistemicStatus.FALSIFIED_PATH.value, model_mismatch_detected=True,
        )
        cluster.dag.store_prediction_link(link)
        links = cluster.dag.list_prediction_links()
        assert len(links) == 1 and links[0]["formal_disposition"] == "VERIFIED" and links[0]["model_mismatch_detected"] is True

    asyncio.run(_run_formal())


def test_revision_vertical_specific_harness_installer_and_strict_startup(tmp_path: Path):
    """Verify easy vertical-adapter-specific harness install script & --production-strict fail-closed startup."""
    # 1. Vertical-specific installer dry-run + chaos self-check for ML and Formal verticals
    for v_alias, expected_vert in (("ml", "ML_AI_SYSTEMS"), ("formal", "FORMAL_MATH_PROOFS"), ("bio", "COMP_BIO_WETLAB")):
        manifest_file = tmp_path / f"{v_alias}_manifest.json"
        p = subprocess.run(
            [
                "bash", str(ROOT / "scripts" / "install_harness.sh"),
                "--vertical", v_alias,
                "--trust-tier", "UNTRUSTED_WORKER",
                "--manifest-out", str(manifest_file),
                "--dry-run", "--check",
            ],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(p.stdout)
        assert out["pip_extras"] == v_alias
        assert out["chaos_canaries_passed"] is True
        assert out["capability_manifest"]["verticals"] == [expected_vert]
        assert manifest_file.exists()

    # 2. --production-strict fails closed when remote preflight / cluster URL / credentials are omitted
    p_strict = subprocess.run(
        [str(ROOT / "scripts" / "run_harness.sh"), "--production-strict", "--host", "0.0.0.0"],
        capture_output=True, text=True,
    )
    assert p_strict.returncode == 2
    assert "PRODUCTION_STRICT_ERROR" in p_strict.stderr


def test_elastic_three_class_isolation_preemption_and_non_poisoning(tmp_path: Path):
    """Verify Class A P4 preemption, Class B exclusive non-preemption, Class C sealed isolation, and NIG/e-LOND non-poisoning."""
    layer0 = Layer0Lakehouse(tmp_path / "l0")
    dag = EpistemicDAG(tmp_path / "dag.sqlite")
    leases = LeaseManager(dag)
    stat_gate = StatisticalGatingEngine(dag=dag)
    gmc = GlobalMetaController(
        dag=dag,
        layer0=layer0,
        leases=leases,
        fdr_alpha_lookup=stat_gate.elond.peek_current_alpha,
    )

    # Enroll Class A (Fungible Elastic GPUs), Class B (Dedicated Exclusive Wet-Lab), Class C (Air-Gapped Sealed Verifier)
    gmc.register_harness_node(
        harness_id="ml_gpu_a",
        endpoint_url="http://10.0.1.10:8765",
        verticals=["ML_AI_SYSTEMS"],
        trust_tier="UNTRUSTED_WORKER",
        evidence_modes={"ML_AI_SYSTEMS": "MEASURED_REAL"},
        elasticity_class=ElasticityClass.FUNGIBLE_ELASTIC,
        gpu_count=2,
        gpu_vram_mib=163840,
        max_concurrency=2,
    )
    gmc.register_harness_node(
        harness_id="bio_wetlab_b",
        endpoint_url="http://10.0.2.20:8765",
        verticals=["COMP_BIO_WETLAB"],
        trust_tier="UNTRUSTED_WORKER",
        evidence_modes={"COMP_BIO_WETLAB": "MEASURED_REAL"},
        elasticity_class=ElasticityClass.NON_FUNGIBLE_EXCLUSIVE,
        exclusive_device_lock=True,
        max_concurrency=1,
    )
    gmc.register_harness_node(
        harness_id="sealed_verif_c",
        endpoint_url="http://10.0.9.90:8765",
        verticals=["ML_AI_SYSTEMS"],
        trust_tier="SEALED_VERIFIER",
        evidence_modes={"ML_AI_SYSTEMS": "MEASURED_REAL"},
        gpu_count=1,
        gpu_vram_mib=81920,
        max_concurrency=1,
    )

    # 1. Fill Class A host with two P4 preemptible backfill Scouts (1 GPU each)
    p4_a = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            trust_tier="UNTRUSTED_WORKER",
            stage="SUBSET",
            priority=int(StagePriority.P4_BACKFILL_SCOUT),
            preemptible_job=True,
            required_gpus=1,
            required_vram_mib=40960,
            require_measured=True,
        ),
        attempt_id="att_p4_scout_1",
        reserve_capacity=True,
    )
    p4_b = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            trust_tier="UNTRUSTED_WORKER",
            stage="SUBSET",
            priority=int(StagePriority.P4_BACKFILL_SCOUT),
            preemptible_job=True,
            required_gpus=1,
            required_vram_mib=40960,
            require_measured=True,
        ),
        attempt_id="att_p4_scout_2",
        reserve_capacity=True,
    )
    assert p4_a.status == PlacementStatus.LEASED
    assert p4_b.status == PlacementStatus.LEASED
    assert dag.get_host_utilization("ml_gpu_a")["gpus_reserved"] == 2

    # Without allow_preemption, a P3 job waits for capacity
    p3_blocked = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            trust_tier="UNTRUSTED_WORKER",
            stage="SUBSET",
            priority=int(StagePriority.P3_NORMAL_SCOUT),
            allow_preemption=False,
            required_gpus=1,
            require_measured=True,
        ),
        reserve_capacity=True,
    )
    assert p3_blocked.status == PlacementStatus.WAITING_FOR_CAPACITY

    # With allow_preemption=True, a P2 Finisher atomically evicts 1 P4 victim and takes the GPU!
    p2_fin = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            trust_tier="UNTRUSTED_WORKER",
            stage="FULL_SET",
            priority=int(StagePriority.P2_FINISHER_OR_FLOOR),
            allow_preemption=True,
            required_gpus=1,
            required_vram_mib=40960,
            require_measured=True,
        ),
        attempt_id="att_p2_finisher_1",
        reserve_capacity=True,
    )
    assert p2_fin.status == PlacementStatus.LEASED
    assert p2_fin.harness_id == "ml_gpu_a"
    assert len(p2_fin.preempted_reservations) == 1
    assert p2_fin.preempted_attempt_ids == ("att_p4_scout_2",)  # Newest P4 victim evicted first
    assert dag.get_host_utilization("ml_gpu_a")["gpus_reserved"] == 2

    # 2. Class B NON_FUNGIBLE_EXCLUSIVE device lock: NEVER preempted even by P2 with allow_preemption=True!
    bio_first = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.COMP_BIO_WETLAB,
            trust_tier="UNTRUSTED_WORKER",
            stage="SUBSET",
            priority=int(StagePriority.P4_BACKFILL_SCOUT),
            preemptible_job=True,
            require_measured=True,
        ),
        attempt_id="att_bio_plate_1",
        reserve_capacity=True,
    )
    assert bio_first.status == PlacementStatus.LEASED
    assert bio_first.elasticity_class == ElasticityClass.NON_FUNGIBLE_EXCLUSIVE.value

    bio_second = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.COMP_BIO_WETLAB,
            trust_tier="UNTRUSTED_WORKER",
            stage="FULL_SET",
            priority=int(StagePriority.P2_FINISHER_OR_FLOOR),
            allow_preemption=True,
            require_measured=True,
        ),
        attempt_id="att_bio_plate_2",
        reserve_capacity=True,
    )
    assert bio_second.status == PlacementStatus.WAITING_FOR_EXTERNAL_DEVICE
    assert bio_second.preempted_reservations == ()

    # 3. Class C SEALED_ONLY isolation: untrusted Finisher cannot spill onto sealed verifier even when Class A is full
    p2_extra = gmc.place_stage_job(
        CapabilityRequirement(
            vertical=DomainVertical.ML_AI_SYSTEMS,
            trust_tier="UNTRUSTED_WORKER",
            stage="FULL_SET",
            priority=int(StagePriority.P2_FINISHER_OR_FLOOR),
            allow_preemption=False,
            required_gpus=1,
            require_measured=True,
        ),
        reserve_capacity=True,
    )
    assert p2_extra.status == PlacementStatus.WAITING_FOR_CAPACITY
    assert dag.get_host_utilization("sealed_verif_c")["active_slots"] == 0

    # 4. Preemption accounting & NIG / e-LOND non-poisoning guardrail
    dag.upsert_topic_cluster(TopicCluster(topic_id="T_ML_ELASTIC", vertical=DomainVertical.ML_AI_SYSTEMS))
    ml_co = gmc.spawn_orchestrator(DomainVertical.ML_AI_SYSTEMS, topics=["T_ML_ELASTIC"], initial_ncu_grant=100.0)
    bal_before = gmc.ledger.balance(ml_co.orchestrator_id)
    assert gmc.ledger.reserve_charter_credits(1, ml_co.orchestrator_id, "ch_p4_victim", DomainVertical.ML_AI_SYSTEMS, 20.0)
    post_mu_before = gmc.posteriors[ml_co.orchestrator_id].mu
    elond_k_before = stat_gate.elond.streams[DomainVertical.ML_AI_SYSTEMS].next_test_index_k

    cp = gmc.elastic_scheduler.record_preemption(
        control_epoch=1,
        attempt_id="att_p4_scout_2",
        charter_id="ch_p4_victim",
        orchestrator_id=ml_co.orchestrator_id,
        topic_id="T_ML_ELASTIC",
        vertical=DomainVertical.ML_AI_SYSTEMS,
        lease_id="lease_sc_victim",
        fencing_token=101,
        stage="SUBSET",
        completed_replicates=2,
        total_replicates=6,
        partial_metric_series=(0.041, 0.045),
        raw_ncu_spent=4.0,
        preempted_by_attempt_id="att_p2_finisher_1",
        apply_backfill_discount=True,
    )
    # 50% backfill discount => 2.0 NCU billed, 18.0 NCU refunded!
    assert abs(cp.partial_ncu_spent - 2.0) < 1e-6
    assert abs(cp.refunded_ncu - 18.0) < 1e-6
    assert abs(gmc.ledger.balance(ml_co.orchestrator_id) - (bal_before - 2.0)) < 1e-6

    # Requeued with exact SeedKDF resume offset (replicate_start_idx=2, remaining=4)
    q_next = gmc.elastic_scheduler.pop_next_stage_work()
    assert q_next is not None
    assert q_next.charter_id == "ch_p4_victim"
    assert q_next.replicate_start_idx == 2
    assert q_next.replicates_remaining == 4
    saved_cp = dag.get_branch_checkpoint("br_ch_p4_victim")
    assert saved_cp is not None and saved_cp.stage_state == "PREEMPTED_CHECKPOINTED"

    # Calling record_outcome with PREEMPTED_CHECKPOINTED leaves NIG rewards, falsified counts & e-LOND untouched!
    ml_co.record_outcome(1, "lease_sc_victim", "ch_p4_victim", "PREEMPTED_CHECKPOINTED", ncu_spent=0.0)
    assert ml_co.total_falsified_paths == 0
    assert ml_co.total_stalled == 0
    assert ml_co.epoch_fail_ig_rewards == 0.0
    assert gmc.posteriors[ml_co.orchestrator_id].mu == post_mu_before
    assert stat_gate.elond.streams[DomainVertical.ML_AI_SYSTEMS].next_test_index_k == elond_k_before


def test_elastic_pid_gpu_shifting_class_b_parking_and_shi_malik_rebind(tmp_path: Path):
    """Verify DSec PID->GPU role shifting, Class B async parking PID immunity, and Shi-Malik zero-downtime queue rebinding."""
    layer0 = Layer0Lakehouse(tmp_path / "l0")
    dag = EpistemicDAG(tmp_path / "dag.sqlite")
    leases = LeaseManager(dag)
    gmc = GlobalMetaController(dag=dag, layer0=layer0, leases=leases)

    # Enroll 8 Class A GPUs (2x 4-GPU hosts), 1 Class B lab host, 1 Class C sealed GPU host
    for idx in (1, 2):
        gmc.register_harness_node(
            harness_id=f"gpu_node_{idx}",
            endpoint_url=f"http://10.1.0.{idx}:8765",
            verticals=["ML_AI_SYSTEMS", "PHYSICS_MATERIALS_CHEM"],
            trust_tier="UNTRUSTED_WORKER",
            evidence_modes={"ML_AI_SYSTEMS": "MEASURED_REAL", "PHYSICS_MATERIALS_CHEM": "MEASURED_REAL"},
            elasticity_class=ElasticityClass.FUNGIBLE_ELASTIC,
            gpu_count=4,
            gpu_vram_mib=327680,
            max_concurrency=4,
        )
    gmc.register_harness_node(
        harness_id="franka_lab_01",
        endpoint_url="http://10.2.0.1:8765",
        verticals=["COMP_BIO_WETLAB"],
        trust_tier="UNTRUSTED_WORKER",
        evidence_modes={"COMP_BIO_WETLAB": "MEASURED_REAL"},
        elasticity_class=ElasticityClass.NON_FUNGIBLE_EXCLUSIVE,
        exclusive_device_lock=True,
        max_concurrency=1,
    )
    gmc.register_harness_node(
        harness_id="sealed_verif_01",
        endpoint_url="http://10.9.0.1:8765",
        verticals=["ML_AI_SYSTEMS"],
        trust_tier="SEALED_VERIFIER",
        evidence_modes={"ML_AI_SYSTEMS": "MEASURED_REAL"},
        gpu_count=2,
        gpu_vram_mib=163840,
        max_concurrency=2,
    )

    ml_topics = ["T_ML_A", "T_ML_B", "T_ML_C", "T_ML_D"]
    for t in ml_topics:
        dag.upsert_topic_cluster(TopicCluster(topic_id=t, vertical=DomainVertical.ML_AI_SYSTEMS))
    dag.upsert_topic_cluster(TopicCluster(topic_id="T_BIO_ASSAY", vertical=DomainVertical.COMP_BIO_WETLAB))

    ml_co = gmc.spawn_orchestrator(DomainVertical.ML_AI_SYSTEMS, topics=ml_topics, initial_ncu_grant=200.0)
    bio_co = gmc.spawn_orchestrator(DomainVertical.COMP_BIO_WETLAB, topics=["T_BIO_ASSAY"], initial_ncu_grant=100.0)

    # 1. Park 3 Class B wet-lab branches into a physical batch (capacity=3) -> consumes 0 Class A GPUs & does NOT depress PID!
    for i in range(3):
        batch = gmc.elastic_scheduler.park_for_external_device(
            branch_id=f"br_bio_{i}",
            charter_id=f"ch_bio_{i}",
            orchestrator_id=bio_co.orchestrator_id,
            topic_id="T_BIO_ASSAY",
            vertical=DomainVertical.COMP_BIO_WETLAB,
            profile_id="compbio-offline-qc",
            lease_id=f"lease_bio_{i}",
            fencing_token=200 + i,
            candidate_artifact_hash=sha256_hex(f"bio_cand_{i}"),
            protocol_payload=f"assay_plate_well_{i}",
            batch_capacity=3,
        )
        bio_co.mark_branch_waiting_external_device(f"br_bio_{i}")

    assert len(batch.items) == 3
    bio_hb = bio_co.build_heartbeat()
    assert bio_hb["parked_external_device_branches"] == 3
    assert bio_hb["finisher_queue_ncu_hours"] == 0.0  # Physical wait excluded from Class A PID!
    assert bio_co.pid.f_scout >= 0.30  # PID did NOT wind down from wet-lab wait!
    dispatched_batches = gmc.elastic_scheduler.dispatch_ready_external_batches(DomainVertical.COMP_BIO_WETLAB)
    assert len(dispatched_batches) == 1 and dispatched_batches[0].state == "DISPATCHED"
    gmc.elastic_scheduler.complete_external_batch(dispatched_batches[0].batch_id)
    assert gmc.elastic_scheduler.parked_external_count(bio_co.orchestrator_id) == 0

    # 2. DSec PID-coupled GPU role shifting on Class A hosts (Class B and Class C stay completely isolated)
    # Drive ML PID to high f_scout (empty Finisher queue -> shift more Class A GPUs to LLM inference)
    for _ in range(15):
        ml_co.pid.step(queue_hours=0.0, dt_s=60.0)
    plan_idle_fin = gmc.compute_dsec_gpu_shift_plan()
    assert plan_idle_fin.total_class_a_gpus == 8
    assert plan_idle_fin.total_class_b_devices == 1
    assert plan_idle_fin.total_class_c_sealed_gpus == 2
    assert plan_idle_fin.target_llm_inference_gpus >= 3

    # Now drive ML PID to low f_scout (heavy Finisher queue -> shift Class A GPUs to experiment workers!)
    for _ in range(25):
        ml_co.pid.step(queue_hours=8.0, dt_s=60.0)
    plan_busy_fin = gmc.compute_dsec_gpu_shift_plan()
    assert plan_busy_fin.aggregate_pid_f_scout < plan_idle_fin.aggregate_pid_f_scout
    assert plan_busy_fin.target_experiment_worker_gpus > plan_idle_fin.target_experiment_worker_gpus
    assert plan_busy_fin.target_llm_inference_gpus >= 1  # Non-zero inference floor preserved

    # 3. Shi-Malik zero-downtime spectral split + elastic queue ownership rebinding
    for i, tid in enumerate(ml_topics):
        gmc.elastic_scheduler.enqueue_stage_work(
            charter_id=f"ch_q_{i}",
            topic_id=tid,
            vertical=DomainVertical.ML_AI_SYSTEMS,
            stage="SUBSET",
            orchestrator_id=ml_co.orchestrator_id,
            ownership_epoch=ml_co.ownership_epoch,
            lease_id=f"lease_q_{i}",
            fencing_token=300 + i,
            priority=int(StagePriority.P3_NORMAL_SCOUT),
        )
    split_info = gmc.execute_zero_downtime_split(ml_co.orchestrator_id)
    assert split_info is not None
    new_oid = split_info["new_orchestrator"]
    transferred = set(split_info["transferred_topics"])
    assert len(transferred) >= 1
    assert split_info["rebound_queued_jobs"] == len(transferred)
    queued_after = gmc.elastic_scheduler.peek_queue()
    assert len(queued_after) == 4  # Zero dropped queued items!
    for item in queued_after:
        if item.topic_id in transferred:
            assert item.orchestrator_id == new_oid
            assert item.ownership_epoch == gmc.orchestrators[new_oid].ownership_epoch
        else:
            assert item.orchestrator_id == ml_co.orchestrator_id


def test_elastic_live_multi_worker_seedkdf_fanout_and_full_verified_commit(tmp_path: Path):
    """End-to-end live multi-worker SeedKDF replicate fan-out across 2 remote Class A workers + 1 remote Class C Sealed Verifier."""
    async def _run() -> None:
        cluster = GAIASwarmCluster(
            state_dir=tmp_path / "elastic_fanout_state",
            allow_fixture_promotion=False,
            enable_real_ml_executor=True,
            auth_token="elastic_cluster_secret",
        )
        mc_server = MetaControllerHTTPServer(
            cluster, host="127.0.0.1", port=18870, auth_token="elastic_cluster_secret"
        )
        mc_url = await mc_server.start()

        # Two distinct Class A FUNGIBLE_ELASTIC remote workers (distinct ports & distinct Ed25519 keys)
        worker_a = CrossVerticalExecutionHarness(
            preflight_provider=RemoteClusterPreFlightClient(mc_url, auth_token="elastic_cluster_secret"),
            enforce_leases=True,
            executor_id="remote_elastic_worker_a",
            trust_tier=TrustTier.UNTRUSTED_WORKER,
            enable_real_ml_executor=True,
            gpu_count=2,
            gpu_vram_mib=163840,
        )
        worker_b = CrossVerticalExecutionHarness(
            preflight_provider=RemoteClusterPreFlightClient(mc_url, auth_token="elastic_cluster_secret"),
            enforce_leases=True,
            executor_id="remote_elastic_worker_b",
            trust_tier=TrustTier.UNTRUSTED_WORKER,
            enable_real_ml_executor=True,
            gpu_count=2,
            gpu_vram_mib=163840,
        )
        # One distinct Class C SEALED_VERIFIER remote node
        verifier_c = CrossVerticalExecutionHarness(
            preflight_provider=RemoteClusterPreFlightClient(mc_url, auth_token="elastic_cluster_secret"),
            enforce_leases=True,
            executor_id="remote_sealed_verifier_c",
            trust_tier=TrustTier.SEALED_VERIFIER,
            enable_real_ml_executor=True,
            gpu_count=1,
            gpu_vram_mib=81920,
        )
        assert worker_a.attestor.keypair.public_bytes() != worker_b.attestor.keypair.public_bytes()
        assert worker_a.attestor.keypair.public_bytes() != verifier_c.attestor.keypair.public_bytes()

        srv_a = HarnessHTTPServer(worker_a, host="127.0.0.1", port=18861, auth_tokens={"elastic_cluster_secret": "worker"})
        srv_b = HarnessHTTPServer(worker_b, host="127.0.0.1", port=18862, auth_tokens={"elastic_cluster_secret": "worker"})
        srv_c = HarnessHTTPServer(verifier_c, host="127.0.0.1", port=18863, auth_tokens={"elastic_cluster_secret": "verifier"})
        url_a = await srv_a.start()
        url_b = await srv_b.start()
        url_c = await srv_c.start()

        try:
            import aiohttp

            hdrs = {"Authorization": "Bearer elastic_cluster_secret"}
            async with aiohttp.ClientSession() as session:
                for h_obj, ep in ((worker_a, url_a), (worker_b, url_b), (verifier_c, url_c)):
                    tel = h_obj.telemetry_summary()
                    async with session.post(
                        f"{mc_url}/v1/harnesses/register",
                        headers=hdrs,
                        json={
                            "harness_id": tel["executor_id"],
                            "endpoint_url": ep,
                            "verticals": ["ML_AI_SYSTEMS"],
                            "trust_tier": tel["trust_tier"],
                            "public_key_hex": tel["signer_public_key_hex"],
                            "signer_key_id": tel["signer_key_id"],
                            "evidence_modes": tel["adapters"],
                            "elasticity_class": tel["elasticity_class"],
                            "gpu_count": tel["gpu_count"],
                            "gpu_vram_mib": tel["gpu_vram_mib"],
                        },
                    ) as resp:
                        assert resp.status == 200

                # Test availability heartbeat & /v1/elastic/status endpoint
                async with session.post(
                    f"{mc_url}/v1/harnesses/heartbeat",
                    headers=hdrs,
                    json={"harness_id": "remote_elastic_worker_a", "ready": True, "free_gpus": 2},
                ) as resp:
                    assert resp.status == 200
                    assert (await resp.json())["ok"] is True

                async with session.get(f"{mc_url}/v1/elastic/status") as resp:
                    assert resp.status == 200
                    el_status = await resp.json()
                    assert el_status["dsec_gpu_shift_plan"]["total_class_a_gpus"] == 4
                    assert el_status["dsec_gpu_shift_plan"]["total_class_c_sealed_gpus"] == 1

                # Verify /v1/cancel enforces auth (403 unauthenticated, 200 authenticated)
                async with session.post(f"{url_a}/v1/cancel", json={"execution_id": "run_dummy"}) as resp:
                    assert resp.status == 403
                async with session.post(
                    f"{url_a}/v1/cancel", headers=hdrs, json={"execution_id": "run_dummy", "caller_role": "orchestrator"}
                ) as resp:
                    assert resp.status == 200
                    assert (await resp.json())["cancelled"] is True

            # Ingest corpus with real measured baseline reproduction
            ingest = cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1, auto_reproduce=True)
            assert ingest["ingested_count"] == 6

            cluster.gmc.run_control_epoch()
            ml_co = next(co for co in cluster.gmc.orchestrators.values() if co.vertical == DomainVertical.ML_AI_SYSTEMS)
            branch_res = await cluster.run_single_agent_pipeline(
                ml_co,
                custom_direction="Apply quadratic ridge interaction features with elastic multi-worker fanout",
                topic_override="TOPIC_ML_ATTENTION",
            )
            assert branch_res["verdict"] == "VERIFIED_CLAIM"
            assert branch_res["evidence_mode"] == EvidenceMode.MEASURED_REAL.value
            assert branch_res["committed_claim_id"] is not None

            # Confirm BOTH distinct Class A workers executed disjoint SeedKDF replicate chunks in parallel!
            assert cluster.gmc.elastic_scheduler.snapshot()["total_fanout_dispatches"] >= 1
            a_full = [r for r in worker_a._executions.values() if r.stage in ("FULL_SET", "ABLATION")]
            b_full = [r for r in worker_b._executions.values() if r.stage in ("FULL_SET", "ABLATION")]
            assert len(a_full) >= 1 and len(b_full) >= 1
            # Confirm Class C Sealed Verifier executed VERIFIER_SEALED cleanly with zero untrusted jobs!
            assert all(r.stage in ("VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD") for r in verifier_c._executions.values())
            assert len(verifier_c._executions) >= 1

            # Verify cryptographic integrity & tamper rejection on fan-out merged runs!
            assert len(cluster.harness_client._fanout_merged_runs) >= 1
            m_run_id, (m_run, _chunks, m_sig) = next(iter(cluster.harness_client._fanout_merged_runs.items()))
            assert cluster.harness_client.verify_signature(m_run_id, "mean_gain", f"{m_run.mean_gain:.4f}", m_sig) is True
            assert cluster.harness_client.verify_signature(m_run_id, "mean_gain", "9.9999", m_sig) is False
            assert cluster.harness_client.verify_signature(m_run_id, "mean_gain", f"{m_run.mean_gain:.4f}", "forged_sig") is False
        finally:
            await srv_c.stop()
            await srv_b.stop()
            await srv_a.stop()
            await mc_server.stop()

    asyncio.run(_run())
