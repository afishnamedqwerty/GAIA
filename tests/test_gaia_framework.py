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
from GAIA_engine.models import (
    AcyclicityViolationError,
    ArtifactKind,
    ArtifactRecord,
    ClaimRecord,
    DomainVertical,
    Ed25519KeyPair,
    EdgeKind,
    EpistemicStatus,
    EvaluationContract,
    OracleCycleViolationError,
    OracleExhaustedError,
    SourceOrigin,
    StaleFencingTokenError,
    TopicCluster,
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
from CV_execution_harness.gateway import (
    CrossVerticalExecutionHarness,
    HarnessHTTPServer,
    RemoteExecutionHarnessClient,
    run_epistemic_chaos_canary_suite,
)
from CV_execution_harness.security_and_crypto import SeedKDF
from CV_statistical_gating.decision_engine import StatisticalGatingEngine
from CV_statistical_gating.elond_and_holdout import HoldoutVault, PartitionedELondController, ShardState
from CV_statistical_gating.eprocesses import EProcessFamily, RunningEProcess
from CV_statistical_gating.vertical_adapters import (
    CrossVerticalAdapterRegistry,
    VerticalObservationBundle,
    compute_plate_z_prime,
    transform_physics_control_variates,
)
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

    # Invariant I2: clean candidate passes even though sharing foundational runtime; tainted fails!
    assert dag.assert_oracle_independence(clean_cand_h, "ctr_1") is True
    assert dag.assert_oracle_independence(tainted_h, "ctr_1") is False

    # Insert baseline claim
    base_claim = ClaimRecord(
        claim_id="clm_base", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", artifact_hash=clean_base_h,
        mechanism_canonical_key=sha256_hex("k_base"), bottleneck_vec=deterministic_embed("attn"),
        mechanism_vec=deterministic_embed("base"), mechanism_spec={"summary": "base"},
        ast_footprint_ops={"symbols": ["attn.py::base"]}, assumption_hashes=(asm1.canonical_hash,),
        statistics={"baseline_mean": 0.70}, dag_epoch_read=0, dag_epoch_commit=0,
        verifier_key_id=vkey.key_id, verifier_signature="ab" * 32,
    )
    ep_base = dag.insert_claim_direct(base_claim)

    # Invariant I4: Fencing token preemption rejects stale commit
    g1 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_x", "chr_1")
    leases.revoke_lease(g1.lease_id)
    g2 = leases.acquire_finisher_lease("clm_base", "ctr_1", "cluster_x", "chr_2")
    assert g2.fencing_token > g1.fencing_token

    cand1 = ClaimRecord(
        claim_id="clm_c1", topic_id="T1", vertical=DomainVertical.ML_AI_SYSTEMS,
        status=EpistemicStatus.VERIFIED_CLAIM, contract_id="ctr_1", target_baseline_id="clm_base",
        artifact_hash=clean_cand_h, mechanism_canonical_key=sha256_hex("k_c1"),
        bottleneck_vec=deterministic_embed("attn"), mechanism_vec=deterministic_embed("c1"),
        mechanism_spec={"summary": "c1"}, ast_footprint_ops={"symbols": ["attn.py::head"]},
        assumption_hashes=(asm1.canonical_hash,), statistics={"mean_delta": 0.05},
        dag_epoch_read=ep_base, dag_epoch_commit=0,
    )
    payload = b"attest:clm_c1"
    sig = vkey.sign_hex(payload)

    with pytest.raises(StaleFencingTokenError):
        dag.commit_verified_bundle(cand1, g1.lease_key, g1.fencing_token, payload, sig, vkey.key_id)

    # Valid commit succeeds (Case A)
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
    cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1)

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
    base = cluster.dag.list_claims(topic_id="TOPIC_ML_ATTENTION", status=EpistemicStatus.VERIFIED_CLAIM)[0]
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
# End-to-End Cluster & 3 Main Scripts Integration Tests
# =============================================================================

def test_end_to_end_autonomous_swarm_and_remote_harness(tmp_path: Path):
    async def _run() -> None:
        # Spin up standalone Execution Harness HTTP server & Swarm Meta-Controller HTTP server
        remote_harness = CrossVerticalExecutionHarness(enforce_leases=False)
        h_server = HarnessHTTPServer(remote_harness, host="127.0.0.1", port=18765)
        h_url = await h_server.start()

        cluster = GAIASwarmCluster(state_dir=tmp_path / "cluster_state", remote_harness_url=h_url)
        mc_server = MetaControllerHTTPServer(cluster, host="127.0.0.1", port=18770)
        mc_url = await mc_server.start()

        try:
            ingest = cluster.ingest_from_blob(ROOT / "storage_blob", materialize_top_n=1)
            assert ingest["ingested_count"] == 6
            assert len(ingest["materialized_baseline_claims"]) == 6

            # Steer via Meta-Controller HTTP API & spin up an extra parallel orchestrator
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{mc_url}/v1/directives",
                    json={"target_node_id": "TOPIC_ML_ATTENTION", "boost_weight": 4.0},
                ) as resp:
                    assert resp.status == 200
                async with session.post(
                    f"{mc_url}/v1/harnesses/register",
                    json={"harness_id": "remote_node_1", "endpoint_url": h_url},
                ) as resp:
                    assert resp.status == 200

            # Run full autonomous swarm cycle (Scout 4A -> Finisher 4B -> Zero-Context Verifier 4C -> Layer 1 & Layer 0)
            cycle = await cluster.run_swarm_cycle(
                custom_direction="Maximize algorithmic efficiency across verticals",
                max_parallel_per_orchestrator=1,
            )
            assert cycle["branches_executed"] >= 5
            assert cycle["verified_claims"] >= 3

            # Verify PDF manuscript & autonomous work were projected into CAS + Layer 0
            l0_swarm = [w for w in cluster.layer0.list_works() if w.source_origin == SourceOrigin.AUTONOMOUS_SWARM]
            assert len(l0_swarm) == cycle["verified_claims"]
        finally:
            await mc_server.stop()
            await h_server.stop()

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

    # 1. Script 1: Universal Ingestion Engine Bash Script
    p1 = subprocess.run(
        [str(ROOT / "scripts" / "ingest_corpus.sh"), "--state-dir", str(state_dir), "--blob-path", str(ROOT / "storage_blob")],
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
            "--steer", "TOPIC_ML_ATTENTION:4.0",
            "--direction", "Prioritize sparse attention & formal proofs",
        ],
        capture_output=True, text=True, check=True,
    )
    out2 = json.loads(p2.stdout)
    assert out2["cycles_executed"] == 1
    assert out2["latest_cycle"]["verified_claims"] >= 3
