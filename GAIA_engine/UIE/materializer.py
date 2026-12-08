from __future__ import annotations

from typing import Any, Callable

from GAIA_engine.models import (
    ArtifactKind,
    ArtifactRecord,
    CanonicalWork,
    ClaimRecord,
    DomainVertical,
    Ed25519KeyPair,
    EpistemicStatus,
    EvaluationContract,
    EvidenceMode,
    TopicCluster,
    deterministic_embed,
    new_id,
    sha256_hex,
)
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG


DEFAULT_ROPE_BY_VERTICAL = {
    DomainVertical.ML_AI_SYSTEMS: 0.015,
    DomainVertical.PHYSICS_MATERIALS_CHEM: 0.02,
    DomainVertical.COMP_BIO_WETLAB: 0.05,
    DomainVertical.ALGORITHMS_DISTRIBUTED_SYS: 0.03,
    DomainVertical.FORMAL_MATH_PROOFS: 0.5,
    DomainVertical.OTHER_EMPIRICAL: 0.02,
}


class LazyFrontierMaterializer:
    """Lazy Materialization Operator Phi_mat: G_0 x Q -> G_1 (Subsystem 1 Section 2.4).

    4-stage pipeline:
      1. Frontier Selection from Layer 0 CSR + vector index
      2. Structured Extraction of baseline Claim, Assumptions, and draft EvaluationContract
      3. Artifact Pinning & Oracle Scrubbing (zero ancestry overlap with oracle)
      4. Epistemic Staging as EXTERNAL_UNREPRODUCED + optional Baseline Reproduction Job
    """

    def __init__(
        self,
        layer0: Layer0Lakehouse,
        dag: EpistemicDAG,
        verifier_key: Ed25519KeyPair | None = None,
    ):
        self.layer0 = layer0
        self.dag = dag
        self.verifier_key = verifier_key or Ed25519KeyPair.from_seed("materializer_repro_v1", "gaia-repro-seed")
        self.dag.register_verifier_public_key(self.verifier_key.key_id, self.verifier_key.public_bytes())

    def materialize_frontier(
        self,
        topic_id: str,
        top_n: int = 3,
        reproduce_fn: Callable[[ClaimRecord, EvaluationContract], tuple[bool, dict[str, Any]]] | None = None,
        auto_reproduce: bool = False,
        allow_fixture_baseline: bool = False,
    ) -> list[ClaimRecord]:
        """Lift top-N unmaterialized Layer 0 works in topic_id into Layer 1 baseline claims.

        Audit guarantee: metadata-only records NEVER become canonical VERIFIED_CLAIM.
        Without a measured reproduce_fn, claims remain EXTERNAL_UNREPRODUCED (or FIXTURE_VERIFIED
        only when allow_fixture_baseline=True is explicitly requested for fixture/simulation tests).
        """
        candidates = self.layer0.rank_frontier_works(topic_id=topic_id, top_n=top_n * 2)
        existing_work_ids = {
            c.source_layer0_work_id
            for c in self.dag.list_claims(topic_id=topic_id)
            if c.source_layer0_work_id
        }

        materialized: list[ClaimRecord] = []
        for work in candidates:
            if len(materialized) >= top_n:
                break
            if work.canonical_work_id in existing_work_ids:
                continue
            claim, contract = self._materialize_single_work(work)
            if auto_reproduce:
                if reproduce_fn is not None:
                    ok, stats = reproduce_fn(claim, contract)
                    ev_mode = EvidenceMode.MEASURED_REAL
                elif allow_fixture_baseline:
                    ok = work.repo_snapshot is not None or work.vertical == DomainVertical.FORMAL_MATH_PROOFS
                    stats = {
                        "baseline_mean": float(next(iter(work.reported_metrics.values()), 0.70)),
                        "repro_stage": "FIXTURE_BASELINE_STAGED",
                        "replicates": 0,
                        "reproduced": ok,
                    }
                    ev_mode = EvidenceMode.SIMULATION_FIXTURE
                else:
                    # Stay EXTERNAL_UNREPRODUCED until a real measured harness reproduction runs!
                    materialized.append(claim)
                    continue
                sig = self.verifier_key.sign_hex(f"repro:{claim.claim_id}:{ok}:{ev_mode.value}".encode("utf-8"))
                self.dag.promote_external_baseline(
                    claim_id=claim.claim_id,
                    reproduced=ok,
                    verifier_key_id=self.verifier_key.key_id,
                    verifier_signature=sig,
                    repro_stats=stats,
                    evidence_mode=ev_mode,
                )
                refreshed = self.dag.get_claim(claim.claim_id)
                if refreshed is not None:
                    claim = refreshed
            materialized.append(claim)
        return materialized

    def _materialize_single_work(self, work: CanonicalWork) -> tuple[ClaimRecord, EvaluationContract]:
        # Ensure TopicCluster exists in Layer 1
        self.dag.upsert_topic_cluster(
            TopicCluster(
                topic_id=work.openalex_topic_id,
                vertical=work.vertical,
                updated_epoch=self.dag.current_epoch(),
            )
        )

        # Stage 2: Extract Assumptions
        assumption_hashes: list[str] = []
        raw_assumptions = work.assumptions or [
            {"scope": work.vertical.value, "regime": "standard_benchmark_precision", "work": work.canonical_work_id}
        ]
        for pred in raw_assumptions:
            asm = self.dag.register_assumption(pred, work.vertical)
            assumption_hashes.append(asm.canonical_hash)

        # Stage 3: Pin Candidate Repo Artifact + Distinct Sealed Oracle Artifact (Invariant I2 Scrubbing)
        if work.repo_snapshot is not None:
            art_hash = work.repo_snapshot.merkle_digest
            lock_hash = work.repo_snapshot.lockfile_hash
            storage_uri = work.repo_snapshot.tarball_cas_uri
            ast_manifest = work.repo_snapshot.symbol_manifest
            repo_sha = work.repo_snapshot.commit_sha
        else:
            art_hash = sha256_hex(f"artifact:{work.canonical_work_id}:{work.content_digest}")
            lock_hash = sha256_hex(f"lock:{work.canonical_work_id}")
            storage_uri = f"cas://works/{work.canonical_work_id}.json"
            ast_manifest = {"symbols": [f"{work.canonical_work_id}::theorem_main"], "interfaces": []}
            repo_sha = None

        art_kind = (
            ArtifactKind.PROOF_OBJECT
            if work.vertical == DomainVertical.FORMAL_MATH_PROOFS
            else ArtifactKind.CODE_REPO
        )
        self.dag.register_artifact_with_ancestry(
            ArtifactRecord(
                artifact_hash=art_hash,
                kind=art_kind,
                is_foundational_runtime=False,
                storage_uri=storage_uri,
                lockfile_hash=lock_hash,
                ast_footprint_manifest=ast_manifest,
                source_layer0_repo_sha=repo_sha,
            )
        )

        # Oracle artifact is cryptographically disjoint from candidate repo artifact
        oracle_root_hash = sha256_hex(f"sealed_oracle:{work.openalex_topic_id}:{work.canonical_work_id}")
        contract_id = f"ctr_{sha256_hex(f'{work.openalex_topic_id}|{work.canonical_work_id}')[:16]}"
        primary_metric_name = next(iter(work.reported_metrics.keys()), "primary_score")
        baseline_val = float(work.reported_metrics.get(primary_metric_name, 0.70))

        contract = EvaluationContract(
            contract_id=contract_id,
            vertical=work.vertical,
            harness_image_digest=f"sha256:harness-{work.vertical.value.lower()}-pinned-v1",
            subset_oracle_uri=f"oracle://subset/{work.openalex_topic_id}/{contract_id}",
            sealed_oracle_shard_ref=f"kms://sealed-vault/{work.vertical.value.lower()}/{contract_id}",
            oracle_root_artifact_hashes=(oracle_root_hash,),
            primary_metric_spec={
                "name": primary_metric_name,
                "direction": "maximize",
                "bounded": work.vertical in (DomainVertical.ML_AI_SYSTEMS, DomainVertical.FORMAL_MATH_PROOFS),
                "min": 0.0,
                "max": 1.0 if work.vertical == DomainVertical.ML_AI_SYSTEMS else 10.0,
                "baseline_reference": baseline_val,
            },
            rope_delta_min=DEFAULT_ROPE_BY_VERTICAL.get(work.vertical, 0.02),
            pareto_constraints={"max_wall_sec": 3600.0, "max_peak_mem_gb": 80.0, "max_cost_usd": 50.0},
            invariants_spec={"vertical": work.vertical.value, "zero_leakage": True},
            holdout_query_budget=250,
        )
        self.dag.register_evaluation_contract(contract)

        # Verify Invariant I2 immediately
        assert self.dag.assert_oracle_independence(art_hash, contract_id), "Oracle scrubbing failed"

        # Stage 4: Stage as EXTERNAL_UNREPRODUCED
        claim = ClaimRecord(
            claim_id=new_id("clm"),
            topic_id=work.openalex_topic_id,
            vertical=work.vertical,
            status=EpistemicStatus.EXTERNAL_UNREPRODUCED,
            contract_id=contract_id,
            target_baseline_id=None,
            source_layer0_work_id=work.canonical_work_id,
            source_span_ids=tuple(sp.span_id for sp in work.spans[:8]),
            artifact_hash=art_hash,
            mechanism_canonical_key=sha256_hex(f"baseline|{work.canonical_work_id}|{contract_id}"),
            bottleneck_vec=work.bib_vec,
            mechanism_vec=work.code_mech_vec or deterministic_embed(work.title),
            mechanism_spec={
                "title": work.title,
                "summary": work.abstract[:280],
                "causal_hypothesis": f"External baseline from {work.title}",
                "reported_metrics": work.reported_metrics,
                "ast_symbols": ast_manifest.get("symbols", []),
            },
            ast_footprint_ops={
                "symbols": list(ast_manifest.get("symbols", [])),
                "interfaces": list(ast_manifest.get("interfaces", [])),
                "params": [],
            },
            assumption_hashes=tuple(assumption_hashes),
            statistics={"baseline_mean": baseline_val, "reported_metrics": work.reported_metrics},
            dag_epoch_read=self.dag.current_epoch(),
            dag_epoch_commit=0,
        )
        self.dag.insert_claim_direct(claim)
        return claim, contract
