from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from GAIA_engine.formalgen import ProofCertificate, ProofDisposition, ProofObligation
from GAIA_engine.models import (
    BranchCheckpoint,
    CapabilityMismatchError,
    CapabilityRequirement,
    DomainVertical,
    Ed25519KeyPair,
    ElasticityClass,
    EpistemicStatus,
    EvidenceClass,
    EvidenceMode,
    PlacementStatus,
    StagePriority,
    TopicCluster,
    new_id,
    sha256_hex,
)
from GAIA_engine.UIE.connectors import StorageBlobConnector
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.UIE.materializer import LazyFrontierMaterializer
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.category_orchestrators.orchestrator import CategoryOrchestrator
from control_plane.elastic_scaling_rule.elastic_scheduler import (
    merge_fanout_chunk_results,
    partition_replicates,
)
from control_plane.meta_controller.meta_controller import GlobalMetaController
from CV_execution_harness.contracts import HarnessRunResult, TrustTier
from CV_execution_harness.gateway import (
    CrossVerticalExecutionHarness,
    RemoteExecutionHarnessClient,
)
from CV_statistical_gating.decision_engine import StatisticalGatingEngine
from scientist_two.adapters import (
    InMemorySwarmEventBus,
    Subsys1DAGCommitAdapter,
    Subsys1LeaseAdapter,
    Subsys2AntiDedupAdapter,
    Subsys3StatGateAdapter,
)
from scientist_two.llm_router import AutonomousResearchLLMRouter, OpenAICompatibleLLMRouter
from scientist_two.runtime import FinisherPodRuntime, ScoutPodRuntime, ZeroContextVerifierService
from scientist_two.types_and_guards import CharterPacket, EpistemicVerdict, FalsifiedPrior, LLMRouter


class FleetRoutingHarnessClient:
    """Capability-indexed multi-machine harness router enforcing UNTRUSTED_WORKER vs SEALED_VERIFIER isolation.

    Replaces global single-primary overwrite with per-job (vertical, trust_tier) routing and
    local Ed25519 signature verification pinned to each enrolled worker's public key.
    """

    def __init__(
        self,
        gmc: GlobalMetaController,
        fallback_worker: CrossVerticalExecutionHarness,
        fallback_verifier: CrossVerticalExecutionHarness,
        bearer_token: str = "",
        production_strict: bool = False,
    ):
        self.gmc = gmc
        self.fallback_worker = fallback_worker
        self.fallback_verifier = fallback_verifier
        self.bearer_token = bearer_token
        self.production_strict = production_strict
        self._remote_clients: dict[str, RemoteExecutionHarnessClient] = {}
        self._run_to_client: dict[str, Any] = {}
        # Fan-out merged runs map merged_run_id -> (merged_run, list[(chunk_client, chunk_run)], aggregate_sig)
        self._fanout_merged_runs: dict[str, tuple[HarnessRunResult, list[tuple[Any, HarnessRunResult]], str]] = {}

    def _get_or_create_remote(self, node: dict[str, Any]) -> RemoteExecutionHarnessClient:
        hid = node["harness_id"]
        ep = node["endpoint_url"]
        pub_hex = node.get("public_key_hex") or None
        existing = self._remote_clients.get(hid)
        if existing is None or existing.base_url != ep.rstrip("/"):
            existing = RemoteExecutionHarnessClient(
                base_url=ep,
                trusted_public_key_hex=pub_hex,
                bearer_token=self.bearer_token,
            )
            self._remote_clients[hid] = existing
        elif pub_hex and existing.trusted_public_key_bytes is None:
            existing.trusted_public_key_bytes = bytes.fromhex(pub_hex)
        return existing

    def _client_for_harness_id(self, harness_id: str, is_sealed: bool) -> Any:
        node = self.gmc.connected_harnesses.get(harness_id)
        if node is not None and not str(node["endpoint_url"]).startswith("inproc://"):
            return self._get_or_create_remote(node)
        return self.fallback_verifier if is_sealed else self.fallback_worker

    async def _cancel_evicted_executions(self, harness_id: str, exec_ids: tuple[str, ...]) -> None:
        if not exec_ids:
            return
        client = self._client_for_harness_id(harness_id, is_sealed=False)
        for eid in exec_ids:
            if not eid:
                continue
            if hasattr(client, "cancel_execution_async"):
                await client.cancel_execution_async(eid)
            elif hasattr(client, "cancel_execution"):
                client.cancel_execution(eid)

    def _resolve_target(
        self,
        vertical: str,
        stage: str,
        caller_role: str,
        profile_id: str = "",
        require_measured: bool = False,
        priority: int | None = None,
        allow_preemption: bool | None = None,
        preemptible_job: bool = False,
        required_gpus: int = 0,
        required_vram_mib: int = 0,
        orchestrator_id: str = "",
        topic_id: str = "",
    ) -> tuple[Any, str | None, str | None, tuple[str, ...]]:
        is_sealed = stage in ("VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD") or caller_role == "verifier"
        tier = TrustTier.SEALED_VERIFIER.value if is_sealed else TrustTier.UNTRUSTED_WORKER.value
        if priority is None:
            if is_sealed:
                priority = int(StagePriority.P1_SEALED_VERIFY)
            elif stage in ("FULL_SET", "ABLATION") or caller_role == "finisher":
                priority = int(StagePriority.P2_FINISHER_OR_FLOOR)
            else:
                priority = int(StagePriority.P4_BACKFILL_SCOUT if preemptible_job else StagePriority.P3_NORMAL_SCOUT)
        if allow_preemption is None:
            allow_preemption = (not is_sealed) and (priority <= int(StagePriority.P3_NORMAL_SCOUT))
        placement = self.gmc.place_stage_job(
            CapabilityRequirement(
                vertical=DomainVertical(vertical),
                trust_tier=tier,
                stage=stage,
                profile_id=profile_id,
                require_measured=require_measured or self.production_strict,
                priority=priority,
                allow_preemption=allow_preemption,
                preemptible_job=preemptible_job and (not is_sealed),
                required_gpus=required_gpus,
                required_vram_mib=required_vram_mib,
                orchestrator_id=orchestrator_id,
                topic_id=topic_id,
            ),
            reserve_capacity=True,
        )
        if placement.status == PlacementStatus.LEASED and placement.harness_id:
            node = self.gmc.connected_harnesses.get(placement.harness_id)
            if node is not None and not str(node["endpoint_url"]).startswith("inproc://"):
                return (
                    self._get_or_create_remote(node),
                    placement.reservation_id,
                    placement.harness_id,
                    placement.preempted_execution_ids,
                )
            if not self.production_strict:
                return (
                    (self.fallback_verifier if is_sealed else self.fallback_worker),
                    placement.reservation_id,
                    placement.harness_id,
                    placement.preempted_execution_ids,
                )
            # In production_strict mode, inproc:// embedded harnesses are strictly prohibited!
            if placement.reservation_id:
                self.gmc.dag.release_capacity_slot(placement.reservation_id)
            raise CapabilityMismatchError(
                f"WAITING_FOR_CAPABILITY: Embedded in-process fallback disabled in production_strict mode ({vertical}/{tier})"
            )

        if self.production_strict:
            raise CapabilityMismatchError(f"{placement.status.value}: {placement.reason}")
        return (self.fallback_verifier if is_sealed else self.fallback_worker), None, None, ()

    async def execute(
        self,
        charter_id: str,
        contract_id: str,
        stage: str,
        baseline_hash: str,
        intervention_patch: str,
        replicates: int,
        lease_id: str,
        fencing_token: int,
        vertical: str = "ML_AI_SYSTEMS",
        caller_role: str = "scout",
        candidate_artifact_hash: str | None = None,
        experiment_salt: str = "",
        replicate_start_idx: int = 0,
        profile_id: str = "",
        priority: int | None = None,
        allow_preemption: bool | None = None,
        preemptible_job: bool = False,
        required_gpus: int = 0,
        required_vram_mib: int = 0,
        enable_replicate_fanout: bool = True,
        max_fanout_workers: int = 4,
        orchestrator_id: str = "",
        topic_id: str = "",
    ) -> Any:
        is_sealed = stage in ("VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD") or caller_role == "verifier"

        # Elastic SeedKDF Replicate Fan-Out across >= 2 eligible Class A FUNGIBLE_ELASTIC workers
        if (
            enable_replicate_fanout
            and not is_sealed
            and stage in ("FULL_SET", "ABLATION")
            and replicates >= 6
            and max_fanout_workers >= 2
        ):
            eff_prio = priority if priority is not None else int(StagePriority.P2_FINISHER_OR_FLOOR)
            fanout_placements = self.gmc.place_elastic_fanout_jobs(
                CapabilityRequirement(
                    vertical=DomainVertical(vertical),
                    trust_tier=TrustTier.UNTRUSTED_WORKER.value,
                    stage=stage,
                    profile_id=profile_id,
                    require_measured=self.production_strict,
                    priority=eff_prio,
                    allow_preemption=True if allow_preemption is None else allow_preemption,
                    required_gpus=required_gpus,
                    required_vram_mib=required_vram_mib,
                    orchestrator_id=orchestrator_id,
                    topic_id=topic_id,
                ),
                max_workers=max_fanout_workers,
            )
            if len(fanout_placements) >= 2:
                chunks = partition_replicates(
                    total_replicates=replicates,
                    worker_count=len(fanout_placements),
                    replicate_start_idx=replicate_start_idx,
                    min_chunk_size=2,
                )
                # Release any unused extra placements if chunks < fanout_placements
                for extra in fanout_placements[len(chunks) :]:
                    if extra.reservation_id:
                        self.gmc.dag.release_capacity_slot(extra.reservation_id)
                active_placements = fanout_placements[: len(chunks)]

                async def _run_chunk(pl: Any, c_start: int, c_count: int) -> tuple[int, Any, HarnessRunResult]:
                    if pl.harness_id and pl.preempted_execution_ids:
                        await self._cancel_evicted_executions(pl.harness_id, pl.preempted_execution_ids)
                    cli = self._client_for_harness_id(pl.harness_id or "", is_sealed=False)
                    try:
                        run_c = await cli.execute(
                            charter_id=charter_id,
                            contract_id=contract_id,
                            stage=stage,
                            baseline_hash=baseline_hash,
                            intervention_patch=intervention_patch,
                            replicates=c_count,
                            lease_id=lease_id,
                            fencing_token=fencing_token,
                            vertical=vertical,
                            caller_role=caller_role,
                            candidate_artifact_hash=candidate_artifact_hash,
                            experiment_salt=experiment_salt,
                            replicate_start_idx=c_start,
                        )
                        self._run_to_client[run_c.run_id] = cli
                        return c_start, cli, run_c
                    finally:
                        if pl.reservation_id:
                            self.gmc.dag.release_capacity_slot(pl.reservation_id)

                raw_chunks = await asyncio.gather(
                    *[_run_chunk(pl, cs, cc) for pl, (cs, cc) in zip(active_placements, chunks)]
                )
                ordered_triples = sorted(raw_chunks, key=lambda t: t[0])
                merged = merge_fanout_chunk_results([(cs, rc) for cs, _, rc in ordered_triples])
                first_run = ordered_triples[0][2]
                merged_run_id = new_id("run")
                agg_sig = sha256_hex(
                    "|".join(
                        f"{rc.run_id}:{rc.harness_signature}:{rc.ordered_observations_digest}"
                        for _, _, rc in ordered_triples
                    )
                )
                merged_run = HarnessRunResult(
                    run_id=merged_run_id,
                    stage=first_run.stage,
                    status=merged["status"],
                    artifact_hash=first_run.artifact_hash,
                    parent_artifact_hashes=first_run.parent_artifact_hashes,
                    metric_series=merged["metric_series"],
                    mean_gain=merged["mean_gain"],
                    se_gain=merged["se_gain"],
                    resource_vector=merged["resource_vector"],
                    invariants_passed=merged["invariants_passed"],
                    invariant_details=merged["invariant_details"],
                    truncated_stderr=merged["truncated_stderr"],
                    cost_credits=merged["cost_credits"],
                    harness_signature=agg_sig,
                    ood_series=merged["ood_series"],
                    surrogate_series=merged["surrogate_series"],
                    surrogate_indep_mean=merged["surrogate_indep_mean"],
                    plate_controls=merged["plate_controls"],
                    quantile_indicators=merged["quantile_indicators"],
                    evidence_mode=first_run.evidence_mode,
                    evidence_class=first_run.evidence_class,
                    executor_id=",".join(rc.executor_id for _, _, rc in ordered_triples),
                    profile_id=first_run.profile_id,
                    profile_version=first_run.profile_version,
                    signer_key_id="fanout_multi_ed25519",
                    ordered_observations_digest=merged["ordered_observations_digest"],
                )
                self._fanout_merged_runs[merged_run_id] = (
                    merged_run,
                    [(cli, rc) for _, cli, rc in ordered_triples],
                    agg_sig,
                )
                return merged_run

        client, cap_res_id, harness_id, evicted_eids = self._resolve_target(
            vertical,
            stage,
            caller_role,
            profile_id=profile_id,
            priority=priority,
            allow_preemption=allow_preemption,
            preemptible_job=preemptible_job,
            required_gpus=required_gpus,
            required_vram_mib=required_vram_mib,
            orchestrator_id=orchestrator_id,
            topic_id=topic_id,
        )
        if harness_id and evicted_eids:
            await self._cancel_evicted_executions(harness_id, evicted_eids)
        try:
            run = await client.execute(
                charter_id=charter_id,
                contract_id=contract_id,
                stage=stage,
                baseline_hash=baseline_hash,
                intervention_patch=intervention_patch,
                replicates=replicates,
                lease_id=lease_id,
                fencing_token=fencing_token,
                vertical=vertical,
                caller_role=caller_role,
                candidate_artifact_hash=candidate_artifact_hash,
                experiment_salt=experiment_salt,
                replicate_start_idx=replicate_start_idx,
            )
            if cap_res_id:
                self.gmc.dag.bind_reservation_execution(cap_res_id, run.run_id)
            self._run_to_client[run.run_id] = client
            return run
        finally:
            if cap_res_id:
                self.gmc.dag.release_capacity_slot(cap_res_id)

    async def append_replicates_async(
        self,
        parent_execution_id: str,
        additional_replicates: int,
        lease_id: str,
        fencing_token: int,
        caller_role: str = "finisher",
    ) -> Any:
        client = self._run_to_client.get(parent_execution_id, self.fallback_worker)
        run = await client.append_replicates_async(
            parent_execution_id=parent_execution_id,
            additional_replicates=additional_replicates,
            lease_id=lease_id,
            fencing_token=fencing_token,
            caller_role=caller_role,
        )
        self._run_to_client[run.run_id] = client
        return run

    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool:
        if run_id in self._fanout_merged_runs:
            merged_run, chunk_pairs, expected_agg_sig = self._fanout_merged_runs[run_id]
            if sig != expected_agg_sig:
                return False
            # Cryptographically verify EVERY underlying chunk's Ed25519 DSSE signature
            for cli, rc in chunk_pairs:
                if not cli.verify_signature(rc.run_id, "mean_gain", f"{rc.mean_gain:.6f}", rc.harness_signature):
                    return False
            # Verify the rendered metric matches the verified merged value
            expected_map = {
                "mean_gain": merged_run.mean_gain,
                "se_gain": merged_run.se_gain,
                "replicates": float(len(merged_run.metric_series)),
                "ncu": float(merged_run.resource_vector.get("ncu", merged_run.cost_credits)),
            }
            if metric_key in expected_map:
                try:
                    return abs(float(value) - expected_map[metric_key]) <= 1e-4
                except Exception:
                    return False
            return True
        client = self._run_to_client.get(run_id)
        if client is not None:
            return bool(client.verify_signature(run_id, metric_key, value, sig))
        if self.fallback_worker.verify_signature(run_id, metric_key, value, sig):
            return True
        return bool(self.fallback_verifier.verify_signature(run_id, metric_key, value, sig))


class GAIASwarmCluster:
    """Unified persistent cluster integrating all 5 GAIA subsystems with full audit hardening."""

    def __init__(
        self,
        state_dir: str | Path,
        global_epoch_budget_ncu: float = 1000.0,
        remote_harness_url: str | None = None,
        remote_verifier_url: str | None = None,
        ingest_falsified: bool = True,
        allow_fixture_promotion: bool = False,
        enable_real_ml_executor: bool = False,
        enable_real_formal_executor: bool = False,
        production_strict: bool = False,
        llm_router: LLMRouter | None = None,
        seed: int = 2026,
        auth_token: str = "",
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ingest_falsified = ingest_falsified
        self.allow_fixture_promotion = allow_fixture_promotion
        self.enable_real_ml_executor = enable_real_ml_executor
        self.enable_real_formal_executor = enable_real_formal_executor
        self.production_strict = production_strict
        self.remote_harness_url = remote_harness_url
        self.remote_verifier_url = remote_verifier_url
        self.auth_token = auth_token

        # Subsystem 1 (Durable SQLite Layer 0 + Layer 1 + Durable LeaseManager)
        self.layer0 = Layer0Lakehouse(self.state_dir / "layer0")
        self.dag = EpistemicDAG(self.state_dir / "layer1_epistemic_dag.sqlite")
        self.leases = LeaseManager(self.dag)
        self.verifier_key = Ed25519KeyPair.from_seed("tier4c_verifier_hsm_v1", f"gaia-tier4c-{self.state_dir.name}")
        self.dag.register_verifier_public_key(self.verifier_key.key_id, self.verifier_key.public_bytes())
        self.materializer = LazyFrontierMaterializer(self.layer0, self.dag, verifier_key=self.verifier_key)

        # Subsystem 3 (Durable SQLite e-LOND + Reusable DP Holdout Vault + Audit Log)
        self.stat_gate = StatisticalGatingEngine(dag=self.dag)

        # Subsystem 2 (Durable Meta-Controller + Credit Ledger + Capability Fleet Registry)
        self.gmc = GlobalMetaController(
            dag=self.dag,
            layer0=self.layer0,
            leases=self.leases,
            global_epoch_budget_ncu=global_epoch_budget_ncu,
            fdr_alpha_lookup=self.stat_gate.elond.peek_current_alpha,
            seed=seed,
        )
        for co in self.gmc.orchestrators.values():
            co.allow_fixture_baselines = allow_fixture_promotion

        # Subsystem 5: Separate embedded worker & embedded sealed-verifier pools (distinct keys & trust tiers!)
        self.embedded_harness = CrossVerticalExecutionHarness(
            dag=self.dag,
            leases=self.leases,
            executor_id="embedded_worker_01",
            trust_tier=TrustTier.UNTRUSTED_WORKER,
            enable_real_ml_executor=enable_real_ml_executor,
            enable_real_formal_executor=enable_real_formal_executor,
        )
        self.embedded_verifier_harness = CrossVerticalExecutionHarness(
            dag=self.dag,
            leases=self.leases,
            executor_id="embedded_sealed_verifier_01",
            trust_tier=TrustTier.SEALED_VERIFIER,
            enable_real_ml_executor=enable_real_ml_executor,
            enable_real_formal_executor=enable_real_formal_executor,
        )

        # Enroll remote endpoints (or local dev fallback pools when production_strict=False)
        all_verts = [v.value for v in DomainVertical]
        if remote_harness_url:
            self.gmc.register_harness_node(
                "remote_worker_primary",
                remote_harness_url,
                all_verts,
                trust_tier=TrustTier.UNTRUSTED_WORKER.value,
                evidence_modes={v: ("MEASURED_REAL" if (v == "ML_AI_SYSTEMS" and enable_real_ml_executor) or (v == "FORMAL_MATH_PROOFS" and enable_real_formal_executor) else "SIMULATION_FIXTURE") for v in all_verts},
                ttl_s=3600.0,
            )
        elif not production_strict:
            tel_w = self.embedded_harness.telemetry_summary()
            self.gmc.register_harness_node(
                "embedded_worker_01",
                "inproc://worker",
                all_verts,
                trust_tier=TrustTier.UNTRUSTED_WORKER.value,
                public_key_hex=tel_w["signer_public_key_hex"],
                signer_key_id=tel_w["signer_key_id"],
                evidence_modes=tel_w["adapters"],
                ttl_s=3600.0,
            )

        if remote_verifier_url:
            self.gmc.register_harness_node(
                "remote_verifier_primary",
                remote_verifier_url,
                all_verts,
                trust_tier=TrustTier.SEALED_VERIFIER.value,
                evidence_modes={v: ("MEASURED_REAL" if (v == "ML_AI_SYSTEMS" and enable_real_ml_executor) or (v == "FORMAL_MATH_PROOFS" and enable_real_formal_executor) else "SIMULATION_FIXTURE") for v in all_verts},
                ttl_s=3600.0,
            )
        elif not production_strict:
            tel_v = self.embedded_verifier_harness.telemetry_summary()
            self.gmc.register_harness_node(
                "embedded_sealed_verifier_01",
                "inproc://verifier",
                all_verts,
                trust_tier=TrustTier.SEALED_VERIFIER.value,
                public_key_hex=tel_v["signer_public_key_hex"],
                signer_key_id=tel_v["signer_key_id"],
                evidence_modes=tel_v["adapters"],
                ttl_s=3600.0,
            )

        self.harness_client = FleetRoutingHarnessClient(
            gmc=self.gmc,
            fallback_worker=self.embedded_harness,
            fallback_verifier=self.embedded_verifier_harness,
            bearer_token=auth_token,
            production_strict=production_strict,
        )

        # Subsystem 4
        self.llm: LLMRouter = llm_router or OpenAICompatibleLLMRouter(
            fallback=AutonomousResearchLLMRouter(seed=seed),
            allow_fixture_fallback=allow_fixture_promotion,
        )
        self.event_bus = InMemorySwarmEventBus(gmc=self.gmc, dag=self.dag)
        self.dag_adapter = Subsys1DAGCommitAdapter(
            self.dag,
            self.layer0,
            ingest_falsified=ingest_falsified,
            allow_fixture_promotion=allow_fixture_promotion,
        )
        self.lease_adapter = Subsys1LeaseAdapter(self.leases)
        self.stat_adapter = Subsys3StatGateAdapter(self.stat_gate)
        self.verifier = ZeroContextVerifierService(
            harness=self.harness_client,
            stats=self.stat_adapter,
            dag=self.dag_adapter,
            hsm_sign_fn=self.verifier_key.sign_hex,
            verifier_key_id=self.verifier_key.key_id,
            leases=self.lease_adapter,
        )
        self.cycle_history: list[dict[str, Any]] = []

    def _measured_baseline_reproduce(self, claim: Any, contract: Any) -> tuple[bool, dict[str, Any]]:
        """Execute a real measured baseline reproduction job through the embedded real executor."""
        adapter = self.embedded_harness.adapters.get(claim.vertical)
        if adapter is None or adapter.evidence_mode != EvidenceMode.MEASURED_REAL:
            return False, {"reproduced": False, "reason": "NO_MEASURED_EXECUTOR_FOR_VERTICAL"}
        # Run 3 deterministic baseline replicates via SeedKDF
        vals: list[float] = []
        for idx in range(3):
            seed = self.embedded_harness.seed_kdf.derive_seed(contract.contract_id, "BASELINE_REPRO", idx)
            obs = adapter.execute_replicate(idx, seed, "SUBSET", "BASELINE_REPRO", 0.70)
            vals.append(obs.baseline_metric)
        mean_base = sum(vals) / len(vals)
        return True, {
            "baseline_mean": round(mean_base, 6),
            "repro_stage": "BASELINE_REPRO",
            "replicates": len(vals),
            "reproduced": True,
            "evidence_mode": EvidenceMode.MEASURED_REAL.value,
        }

    def ingest_from_blob(
        self,
        blob_path: str | Path,
        materialize_top_n: int = 2,
        auto_reproduce: bool = False,
        allow_fixture_baseline: bool | None = None,
    ) -> dict[str, Any]:
        """Stream external corpus records into Layer 0 and materialize frontier baselines cleanly."""
        connector = StorageBlobConnector(blob_path)
        topics_seen: set[str] = set()

        def _tracked_stream():
            for w in connector.iter_work_records():
                topics_seen.add(w.openalex_topic_id)
                yield w

        batch_stats = self.layer0.ingest_stream(_tracked_stream(), batch_size=250)
        topics = sorted(topics_seen)

        use_fixture_base = self.allow_fixture_promotion if allow_fixture_baseline is None else allow_fixture_baseline
        mat_claims: list[str] = []
        if materialize_top_n > 0:
            for tid in topics:
                repro_fn = None
                do_repro = auto_reproduce
                if self.enable_real_ml_executor:
                    # Check if topic is ML_AI_SYSTEMS to run real measured baseline reproduction
                    works_t = self.layer0.list_works(topic_id=tid)
                    if works_t and works_t[0].vertical == DomainVertical.ML_AI_SYSTEMS:
                        repro_fn = self._measured_baseline_reproduce
                        do_repro = True
                if use_fixture_base and repro_fn is None:
                    do_repro = True
                lifted = self.materializer.materialize_frontier(
                    tid,
                    top_n=materialize_top_n,
                    reproduce_fn=repro_fn,
                    auto_reproduce=do_repro,
                    allow_fixture_baseline=use_fixture_base,
                )
                mat_claims.extend(c.claim_id for c in lifted)

        assigned = self.gmc.assign_unowned_topics()
        for co in self.gmc.orchestrators.values():
            co.allow_fixture_baselines = self.allow_fixture_promotion
        return {
            **batch_stats,
            "topics_discovered": topics,
            "materialized_baseline_claims": mat_claims,
            "orchestrator_assignments": assigned,
        }

    def _dict_to_charter_packet(self, d: dict[str, Any]) -> CharterPacket:
        priors = tuple(
            FalsifiedPrior(
                claim_id=p.claim_id,
                intervention_op=p.intervention_op,
                failure_taxonomy=p.failure_taxonomy,
                cs_upper_bound=p.cs_upper_bound,
                assumption_hashes=p.assumption_hashes,
            )
            for p in d.get("negative_priors", [])
        )
        return CharterPacket(
            charter_id=d["charter_id"],
            topic_id=d["topic_id"],
            vertical=d["vertical"],
            dag_epoch_read=d["dag_epoch_read"],
            lease_id=d["lease_id"],
            lease_key=d["lease_key"],
            fencing_token=d["fencing_token"],
            target_baseline_claim_id=d["target_baseline_claim_id"],
            baseline_artifact_hash=d["baseline_artifact_hash"],
            baseline_metric_mean=d["baseline_metric_mean"],
            evaluation_contract_id=d["evaluation_contract_id"],
            oracle_lineage_hashes=d["oracle_lineage_hashes"],
            rope_delta_min=d["rope_delta_min"],
            max_budget_credits=d["max_budget_credits"],
            max_refinement_rounds=d["max_refinement_rounds"],
            active_assumption_hashes=d["active_assumption_hashes"],
            negative_priors=priors,
            cross_vertical_hints=tuple(d.get("cross_vertical_hints", [])),
            baseline_context_text=d["baseline_context_text"],
            baseline_ast_index=d["baseline_ast_index"],
            source_layer0_work_id=d.get("source_layer0_work_id"),
        )

    async def run_single_agent_pipeline(
        self,
        co: CategoryOrchestrator,
        custom_direction: str = "",
        topic_override: str | None = None,
        scout_sem: asyncio.Semaphore | None = None,
        finisher_sem: asyncio.Semaphore | None = None,
    ) -> dict[str, Any]:
        """Run one complete autonomous ScientistTwo branch with separate Scout/Finisher concurrency enforcement."""
        co.allow_fixture_baselines = self.allow_fixture_promotion
        raw_charter = co.synthesize_scout_charter(
            control_epoch=self.gmc.control_epoch,
            budget_credits=min(35.0, max(10.0, self.gmc.ledger.balance(co.orchestrator_id) * 0.25)),
            custom_direction=custom_direction,
            topic_override=topic_override,
        )
        if raw_charter is None:
            return {"status": "SKIPPED_NO_ELIGIBLE_FRONTIER_OR_CREDITS", "orchestrator_id": co.orchestrator_id}

        charter = self._dict_to_charter_packet(raw_charter)
        dedup_adapter = Subsys2AntiDedupAdapter(self.gmc.sds, co.orchestrator_id, co.ownership_epoch)

        scout = ScoutPodRuntime(
            llm=self.llm,
            leases=self.lease_adapter,
            dedup=dedup_adapter,
            stats=self.stat_adapter,
            harness=self.harness_client,
            dag=self.dag_adapter,
            bus=self.event_bus,
        )
        if scout_sem is not None:
            async with scout_sem:
                scout_verdict, scout_info = await scout.run(charter)
        else:
            scout_verdict, scout_info = await scout.run(charter)
        total_cost = float(scout_info.get("cost_credits", 0.0))

        if scout_verdict != EpistemicVerdict.PROMOTE:
            co.record_outcome(
                control_epoch=self.gmc.control_epoch,
                lease_id=charter.lease_id,
                charter_id=charter.charter_id,
                verdict=scout_verdict.value,
                ncu_spent=total_cost,
                topic_phi=co.topic_phi_map.get(charter.topic_id, 0.5),
            )
            return {
                "orchestrator_id": co.orchestrator_id,
                "charter_id": charter.charter_id,
                "topic_id": charter.topic_id,
                "vertical": charter.vertical,
                "stage_ended": "SCOUT_4A",
                "verdict": scout_verdict.value,
                "cost_ncu": round(total_cost, 4),
            }

        # Tier 4B Finisher under dedicated Finisher concurrency semaphore
        checkpoint = scout_info["checkpoint"]
        fin_lease = scout_info["finisher_lease_id"]
        fin_key = scout_info["finisher_lease_key"]
        fin_token = scout_info["finisher_fencing_token"]

        # Persist durable SCOUT_COMPLETED checkpoint for crash/restart resumability (audit_revision.md §8.1 P1)
        branch_id = f"br_{charter.charter_id}"
        self.dag.save_branch_checkpoint(
            BranchCheckpoint(
                branch_id=branch_id,
                charter_id=charter.charter_id,
                topic_id=charter.topic_id,
                topic_revision=int(raw_charter.get("topic_revision", 1)),
                vertical=DomainVertical(charter.vertical),
                stage_state="SCOUT_COMPLETED",
                charter_payload={"charter_id": charter.charter_id, "topic_id": charter.topic_id, "contract_id": charter.evaluation_contract_id},
                scout_checkpoint={
                    "finisher_lease_id": fin_lease,
                    "finisher_lease_key": fin_key,
                    "finisher_fencing_token": fin_token,
                    "artifact_hash": checkpoint.subset_run.artifact_hash,
                    "hypothesis": checkpoint.mechanism.causal_hypothesis,
                },
            )
        )

        finisher = FinisherPodRuntime(
            llm=self.llm,
            leases=self.lease_adapter,
            stats=self.stat_adapter,
            harness=self.harness_client,
            dag=self.dag_adapter,
            bus=self.event_bus,
        )
        if finisher_sem is not None:
            async with finisher_sem:
                fin_verdict, fin_info = await finisher.run(charter, checkpoint, fin_lease, fin_key, fin_token)
        else:
            fin_verdict, fin_info = await finisher.run(charter, checkpoint, fin_lease, fin_key, fin_token)
        total_cost += float(fin_info.get("cost_credits", 0.0))

        if fin_verdict != EpistemicVerdict.PASS_LOCAL:
            co.record_outcome(
                control_epoch=self.gmc.control_epoch,
                lease_id=charter.lease_id,
                charter_id=charter.charter_id,
                verdict=fin_verdict.value,
                ncu_spent=total_cost,
                topic_phi=co.topic_phi_map.get(charter.topic_id, 0.5),
            )
            return {
                "orchestrator_id": co.orchestrator_id,
                "charter_id": charter.charter_id,
                "topic_id": charter.topic_id,
                "vertical": charter.vertical,
                "stage_ended": "FINISHER_4B",
                "verdict": fin_verdict.value,
                "cost_ncu": round(total_cost, 4),
            }

        # Persist durable FINISHER_COMPLETED / VERIFIER_PENDING checkpoint before Tier 4C execution
        bundle = fin_info["bundle"]
        self.dag.save_branch_checkpoint(
            BranchCheckpoint(
                branch_id=branch_id,
                charter_id=charter.charter_id,
                topic_id=charter.topic_id,
                topic_revision=int(raw_charter.get("topic_revision", 1)),
                vertical=DomainVertical(charter.vertical),
                stage_state="VERIFIER_PENDING",
                charter_payload={"charter_id": charter.charter_id, "topic_id": charter.topic_id, "contract_id": charter.evaluation_contract_id},
                finisher_bundle={
                    "bundle_digest": bundle.bundle_digest,
                    "final_artifact_hash": bundle.final_artifact_hash,
                    "verifier_lease_id": bundle.verifier_lease_id,
                    "verifier_fencing_token": bundle.verifier_fencing_token,
                },
            )
        )

        # Tier 4C Zero-Context Independent Verifier (using atomically transferred VERIFIER_AUDIT lease!)
        attestation = await self.verifier.audit_and_commit(
            bundle=bundle,
            oracle_lineage_hashes=charter.oracle_lineage_hashes,
            rope_delta_min=charter.rope_delta_min,
        )
        self.dag.save_branch_checkpoint(
            BranchCheckpoint(
                branch_id=branch_id,
                charter_id=charter.charter_id,
                topic_id=charter.topic_id,
                topic_revision=int(raw_charter.get("topic_revision", 1)),
                vertical=DomainVertical(charter.vertical),
                stage_state="COMMITTED",
                charter_payload={"charter_id": charter.charter_id, "topic_id": charter.topic_id, "contract_id": charter.evaluation_contract_id},
                committed_claim_id=attestation.committed_claim_id,
            )
        )
        delta_over_rope = attestation.sealed_savi.effect_mean / max(1e-4, charter.rope_delta_min)
        co.record_outcome(
            control_epoch=self.gmc.control_epoch,
            lease_id=charter.lease_id,
            charter_id=charter.charter_id,
            verdict=attestation.verdict.value,
            ncu_spent=total_cost,
            delta_over_rope=delta_over_rope,
            topic_phi=co.topic_phi_map.get(charter.topic_id, 0.5),
        )

        # Zero-Feedback Confinement: omit raw sealed effect_mean/e_value when Thresholdout DP is active
        out: dict[str, Any] = {
            "orchestrator_id": co.orchestrator_id,
            "charter_id": charter.charter_id,
            "topic_id": charter.topic_id,
            "vertical": charter.vertical,
            "stage_ended": "VERIFIER_4C",
            "verdict": attestation.verdict.value,
            "evidence_mode": bundle.evidence_mode,
            "committed_claim_id": attestation.committed_claim_id,
            "committed_dag_epoch": attestation.committed_dag_epoch,
            "manuscript_pdf_hash": bundle.manuscript_pdf_hash,
            "final_artifact_hash": bundle.final_artifact_hash,
            "forked_siblings": fin_info.get("forked_siblings", 0),
            "cost_ncu": round(total_cost, 4),
        }
        if not attestation.sealed_savi.thresholdout_active:
            out["effect_mean"] = round(attestation.sealed_savi.effect_mean, 5)
            out["e_value"] = attestation.sealed_savi.e_value if attestation.sealed_savi.e_value < 1e12 else "inf"
        return out

    async def dispatch_auxiliary_formal_obligation(
        self,
        obligation: ProofObligation,
        proof_source: str,
        parent_charter_id: str,
        contract_id: str,
        baseline_artifact_hash: str,
        lease_id: str,
        fencing_token: int,
    ) -> tuple[ProofCertificate, dict[str, Any]]:
        """Dispatch an explicit auxiliary FORMAL_MATH_PROOFS job (e.g. from a Physics branch) to an approved Lean profile.

        Preserves parent charter vertical untouched while routing proof replay to the formal checker capability.
        """
        self.dag.store_proof_obligation(obligation)
        placement = self.gmc.place_stage_job(
            CapabilityRequirement(
                vertical=DomainVertical.FORMAL_MATH_PROOFS,
                trust_tier=TrustTier.UNTRUSTED_WORKER.value,
                stage="FULL_SET",
                profile_id=obligation.checker_capability_id,
                require_measured=self.production_strict,
                is_auxiliary=True,
                auxiliary_operation="formal_proof_check",
            ),
            reserve_capacity=True,
        )
        if placement.status != PlacementStatus.LEASED:
            cert = ProofCertificate(
                certificate_id=new_id("pcert"),
                obligation_id=obligation.obligation_id,
                obligation_digest=obligation.digest,
                disposition=ProofDisposition.UNRESOLVED,
                proof_bytes_digest=sha256_hex(proof_source),
                checker_identity="unplaced",
                toolchain_fingerprint=obligation.toolchain_version,
                axioms_used=(),
                unresolved_reason=f"{placement.status.value}:{placement.reason}",
            )
            self.dag.store_proof_certificate(cert)
            return cert, {"placement_status": placement.status.value, "reason": placement.reason}

        try:
            run = await self.harness_client.execute(
                charter_id=parent_charter_id,
                contract_id=contract_id,
                stage="FULL_SET",
                baseline_hash=baseline_artifact_hash,
                intervention_patch=proof_source,
                replicates=1,
                lease_id=lease_id,
                fencing_token=fencing_token,
                vertical=DomainVertical.FORMAL_MATH_PROOFS.value,
                caller_role="finisher",
                profile_id=obligation.checker_capability_id,
            )
            if run.status.value == "OK" and run.invariants_passed and run.mean_gain >= 1.0:
                disp = ProofDisposition.VERIFIED
                unres = ""
            else:
                disp = ProofDisposition.UNRESOLVED
                unres = f"CHECKER_STATUS:{run.status.value}"
            cert = ProofCertificate(
                certificate_id=new_id("pcert"),
                obligation_id=obligation.obligation_id,
                obligation_digest=obligation.digest,
                disposition=disp,
                proof_bytes_digest=sha256_hex(proof_source),
                checker_identity=placement.harness_id or "embedded_formal",
                toolchain_fingerprint=obligation.toolchain_version,
                axioms_used=obligation.allowed_axioms if disp == ProofDisposition.VERIFIED else (),
                replay_receipt_signature=run.harness_signature,
                unresolved_reason=unres,
            )
            self.dag.store_proof_certificate(cert)
            return cert, {"placement_status": placement.status.value, "harness_id": placement.harness_id, "profile_id": placement.profile_id}
        finally:
            if placement.reservation_id:
                self.gmc.dag.release_capacity_slot(placement.reservation_id)

    async def _drain_durable_branch_jobs(self, max_jobs: int = 2) -> list[dict[str, Any]]:
        """Consume pending durable SIBLING_PROPOSAL / MAJOR_PIVOT jobs so branch trees genuinely execute."""
        results: list[dict[str, Any]] = []
        for job_type in ("SIBLING_PROPOSAL", "MAJOR_PIVOT"):
            for _ in range(max_jobs):
                job = self.dag.claim_next_job(job_type, worker_id="cluster_branch_scheduler")
                if job is None:
                    break
                owner = self.gmc.topic_ownership.get(job["topic_id"])
                co = self.gmc.orchestrators.get(owner[0]) if owner else None
                if co is None:
                    self.dag.complete_job(job["job_id"], status="SKIPPED", error_message="NO_OWNING_ORCHESTRATOR")
                    continue
                direction = str(job["payload"].get("causal_hypothesis") or job["payload"].get("critique") or "")
                try:
                    res = await self.run_single_agent_pipeline(
                        co, custom_direction=f"BRANCH_JOB({job_type}): {direction}", topic_override=job["topic_id"]
                    )
                    res["parent_job_id"] = job["parent_job_id"]
                    res["durable_job_id"] = job["job_id"]
                    self.dag.complete_job(job["job_id"], status="COMPLETED")
                    results.append(res)
                except Exception as exc:
                    self.dag.complete_job(job["job_id"], status="FAILED", error_message=str(exc))
        return results

    async def run_swarm_cycle(
        self,
        custom_direction: str = "",
        max_parallel_per_orchestrator: int | None = None,
        drain_branch_jobs: bool = False,
    ) -> dict[str, Any]:
        """Run one Meta-Controller epoch + isolated concurrent Scout/Finisher/Verifier pipelines."""
        epoch_report = self.gmc.run_control_epoch()
        tasks: list[Any] = []
        for co in list(self.gmc.orchestrators.values()):
            scout_slots, finisher_slots = co.target_agent_slots(self.gmc.control_epoch)
            if scout_slots <= 0:
                continue
            n_agents = scout_slots if max_parallel_per_orchestrator is None else min(scout_slots, max_parallel_per_orchestrator)
            s_sem = asyncio.Semaphore(max(1, scout_slots))
            f_sem = asyncio.Semaphore(max(1, finisher_slots))
            for _ in range(max(1, n_agents)):
                tasks.append(
                    self.run_single_agent_pipeline(
                        co, custom_direction=custom_direction, scout_sem=s_sem, finisher_sem=f_sem
                    )
                )

        raw_outcomes = await asyncio.gather(*tasks, return_exceptions=True) if tasks else []
        outcomes: list[dict[str, Any]] = []
        for item in raw_outcomes:
            if isinstance(item, Exception):
                outcomes.append({"status": "BRANCH_ERROR", "verdict": EpistemicVerdict.OPERATIONAL_BLOCKED.value, "error": str(item)})
            else:
                outcomes.append(item)

        branch_outcomes = await self._drain_durable_branch_jobs(max_jobs=2) if drain_branch_jobs else []
        all_outcomes = outcomes + branch_outcomes

        verified_statuses = {EpistemicVerdict.VERIFIED_CLAIM.value, EpistemicVerdict.FIXTURE_VERIFIED.value}
        cycle_summary = {
            "control_epoch": epoch_report["control_epoch"],
            "timestamp": time.time(),
            "allocations": epoch_report["allocations"],
            "splits": epoch_report["splits"],
            "branches_executed": len(all_outcomes),
            "canonical_verified_claims": sum(1 for o in all_outcomes if o.get("verdict") == EpistemicVerdict.VERIFIED_CLAIM.value),
            "fixture_verified_claims": sum(1 for o in all_outcomes if o.get("verdict") == EpistemicVerdict.FIXTURE_VERIFIED.value),
            "verified_claims": sum(1 for o in all_outcomes if o.get("verdict") in verified_statuses),
            "falsified_paths": sum(1 for o in all_outcomes if o.get("verdict") == EpistemicVerdict.FALSIFIED_PATH.value),
            "stalled": sum(1 for o in all_outcomes if o.get("verdict") == EpistemicVerdict.UNDERDETERMINED_STALLED.value),
            "operational_blocked": sum(1 for o in all_outcomes if o.get("verdict") == EpistemicVerdict.OPERATIONAL_BLOCKED.value),
            "outcomes": all_outcomes,
            "dag_summary": self.dag.summary_stats(),
            "elond_state": self.stat_gate.elond.snapshot(),
        }
        self.cycle_history.append(cycle_summary)
        return cycle_summary


class MetaControllerHTTPServer:
    """Live HTTP Control API with strict fail-closed Pre-Flight Gate & capability-indexed worker enrollment."""

    def __init__(self, cluster: GAIASwarmCluster, host: str = "127.0.0.1", port: int = 8770, auth_token: str = ""):
        self.cluster = cluster
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self._runner: Any = None
        self._site: Any = None

    def _check_auth(self, req: Any) -> bool:
        if not self.auth_token:
            return True
        return req.headers.get("Authorization", "") == f"Bearer {self.auth_token}"

    def build_app(self) -> Any:
        from aiohttp import web

        app = web.Application()

        async def handle_status(_req: Any) -> Any:
            return web.json_response(
                {
                    "cluster": self.cluster.gmc.cluster_status(),
                    "elond": self.cluster.stat_gate.elond.snapshot(),
                    "cycles_completed": len(self.cluster.cycle_history),
                }
            )

        async def handle_directive(req: Any) -> Any:
            if not self._check_auth(req):
                return web.json_response({"error": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            res = self.cluster.gmc.upsert_human_directive(
                target_node_id=body["target_node_id"],
                boost_weight=float(body.get("boost_weight", 2.0)),
                hard_mute=bool(body.get("hard_mute", False)),
                half_life_hours=int(body.get("half_life_hours", 0)),
                operator_id=body.get("operator_id", "api_user"),
                rationale=body.get("rationale", ""),
            )
            return web.json_response(res)

        async def handle_spawn_orchestrator(req: Any) -> Any:
            if not self._check_auth(req):
                return web.json_response({"error": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            co = self.cluster.gmc.spawn_orchestrator(
                vertical=DomainVertical(body["vertical"]),
                topics=body.get("topics", []),
                orchestrator_id=body.get("orchestrator_id"),
                agent_count_mode=body.get("agent_count_mode", "dynamic"),
                fixed_agent_count=int(body.get("fixed_agent_count", 2)),
                max_agents=int(body.get("max_agents", 8)),
                initial_ncu_grant=float(body.get("initial_ncu_grant", 150.0)),
                transfer_ownership=bool(body.get("transfer_ownership", False)),
            )
            return web.json_response({"orchestrator_id": co.orchestrator_id, "owned_topics": sorted(co.owned_topics)})

        async def handle_register_harness(req: Any) -> Any:
            if not self._check_auth(req):
                return web.json_response({"error": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            ep = str(body.get("endpoint_url", ""))
            if "0.0.0.0" in ep:
                return web.json_response({"error": "UNROUTABLE_ADVERTISE_URL_0_0_0_0"}, status=400)
            try:
                info = self.cluster.gmc.register_harness_node(
                    harness_id=body["harness_id"],
                    endpoint_url=ep,
                    verticals=body.get("verticals", body.get("supported_verticals", [v.value for v in DomainVertical])),
                    trust_tier=body.get("trust_tier", TrustTier.UNTRUSTED_WORKER.value),
                    public_key_hex=str(body.get("public_key_hex", "")),
                    signer_key_id=str(body.get("signer_key_id", "")),
                    evidence_modes=body.get("evidence_modes", {}),
                    profile_id=str(body.get("profile_id", "")),
                    profile_version=int(body.get("profile_version", 1)),
                    adapter_version=str(body.get("adapter_version", "1.0.0")),
                    hardware_class=str(body.get("hardware_class", "cpu-standard")),
                    accelerator_class=str(body.get("accelerator_class", "none")),
                    isolation_class=str(body.get("isolation_class", "python-isolated-subprocess")),
                    memory_mib=int(body.get("memory_mib", 4096)),
                    cpu_cores=int(body.get("cpu_cores", 4)),
                    max_concurrency=int(body.get("max_concurrency", 4)),
                    data_policy_id=str(body.get("data_policy_id", "public-benchmark-v1")),
                    elasticity_class=body.get("elasticity_class"),
                    gpu_count=int(body.get("gpu_count", 0)),
                    gpu_vram_mib=int(body.get("gpu_vram_mib", 0)),
                    exclusive_device_lock=body.get("exclusive_device_lock"),
                )
            except PermissionError as exc:
                return web.json_response({"error": str(exc)}, status=403)
            return web.json_response({"registered": True, "harness": info})

        async def handle_harness_heartbeat(req: Any) -> Any:
            if not self._check_auth(req):
                return web.json_response({"error": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            ok = self.cluster.gmc.heartbeat_harness_node(
                harness_id=body["harness_id"],
                ready=bool(body.get("ready", True)),
                ttl_s=float(body["ttl_s"]) if body.get("ttl_s") is not None else None,
                free_gpus=int(body["free_gpus"]) if body.get("free_gpus") is not None else None,
                free_vram_mib=int(body["free_vram_mib"]) if body.get("free_vram_mib") is not None else None,
            )
            return web.json_response({"ok": ok, "harness_id": body["harness_id"]})

        async def handle_elastic_status(_req: Any) -> Any:
            return web.json_response(
                {
                    "elastic_scheduler": self.cluster.gmc.elastic_scheduler.snapshot(),
                    "dsec_gpu_shift_plan": self.cluster.gmc.compute_dsec_gpu_shift_plan().to_dict(),
                    "active_reservations": self.cluster.dag.list_active_reservations(),
                }
            )

        async def handle_preflight_check(req: Any) -> Any:
            """Strict fail-closed Pre-Flight Gate for ALL roles (zero verifier exemption!)."""
            if not self._check_auth(req):
                return web.json_response({"error": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            lease_id = str(body.get("lease_id", ""))
            fencing_token = int(body.get("fencing_token", 0))
            baseline_hash = str(body.get("baseline_artifact_hash", ""))
            candidate_hash = str(body.get("candidate_artifact_hash", ""))
            contract_id = str(body.get("contract_id", ""))
            caller_role = str(body.get("caller_role", "scout"))
            stage = str(body.get("stage", "SUBSET"))

            # Strict authoritative lease check for EVERY role including verifier!
            lease_valid = self.cluster.leases.validate(
                lease_id=lease_id,
                fencing_token=fencing_token,
                expected_role=caller_role,
                expected_stage=stage,
                expected_contract_id=contract_id,
                expected_candidate_hash=candidate_hash if caller_role == "verifier" else None,
            )

            # Fail-closed Oracle Independence on baseline AND registered candidate artifact
            oracle_independent = self.cluster.dag.assert_oracle_independence(baseline_hash, contract_id)
            if oracle_independent and candidate_hash and self.cluster.dag.get_transitive_artifact_lineage(candidate_hash):
                oracle_independent = self.cluster.dag.assert_oracle_independence(candidate_hash, contract_id)

            ctr = self.cluster.dag.get_contract(contract_id)
            if ctr is not None:
                holdout_ok = ctr.contract_status == "ACTIVE" and ctr.holdout_queries_used < ctr.holdout_query_budget
                # Audit revision §5.4: authorize the owning verifier attempt even if it claimed the LAST available slot!
                if not holdout_ok and caller_role == "verifier":
                    with self.cluster.dag._connect() as conn:
                        has_hr = conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name='s3_holdout_reservations'"
                        ).fetchone()
                        if has_hr is not None:
                            active_res = conn.execute(
                                "SELECT 1 FROM s3_holdout_reservations WHERE contract_id = ? AND status = 'RESERVED' AND expires_at > ? LIMIT 1",
                                (contract_id, time.time()),
                            ).fetchone()
                            if active_res is not None:
                                holdout_ok = True
                baseline_ref = float(ctr.primary_metric_spec.get("baseline_reference", 0.70))
            else:
                # Fail-closed on unknown contract!
                holdout_ok = False
                oracle_independent = False
                baseline_ref = 0.70

            return web.json_response(
                {
                    "lease_valid": lease_valid,
                    "oracle_independent": oracle_independent,
                    "holdout_budget_ok": holdout_ok,
                    "baseline_reference": baseline_ref,
                }
            )

        async def handle_claims(req: Any) -> Any:
            status_q = req.query.get("status")
            st = EpistemicStatus(status_q) if status_q else None
            claims = self.cluster.dag.list_claims(status=st)
            return web.json_response(
                [
                    {
                        "claim_id": c.claim_id,
                        "topic_id": c.topic_id,
                        "vertical": c.vertical.value,
                        "status": c.status.value,
                        "evidence_mode": c.evidence_mode.value,
                        "dag_epoch_commit": c.dag_epoch_commit,
                        "manuscript_pdf_hash": c.manuscript_pdf_hash,
                        "artifact_hash": c.artifact_hash,
                        "statistics": c.statistics,
                    }
                    for c in claims
                ]
            )

        app.router.add_get("/v1/status", handle_status)
        app.router.add_get("/v1/elastic/status", handle_elastic_status)
        app.router.add_post("/v1/directives", handle_directive)
        app.router.add_post("/v1/orchestrators", handle_spawn_orchestrator)
        app.router.add_post("/v1/harnesses/register", handle_register_harness)
        app.router.add_post("/v1/harnesses/heartbeat", handle_harness_heartbeat)
        app.router.add_post("/v1/preflight/check", handle_preflight_check)
        app.router.add_get("/v1/dag/claims", handle_claims)
        return app

    async def start(self) -> str:
        from aiohttp import web

        app = self.build_app()
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        return f"http://{self.host}:{self.port}"

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
