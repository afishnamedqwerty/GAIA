from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from GAIA_engine.models import DomainVertical, Ed25519KeyPair, EpistemicStatus, TopicCluster
from GAIA_engine.UIE.connectors import StorageBlobConnector
from GAIA_engine.UIE.layer0_store import Layer0Lakehouse
from GAIA_engine.UIE.materializer import LazyFrontierMaterializer
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from control_plane.category_orchestrators.orchestrator import CategoryOrchestrator
from control_plane.meta_controller.meta_controller import GlobalMetaController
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


class GAIASwarmCluster:
    """Unified persistent cluster integrating all 5 GAIA subsystems.

    - Subsystem 1: Universal Ingestion Engine (Layer 0) + Transactional Epistemic DAG (Layer 1) + LeaseManager
    - Subsystem 2: Global Meta-Controller + Category Orchestrators + Elastic Scaling + 3-Tier SDS
    - Subsystem 3: S3-SGHP Statistical Gating, Vertical-Partitioned e-LOND & Holdout Vault
    - Subsystem 4: ScientistTwo Tier 4A Scout, Tier 4B Finisher & Tier 4C Zero-Context Verifier
    - Subsystem 5: Cross-Vertical Execution Harness (embedded OR remote HTTP harness URL)
    """

    def __init__(
        self,
        state_dir: str | Path,
        global_epoch_budget_ncu: float = 1000.0,
        remote_harness_url: str | None = None,
        ingest_falsified: bool = True,
        llm_router: LLMRouter | None = None,
        seed: int = 2026,
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ingest_falsified = ingest_falsified
        self.remote_harness_url = remote_harness_url

        # Subsystem 1
        self.layer0 = Layer0Lakehouse(self.state_dir / "layer0")
        self.dag = EpistemicDAG(self.state_dir / "layer1_epistemic_dag.sqlite")
        self.leases = LeaseManager(self.dag)
        self.verifier_key = Ed25519KeyPair.from_seed("tier4c_verifier_hsm_v1", "gaia-tier4c-hsm-seed")
        self.dag.register_verifier_public_key(self.verifier_key.key_id, self.verifier_key.public_bytes())
        self.materializer = LazyFrontierMaterializer(self.layer0, self.dag, verifier_key=self.verifier_key)

        # Subsystem 3
        self.stat_gate = StatisticalGatingEngine(dag=self.dag)

        # Subsystem 2
        self.gmc = GlobalMetaController(
            dag=self.dag,
            layer0=self.layer0,
            leases=self.leases,
            global_epoch_budget_ncu=global_epoch_budget_ncu,
            fdr_alpha_lookup=self.stat_gate.elond.peek_current_alpha,
            seed=seed,
        )

        # Subsystem 5 (embedded or remote HTTP client)
        self.embedded_harness = CrossVerticalExecutionHarness(dag=self.dag, leases=self.leases)
        self.harness_client: Any = (
            RemoteExecutionHarnessClient(remote_harness_url) if remote_harness_url else self.embedded_harness
        )
        if remote_harness_url:
            self.gmc.register_harness_node("remote_primary", remote_harness_url, [v.value for v in DomainVertical])
        else:
            self.gmc.register_harness_node("embedded_local", "inproc://harness", [v.value for v in DomainVertical])

        # Subsystem 4
        self.llm: LLMRouter = llm_router or OpenAICompatibleLLMRouter(fallback=AutonomousResearchLLMRouter(seed=seed))
        self.event_bus = InMemorySwarmEventBus(gmc=self.gmc)
        self.dag_adapter = Subsys1DAGCommitAdapter(self.dag, self.layer0, ingest_falsified=ingest_falsified)
        self.lease_adapter = Subsys1LeaseAdapter(self.leases)
        self.stat_adapter = Subsys3StatGateAdapter(self.stat_gate)
        self.verifier = ZeroContextVerifierService(
            harness=self.harness_client,
            stats=self.stat_adapter,
            dag=self.dag_adapter,
            hsm_sign_fn=self.verifier_key.sign_hex,
            verifier_key_id=self.verifier_key.key_id,
        )
        self.cycle_history: list[dict[str, Any]] = []

    def ingest_from_blob(self, blob_path: str | Path, materialize_top_n: int = 2) -> dict[str, Any]:
        """Ingest external corpus records from storage blob into Layer 0 and materialize frontier topics."""
        connector = StorageBlobConnector(blob_path)
        works = list(connector.iter_work_records())
        batch_stats = self.layer0.ingest_batch(works)

        topics = sorted({w.openalex_topic_id for w in works})
        mat_claims: list[str] = []
        if materialize_top_n > 0:
            for tid in topics:
                lifted = self.materializer.materialize_frontier(tid, top_n=materialize_top_n, auto_reproduce=True)
                mat_claims.extend(c.claim_id for c in lifted)

        assigned = self.gmc.assign_unowned_topics()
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
    ) -> dict[str, Any]:
        """Run one complete autonomous ScientistTwo branch: Tier 4A Scout -> Tier 4B Finisher -> Tier 4C Verifier."""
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

        # Tier 4B Finisher
        checkpoint = scout_info["checkpoint"]
        fin_lease = scout_info["finisher_lease_id"]
        fin_key = scout_info["finisher_lease_key"]
        fin_token = scout_info["finisher_fencing_token"]

        finisher = FinisherPodRuntime(
            llm=self.llm,
            leases=self.lease_adapter,
            stats=self.stat_adapter,
            harness=self.harness_client,
            dag=self.dag_adapter,
            bus=self.event_bus,
        )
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

        # Tier 4C Zero-Context Independent Verifier
        bundle = fin_info["bundle"]
        attestation = await self.verifier.audit_and_commit(
            bundle=bundle,
            oracle_lineage_hashes=charter.oracle_lineage_hashes,
            rope_delta_min=charter.rope_delta_min,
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

        return {
            "orchestrator_id": co.orchestrator_id,
            "charter_id": charter.charter_id,
            "topic_id": charter.topic_id,
            "vertical": charter.vertical,
            "stage_ended": "VERIFIER_4C",
            "verdict": attestation.verdict.value,
            "committed_claim_id": attestation.committed_claim_id,
            "committed_dag_epoch": attestation.committed_dag_epoch,
            "effect_mean": round(attestation.sealed_savi.effect_mean, 5),
            "e_value": attestation.sealed_savi.e_value if attestation.sealed_savi.e_value < 1e12 else "inf",
            "manuscript_pdf_hash": bundle.manuscript_pdf_hash,
            "final_artifact_hash": bundle.final_artifact_hash,
            "forked_siblings": fin_info.get("forked_siblings", 0),
            "cost_ncu": round(total_cost, 4),
        }

    async def run_swarm_cycle(
        self,
        custom_direction: str = "",
        max_parallel_per_orchestrator: int | None = None,
    ) -> dict[str, Any]:
        """Run one full Meta-Controller epoch + parallel ScientistTwo branches across all Category Orchestrators."""
        epoch_report = self.gmc.run_control_epoch()
        tasks: list[Any] = []
        for co in list(self.gmc.orchestrators.values()):
            scout_slots, _ = co.target_agent_slots(self.gmc.control_epoch)
            n_agents = scout_slots if max_parallel_per_orchestrator is None else min(scout_slots, max_parallel_per_orchestrator)
            for _ in range(max(1, n_agents)):
                tasks.append(self.run_single_agent_pipeline(co, custom_direction=custom_direction))

        outcomes = await asyncio.gather(*tasks) if tasks else []
        cycle_summary = {
            "control_epoch": epoch_report["control_epoch"],
            "timestamp": time.time(),
            "allocations": epoch_report["allocations"],
            "splits": epoch_report["splits"],
            "branches_executed": len(outcomes),
            "verified_claims": sum(1 for o in outcomes if o.get("verdict") == EpistemicVerdict.VERIFIED_CLAIM.value),
            "falsified_paths": sum(1 for o in outcomes if o.get("verdict") == EpistemicVerdict.FALSIFIED_PATH.value),
            "stalled": sum(1 for o in outcomes if o.get("verdict") == EpistemicVerdict.UNDERDETERMINED_STALLED.value),
            "outcomes": outcomes,
            "dag_summary": self.dag.summary_stats(),
            "elond_state": self.stat_gate.elond.snapshot(),
        }
        self.cycle_history.append(cycle_summary)
        return cycle_summary


class MetaControllerHTTPServer:
    """Live HTTP Control API allowing users and external CV Execution Harnesses to steer & connect to the swarm."""

    def __init__(self, cluster: GAIASwarmCluster, host: str = "127.0.0.1", port: int = 8770):
        self.cluster = cluster
        self.host = host
        self.port = port
        self._runner: Any = None
        self._site: Any = None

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
            body = await req.json()
            co = self.cluster.gmc.spawn_orchestrator(
                vertical=DomainVertical(body["vertical"]),
                topics=body.get("topics", []),
                orchestrator_id=body.get("orchestrator_id"),
                agent_count_mode=body.get("agent_count_mode", "dynamic"),
                fixed_agent_count=int(body.get("fixed_agent_count", 2)),
                max_agents=int(body.get("max_agents", 8)),
                initial_ncu_grant=float(body.get("initial_ncu_grant", 150.0)),
            )
            return web.json_response({"orchestrator_id": co.orchestrator_id, "owned_topics": sorted(co.owned_topics)})

        async def handle_register_harness(req: Any) -> Any:
            body = await req.json()
            info = self.cluster.gmc.register_harness_node(
                harness_id=body["harness_id"],
                endpoint_url=body["endpoint_url"],
                verticals=body.get("verticals", [v.value for v in DomainVertical]),
            )
            if body.get("set_as_primary", True):
                self.cluster.harness_client = RemoteExecutionHarnessClient(body["endpoint_url"])
                self.cluster.verifier.harness = self.cluster.harness_client
            return web.json_response({"registered": True, "harness": info})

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
                        "dag_epoch_commit": c.dag_epoch_commit,
                        "manuscript_pdf_hash": c.manuscript_pdf_hash,
                        "artifact_hash": c.artifact_hash,
                        "statistics": c.statistics,
                    }
                    for c in claims
                ]
            )

        app.router.add_get("/v1/status", handle_status)
        app.router.add_post("/v1/directives", handle_directive)
        app.router.add_post("/v1/orchestrators", handle_spawn_orchestrator)
        app.router.add_post("/v1/harnesses/register", handle_register_harness)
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
