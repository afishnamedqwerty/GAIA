#!/usr/bin/env bash
# =============================================================================
# GAIA Script 2: Autonomous Swarm Research & Meta-Controller Runner
#
# Runs the persistent multi-orchestrator ScientistTwo swarm over the World
# Knowledge DAG with asynchronous human steering, parallel Category Orchestrator
# spin-up, fixed or dynamic compute-budgeted ScientistTwo agent scaling, live
# Meta-Controller HTTP control plane API, separate worker/verifier fleet routing,
# and provenance-fenced canonical VERIFIED_CLAIM promotion.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${GAIA_PYTHON:-python3}"

STATE_DIR="${GAIA_STATE_DIR:-${GAIA_ROOT}/gaia_state}"
SEED_BLOB="${GAIA_BLOB_PATH:-${GAIA_ROOT}/storage_blob}"
CYCLES="1"
DAEMON="0"
CYCLE_INTERVAL_S="5.0"
API_HOST="${GAIA_API_HOST:-127.0.0.1}"
API_PORT="${GAIA_API_PORT:-8770}"
HARNESS_URL="${GAIA_HARNESS_URL:-}"
VERIFIER_URL="${GAIA_VERIFIER_URL:-}"
AUTH_TOKEN="${GAIA_AUTH_TOKEN:-}"
BUDGET_NCU="${GAIA_BUDGET_NCU:-1000.0}"
AGENT_MODE="dynamic"
AGENTS_PER_ORCH="1"
DIRECTION=""
DISCARD_FAILED="0"
REAL_ML_EXECUTOR="${GAIA_REAL_ML_EXECUTOR:-0}"
REAL_FORMAL_EXECUTOR="${GAIA_REAL_FORMAL_EXECUTOR:-0}"
PRODUCTION_STRICT="${GAIA_PRODUCTION_STRICT:-0}"
ALLOW_FIXTURE_MODE="${GAIA_ALLOW_FIXTURE_MODE:-0}"
DRAIN_BRANCHES="1"
STEER_DIRECTIVES=()
MUTE_TOPICS=()
SPAWN_ORCHESTRATORS=()

usage() {
  cat <<'EOF'
Usage: scripts/run_swarm.sh [OPTIONS]

Launch the GAIA ScientistTwo Autonomous Research Swarm & Meta-Controller.

Options:
  --state-dir PATH              Persistent DAG & Lakehouse directory (default: ./gaia_state)
  --seed-blob PATH              Placeholder storage blob used to auto-seed if DAG is empty
                                (default: ./storage_blob)
  --cycles N                    Number of autonomous research cycles (default: 1; ignored with --daemon)
  --daemon                      Run persistently in an autonomous loop with live HTTP Meta-Controller API
  --cycle-interval-s SEC        Pause between cycles in --daemon mode (default: 5.0)
  --api-host HOST               Meta-Controller HTTP API bind host (default: 127.0.0.1)
  --api-port PORT               Meta-Controller HTTP API bind port; 0 disables API (default: 8770)
  --harness-url URL             Remote UNTRUSTED_WORKER Execution Harness URL (e.g., http://127.0.0.1:8765)
  --verifier-url URL            Remote SEALED_VERIFIER Execution Harness URL (e.g., http://127.0.0.1:8766)
  --auth-token TOKEN            Bearer token passed to authenticated remote harnesses
  --budget-ncu NCU              Global compute budget in NCUs per Meta-Controller epoch (default: 1000.0)
  --agent-mode dynamic|fixed    Dynamic compute-budgeted or hardcoded ScientistTwo agent count (default: dynamic)
  --agents-per-orch N           Fixed or max parallel ScientistTwo agents per orchestrator (default: 1)
  --real-ml-executor            Enable real isolated python3 -I ML benchmark executor (MEASURED_REAL)
  --real-formal-executor        Enable real Lean 4 / FormalGen proof checker (FORMAL_CERTIFICATE)
  --production-strict           Disable embedded in-process harness fallback (require enrolled remote pools)
  --allow-fixture-mode          Allow isolated FIXTURE_VERIFIED promotion for simulation runs
                                (default: off — fixtures are blocked from canonical VERIFIED_CLAIM)
  --no-drain-branches           Do not drain durable sibling/major-pivot branch jobs during cycle
  --steer TOPIC[:WEIGHT]        Boost research priority for TOPIC (repeatable, default weight 3.0)
  --mute TOPIC                  Hard-mute TOPIC via governance mask m_v = 0 (repeatable)
  --spawn-orchestrator V:T1,T2  Spin up an additional Category Orchestrator for vertical V & topics T1,T2 (repeatable)
  --direction TEXT              Free-text research direction injected into Scout charters
  --discard-failed              Discard FAIL experiments instead of recording isolated FALSIFIED_PATH nodes
  -h, --help                    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state-dir)
      STATE_DIR="$2"; shift 2 ;;
    --seed-blob)
      SEED_BLOB="$2"; shift 2 ;;
    --cycles)
      CYCLES="$2"; shift 2 ;;
    --daemon)
      DAEMON="1"; shift 1 ;;
    --cycle-interval-s)
      CYCLE_INTERVAL_S="$2"; shift 2 ;;
    --api-host)
      API_HOST="$2"; shift 2 ;;
    --api-port)
      API_PORT="$2"; shift 2 ;;
    --harness-url)
      HARNESS_URL="$2"; shift 2 ;;
    --verifier-url)
      VERIFIER_URL="$2"; shift 2 ;;
    --auth-token)
      AUTH_TOKEN="$2"; shift 2 ;;
    --budget-ncu)
      BUDGET_NCU="$2"; shift 2 ;;
    --agent-mode)
      AGENT_MODE="$2"
      if [[ "${AGENT_MODE}" != "dynamic" && "${AGENT_MODE}" != "fixed" ]]; then
        echo "[GAIA] Error: --agent-mode must be 'dynamic' or 'fixed'." >&2
        exit 2
      fi
      shift 2 ;;
    --agents-per-orch)
      AGENTS_PER_ORCH="$2"; shift 2 ;;
    --real-ml-executor)
      REAL_ML_EXECUTOR="1"; shift 1 ;;
    --real-formal-executor)
      REAL_FORMAL_EXECUTOR="1"; shift 1 ;;
    --production-strict)
      PRODUCTION_STRICT="1"; shift 1 ;;
    --allow-fixture-mode)
      ALLOW_FIXTURE_MODE="1"; shift 1 ;;
    --no-drain-branches)
      DRAIN_BRANCHES="0"; shift 1 ;;
    --steer)
      STEER_DIRECTIVES+=("$2"); shift 2 ;;
    --mute)
      MUTE_TOPICS+=("$2"); shift 2 ;;
    --spawn-orchestrator)
      SPAWN_ORCHESTRATORS+=("$2"); shift 2 ;;
    --direction)
      DIRECTION="$2"; shift 2 ;;
    --discard-failed)
      DISCARD_FAILED="1"; shift 1 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[GAIA] Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[GAIA] Error: '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

join_nl() {
  local IFS=$'\n'
  echo "$*"
}

STEER_NL=""
[[ ${#STEER_DIRECTIVES[@]} -gt 0 ]] && STEER_NL="$(join_nl "${STEER_DIRECTIVES[@]}")"
MUTE_NL=""
[[ ${#MUTE_TOPICS[@]} -gt 0 ]] && MUTE_NL="$(join_nl "${MUTE_TOPICS[@]}")"
SPAWN_NL=""
[[ ${#SPAWN_ORCHESTRATORS[@]} -gt 0 ]] && SPAWN_NL="$(join_nl "${SPAWN_ORCHESTRATORS[@]}")"

export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export GAIA_ARG_STATE_DIR="${STATE_DIR}"
export GAIA_ARG_SEED_BLOB="${SEED_BLOB}"
export GAIA_ARG_CYCLES="${CYCLES}"
export GAIA_ARG_DAEMON="${DAEMON}"
export GAIA_ARG_CYCLE_INTERVAL_S="${CYCLE_INTERVAL_S}"
export GAIA_ARG_API_HOST="${API_HOST}"
export GAIA_ARG_API_PORT="${API_PORT}"
export GAIA_ARG_HARNESS_URL="${HARNESS_URL}"
export GAIA_ARG_VERIFIER_URL="${VERIFIER_URL}"
export GAIA_ARG_AUTH_TOKEN="${AUTH_TOKEN}"
export GAIA_ARG_BUDGET_NCU="${BUDGET_NCU}"
export GAIA_ARG_AGENT_MODE="${AGENT_MODE}"
export GAIA_ARG_AGENTS_PER_ORCH="${AGENTS_PER_ORCH}"
export GAIA_ARG_DIRECTION="${DIRECTION}"
export GAIA_ARG_DISCARD_FAILED="${DISCARD_FAILED}"
export GAIA_ARG_REAL_ML_EXECUTOR="${REAL_ML_EXECUTOR}"
export GAIA_ARG_REAL_FORMAL_EXECUTOR="${REAL_FORMAL_EXECUTOR}"
export GAIA_ARG_PRODUCTION_STRICT="${PRODUCTION_STRICT}"
export GAIA_ARG_ALLOW_FIXTURE_MODE="${ALLOW_FIXTURE_MODE}"
export GAIA_ARG_DRAIN_BRANCHES="${DRAIN_BRANCHES}"
export GAIA_ARG_STEER_NL="${STEER_NL}"
export GAIA_ARG_MUTE_NL="${MUTE_NL}"
export GAIA_ARG_SPAWN_NL="${SPAWN_NL}"

exec "${PYTHON_BIN}" - <<'PYEOF'
import asyncio
import json
import os
import sys
from pathlib import Path

from GAIA_engine.cluster import GAIASwarmCluster, MetaControllerHTTPServer
from GAIA_engine.models import DomainVertical

state_dir = os.environ["GAIA_ARG_STATE_DIR"]
seed_blob = os.environ["GAIA_ARG_SEED_BLOB"]
cycles = int(os.environ["GAIA_ARG_CYCLES"])
daemon = os.environ["GAIA_ARG_DAEMON"] == "1"
cycle_interval_s = float(os.environ["GAIA_ARG_CYCLE_INTERVAL_S"])
api_host = os.environ["GAIA_ARG_API_HOST"]
api_port = int(os.environ["GAIA_ARG_API_PORT"])
harness_url = os.environ["GAIA_ARG_HARNESS_URL"] or None
verifier_url = os.environ["GAIA_ARG_VERIFIER_URL"] or None
auth_token = os.environ["GAIA_ARG_AUTH_TOKEN"]
budget_ncu = float(os.environ["GAIA_ARG_BUDGET_NCU"])
agent_mode = os.environ["GAIA_ARG_AGENT_MODE"]
agents_per_orch = int(os.environ["GAIA_ARG_AGENTS_PER_ORCH"])
direction = os.environ["GAIA_ARG_DIRECTION"]
discard_failed = os.environ["GAIA_ARG_DISCARD_FAILED"] == "1"
real_ml_executor = os.environ["GAIA_ARG_REAL_ML_EXECUTOR"] == "1"
real_formal_executor = os.environ["GAIA_ARG_REAL_FORMAL_EXECUTOR"] == "1"
production_strict = os.environ["GAIA_ARG_PRODUCTION_STRICT"] == "1"
allow_fixture_mode = os.environ["GAIA_ARG_ALLOW_FIXTURE_MODE"] == "1"
drain_branches = os.environ["GAIA_ARG_DRAIN_BRANCHES"] == "1"
steer_list = [s.strip() for s in os.environ["GAIA_ARG_STEER_NL"].splitlines() if s.strip()]
mute_list = [s.strip() for s in os.environ["GAIA_ARG_MUTE_NL"].splitlines() if s.strip()]
spawn_list = [s.strip() for s in os.environ["GAIA_ARG_SPAWN_NL"].splitlines() if s.strip()]


async def main() -> None:
    cluster = GAIASwarmCluster(
        state_dir=state_dir,
        global_epoch_budget_ncu=budget_ncu,
        remote_harness_url=harness_url,
        remote_verifier_url=verifier_url,
        ingest_falsified=not discard_failed,
        allow_fixture_promotion=allow_fixture_mode,
        enable_real_ml_executor=real_ml_executor,
        enable_real_formal_executor=real_formal_executor,
        production_strict=production_strict,
        auth_token=auth_token,
    )

    if cluster.dag.summary_stats()["total_claims"] == 0 and Path(seed_blob).exists():
        seed_res = cluster.ingest_from_blob(
            seed_blob,
            materialize_top_n=2,
            auto_reproduce=real_ml_executor,
            allow_fixture_baseline=allow_fixture_mode,
        )
        print(
            f"[GAIA] Auto-seeded World Knowledge DAG from {seed_blob}: "
            f"{seed_res['ingested_count']} works, {len(seed_res['materialized_baseline_claims'])} baseline claims.",
            file=sys.stderr,
        )

    cluster.gmc.assign_unowned_topics()
    for co in cluster.gmc.orchestrators.values():
        co.agent_count_mode = agent_mode
        co.fixed_agent_count = agents_per_orch
        co.max_agents = max(agents_per_orch, co.max_agents)
        co.allow_fixture_baselines = allow_fixture_mode

    for spec in spawn_list:
        if ":" not in spec:
            raise ValueError(f"Invalid --spawn-orchestrator '{spec}'. Expected VERTICAL:TOPIC1,TOPIC2")
        vert_str, topics_str = spec.split(":", 1)
        topics = [t.strip() for t in topics_str.split(",") if t.strip()]
        co = cluster.gmc.spawn_orchestrator(
            vertical=DomainVertical(vert_str.strip()),
            topics=topics,
            agent_count_mode=agent_mode,
            fixed_agent_count=agents_per_orch,
            max_agents=max(agents_per_orch, 8),
            transfer_ownership=True,
        )
        co.allow_fixture_baselines = allow_fixture_mode
        print(
            f"[GAIA] Spawned parallel orchestrator {co.orchestrator_id} ({co.vertical.value}) -> topics={sorted(co.owned_topics)}",
            file=sys.stderr,
        )

    for steer_spec in steer_list:
        if ":" in steer_spec:
            tid, w_str = steer_spec.split(":", 1)
            weight = float(w_str)
        else:
            tid, weight = steer_spec, 3.0
        res = cluster.gmc.upsert_human_directive(
            target_node_id=tid.strip(),
            boost_weight=weight,
            rationale=direction or "CLI human topic boost",
        )
        print(
            f"[GAIA] Steering boost applied to {tid.strip()} (w={weight}) -> Phi={res['post_push_potential_phi']:.4f}",
            file=sys.stderr,
        )

    for mute_tid in mute_list:
        cluster.gmc.upsert_human_directive(
            target_node_id=mute_tid,
            boost_weight=0.0,
            hard_mute=True,
            rationale="CLI human hard mute",
        )
        print(f"[GAIA] Hard-muted topic {mute_tid} (m_v = 0)", file=sys.stderr)

    api_server = None
    if api_port > 0:
        api_server = MetaControllerHTTPServer(cluster, host=api_host, port=api_port)
        api_url = await api_server.start()
        print(
            f"[GAIA] Meta-Controller HTTP API listening on {api_url} "
            "(POST /v1/directives, /v1/orchestrators, /v1/harnesses/register, /v1/preflight/check, GET /v1/status)",
            file=sys.stderr,
        )

    try:
        if daemon:
            cycle_idx = 0
            while True:
                cycle_idx += 1
                summary = await cluster.run_swarm_cycle(
                    custom_direction=direction,
                    max_parallel_per_orchestrator=agents_per_orch,
                    drain_branch_jobs=drain_branches,
                )
                print(
                    f"[GAIA] Daemon cycle {cycle_idx} (epoch={summary['control_epoch']}): "
                    f"branches={summary['branches_executed']} verified={summary['verified_claims']} "
                    f"fixture_verified={summary['fixture_verified_claims']} "
                    f"falsified={summary['falsified_paths']} blocked={summary['operational_blocked']} "
                    f"stalled={summary['stalled']} dag_claims={summary['dag_summary']['total_claims']}",
                    file=sys.stderr,
                )
                await asyncio.sleep(cycle_interval_s)
        else:
            all_cycles = []
            for _ in range(max(1, cycles)):
                summary = await cluster.run_swarm_cycle(
                    custom_direction=direction,
                    max_parallel_per_orchestrator=agents_per_orch,
                    drain_branch_jobs=drain_branches,
                )
                all_cycles.append(summary)
            output = {
                "cycles_executed": len(all_cycles),
                "latest_cycle": all_cycles[-1] if all_cycles else None,
                "cluster_status": cluster.gmc.cluster_status(),
            }
            print(json.dumps(output, indent=2, default=str))
    except KeyboardInterrupt:
        print("\n[GAIA] Shutting down Meta-Controller Swarm Cluster cleanly...", file=sys.stderr)
    finally:
        if api_server is not None:
            await api_server.stop()


asyncio.run(main())
PYEOF
