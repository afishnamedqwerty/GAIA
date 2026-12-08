#!/usr/bin/env bash
# =============================================================================
# GAIA Script 3: Cross-Vertical Execution Harness Service & Cluster Connector
#
# Runs Subsystem 5 (Cross-Vertical Execution Harness & DSSE Cryptographic
# Attestation Plane) as a standalone HTTP/RPC execution node that verifies its
# 6-canary Epistemic Chaos Suite on startup, registers with the main GAIA
# Meta-Controller Swarm Cluster, and serves signed DSSE experiment executions.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${GAIA_PYTHON:-python3}"

HOST="${GAIA_HARNESS_HOST:-127.0.0.1}"
PORT="${GAIA_HARNESS_PORT:-8765}"
HARNESS_ID="${GAIA_HARNESS_ID:-}"
CLUSTER_URL="${GAIA_CLUSTER_URL:-}"
STATE_DIR="${GAIA_HARNESS_STATE_DIR:-}"
RUN_CHAOS_CANARIES="0"
HEARTBEAT_INTERVAL_S="15.0"

usage() {
  cat <<'EOF'
Usage: scripts/run_harness.sh [OPTIONS]

Launch the GAIA Cross-Vertical Execution Harness (Subsystem 5) and connect it
to the main Meta-Controller Swarm Cluster.

Options:
  --host HOST                  Harness HTTP bind host (default: 127.0.0.1)
  --port PORT                  Harness HTTP bind port (default: 8765)
  --harness-id ID              Unique identifier for this Execution Harness node
  --cluster-url URL            Main Meta-Controller Swarm Cluster URL to register with
                               (e.g., http://127.0.0.1:8770)
  --state-dir PATH             Optional shared GAIA state dir for direct Layer 1 Oracle Independence checks
  --run-chaos-canaries         Execute the 6-canary Epistemic Chaos Verification Suite and exit
  --heartbeat-interval-s SEC   Registration heartbeat interval to --cluster-url (default: 15.0)
  -h, --help                   Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --harness-id)
      HARNESS_ID="$2"; shift 2 ;;
    --cluster-url)
      CLUSTER_URL="$2"; shift 2 ;;
    --state-dir)
      STATE_DIR="$2"; shift 2 ;;
    --run-chaos-canaries)
      RUN_CHAOS_CANARIES="1"; shift 1 ;;
    --heartbeat-interval-s)
      HEARTBEAT_INTERVAL_S="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[GAIA-HARNESS] Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[GAIA-HARNESS] Error: '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export GAIA_ARG_HOST="${HOST}"
export GAIA_ARG_PORT="${PORT}"
export GAIA_ARG_HARNESS_ID="${HARNESS_ID}"
export GAIA_ARG_CLUSTER_URL="${CLUSTER_URL}"
export GAIA_ARG_STATE_DIR="${STATE_DIR}"
export GAIA_ARG_RUN_CHAOS="${RUN_CHAOS_CANARIES}"
export GAIA_ARG_HB_INTERVAL="${HEARTBEAT_INTERVAL_S}"

exec "${PYTHON_BIN}" - <<'PYEOF'
import asyncio
import json
import os
import sys
from pathlib import Path

from GAIA_engine.models import DomainVertical, new_id
from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG
from GAIA_engine.world_DAG.lease_manager import LeaseManager
from CV_execution_harness.gateway import (
    CrossVerticalExecutionHarness,
    HarnessHTTPServer,
    run_epistemic_chaos_canary_suite,
)

host = os.environ["GAIA_ARG_HOST"]
port = int(os.environ["GAIA_ARG_PORT"])
harness_id = os.environ["GAIA_ARG_HARNESS_ID"] or new_id("harness")
cluster_url = os.environ["GAIA_ARG_CLUSTER_URL"] or None
state_dir = os.environ["GAIA_ARG_STATE_DIR"] or None
run_chaos = os.environ["GAIA_ARG_RUN_CHAOS"] == "1"
hb_interval = float(os.environ["GAIA_ARG_HB_INTERVAL"])


async def register_with_cluster(target_url: str, hid: str, endpoint_url: str) -> bool:
    import aiohttp

    url = f"{target_url.rstrip('/')}/v1/harnesses/register"
    payload = {
        "harness_id": hid,
        "endpoint_url": endpoint_url,
        "verticals": [v.value for v in DomainVertical],
        "set_as_primary": True,
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=10) as resp:
                return resp.status == 200
    except Exception:
        return False


async def main() -> None:
    dag = None
    leases = None
    if state_dir:
        db_file = Path(state_dir) / "layer1_epistemic_dag.sqlite"
        if db_file.exists():
            dag = EpistemicDAG(db_file)
            leases = LeaseManager(dag)

    harness = CrossVerticalExecutionHarness(dag=dag, leases=leases, enforce_leases=False)

    if run_chaos:
        report = run_epistemic_chaos_canary_suite(harness)
        print(json.dumps(report, indent=2))
        if not report["all_passed"]:
            sys.exit(1)
        return

    startup_canaries = run_epistemic_chaos_canary_suite(harness)
    if not startup_canaries["all_passed"]:
        print(
            json.dumps({"error": "STARTUP_CHAOS_CANARY_FAILED", "report": startup_canaries}, indent=2),
            file=sys.stderr,
        )
        sys.exit(1)

    server = HarnessHTTPServer(harness, host=host, port=port)
    endpoint_url = await server.start()
    print(
        f"[GAIA-HARNESS] {harness_id} listening on {endpoint_url} "
        f"(chaos canary catch rate: {startup_canaries['catch_rate'] * 100:.1f}%)",
        file=sys.stderr,
    )

    if cluster_url:
        ok = await register_with_cluster(cluster_url, harness_id, endpoint_url)
        print(
            f"[GAIA-HARNESS] Cluster registration at {cluster_url}: {'CONNECTED' if ok else 'PENDING_RETRY'}",
            file=sys.stderr,
        )

    try:
        while True:
            await asyncio.sleep(hb_interval)
            if cluster_url:
                await register_with_cluster(cluster_url, harness_id, endpoint_url)
    except KeyboardInterrupt:
        print("\n[GAIA-HARNESS] Shutting down cleanly...", file=sys.stderr)
    finally:
        await server.stop()


asyncio.run(main())
PYEOF
