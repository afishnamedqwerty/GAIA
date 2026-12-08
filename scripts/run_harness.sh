#!/usr/bin/env bash
# =============================================================================
# GAIA Script 3: Standalone Cross-Vertical Execution Harness Service & Connector
#
# Runs Subsystem 5 (Cross-Vertical Execution Harness & DSSE Cryptographic
# Attestation Plane) on any worker/HPC/verifier machine with ZERO imports from
# GAIA_engine, control_plane, CV_statistical_gating, or scientist_two.
#
# Verifies its 6-canary Epistemic Chaos Suite on startup (using an isolated
# local policy clone to avoid cold-boot deadlocks), registers with the main
# GAIA Meta-Controller Swarm Cluster over HTTP with explicit trust tier,
# advertised URL, supported verticals, and Ed25519 public key, and optionally
# enforces live remote pre-flight lease & Oracle Independence verification.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${GAIA_PYTHON:-python3}"

HOST="${GAIA_HARNESS_HOST:-127.0.0.1}"
PORT="${GAIA_HARNESS_PORT:-8765}"
ADVERTISE_URL="${GAIA_ADVERTISE_URL:-}"
HARNESS_ID="${GAIA_HARNESS_ID:-}"
CLUSTER_URL="${GAIA_CLUSTER_URL:-}"
VERTICALS="${GAIA_VERTICALS:-}"
TRUST_TIER="${GAIA_TRUST_TIER:-UNTRUSTED_WORKER}"
AUTH_TOKEN="${GAIA_AUTH_TOKEN:-}"
REAL_ML_EXECUTOR="${GAIA_REAL_ML_EXECUTOR:-0}"
ENFORCE_REMOTE_PREFLIGHT="${GAIA_ENFORCE_REMOTE_PREFLIGHT:-0}"
RUN_CHAOS_CANARIES="0"
HEARTBEAT_INTERVAL_S="15.0"

usage() {
  cat <<'EOF'
Usage: scripts/run_harness.sh [OPTIONS]

Launch the standalone GAIA Cross-Vertical Execution Harness (Subsystem 5) and
connect it to the main Meta-Controller Swarm Cluster.

Options:
  --host HOST                  Harness HTTP bind host (default: 127.0.0.1)
  --port PORT                  Harness HTTP bind port (default: 8765)
  --advertise-url URL          Routable URL advertised to the cluster (required if --host 0.0.0.0)
  --harness-id ID              Unique identifier for this Execution Harness node
  --cluster-url URL            Main Meta-Controller Swarm Cluster URL to register with
                               (e.g., http://127.0.0.1:8770)
  --verticals V1,V2            Comma-separated supported verticals (default: all)
  --trust-tier TIER            UNTRUSTED_WORKER | SEALED_VERIFIER (default: UNTRUSTED_WORKER)
  --auth-token TOKEN           Bearer token required on /v1/execute and /v1/append_replicates
  --real-ml-executor           Enable real isolated python3 -I ML benchmark executor (MEASURED_REAL)
  --enforce-remote-preflight   Verify lease, fencing token, Oracle Independence & holdout
                               budget against --cluster-url (/v1/preflight/check) per run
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
    --advertise-url)
      ADVERTISE_URL="$2"; shift 2 ;;
    --harness-id)
      HARNESS_ID="$2"; shift 2 ;;
    --cluster-url)
      CLUSTER_URL="$2"; shift 2 ;;
    --verticals)
      VERTICALS="$2"; shift 2 ;;
    --trust-tier)
      TRUST_TIER="$2"; shift 2 ;;
    --auth-token)
      AUTH_TOKEN="$2"; shift 2 ;;
    --real-ml-executor)
      REAL_ML_EXECUTOR="1"; shift 1 ;;
    --enforce-remote-preflight)
      ENFORCE_REMOTE_PREFLIGHT="1"; shift 1 ;;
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

# Support both standalone pip-installed gaia-execution-harness and monorepo checkout
if [[ -d "${GAIA_ROOT}/CV_execution_harness" ]]; then
  export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

CLI_ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --trust-tier "${TRUST_TIER}"
  --heartbeat-interval-s "${HEARTBEAT_INTERVAL_S}"
)
[[ -n "${ADVERTISE_URL}" ]] && CLI_ARGS+=(--advertise-url "${ADVERTISE_URL}")
[[ -n "${HARNESS_ID}" ]] && CLI_ARGS+=(--harness-id "${HARNESS_ID}")
[[ -n "${CLUSTER_URL}" ]] && CLI_ARGS+=(--cluster-url "${CLUSTER_URL}")
[[ -n "${VERTICALS}" ]] && CLI_ARGS+=(--verticals "${VERTICALS}")
[[ -n "${AUTH_TOKEN}" ]] && CLI_ARGS+=(--auth-token "${AUTH_TOKEN}")
[[ "${REAL_ML_EXECUTOR}" == "1" ]] && CLI_ARGS+=(--real-ml-executor)
[[ "${ENFORCE_REMOTE_PREFLIGHT}" == "1" ]] && CLI_ARGS+=(--enforce-remote-preflight)
[[ "${RUN_CHAOS_CANARIES}" == "1" ]] && CLI_ARGS+=(--run-chaos-canaries)

exec "${PYTHON_BIN}" -m CV_execution_harness.cli "${CLI_ARGS[@]}"
