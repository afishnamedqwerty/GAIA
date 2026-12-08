#!/usr/bin/env bash
# =============================================================================
# GAIA Script 3: Standalone Cross-Vertical Execution Harness Service & Connector
#
# Runs Subsystem 5 (Cross-Vertical Execution Harness & DSSE Cryptographic
# Attestation Plane) on any worker/HPC/verifier machine with ZERO imports from
# GAIA_engine, control_plane, CV_statistical_gating, or scientist_two.
#
# Supports vertical-scoped deployment (ml|physics|bio|systems|formal|all),
# explicit capability profiles, secret file / env-var credentials (avoiding raw
# argv secrets), and --production-strict startup validation.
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
CAPABILITY_PROFILE="${GAIA_CAPABILITY_PROFILE:-}"
PROFILE_VERSION="${GAIA_PROFILE_VERSION:-1}"
HARDWARE_CLASS="${GAIA_HARDWARE_CLASS:-cpu-standard}"
ACCELERATOR_CLASS="${GAIA_ACCELERATOR_CLASS:-none}"
ISOLATION_CLASS="${GAIA_ISOLATION_CLASS:-python-isolated-subprocess}"
MEMORY_MIB="${GAIA_MEMORY_MIB:-4096}"
CPU_CORES="${GAIA_CPU_CORES:-4}"
MAX_CONCURRENCY="${GAIA_MAX_CONCURRENCY:-4}"
DATA_POLICY_ID="${GAIA_DATA_POLICY_ID:-public-benchmark-v1}"
AUTH_TOKEN="${GAIA_AUTH_TOKEN:-}"
AUTH_TOKEN_FILE="${GAIA_AUTH_TOKEN_FILE:-}"
REAL_ML_EXECUTOR="${GAIA_REAL_ML_EXECUTOR:-0}"
REAL_FORMAL_EXECUTOR="${GAIA_REAL_FORMAL_EXECUTOR:-0}"
ENFORCE_REMOTE_PREFLIGHT="${GAIA_ENFORCE_REMOTE_PREFLIGHT:-0}"
PRODUCTION_STRICT="${GAIA_PRODUCTION_STRICT:-0}"
RUN_CHAOS_CANARIES="0"
PRINT_MANIFEST="0"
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
  --verticals V1,V2            Supported verticals or aliases: ml,physics,bio,systems,formal,all
  --trust-tier TIER            UNTRUSTED_WORKER | SEALED_VERIFIER (default: UNTRUSTED_WORKER)
  --capability-profile ID      Explicit enrolled capability profile ID
  --profile-version N          Capability profile version (default: 1)
  --hardware-class CLS         Hardware class (e.g., gpu-h100, cpu-standard)
  --accelerator-class CLS      Accelerator class (e.g., nvidia-h100, none)
  --isolation-class CLS        Isolation class (default: python-isolated-subprocess)
  --memory-mib N               Available memory envelope in MiB (default: 4096)
  --cpu-cores N                Available CPU cores (default: 4)
  --max-concurrency N          Max concurrent executions (default: 4)
  --data-policy-id ID          Approved data access policy ID (default: public-benchmark-v1)
  --auth-token-file PATH       Path to secret file containing Bearer auth token (recommended)
  --auth-token TOKEN           Bearer token (prefer --auth-token-file or GAIA_AUTH_TOKEN env var)
  --real-ml-executor           Enable real isolated python3 -I ML benchmark executor (MEASURED_REAL)
  --real-formal-executor       Enable real Lean 4 / FormalGen proof checker (FORMAL_CERTIFICATE)
  --enforce-remote-preflight   Verify lease, fencing token, Oracle Independence & holdout remotely
  --production-strict          Fail closed at startup if remote preflight, credentials, or advertise URL missing
  --run-chaos-canaries         Execute the 6-canary Epistemic Chaos Verification Suite and exit
  --print-capability-manifest  Print JSON capability manifest for chosen vertical(s) and exit
  --heartbeat-interval-s SEC   Registration heartbeat interval to --cluster-url (default: 15.0)
  -h, --help                   Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --advertise-url) ADVERTISE_URL="$2"; shift 2 ;;
    --harness-id) HARNESS_ID="$2"; shift 2 ;;
    --cluster-url) CLUSTER_URL="$2"; shift 2 ;;
    --verticals|--vertical) VERTICALS="$2"; shift 2 ;;
    --trust-tier) TRUST_TIER="$2"; shift 2 ;;
    --capability-profile) CAPABILITY_PROFILE="$2"; shift 2 ;;
    --profile-version) PROFILE_VERSION="$2"; shift 2 ;;
    --hardware-class) HARDWARE_CLASS="$2"; shift 2 ;;
    --accelerator-class) ACCELERATOR_CLASS="$2"; shift 2 ;;
    --isolation-class) ISOLATION_CLASS="$2"; shift 2 ;;
    --memory-mib) MEMORY_MIB="$2"; shift 2 ;;
    --cpu-cores) CPU_CORES="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
    --data-policy-id) DATA_POLICY_ID="$2"; shift 2 ;;
    --auth-token-file) AUTH_TOKEN_FILE="$2"; shift 2 ;;
    --auth-token) AUTH_TOKEN="$2"; shift 2 ;;
    --real-ml-executor) REAL_ML_EXECUTOR="1"; shift 1 ;;
    --real-formal-executor) REAL_FORMAL_EXECUTOR="1"; shift 1 ;;
    --enforce-remote-preflight) ENFORCE_REMOTE_PREFLIGHT="1"; shift 1 ;;
    --production-strict) PRODUCTION_STRICT="1"; shift 1 ;;
    --run-chaos-canaries) RUN_CHAOS_CANARIES="1"; shift 1 ;;
    --print-capability-manifest) PRINT_MANIFEST="1"; shift 1 ;;
    --heartbeat-interval-s) HEARTBEAT_INTERVAL_S="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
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

if [[ -d "${GAIA_ROOT}/CV_execution_harness" ]]; then
  export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

# Pass token via environment variable rather than process argv whenever possible
if [[ -n "${AUTH_TOKEN}" && -z "${AUTH_TOKEN_FILE}" ]]; then
  export GAIA_AUTH_TOKEN="${AUTH_TOKEN}"
fi

CLI_ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --trust-tier "${TRUST_TIER}"
  --profile-version "${PROFILE_VERSION}"
  --hardware-class "${HARDWARE_CLASS}"
  --accelerator-class "${ACCELERATOR_CLASS}"
  --isolation-class "${ISOLATION_CLASS}"
  --memory-mib "${MEMORY_MIB}"
  --cpu-cores "${CPU_CORES}"
  --max-concurrency "${MAX_CONCURRENCY}"
  --data-policy-id "${DATA_POLICY_ID}"
  --heartbeat-interval-s "${HEARTBEAT_INTERVAL_S}"
)
[[ -n "${ADVERTISE_URL}" ]] && CLI_ARGS+=(--advertise-url "${ADVERTISE_URL}")
[[ -n "${HARNESS_ID}" ]] && CLI_ARGS+=(--harness-id "${HARNESS_ID}")
[[ -n "${CLUSTER_URL}" ]] && CLI_ARGS+=(--cluster-url "${CLUSTER_URL}")
[[ -n "${VERTICALS}" ]] && CLI_ARGS+=(--verticals "${VERTICALS}")
[[ -n "${CAPABILITY_PROFILE}" ]] && CLI_ARGS+=(--capability-profile "${CAPABILITY_PROFILE}")
[[ -n "${AUTH_TOKEN_FILE}" ]] && CLI_ARGS+=(--auth-token-file "${AUTH_TOKEN_FILE}")
[[ "${REAL_ML_EXECUTOR}" == "1" ]] && CLI_ARGS+=(--real-ml-executor)
[[ "${REAL_FORMAL_EXECUTOR}" == "1" ]] && CLI_ARGS+=(--real-formal-executor)
[[ "${ENFORCE_REMOTE_PREFLIGHT}" == "1" ]] && CLI_ARGS+=(--enforce-remote-preflight)
[[ "${PRODUCTION_STRICT}" == "1" ]] && CLI_ARGS+=(--production-strict)
[[ "${RUN_CHAOS_CANARIES}" == "1" ]] && CLI_ARGS+=(--run-chaos-canaries)
[[ "${PRINT_MANIFEST}" == "1" ]] && CLI_ARGS+=(--print-capability-manifest)

exec "${PYTHON_BIN}" -m CV_execution_harness.cli "${CLI_ARGS[@]}"
