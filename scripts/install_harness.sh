#!/usr/bin/env bash
# =============================================================================
# GAIA Vertical-Adapter-Specific Execution Harness Installer
#
# Installs ONLY the standalone GAIA Subsystem 5 package (CV_execution_harness)
# scoped to the operator's chosen vertical adapter(s) — zero LLM, control-plane,
# or DAG code is installed on the worker/verifier machine.
#
# Examples:
#   ./scripts/install_harness.sh --vertical ml --trust-tier UNTRUSTED_WORKER
#   ./scripts/install_harness.sh --vertical formal --trust-tier SEALED_VERIFIER --venv ~/.venvs/gaia-formal
#   ./scripts/install_harness.sh --vertical ml,systems --check --dry-run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HARNESS_PKG_DIR="${GAIA_ROOT}/CV_execution_harness"
PYTHON_BIN="${GAIA_PYTHON:-python3}"

VERTICAL="ml"
TRUST_TIER="UNTRUSTED_WORKER"
VENV_DIR=""
EDITABLE="0"
DRY_RUN="0"
CHECK_ONLY="0"
MANIFEST_OUT=""
HARDWARE_CLASS="cpu-standard"
ACCELERATOR_CLASS="none"

usage() {
  cat <<'EOF'
Usage: scripts/install_harness.sh [OPTIONS]

Install the standalone GAIA Cross-Vertical Execution Harness scoped to a chosen
vertical adapter (with zero imports from other GAIA subsystems).

Options:
  --vertical V[,V2...]     Target vertical adapter(s):
                             ml       -> ML_AI_SYSTEMS (isolated python3 -I ML benchmark)
                             physics  -> PHYSICS_MATERIALS_CHEM (multi-fidelity CV)
                             bio      -> COMP_BIO_WETLAB (offline assay QC & Z'-factor)
                             systems  -> ALGORITHMS_DISTRIBUTED_SYS (latency/throughput/fuzz)
                             formal   -> FORMAL_MATH_PROOFS (Lean 4 / FormalGen proof checker)
                             all      -> All vertical adapters
                           (default: ml)
  --trust-tier TIER        UNTRUSTED_WORKER | SEALED_VERIFIER (default: UNTRUSTED_WORKER)
  --venv PATH              Create/use an isolated virtualenv at PATH for installation
  --editable               Install in editable mode (pip install -e)
  --hardware-class CLS     Hardware profile class (default: cpu-standard)
  --accelerator-class CLS  Accelerator class (e.g., nvidia-h100, none; default: none)
  --manifest-out FILE      Write generated capability_manifest.json to FILE
  --check                  Run vertical-scoped capability & chaos-canary self-check
  --dry-run                Print resolved pip install command, manifest, and launch command without installing
  -h, --help               Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vertical)
      VERTICAL="$2"; shift 2 ;;
    --trust-tier)
      TRUST_TIER="$2"; shift 2 ;;
    --venv)
      VENV_DIR="$2"; shift 2 ;;
    --editable)
      EDITABLE="1"; shift 1 ;;
    --hardware-class)
      HARDWARE_CLASS="$2"; shift 2 ;;
    --accelerator-class)
      ACCELERATOR_CLASS="$2"; shift 2 ;;
    --manifest-out)
      MANIFEST_OUT="$2"; shift 2 ;;
    --check)
      CHECK_ONLY="1"; shift 1 ;;
    --dry-run)
      DRY_RUN="1"; shift 1 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[GAIA-INSTALL] Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[GAIA-INSTALL] Error: '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

if [[ "${TRUST_TIER}" != "UNTRUSTED_WORKER" && "${TRUST_TIER}" != "SEALED_VERIFIER" ]]; then
  echo "[GAIA-INSTALL] Error: --trust-tier must be UNTRUSTED_WORKER or SEALED_VERIFIER." >&2
  exit 2
fi

# Validate vertical aliases and map to pip extras + DomainVertical list + recommended flags
IFS=',' read -ra RAW_VERTS <<< "${VERTICAL}"
EXTRAS=()
EXTRA_FLAGS=()
PROFILE_ID=""

for v in "${RAW_VERTS[@]}"; do
  v_clean="$(echo "${v}" | tr '[:upper:]' '[:lower:]' | xargs)"
  case "${v_clean}" in
    ml|ml_ai_systems)
      EXTRAS+=("ml")
      EXTRA_FLAGS+=("--real-ml-executor")
      [[ -z "${PROFILE_ID}" ]] && PROFILE_ID="ml-python-benchmark"
      ;;
    physics|physics_materials_chem)
      EXTRAS+=("physics")
      [[ -z "${PROFILE_ID}" ]] && PROFILE_ID="physics-sim-cv"
      ;;
    bio|comp_bio_wetlab)
      EXTRAS+=("bio")
      [[ -z "${PROFILE_ID}" ]] && PROFILE_ID="compbio-offline-qc"
      ;;
    systems|algorithms_distributed_sys)
      EXTRAS+=("systems")
      [[ -z "${PROFILE_ID}" ]] && PROFILE_ID="systems-latency-benchmark"
      ;;
    formal|formal_math_proofs)
      EXTRAS+=("formal")
      EXTRA_FLAGS+=("--real-formal-executor")
      [[ -z "${PROFILE_ID}" ]] && PROFILE_ID="lean-formal-checker"
      ;;
    all)
      EXTRAS=("all")
      EXTRA_FLAGS=("--real-ml-executor" "--real-formal-executor")
      PROFILE_ID="multi-vertical-default"
      break
      ;;
    *)
      echo "[GAIA-INSTALL] Error: Unsupported vertical '${v}'. Use ml|physics|bio|systems|formal|all." >&2
      exit 2
      ;;
  esac
done

EXTRAS_JOINED="$(IFS=,; echo "${EXTRAS[*]}")"
PKG_SPEC="${HARNESS_PKG_DIR}[${EXTRAS_JOINED}]"

TARGET_PYTHON="${PYTHON_BIN}"
if [[ -n "${VENV_DIR}" ]]; then
  if [[ "${DRY_RUN}" == "0" && "${CHECK_ONLY}" == "0" ]]; then
    echo "[GAIA-INSTALL] Creating virtualenv at ${VENV_DIR}..." >&2
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
  TARGET_PYTHON="${VENV_DIR}/bin/python"
fi

PIP_CMD=("${TARGET_PYTHON}" -m pip install --no-build-isolation)
[[ "${EDITABLE}" == "1" ]] && PIP_CMD+=(-e)
PIP_CMD+=("${PKG_SPEC}")

LAUNCH_CMD="./scripts/run_harness.sh --verticals ${VERTICAL} --trust-tier ${TRUST_TIER} --capability-profile ${PROFILE_ID} --hardware-class ${HARDWARE_CLASS} --accelerator-class ${ACCELERATOR_CLASS}"
for f in "${EXTRA_FLAGS[@]}"; do
  LAUNCH_CMD+=" ${f}"
done
LAUNCH_CMD+=" --host 0.0.0.0 --port 8765 --advertise-url http://<HOST_IP>:8765 --cluster-url http://<CLUSTER_IP>:8770 --enforce-remote-preflight --production-strict"

if [[ "${DRY_RUN}" == "0" && "${CHECK_ONLY}" == "0" ]]; then
  echo "[GAIA-INSTALL] Installing ${PKG_SPEC}..." >&2
  "${PIP_CMD[@]}"
fi

# Generate capability manifest and run self-check (works in both dry-run/check and post-install modes)
if [[ -d "${GAIA_ROOT}/CV_execution_harness" ]]; then
  export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

CHECK_PYTHON="${PYTHON_BIN}"
[[ -x "${TARGET_PYTHON}" ]] && CHECK_PYTHON="${TARGET_PYTHON}"

MANIFEST_JSON="$("${CHECK_PYTHON}" -m CV_execution_harness.cli \
  --verticals "${VERTICAL}" \
  --trust-tier "${TRUST_TIER}" \
  --capability-profile "${PROFILE_ID}" \
  --hardware-class "${HARDWARE_CLASS}" \
  --accelerator-class "${ACCELERATOR_CLASS}" \
  "${EXTRA_FLAGS[@]}" \
  --print-capability-manifest)"

if [[ -n "${MANIFEST_OUT}" ]]; then
  printf '%s\n' "${MANIFEST_JSON}" > "${MANIFEST_OUT}"
  echo "[GAIA-INSTALL] Wrote capability manifest to ${MANIFEST_OUT}" >&2
fi

CANARY_PASSED="skipped"
if [[ "${CHECK_ONLY}" == "1" || "${DRY_RUN}" == "0" ]]; then
  CANARY_JSON="$("${CHECK_PYTHON}" -m CV_execution_harness.cli \
    --verticals "${VERTICAL}" \
    --trust-tier "${TRUST_TIER}" \
    "${EXTRA_FLAGS[@]}" \
    --run-chaos-canaries)"
  CANARY_PASSED="true"
fi

export GAIA_INST_VERTICAL="${VERTICAL}"
export GAIA_INST_EXTRAS="${EXTRAS_JOINED}"
export GAIA_INST_TRUST_TIER="${TRUST_TIER}"
export GAIA_INST_PROFILE_ID="${PROFILE_ID}"
export GAIA_INST_DRY_RUN="${DRY_RUN}"
export GAIA_INST_CHECK_ONLY="${CHECK_ONLY}"
export GAIA_INST_CANARY_PASSED="${CANARY_PASSED}"
export GAIA_INST_PIP_CMD="${PIP_CMD[*]}"
export GAIA_INST_LAUNCH_CMD="${LAUNCH_CMD}"
export GAIA_INST_MANIFEST="${MANIFEST_JSON}"

"${CHECK_PYTHON}" - <<'PYEOF'
import json, os

out = {
    "status": "DRY_RUN" if os.environ["GAIA_INST_DRY_RUN"] == "1" else ("CHECK_OK" if os.environ["GAIA_INST_CHECK_ONLY"] == "1" else "INSTALLED"),
    "vertical": os.environ["GAIA_INST_VERTICAL"],
    "pip_extras": os.environ["GAIA_INST_EXTRAS"],
    "trust_tier": os.environ["GAIA_INST_TRUST_TIER"],
    "profile_id": os.environ["GAIA_INST_PROFILE_ID"],
    "chaos_canaries_passed": os.environ["GAIA_INST_CANARY_PASSED"] == "true",
    "pip_command": os.environ["GAIA_INST_PIP_CMD"],
    "recommended_launch_command": os.environ["GAIA_INST_LAUNCH_CMD"],
    "capability_manifest": json.loads(os.environ["GAIA_INST_MANIFEST"]),
}
print(json.dumps(out, indent=2))
PYEOF
