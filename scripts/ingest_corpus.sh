#!/usr/bin/env bash
# =============================================================================
# GAIA Script 1: Universal Ingestion Engine (UIE) -> World Knowledge DAG
#
# Instantiates the two-layer World Knowledge DAG from a placeholder storage
# blob corpus and ingests additional external academic corpora / code
# repositories (OpenAlex, S2ORC, arXiv, bioRxiv/PMC, GitHub/Zenodo JSON/JSONL)
# into Layer 0 (streaming batched ingestion) with optional Lazy Frontier
# Materialization into Layer 1.
#
# By default, metadata-only external baselines remain EXTERNAL_UNREPRODUCED
# (never promoted to canonical VERIFIED_CLAIM without real execution).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${GAIA_PYTHON:-python3}"

STATE_DIR="${GAIA_STATE_DIR:-${GAIA_ROOT}/gaia_state}"
BLOB_PATH="${GAIA_BLOB_PATH:-${GAIA_ROOT}/storage_blob}"
ADD_WORK_JSON=""
ORIGIN="OPENALEX"
MATERIALIZE_TOP_N="2"
AUTO_REPRODUCE="0"
ALLOW_FIXTURE_BASELINE="0"
SEARCH_QUERY=""
MATERIALIZE_TOPICS=()

usage() {
  cat <<'EOF'
Usage: scripts/ingest_corpus.sh [OPTIONS]

Ingest scientific corpora and code repositories through the GAIA Universal
Ingestion Engine (UIE) into the two-layer World Knowledge DAG.

Options:
  --state-dir PATH          Persistent directory for Layer 0 lakehouse, CAS, and Layer 1 DAG
                            (default: $GAIA_STATE_DIR or ./gaia_state)
  --blob-path PATH          Path to storage blob file or directory (.jsonl / .json)
                            (default: $GAIA_BLOB_PATH or ./storage_blob)
  --add-work-json JSON|FILE Inline JSON work record (or path to JSON file) to ingest directly
  --origin ORIGIN           Default source origin: OPENALEX | SEMANTIC_SCHOLAR | ARXIV |
                            BIORXIV_PMC | CODE_REPO | AUTONOMOUS_SWARM (default: OPENALEX)
  --materialize-top-n N     Top-N frontier works per topic to materialize into Layer 1 (default: 2)
  --materialize-topic ID    Explicitly materialize a specific topic_id (repeatable)
  --auto-reproduce          Run real isolated baseline reproduction when materializing baselines
  --allow-fixture-baseline  Tag non-reproduced baselines as FIXTURE_VERIFIED (simulation only)
  --search QUERY            Run dual-space semantic search against Layer 0 after ingestion
  -h, --help                Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state-dir)
      STATE_DIR="$2"; shift 2 ;;
    --blob-path)
      BLOB_PATH="$2"; shift 2 ;;
    --add-work-json)
      ADD_WORK_JSON="$2"; shift 2 ;;
    --origin)
      ORIGIN="$2"; shift 2 ;;
    --materialize-top-n)
      MATERIALIZE_TOP_N="$2"; shift 2 ;;
    --materialize-topic)
      MATERIALIZE_TOPICS+=("$2"); shift 2 ;;
    --auto-reproduce)
      AUTO_REPRODUCE="1"; shift 1 ;;
    --allow-fixture-baseline)
      ALLOW_FIXTURE_BASELINE="1"; shift 1 ;;
    --search)
      SEARCH_QUERY="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[GAIA-INGEST] Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[GAIA-INGEST] Error: '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

MAT_TOPICS_JOINED=""
if [[ ${#MATERIALIZE_TOPICS[@]} -gt 0 ]]; then
  MAT_TOPICS_JOINED="$(IFS=,; echo "${MATERIALIZE_TOPICS[*]}")"
fi

export PYTHONPATH="${GAIA_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export GAIA_ARG_STATE_DIR="${STATE_DIR}"
export GAIA_ARG_BLOB_PATH="${BLOB_PATH}"
export GAIA_ARG_ADD_WORK_JSON="${ADD_WORK_JSON}"
export GAIA_ARG_ORIGIN="${ORIGIN}"
export GAIA_ARG_MATERIALIZE_TOP_N="${MATERIALIZE_TOP_N}"
export GAIA_ARG_MATERIALIZE_TOPICS="${MAT_TOPICS_JOINED}"
export GAIA_ARG_AUTO_REPRODUCE="${AUTO_REPRODUCE}"
export GAIA_ARG_ALLOW_FIXTURE_BASELINE="${ALLOW_FIXTURE_BASELINE}"
export GAIA_ARG_SEARCH="${SEARCH_QUERY}"

exec "${PYTHON_BIN}" - <<'PYEOF'
import json
import os
from pathlib import Path

from GAIA_engine.cluster import GAIASwarmCluster
from GAIA_engine.models import SourceOrigin
from GAIA_engine.UIE.connectors import normalize_raw_record

state_dir = os.environ["GAIA_ARG_STATE_DIR"]
blob_path = os.environ["GAIA_ARG_BLOB_PATH"]
add_work_json = os.environ["GAIA_ARG_ADD_WORK_JSON"]
origin = SourceOrigin(os.environ["GAIA_ARG_ORIGIN"])
mat_top_n = int(os.environ["GAIA_ARG_MATERIALIZE_TOP_N"])
mat_topics = [t.strip() for t in os.environ["GAIA_ARG_MATERIALIZE_TOPICS"].split(",") if t.strip()]
auto_reproduce = os.environ["GAIA_ARG_AUTO_REPRODUCE"] == "1"
allow_fixture_baseline = os.environ["GAIA_ARG_ALLOW_FIXTURE_BASELINE"] == "1"
search_query = os.environ["GAIA_ARG_SEARCH"]

cluster = GAIASwarmCluster(
    state_dir=state_dir,
    enable_real_ml_executor=auto_reproduce,
    allow_fixture_promotion=allow_fixture_baseline,
)
reproduce_fn = cluster._measured_baseline_reproduce if auto_reproduce else None
report = {}

if add_work_json:
    maybe_path = Path(add_work_json)
    payload = json.loads(maybe_path.read_text(encoding="utf-8")) if maybe_path.exists() else json.loads(add_work_json)
    records = payload if isinstance(payload, list) else [payload]
    works = [normalize_raw_record(r, default_origin=origin) for r in records]
    batch = cluster.layer0.ingest_stream(works)
    topics = sorted({w.openalex_topic_id for w in works})
    mat_ids = []
    if mat_top_n > 0:
        for tid in topics:
            lifted = cluster.materializer.materialize_frontier(
                tid,
                top_n=mat_top_n,
                auto_reproduce=auto_reproduce,
                allow_fixture_baseline=allow_fixture_baseline,
                reproduce_fn=reproduce_fn,
            )
            mat_ids.extend(c.claim_id for c in lifted)
    report["inline_ingest"] = {**batch, "materialized_claims": mat_ids}
else:
    report["blob_ingest"] = cluster.ingest_from_blob(
        blob_path=blob_path,
        materialize_top_n=mat_top_n,
        auto_reproduce=auto_reproduce,
        allow_fixture_baseline=allow_fixture_baseline,
    )

if mat_topics:
    explicit_mat = {}
    for tid in mat_topics:
        lifted = cluster.materializer.materialize_frontier(
            tid,
            top_n=max(1, mat_top_n),
            auto_reproduce=auto_reproduce,
            allow_fixture_baseline=allow_fixture_baseline,
            reproduce_fn=reproduce_fn,
        )
        explicit_mat[tid] = [c.claim_id for c in lifted]
    report["explicit_materialization"] = explicit_mat

if search_query:
    hits = cluster.layer0.search_dual_space(search_query, top_k=5)
    report["search_results"] = [
        {
            "canonical_work_id": w.canonical_work_id,
            "title": w.title,
            "topic_id": w.openalex_topic_id,
            "vertical": w.vertical.value,
            "score": round(score, 4),
        }
        for w, score in hits
    ]

report["world_dag_summary"] = cluster.dag.summary_stats()
report["layer0_total_works"] = len(cluster.layer0.list_works())
print(json.dumps(report, indent=2))
PYEOF
