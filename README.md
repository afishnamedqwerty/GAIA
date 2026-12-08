# GAIA: World-Tree Branchial Autonomous Research Framework

**GAIA** is an autonomous, persistent, multi-vertical scientific research swarm built atop a refactored three-tier **ScientistTwo** (`arXiv:2609.19644`) runtime and coordinated through a shared, bitemporal, cryptographically verified **Two-Layer World Knowledge DAG**.

Multiple **Category Orchestrators** read from the shared World Knowledge DAG under a **Global Meta-Controller**, spawning fixed or dynamically compute-budgeted fleets of ScientistTwo agents (idea generation & evolution, subset/full-set evaluation, causal ablation & dead-weight pruning, claim-grounded LaTeX/PDF manuscript drafting, simulated multi-persona peer review, and scope-guarded meta-review). Every empirical claim passes through an air-gapped **Cross-Vertical Execution Harness** and an anytime-valid **Statistical Gating & Holdout Protection Engine (`S3-SGHP`)** before a **Zero-Context Independent Verifier** cryptographically signs and commits `PASS` discoveries (PDF + locked code + traces) back into both Layer 1 and Layer 0 of the World Knowledge DAG.

---

## Architecture Overview

```mermaid
flowchart TD
    Corpus["External Scientific Corpora & Storage Blob\n(OpenAlex, S2ORC, arXiv, bioRxiv/PMC, GitHub/Zenodo)"]
    UIE["Subsystem 1A: Universal Ingestion Engine (Layer 0)\nBitemporal Entity Resolution · CAS · Dual Embeddings · CSR Graph"]
    L1["Subsystem 1B: Transactional Epistemic DAG (Layer 1)\nACID MVCC · Invariants I1–I6 · Lease & Fencing Plane"]
    GMC["Subsystem 2: Coasean Control Plane\nGlobal Meta-Controller · PPR Potential Field · Spectral Scaling · 3-Tier SDS"]
    CO["Category Orchestrator Fleet\nFixed / Dynamic Agent Budgets · Tier-B PID · SOTA Rebase Triage"]
    S4A["Subsystem 4A: ScientistTwo Scout Pods\n§3.1 Limitation/Seed · Anti-Dedup · §3.2 Baseline & Subset"]
    S4B["Subsystem 4B: ScientistTwo Finisher Pods\n§3.2 Full-Set · §3.3 Trace Evolve · §3.4 LOO Ablations · §3.5 PDF/Review · §3.6 Meta-Review"]
    S4C["Subsystem 4C: Zero-Context Independent Verifier\nAir-Gapped Clean-Room Audit · HSM Ed25519 Attestation"]
    S3["Subsystem 3: S3-SGHP Statistical Gating\nAnytime e-Processes · Partitioned e-LOND · Thresholdout Holdout Vault"]
    S5["Subsystem 5: Cross-Vertical Execution Harness\nSPIFFE Policy Gate · HMAC SeedKDF · 5 Vertical Adapters · DSSE Receipts"]
    User["Human Operators / Steering Directives\nBoost Weights · Mute Masks · Orchestrator Spin-Up"]

    Corpus --> UIE
    UIE -- "Lazy Frontier Materializer (Phi_mat)" --> L1
    User -- "Async Boost / Mute / Spawn" --> GMC
    L1 <--> GMC
    GMC --> CO
    CO --> S4A
    S4A -- "PROMOTE (ScoutCheckpoint)" --> S4B
    S4B -- "ACCEPT (FinisherBundle)" --> S4C
    S4A & S4B & S4C <--> S5
    S4A & S4B & S4C <--> S3
    S4C -- "VERIFIED_CLAIM (PASS) / FALSIFIED_PATH (FAIL)" --> L1
    L1 -- "Autonomous Work Projection (PDF + Code)" --> UIE
```

### Epistemic Lifecycle (`PASS` / `FAIL` / `INCONCLUSIVE`)

| Outcome | Layer 1 Status | Downstream Action |
| :--- | :--- | :--- |
| **`PASS`** | `VERIFIED_CLAIM` | Signed by Tier 4C Zero-Context Verifier (Ed25519), committed atomically into Layer 1 (with `DERIVES_FROM` / `SUPERSEDES` or orthogonal `COMPOSITIONAL_MERGE`), and projected with its hydrated LaTeX, compiled PDF 1.4 manuscript, and pinned code bundle back into Layer 0 (`source_origin = AUTONOMOUS_SWARM`). |
| **`FAIL`** | `FALSIFIED_PATH` | Short-circuited before drafting whenever hard invariants, futility bounds, or ablation attribution fail. Stored as isolated assumption-scoped negative evidence by default (preventing repeated dead ends without poisoning unrelated contexts), or discarded when `--discard-failed` is passed. Reopened automatically if a newer breakthrough invalidates a governing assumption (`INVALIDATED_BY`). |
| **`INCONCLUSIVE`** | `OPEN_CONJECTURE` → `UNDERDETERMINED_STALLED` | Iteratively refined via additional HMAC-seeded replicates or targeted engineering edits until clearing `PASS`/`FAIL`, bounded strictly by `S3-SGHP`'s joint **Hard TTL + Efficiency-Normalized Variance Contraction ($\eta_r$) + Conjugate Normal EVOI** cutoff. |

---

## Formal System Invariants & Second-Order Hazard Controls

GAIA enforces six non-negotiable invariants across all five subsystems:

| ID | Invariant | Mechanism |
| :--- | :--- | :--- |
| **I1** | **Causal & Dominance Acyclicity** | Reachability enforcement inside `SERIALIZABLE` transactions guarantees `DERIVES_FROM ∪ SUPERSEDES` is strictly a DAG at every epoch. |
| **I2** | **Oracle Independence** | Materialized transitive closure (`artifact_epistemic_ancestry`) verifies $\mathcal{A}^*_{\text{ep}}(h_{\text{cand}}) \cap \mathcal{A}^*_{\text{ep}}(\mathcal{O}_c) = \emptyset$ in $\mathcal{O}(1)$ before GPU allocation or commit (excluding whitelisted foundational runtimes). |
| **I3** | **Bitemporal Immutability** | Layer 0 records carry valid-time and transaction-time with append-only `entity_merges`; Layer 1 claims bind exclusively to SHA-256 artifact, span, and lockfile digests. |
| **I4** | **Fenced Linearizable Ownership** | Monotonic Raft-style `fencing_token` watermarks reject split-brain commits from preempted or GC-paused workers (`StaleFencingTokenError`). |
| **I5** | **Budgeted Holdout Conservation** | Dual-counter Thresholdout + Rényi DP Holdout Vault (`ACTIVE_EXACT → ACTIVE_THRESHOLDOUT → ROTATING_PROVISIONING → EXHAUSTED_RETIRED`) prevents adaptive holdout overfitting. |
| **I6** | **Assumption-Scoped Retrieval & Rebase** | Negative-evidence prompts retrieve only `FALSIFIED_PATH` records whose assumptions are subsets of active charter assumptions (capped at 15% / 2,400 tokens); mid-flight SOTA updates use AST-orthogonality triage (`COMPOSITIONAL_MERGE` vs. bounded `HEAD_TO_HEAD_VERIFIER` rebase). |

---

## Repository Structure

```text
GAIA/
├── GAIA_engine/                          # Subsystem 1: UIE & Two-Layer World Knowledge DAG
│   ├── subsystem1.md                     # Technical specification (SPEC-SUBSYS-01-WKDAG)
│   ├── models.py                         # Domain models, Ed25519 crypto, embeddings, footprint overlap
│   ├── cluster.py                        # Unified 5-subsystem cluster coordinator & Meta-Controller HTTP API
│   ├── UIE/
│   │   ├── connectors.py                 # Storage blob connector, AST symbol extractor, span tree builder
│   │   ├── entity_resolution.py          # Bitemporal Entity Resolution Algebra & append-only merge log
│   │   ├── layer0_store.py               # Layer 0 Lakehouse (SQLite WAL), CAS, CSR citation graph
│   │   └── materializer.py               # Lazy Frontier Materializer (Layer 0 -> Layer 1 bridge)
│   └── world_DAG/
│       ├── epistemic_dag.py              # Layer 1 ACID Epistemic DAG, MVCC commit, cascades, retrieval
│       ├── lease_manager.py              # Linearizable Scout/Finisher/Reopen leases & IVF bucket locks
│       ├── schema.sql                    # Production PostgreSQL 17 DDL & invariant triggers
│       └── subsys1.proto                 # Canonical gRPC Protobuf v3 contracts
│
├── control_plane/                        # Subsystem 2: Coasean Control Plane
│   ├── subsystem2.md                     # Technical specification
│   ├── control_plane.sql                 # PostgreSQL control plane tables
│   ├── control_plane.proto               # Meta-Controller, SDS, and Orchestrator gRPC contracts
│   ├── meta_controller/
│   │   ├── credit_ledger.py              # Double-entry NCU Credit & Quota Ledger + HumanDirectives
│   │   ├── potential_field.py            # Dynamic Forward-Push PPR & Priority Potential Field Phi(v, t)
│   │   └── meta_controller.py            # Global Meta-Controller, NIG Thompson Sampling, fleet management
│   ├── category_orchestrators/
│   │   └── orchestrator.py               # Category Orchestrator actors, Tier-B Anti-Windup PID, SOTA triage
│   ├── elastic_scaling_rule/
│   │   └── scaling_engine.py             # Load metric L_j(t), hysteresis FSM, Shi-Malik spectral bisection
│   └── anti_duplication_engine/
│       └── sds.py                        # 3-Tier Semantic Anti-Duplication Service (IVF lock + Ring Buffer)
│
├── CV_statistical_gating/                # Subsystem 3: S3-SGHP Statistical Gating Engine
│   ├── subsystem3.md                     # Technical specification
│   ├── eprocesses.py                     # 4 e-process families (log-space) + Running-Intersection CS
│   ├── vertical_adapters.py              # ML, Physics Control Variates, Bio Z'-factor, Systems, Formal Math
│   ├── elond_and_holdout.py              # Starvation-proof Vertical-Partitioned e-LOND & Holdout Vault
│   ├── decision_engine.py                # Ablation attribution/pruning, Pareto, EVOI termination, signing
│   ├── s3_sghp.sql                       # PostgreSQL persistence schema
│   └── s3_sghp.proto                     # gRPC wire contracts
│
├── scientist_two/                        # Subsystem 4: Refactored ScientistTwo Autonomous Runtime
│   ├── subsystem4.md                     # Technical specification
│   ├── types_and_guards.py               # Wire models, FencingLeaseGuard, BudgetLedger, ContextBudgetPacker, CCR
│   ├── manuscript_compiler.py            # Zero-hallucination LaTeX macro hydrator & PDF 1.4 renderer
│   ├── llm_router.py                     # Offline autonomous research router + OpenAI-compatible HTTP router
│   ├── runtime.py                        # Tier 4A Scout, Tier 4B Finisher, Tier 4C Zero-Context Verifier
│   └── adapters.py                       # Cross-subsystem client adapters bridging Subsystems 1, 2, 3, and 5
│
├── CV_execution_harness/                 # Subsystem 5: Cross-Vertical Execution Harness
│   ├── subsystem5.md                     # Technical specification
│   ├── preflight.rego                    # OPA/Rego SPIFFE capability & oracle-independence policy
│   ├── harness.proto                     # ExecutionHarnessService Protobuf v3 contract
│   ├── security_and_crypto.py            # Pre-flight static/biosecurity gate, HMAC SeedKDF, DSSE Ed25519 attestor
│   ├── vertical_adapters.py              # All 5 vertical adapters + extensible VerticalAdapterV1 SDK
│   └── gateway.py                        # Execution FSM, Chaos Canary Suite, HTTP server & remote client
│
├── storage_blob/
│   └── seed_corpus.jsonl                 # Placeholder multi-vertical scientific corpus blob (6 seed works)
├── scripts/
│   ├── ingest_corpus.sh                  # Script 1: Universal Ingestion Engine -> World Knowledge DAG
│   ├── run_swarm.sh                      # Script 2: Autonomous Swarm & Meta-Controller Customization
│   └── run_harness.sh                    # Script 3: Cross-Vertical Execution Harness Service & Connector
└── tests/
    └── test_gaia_framework.py            # End-to-end & invariant verification suite
```

---

## Prerequisites & Environment Setup

- **OS / Shell:** Linux or macOS with `bash` 4+
- **Python:** 3.10+ with `numpy`, `cryptography`, `aiohttp`, and `pytest`

### Optional Live LLM Backend Configuration

By default, GAIA runs fully autonomously out of the box using `AutonomousResearchLLMRouter` (zero external network or API keys required). To route ScientistTwo's `MODEL_TIER_FAST` and `MODEL_TIER_CODING` agents to a live Gemini, vLLM, or OpenAI-compatible inference endpoint, export:

```bash
export GAIA_LLM_API_URL="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
export GAIA_LLM_API_KEY="your-api-key"
export GAIA_MODEL_FAST="gemini-2.5-flash"
export GAIA_MODEL_CODING="gemini-2.5-pro"
```

---

## Quickstart: Using the Three Main Bash Scripts

All three entrypoints live in `scripts/` as executable Bash scripts (`--help` prints full flag documentation for each).

### 1. Ingest Corpora into the World Knowledge DAG (`scripts/ingest_corpus.sh`)

Instantiate the two-layer World Knowledge DAG from the placeholder corpus blob (`storage_blob/seed_corpus.jsonl`), add new external JSON/JSONL corpora, or run dual-space semantic search over Layer 0:

```bash
# Instantiate World Knowledge DAG from placeholder storage blob and materialize top-2 baselines per topic
./scripts/ingest_corpus.sh --state-dir ./gaia_state --blob-path ./storage_blob --materialize-top-n 2

# Add an additional corpus file or directory later (bitemporal entity resolution deduplicates automatically)
./scripts/ingest_corpus.sh --state-dir ./gaia_state --blob-path /path/to/new_papers.jsonl --origin ARXIV

# Inject a single inline JSON work record and search Layer 0
./scripts/ingest_corpus.sh \
  --state-dir ./gaia_state \
  --add-work-json '{"title":"Ring-Sparse KV Attention","abstract":"Reduces HBM bandwidth.","authors":["J. Doe"],"pub_year":2026,"vertical":"ML_AI_SYSTEMS","openalex_topic_id":"TOPIC_ML_ATTENTION","doi":"10.48550/arXiv.2605.99999","reported_metrics":{"acc":0.79}}' \
  --search "sparse flash attention"
```

### 2. Launch the Cross-Vertical Execution Harness (`scripts/run_harness.sh`)

Run the 6-canary Epistemic Chaos & Red-Team Verification Suite (verifying 100% detection of ML leakage, NaN/nondeterminism, physics energy drift, dual-use biosecurity toxins, bad wet-lab plate $Z'$, systems data races/fuzz failures, and Lean 4 custom axioms/statement tampering), or launch a standalone Execution Harness node that registers with the Meta-Controller cluster:

```bash
# Run the 6-canary Epistemic Chaos Verification Suite
./scripts/run_harness.sh --run-chaos-canaries

# Start a standalone CV Execution Harness HTTP/RPC node connected to the Meta-Controller cluster
./scripts/run_harness.sh \
  --host 127.0.0.1 \
  --port 8765 \
  --harness-id harness_gpu_01 \
  --cluster-url http://127.0.0.1:8770 \
  --state-dir ./gaia_state
```

### 3. Run the Autonomous Swarm & Meta-Controller (`scripts/run_swarm.sh`)

Run finite research cycles or launch a persistent autonomous research cluster exposing the live Meta-Controller HTTP steering API:

```bash
# Single steered cycle with fixed agent count per orchestrator (clean JSON output on stdout)
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --cycles 1 \
  --api-port 0 \
  --agent-mode fixed \
  --agents-per-orch 2 \
  --steer TOPIC_ML_ATTENTION:4.0 \
  --direction "Focus on memory-efficient sparse attention and formal martingale bounds"

# Spin up extra parallel Category Orchestrators with dynamic compute-budgeted agent scaling
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --cycles 2 \
  --agent-mode dynamic \
  --budget-ncu 2000.0 \
  --agents-per-orch 4 \
  --spawn-orchestrator ML_AI_SYSTEMS:TOPIC_ML_ATTENTION \
  --spawn-orchestrator PHYSICS_MATERIALS_CHEM:TOPIC_PHYS_ELECTROLYTES \
  --mute TOPIC_ML_QUANTIZATION

# Persistent autonomous daemon connected to the standalone Execution Harness on port 8765
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --daemon \
  --cycle-interval-s 10 \
  --api-host 127.0.0.1 \
  --api-port 8770 \
  --harness-url http://127.0.0.1:8765
```

---

## Live Meta-Controller HTTP Steering API

When `scripts/run_swarm.sh` runs with `--api-port 8770` (enabled by default in `--daemon` mode), human operators and external harnesses can interact with the running cluster without interrupting active ScientistTwo pods:

```bash
# Inspect live cluster status, orchestrator heartbeats, e-LOND state, and DAG metrics
curl -s http://127.0.0.1:8770/v1/status | jq

# Boost or hard-mute a research topic asynchronously via Forward-Push PPR
curl -s -X POST http://127.0.0.1:8770/v1/directives \
  -H "Content-Type: application/json" \
  -d '{"target_node_id": "TOPIC_PHYS_ELECTROLYTES", "boost_weight": 6.0, "rationale": "Prioritize solid-state battery electrolytes"}'

# Spin up an additional parallel Category Orchestrator at runtime
curl -s -X POST http://127.0.0.1:8770/v1/orchestrators \
  -H "Content-Type: application/json" \
  -d '{"vertical": "FORMAL_MATH_PROOFS", "topics": ["TOPIC_MATH_MARTINGALES"], "agent_count_mode": "dynamic", "max_agents": 4}'

# Query verified claims (including compiled PDF & code artifact SHA-256 hashes)
curl -s "http://127.0.0.1:8770/v1/dag/claims?status=VERIFIED_CLAIM" | jq
```

---

## Running the Verification Suite

Execute the full test suite covering all five subsystems, formal invariants (I1–I6), Monte Carlo anytime-valid peeking validity, multi-fidelity surrogate bias cancellation, starvation-proof e-LOND, Holdout Vault exhaustion, zero-hallucination PDF compilation, the 6-canary Epistemic Chaos Suite, remote HTTP harness-to-cluster execution, and all three Bash scripts:

```bash
pytest -v tests/test_gaia_framework.py
```
