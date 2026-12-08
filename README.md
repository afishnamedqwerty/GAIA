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
| **`PASS` (Measured)** | `VERIFIED_CLAIM` | Exclusively reserved for `MEASURED_REAL` / `MEASURED_EMULATOR` evidence. Signed by Tier 4C Zero-Context Verifier (Ed25519 binding PDF, lockfile, contract, baseline, candidate, observations, and evidence mode), committed atomically into Layer 1 with a transactional outbox entry, and projected idempotently into Layer 0 (`source_origin = AUTONOMOUS_SWARM`, never projecting `REBASING`). |
| **`PASS` (Fixture Mode)** | `FIXTURE_VERIFIED` | Synthetic fixture runs are blocked from canonical `VERIFIED_CLAIM` by default (`FixturePromotionBlockedError`). When `--allow-fixture-mode` is explicitly enabled for simulations, they commit strictly into the isolated `FIXTURE_VERIFIED` namespace. |
| **`FAIL` (Scientific)** | `FALSIFIED_PATH` | Short-circuited before drafting whenever scientific futility or ablation attribution fails. Stored as isolated assumption-scoped negative evidence by default (or discarded with `--discard-failed`), and automatically reopened on `INVALIDATED_BY` assumption cascades. |
| **Operational / Security Incident** | `OPERATIONAL_BLOCKED` | Infrastructure timeouts, `ORACLE_EXHAUSTED`, reproduction divergence breaches, or signature/lineage tampering are isolated as `OPERATIONAL_BLOCKED` — never polluting scientific `FALSIFIED_PATH` negative priors. |
| **`INCONCLUSIVE`** | `OPEN_CONJECTURE` → `UNDERDETERMINED_STALLED` | Iteratively refined via `append_replicates` (unchanged patches) or fresh HMAC `experiment_salt` (edited patches), bounded strictly by `S3-SGHP`'s joint **Hard TTL + Efficiency-Normalized Variance Contraction ($\eta_r$) + Conjugate Normal EVOI** cutoff. |

---

## Formal System Invariants & Second-Order Hazard Controls

GAIA enforces six non-negotiable invariants across all five subsystems:

| ID | Invariant | Mechanism |
| :--- | :--- | :--- |
| **I1** | **Causal & Dominance Acyclicity** | Reachability enforcement inside `SERIALIZABLE` transactions guarantees `DERIVES_FROM ∪ SUPERSEDES` is strictly a DAG at every epoch. |
| **I2** | **Oracle Independence** | Fail-closed materialized transitive closure (`artifact_epistemic_ancestry`) verifies both candidate and baseline artifacts are registered and $\mathcal{A}^*_{\text{ep}}(h) \cap \mathcal{A}^*_{\text{ep}}(\mathcal{O}_c) = \emptyset$ before execution or commit (excluding whitelisted foundational runtimes). |
| **I3** | **Bitemporal Immutability** | Layer 0 records carry valid-time, transaction-time, Iceberg-style `lakehouse_snapshots` watermarks (multi-process consistent), and append-only `entity_merges`; Layer 1 claims bind exclusively to SHA-256 artifact, lockfile, PDF, and observation digests. |
| **I4** | **Fenced Linearizable Ownership** | Durable SQLite WAL leases (`RaftLeaseBackend`-ready) with strict-equality `fencing_token` checks and atomic Finisher → `VERIFIER_AUDIT` lease handoff (`transfer_lease_to_verifier`) — zero verifier lease bypass. |
| **I5** | **Budgeted Holdout Conservation & Warm-Start e-LOND** | Atomic pre-execution debit across SQLite-persisted Thresholdout + Rényi DP Holdout Vault (`Zero-Feedback Confinement`) and warm-start vertical-partitioned e-LOND ($\sum_{k=1}^\infty \gamma_k \le 1$, lowering initial $1/\alpha_{v,1}$ from ~98,000 to ~3,921 without weakening global FDR $\le \alpha_{\text{global}}$). |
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
├── CV_execution_harness/                 # Subsystem 5: Standalone Cross-Vertical Execution Harness package
│   ├── subsystem5.md                     # Technical specification
│   ├── pyproject.toml                    # Standalone package definition (gaia-execution-harness, zero cross-imports)
│   ├── Dockerfile                        # Isolated container image containing ONLY the harness runtime
│   ├── preflight.rego                    # OPA/Rego SPIFFE capability & oracle-independence policy
│   ├── harness.proto                     # ExecutionHarnessService Protobuf v3 contract
│   ├── contracts.py                      # Self-contained wire DTOs, Ed25519 crypto & PreFlightContextProvider
│   ├── security_and_crypto.py            # Pre-flight static/biosecurity gate, HMAC SeedKDF, DSSE Ed25519 attestor
│   ├── vertical_adapters.py              # All 5 vertical adapters + extensible VerticalAdapterV1 SDK
│   ├── gateway.py                        # Execution FSM, Chaos Canary Suite, HTTP server & remote preflight client
│   └── cli.py                            # Standalone gaia-harness CLI entrypoint
│
├── pyproject.toml                        # Monorepo package definition (gaia-research-swarm)
│
├── storage_blob/
│   └── seed_corpus.jsonl                 # Placeholder multi-vertical scientific corpus blob (6 seed works)
├── scripts/
│   ├── ingest_corpus.sh                  # Script 1: Universal Ingestion Engine -> World Knowledge DAG
│   ├── run_swarm.sh                      # Script 2: Autonomous Swarm & Meta-Controller Customization
│   ├── run_harness.sh                    # Script 3: Cross-Vertical Execution Harness Service & Connector
│   └── install_harness.sh                # Vertical-Adapter-Specific Standalone Harness Installer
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
# Instantiate World Knowledge DAG from placeholder storage blob (metadata-only baselines stay EXTERNAL_UNREPRODUCED)
./scripts/ingest_corpus.sh --state-dir ./gaia_state --blob-path ./storage_blob --materialize-top-n 2

# Reproduce ML baselines via isolated python3 -I subprocesses (promotes verified baselines as MEASURED_REAL)
./scripts/ingest_corpus.sh --state-dir ./gaia_state --blob-path ./storage_blob --materialize-top-n 2 --auto-reproduce

# Add an additional corpus file or directory later (streaming ingestion + bitemporal entity resolution)
./scripts/ingest_corpus.sh --state-dir ./gaia_state --blob-path /path/to/new_papers.jsonl --origin ARXIV

# Inject a single inline JSON work record and search Layer 0
./scripts/ingest_corpus.sh \
  --state-dir ./gaia_state \
  --add-work-json '{"title":"Ring-Sparse KV Attention","abstract":"Reduces HBM bandwidth.","authors":["J. Doe"],"pub_year":2026,"vertical":"ML_AI_SYSTEMS","openalex_topic_id":"TOPIC_ML_ATTENTION","doi":"10.48550/arXiv.2605.99999","reported_metrics":{"acc":0.79}}' \
  --search "sparse flash attention"
```

### 2. Launch the Cross-Vertical Execution Harness (`scripts/run_harness.sh`)

Run the 6-canary Epistemic Chaos & Red-Team Verification Suite (isolated from remote preflight to avoid cold-boot deadlocks), or launch separate `UNTRUSTED_WORKER` and air-gapped `SEALED_VERIFIER` harness nodes with distinct per-worker Ed25519 keys, explicit `--advertise-url`, Bearer auth, and `--real-ml-executor`:

```bash
# Run the 6-canary Epistemic Chaos Verification Suite
./scripts/run_harness.sh --run-chaos-canaries

# Machine A (Worker Pool): UNTRUSTED_WORKER executing real isolated python3 -I ML benchmarks
./scripts/run_harness.sh \
  --host 0.0.0.0 \
  --port 8765 \
  --advertise-url http://10.0.1.11:8765 \
  --harness-id worker_gpu_01 \
  --trust-tier UNTRUSTED_WORKER \
  --verticals ML_AI_SYSTEMS \
  --real-ml-executor \
  --auth-token "$GAIA_AUTH_TOKEN" \
  --cluster-url http://<meta-controller-host>:8770 \
  --enforce-remote-preflight

# Machine B (Air-Gapped Verifier Pool): SEALED_VERIFIER holding independent Ed25519 keys & sealed shards
./scripts/run_harness.sh \
  --host 0.0.0.0 \
  --port 8766 \
  --advertise-url http://10.0.2.21:8766 \
  --harness-id verifier_enclave_01 \
  --trust-tier SEALED_VERIFIER \
  --verticals ML_AI_SYSTEMS \
  --real-ml-executor \
  --auth-token "$GAIA_AUTH_TOKEN" \
  --cluster-url http://<meta-controller-host>:8770 \
  --enforce-remote-preflight
```

#### Easy Vertical-Adapter-Specific Install on Separate Worker / HPC / Verifier Machines

`CV_execution_harness` is a **zero-cross-subsystem-import** standalone package (`CV_execution_harness/pyproject.toml`) with per-vertical optional extras (`[ml]`, `[physics]`, `[bio]`, `[systems]`, `[formal]`, `[all]`). Remote machines install ONLY the chosen vertical adapter — never `GAIA_engine`, `control_plane`, `CV_statistical_gating`, or `scientist_two`:

```bash
# Option 1 (Recommended): One-command vertical-specific installer + capability manifest + chaos self-check
./scripts/install_harness.sh --vertical ml --trust-tier UNTRUSTED_WORKER --hardware-class gpu-h100 --accelerator-class nvidia-h100
./scripts/install_harness.sh --vertical formal --trust-tier SEALED_VERIFIER --venv ~/.venvs/gaia-formal
./scripts/install_harness.sh --vertical bio --trust-tier UNTRUSTED_WORKER --check --dry-run

# Option 2: Direct pip install with vertical-specific extras
pip install "./CV_execution_harness[ml]"        # ML & AI Systems isolated subprocess benchmark
pip install "./CV_execution_harness[physics]"   # Physics, Materials & Chemistry multi-fidelity CV
pip install "./CV_execution_harness[bio]"       # Comp-Bio offline assay QC & Z'-factor
pip install "./CV_execution_harness[systems]"   # Algorithms & Distributed Systems benchmarks
pip install "./CV_execution_harness[formal]"    # Formal Math / Lean 4 & FormalGen proof replay
pip install "./CV_execution_harness[all]"       # All vertical adapters

# Launch with secret file & --production-strict (rejects missing preflight, creds, or advertise URL)
gaia-harness --verticals ml --trust-tier UNTRUSTED_WORKER --capability-profile ml-python-benchmark \
  --real-ml-executor --host 0.0.0.0 --port 8765 --advertise-url http://10.0.1.11:8765 \
  --auth-token-file /run/secrets/gaia_harness_token \
  --cluster-url http://<meta-controller-host>:8770 --enforce-remote-preflight --production-strict

# Option 3: Build a minimal per-vertical air-gapped container image
docker build -f CV_execution_harness/Dockerfile \
  --build-arg GAIA_VERTICAL_EXTRA=ml --build-arg GAIA_VERTICALS=ml \
  -t gaia-harness-ml:latest .
docker run --rm -p 8765:8765 -e GAIA_AUTH_TOKEN="$GAIA_AUTH_TOKEN" gaia-harness-ml:latest \
  --host 0.0.0.0 --port 8765 --advertise-url http://10.0.1.11:8765 \
  --trust-tier UNTRUSTED_WORKER --real-ml-executor \
  --cluster-url http://<meta-controller-host>:8770 --enforce-remote-preflight --production-strict
```

### 3. Run the Autonomous Swarm & Meta-Controller (`scripts/run_swarm.sh`)

Run finite research cycles or launch a persistent autonomous research cluster exposing the live Meta-Controller HTTP steering API (`POST /v1/directives`, `/v1/orchestrators`, `/v1/harnesses/register`, `/v1/preflight/check`, `GET /v1/status`):

```bash
# Single steered cycle with real isolated ML executor (strict provenance: only MEASURED_REAL -> VERIFIED_CLAIM)
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --cycles 1 \
  --api-port 0 \
  --agent-mode fixed \
  --agents-per-orch 2 \
  --real-ml-executor \
  --steer TOPIC_ML_ATTENTION:4.0 \
  --direction "Focus on memory-efficient sparse attention and quadratic interaction modeling"

# Multi-vertical simulation run (isolates fixture verticals strictly into FIXTURE_VERIFIED)
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --cycles 1 \
  --agent-mode dynamic \
  --budget-ncu 2000.0 \
  --agents-per-orch 4 \
  --real-ml-executor \
  --allow-fixture-mode \
  --spawn-orchestrator ML_AI_SYSTEMS:TOPIC_ML_ATTENTION \
  --mute TOPIC_ML_QUANTIZATION

# Persistent autonomous daemon routed to separate remote UNTRUSTED_WORKER and SEALED_VERIFIER pools
./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --daemon \
  --cycle-interval-s 10 \
  --api-host 127.0.0.1 \
  --api-port 8770 \
  --harness-url http://10.0.1.11:8765 \
  --verifier-url http://10.0.2.21:8766 \
  --auth-token "$GAIA_AUTH_TOKEN" \
  --real-ml-executor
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
