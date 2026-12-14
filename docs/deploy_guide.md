Analyzed potential_field.py:L1-160
Analyzed meta_controller.py:L400-520
Analyzed orchestrator.py:L35-105
Analyzed lease_manager.py:L1-160
Analyzed lease_manager.py:L260-360
Analyzed potential_field.py:L250-344

Below is a dense, implementation-level technical walkthrough of all 7 operational stages for interacting with the GAIA **Global Meta-Controller**, steering topic priorities, spawning parallel **Category Orchestrators**, and routing **ScientistTwo** workloads across standalone **Cross-Vertical (`CV_execution_harness`)** worker and sealed-verifier nodes.

---

### 1. Seeding & Streaming Ingestion into the Two-Layer World Knowledge DAG (Layer 0 → Layer 1)

**Entrypoint:** [ingest_corpus.sh](file:///home/outrun/projects/GAIA/scripts/ingest_corpus.sh) → [GAIASwarmCluster.ingest_from_blob](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py#L302-L353) → [Layer0Lakehouse.ingest_stream](file:///home/outrun/projects/GAIA/GAIA_engine/UIE/layer0_store.py) & [LazyFrontierMaterializer.materialize_frontier](file:///home/outrun/projects/GAIA/GAIA_engine/UIE/materializer.py).

```bash
./scripts/ingest_corpus.sh \
  --state-dir ./gaia_state \
  --blob-path ./storage_blob \
  --materialize-top-n 2 \
  --auto-reproduce
```

#### Internal Execution Path & Data Mechanics
1. **Streaming Partitioned Normalization:** `StorageBlobConnector.iter_work_records()` streams `.json`/`.jsonl` records lazily in `batch_size=250` chunks into `Layer0Lakehouse.ingest_stream(...)`. Each record is normalized into a `WorkRecord` with deterministic SHA-256 span IDs (`compute_span_id(work_content_digest | parser_oci_digest | section_path | byte_start | byte_end)`), AST symbol extraction (`RepoSnapshot.merkle_digest`), and dual 768-D L2-normalized embeddings (`bib_vec`, `code_mech_vec`).
2. **Bitemporal Entity Resolution (Invariant I3):** [entity_resolution.py](file:///home/outrun/projects/GAIA/GAIA_engine/UIE/entity_resolution.py) deduplicates exact identifiers (`doi`, `openalex_id`, `s2_corpus_id`, `pmcid`) while preserving versioned works (e.g., `arXiv:2509.11111v1` vs `v2` share `work_family_id` with distinct `canonical_work_id`s). All merges append immutably to `entity_merges` with `(valid_from, valid_to, tx_from, tx_to)`.
3. **Multi-Process Snapshot Consistency:** Every committed Layer 0 write appends a monotonic snapshot row to SQLite WAL table `lakehouse_snapshots`. Every read path (`list_works`, `get_work`, `search_dual_space`) calls `_sync_if_stale()` to reload new snapshots automatically—so concurrent ingestion processes are immediately visible to an already-running Meta-Controller cluster without restart.
4. **Lazy Frontier Materialization & Baseline Provenance Fence:**
   - For each discovered `openalex_topic_id`, `LazyFrontierMaterializer.materialize_frontier(...)` registers an immutable `TopicCluster` + `TopicRevision(revision=1, admission_state=APPROVED)`, registers an `EvaluationContract` (including its `oracle_root_artifact_hashes` as non-foundational `DATASET_SHARD` roots in `artifact_epistemic_ancestry`), and inserts a baseline `ClaimRecord`.
   - **Strict provenance default:** With `--auto-reproduce` omitted, metadata-only literature works remain `EpistemicStatus.EXTERNAL_UNREPRODUCED` (never elevated to `VERIFIED_CLAIM`). With `--auto-reproduce`, `GAIASwarmCluster._measured_baseline_reproduce` executes 3 deterministic `SeedKDF("BASELINE_REPRO", idx)` replicates on the measured adapter (e.g., `RealPythonMLBenchmarkAdapter` via isolated `python3 -I` subprocesses), signs the reproduction with the Tier 4C Ed25519 key, and promotes only verified baselines to `VERIFIED_CLAIM` with `evidence_mode=MEASURED_REAL`. Passing `--allow-fixture-baseline` tags non-reproduced simulation baselines strictly into the isolated `FIXTURE_VERIFIED` namespace.

---

### 2. Persistent Meta-Controller Startup, Durable State & Control-Plane API

**Entrypoint:** [run_swarm.sh](file:///home/outrun/projects/GAIA/scripts/run_swarm.sh) → [GAIASwarmCluster](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py#L143-L290) + [MetaControllerHTTPServer](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py#L800-L989).

```bash
export GAIA_AUTH_TOKEN="your-shared-cluster-secret"

./scripts/run_swarm.sh \
  --state-dir ./gaia_state \
  --daemon \
  --cycle-interval-s 10 \
  --api-host 0.0.0.0 \
  --api-port 8770 \
  --budget-ncu 2000.0 \
  --agent-mode dynamic \
  --agents-per-orch 4 \
  --real-ml-executor \
  --real-formal-executor \
  --production-strict
```

#### Durable Persistence Topology (`./gaia_state/`)
All control-plane, DAG, lease, and statistical state is backed by SQLite WAL (`PRAGMA journal_mode=WAL`, `BEGIN IMMEDIATE` serialization, `timeout=30.0`) inside `layer1_epistemic_dag.sqlite` plus content-addressed storage (`layer0/cas/`):

| Subsystem | SQLite Tables Persisted | Purpose |
| :--- | :--- | :--- |
| **Layer 1 DAG** | `topic_clusters`, `topic_revisions`, `research_programs`, `artifacts`, `artifact_direct_parents`, `artifact_epistemic_ancestry`, `evaluation_contracts`, `claims`, `experiment_runs`, `dag_edges`, `dag_epoch_seq_state`, `dag_epoch_outbox`, `durable_jobs`, `branch_checkpoints`, `capacity_reservations` | ACID epistemic state, exact O(1) oracle-lineage closure (I2), unbounded cycle check (I1), transactional outbox, crash resumability, and fleet capacity slots. |
| **Lease Plane** | `lease_revision_seq`, `active_leases`, `revoked_lease_tokens`, `lease_fencing_watermarks`, `sds_bucket_locks` | Linearizable Raft-aligned (`RaftLeaseBackend`) Scout/Finisher/Verifier leases with monotonic `mod_revision` fencing tokens (I4). |
| **Control Plane** | `cp_meta_state`, `cp_human_directives`, `cp_orchestrator_registry`, `cp_credit_ledger_entries` | Control/topology epochs, human directives, orchestrator ownership & NIG posteriors, double-entry NCU credit ledger (`GLOBAL_POOL` initialized to `1,000,000` NCU). |
| **S3-SGHP Stats** | `s3_fdr_vertical_ledgers`, `s3_holdout_shard_budgets`, `s3_holdout_reservations`, `s3_disclosure_events`, `s3_eprocess_checkpoints`, `s3_gate_verdict_audit_log` | Single serialized e-LOND test index authority ($k_v, R_v$), single transactional holdout reservation/debit ledger, and signed verdict audit trail (I5). |
| **FormalGen** | `formal_mechanisms`, `formal_compositions`, `proof_obligations`, `proof_certificates`, `prediction_links` | Immutable typed mechanisms, port-compatibility witnesses, Lean proof certificates, and separated empirical prediction links. |

#### `--production-strict` Enforcement & API Authentication
- Every mutating endpoint (`POST /v1/directives`, `/v1/orchestrators`, `/v1/harnesses/register`, `/v1/preflight/check`) checks `Authorization: Bearer <GAIA_AUTH_TOKEN>` via `_check_auth(req)` (returning HTTP `401 {"error": "UNAUTHORIZED"}` on mismatch).
- When `production_strict=True`, [GAIASwarmCluster](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py#L191-L260) refuses to register `inproc://worker` or `inproc://verifier` embedded harnesses, and `FleetRoutingHarnessClient._resolve_target(...)` raises `CapabilityMismatchError("WAITING_FOR_CAPABILITY: ...")` rather than silently downgrading to an embedded harness or fixture adapter.

---

### 3. Vertical-Adapter-Specific Harness Installation, Capability Enrollment & Trust-Tier Separation

**Entrypoints:** [install_harness.sh](file:///home/outrun/projects/GAIA/scripts/install_harness.sh), [pyproject.toml](file:///home/outrun/projects/GAIA/CV_execution_harness/pyproject.toml), [Dockerfile](file:///home/outrun/projects/GAIA/CV_execution_harness/Dockerfile), [run_harness.sh](file:///home/outrun/projects/GAIA/scripts/run_harness.sh), [cli.py](file:///home/outrun/projects/GAIA/CV_execution_harness/cli.py).

`CV_execution_harness/` maintains **zero Python imports** from `GAIA_engine`, `control_plane`, `CV_statistical_gating`, or `scientist_two` (enforced by AST scan in `test_subsystem5_zero_cross_subsystem_imports`). Its only runtime dependencies are `aiohttp`, `cryptography`, and `numpy`.

#### Vertical Extras & One-Command Install
`install_harness.sh` resolves vertical aliases (`ml`, `physics`, `bio`, `systems`, `formal`, `all`) against `VERTICAL_ADAPTER_CATALOG` ([contracts.py](file:///home/outrun/projects/GAIA/CV_execution_harness/contracts.py#L48-L108)), installs `CV_execution_harness[<extra>]`, generates a JSON capability manifest, runs the local chaos-canary suite, and outputs the exact `--production-strict` launch command:

```bash
# Machine 1: ML GPU Exploration Worker (UNTRUSTED_WORKER)
./scripts/install_harness.sh \
  --vertical ml --trust-tier UNTRUSTED_WORKER \
  --hardware-class gpu-h100 --accelerator-class nvidia-h100 \
  --manifest-out /etc/gaia/ml_worker_manifest.json

./scripts/run_harness.sh \
  --verticals ml --trust-tier UNTRUSTED_WORKER \
  --capability-profile ml-python-benchmark --profile-version 2 \
  --hardware-class gpu-h100 --accelerator-class nvidia-h100 \
  --isolation-class kata-microvm --memory-mib 32768 --cpu-cores 16 --max-concurrency 4 \
  --data-policy-id ml-public-v1 --real-ml-executor \
  --host 0.0.0.0 --port 8765 --advertise-url http://10.0.1.11:8765 \
  --auth-token-file /run/secrets/gaia_token \
  --cluster-url http://10.0.0.10:8770 --enforce-remote-preflight --production-strict

# Machine 2: Formal Math / Lean 4 Worker (serves FORMAL_MATH_PROOFS + auxiliary Physics obligations)
./scripts/install_harness.sh --vertical formal --trust-tier UNTRUSTED_WORKER
./scripts/run_harness.sh \
  --verticals formal --trust-tier UNTRUSTED_WORKER \
  --capability-profile lean-formal-checker --real-formal-executor \
  --host 0.0.0.0 --port 8765 --advertise-url http://10.0.1.12:8765 \
  --auth-token-file /run/secrets/gaia_token \
  --cluster-url http://10.0.0.10:8770 --enforce-remote-preflight --production-strict

# Machine 3: Air-Gapped Sealed Verifier (SEALED_VERIFIER — independent Ed25519 key & sealed shards)
./scripts/install_harness.sh --vertical ml --trust-tier SEALED_VERIFIER
./scripts/run_harness.sh \
  --verticals ml --trust-tier SEALED_VERIFIER \
  --capability-profile ml-python-benchmark --profile-version 2 \
  --real-ml-executor \
  --host 0.0.0.0 --port 8766 --advertise-url http://10.0.2.21:8766 \
  --auth-token-file /run/secrets/gaia_token \
  --cluster-url http://10.0.0.10:8770 --enforce-remote-preflight --production-strict
```

#### Startup Sequence, Enrollment Wire Contract & Security Boundaries
1. **Strict Startup Gate (`--production-strict`):** Exits immediately with status code `2` if `--cluster-url`, `--enforce-remote-preflight`, credentials (`--auth-token-file` or `GAIA_AUTH_TOKEN`—avoiding secrets in process `argv`), or `--advertise-url` (when binding `0.0.0.0`/`::`) are missing.
2. **Cold-Boot Chaos Canary Verification:** `run_epistemic_chaos_canary_suite(harness)` clones the registered adapters into a local-policy sandbox (`preflight_provider=None`, `enforce_leases=False`) and verifies 100% (`6/6`) catch rate on ML leakage (`INV_ZERO_LEAKAGE`), NaN/nondeterminism (`INV_FINITE_OUTPUTS`), physics NVE energy drift (`INV_ENERGY_CONSERVATION`), biosecurity/bad plate $Z'$ (`INV_ASSAY_Z_PRIME`), systems fuzz/TSan data races (`INV_MEMORY_AND_SAFETY`), and Lean custom axiom/statement tampering (`INV_AXIOM_ALLOWLIST`, `INV_STATEMENT_IDENTITY`). A single missed canary aborts startup (`sys.exit(1)`).
3. **Per-Worker Cryptographic Identity:** `DSSEAttestor` generates a fresh random Ed25519 private key per harness process (`HarnessKeyPair()`). `HarnessHTTPServer` maps Bearer credentials to least-privilege authoritative roles: `UNTRUSTED_WORKER` tokens permit only `{"scout", "finisher", "orchestrator"}` (never `"verifier"`), while `SEALED_VERIFIER` tokens pin strictly to `"verifier"`.
4. **Enrollment & Heartbeat Invariants (`POST /v1/harnesses/register`):**
   - Rejects unroutable `0.0.0.0` endpoints with HTTP `400`.
   - Registers a `CapabilityProfile` keyed by `f"{harness_id}:{profile_id}"` in `GlobalMetaController.enrolled_profiles` with `key_version=1` and `key_history={1: public_key_hex}`.
   - Subsequent heartbeats refresh only `last_heartbeat`, `expires_at`, and `ready`. If a re-registration attempts to escalate `trust_tier` (`UNTRUSTED_WORKER → SEALED_VERIFIER`) or replace an already-enrolled `public_key_hex`, the Meta-Controller rejects it with HTTP `403 PermissionError`. Key rotation must be executed via controller-authorized `rotate_harness_key(harness_id, new_pub_hex, new_key_id)` (preserving historical keys in `key_history`), and compromised nodes are disabled via `revoke_harness_identity(harness_id)`.
   - Readiness probes are exposed at `GET /ready` (reporting `trust_tier`, `adapters`, `quarantined_adapters`, `signer_key_id`) and `GET /health`.

---

### 4. Live Topic Steering & Priority Potential Field $\Phi(v, t)$

**Endpoint:** `POST /v1/directives` → [GlobalMetaController.upsert_human_directive](file:///home/outrun/projects/GAIA/control_plane/meta_controller/meta_controller.py#L375-L421) → [PriorityPotentialEngine.compute_potentials](file:///home/outrun/projects/GAIA/control_plane/meta_controller/potential_field.py#L135-L340).

#### Wire Payload & Response
```bash
# Boost a topic with 24h exponential half-life
curl -s -X POST http://10.0.0.10:8770/v1/directives \
  -H "Authorization: Bearer $GAIA_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "target_node_id": "TOPIC_ML_ATTENTION",
    "boost_weight": 6.0,
    "hard_mute": false,
    "half_life_hours": 24,
    "operator_id": "lead_researcher",
    "rationale": "Prioritize sparse attention kernels with lower HBM bandwidth"
  }' | jq
```
Returns:
```json
{
  "accepted": true,
  "directive_id": "dir_9c1ad0c46856",
  "directive_revision": 4,
  "applied_control_epoch": 12,
  "post_push_potential_phi": 0.7842
}
```

#### Exact Mathematical Mechanics of Steering
1. **Time-Decayed Directive Weight:** Each active (`revoked_at IS NULL`) `HumanDirective` evaluates its effective boost:
   $$b_d(t) = \begin{cases} 0 & \text{if } \text{hard\_mute} \lor \text{revoked} \\ \max(0, w_d) & \text{if } h_{1/2} \le 0 \\ \max(0, w_d)\cdot 2^{-(t - t_0)/(3600\,h_{1/2})} & \text{if } h_{1/2} > 0 \end{cases}$$
   Persisted atomically in `cp_human_directives` (`BEGIN IMMEDIATE`), incrementing `directive_revision` in `cp_meta_state`.
2. **Andersen–Chung–Lang Forward-Push PPR ([potential_field.py](file:///home/outrun/projects/GAIA/control_plane/meta_controller/potential_field.py#L16-L116)):**
   - Constructs composite frontier graph $W_t(u, v) = 0.35\,A_{\text{cite}} + 0.50\,A_{\text{derive}} + 0.15\,A_{\text{analog}}$.
   - Normalizes human preference vector $\tilde{h}$ (uniform prior $1/|V|$ if zero boosts exist) and runs local forward-push ($\alpha_{\text{tp}} = 0.20$, $\varepsilon_{\text{push}} = 10^{-6}$, max $50{,}000$ pushes; dangling nodes absorb remaining $(1 - \alpha_{\text{tp}}) r_u$ mass into self-teleportation) to propagate operator boost smoothly across related topics without global matrix inversion.
3. **Composite Potential Field $\Phi(v, t)$:**
   - **Breakthrough Momentum $M(v, t)$:** Sums exponentially decayed normalized effect gains ($\tau_{\text{mom}} = 7\text{ days}$) over `VERIFIED_CLAIM`s plus $0.25\ln(1 + |\text{Layer0 works}|)$.
   - **Assumption-Scoped Saturation $S(v, t)$:** $S(v, t) = 1 - \exp(-\kappa_{\text{sat}} \sum_{c \in \text{active } \text{FALSIFIED\_PATH}} e^{-\text{age}_c/\tau_{\text{sat}}})$ with $\kappa_{\text{sat}} = 0.45$, $\tau_{\text{sat}} = 14\text{ days}$ (excluding `FALSIFIED_PATH`s invalidated by newer assumption breakthroughs and excluding `OPERATIONAL_BLOCKED` incidents).
   - **Holdout-Capacity Attenuation $\omega_{\text{oracle}}(v, t)$:** Let $\rho_q = \max_{c \in \text{contracts}(v)} (1 - q_{\text{used}}/q_{\text{budget}})$:
     $$\omega_{\text{oracle}}(v, t) = \begin{cases} 1.0 & \rho_q \ge 0.30 \\ (\rho_q / 0.30)^2 & 0.05 < \rho_q < 0.30 \\ 0.0 & \rho_q \le 0.05 \text{ (queues oracle shard rotation)} \end{cases}$$
   - Per-vertical robust MAD + sigmoid normalization ($\text{scale} = 1.4826\cdot\text{MAD} + 10^{-6}$) produces $\hat{U}_v, \hat{M}_v$ while direct max-scaling preserves boost sensitivity on $\hat{P}_v$.
   - **Hard-Mute & Temporal Damping ($\gamma_\phi = 0.35$, $\lambda = (0.45, 0.25, 0.20, 0.30)$):**
     $$\Phi_{\text{raw}}(v, t) = m_v \cdot \omega_{\text{oracle}}(v, t) \cdot \max\bigl(0,\; 0.45\hat{P}_v + 0.25\hat{U}_v + 0.20\hat{M}_v - 0.30 S_v\bigr)$$
     If `hard_mute=True` ($m_v = 0$) or $\omega_{\text{oracle}} = 0$, $\Phi(v, t) = 0.0$ **immediately** (bypassing EMA lag); otherwise $\Phi(v, t) = (1 - \gamma_\phi)\Phi(v, t-1) + \gamma_\phi \Phi_{\text{raw}}(v, t)$.
4. **Immediate Propagation:** Every active `CategoryOrchestrator` receives updated `topic_phi_map` and `directive_revision` immediately, and `topic_clusters` is updated in SQLite. When `hard_mute=True`, [CategoryOrchestrator._validate_topic_admission](file:///home/outrun/projects/GAIA/control_plane/category_orchestrators/orchestrator.py#L263-L280) blocks both frontier selection and explicit `topic_override` charters with `last_admission_rejection = {"topic_id": ..., "reason": "TOPIC_HARD_MUTED"}`.

---

### 5. Spawning Parallel Swarm Orchestrators, Budget Allocation & Spectral Scaling

**Endpoint:** `POST /v1/orchestrators` → [GlobalMetaController.spawn_orchestrator](file:///home/outrun/projects/GAIA/control_plane/meta_controller/meta_controller.py#L245-L345).

```bash
curl -s -X POST http://10.0.0.10:8770/v1/orchestrators \
  -H "Authorization: Bearer $GAIA_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "vertical": "ML_AI_SYSTEMS",
    "topics": ["TOPIC_ML_ATTENTION"],
    "agent_count_mode": "fixed",
    "fixed_agent_count": 4,
    "max_agents": 8,
    "initial_ncu_grant": 300.0,
    "transfer_ownership": true
  }' | jq
```

#### Strict Admission & Ownership Fencing Rules
1. **Cross-Vertical Ownership Guard:** For every topic `tid` in `topics`, `spawn_orchestrator` resolves both `topic_clusters` and `get_latest_topic_revision(tid)`. If `tid` belongs to a different vertical (`existing.vertical != vertical`), it raises `CrossVerticalOwnershipError("CROSS_VERTICAL_OWNERSHIP_VIOLATION")`. If `admission_state != TopicAdmissionState.APPROVED` (e.g., `WAITING_FOR_CLASSIFICATION`), it raises `CrossVerticalOwnershipError("TOPIC_NOT_APPROVED")`.
2. **Audited Ownership Transfer (`ownership_epoch` Fencing):** Taking a topic already owned by another orchestrator requires `"transfer_ownership": true`. The Meta-Controller removes `tid` from the previous orchestrator, increments `ownership_epoch = prev_epoch + 1`, updates `topic_ownership[tid] = (new_oid, new_epoch)`, grants `initial_ncu_grant` via the double-entry `CreditQuotaLedger`, and persists both orchestrators in `cp_orchestrator_registry`. Any stale proposal from the old owner is rejected by `SemanticDeduplicationService` (`ownership_validator`).

#### Tier-A Epoch Compute Allocation ([meta_controller.py](file:///home/outrun/projects/GAIA/control_plane/meta_controller/meta_controller.py#L439-L520))
At every control epoch `run_control_epoch()`, the global budget $B_{\text{total}}$ (`--budget-ncu`) is partitioned across two bands:
- **Band 1 — Hard Vertical Exploration Floor ($B_{\text{floor}} = 0.20\,B_{\text{total}}$):** Half is divided uniformly across active verticals ($B_{\min,v} = 0.5\,B_{\text{floor}}/|V|$) to guarantee non-starvation; the other half is weighted by vertical potential sum $\sum_{t \in v}\Phi(t)$.
- **Band 2 — Discounted NIG Thompson Sampling + e-LOND Coupling ($B_{\text{adapt}} = 0.80\,B_{\text{total}}$):**
  - Each orchestrator maintains a conjugate Normal-Inverse-Gamma posterior $(\mu, \kappa, \alpha, \beta)$ with discount factor $\gamma_{\text{ts}} = 0.92$, updated from realized epoch yield $r_{\text{obs}} = \frac{\psi_v}{\text{NCU}_{\text{spent}} + 1}(R_{\text{pass}} + R_{\text{fail\_ig}})$.
  - Samples $\theta_j \sim \mathcal{N}(\mu_j, \sigma_j^2/\kappa_j)$ with $\sigma_j^2 \sim \text{Inv-Gamma}(\alpha_j, \beta_j)$ and computes an e-LOND alpha-wealth throttle:
    $$\eta_{\text{fdr}}(v) = \text{clip}_{[0.25,\,1.0]}\!\left(\frac{\ln(1/0.01)}{\ln(1/\alpha_{v,k})}\right), \qquad s_j = \eta_{\text{fdr}}(v_j)\exp(\theta_j / \tau_{\text{softmax}})$$
  - Allocates $B_{\text{adapt}} \cdot s_j / \sum_i s_i$, capped at $0.50\,B_{\text{adapt}}$ per orchestrator whenever $\ge 2$ verticals are active.

#### Tier-B Agent Slot Sizing, Anti-Windup PID & Shi-Malik Spectral Splitting
- **Fixed vs. Dynamic Agent Slots ([orchestrator.py](file:///home/outrun/projects/GAIA/control_plane/category_orchestrators/orchestrator.py#L171-L194)):**
  - `agent_count_mode="fixed"`: `scout_slots = fixed_agent_count`, `finisher_slots = ceil(fixed_agent_count * (1 - f_scout))`.
  - `agent_count_mode="dynamic"`: admits `(0, 0)` if NCU balance `< 5.0`; otherwise `total = clip(floor(balance / 20.0), min_agents, max_agents)`, split by Tier-B Anti-Windup PID (`f_scout` clamped to $[0.15, 0.50]$ targeting `q_target_hours = 2.0` with $k_p=0.08, k_i=0.0004, k_d=0.02, \tau_d=120\text{s}$ and conditional integration anti-windup).
- **Zero-Downtime Spectral Split ([scaling_engine.py](file:///home/outrun/projects/GAIA/control_plane/elastic_scaling_rule/scaling_engine.py)):** When an orchestrator's coordination load $L_j(t)$ crosses the hysteresis threshold into `SPLIT_READY`, `execute_zero_downtime_split` computes the normalized Laplacian Fiedler vector (Shi–Malik spectral bisection) over owned topics, freezes issuance on `transfer_topics`, spawns a sibling orchestrator with `transfer_ownership=True`, splits NCU credits proportionally (`ledger.transfer_on_split`), and unfreezes—leaving in-flight leases untouched.

---

### 6. End-to-End Orchestrator → ScientistTwo → Remote CV Harness Execution & Verification Pipeline

**Orchestration:** [GAIASwarmCluster.run_swarm_cycle](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py) → `run_single_agent_pipeline` → [ScoutPodRuntime / FinisherPodRuntime / ZeroContextVerifierService](file:///home/outrun/projects/GAIA/scientist_two/runtime.py) → [FleetRoutingHarnessClient](file:///home/outrun/projects/GAIA/GAIA_engine/cluster.py#L35-L175).

#### Stage A: Charter Admission & 3-Tier Semantic Anti-Duplication
1. `CategoryOrchestrator.synthesize_scout_charter(...)` enforces Admission Rules 1–4 (`topic.admission_state == APPROVED`, `topic.vertical == co.vertical == baseline.vertical == contract.vertical`, `human_mute_mask == 1`, holdout utilization `< 85%`, and fail-closed Oracle Independence on `baseline.artifact_hash`). If `topic_override` fails any rule, it returns `None` and records `last_admission_rejection` without silently switching topics.
2. Reserves NCU budget in `CreditQuotaLedger`, acquires a `SHARED_SCOUT` lease (`lease_sc_*`, `ttl=600s`, `k_max=8`, monotonic `fencing_token`), and retrieves assumption-filtered negative priors (`FALSIFIED_PATH` only, capped at 2,400 tokens / 15% prompt budget via MMR).
3. Inside Tier 4A (`ScoutPodRuntime`), every seed hypothesis passes through `SemanticDeduplicationService` (3-tier check: Tier-1 canonical intent hash + IVF bucket lock, Tier-2 dual embedding similarity, Tier-3 AST/mechanism adjudication returning `ALLOW_ORTHOGONAL | ALLOW_REOPEN | MERGE_VARIANT | DEDUP_KILL`).

#### Stage B: Hard-Match Capability Placement & Remote Worker Execution (`UNTRUSTED_WORKER`)
1. Every `harness.execute(...)` call flows through `FleetRoutingHarnessClient._resolve_target(...)` → `GlobalMetaController.place_stage_job(CapabilityRequirement(...), reserve_capacity=True)`:
   - Hard-filters `enrolled_profiles` on `approved=True`, `revoked=False`, `ready=True`, fresh heartbeat (`last_heartbeat + ttl_s > now`), exact `vertical`, exact `trust_tier`, `stage in supported_stages`, `profile_id`/`min_profile_version`, `adapter_version`, `hardware_class`, `accelerator_class`, `isolation_class`, `memory_mib`, `cpu_cores`, `data_policy_id`, and `MEASURED_REAL` when required.
   - Atomically reserves a concurrency slot in SQLite `capacity_reservations` (`BEGIN IMMEDIATE`, released in `finally:`). Returns `PlacementStatus.LEASED`, `WAITING_FOR_CAPABILITY`, or `WAITING_FOR_CAPACITY`.
2. **Remote Pre-Flight Check:** On `POST /v1/execute`, the remote harness calls async `POST /v1/preflight/check` on the Meta-Controller (`RemoteClusterPreFlightClient.check_preflight_async`), which validates `(lease_id, fencing_token, caller_role, stage, contract_id)` against `active_leases` & `revoked_lease_tokens`, checks fail-closed Oracle Independence, and verifies holdout budget availability.
3. **Actual Candidate Byte Execution & DSSE Signing:**
   - For `ML_AI_SYSTEMS` (`RealPythonMLBenchmarkAdapter`), the harness verifies pre-execution SHA-256 content digest (`# SHA256:<hex>`, returning `SECURITY_VIOLATION` on mismatch), then executes the submitted candidate Python code (`transform_features` or `fit_predict`) inside an isolated `python3 -I` subprocess with `RLIMIT_CPU=10s`, restricted safe builtins, HMAC-derived deterministic seeds (`SeedKDF`), frozen train/val/OOD splits (`n=240` each), and real SHA-256 train/eval sample-ID disjointness checking.
   - For `FORMAL_MATH_PROOFS` (`RealFormalProofAdapter`), executes pinned `lean` (when installed) or deterministic syntax/axiom replay (`sorry`, `admit`, `CUSTOM_AXIOM`, `unsafe`, `implemented_by`, `native_decide`, `ALTERED_STATEMENT` all rejected; zero model-provider dependency).
   - Signs the canonical JSON receipt (`schema_version="1.2"`, containing full `metric_series`, `ood_series`, `surrogate_series`, `quantile_indicators`, `ordered_observation_ids`, `ordered_observations_digest`, `mean_gain`, `se_gain`, `evidence_mode`, `evidence_class`, `profile_id`, `invariants`) using in-toto DSSE PAE (`"DSSEv1 <len(pt)> <pt> <len(payload)> <payload>"`) with the worker's Ed25519 private key.
4. **Local Client Verification:** `RemoteExecutionHarnessClient._deserialize_and_verify` verifies the Ed25519 signature against the enrolled public key and parses **all** statistical measurements strictly from the verified signed DSSE bytes (ignoring any tampered outer JSON fields).

#### Stage C: Finisher Pod (4B), Stage Checkpoints & Atomic Verifier Lease Handoff
1. On Scout `PROMOTE`, `GAIASwarmCluster` saves `BranchCheckpoint(stage_state="SCOUT_COMPLETED")` in SQLite and upgrades to an `EXCLUSIVE_FINISHER` lease (`lease_fn_*`, `ttl=1200s`, stages `{"FULL_SET", "ABLATION"}`) under a dedicated Finisher concurrency semaphore.
2. `FinisherPodRuntime` runs `FULL_SET` (extending unchanged patches via `POST /v1/append_replicates` or minting a fresh HMAC `experiment_salt` on code edits), executes control + Leave-One-Out `ABLATION` runs (pruning redundant dead-weight components), compiles a zero-hallucination LaTeX/PDF 1.4 manuscript (`GroundedManuscriptCompiler` forbids unbound floats in Results/Tables and binds every `\metric{run_id}{key}`, `\cs{...}`, `\evalue{...}` macro), runs 4-persona peer review + bounded rebuttal + scope-guarded Meta-Review.
3. On `MetaDisposition.ACCEPT`, `FinisherPodRuntime` computes `lockfile_hash` + `bundle_digest` and executes **`LeaseManager.transfer_lease_to_verifier(...)`** inside a single SQLite `BEGIN IMMEDIATE` transaction ([lease_manager.py](file:///home/outrun/projects/GAIA/GAIA_engine/world_DAG/lease_manager.py#L289-L355)):
   - Atomically deletes the `EXCLUSIVE_FINISHER` lease and inserts it into `revoked_lease_tokens` (so the Finisher can never mutate again),
   - Mints a subject-bound `VERIFIER_AUDIT` lease (`lease_vf_*`, `role="verifier"`, `allowed_stage="VERIFIER_SEALED"`) with strictly higher monotonic `fencing_token` on the same `lease_key`, bound to `(bundle_digest, candidate_artifact_hash, baseline_artifact_hash, contract_id)`.
   - Persists `BranchCheckpoint(stage_state="VERIFIER_PENDING")`.

#### Stage D: Tier 4C Zero-Context Verifier (`SEALED_VERIFIER`), S3-SGHP & Transactional Commit
`ZeroContextVerifierService.audit_and_commit(...)` runs with **zero LLM history** and executes 7 strict gates (releasing `lease_vf_*` in `finally:`):
1. **Cryptographic Manuscript Binding Audit:** Calls `verify_signature(run_id, metric_key, rendered_value, sig)` on every manuscript binding (`DSSEAttestor.verify_receipt_metric_binding`), verifying Ed25519 PAE signature + `execution_id` + exact numeric equality (`|claimed - signed| <= 5e-4`) for every metric binding. Tampering commits `OPERATIONAL_BLOCKED("MANUSCRIPT_SIGNATURE_TAMPER")`.
2. **Pre-Commit Staging & Oracle Independence (I2):** Stages candidate code + `parent_artifact_hashes` in CAS/`artifacts` and checks transitive ancestry against `oracle_lineage_hashes`. Contamination commits `OPERATIONAL_BLOCKED("ORACLE_CONTAMINATION")`.
3. **Single Transactional Holdout Reservation (I5):** Calls `HoldoutVault.create_holdout_reservation(contract_id)` inside ONE `BEGIN IMMEDIATE` SQLite transaction updating `s3_holdout_shard_budgets`, `s3_holdout_reservations`, and `evaluation_contracts` together. Even if this claims the **last available slot** (`queries_used_m == max_total_queries_m`), the owning `RESERVED` row authorizes the verifier's remote `/v1/preflight/check` while rejecting all new concurrent attempts (`ORACLE_EXHAUSTED`).
4. **Independent Sealed Replay:** Dispatches `VERIFIER_SEALED` (or `REBASE_HEAD_TO_HEAD` if superseded) with `caller_role="verifier"` to an independently enrolled `SEALED_VERIFIER` harness (which verifies `lease_vf_*` remotely via `POST /v1/preflight/check` with zero verifier exemption).
5. **3-Sigma Welch Reproduction Divergence Check:** Rejects divergence exceeding $\max(0.15|\hat{\Delta}_{\text{fin}}|, 3.0\sqrt{\text{SE}_{\text{seal}}^2 + \text{SE}_{\text{fin}}^2}, 0.025)$ as `OPERATIONAL_BLOCKED("REPRODUCTION_DIVERGENCE_BREACH")` (not scientific falsification).
6. **Serialized Warm-Start e-LOND & Enclave Statistical Gate (`S3-SGHP`):**
   - Evaluates the vertical's anytime-valid e-process (`SELF_NORMALIZED_SYMMETRIC` with ID+OOD conjunction for ML, multi-fidelity Control Variates for Physics, $Z' \ge 0.50$ plate gating for Bio, `QUANTILE_BETTING` for Systems, zero-FDR `DETERMINISTIC_KERNEL` for Formal Math).
   - Allocates a strictly distinct monotonic test index $k_v$ inside ONE SQLite `BEGIN IMMEDIATE` transaction in `s3_fdr_vertical_ledgers` using the warm-start convex mixture spending schedule ($\sum_{k=1}^\infty \gamma_k \le 1$, lowering $1/\alpha_{v,1}$ from ~98,000 to ~3,921 while preserving exact global FDR $\le \alpha_{\text{global}}$).
   - Appends an immutable `s3_disclosure_events` row, transitions the holdout reservation to `CONSUMED`, and applies Zero-Feedback Confinement when Thresholdout DP is active.
7. **Complete Subject-Bound Commit & Idempotent Outbox Projection:**
   - Tier 4C HSM signs the canonical JSON payload binding `(charter_id, contract_id, baseline_artifact_hash, final_artifact_hash, lockfile_hash, manuscript_pdf_hash, metric_bindings_digest, ordered_observations_digest, evidence_mode, verdict, e_value, cs_lower, divergence)`.
   - `EpistemicDAG.commit_verified_bundle(...)` verifies in ONE `BEGIN IMMEDIATE` transaction: Ed25519 verifier signature, provenance fence (`FixturePromotionBlockedError` unless measured or fixture-mode isolated to `FIXTURE_VERIFIED`), strict-equality fencing watermark + live `active_leases` subject check (`contract_id`, `candidate_artifact_hash`, `bundle_digest`), fail-closed Oracle Independence, unbounded exact DAG acyclicity (I1), and MVCC AST-orthogonality triage (`COMMITTED` / `COMMITTED_ORTHOGONAL_MERGE_QUEUED` / `REBASE_DISPATCHED`).
   - `dag.project_pending_outbox(layer0)` idempotently projects **only** confirmed `VERIFIED_CLAIM` (or `FIXTURE_VERIFIED` if enabled) outbox rows—never `REBASING`—back into Layer 0 (`source_origin=AUTONOMOUS_SWARM`), and marks `BranchCheckpoint(stage_state="COMMITTED")`.
   - Durable `SIBLING_PROPOSAL` and `MAJOR_PIVOT` branch jobs enqueued in `durable_jobs` are drained automatically at the end of the cycle via `_drain_durable_branch_jobs`.
   - **Auxiliary FormalGen Obligations:** Physics/Materials branches can additionally call `cluster.dispatch_auxiliary_formal_obligation(obligation, proof_source, ...)` to route a frozen `ProofObligation` to an approved `lean-formal-checker` (`FORMAL_MATH_PROOFS`) harness without changing the parent charter's vertical, storing a scoped `ProofCertificate` (`VERIFIED | COUNTEREXAMPLE | UNRESOLVED`) and optional `PredictionEvaluationLink` separating formal mathematical proof from empirical verification.

---

### 7. Live Observability, Telemetry & DAG Inspection

```bash
# 1. Full cluster telemetry snapshot (control/topology epochs, orchestrator PID/NCU/queue heartbeats,
#    active directive count, connected capability harnesses, 3-tier SDS dedup stats, DAG & lease counts)
curl -s http://10.0.0.10:8770/v1/status | jq

# 2. Query canonically verified discoveries (bound to artifact_hash, manuscript_pdf_hash, evidence_mode, statistics)
curl -s "http://10.0.0.10:8770/v1/dag/claims?status=VERIFIED_CLAIM" | jq

# 3. Inspect isolated scientific falsifications vs. stalled conjectures vs. operational/security incidents
curl -s "http://10.0.0.10:8770/v1/dag/claims?status=FALSIFIED_PATH" | jq
curl -s "http://10.0.0.10:8770/v1/dag/claims?status=UNDERDETERMINED_STALLED" | jq
curl -s "http://10.0.0.10:8770/v1/dag/claims?status=OPERATIONAL_BLOCKED" | jq

# 4. Inspect individual remote harness readiness, supported adapters, and signer key ID directly
curl -s http://10.0.1.11:8765/ready | jq
```

| Endpoint | Method | Auth Required | Key Fields / Behavior |
| :--- | :--- | :--- | :--- |
| `/v1/status` | `GET` | No | `control_epoch`, `topology_epoch`, `orchestrators`, `active_directives`, `connected_harnesses`, `sds_metrics`, `dag_summary`, `lease_stats`. |
| `/v1/directives` | `POST` | Bearer token | Upserts `HumanDirective` (`target_node_id`, `boost_weight`, `hard_mute`, `half_life_hours`, `rationale`), triggers Forward-Push PPR, returns `post_push_potential_phi`. |
| `/v1/orchestrators` | `POST` | Bearer token | Spawns `CategoryOrchestrator` (`vertical`, `topics`, `agent_count_mode`, `fixed_agent_count`, `max_agents`, `initial_ncu_grant`, `transfer_ownership`), enforces vertical & approval guards. |
| `/v1/harnesses/register` | `POST` | Bearer token | Enrolls/heartbeats `CapabilityProfile` (`harness_id`, `endpoint_url`, `verticals`, `trust_tier`, `public_key_hex`, `profile_id`, hardware/memory/concurrency); rejects `0.0.0.0` (`400`) and tier/key escalation (`403`). |
| `/v1/preflight/check` | `POST` | Bearer token | Fail-closed remote lease, fencing token, role/stage/candidate-hash, Oracle Independence, and holdout budget/last-slot reservation check for all roles including `verifier`. |
| `/v1/dag/claims` | `GET` | No | Lists Layer 1 claims filtered by optional `?status=` (`VERIFIED_CLAIM`, `FIXTURE_VERIFIED`, `FALSIFIED_PATH`, `OPERATIONAL_BLOCKED`, `UNDERDETERMINED_STALLED`, `EXTERNAL_UNREPRODUCED`, `REBASING`, `SUPERSEDED`, `RETRACTED`). |