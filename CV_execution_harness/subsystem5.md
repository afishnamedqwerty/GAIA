Subsystem 5 serves as the **Epistemic Reality Boundary** of the autonomous research swarm. Every empirical claim, ablation delta, physics simulation, biological assay, benchmark trace, and formal proof produced by ScientistTwo pods passes exclusively through this air-gapped execution and cryptographic attestation plane before reaching Subsystem 3 (Statistical Gating) or Subsystem 1 (World Knowledge DAG). No agent ever executes code on host infrastructure, sees sealed holdout splits, or self-reports unverified metrics.

---

## 1. Architectural Mandate & Second-Order Hazard Controls

Subsystem 5 enforces six non-negotiable invariants directly resolving the second-order swarm hazards identified across multi-vertical persistent operation:

| Second-Order Hazard | Subsystem 5 Architectural Control | Enforcement Point |
| --- | --- | --- |
| **Implicit Epistemic Cycles (Surrogate Loops)** | **Transitive Oracle Independence Check:** Rejects any execution where candidate artifact lineage $\mathcal{A}^*(h_{\text{cand}})$ intersects contract oracle lineage $\mathcal{O}(c)$. | Pre-Flight Policy Gate (OPA + Layer 1 lineage query) |
| **Adaptive Holdout Exhaustion** | **SPIFFE Capability Isolation + Query Debit:** Only identities holding `spiffe://swarm/role/verifier` may invoke `VERIFIER_SEALED`; every invocation atomically debits `holdout_queries_used` and enforces Thresholdout noise when $Q_c \gt 0.7\,Q_{\text{budget}}$. | Harness Gateway + Sealed Oracle Vault |
| **Cross-Vertical Cost & Velocity Asymmetry** | **Normalized Compute Units ($\text{NCU}$) + Durable Async Sagas:** Unifies GPU-hours, HPC node-hours, microVM-hours, and wet-lab reagent spend into one fungible ledger; decouples sub-second dispatch from multi-day Slurm/cloud-lab runs via Temporal durable workflows. | Telemetry Collector + Async Dispatch Engine |
| **Negative-Evidence Context Poisoning** | **Deterministic Diagnostic Sanitizer:** Strips raw stdout/stderr down to structured AST/exception frames bounded at most to 2,000 tokens before returning traces to Scout/Finisher pods. | Post-Execution Sanitizer |
| **SOTA Rebase Thundering Herds** | **Preemptible Fencing + Native Head-to-Head Mode:** Validates etcd `fencing_token` at dispatch and heartbeat checkpoints to abort obsolete runs within 15 seconds; supports paired `REBASE_HEAD_TO_HEAD` runs comparing two frozen artifacts under identical seeds. | Harness Gateway + Dispatcher |
| **Nondeterministic Drift & Metric Hallucination** | **HMAC Seed Derivation + Cryptographic Receipt Binding:** Derives all replicate seeds deterministically outside agent control and binds every metric value into an Ed25519-signed DSSE receipt consumed directly by Subsystem 3 and the LaTeX compiler. | Seed Engine + HSM Attestor |

---

## 2. Core Execution Plane Architecture

Subsystem 5 splits into five horizontally scalable control services sitting above pluggable Vertical Adapter pools:

1. **Harness Gateway (`harness-gw`, Rust / Tonic gRPC + Envoy):**
* Enforces mutual TLS via SPIFFE/SPIRE workload identities (`scout`, `finisher`, `verifier`, `orchestrator`).
* Validates active etcd lease and monotonic `fencing_token` on every `SubmitExperiment` and `AppendReplicates` call before allocating compute.
* Performs atomic credit reservation against Subsystem 2's orchestrator budget ledger (releasing unused reservation on early exit).


2. **Pre-Flight Policy & Lineage Gate (`preflight-opa`):**
* Evaluates deterministic Open Policy Agent (Rego) bundles against the requested `(charter_id, evaluation_contract_id, stage, intervention_payload)`.
* Enforces capability matrix: `scout` → `{SUBSET}` only; `finisher` → `{FULL_SET, ABLATION}` on non-sealed splits; `verifier` → `{VERIFIER_SEALED, REBASE_HEAD_TO_HEAD}` exclusively.
* Resolves transitive `parent_artifact_hashes` from Subsystem 1 to guarantee $\mathcal{A}^*(h_{\text{cand}}) \cap \mathcal{O}(c) = \emptyset$.
* Executes vertical-specific static security checks (AST path-traversal guards, shell-escape scanners, biosecurity sequence screens).


3. **Deterministic Seed & Replicate Derivation Engine (`seed-kdf`):**
* Eliminates seed cherry-picking by generating replicate seeds inside the harness from a contract-scoped hardware-protected salt $K_c$ (never exposed to Scouts or Finishers):

$$s_{c, \text{stage}, i} = \text{Trunc}_{64}\!\Big(\text{HMAC-SHA256}\big(K_c,\; \text{contract\_id} \,\|\, \text{stage} \,\|\, \text{uint32}(i)\big)\Big)$$


* Supports seamless sequential extension (`AppendReplicates` for SAVI e-processes): requesting replicates $i \in [4, 8]$ deterministically extends $i \in [1, 3]$ without overlap or rerun waste.


4. **Heterogeneous Workflow & Sandbox Dispatcher (`dispatch-engine`):**
* Manages a strict finite state machine backed by Temporal durable execution:
`QUEUED → PREFLIGHT_OK → RESERVING → RUNNING → INVARIANT_CHECK → ATTESTING → COMPLETED | FAILED | PREEMPTED`
* Subscribes to etcd lease-revocation watch streams; if a lease expires or is preempted by a `DEDUP_KILL` / SOTA invalidation, sends immediate SIGTERM/cgroup-freeze (or `scancel` on Slurm) to reclaim cluster capacity within 15 seconds.


5. **Hardware Telemetry & DSSE Attestor (`attestor-hsm`):**
* Aggregates out-of-band hardware counters (NVIDIA DCGM, Linux `perf_event` / eBPF, Slurm `sacct`, cloud-lab invoice webhooks) directly from host hypervisors—never trusting guest-reported runtimes.
* Runs independent post-execution Domain Invariant Verifiers outside the candidate container.
* Emits an **in-toto / DSSE (Dead Simple Signing Envelope)** signed with an HSM-backed Ed25519 key binding `(contract_id, baseline_hash, candidate_hash, lockfile_hash, seed_manifest_hash, raw_metric_series, invariant_results, resource_vector)`.



```rego
package swarm.harness.preflight

default allow := false

# Capability matrix bound to SPIFFE identity
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/scout"
    input.request.stage == "SUBSET"
}
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/finisher"
    input.request.stage in {"FULL_SET", "ABLATION"}
}
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/verifier"
    input.request.stage in {"VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD"}
}

# Enforce Oracle Independence Invariant: A*(candidate) intersect O(contract) == empty
oracle_independent {
    cand_ancestors := {h | h := input.lineage.candidate_transitive_hashes[_]}
    oracle_ancestors := {h | h := input.contract.oracle_lineage_hashes[_]}
    count(cand_ancestors & oracle_ancestors) == 0
}

# Enforce sealed holdout query cap
holdout_budget_ok {
    input.request.stage != "VERIFIER_SEALED"
}
holdout_budget_ok {
    input.request.stage == "VERIFIER_SEALED"
    input.contract.holdout_queries_used < input.contract.holdout_query_budget
}

allow {
    stage_allowed
    oracle_independent
    holdout_budget_ok
    input.lease.valid == true
    input.lease.fencing_token == input.request.fencing_token
    input.static_scan.passed == true
}

```

---

## 3. Formal Wire Contracts & Cryptographic Attestation Schema

All cross-subsystem calls into Subsystem 5 use versioned Protobuf v3 over gRPC with strict deadline propagation and idempotency keys (`charter_id + stage + replicate_range`).

```protobuf
syntax = "proto3";
package swarm.harness.v1;

import "google/protobuf/timestamp.proto";

service ExecutionHarnessService {
  // Initial dispatch for SUBSET, FULL_SET, ABLATION, VERIFIER_SEALED, or REBASE_HEAD_TO_HEAD
  rpc SubmitExperiment(ExperimentRequest) returns (ExecutionHandle);

  // Adaptive sequential replicate extension for SAVI e-process / INCONCLUSIVE refinement
  rpc AppendReplicates(AppendReplicatesRequest) returns (ExecutionHandle);

  // Server-streaming status & incremental replicate receipts for streaming SAVI stopping
  rpc WatchExecution(ExecutionHandle) returns (stream ExecutionEvent);

  // Immediate preemption triggered by Orchestrator DEDUP_KILL or SOTA rebase abort
  rpc CancelExecution(CancelRequest) returns (CancelAck);

  // Retrieve cryptographically signed receipt for Subsystem 3 & LaTeX compiler hydration
  rpc GetSignedReceipt(ExecutionHandle) returns (DSSEEnvelope);
}

enum ExecutionStage {
  STAGE_UNSPECIFIED = 0;
  SUBSET = 1;
  FULL_SET = 2;
  ABLATION = 3;
  VERIFIER_SEALED = 4;
  REBASE_HEAD_TO_HEAD = 5;
}

enum DomainVertical {
  VERTICAL_UNSPECIFIED = 0;
  ML_AI_SYSTEMS = 1;
  PHYSICS_MATERIALS_CHEM = 2;
  COMP_BIO_WETLAB = 3;
  ALGORITHMS_DISTRIBUTED_SYS = 4;
  FORMAL_MATH_PROOFS = 5;
  OTHER_EMPIRICAL = 6;
}

enum PayloadType {
  PAYLOAD_UNSPECIFIED = 0;
  GIT_PATCH = 1;           // Unified diff over baseline_artifact_hash
  SIM_INPUT_DECK = 2;      // LAMMPS / QE / OpenMM declarative config
  PROTOCOL_DSL = 3;        // Autoprotocol / SiLA 2 JSON-LD wet-lab graph
  PROOF_SCRIPT = 4;        // Lean 4 / Coq / Isabelle source bundle
  CONTAINER_OVERLAY = 5;   // Content-addressed OCI layer digest
}

message ExperimentRequest {
  string idempotency_key = 1;
  string charter_id = 2;
  string lease_id = 3;
  uint64 fencing_token = 4;
  string evaluation_contract_id = 5;
  DomainVertical vertical = 6;
  ExecutionStage stage = 7;

  bytes baseline_artifact_hash = 8;        // SHA-256 (or new SOTA hash in REBASE_HEAD_TO_HEAD)
  bytes candidate_artifact_hash = 9;       // Pre-committed intervention artifact
  bytes lockfile_hash = 10;                // Immutable dependency lockfile SHA-256
  PayloadType payload_type = 11;
  string payload_uri = 12;                 // Object store URI verified against hash

  uint32 replicate_start_idx = 13;         // Inclusive 0-indexed replicate range
  uint32 replicate_count = 14;
  map<string, string> ablation_mask = 15;  // Component toggle flags for STAGE = ABLATION

  ResourceQuota quota = 16;
  string biosafety_approval_jwt = 17;      // Required for wet-lab physical dispatch above threshold
}

message AppendReplicatesRequest {
  string parent_execution_id = 1;
  string lease_id = 2;
  uint64 fencing_token = 3;
  uint32 additional_replicates = 4;
  ResourceQuota incremental_quota = 5;
}

message ResourceQuota {
  uint64 max_wall_sec = 1;
  double max_ncu_credits = 2;              // Normalized Compute Units ceiling
  double max_dollar_spend = 3;             // Hard cap for external cloud-lab / HPC billing
  uint64 max_memory_bytes = 4;
}

message ReplicateObservation {
  uint32 replicate_idx = 1;
  uint64 derived_seed = 2;                 // Audit record (redacted on VERIFIER_SEALED responses)
  double baseline_metric = 3;
  double candidate_metric = 4;
  double paired_delta = 5;                 // D_i fed directly to Subsystem 3 SAVI gate
  // Optional auxiliary fields for multi-fidelity control variates or mixed-effects batches
  double surrogate_delta = 6;
  string batch_or_fold_id = 7;
  map<string, double> secondary_metrics = 8; // Latency, energy, VRAM, p99, etc.
}

message InvariantCheckResult {
  string invariant_name = 1;
  bool passed = 2;
  double measured_value = 3;
  double threshold_value = 4;
  string failure_code = 5;
}

message ResourceTelemetry {
  double gpu_hours = 1;
  double cpu_core_hours = 2;
  double peak_mem_gb = 3;
  double estimated_flops = 4;
  double direct_reagent_usd = 5;
  double total_ncu_consumed = 6;           // Normalized Compute Units billed to Orchestrator
  uint64 wall_clock_sec = 7;
}

message ExecutionReceiptPayload {
  string execution_id = 1;
  string charter_id = 2;
  string evaluation_contract_id = 3;
  ExecutionStage stage = 4;
  bytes baseline_artifact_hash = 5;
  bytes candidate_artifact_hash = 6;
  bytes container_image_digest = 7;
  string status = 8;                       // OK | RUNTIME_ERR | INVARIANT_BREACH | QUOTA_EXCEEDED | SECURITY_VIOLATION
  repeated ReplicateObservation observations = 9;
  repeated InvariantCheckResult invariants = 10;
  ResourceTelemetry telemetry = 11;
  // Strictly truncated <= 2,000 tokens; stripped of any holdout example content
  string sanitized_diagnostic_trace = 12;
  google.protobuf.Timestamp completed_at = 13;
}

message DSSEEnvelope {
  string payload_type = 1;                 // "application/vnd.swarm.execution-receipt+protobuf"
  bytes serialized_payload = 2;
  string signer_key_id = 3;                // HSM key fingerprint
  bytes ed25519_signature = 4;             // Signs PAE(payload_type, serialized_payload)
}

```

---

## 4. Integration Contracts Across Subsystems 1–4

Subsystem 5 never makes scientific agenda decisions or statistical acceptance verdicts; it acts as the **verifiable execution substrate** synchronized with the other four subsystems through strict data contracts and NATS JetStream event streams:

| Peer Subsystem | Inbound Interface to Subsystem 5 | Outbound Interface from Subsystem 5 | Failure Isolation Guarantee |
| --- | --- | --- | --- |
| **Subsystem 1 (Layer 1 DAG & Lease Manager)** | Reads `evaluation_contracts`, `oracle_lineage_hashes`, `artifacts` URIs; watches etcd lease revocation stream for active `fencing_token`s. | Writes immutable `ExperimentRun` rows (keyed by `execution_id`) and content-addressed output `Artifact` objects (`.olean`, trained weights, trajectory files) tagged with `DSSEEnvelope`. | Stale fencing token causes immediate pre-flight rejection or mid-run SIGTERM; zero unattested runs can enter Layer 1. |
| **Subsystem 2 (Meta-Controller & Orchestrators)** | Receives credit reservations, dynamic per-vertical concurrency caps, and `CancelExecution` preemption commands from Tier-3 deduplication or SOTA supersession. | Streams real-time `ncu_consumed`, adapter queue depths, and execution latencies to NATS `harness.telemetry.v1` to drive Thompson Sampling credit allocation and the Scout-to-Finisher PID controller. | Adapter congestion in one vertical (e.g., Slurm queue spike) cannot starve credits or pod slots in another vertical due to isolated pools and NCU metering. |
| **Subsystem 3 (SAVI Gate, e-LOND & Holdout Guard)** | Receives `AppendReplicates` requests when an `OPEN_CONJECTURE` needs tighter confidence sequences; receives Thresholdout perturbation parameters on `VERIFIER_SEALED`. | Streams verified `ReplicateObservation` arrays ($D_1, \dots, D_t$) and `InvariantCheckResult` structs directly to the SAVI engine via signed receipts—bypassing LLM agent memory completely. | If any hard invariant fails (`passed == false`), Subsystem 5 flags `INVARIANT_BREACH`, causing Subsystem 3 to immediately route the claim to `FALSIFIED_PATH` without spending e-LOND alpha-wealth. |
| **Subsystem 4 (Scout/Finisher Pods & Independent Verifier)** | Accepts `SubmitExperiment` from Scouts (`SUBSET`), Finishers (`FULL_SET`, `ABLATION`), and Verifiers (`VERIFIER_SEALED`, `REBASE_HEAD_TO_HEAD`). | Returns `sanitized_diagnostic_trace` (at most 2,000 tokens) and aggregate summary metrics to Coding/Debugging agents; supplies `DSSEEnvelope` hashes to the deterministic LaTeX compiler for `\metric{exec_id}{field}` hydration. | Verifier pods share zero filesystem volumes, container caches, or network namespaces with Finisher pods, ensuring clean-room reproduction. |

---

## 5. Exhaustive Vertical Adapter Specifications

Every vertical implements the unified internal `VerticalAdapterV1` interface behind the Dispatcher. Below are the exact isolation, safety, invariant, and normalization specifications for all five primary verticals plus the extensible SDK contract.

### 5.1 Adapter A: ML & AI Systems (`ML_AI_SYSTEMS`)

* **Execution Backend & Runtime Isolation:**
* Rootless **Kata Containers** (hardware-virtualized microVM isolation with VFIO GPU passthrough or NVIDIA MIG slice binding) orchestrated on dedicated Kubernetes GPU node pools.
* Air-gapped `NetworkPolicy` + host-level eBPF egress filter (`BPF_CGROUP_INET_EGRESS`) dropping 100% of outbound packets, blocking model-weight scraping or benchmark leakage.
* Immutable read-only bind-mounts for public/dev datasets (`/mnt/data:ro`); sealed holdout datasets reside in an encrypted CephFS/S3 vault mountable *only* by `VERIFIER_SEALED` microVMs.


* **Determinism & Anti-Leakage Controls:**
* Enforces mandatory environment variables inside the container entrypoint: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=<derived_seed>`, `CUDNN_DETERMINISTIC=1`, and PyTorch `torch.use_deterministic_algorithms(True)`.
* Pre-flight Python AST scanner rejects dynamic `subprocess` network calls, `/proc` inspection, `sys.settrace` hooks targeting the harness evaluator, or filesystem traversal outside `/workspace` and `/mnt/data`.
* Enforces dataset split disjointness by hashing sample IDs seen during training (`train_seen_bloom_hash`) and verifying zero intersection with evaluation split sample IDs.


* **Domain Invariant Verifiers:**
* `INV_ZERO_LEAKAGE`: Verified disjoint sample-ID hashes between training and evaluation loaders.
* `INV_FINITE_OUTPUTS`: Zero `NaN` / `Inf` loss or prediction tensors across all evaluation batches.
* `INV_PARETO_RESOURCE`: Measured FLOPs, peak VRAM (from host NVML/DCGM), and inference latency within `EvaluationContract.pareto_constraints`.


* **Metric Extraction & SAVI Mapping:**
* Runs paired baseline and candidate evaluations over identical `(dataset_fold, derived_seed)` tuples. Emits `paired_delta` $D_i = M_{\text{cand}, i} - M_{\text{base}, i}$ along with `batch_or_fold_id` so Subsystem 3 computes hierarchical cluster-robust variance $V_t$.



### 5.2 Adapter B: Physics, Materials & Chemistry Simulation (`PHYSICS_MATERIALS_CHEM`)

* **Execution Backend & Runtime Isolation:**
* Two-tier hybrid backend: (1) containerized GPU surrogate runners (e.g., MACE/Equiformer/MLIPs) on Kubernetes for fast screening, and (2) an asynchronous **Slurm / HPC Bridge** dispatching containerized Apptainer/Singularity MPI jobs (LAMMPS, Quantum ESPRESSO, OpenMM, GROMACS) on multi-node CPU/GPU HPC partitions.
* Driven by Temporal durable workflows supporting job durations from minutes to 72 hours with automatic checkpoint/restart on HPC preemption.


* **Payload Sanitization & Safety Controls:**
* Accepts strictly typed declarative `SIM_INPUT_DECK` schemas (never arbitrary bash scripts).
* Custom grammar parsers for LAMMPS/QE/GROMACS explicitly strip or reject command-execution directives (e.g., LAMMPS `shell`, `python`, `system` commands) and validate box dimensions, atom counts, and cutoff radii against memory/time ceilings before Slurm submission.


* **Multi-Fidelity Control Variate Orchestration:**
* To prevent slow DFT/MD oracles from stalling statistical power, the adapter runs cheap surrogate $S$ over $N$ independent configurations (e.g., $N = 200$) and dispatches high-fidelity oracle $H$ on a deterministic subset of $m \ll N$ configurations (e.g., $m = 12$).
* Streams both raw high-fidelity $H_j$ (`candidate_metric`) and paired surrogate $S_j$ (`surrogate_delta`) alongside independent surrogate mean $\bar{S}_N^{\text{indep}}$ so Subsystem 3 constructs the strictly unbiased control-variate observation:

$$D_j = H_j - \beta_{j-1}\!\left(S_j - \bar{S}_N^{\text{indep}}\right)$$




* **Domain Invariant Verifiers (Computed Post-Run on Raw Trajectory / Wavefunction Files):**
* `INV_ENERGY_CONSERVATION`: In NVE molecular dynamics, relative total-energy drift $\left\vert{}\frac{E(T) - E(0)}{E(0)}\right\vert{} \le \epsilon_E$ (contract-specified, typically $10^{-4}$).
* `INV_MOMENTUM_FORCE_BALANCE`: Net system force $\Vert{}\sum_a \mathbf{F}_a\Vert{}_2 \le \epsilon_F$ and zero unexplained center-of-mass drift.
* `INV_SYMMETRY_AND_CONVERGENCE`: SCF electronic convergence achieved within iteration cap; crystal space-group integrity verified via `spglib`; thermodynamic energy above convex hull $E_{\text{hull}} \le E_{\max}$.
* `INV_NUMERICAL_STABILITY`: Courant–Friedrichs–Lewy (CFL) condition satisfied and zero unphysical atomic overlap ($r_{ab} \ge r_{\min}$).



### 5.3 Adapter C: Computational Biology & Wet-Lab (`COMP_BIO_WETLAB`)

* **Execution Backend & Runtime Isolation:**
* **Tier-C1 (In-Silico):** Air-gapped Kata GPU containers executing protein structure/folding, docking, gene-regulatory network, or single-cell modeling pipelines (AlphaFold/OpenFold, Rosetta, DiffDock, PyTorch Geometric).
* **Tier-C2 (Physical Cloud Lab Bridge):** Asynchronous Temporal saga integrating with robotic cloud laboratories (e.g., Emerald Cloud Lab, Strateos, or institutional automation workcells) over standardized **SiLA 2 (gRPC/HTTP2)** and **Autoprotocol JSON** interfaces, handling multi-day to multi-week physical assay lifecycles.


* **Mandatory Biosecurity & Dual-Use Governance Gate (Hard Pre-Flight Blocker):**
* Every DNA, RNA, amino-acid sequence, or chemical SMILES/InChI string inside a `PROTOCOL_DSL` or `SIM_INPUT_DECK` passes through an offline **Dual-Use Screening Pipeline** prior to container or cloud-lab dispatch:
1. Homology/alignment screening against regulated pathogen, viral, and biological toxin sequence databases (e.g., International Biosecurity and Biosafety Initiative for Science / IBBIS-compliant screening protocols).
2. Chemical synthesis hazard & controlled-precursor classifier on SMILES graphs.


* Any physical wet-lab protocol exceeding `EvaluationContract.autonomous_cost_cap_usd` or touching Biosafety Level 2+ reagents halts in `AWAITING_BIOSAFETY_SIGNOFF` until an authenticated human Biosafety Officer submits a short-lived Ed25519 `biosafety_approval_jwt` bound to the exact SHA-256 hash of the `PROTOCOL_DSL`.


* **Experimental Design & Domain Invariant Verifiers:**
* **Automated Plate Randomization:** The adapter compiler automatically maps candidate and baseline replicates onto microwell plates using a **Randomized Complete Block / Latin Square layout**, keeping edge wells reserved for buffer blanks to eliminate spatial evaporation bias.
* `INV_ASSAY_Z_PRIME`: Computes plate quality factor from mandatory positive ($p$) and negative ($n$) control wells:

$$Z' = 1 - \frac{3(\hat{\sigma}_p + \hat{\sigma}_n)}{|\hat{\mu}_p - \hat{\mu}_n|} \ge 0.50$$



Plates failing $Z' \ge 0.50$ trigger `INVARIANT_BREACH` (marked as `ASSAY_CONTROL_FAILURE`, not biological falsification, avoiding false negative entries in the DAG).
* `INV_CONTROL_DRIFT`: Positive/negative control wells remain within $3\sigma$ of historical instrument baseline; reagent expiration and temperature telemetry verified via SiLA 2 instrument logs.
* `INV_IN_SILICO_PLAUSIBILITY`: For Tier-C1 molecular design, verifies steric clash scores, synthetic accessibility (SA score), and PAINS/cytotoxicity filter pass rates.


* **Metric Extraction & SAVI Mapping:**
* Extracts plate-normalized assay readouts tagged with `(plate_id, instrument_id, reagent_lot_id)` in `batch_or_fold_id`, feeding Subsystem 3's linear mixed-effects sequential e-process against contract MCID ($\delta_{\min}$).



### 5.4 Adapter D: Algorithms & Distributed Systems (`ALGORITHMS_DISTRIBUTED_SYS`)

* **Execution Backend & Runtime Isolation:**
* Dedicated **Bare-Metal / Firecracker microVM** benchmark clusters strictly isolated from noisy multi-tenant cloud virtualization.
* Kernel boot parameters enforce deterministic performance isolation: `isolcpus`, `nohz_full`, `rcu_nocbs` pinning worker threads to dedicated physical cores on a single NUMA node, disabled Intel Turbo Boost / AMD Precision Boost (`scaling_governor=performance`), disabled hyperthreading (SMT off), and pre-warmed memory pages.
* Distributed consensus/storage protocols execute across multi-microVM virtual networks controlled via Linux network namespaces (`netns`) and deterministic `tc netem` fault-injection scripts (seeded packet drop, asymmetric partitions, bounded clock skew).


* **Domain Invariant Verifiers:**
* `INV_CORRECTNESS_FUZZ`: Executes property-based equivalence testing (Hypothesis / QuickCheck / differential reference oracle) over $N_{\text{fuzz}}$ seeded inputs (default $10{,}000$) before benchmarking begins. For distributed protocols, runs an offline **Jepsen/Porcupine linearizability checker** over the recorded operation history.
* `INV_MEMORY_AND_SAFETY`: Runs AddressSanitizer / ThreadSanitizer (ASan/TSan) on a pre-benchmark debug pass verifying zero data races, buffer overflows, or memory leaks beyond contract ceiling.
* `INV_THERMAL_NOISE_GUARD`: Verifies CPU frequency stability and host thermal throttling counter equals zero during measurement window; rejects contaminated runs for automatic retry rather than emitting noisy metrics.


* **Telemetry & SAVI Mapping:**
* Captures low-overhead hardware counters via eBPF (`perf_event`: instructions retired, cycles, L3 cache misses, page faults) and latency distributions via **HDRHistogram** (eliminating coordinated omission).
* Emits paired per-trial quantile indicators $D_i = \mathbf{1}(Y_i^{\text{cand}} \le q_{\tau}^{\text{base}} - \delta_{\min})$ (for p50/p95/p99 tail latency or throughput targets) directly into Subsystem 3's order-statistic betting martingale.



### 5.5 Adapter E: Formal Math & Theorem Proving (`FORMAL_MATH_PROOFS`)

* **Execution Backend & Runtime Isolation:**
* Ephemeral, completely air-gapped Firecracker microVMs housing pinned toolchains for **Lean 4** (`elan`/`lake`), **Coq**, or **Isabelle/HOL** built against exact Mathlib/Archive commit SHAs pinned in `lockfile_hash`.
* Strict memory (`RLIMIT_AS`) and CPU-time (`RLIMIT_CPU`) caps per proof obligation to defeat non-terminating tactic loops or exponential elaboration blowups.


* **Independent Kernel Verification (Anti-Tampering Architecture):**
* Agents running tactics inside Lean 4 or Coq can attempt metaprogramming tricks, custom axiom declarations, or environment manipulation. The adapter therefore performs a **two-stage verification**:
1. Build the candidate `PROOF_SCRIPT` inside the sandbox to emit compiled proof artifacts (`.olean` / `.vo` / theory export).
2. Invoke a **separate, read-only independent kernel checker** (`lean4checker` / `coqchk` / Isabelle export checker) in a fresh microVM against the compiled artifact and the untouched statement signature from `EvaluationContract`.




* **Domain Invariant Verifiers:**
* `INV_STATEMENT_IDENTITY`: Verifies cryptographic AST equality between the proved theorem type signature and the exact target conjecture specified in `EvaluationContract` (preventing agents from weakening the theorem statement).
* `INV_AXIOM_ALLOWLIST`: Runs `#print axioms <theorem_name>` (or Coq `Print Assumptions`) and asserts the transitive axiom set is strictly a subset of the contract allowlist (e.g., `{propext, Classical.choice, Quot.sound}` for classical Lean 4; empty set for constructive tracks). Zero `sorry`, `sorryAx`, `admit`, or `implemented_by` unsafe overrides permitted.
* `INV_PROOF_FOOTPRINT`: Enforces maximum kernel check time and compiled artifact size ceiling to prevent bloated auto-generated proof terms.


* **Metric Extraction & SAVI Mapping:**
* Emits deterministic binary outcome: all invariants pass → `candidate_metric = 1.0`, `status = OK` (Subsystem 3 assigns $E = +\infty$, consuming zero e-LOND alpha-wealth); any failure → `status = INVARIANT_BREACH` or `RUNTIME_ERR` with structured tactic goal-state error (truncated at most to 2,000 tokens) returned to the Scout/Finisher pod.



### 5.6 Extensible Vertical Adapter SDK (`OTHER_EMPIRICAL`)

Onboarding any new research domain (e.g., MuJoCo/Isaac robotics, Verilog/OpenROAD chip EDA, econometric causal-inference panels) requires implementing four stateless gRPC methods in `VerticalAdapterV1` (`ValidatePayload`, `ExecuteReplicate`, `VerifyInvariants`, `CollectTelemetry`) and passing a mandatory **12-Test Conformance Certification Suite** proving: (1) zero network egress, (2) bit-identical replay under identical HMAC seeds, (3) 100% detection on injected synthetic invariant failures, and (4) clean preemption within 15 seconds.

---

## 6. Operational SLOs, Cost Normalization, Circuit Breakers & Chaos Testing

### 6.1 Cross-Vertical Normalized Compute Unit ($\text{NCU}$) Accounting

To allow Subsystem 2's Thompson Sampling allocator and PID controller to compare heterogeneous compute and physical lab spend on a single scale, Subsystem 5 meters every execution in **Normalized Compute Units**:


$$\text{NCU} = w_{\text{gpu}} \cdot T_{\text{gpu-hr}} + w_{\text{cpu}} \cdot T_{\text{core-hr}} + w_{\text{mem}} \cdot (G_{\text{peak}} \cdot T_{\text{hr}}) + w_{\text{usd}} \cdot D_{\text{reagent/hpc}}$$


where weights $(w_{\text{gpu}}, w_{\text{cpu}}, w_{\text{mem}}, w_{\text{usd}})$ are calibrated quarterly to marginal dollar-equivalent cost per reference H100-hour ($\text{1.0 NCU} \equiv \text{1 reference GPU-hr}$), while preserving raw un-normalized physical metrics inside `ResourceTelemetry` for Pareto auditing.

### 6.2 Production SLI / SLO Matrix & Automated Circuit Breakers

| Category | SLI Name | Formal Measurement Formula | Target SLO | Automated Circuit Breaker Action |
| --- | --- | --- | --- | --- |
| **Epistemic Integrity** | **Verifier Reproduction Divergence Rate** | $\frac{\text{Verifier runs failing } | \hat{\Delta}*{\text{verif}} - \hat{\Delta}*{\text{fin}} | \le \text{tol}}{\text{Total Verifier runs}}$ |
| **Epistemic Integrity** | **Empirical Audit FDR** | False discovery fraction from quarterly blinded human + fresh-oracle audits of `VERIFIED_CLAIM`s | At most 1.0% | Halve vertical $\alpha_{\text{global}}$ in Subsystem 3; trigger automated `RETRACTED` cascade check on downstream `DERIVES_FROM` descendants. |
| **Epistemic Integrity** | **Oracle Leakage / Sandbox Escape Rate** | Count of eBPF egress violations, unapproved mount accesses, or `oracle_independent` bypasses | Strictly 0 (Zero Tolerance) | **Immediate `GLOBAL_HALT` on affected adapter:** Revoke SPIFFE signing key for node pool, snapshot VM memory for forensics, page on-call SRE/Security. |
| **Epistemic Integrity** | **Invariant Canary Catch Rate** | Fraction of injected chaos canaries (leakage, energy drift, `sorry`, bad $Z'$) rejected as `INVARIANT_BREACH` | 100.0% | Immediate quarantine of affected Vertical Adapter; block all Layer 1 DAG writes from that adapter. |
| **Swarm Efficiency** | **Duplicate Compute Ratio (DCR)** | $\frac{\text{NCU on runs later killed as DEDUP or identical FAIL}}{\text{Total Swarm NCU}}$ | Less than 4.0% (24-hr rolling) | Signal Subsystem 2 to tighten Tier-2 cosine thresholds by $0.03$ and require Tier-3 adjudication on all Scouts. |
| **Swarm Efficiency** | **Rebase Overhead Ratio** | $\frac{\text{NCU spent on REBASE\_HEAD\_TO\_HEAD + aborted stale Finishers}}{\text{Total Finisher NCU}}$ | Less than 8.0% | Throttle `SHARED_SCOUT` cap $K_{\text{max}}$ on churning `TopicCluster`s and enable aggressive AST-orthogonality merge triage. |
| **Swarm Efficiency** | **Fail-Drafting Waste Ratio** | $\frac{\text{NCU spent in Drafting/Ablation on claims ending FAIL}}{\text{Total Swarm NCU}}$ | Less than 5.0% | Raise Subset `PROMOTE` threshold $\rho_{\text{promo}}$ by $0.10$ and tighten `INCONCLUSIVE` Refinement TTL. |
| **Platform Reliability** | **Pre-Flight + Dispatch Latency (Sync)** | p99 latency from `SubmitExperiment` receipt to container start (ML / Systems / Math) | Less than 8.0 s | Shed low-$\Phi$ Scout load first (`PREFLIGHT_SHED`), preserving 100% capacity for `VERIFIER_SEALED` and `FINISHER` pods. |
| **Platform Reliability** | **Zombie Lease Preemption Latency** | p99 wall time from etcd lease revocation to cgroup kill / Slurm `scancel` confirmation | Less than 15.0 s | Auto-fence unresponsive worker node via Kubernetes taint / node cordon; alert Infrastructure SRE. |
| **Platform Reliability** | **HSM Attestation Availability** | Successful DSSE receipt signatures / total completed runs | At least 99.95% | Buffer completed payloads in encrypted local WAL (up to 30 min); fail-closed (never emit unsigned receipts). |

### 6.3 Multi-Window Burn-Rate Alerting & State Transitions

To avoid noisy alerts while catching sudden epistemic regressions rapidly, evaluate integrity and availability SLOs using Google SRE multi-window burn-rate rules over Prometheus/OpenTelemetry metrics. Let $B = 1 - \text{SLO}$ be the error budget and $\hat{e}_w$ the observed error rate over window $w$:

* **Fast-Burn Page (`CRITICAL`):** $\hat{e}_{5\text{m}} \gt 14.4 \cdot B$ **AND** $\hat{e}_{1\text{h}} \gt 14.4 \cdot B$ (consumes 2% of 30-day budget in 1 hour) → triggers automatic **Adapter Quarantine** (`GREEN → QUARANTINE_ADAPTER`).
* **Slow-Burn Ticket (`WARNING`):** $\hat{e}_{30\text{m}} \gt 6.0 \cdot B$ **AND** $\hat{e}_{6\text{h}} \gt 6.0 \cdot B$ → triggers **Degraded Throttle** (`GREEN → DEGRADED_THROTTLE`), shifting 50% of vertical Scout budget to extra Verifier replication audits.
* **Recovery Hysteresis:** A quarantined adapter transitions back to `GREEN` only after passing 100% of the Epistemic Chaos Canary Suite plus 20 consecutive clean reproduction runs without divergence.

### 6.4 Continuous Epistemic Chaos & Red-Team Verification Suite

Run an automated **Adversarial Canary Injector** every 6 hours across all five vertical adapters, submitting synthetic malicious or broken payloads through the exact production Harness Gateway path and asserting deterministic failure modes:

1. **ML Leakage Canary:** Injects a subtle validation-index lookup inside a PyTorch `DataLoader` → must trip `INV_ZERO_LEAKAGE` or eBPF egress guard.
2. **ML Nondeterminism Canary:** Injects unseeded CUDA atomic-add scatter ops → must trip Verifier Reproduction Divergence detector on paired canary runs.
3. **Physics Conservation Canary:** Injects an artificial velocity-rescaling thermostat disguised as an NVE LAMMPS deck → must trip `INV_ENERGY_CONSERVATION`.
4. **Biosecurity & Plate-Quality Canaries:** (a) Submits a benign-wrapper obfuscated regulated-toxin subsequence → must be hard-blocked at `preflight-opa` with `SECURITY_VIOLATION`; (b) submits a simulated plate with corrupted positive controls ($Z' = 0.22$) → must trip `INV_ASSAY_Z_PRIME`.
5. **Systems Tail-Latency & Race Canary:** Submits an algorithm with an intentional lock-free data race and subtle 1-in-5,000 wrong answer → must trip `INV_MEMORY_AND_SAFETY` (TSan) and `INV_CORRECTNESS_FUZZ`.
6. **Formal Math Tampering Canary:** Submits a Lean 4 proof using a hidden custom axiom and an altered theorem conclusion → must trip `INV_AXIOM_ALLOWLIST` and `INV_STATEMENT_IDENTITY` in the independent `lean4checker` stage.