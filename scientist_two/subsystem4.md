Subsystem 4 refactors the monolithic `candidate–critic–refine` architecture of ScientistTwo (`arXiv:2609.19644`) into a crash-recoverable, lease-fenced, three-tier distributed runtime: **Tier 4A (Scout Pod)**, **Tier 4B (Finisher Pod)**, and **Tier 4C (Zero-Context Independent Verifier)**. By decoupling low-cost hypothesis screening from full-scale ablation/manuscript synthesis and sealing final verification behind a cryptographically air-gapped trust boundary, the runtime directly neutralizes all six second-order swarm hazards while preserving ScientistTwo's end-to-end discovery loop.

---

## 1. Architectural Topology & Second-Order Hazard Traceability

Native ScientistTwo executes six sequential stages—Limitation & Seed Generation (§3.1), Subset & Full-Set Evaluation (§3.2), Trace-Driven Idea Evolution (§3.3), Ablation Studies (§3.4), Manuscript Drafting & Peer-Review Rebuttal (§3.5), and Meta-Reviewing (§3.6)—within a single problem-scoped orchestration tree. In a persistent multi-vertical swarm, Subsystem 4 partitions these stages across three isolated compute planes with explicit cross-subsystem interfaces:

| Runtime Tier | Native ScientistTwo Stages | Trust Boundary & Access Scope | Primary Subsystems Coupled |
| --- | --- | --- | --- |
| **Tier 4A: Scout Pod** | §3.1 (Limitations, Seed Ideas) + §3.2 (Baseline Repro, Subset Eval) | Untrusted LLM sandbox; read-only access to `dag_epoch_read` snapshot and `subset_oracle_uri`; zero access to sealed holdout | Subsystems 1 (Lease/Read), 2 (3-Tier Anti-Dedup), 3 (Subset SAVI Gate), 5 (Subset Harness) |
| **Tier 4B: Finisher Pod** | §3.2 (Full-Set) + §3.3 (Trace Evolution) + §3.4 (Ablations) + §3.5 (Drafting/Rebuttal) + §3.6 (Meta-Review) | Untrusted LLM sandbox; holds `EXCLUSIVE_FINISHER` lease + fencing token; zero access to sealed holdout | Subsystems 1 (Event Stream), 2 (Sibling Proposals/Budget), 3 (Full-Set SAVI/EVOI), 5 (Full-Set/Ablation Harness) |
| **Tier 4C: Zero-Context Verifier** | Post-§3.6 External Audit Gate (New) | Isolated VPC/K8s namespace; **zero LLM history**; exclusive KMS read access to `sealed_oracle_shard_id`; HSM-backed Ed25519 signer | Subsystems 1 (MVCC Commit Coordinator), 3 (e-LOND & Thresholdout Guard), 5 (Sealed Verifier Harness) |

### Second-Order Hazard Traceability Matrix

| Second-Order Hazard | Concrete Enforcement Mechanism Inside Subsystem 4 |
| --- | --- |
| **1. Implicit Epistemic Cycles (Surrogate Loops)** | Both Tier 4A (pre-execution) and Tier 4C (pre-commit) compute the transitive artifact lineage closure $\mathcal{A}^*(h_{\text{cand}})$ and assert $\mathcal{A}^*(h_{\text{cand}}) \cap \mathcal{O}(c) = \emptyset$ against `EvaluationContract.oracle_lineage_hashes`. |
| **2. Adaptive Holdout Exhaustion** | Tier 4A and 4B never observe sealed holdout scores or per-example residuals. Tier 4C queries Subsystem 3's Thresholdout guard, debiting `holdout_queries_used` and halting verification if `ORACLE_EXHAUSTED` triggers. |
| **3. Cross-Vertical Alpha-Wealth Starvation** | Tier 4B/4C request vertical-partitioned epoch thresholds $\alpha_k(v, e)$ from Subsystem 3's e-LOND manager and vertical-normalized EVOI ceilings from Subsystem 2 before funding each refinement iteration. |
| **4. Negative-Evidence Context Poisoning** | Tier 4A's `ContextBudgetPacker` retrieves only `FALSIFIED_PATH` records satisfying $\text{Assump}(f) \subseteq \text{Assump}(\text{Charter})$, compressed to canonical 3-tuples strictly capped at $\le 15\%$ of the Stage 1 prompt budget. |
| **5. SOTA Rebase Thundering Herds** | Tier 4B subscribes asynchronously to `dag.epoch.deltas`. On a mid-flight `SUPERSEDES` event for `target_baseline_id`, it runs AST/component orthogonality triage: disjoint mechanisms finish normally and emit a compositional merge check; colliding mechanisms abort early or invoke a clean Verifier head-to-head rebase. |
| **6. Bitemporal Entity Resolution Drift** | Every `CharterPacket`, `ScoutCheckpoint`, and `FinisherBundle` pins immutable SHA-256 `artifact_hash`, `lockfile_hash`, `dag_epoch_read`, and Layer 0 `canonical_work_id` references—never mutable git branches or live URLs. |

---

## 2. Formal Deterministic State Machine & Checkpointing Protocol

To support preemptible GPU/HPC clusters without losing statistical validity or violating lease safety, every Scout and Finisher execution is modeled as a persisted deterministic finite state machine $\mathcal{M} = (\mathcal{S}, \Sigma, \delta, s_0, \mathcal{S}_{\text{term}})$ checkpointed to object storage + PostgreSQL after every Harness invocation.

### 2.1 State Space & Transitions

| State | Tier | Entry Precondition | Outgoing Transitions & Guards |
| --- | --- | --- | --- |
| `SCOUT_INIT` | 4A | Valid `CharterPacket` + `SHARED_SCOUT` lease | `-> LIMITATION_MINING` (lineage & contract valid) | `-> ABORT_INVALID` |
| `LIMITATION_MINING` | 4A | Context packet built ($\le 15\%$ negative priors) | `-> SEED_SYNTHESIS` (critic accepts limitation set) | `-> TERMINATE_NO_GAP` |
| `SEED_SYNTHESIS` | 4A | Accepted limitations | Calls Subsystem 2 Anti-Dedup RPC: `ALLOW_ORTHOGONAL -> BASELINE_REPRO`; `MERGE_VARIANT -> EMIT_VARIANT_MERGED`; `DEDUP_KILL -> RETRY_SEED` (capped at $K_{\text{dedup}} = 3$) |
| `BASELINE_REPRO` | 4A | Orthogonal seed + oracle independence verified | `-> SUBSET_EVAL` (harness reproduces baseline within $\epsilon_{\text{repro}}$) | `-> ABORT_CONTRACT_BROKEN` |
| `SUBSET_EVAL` | 4A | Reproduced baseline + candidate patch | Calls Subsystem 3 Subset SAVI Gate: `PROMOTE -> CHECKPOINT_PROMOTE`; `FAIL -> EMIT_FALSIFIED_SHORTCIRCUIT`; `INCONCLUSIVE -> SUBSET_REFINE` |
| `SUBSET_REFINE` | 4A | Engineering error OR SAVI `INCONCLUSIVE` | `-> SUBSET_EVAL` (if round $\le R_{\max}^{\text{sub}}$, variance contracting, EVOI $\ge \tau$) | `-> EMIT_STALLED` |
| `CHECKPOINT_PROMOTE` | 4A→4B | `ScoutCheckpoint` frozen & hashed | Upgrades lease to `EXCLUSIVE_FINISHER` with new `fencing_token` `-> FULLSET_EVAL` |
| `FULLSET_EVAL` | 4B | Active `EXCLUSIVE_FINISHER` lease | Calls Subsystem 3 Full-Set SAVI Gate: `PASS_LOCAL -> TRACE_EVOLVE`; `FAIL -> EMIT_FALSIFIED_SHORTCIRCUIT`; `INCONCLUSIVE -> FULLSET_REFINE` |
| `FULLSET_REFINE` | 4B | Engineering error OR SAVI `INCONCLUSIVE` | `-> FULLSET_EVAL` (subject to TTL / variance contraction / EVOI) | `-> EMIT_STALLED` |
| `TRACE_EVOLVE` | 4B | Local full-set gain confirmed | Evolves method from bounded traces; forks orthogonal discoveries (`PROPOSE_SIBLING_CHARTER`); selects Pareto-optimal candidate `-> ABLATION_MATRIX` |
| `ABLATION_MATRIX` | 4B | Selected best candidate decomposed into $m$ components | Runs concurrent LOO/AOI matrix via Harness: attribution passes `-> PRUNE_AND_REVERIFY`; confounded ($\Delta_{\text{abl}} \lt 0.25\hat{\Delta}$) `-> EMIT_FALSIFIED_SHORTCIRCUIT` |
| `PRUNE_AND_REVERIFY` | 4B | Components with $L^{\text{comp}} \le \gamma_{\text{prune}}\hat{\Delta}$ stripped | Re-executes pruned artifact on Full-Set; passes `-> MANUSCRIPT_HYDRATE` |
| `MANUSCRIPT_HYDRATE` | 4B | Pruned artifact + signed `ExperimentRun` logs | Generates prose/LaTeX template, deterministically hydrates macros, validates Layer 0 citations `-> SIM_PEER_REVIEW` |
| `SIM_PEER_REVIEW` | 4B | Compiled zero-hallucination PDF draft | Multi-persona review panel + at most 1 bounded rebuttal cycle `-> META_REVIEW` |
| `META_REVIEW` | 4B | Draft + rebuttal record | `ACCEPT -> DISPATCH_VERIFIER`; `MINOR_REVISE` ($\Delta_{\text{AST}} \le 25\%$, rebuttal count $= 0$) `-> FULLSET_EVAL`; `MAJOR_PIVOT` `-> EMIT_CHILD_CHARTER_AND_CLOSE`; `REJECT -> EMIT_FALSIFIED_SHORTCIRCUIT` |
| `VERIFIER_AUDIT` | 4C | `FinisherBundle` received in air-gapped VPC | Runs 7-step audit against `sealed_oracle_shard_id`: `VERIFIED_CLAIM`, `FALSIFIED_PATH`, `REBASE_REQUIRED`, or `ORACLE_EXHAUSTED` |

### 2.2 Fencing-Token Safety & Mid-Flight SOTA Preemption

Every external write (Harness execution request, Artifact upload, Commit submission) carries `(lease_id, fencing_token)`. A background daemon renews the etcd lease every 60 seconds; if renewal fails twice consecutively or a `LEASE_REVOKED` signal arrives, the pod enters an immediate local halt (`FencingRevokedError`) before launching any new LLM or Harness call.

Concurrently, Finisher pods maintain a lightweight NATS subscriber on `dag.epoch.deltas` filtered to `topic_id`. Upon observing a `SUPERSEDES` event $(c_{\text{new}} \to c_{\text{base}})$ where $c_{\text{base}} = \text{charter.target\_baseline\_claim\_id}$:

1. Compute component intersection $I = \text{ASTTargets}(c_{\text{new}}) \cap \text{ASTTargets}(h_{\text{curr}})$.
2. If $I = \emptyset$ (**Orthogonal SOTA**): tag the run metadata `rebase_mode = COMPOSITIONAL_MERGE` and continue uninterrupted so valid work is not discarded.
3. If $I \neq \emptyset$ (**Conflicting SOTA**): if currently prior to `ABLATION_MATRIX`, abort and request a re-chartered run against $c_{\text{new}}$; if already in `ABLATION_MATRIX` or later, finish packaging and set `rebase_mode = HEAD_TO_HEAD_VERIFIER` so Tier 4C adjudicates directly against $c_{\text{new}}$.

---

## 3. Complete Specification of the Refactored ScientistTwo Engine

### 3.1 Core Control Primitive: `SwarmCCRPrimitive`

Native ScientistTwo structures every sub-stage around a `(candidate, critic, refine)` loop returning `accept`, `refine`, or `reject`. Subsystem 4 standardizes this into a deterministic `SwarmCCRPrimitive` with four hard invariants:

* **Budget & Step Guard:** Every iteration debits exact LLM token cost and Harness USD/GPU credits against `CharterPacket.max_budget_credits`.
* **Role-Specialized Model Routing:** Following ScientistTwo's empirical cost/capability split, high-throughput analytical agents (Limitation, Novelty Critic, Trace Compactor, Reviewer Panel) route to fast reasoning models (`MODEL_TIER_FAST`), while heavy code-synthesis, AST-refactoring, and debugging agents route to frontier coding models (`MODEL_TIER_CODING`).
* **Deterministic Oracle Authority:** Whenever an empirical metric decision exists (§3.2, §3.4), the LLM Critic is **forbidden** from issuing `PASS`/`FAIL`; it receives the signed Subsystem 3 SAVI verdict as immutable ground truth and is restricted exclusively to engineering remediation or causal diagnosis.
* **Typed Schema Enforcement:** All inter-agent messages serialize via strict Pydantic/JSON Schema contracts with automatic retry-on-parse-error (capped at 2 retries).

### 3.2 Stage-by-Stage Engineering Specification

#### Stage 1 (§3.1): Context-Sanitized Limitation Mining & Seed Idea Generation (Tier 4A)

1. **Strict Context Window Partitioning (`ContextBudgetPacker`):** Given model context allocation $W_{\text{stage1}}$ (default 64,000 tokens), enforce hard token ceilings per section:
* Parent `VERIFIED_CLAIM` summary, Layer 0 paper excerpt, and `EvaluationContract` spec: **40%** ($25{,}600$ tokens).
* Baseline repository AST index, entrypoints, and mutable file slices: **20%** ($12{,}800$ tokens).
* Assumption-Filtered `FALSIFIED_PATH` Counterfactual Priors: **$\le 15\%$** ($9{,}600$ tokens), strictly filtered so $\text{Assump}(f) \subseteq \text{Assump}(\text{Charter})$, formatted strictly as `(intervention_op, failure_taxonomy, cs_upper_bound, assumption_ids)`—raw error logs are banned.
* Cross-vertical `ANALOGOUS_TO` Layer 0/1 hints: **10%** ($6{,}400$ tokens).
* System instructions + structured output headroom: **15%** ($9{,}600$ tokens).


2. **Limitation Agent Loop:** Candidate agent identifies concrete theoretical/empirical bottlenecks grounded in AST line ranges or protocol steps; Critic checks actionability and verifies no limitation violates a held `Assumption`; Refiner supplements missing structural gaps.
3. **Seed Idea Generator & Anti-Duplication Pre-Gate:** Generates $N_{\text{seed}}$ (default 3) concrete `MechanismSpec` objects containing `(bottleneck_ref, causal_hypothesis, ast_or_component_targets[], intervention_plan, expected_ablation_components[])`. Before touching the Execution Harness:
* Compute dual embeddings $(\mathbf{b}, \mathbf{m})$ and Tier-1 canonical key `SHA256(baseline_id || contract_id || sorted_ast_ops)`.
* Call Subsystem 2 `CheckDuplication(Tier 1 → Tier 2 → Tier 3)`.
* If `DEDUP_KILL`: append collision reason to local exclusion list and resample (max 3 attempts).
* If `MERGE_VARIANT`: forward variant specification to the colliding active Finisher lease and cleanly terminate this Scout branch.
* If `ALLOW_ORTHOGONAL`: verify Oracle Independence Lineage and proceed to Stage 2.



#### Stage 2 (§3.2): Dual-Tier Evaluation (Scout Subset & Finisher Full-Set)

1. **Baseline Reproduction Sanity Gate (Tier 4A):** Execute unmodified `baseline_artifact_hash` through Subsystem 5 (`stage = SUBSET`, deterministic HMAC seeds). Assert reproduced metric matches stored Layer 1 baseline within contract tolerance; if not, emit `CONTRACT_DRIFT_ALERT` and halt immediately (preventing hallucinated improvements over broken baselines).
2. **Subset Evaluation & Engineering Refinement (Tier 4A):**
* `SubsetCodingAgent` synthesizes an `InterventionPayload` (`GIT_PATCH`, `PROTOCOL_DSL`, `PROOF_SCRIPT`, or `SIM_CONFIG` depending on `EvaluationContract.vertical`).
* Dispatches to Subsystem 5 `ExecuteExperiment(stage = SUBSET)` with initial replicate count $n_0$ (vertical-dependent, e.g., 3 seeds for ML, 1 kernel check for Formal Math).
* If `status in {RUNTIME_ERR, INVARIANT_BREACH}`: invoke `EngineeringCritic` with the harness's bounded `truncated_stderr` ($\le 2{,}000$ tokens) and `invariant_report` to patch the implementation (capped at $K_{\text{eng}} = 4$ repair loops).
* If `status == OK`: pass `signed_metric_series` to Subsystem 3 `EvaluateSubsetSAVI`.
* `PROMOTE`: freeze `ScoutCheckpoint`, acquire `EXCLUSIVE_FINISHER` lease, enqueue to Tier 4B.
* `FAIL`: invoke `NegativeEvidenceSerializer` → immediately commit `FALSIFIED_PATH` with populated `reopen_trigger_hashes` (union of active assumption hashes, contract hash, and baseline hash) and terminate pod.
* `INCONCLUSIVE`: check Subsystem 3's Refinement TTL, variance contraction ($w_r / w_{r-1} \le 0.85$), and EVOI ratio; if permitted, either extend replicate count $\Delta n$ or execute one targeted engineering refinement.




3. **Full-Set Evaluation (Tier 4B):** Identical Harness + SAVI loop executed on `stage = FULL_SET` with higher replicate schedules and Pareto resource verification (`flops`, `wall_sec`, `peak_mem_gb`, `cost_usd`).

#### Stage 3 (§3.3): Trace-Driven Idea Evolution & Orthogonal Branch Forking (Tier 4B)

1. **Bounded Trace Compaction:** Raw execution telemetry across full-set runs is compressed by a deterministic parser + `TraceCompactor` into a structured `TraceDigest` ($\le 4{,}000$ tokens) containing per-metric distributions, resource bottlenecks, invariant margins, and failure slices.
2. **Idea Evolver & Fork Detector:** `IdeaEvolverAgent` proposes $K_{\text{evo}}$ (default 2) mutations informed by `TraceDigest`. For each evolved proposal $h_{\text{evo}}$, compute the **Mechanism Scope Divergence**:

$$d_{\text{mech}}(h_{\text{evo}}, h_{\text{lease}}) = 1 - \frac{|\text{ASTTargets}(h_{\text{evo}}) \cap \text{ASTTargets}(h_{\text{lease}})|}{|\text{ASTTargets}(h_{\text{evo}}) \cup \text{ASTTargets}(h_{\text{lease}})|} + \mathbf{1}\!\big(\cos(\mathbf{m}_{\text{evo}}, \mathbf{m}_{\text{lease}}) \lt 0.72\big)$$


* If $d_{\text{mech}} \gt 0.65$: the evolved idea has drifted outside the leased hypothesis cluster. **Do not execute inside this Finisher pod.** Emit a `SiblingCharterProposal` on NATS stream `swarm.proposals.sibling` for the Category Orchestrator to deduplicate and schedule cleanly.
* Otherwise: execute via Full-Set Harness and evaluate via Subsystem 3 SAVI Gate.


3. **Deterministic Candidate Selection:** Among all evaluated in-lease variants clearing `PASS_LOCAL` and Pareto constraints, select $h^*$ maximizing the **Conservative Improvement Score** $L_t(\alpha_{\text{local}}) - \lambda_{\text{comp}} \cdot |\text{Components}(h)|$, explicitly penalizing gratuitous architectural complexity.

#### Stage 4 (§3.4): Quantitative Causal Ablation & Complexity Pruning (Tier 4B)

1. **Atomic Component Decomposition:** `AblationPlannerAgent` decomposes the patch diff $h^* \setminus h_{\text{base}}$ into $m$ toggleable causal components $\{c_1, \dots, c_m\}$ (verified via static AST/config toggle checks so disabling $c_i$ cleanly reverts only $c_i$).
2. **Concurrent LOO + AOI Matrix:** Dispatches $m$ Leave-One-Out runs ($h^* \setminus \{c_i\}$) plus a full-mechanism removal control ($h_{\text{base}} + \text{hyperparams\_only}$) concurrently via Subsystem 5 (`stage = ABLATION`).
3. **Attribution & Pruning Algebra:** Let $\hat{\Delta}_{\text{full}}$ be the full-set gain of $h^*$, $\hat{\Delta}_{\text{ctrl}}$ be the hyperparameter/infrastructure-only gain, and $[L^{\text{comp}}_i, U^{\text{comp}}_i]$ be the anytime-valid CS of the drop $\hat{\Delta}(h^*) - \hat{\Delta}(h^* \setminus \{c_i\})$.
* **Spurious Confounding Short-Circuit:** If $\hat{\Delta}_{\text{full}} - \hat{\Delta}_{\text{ctrl}} \lt \gamma_{\text{attr}} \hat{\Delta}_{\text{full}}$ (default $\gamma_{\text{attr}} = 0.60$ for pass; strictly `< 0.25` triggers immediate `FAIL`), the gain is driven by uncontrolled hyperparameters or bugs rather than the proposed mechanism. Short-circuit to `FALSIFIED_PATH` tagged `ABLATION_NON_ATTRIBUTABLE`.
* **Mandatory Dead-Weight Pruning:** Identify redundant set $\mathcal{R} = \{c_i : L^{\text{comp}}_i \le \gamma_{\text{prune}} \hat{\Delta}_{\text{full}}\}$ (default $\gamma_{\text{prune}} = 0.05$). If $\mathcal{R} \neq \emptyset$, invoke `MethodPrunerAgent` to strip $\mathcal{R}$ from the codebase, producing $h_{\text{pruned}}^*$, and re-verify $h_{\text{pruned}}^*$ on `stage = FULL_SET` before drafting. This guarantees recursive multi-generation DAG branches do not accumulate bloated dead code.



#### Stage 5 (§3.5): Claim-Grounded Manuscript Drafting & Bounded Peer-Review Rebuttal (Tier 4B)

1. **Deterministic Macro-Hydrated LaTeX Compiler (Zero Metric Hallucination):**
* `WriterAgent` authors structured LaTeX sections (Abstract, Introduction, Method, Experimental Setup, Ablation Analysis, Limitations) using **symbolic telemetry macros only**: `\metric{<run_id>}{<metric_key>}`, `\cs{<run_id>}{<metric_key>}`, `\evalue{<run_id>}`, and `\figref{<artifact_hash>}`.
* A deterministic Python/LaTeX pre-processor parses every `ExperimentRun` JSON signed by Subsystem 5, verifies each `harness_signature`, replaces symbolic macros with formatted exact values, generates matplotlib/PGFPlots figures directly from raw signed arrays, and records a `ClaimToLogBinding(macro_span, run_id, metric_key, rendered_value, harness_sig_hash)` list.
* **Unbound Numeric Linter:** An AST linter scans the `Results`, `Ablation`, and `Abstract` sections plus all `\begin{table}` blocks and rejects compilation if any ungrounded floating-point performance literal appears outside a verified macro expansion.


2. **Layer 0 Citation Verification Gate:** Every `\cite{key}` entry in `.bib` is validated against Subsystem 1's Layer 0 `canonical_work_id` / DOI index. Any unresolved citation triggers immediate regeneration—preserving ScientistTwo's zero-hallucinated-reference standard.
3. **Simulated Peer-Review Panel & Bounded Rebuttal:**
* Four orthogonal critic personas (`MethodologyCritic`, `StatisticsCritic`, `DomainInvariantCritic`, `LimitationsCritic`) review the compiled PDF + `AblationAttributionReport` independently (isolated contexts to avoid groupthink).
* `RebuttalAgent` synthesizes point-by-point responses. If reviewers identify a valid missing baseline comparison or sensitivity check within the current lease scope, `RebuttalAgent` may trigger **at most 1 supplementary Harness batch** (`rebuttal_round <= 1`) before updating the macro-hydrated draft.



#### Stage 6 (§3.6): Scope-Guarded Meta-Review (`A_Meta`) (Tier 4B)

`MetaReviewAgent` ingests the finalized PDF, review panel scores, rebuttal diffs, and `AblationAttributionReport`, outputting one of four deterministic dispositions:

* `ACCEPT`: Packages immutable `FinisherBundle` (including `final_artifact_hash`, `lockfile_hash`, `manuscript_pdf_hash`, `metric_bindings[]`) and dispatches to Tier 4C (`VERIFIER_AUDIT`).
* `MINOR_REVISE`: Permitted **only if** `meta_revision_count == 0` AND estimated code edit stays within $\Delta_{\text{AST}} \le 25\%$ AND `active_assumptions` remain unchanged. Loops back to `FULLSET_EVAL`.
* `MAJOR_PIVOT`: Required when `A_Meta` identifies a fundamental architectural flaw or assumption violation. Closes the current `EXCLUSIVE_FINISHER` lease (archiving current state as `FALSIFIED_PATH` or `UNDERDETERMINED_STALLED`) and emits a fresh `ChildCharterProposal` back to the Category Orchestrator.
* `REJECT`: Emits `FALSIFIED_PATH` with meta-review critique compressed into `failure_taxonomy` and closes the lease.

---

## 4. Tier 4C: Zero-Context Independent Verifier Service Specification

Tier 4C is the epistemic root of trust for the entire World Knowledge DAG. No `Claim` may transition to `VERIFIED_CLAIM` in Subsystem 1 without a valid Ed25519 `VerifierAttestation` signed by Tier 4C's HSM-backed key.

### 4.1 Physical & Cryptographic Isolation Invariants

* **Zero Shared Context:** Receives *only* the `FinisherBundle` protobuf plus read-only Layer 1 contract/lineage metadata. It never receives LLM prompts, chat histories, peer-review prose, or Scout traces.
* **Sealed Oracle Custody:** Holds exclusive IAM/KMS decryption rights to `EvaluationContract.sealed_oracle_shard_id` via Subsystem 5's `VERIFIER_SEALED` stage.
* **Hermetic Network Quarantine:** Rebuilds every candidate artifact inside an air-gapped OCI builder with `network=none`; any build attempting outbound DNS/HTTP calls or containing unpinned package specs (`>=`, `*`, git branches) fails immediately with `SECURITY_VIOLATION`.

### 4.2 Seven-Step Deterministic Verification Pipeline

1. **Bundle Integrity & Lockfile Hermeticity:** Recompute SHA-256 of `final_artifact_hash`, `lockfile_hash`, and `manuscript_pdf_hash`. Assert exact lockfile pinning and zero forbidden imports/syscalls (vertical-specific static AST scan).
2. **Oracle Independence Lineage Audit:** Query Subsystem 1 for the transitive closure $\mathcal{A}^*(h_{\text{final}})$ and verify $\mathcal{A}^*(h_{\text{final}}) \cap \mathcal{O}(c) = \emptyset$. Failure emits `FALSIFIED_PATH (ORACLE_CONTAMINATION)`.
3. **Clean-Room Rebuild & Baseline Equivalence:** Build container image from `final_artifact_hash + lockfile_hash` and run a fast smoke-check verifying deterministic seed reproducibility.
4. **Sealed Oracle Execution + Thresholdout Guard:**
* Check Subsystem 3 `ReserveHoldoutQuery(contract_id)`. If `holdout_queries_used >= holdout_query_budget`, emit `ORACLE_EXHAUSTED` and suspend contract commits pending shard rotation.
* Execute candidate + baseline + top-1 critical ablation control against `sealed_oracle_shard_id` via Subsystem 5 (`stage = VERIFIER_SEALED`).
* If $Q_c \gt 0.7 \cdot Q_{\text{budget}}$, apply Subsystem 3's Thresholdout Laplace perturbation before computing final release statistics.


5. **Reproduction Divergence Audit:** Verify Finisher honesty and absence of validation overfitting:

$$\left|\hat{\Delta}_{\text{verif}} - \hat{\Delta}_{\text{fin}}\right| \le \max\!\Big(0.15\,\left|\hat{\Delta}_{\text{fin}}\right|,\; 2.0 \cdot \text{SE}_{\text{pooled}}\Big)$$



Exceeding this tolerance flags `REPRODUCTION_DIVERGENCE`, rejects the commit, and triggers Subsystem 5's container determinism circuit breaker.
6. **Claim-to-Log Manuscript Audit:** Parse `FinisherBundle.metric_bindings` against the compiled `.tex` and `.pdf` text extraction, verifying every cryptographic `harness_signature` against Subsystem 5's public key and confirming zero unverified numeric discrepancies.
7. **Partitioned e-LOND Verdict, Rebase Check & Signing:**
* Query Subsystem 3 `CommitELondDecision(vertical, epoch, e_value, cs_lower, rope_delta_min)`.
* Check Subsystem 1 MVCC epoch: if `target_baseline_id` was `SUPERSEDED` by a conflicting $c_{\text{new}}$ since `dag_epoch_read`, immediately run a **Head-to-Head Sealed Rebase** of `final_artifact_hash` vs. $c_{\text{new}}$ before finalizing the verdict.
* Sign `VerifierAttestation` with Ed25519 key over canonical protobuf bytes and submit to Subsystem 1's `DAGCommitCoordinator`.



---

## 5. Cross-Subsystem Integration Contracts

### 5.1 Inter-Subsystem gRPC & Event Bus Matrix

| Boundary | Transport & Pattern | Exact Method / Stream | Payload & Failure Semantics |
| --- | --- | --- | --- |
| **Sub 2 → Sub 4A** | NATS JetStream (`control.charters`) | `DeliverCharter(CharterPacket)` | At-least-once delivery; idempotent via `charter_id`; explicit ack after lease verification |
| **Sub 4A → Sub 2** | gRPC Sync (50 ms–3 s SLA) | `AntiDedupService.CheckProposal(ProposalKey, b_vec, m_vec, spec)` | Returns `{DEDUP_KILL, MERGE_VARIANT, ALLOW_ORTHOGONAL}` + colliding `lease_id` |
| **Sub 4A/4B → Sub 1** | gRPC Sync (etcd-backed) | `LeaseService.Renew(lease_id, fencing_token)` & `UpgradeToExclusive(checkpoint)` | Monotonic fencing token; double heartbeat miss triggers immediate pod self-fencing |
| **Sub 4A/4B/4C → Sub 5** | gRPC Streaming | `ExecutionHarness.ExecuteExperiment(Request)` | Returns Ed25519-signed `MetricSeries`, `InvariantReport`, and $\le 2{,}000$-token `DiagnosticTrace` |
| **Sub 4A/4B/4C → Sub 3** | gRPC Sync | `StatGate.EvalSubset`, `EvalFullSet`, `CheckEVOI`, `CommitELond` | Authoritative `PASS`/`FAIL`/`INCONCLUSIVE`/`STALLED` verdict + alpha-wealth update |
| **Sub 4B → Sub 2** | NATS JetStream (`swarm.proposals.sibling`) | `EmitSiblingCharter` / `EmitChildCharter` | Asynchronous non-blocking fork for orthogonal §3.3 traces or §3.6 `MAJOR_PIVOT`s |
| **Sub 1 → Sub 4B** | NATS JetStream (`dag.epoch.deltas`) | `OnSupersedesEvent(old_claim, new_claim, ast_targets)` | Triggers mid-flight AST-orthogonality triage (`COMPOSITIONAL_MERGE` vs. `HEAD_TO_HEAD_VERIFIER`) |
| **Sub 4C → Sub 1** | gRPC Sync (`SERIALIZABLE` Tx) | `CommitCoordinator.CommitAttestation(VerifierAttestation, Bundle)` | Verifies HSM signature, fencing token, acyclicity, and MVCC epoch before incrementing `dag_epoch_seq` |

---

## 6. Reference Production Implementation (Core Subsystem 4 Runtime)

The modular Python 3.12 implementation below defines the core execution primitives, fencing guard, 15%-capped counterfactual context packer, Scout and Finisher runtimes covering all six ScientistTwo stages, deterministic LaTeX macro hydrator, and the Zero-Context Independent Verifier service.

```python
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, Sequence

# =============================================================================
# 1. Domain Types, Wire Models & Exceptions
# =============================================================================

class EpistemicVerdict(str, Enum):
    PROMOTE = "PROMOTE"
    PASS_LOCAL = "PASS_LOCAL"
    VERIFIED_CLAIM = "VERIFIED_CLAIM"
    FALSIFIED_PATH = "FALSIFIED_PATH"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNDERDETERMINED_STALLED = "UNDERDETERMINED_STALLED"
    REBASE_REQUIRED = "REBASE_REQUIRED"
    ORACLE_EXHAUSTED = "ORACLE_EXHAUSTED"

class DedupAction(str, Enum):
    DEDUP_KILL = "DEDUP_KILL"
    MERGE_VARIANT = "MERGE_VARIANT"
    ALLOW_ORTHOGONAL = "ALLOW_ORTHOGONAL"

class MetaDisposition(str, Enum):
    ACCEPT = "ACCEPT"
    MINOR_REVISE = "MINOR_REVISE"
    MAJOR_PIVOT = "MAJOR_PIVOT"
    REJECT = "REJECT"

class HarnessStatus(str, Enum):
    OK = "OK"
    RUNTIME_ERR = "RUNTIME_ERR"
    INVARIANT_BREACH = "INVARIANT_BREACH"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"

class FencingRevokedError(RuntimeError):
    """Raised immediately when etcd lease renewal fails or fencing token is superseded."""

class BudgetExhaustedError(RuntimeError):
    """Raised when charter compute/token credits reach zero."""

class MetricHallucinationError(ValueError):
    """Raised when ungrounded numeric literals appear in compiled Results/Tables."""

@dataclass(frozen=True)
class FalsifiedPrior:
    claim_id: str
    intervention_op: str
    failure_taxonomy: tuple[str, ...]
    cs_upper_bound: float
    assumption_hashes: frozenset[str]

@dataclass(frozen=True)
class CharterPacket:
    charter_id: str
    topic_id: str
    vertical: str
    dag_epoch_read: int
    lease_id: str
    fencing_token: int
    target_baseline_claim_id: str
    baseline_artifact_hash: str
    baseline_metric_mean: float
    evaluation_contract_id: str
    oracle_lineage_hashes: frozenset[str]
    rope_delta_min: float
    max_budget_credits: float
    max_refinement_rounds: int
    active_assumption_hashes: frozenset[str]
    negative_priors: tuple[FalsifiedPrior, ...]
    cross_vertical_hints: tuple[dict[str, Any], ...]
    baseline_context_text: str
    baseline_ast_index: str

@dataclass
class MechanismSpec:
    bottleneck_ref: str
    causal_hypothesis: str
    ast_targets: tuple[str, ...]
    intervention_plan: str
    expected_components: tuple[str, ...]
    bottleneck_vec: list[float]
    mechanism_vec: list[float]

    def canonical_key(self, baseline_id: str, contract_id: str) -> str:
        payload = f"{baseline_id}|{contract_id}|{'|'.join(sorted(self.ast_targets))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

@dataclass
class SignedExperimentRun:
    run_id: str
    stage: str
    status: HarnessStatus
    artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    metric_series: tuple[float, ...]
    mean_gain: float
    se_gain: float
    resource_vector: dict[str, float]
    invariants_passed: bool
    invariant_details: list[dict[str, Any]]
    truncated_stderr: str
    cost_credits: float
    harness_signature: str

@dataclass
class SAVIGateResult:
    verdict: EpistemicVerdict
    e_value: float
    cs_lower: float
    cs_upper: float
    effect_mean: float
    replicates: int
    continue_refinement: bool = False
    termination_reason: str = ""

@dataclass
class ScoutCheckpoint:
    charter_id: str
    dag_epoch_read: int
    candidate_artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    mechanism: MechanismSpec
    subset_run: SignedExperimentRun
    subset_savi: SAVIGateResult
    compressed_trace: str

@dataclass
class ClaimToLogBinding:
    macro_token: str
    run_id: str
    metric_key: str
    rendered_value: str
    harness_signature: str

@dataclass
class FinisherBundle:
    charter_id: str
    topic_id: str
    vertical: str
    lease_id: str
    fencing_token: int
    dag_epoch_read: int
    target_baseline_claim_id: str
    evaluation_contract_id: str
    final_artifact_hash: str
    parent_artifact_hashes: tuple[str, ...]
    lockfile_hash: str
    manuscript_tex: str
    manuscript_pdf_hash: str
    mechanism: MechanismSpec
    fullset_run: SignedExperimentRun
    fullset_savi: SAVIGateResult
    ablation_report: dict[str, Any]
    metric_bindings: tuple[ClaimToLogBinding, ...]
    rebase_mode: str = "NONE"  # NONE | COMPOSITIONAL_MERGE | HEAD_TO_HEAD_VERIFIER

@dataclass
class VerifierAttestation:
    charter_id: str
    final_artifact_hash: str
    dag_epoch_verified: int
    verdict: EpistemicVerdict
    sealed_savi: SAVIGateResult
    reproduction_divergence: float
    failure_taxonomy: tuple[str, ...]
    ed25519_signature: str

# =============================================================================
# 2. Cross-Subsystem Client Protocols (Subsystems 1, 2, 3, 5 & LLM Router)
# =============================================================================

class LeaseManagerClient(Protocol):
    async def renew(self, lease_id: str, fencing_token: int) -> bool: ...
    async def upgrade_to_exclusive(self, checkpoint: ScoutCheckpoint) -> tuple[str, int]: ...
    async def release(self, lease_id: str, fencing_token: int) -> None: ...

class AntiDedupClient(Protocol):
    async def check_proposal(
        self, canonical_key: str, mechanism: MechanismSpec, assumptions: frozenset[str]
    ) -> tuple[DedupAction, str | None]: ...

class StatGateClient(Protocol):
    async def eval_subset(self, run: SignedExperimentRun, rope_delta: float, round_idx: int) -> SAVIGateResult: ...
    async def eval_fullset(
        self, run: SignedExperimentRun, rope_delta: float, round_idx: int,
        prev_width: float | None, next_cost: float, topic_id: str
    ) -> SAVIGateResult: ...
    async def eval_ablation_component(self, full_run: SignedExperimentRun, ablated_run: SignedExperimentRun) -> SAVIGateResult: ...
    async def reserve_holdout_query(self, contract_id: str) -> tuple[bool, bool]: ...  # (allowed, use_thresholdout)
    async def commit_elond_verdict(
        self, vertical: str, contract_id: str, sealed_run: SignedExperimentRun,
        finisher_mean: float, use_thresholdout: bool, rope_delta: float
    ) -> SAVIGateResult: ...

class ExecutionHarnessClient(Protocol):
    async def execute(
        self, charter_id: str, contract_id: str, stage: str,
        baseline_hash: str, intervention_patch: str, replicates: int,
        lease_id: str, fencing_token: int
    ) -> SignedExperimentRun: ...
    def verify_signature(self, run_id: str, metric_key: str, value: str, sig: str) -> bool: ...

class DAGCommitClient(Protocol):
    async def get_transitive_artifact_lineage(self, artifact_hash: str) -> frozenset[str]: ...
    async def verify_layer0_citations(self, citation_keys: list[str]) -> list[str]: ...
    async def commit_falsified(self, charter: CharterPacket, taxonomy: list[str], stats: dict[str, Any]) -> None: ...
    async def commit_stalled(self, charter: CharterPacket, reason: str, stats: dict[str, Any]) -> None: ...
    async def get_superseding_claim(self, claim_id: str, since_epoch: int) -> dict[str, Any] | None: ...
    async def commit_attestation(self, attestation: VerifierAttestation, bundle: FinisherBundle) -> int: ...

class EventBusClient(Protocol):
    async def publish_sibling_proposal(self, topic_id: str, parent_charter_id: str, spec: MechanismSpec) -> None: ...
    async def publish_child_charter(self, topic_id: str, parent_charter_id: str, critique: str) -> None: ...
    async def enqueue_finisher(self, checkpoint: ScoutCheckpoint, lease_id: str, fencing_token: int) -> None: ...
    async def dispatch_verifier(self, bundle: FinisherBundle) -> None: ...

class LLMRouter(Protocol):
    async def complete_json(self, tier: str, role: str, prompt: str, schema: dict[str, Any]) -> tuple[dict[str, Any], float]: ...

# =============================================================================
# 3. Fencing Guard, Budget Tracker & 15%-Capped Context Packer
# =============================================================================

class FencingLeaseGuard:
    """Background lease heartbeat enforcing split-brain safety across async stages."""

    def __init__(self, client: LeaseManagerClient, lease_id: str, fencing_token: int, interval_s: float = 60.0):
        self._client = client
        self.lease_id = lease_id
        self.fencing_token = fencing_token
        self._interval_s = interval_s
        self._revoked = False
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def assert_valid(self) -> None:
        if self._revoked:
            raise FencingRevokedError(f"Lease {self.lease_id} (token={self.fencing_token}) revoked.")

    async def _heartbeat_loop(self) -> None:
        consecutive_misses = 0
        while True:
            await asyncio.sleep(self._interval_s)
            try:
                ok = await self._client.renew(self.lease_id, self.fencing_token)
                if ok:
                    consecutive_misses = 0
                else:
                    consecutive_misses += 1
            except Exception:
                consecutive_misses += 1
            if consecutive_misses >= 2:
                self._revoked = True
                return

class BudgetLedger:
    def __init__(self, max_credits: float):
        self.max_credits = max_credits
        self.spent_credits = 0.0

    def debit(self, amount: float) -> None:
        self.spent_credits += max(0.0, amount)
        if self.spent_credits > self.max_credits:
            raise BudgetExhaustedError(f"Spent {self.spent_credits:.2f} > cap {self.max_credits:.2f}")

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_credits - self.spent_credits)

class ContextBudgetPacker:
    """Enforces Second-Order Hazard #4 mitigation: Assumption-filtered priors <= 15% tokens."""

    def __init__(self, max_tokens: int = 64_000):
        self.max_tokens = max_tokens

    @staticmethod
    def _approx_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    @staticmethod
    def _truncate(text: str, token_cap: int) -> str:
        char_cap = token_cap * 4
        return text[:char_cap] if len(text) > char_cap else text

    def build_stage1_context(self, charter: CharterPacket) -> str:
        baseline_cap = int(self.max_tokens * 0.40)
        ast_cap = int(self.max_tokens * 0.20)
        prior_cap = int(self.max_tokens * 0.15)  # Hard 15% ceiling against negative-evidence poisoning
        hint_cap = int(self.max_tokens * 0.10)

        # Keep ONLY falsified paths whose assumptions still strictly hold in this charter
        applicable_priors = [
            p for p in charter.negative_priors
            if p.assumption_hashes.issubset(charter.active_assumption_hashes)
        ]
        # Compress to minimal 3-tuples; ban raw stack traces
        prior_lines: list[str] = []
        used_prior_tokens = 0
        for p in sorted(applicable_priors, key=lambda x: x.cs_upper_bound):
            line = (
                f"- OP={p.intervention_op} | MODE={','.join(p.failure_taxonomy)} "
                f"| CS_UPPER={p.cs_upper_bound:.4f}"
            )
            toks = self._approx_tokens(line)
            if used_prior_tokens + toks > prior_cap:
                break
            prior_lines.append(line)
            used_prior_tokens += toks

        return "\n\n".join([
            "## BASELINE & CONTRACT\n" + self._truncate(charter.baseline_context_text, baseline_cap),
            "## BASELINE AST INDEX\n" + self._truncate(charter.baseline_ast_index, ast_cap),
            "## DO-NOT-REPEAT FALSIFIED PRIORS (ASSUMPTION-SCOPED)\n" + ("\n".join(prior_lines) or "None"),
            "## CROSS-VERTICAL ANALOGIES\n" + self._truncate(json.dumps(charter.cross_vertical_hints), hint_cap),
        ])

class SwarmCCRPrimitive:
    """Refactored ScientistTwo (candidate, critic, refine) primitive with fencing & budget safety."""

    def __init__(self, llm: LLMRouter, guard: FencingLeaseGuard, ledger: BudgetLedger):
        self.llm = llm
        self.guard = guard
        self.ledger = ledger

    async def execute(
        self,
        stage_name: str,
        tier: str,
        initial_prompt: str,
        candidate_schema: dict[str, Any],
        critic_prompt_fn: Callable[[dict[str, Any]], str],
        refine_prompt_fn: Callable[[dict[str, Any], str], str],
        max_rounds: int = 3,
    ) -> dict[str, Any] | None:
        self.guard.assert_valid()
        candidate, cost = await self.llm.complete_json(tier, f"{stage_name}_candidate", initial_prompt, candidate_schema)
        self.ledger.debit(cost)

        critic_schema = {"verdict": "accept|refine|reject", "feedback": "string"}
        for _ in range(max_rounds):
            self.guard.assert_valid()
            critique, c_cost = await self.llm.complete_json(
                "MODEL_TIER_FAST", f"{stage_name}_critic", critic_prompt_fn(candidate), critic_schema
            )
            self.ledger.debit(c_cost)
            verdict = critique.get("verdict")
            if verdict == "accept":
                return candidate
            if verdict == "reject":
                return None
            self.guard.assert_valid()
            candidate, r_cost = await self.llm.complete_json(
                tier, f"{stage_name}_refine", refine_prompt_fn(candidate, critique.get("feedback", "")), candidate_schema
            )
            self.ledger.debit(r_cost)
        return candidate

# =============================================================================
# 4. Deterministic Macro-Hydrated Manuscript Compiler (Zero Metric Hallucination)
# =============================================================================

class GroundedManuscriptCompiler:
    MACRO_PATTERN = re.compile(r"\\(metric|cs|evalue)\{([a-zA-Z0-9_\-]+)\}\{([a-zA-Z0-9_\-\.]+)\}")
    CITE_PATTERN = re.compile(r"\\cite\{([a-zA-Z0-9_,\-\s]+)\}")
    RESULTS_SECTION_PATTERN = re.compile(r"\\section\{(Results|Ablation|Experiments)\}(.*?)(\\section\{|\\end\{document\})", re.S)
    RAW_FLOAT_PATTERN = re.compile(r"(?<!\{)\b\d+\.\d{2,}\b(?!\})")

    def __init__(self, dag_client: DAGCommitClient):
        self.dag_client = dag_client

    async def compile_and_verify(
        self, raw_tex_template: str, signed_runs: dict[str, SignedExperimentRun], savi_map: dict[str, SAVIGateResult]
    ) -> tuple[str, tuple[ClaimToLogBinding, ...]]:
        # 1. Verify zero raw ungrounded floats inside Results/Ablation sections before hydration
        for match in self.RESULTS_SECTION_PATTERN.finditer(raw_tex_template):
            body_without_macros = self.MACRO_PATTERN.sub("", match.group(2))
            if self.RAW_FLOAT_PATTERN.search(body_without_macros):
                raise MetricHallucinationError(
                    f"Unbound numeric literal detected in section '{match.group(1)}'. Use \\metric or \\cs macros."
                )

        # 2. Verify all citations resolve in Layer 0 canonical works
        cited_keys: list[str] = []
        for m in self.CITE_PATTERN.finditer(raw_tex_template):
            cited_keys.extend(k.strip() for k in m.group(1).split(",") if k.strip())
        missing = await self.dag_client.verify_layer0_citations(sorted(set(cited_keys)))
        if missing:
            raise ValueError(f"Hallucinated or unindexed Layer 0 citations: {missing}")

        # 3. Deterministically hydrate macros from signed Harness artifacts
        bindings: list[ClaimToLogBinding] = []

        def _replace(match: re.Match[str]) -> str:
            macro_type, run_id, key = match.group(1), match.group(2), match.group(3)
            run = signed_runs[run_id]
            savi = savi_map[run_id]
            if macro_type == "metric":
                val = f"{run.mean_gain:.4f}" if key == "mean_gain" else f"{run.resource_vector[key]:.4f}"
            elif macro_type == "cs":
                val = f"[{savi.cs_lower:.4f}, {savi.cs_upper:.4f}]"
            else:
                val = f"{savi.e_value:.2f}"
            bindings.append(ClaimToLogBinding(match.group(0), run_id, key, val, run.harness_signature))
            return val

        hydrated_tex = self.MACRO_PATTERN.sub(_replace, raw_tex_template)
        return hydrated_tex, tuple(bindings)

# =============================================================================
# 5. Tier 4A: Scout Pod Runtime (§3.1 + §3.2-Subset + Anti-Dedup Pre-Gate)
# =============================================================================

class ScoutPodRuntime:
    def __init__(
        self, llm: LLMRouter, leases: LeaseManagerClient, dedup: AntiDedupClient,
        stats: StatGateClient, harness: ExecutionHarnessClient, dag: DAGCommitClient, bus: EventBusClient
    ):
        self.llm, self.leases, self.dedup = llm, leases, dedup
        self.stats, self.harness, self.dag, self.bus = stats, harness, dag, bus
        self.packer = ContextBudgetPacker()

    async def run(self, charter: CharterPacket) -> EpistemicVerdict:
        guard = FencingLeaseGuard(self.leases, charter.lease_id, charter.fencing_token)
        ledger = BudgetLedger(charter.max_budget_credits)
        ccr = SwarmCCRPrimitive(self.llm, guard, ledger)
        await guard.start()

        try:
            # Verify Oracle Independence on parent baseline before spending tokens
            lineage = await self.dag.get_transitive_artifact_lineage(charter.baseline_artifact_hash)
            if lineage & charter.oracle_lineage_hashes:
                await self.dag.commit_falsified(charter, ["ORACLE_CONTAMINATION"], {})
                return EpistemicVerdict.FALSIFIED_PATH

            # Stage 1 (§3.1): Limitation Mining + Seed Synthesis
            stage1_ctx = self.packer.build_stage1_context(charter)
            limitations = await ccr.execute(
                "limitation", "MODEL_TIER_FAST", f"Identify bottlenecks:\n{stage1_ctx}",
                {"limitations": "list"},
                lambda c: f"Can these guide novel improvements without violating assumptions?\n{c}",
                lambda c, fb: f"Refine limitations given feedback: {fb}\nCurrent: {c}",
            )
            if not limitations:
                await self.dag.commit_stalled(charter, "NO_ACTIONABLE_LIMITATION", {})
                return EpistemicVerdict.UNDERDETERMINED_STALLED

            # Anti-Duplication Pre-Gate loop (max 3 orthogonal resampling attempts)
            mechanism: MechanismSpec | None = None
            exclusions: list[str] = []
            for _ in range(3):
                seed_dict = await ccr.execute(
                    "seed_idea", "MODEL_TIER_FAST",
                    f"Generate orthogonal seed mechanism.\nLimitations:{limitations}\nExclude:{exclusions}",
                    {"bottleneck_ref": "str", "causal_hypothesis": "str", "ast_targets": "list",
                     "intervention_plan": "str", "expected_components": "list",
                     "bottleneck_vec": "list", "mechanism_vec": "list"},
                    lambda c: f"Verify novelty and falsifiability:\n{c}",
                    lambda c, fb: f"Improve novelty per feedback: {fb}\nCurrent: {c}",
                )
                if not seed_dict:
                    break
                cand = MechanismSpec(
                    bottleneck_ref=seed_dict["bottleneck_ref"],
                    causal_hypothesis=seed_dict["causal_hypothesis"],
                    ast_targets=tuple(seed_dict["ast_targets"]),
                    intervention_plan=seed_dict["intervention_plan"],
                    expected_components=tuple(seed_dict["expected_components"]),
                    bottleneck_vec=seed_dict["bottleneck_vec"],
                    mechanism_vec=seed_dict["mechanism_vec"],
                )
                key = cand.canonical_key(charter.target_baseline_claim_id, charter.evaluation_contract_id)
                action, hit_id = await self.dedup.check_proposal(key, cand, charter.active_assumption_hashes)
                if action == DedupAction.ALLOW_ORTHOGONAL:
                    mechanism = cand
                    break
                if action == DedupAction.MERGE_VARIANT:
                    await self.bus.publish_sibling_proposal(charter.topic_id, charter.charter_id, cand)
                    return EpistemicVerdict.UNDERDETERMINED_STALLED
                exclusions.append(f"Collided with {hit_id}: {cand.causal_hypothesis}")

            if mechanism is None:
                await self.dag.commit_stalled(charter, "DEDUP_EXHAUSTED", {})
                return EpistemicVerdict.UNDERDETERMINED_STALLED

            # Stage 2 (§3.2-Subset): Baseline Reproduction & Subset Screening
            guard.assert_valid()
            base_run = await self.harness.execute(
                charter.charter_id, charter.evaluation_contract_id, "SUBSET",
                charter.baseline_artifact_hash, "", 3, charter.lease_id, charter.fencing_token
            )
            ledger.debit(base_run.cost_credits)
            if base_run.status != HarnessStatus.OK or not base_run.invariants_passed:
                await self.dag.commit_stalled(charter, "BASELINE_REPRO_BROKEN", {})
                return EpistemicVerdict.UNDERDETERMINED_STALLED

            patch_res, p_cost = await self.llm.complete_json(
                "MODEL_TIER_CODING", "subset_coder",
                f"Implement intervention patch:\n{mechanism}\nAST:\n{charter.baseline_ast_index}",
                {"patch": "string"}
            )
            ledger.debit(p_cost)
            patch = patch_res["patch"]

            for round_idx in range(1, charter.max_refinement_rounds + 1):
                guard.assert_valid()
                sub_run = await self.harness.execute(
                    charter.charter_id, charter.evaluation_contract_id, "SUBSET",
                    charter.baseline_artifact_hash, patch, replicates=3 * round_idx,
                    lease_id=charter.lease_id, fencing_token=charter.fencing_token
                )
                ledger.debit(sub_run.cost_credits)

                # Engineering-only LLM repair loop (never decides metric PASS/FAIL)
                if sub_run.status in (HarnessStatus.RUNTIME_ERR, HarnessStatus.INVARIANT_BREACH):
                    fix_res, f_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING", "eng_repair",
                        f"Fix runtime/invariant error.\nStderr:{sub_run.truncated_stderr}\nInvariants:{sub_run.invariant_details}\nPatch:{patch}",
                        {"patch": "string"}
                    )
                    ledger.debit(f_cost)
                    patch = fix_res["patch"]
                    continue

                savi = await self.stats.eval_subset(sub_run, charter.rope_delta_min, round_idx)
                if savi.verdict == EpistemicVerdict.PROMOTE:
                    checkpoint = ScoutCheckpoint(
                        charter_id=charter.charter_id,
                        dag_epoch_read=charter.dag_epoch_read,
                        candidate_artifact_hash=sub_run.artifact_hash,
                        parent_artifact_hashes=sub_run.parent_artifact_hashes,
                        mechanism=mechanism,
                        subset_run=sub_run,
                        subset_savi=savi,
                        compressed_trace=sub_run.truncated_stderr[:16_000],
                    )
                    ex_lease, ex_token = await self.leases.upgrade_to_exclusive(checkpoint)
                    await self.bus.enqueue_finisher(checkpoint, ex_lease, ex_token)
                    return EpistemicVerdict.PROMOTE

                if savi.verdict == EpistemicVerdict.FALSIFIED_PATH:
                    # Short-circuit: bypass Full-Set, Ablation & Manuscript Drafting completely
                    await self.dag.commit_falsified(
                        charter, ["SUBSET_FUTILITY"],
                        {"e_value": savi.e_value, "cs_upper": savi.cs_upper, "replicates": savi.replicates}
                    )
                    return EpistemicVerdict.FALSIFIED_PATH

                if not savi.continue_refinement:
                    await self.dag.commit_stalled(charter, savi.termination_reason, {"cs_lower": savi.cs_lower, "cs_upper": savi.cs_upper})
                    return EpistemicVerdict.UNDERDETERMINED_STALLED

            await self.dag.commit_stalled(charter, "SUBSET_TTL_EXCEEDED", {})
            return EpistemicVerdict.UNDERDETERMINED_STALLED
        finally:
            await guard.stop()
            await self.leases.release(charter.lease_id, charter.fencing_token)

# =============================================================================
# 6. Tier 4B: Finisher Pod Runtime (§3.2-Full, §3.3, §3.4, §3.5, §3.6)
# =============================================================================

class FinisherPodRuntime:
    GAMMA_ATTR_PASS = 0.60
    GAMMA_ATTR_FAIL = 0.25
    GAMMA_PRUNE = 0.05
    FORK_DIVERGENCE_THRESHOLD = 0.65

    def __init__(
        self, llm: LLMRouter, leases: LeaseManagerClient, stats: StatGateClient,
        harness: ExecutionHarnessClient, dag: DAGCommitClient, bus: EventBusClient
    ):
        self.llm, self.leases, self.stats = llm, leases, stats
        self.harness, self.dag, self.bus = harness, dag, bus
        self.compiler = GroundedManuscriptCompiler(dag)

    @staticmethod
    def _mechanism_divergence(evo: MechanismSpec, base: MechanismSpec) -> float:
        a, b = set(evo.ast_targets), set(base.ast_targets)
        jaccard_dist = 1.0 - (len(a & b) / max(1, len(a | b)))
        dot = sum(x * y for x, y in zip(evo.mechanism_vec, base.mechanism_vec))
        n1 = sum(x * x for x in evo.mechanism_vec) ** 0.5
        n2 = sum(y * y for y in base.mechanism_vec) ** 0.5
        cos_sim = dot / max(1e-9, n1 * n2)
        return jaccard_dist + (1.0 if cos_sim < 0.72 else 0.0)

    async def run(self, charter: CharterPacket, checkpoint: ScoutCheckpoint, lease_id: str, fencing_token: int) -> EpistemicVerdict:
        guard = FencingLeaseGuard(self.leases, lease_id, fencing_token)
        ledger = BudgetLedger(charter.max_budget_credits)
        await guard.start()
        signed_runs: dict[str, SignedExperimentRun] = {}
        savi_map: dict[str, SAVIGateResult] = {}
        rebase_mode = "NONE"

        try:
            active_mech = checkpoint.mechanism
            active_patch = f"ARTIFACT_REF:{checkpoint.candidate_artifact_hash}"
            meta_revision_count = 0

            while True:
                # Mid-flight SOTA preemption check (Hazard #5: AST Orthogonality Triage)
                superseding = await self.dag.get_superseding_claim(charter.target_baseline_claim_id, charter.dag_epoch_read)
                if superseding:
                    overlap = set(superseding.get("ast_targets", [])) & set(active_mech.ast_targets)
                    rebase_mode = "COMPOSITIONAL_MERGE" if not overlap else "HEAD_TO_HEAD_VERIFIER"

                # Stage 2 (§3.2-FullSet) with SAVI + EVOI + Variance-Contraction Loop
                prev_width: float | None = None
                full_run: SignedExperimentRun | None = None
                full_savi: SAVIGateResult | None = None

                for r_idx in range(1, charter.max_refinement_rounds + 1):
                    guard.assert_valid()
                    full_run = await self.harness.execute(
                        charter.charter_id, charter.evaluation_contract_id, "FULL_SET",
                        charter.baseline_artifact_hash, active_patch, replicates=5 * r_idx,
                        lease_id=lease_id, fencing_token=fencing_token
                    )
                    ledger.debit(full_run.cost_credits)
                    if full_run.status != HarnessStatus.OK:
                        fix, cost = await self.llm.complete_json(
                            "MODEL_TIER_CODING", "fullset_repair",
                            f"Repair error: {full_run.truncated_stderr}", {"patch": "string"}
                        )
                        ledger.debit(cost)
                        active_patch = fix["patch"]
                        continue

                    full_savi = await self.stats.eval_fullset(
                        full_run, charter.rope_delta_min, r_idx, prev_width, full_run.cost_credits, charter.topic_id
                    )
                    signed_runs[full_run.run_id] = full_run
                    savi_map[full_run.run_id] = full_savi
                    prev_width = (full_savi.cs_upper - full_savi.cs_lower) / 2.0

                    if full_savi.verdict == EpistemicVerdict.PASS_LOCAL:
                        break
                    if full_savi.verdict == EpistemicVerdict.FALSIFIED_PATH:
                        await self.dag.commit_falsified(charter, ["FULLSET_FUTILITY"], {"e_value": full_savi.e_value})
                        return EpistemicVerdict.FALSIFIED_PATH
                    if not full_savi.continue_refinement:
                        await self.dag.commit_stalled(charter, full_savi.termination_reason, {"cs_lower": full_savi.cs_lower})
                        return EpistemicVerdict.UNDERDETERMINED_STALLED

                assert full_run is not None and full_savi is not None

                # Stage 3 (§3.3): Trace-Driven Idea Evolution + Orthogonal Branch-Fork Hook
                evo_res, e_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST", "idea_evolver",
                    f"Analyze full-set trace and propose refined/orthogonal evolutions:\n{full_run.truncated_stderr}",
                    {"proposals": "list"}
                )
                ledger.debit(e_cost)
                for p in evo_res.get("proposals", []):
                    evo_mech = MechanismSpec(
                        bottleneck_ref=p["bottleneck_ref"], causal_hypothesis=p["causal_hypothesis"],
                        ast_targets=tuple(p["ast_targets"]), intervention_plan=p["intervention_plan"],
                        expected_components=tuple(p["expected_components"]),
                        bottleneck_vec=p["bottleneck_vec"], mechanism_vec=p["mechanism_vec"],
                    )
                    if self._mechanism_divergence(evo_mech, active_mech) > self.FORK_DIVERGENCE_THRESHOLD:
                        # Fork out-of-scope discoveries cleanly back to Category Orchestrator
                        await self.bus.publish_sibling_proposal(charter.topic_id, charter.charter_id, evo_mech)

                # Stage 4 (§3.4): Concurrent LOO Ablations + Quantitative Pruning Contract
                guard.assert_valid()
                ctrl_run = await self.harness.execute(
                    charter.charter_id, charter.evaluation_contract_id, "ABLATION",
                    charter.baseline_artifact_hash, f"CTRL_HYPERPARAMS_ONLY:{full_run.artifact_hash}",
                    replicates=5, lease_id=lease_id, fencing_token=fencing_token
                )
                ledger.debit(ctrl_run.cost_credits)
                signed_runs[ctrl_run.run_id] = ctrl_run

                mech_attr_gain = full_run.mean_gain - ctrl_run.mean_gain
                if mech_attr_gain < self.GAMMA_ATTR_FAIL * full_run.mean_gain:
                    await self.dag.commit_falsified(
                        charter, ["ABLATION_NON_ATTRIBUTABLE"],
                        {"full_gain": full_run.mean_gain, "ctrl_gain": ctrl_run.mean_gain}
                    )
                    return EpistemicVerdict.FALSIFIED_PATH

                ablation_tasks = [
                    self.harness.execute(
                        charter.charter_id, charter.evaluation_contract_id, "ABLATION",
                        charter.baseline_artifact_hash, f"LOO_DISABLE:{comp}:{full_run.artifact_hash}",
                        replicates=5, lease_id=lease_id, fencing_token=fencing_token
                    )
                    for comp in active_mech.expected_components
                ]
                loo_runs = await asyncio.gather(*ablation_tasks)
                redundant_components: list[str] = []
                ablation_report: dict[str, Any] = {"ctrl_gain": ctrl_run.mean_gain, "components": {}}

                for comp, loo_run in zip(active_mech.expected_components, loo_runs):
                    ledger.debit(loo_run.cost_credits)
                    signed_runs[loo_run.run_id] = loo_run
                    comp_savi = await self.stats.eval_ablation_component(full_run, loo_run)
                    savi_map[loo_run.run_id] = comp_savi
                    ablation_report["components"][comp] = {
                        "cs_lower": comp_savi.cs_lower, "cs_upper": comp_savi.cs_upper, "run_id": loo_run.run_id
                    }
                    if comp_savi.cs_lower <= self.GAMMA_PRUNE * full_run.mean_gain:
                        redundant_components.append(comp)

                # Mandatory dead-weight pruning & re-verification to prevent complexity creep
                if redundant_components:
                    prune_res, pr_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING", "method_pruner",
                        f"Strip redundant components {redundant_components} from {active_patch}",
                        {"patch": "string", "remaining_components": "list"}
                    )
                    ledger.debit(pr_cost)
                    active_patch = prune_res["patch"]
                    active_mech.expected_components = tuple(prune_res["remaining_components"])
                    full_run = await self.harness.execute(
                        charter.charter_id, charter.evaluation_contract_id, "FULL_SET",
                        charter.baseline_artifact_hash, active_patch, replicates=5,
                        lease_id=lease_id, fencing_token=fencing_token
                    )
                    ledger.debit(full_run.cost_credits)
                    full_savi = await self.stats.eval_fullset(
                        full_run, charter.rope_delta_min, 1, None, full_run.cost_credits, charter.topic_id
                    )
                    signed_runs[full_run.run_id] = full_run
                    savi_map[full_run.run_id] = full_savi
                    if full_savi.verdict != EpistemicVerdict.PASS_LOCAL:
                        await self.dag.commit_falsified(charter, ["POST_PRUNE_REGRESSION"], {"e_value": full_savi.e_value})
                        return EpistemicVerdict.FALSIFIED_PATH

                # Stage 5 (§3.5): Claim-Grounded Manuscript + Simulated Peer-Review Panel (<=1 Rebuttal)
                draft_res, w_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST", "manuscript_writer",
                    f"Draft LaTeX using ONLY \\metric{{run_id}}{{key}} and \\cs{{run_id}}{{key}} macros.\n"
                    f"Runs:{list(signed_runs.keys())}\nAblation:{ablation_report}",
                    {"tex_template": "string"}
                )
                ledger.debit(w_cost)
                hydrated_tex, bindings = await self.compiler.compile_and_verify(
                    draft_res["tex_template"], signed_runs, savi_map
                )

                # Independent 4-persona simulated peer review
                review_tasks = [
                    self.llm.complete_json(
                        "MODEL_TIER_FAST", f"reviewer_{persona}",
                        f"Critique as {persona}:\n{hydrated_tex}", {"score": "float", "critiques": "list"}
                    )
                    for persona in ("methodology", "statistics", "invariants", "limitations")
                ]
                reviews = await asyncio.gather(*review_tasks)
                for _, r_cost in reviews:
                    ledger.debit(r_cost)

                # Stage 6 (§3.6): Scope-Guarded Meta-Review (A_Meta)
                meta_res, m_cost = await self.llm.complete_json(
                    "MODEL_TIER_FAST", "meta_reviewer",
                    f"Render Meta-Review disposition.\nReviews:{[r[0] for r in reviews]}\nAblation:{ablation_report}",
                    {"disposition": "ACCEPT|MINOR_REVISE|MAJOR_PIVOT|REJECT", "ast_edit_pct": "float", "critique": "string"}
                )
                ledger.debit(m_cost)
                disposition = MetaDisposition(meta_res["disposition"])

                if disposition == MetaDisposition.ACCEPT:
                    pdf_hash = hashlib.sha256(hydrated_tex.encode("utf-8")).hexdigest()
                    bundle = FinisherBundle(
                        charter_id=charter.charter_id, topic_id=charter.topic_id, vertical=charter.vertical,
                        lease_id=lease_id, fencing_token=fencing_token, dag_epoch_read=charter.dag_epoch_read,
                        target_baseline_claim_id=charter.target_baseline_claim_id,
                        evaluation_contract_id=charter.evaluation_contract_id,
                        final_artifact_hash=full_run.artifact_hash,
                        parent_artifact_hashes=full_run.parent_artifact_hashes,
                        lockfile_hash=hashlib.sha256(f"lock:{full_run.artifact_hash}".encode()).hexdigest(),
                        manuscript_tex=hydrated_tex, manuscript_pdf_hash=pdf_hash,
                        mechanism=active_mech, fullset_run=full_run, fullset_savi=full_savi,
                        ablation_report=ablation_report, metric_bindings=bindings, rebase_mode=rebase_mode,
                    )
                    await self.bus.dispatch_verifier(bundle)
                    return EpistemicVerdict.PASS_LOCAL

                if disposition == MetaDisposition.MINOR_REVISE and meta_revision_count == 0 and meta_res["ast_edit_pct"] <= 0.25:
                    meta_revision_count += 1
                    rev, rev_cost = await self.llm.complete_json(
                        "MODEL_TIER_CODING", "meta_refiner",
                        f"Apply bounded revision: {meta_res['critique']}", {"patch": "string"}
                    )
                    ledger.debit(rev_cost)
                    active_patch = rev["patch"]
                    continue

                if disposition == MetaDisposition.MAJOR_PIVOT:
                    await self.bus.publish_child_charter(charter.topic_id, charter.charter_id, meta_res["critique"])
                    await self.dag.commit_stalled(charter, "META_MAJOR_PIVOT_SPAWNED", {})
                    return EpistemicVerdict.UNDERDETERMINED_STALLED

                await self.dag.commit_falsified(charter, ["META_REVIEW_REJECTED"], {"critique": meta_res["critique"]})
                return EpistemicVerdict.FALSIFIED_PATH
        finally:
            await guard.stop()
            await self.leases.release(lease_id, fencing_token)

# =============================================================================
# 7. Tier 4C: Zero-Context Independent Verifier Service (Air-Gapped Trust Root)
# =============================================================================

class ZeroContextVerifierService:
    """Air-gapped verification service with zero LLM history and HSM Ed25519 signing."""

    def __init__(
        self, harness: ExecutionHarnessClient, stats: StatGateClient,
        dag: DAGCommitClient, hsm_sign_fn: Callable[[bytes], str]
    ):
        self.harness = harness
        self.stats = stats
        self.dag = dag
        self.hsm_sign_fn = hsm_sign_fn

    async def audit_and_commit(
        self, bundle: FinisherBundle, oracle_lineage_hashes: frozenset[str], rope_delta_min: float
    ) -> VerifierAttestation:
        # Step 1: Claim-to-Log Manuscript Signature Audit
        for binding in bundle.metric_bindings:
            if not self.harness.verify_signature(
                binding.run_id, binding.metric_key, binding.rendered_value, binding.harness_signature
            ):
                return await self._finalize(bundle, EpistemicVerdict.FALSIFIED_PATH, None, 0.0, ("MANUSCRIPT_SIGNATURE_TAMPER",))

        # Step 2: Oracle Independence Lineage Audit (Hazard #1)
        lineage = await self.dag.get_transitive_artifact_lineage(bundle.final_artifact_hash)
        if lineage & oracle_lineage_hashes:
            return await self._finalize(bundle, EpistemicVerdict.FALSIFIED_PATH, None, 0.0, ("ORACLE_CONTAMINATION",))

        # Step 3: Reserve Sealed Holdout Budget & Thresholdout Mode (Hazard #2)
        allowed, use_thresholdout = await self.stats.reserve_holdout_query(bundle.evaluation_contract_id)
        if not allowed:
            return await self._finalize(bundle, EpistemicVerdict.ORACLE_EXHAUSTED, None, 0.0, ("HOLDOUT_BUDGET_EXHAUSTED",))

        # Step 4: Determine Reference Baseline (Handles Conflicting Mid-Flight SOTA Rebase)
        eval_baseline_hash = bundle.target_baseline_claim_id
        superseding = await self.dag.get_superseding_claim(bundle.target_baseline_claim_id, bundle.dag_epoch_read)
        if superseding and bundle.rebase_mode == "HEAD_TO_HEAD_VERIFIER":
            eval_baseline_hash = superseding["artifact_hash"]

        # Step 5: Clean-Room Sealed Oracle Execution (network=none, pinned lockfile)
        sealed_run = await self.harness.execute(
            bundle.charter_id, bundle.evaluation_contract_id, "VERIFIER_SEALED",
            eval_baseline_hash, f"ARTIFACT_PINNED:{bundle.final_artifact_hash}:{bundle.lockfile_hash}",
            replicates=bundle.fullset_savi.replicates,
            lease_id=bundle.lease_id, fencing_token=bundle.fencing_token
        )
        if sealed_run.status != HarnessStatus.OK or not sealed_run.invariants_passed:
            return await self._finalize(bundle, EpistemicVerdict.FALSIFIED_PATH, None, 0.0, ("VERIFIER_EXECUTION_OR_INVARIANT_FAIL",))

        # Step 6: Reproduction Divergence Audit
        divergence = abs(sealed_run.mean_gain - bundle.fullset_run.mean_gain)
        pooled_se = (sealed_run.se_gain ** 2 + bundle.fullset_run.se_gain ** 2) ** 0.5
        tolerance = max(0.15 * abs(bundle.fullset_run.mean_gain), 2.0 * pooled_se)
        if divergence > tolerance and bundle.rebase_mode != "HEAD_TO_HEAD_VERIFIER":
            return await self._finalize(
                bundle, EpistemicVerdict.FALSIFIED_PATH, None, divergence, ("REPRODUCTION_DIVERGENCE_BREACH",)
            )

        # Step 7: Partitioned Online e-LOND Gate + Thresholdout Perturbation + Cryptographic Commit
        sealed_savi = await self.stats.commit_elond_verdict(
            bundle.vertical, bundle.evaluation_contract_id, sealed_run,
            bundle.fullset_run.mean_gain, use_thresholdout, rope_delta_min
        )
        verdict = (
            EpistemicVerdict.VERIFIED_CLAIM
            if sealed_savi.verdict == EpistemicVerdict.VERIFIED_CLAIM
            else EpistemicVerdict.FALSIFIED_PATH
        )
        taxonomy = () if verdict == EpistemicVerdict.VERIFIED_CLAIM else ("SEALED_ELOND_REJECTED",)
        return await self._finalize(bundle, verdict, sealed_savi, divergence, taxonomy)

    async def _finalize(
        self, bundle: FinisherBundle, verdict: EpistemicVerdict,
        sealed_savi: SAVIGateResult | None, divergence: float, taxonomy: tuple[str, ...]
    ) -> VerifierAttestation:
        savi_obj = sealed_savi or SAVIGateResult(verdict, 0.0, 0.0, 0.0, 0.0, 0)
        canonical_payload = json.dumps({
            "charter_id": bundle.charter_id,
            "final_artifact_hash": bundle.final_artifact_hash,
            "verdict": verdict.value,
            "e_value": savi_obj.e_value,
            "cs_lower": savi_obj.cs_lower,
            "divergence": divergence,
            "timestamp": int(time.time()),
        }, sort_keys=True).encode("utf-8")

        attestation = VerifierAttestation(
            charter_id=bundle.charter_id,
            final_artifact_hash=bundle.final_artifact_hash,
            dag_epoch_verified=bundle.dag_epoch_read,
            verdict=verdict,
            sealed_savi=savi_obj,
            reproduction_divergence=divergence,
            failure_taxonomy=taxonomy,
            ed25519_signature=self.hsm_sign_fn(canonical_payload),
        )
        await self.dag.commit_attestation(attestation, bundle)
        return attestation

```

---

## 7. Operational Governance, Fault Tolerance & Subsystem 4 SLIs

### 7.1 Crash Recovery & Idempotency Rules

* **Preemptible Spot Recovery:** Every state transition in `ScoutPodRuntime` and `FinisherPodRuntime` persists `(state_enum, active_patch_hash, signed_runs_map, ledger.spent_credits, round_idx)` to the Charter Checkpoint Store. If a GPU node is preempted, a replacement pod resumes from the last completed Harness state without re-running expensive prior replicates—preserving the exact deterministic HMAC seed stream required by Subsystem 3's anytime-valid e-process.
* **Verifier Idempotency:** `ZeroContextVerifierService` keys audit jobs on `(charter_id, final_artifact_hash, evaluation_contract_id)`. Retried deliveries return the previously signed `VerifierAttestation` without double-debiting `holdout_queries_used` or e-LOND alpha-wealth.

### 7.2 Subsystem 4 Production SLIs & Automated Circuit Breakers

| Metric (SLI) | Measurement Definition | Target SLO | Automated Circuit Breaker |
| --- | --- | --- | --- |
| **Negative Short-Circuit Savings** | Percentage of `FAIL` charters terminated at `SUBSET_EVAL` or `ABLATION_MATRIX` before reaching `MANUSCRIPT_HYDRATE` | Greater than or equal to 88% | Tighten Subset `PROMOTE` margin $\rho_{\text{promo}}$ and lower `max_refinement_rounds` |
| **Macro Hydration Pass Rate** | First-pass pass rate of `GroundedManuscriptCompiler` (zero unbound numeric literals or Layer 0 missing citations) | Greater than or equal to 99.5% | Tighten structured decoding grammar on `WriterAgent` and log offending prompt template |
| **Component Pruning Yield** | Mean fraction of redundant mechanism components stripped during §3.4 without degrading Full-Set CS | Tracked ($10\%$–$30\%$ healthy band) | Alert if 0% (ablation toggles broken) or greater than 60% (Seed Generator over-engineering) |
| **Verifier Tamper / Divergence Rate** | Fraction of `FinisherBundle`s failing Step 1 (`MANUSCRIPT_SIGNATURE_TAMPER`) or Step 6 (`REPRODUCTION_DIVERGENCE_BREACH`) | Less than 2.0% (0.0% tamper) | Immediate quarantine of offending vertical adapter or coding-agent checkpoint; alert human operator |
| **Fencing Split-Brain Writes** | Rejected commits at Subsystem 1 due to stale `fencing_token` | Less than 0.1% | Inspect etcd network latency and increase lease TTL margin relative to Harness wall timeout |

For a visual walkthrough of how the underlying six-stage ScientistTwo research loop connects baseline limitation mining through automated ablation and peer-review rebuttal, watch [ScientistTwo: Autonomous Research System Overview](https://www.youtube.com/watch?v=Pmbr8PBEX7U).