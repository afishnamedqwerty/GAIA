Subsystem 2 operates as the **Coasean Control Plane** mediating between the persistent World Knowledge DAG (Subsystem 1) and the elastic fleet of refactored ScientistTwo Scout/Finisher pods (Subsystem 4). Its primary invariant is **Zero Execution-Context Leakage**: no raw code diffs, stderr traces, manuscript drafts, or multi-turn agent transcripts ever enter the control plane. All coordination operates strictly over compact structural telemetry, cryptographic hashes, vector signatures, and monotonic epoch fences.

---

## 1. System Architecture, Boundaries & Second-Order Hazard Controls

Subsystem 2 is decomposed into four horizontally scalable services communicating over gRPC (synchronous control path) and NATS JetStream / Kafka (asynchronous epoch deltas):

1. **Global Meta-Controller (GMC):** Stateless HA service group (leader-elected via etcd) managing the Priority Potential Field $\Phi$, spectral orchestrator topology rebalancing, inter-orchestrator credit allocation, and vertical alpha-wealth telemetry.
2. **Category Orchestrator (CO) Fleet:** Stateful actors, each holding an exclusive etcd ownership lease over a disjoint partition $G_j \subseteq V_{\text{topics}}$ of `TopicCluster` nodes. Responsible for frontier scanning, Charter synthesis, local Scout-to-Finisher PID control, sibling proposal arbitration, and SOTA rebase triage.
3. **Semantic Deduplication Service (SDS):** Dedicated low-latency indexing and adjudication cluster executing the 3-tier anti-duplication funnel with linearizable two-phase reservation locks.
4. **Credit & Quota Ledger (CQL):** Double-entry transactional ledger backed by PostgreSQL tracking Normalized Compute Units (NCUs), per-vertical exploration floors, and holdout oracle budgets.

### Explicit Mapping to Second-Order Hazards

| Second-Order Hazard | Subsystem 2 Structural Control | Enforcement Point |
| --- | --- | --- |
| **1. Implicit Epistemic Cycles** | Pre-dispatch **Oracle Lineage Fast-Path Pruning**: before issuing a lease, CO rejects any baseline/surrogate pairing whose `parent_artifact_hashes` intersect `EvaluationContract.oracle_lineage_hashes`. | CO Charter Synthesizer (pre-SDS) |
| **2. Adaptive Holdout Exhaustion** | **Holdout-Capacity Attenuation $\omega_{\text{oracle}}$** embedded directly in $\Phi(v, t)$ plus hard Finisher admission throttling once `holdout_queries_used / holdout_query_budget` exceeds 0.85, triggering automatic shard-rotation requests. | GMC Potential Engine + CO Admission Gate |
| **3. Cross-Vertical Alpha-Wealth & Compute Starvation** | **Vertical-Stratified Credit Pools** with a 20% Exploration Floor, vertical cost-velocity normalizer $\Psi_{\text{vert}}$, and an **e-LOND Alpha-Wealth Coupling Factor** $\eta_{\text{fdr}}(v)$ that throttles low-yield spam without starving slow physics/bio verticals. | GMC Tier-A Bandit Allocator |
| **4. Negative-Evidence Context Poisoning** | **Assumption-Filtered Counterfactual Retrieval** using Maximal Marginal Relevance (MMR) compressed to canonical `(op, failure_mode, cs_upper)` tuples under a strict 15% prompt token ceiling. | CO Charter Synthesizer |
| **5. SOTA Rebase Thundering Herds** | **AST/Component Orthogonality Triage** upon `SUPERSEDES` deltas: orthogonal in-flight Finishers continue untouched + enqueue a cheap Compositional Merge; overlapping Finishers enter a bounded, EVOI-ranked rebase queue rather than triggering simultaneous aborts. | CO Delta Consumer |
| **6. Bitemporal Entity Resolution Drift** | Every `CharterPacket` pins immutable `(dag_epoch_read, layer0_snapshot_id, baseline_artifact_hash, contract_id)`; Layer 0 re-parses never mutate active charters mid-flight. | CO Charter Synthesizer + etcd Lease |

---

## 2. Priority Potential Field & Asynchronous Human Steering Engine

Humans steer the swarm asynchronously without blocking autonomous loops by mutating sparse boost weights $h_v(t) \ge 0$ (with optional exponential half-life $\tau_{h,v}$) and hard governance masks $m_v \in \{0, 1\}$ on any `TopicCluster`, `Claim`, or Layer 0 `Work`.

### 2.1 Frontier Transition Graph & Incremental Forward-Push PPR

Construct the active frontier directed graph $G_t = (V_t, E_t)$ combining all Layer 1 `TopicCluster` and active `Claim` nodes plus the 1-hop Layer 0 citation halo. Define the composite edge weight matrix $W_t$:


$$W_t(u, v) = w_{\text{cite}} A_{\text{cite}}(u, v) + w_{\text{derive}} A_{\text{derive}}(u, v) + w_{\text{analog}} A_{\text{analog}}(u, v)$$


with defaults $(w_{\text{cite}}, w_{\text{derive}}, w_{\text{analog}}) = (0.35, 0.50, 0.15)$. Row-normalize out-degrees $d_{\text{out}}(u) = \sum_v W_t(u, v)$ to form transition matrix $P_t(u, v) = W_t(u, v) / d_{\text{out}}(u)$ (dangling nodes teleport back to $\tilde{\mathbf{h}}$).

With teleportation probability $\alpha_{\text{tp}} = 1 - \beta_{\text{damp}} \in [0.15, 0.25]$ and normalized human preference vector $\tilde{\mathbf{h}}(t) = \mathbf{h}(t) / \Vert{}\mathbf{h}(t)\Vert{}_1$, the exact diffused human gradient solves:


$$\mathbf{p}^*_{\text{human}}(t) = \alpha_{\text{tp}} \tilde{\mathbf{h}}(t) + (1 - \alpha_{\text{tp}}) P_t^\top \mathbf{p}^*_{\text{human}}(t)$$

To avoid $\mathcal{O}(\vert{}E_t\vert{})$ full-graph recomputation on every `DAG_EPOCH_DELTA` or human slider adjustment, the GMC runs **Dynamic Forward-Push PPR** (Andersen-Chung-Lang local Gauss-Southwell updates):

* Maintain solution estimate $\mathbf{p}$ and residual vector $\mathbf{r}$ satisfying the linear invariant $\mathbf{p} + \text{PPR}(\mathbf{r}) = \mathbf{p}^*_{\text{human}}$.
* When a human changes $h_u$ by $\Delta h_u$ or a new edge $(u \to v)$ commits, inject the exact delta directly into $r_u$ (or redistribute $p_u$ across modified out-edges into $\mathbf{r}$).
* Repeatedly pop any node $u$ with $\vert{}r_u\vert{} / d_{\text{out}}(u) \gt \epsilon_{\text{push}}$ (default $\epsilon_{\text{push}} = 10^{-6}$):

$$p_u \leftarrow p_u + \alpha_{\text{tp}} r_u, \qquad r_v \leftarrow r_v + (1 - \alpha_{\text{tp}}) r_u P_t(u, v) \;\;\forall v \in \mathcal{N}_{\text{out}}(u), \qquad r_u \leftarrow 0$$


* Termination guarantees $\Vert{}\mathbf{p} - \mathbf{p}^*_{\text{human}}\Vert{}_1 \le \sum_u \vert{}r_u\vert{} \le \epsilon_{\text{push}} \vert{}E_t\vert{}$ in $\mathcal{O}(1/\epsilon_{\text{push}})$ amortized time per epoch delta.

### 2.2 Component Telemetry Fields & Vertical Normalization

For each candidate frontier node $v$ belonging to vertical $\mathcal{V}(v)$:

1. **Epistemic Uncertainty $U(v, t)$:**

$$U(v, t) = \sum_{c \in \mathcal{O}(v)} \frac{U_{\text{CS}}(c) - L_{\text{CS}}(c)}{2\,\delta_{\min}(c)} \cdot \text{deg}_{\text{in}}(c)^{\frac{1}{2}} + \zeta_{\text{gap}} \cdot N_{\text{unsolved\_bottlenecks}}(v)$$



where $\mathcal{O}(v)$ is the set of `OPEN_CONJECTURE` nodes attached to $v$.
2. **Breakthrough Momentum $M(v, t)$:**

$$M(v, t) = \sum_{c \in \mathcal{P}(v)} \exp\!\left(-\frac{t - t_c}{\tau_{\text{mom}}}\right) \frac{\hat{\Delta}_c}{\delta_{\min}(c)} + \zeta_{\text{ext}} \cdot \text{Velocity}_{\text{Layer0}}(v, t)$$



capturing both internal `VERIFIED_CLAIM` wins and external publication surges from OpenAlex/arXiv syncs.
3. **Assumption-Scoped Saturation $S(v, t)$:**

$$S(v, t) = 1 - \exp\!\left( -\kappa_{\text{sat}} \sum_{f \in \mathcal{F}(v)} \exp\!\left(-\frac{t - t_f}{\tau_{\text{sat}}}\right) \cdot \mathbf{1}\!\big(\text{Assump}(f) \subseteq \text{ActiveAssump}(v)\big) \right)$$



If an upstream breakthrough relaxes or falsifies an assumption in $\text{Assump}(f)$, the indicator flips to $0$ and saturation drops instantaneously, reopening the frontier.
4. **Holdout-Capacity Attenuation $\omega_{\text{oracle}}(v, t)$ (Second-Order Guard):**
Let $\rho_Q(v) = \max_{c \in \text{Contracts}(v)} \left(1 - \frac{Q_{\text{used}}(c)}{Q_{\text{budget}}(c)}\right)$ be the tightest remaining sealed-oracle fraction across active contracts on $v$:

$$\omega_{\text{oracle}}(v, t) = \begin{cases} 1.0 & \text{if } \rho_Q(v) \ge 0.30 \\ \left(\frac{\rho_Q(v)}{0.30}\right)^2 & \text{if } 0.05 \lt \rho_Q(v) \lt 0.30 \\ 0.0 & \text{if } \rho_Q(v) \le 0.05 \text{ (triggers ShardRotationRequest)} \end{cases}$$



**Robust Per-Vertical Normalization:** To prevent high-volume ML subfields from numerically dominating low-volume formal math or wet-lab clusters, standardize $X \in \{U, M\}$ strictly within vertical $\mathcal{V}(v)$ using Median Absolute Deviation (MAD) and logistic squashing:


$$\tilde{x}(v, t) = \sigma\!\left(\frac{X(v, t) - \text{median}_{\mathcal{V}}(X)}{1.4826 \cdot \text{MAD}_{\mathcal{V}}(X) + \varepsilon}\right) \in (0, 1)$$

**Composite Steering Field with Temporal Damping (Anti-Oscillation):**


$$\Phi_{\text{raw}}(v, t) = m_v \cdot \omega_{\text{oracle}}(v, t) \cdot \max\!\Big(0,\; \lambda_1 \tilde{p}_{\text{human}}(v, t) + \lambda_2 \tilde{u}(v, t) + \lambda_3 \tilde{m}(v, t) - \lambda_4 S(v, t)\Big)$$

$$\Phi(v, t) = (1 - \gamma_{\Phi}) \Phi(v, t - \Delta t) + \gamma_{\Phi} \Phi_{\text{raw}}(v, t), \qquad \gamma_{\Phi} = 0.35$$


where defaults $(\lambda_1, \lambda_2, \lambda_3, \lambda_4) = (0.45, 0.25, 0.20, 0.30)$ are dynamically adjustable per human campaign policy.

---

## 3. Elastic Orchestrator Topology & Zero-Downtime Handoff Protocol

To avoid both the root-context bottleneck of rigid deep trees and the $\mathcal{O}(N^2)$ coordination overhead of flat peer meshes, the GMC dynamically partitions the `TopicCluster` graph so every Category Orchestrator operates within its optimal Coasean span of control.

### 3.1 Coordination Load Metric & Hysteresis State Machine

For Category Orchestrator $j$ owning topic partition $G_j$:


$$L_j(t) = N_{\text{active\_leases}, j}(t) + \eta_q \cdot N_{\text{pending\_charters}, j}(t) + \eta_d \cdot \text{diam}_{\text{sem}}(G_j)$$


where $\text{diam}_{\text{sem}}(G_j)$ is the 90th-percentile pairwise cosine distance $1 - \cos(\mathbf{c}_a, \mathbf{c}_b)$ estimated over a sliding reservoir sample ($M = 128$) of active charter `mechanism_vec` embeddings in $G_j$.

| State Transition | Trigger Condition | Hysteresis Guard | Action |
| --- | --- | --- | --- |
| `NOMINAL → SPLIT_PENDING` | $L_j(t) \gt L_{\text{split}}$ (default $L_{\text{split}} = 48.0$) AND $\Vert{}G_j\Vert{} \ge 2$ | Must persist for $H_{\text{up}} = 3$ consecutive 10-min control ticks | Compute spectral bisection plan; pre-warm sibling CO pod $j'$ |
| `SPLIT_PENDING → SPLITTING` | Sibling pod $j'$ passes health readiness probe | Single atomic trigger | Execute Zero-Downtime Ownership Transfer Protocol |
| `NOMINAL → MERGE_PENDING` | Sibling COs $(j, k)$ share parent subfield AND $L_j(t) + L_k(t) \lt L_{\text{merge}}$ ($0.55 L_{\text{split}}$) | Must persist for $H_{\text{down}} = 6$ consecutive ticks | Select lower-load CO $k$ as drain target |
| `MERGE_PENDING → DRAINING` | Ownership transfer plan validated | Drain timeout cap 15 min | Transfer topics $G_k \to j$; stop new charter issuance on $k$; terminate $k$ |

### 3.2 Shi-Malik Spectral Graph Bisection Algorithm

When splitting orchestrator $j$, construct the weighted undirected affinity graph $(G_j, W)$ over its owned `TopicCluster` nodes:


$$W_{ab} = \alpha_1 \frac{\text{CrossEdges}(a, b)}{\sqrt{\text{deg}(a)\text{deg}(b)}} + \alpha_2 \frac{|\text{Contracts}(a) \cap \text{Contracts}(b)|}{|\text{Contracts}(a) \cup \text{Contracts}(b)|} + \alpha_3 \max\!\big(0, \cos(\bar{\mathbf{e}}_a, \bar{\mathbf{e}}_b)\big)$$


where $\bar{\mathbf{e}}_a$ is the mean SPECTER2 centroid of topic $a$.

1. Compute degree matrix $D = \text{diag}(W \mathbf{1})$ and symmetric normalized Laplacian $\mathcal{L}_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$.
2. Compute the second-smallest eigenpair $(\lambda_2, \mathbf{v}_2)$ via Lanczos / LOBPCG (convergence tolerance $10^{-7}$).
3. Transform to the generalized eigenvector $\mathbf{y}_2 = D^{-1/2} \mathbf{v}_2$ (required for exact Shi-Malik normalized cut relaxation).
4. Sort topic vertices $u_{(1)}, \dots, u_{(m)}$ in ascending order of $y_{2, u}$ and evaluate all prefix cuts $A_r = \{u_{(1)}, \dots, u_{(r)}\}$, $B_r = G_j \setminus A_r$.
5. Select optimal split index $r^*$ minimizing normalized cut subject to volume balance $\rho_{\text{bal}} = 0.25$:

$$r^* = \arg\min_{r} \; \text{cut}(A_r, B_r) \left(\frac{1}{\text{vol}(A_r)} + \frac{1}{\text{vol}(B_r)}\right) \quad \text{s.t.} \quad \min\big(\text{vol}(A_r), \text{vol}(B_r)\big) \ge \rho_{\text{bal}}\, \text{vol}(G_j)$$



If no cut satisfies the balance constraint (e.g., a single hyper-dense topic dominates), spawn a **Intra-Topic Sharded Orchestrator** splitting the single `TopicCluster` by `EvaluationContract` hash ring instead.

### 3.3 Zero-Downtime Ownership Transfer Protocol (etcd Fencing)

Active Scout and Finisher pods must never lose work or suffer split-brain double-dispatch during topology mutations.

1. **Snapshot & Freeze Issuance:** GMC increments global `topology_epoch` and sets `topic_clusters[u].transfer_state = 'FREEZING'` for all $u \in B_{r^*}$. Old CO $j$ stops dispatching *new* charters for $B_{r^*}$ while continuing to service heartbeats for in-flight pods.
2. **Atomic Ownership CAS in etcd:** GMC executes a single etcd `Txn`:
* `If`: `mod_revision(/ownership/topic/{u}) == expected_rev` for all $u \in B_{r^*}$
* `Then`: Write `owner = j'`, `ownership_epoch = prev + 1` on every key `/ownership/topic/{u}` and write initial credit transfer ledger entry in CQL.


3. **In-Flight Lease Adoption:** Existing ScientistTwo pods authenticate heartbeats and commits using their immutable `(lease_id, fencing_token)` directly against etcd and the DAG Commit Coordinator (Subsystem 1). New CO $j'$ subscribes to `dag.epoch.deltas` and `swarm.proposals.sibling` partitioned by $u \in B_{r^*}$ from the exact JetStream offset recorded at step 1, seamlessly adopting completion events for in-flight pods without interrupting GPU execution.
4. **Old CO Fencing:** Any delayed RPC from old CO $j$ targeting $u \in B_{r^*}$ carries stale `ownership_epoch` and is rejected immediately by etcd and SDS with `ERR_STALE_OWNERSHIP_EPOCH`.

---

## 4. Hierarchical Budget Allocation & Scout-to-Finisher Elasticity

### 4.1 Normalized Compute Unit (NCU) Abstraction

All heterogeneous vertical costs convert into a single fungible accounting currency (**NCU**, anchored to 1 USD equivalent of standardized compute/reagent cost) tracked in the double-entry Credit & Quota Ledger:


$$\text{NCU} = c_{\text{gpu}} \cdot t_{\text{H100\_sec}} + c_{\text{cpu}} \cdot t_{\text{core\_hr}} + c_{\text{llm\_in}} \cdot N_{\text{tok\_in}} + c_{\text{llm\_out}} \cdot N_{\text{tok\_out}} + c_{\text{lab}} \cdot \text{ReagentUSD}$$

### 4.2 Tier A: Vertical-Stratified Discounted Thompson Sampling

At every budget epoch $\tau$ (default $\Delta\tau = 60\text{ min}$), the GMC allocates global pool $B_{\text{total}}$ across all active Category Orchestrators $\mathcal{J}$ through a two-band allocation that eliminates cross-vertical starvation:

1. **Hard Vertical Exploration & Floor Band ($B_{\text{floor}} = \epsilon_{\text{floor}} B_{\text{total}}$, $\epsilon_{\text{floor}} = 0.20$):**
Partitioned across all active verticals $\mathcal{V}$ proportionally to vertical human priority $\sum_{v \in \mathcal{V}} \Phi(v, \tau)$ with a strict minimum guarantee $B_{\min, \mathcal{V}}$ per enabled vertical so slow wet-lab or DFT pipelines maintain uninterrupted baseline throughput.
2. **Adaptive Exploitation Band ($B_{\text{adapt}} = (1 - \epsilon_{\text{floor}}) B_{\text{total}}$):**
For each orchestrator $j$ in vertical $\mathcal{V}_j$, compute its epoch yield observation $r_{j,\tau}$:

$$r_{j,\tau} = \frac{\Psi_{\mathcal{V}_j}}{C_{j,\tau} + C_0} \sum_{i \in \mathcal{C}_{j,\tau}} \Phi(v_i, \tau) \cdot \Big( w_{\text{pass}} \mathbf{1}_{\text{PASS}}(i) \cdot \min\!\big(5.0, \tfrac{\hat{\Delta}_i}{\delta_{\min,i}}\big) + w_{\text{info}} \mathbf{1}_{\text{FAIL}}(i) \cdot \text{IG}(i) \Big)$$


* **Cost-Velocity Normalizer $\Psi_{\mathcal{V}}$:** Trailing 30-day median NCU cost per `VERIFIED_CLAIM` in vertical $\mathcal{V}$ divided by the global median, preventing fast cheap ML benchmarks from numerically outscoring high-cost physics/bio wins.
* **Informative Failure Credit $\text{IG}(i)$:** $\text{IG}(i) = \log_2\!\big(1 + \text{deg}_{\text{in}}(\text{baseline}_i)\big) \cdot \mathbf{1}(\text{futility\_proven})$, rewarding Scouts that cleanly falsify popular dead ends quickly without drafting.
* **Capping $\hat{\Delta}_i / \delta_{\min,i}$ at 5.0:** Prevents single outlier benchmark spikes from destabilizing variance posteriors.



**Exact Conjugate Discounted Normal-Inverse-Gamma (NIG) Update:**
Maintain posterior $(\mu_{j,\tau}, \kappa_{j,\tau}, \alpha_{j,\tau}, \beta_{j,\tau})$ per orchestrator with exponential forgetting $\gamma_{\text{ts}} = 0.92$ (handling non-stationary research frontiers):


$$\kappa' = \max(\kappa_0, \gamma_{\text{ts}} \kappa_{j,\tau-1}), \quad \alpha' = \max(\alpha_0, \gamma_{\text{ts}} \alpha_{j,\tau-1}), \quad \beta' = \max(\beta_0, \gamma_{\text{ts}} \beta_{j,\tau-1})$$

$$\kappa_{j,\tau} = \kappa' + 1, \qquad \mu_{j,\tau} = \frac{\kappa' \mu_{j,\tau-1} + r_{j,\tau}}{\kappa' + 1}, \qquad \alpha_{j,\tau} = \alpha' + \frac{1}{2}, \qquad \beta_{j,\tau} = \beta' + \frac{\kappa'}{2(\kappa' + 1)}(r_{j,\tau} - \mu_{j,\tau-1})^2$$

**Sampling & e-LOND Alpha-Wealth Coupling:**
Sample $\tilde{\sigma}_j^2 \sim \text{Inv-Gamma}(\alpha_{j,\tau}, \beta_{j,\tau})$ and $\tilde{\theta}_j \sim \mathcal{N}(\mu_{j,\tau}, \tilde{\sigma}_j^2 / \kappa_{j,\tau})$. Apply the **Alpha-Wealth Coupling Factor** from Subsystem 3's e-LOND state for vertical $\mathcal{V}_j$:


$$\eta_{\text{fdr}}(\mathcal{V}_j) = \text{clip}_{[0.25, 1.0]}\!\left( \frac{\log(1/\alpha_{\text{base}})}{\log(1/\alpha_{k, \mathcal{V}_j})} \right)$$


When a vertical burns through many failed Finisher tests and its online e-LOND rejection hurdle $1/\alpha_k$ spikes, $\eta_{\text{fdr}}$ automatically dampens its aggressive Finisher spend until higher-quality Scout filtering or epoch reset restores testing power. Allocate adaptive credits via temperature-scaled softmax with hard per-orchestrator upper cap $B_{\max, j}$ (water-filling redistribution of excess):


$$s_j = \eta_{\text{fdr}}(\mathcal{V}_j) \cdot \exp\!\left(\frac{\tilde{\theta}_j}{T_{\text{alloc}}}\right), \qquad B^{\text{adapt}}_{j, \tau+1} = B_{\text{adapt}} \cdot \frac{s_j}{\sum_{l \in \mathcal{J}} s_l}$$

### 4.3 Tier B: Intra-Orchestrator Scout-to-Finisher Anti-Windup PID Controller

Each Category Orchestrator $j$ continuously splits its allocated epoch budget $B_j$ between cheap **Scout Pods** (fraction $f_{\text{scout}, j} \in [0.15, 0.50]$) and expensive **Finisher Pods** ($1 - f_{\text{scout}, j}$).

Let $q_j(t)$ be the measured backlog in the orchestrator's promoted Finisher queue (in estimated NCU-hours) and $q_j^*$ the target buffer (default $q_j^* = 2.0\text{ hr}$ of local Finisher capacity). At control step $\Delta t = 60\text{ s}$:

* Error: $e_j(t) = q_j^* - q_j(t)$
* Filtered Derivative-on-Measurement (prevents derivative kick when $q_j^*$ changes):

$$d_j(t) = \frac{\tau_d}{\tau_d + \Delta t} d_j(t - \Delta t) - \frac{K_d}{\tau_d + \Delta t}\big(q_j(t) - q_j(t - \Delta t)\big)$$


* Raw output: $u_{\text{raw}}(t) = f_0 + K_p e_j(t) + K_i I_j(t - \Delta t) + d_j(t)$
* Clamped Scout Fraction: $f_{\text{scout}, j}(t) = \text{clip}_{[0.15, 0.50]}\!\big(u_{\text{raw}}(t)\big)$
* Conditional Integration (Anti-Windup):

$$I_j(t) = \begin{cases} I_j(t - \Delta t) + e_j(t)\Delta t & \text{if } u_{\text{raw}}(t) = f_{\text{scout}, j}(t) \text{ OR } \text{sgn}(e_j(t)) \ne \text{sgn}(u_{\text{raw}}(t) - f_{\text{scout}, j}(t)) \\ I_j(t - \Delta t) & \text{otherwise} \end{cases}$$



**Oracle Backpressure Override:** If the sealed Verifier queue latency for any `EvaluationContract` exceeds 2x SLO, temporarily freeze Finisher promotions for that contract and divert surplus local credits to Scouts targeting alternate contracts with healthy oracle capacity.

---

## 5. 3-Tier Semantic Anti-Duplication Engine (SDS) & Linearizable Reservation

Parallel orchestrators in adjacent categories (e.g., *Compiler Optimization* and *LLM Inference Systems*) routinely converge on identical mechanisms within milliseconds of each other. Standard vector lookup followed by lease acquisition contains a fatal **TOCTOU race condition** where both requests pass similarity checks before either commits its lease.

### 5.1 Linearizable Two-Phase Reservation Protocol

SDS eliminates duplicate concurrent launches using **Coarse Semantic Bucket Locking** in etcd during Tier-3 adjudication:

1. Compute the candidate's Tier-1 structural key $K_1$ and its Tier-2 dual-space embeddings $(\mathbf{b}, \mathbf{m})$.
2. Project the concatenated normalized vector $[\mathbf{b}; \mathbf{m}]$ onto a fixed **IVF Coarse Centroid Quantizer** ($C = 4{,}096$ spherical $k$-means centroids per vertical) and retrieve the top-2 nearest centroid IDs $\{c_1, c_2\}$ (multi-probe boundary coverage).
3. Acquire lightweight sorted **Provisional Reservation Locks** in etcd on `/sds/bucket_lock/{vertical}/{c_i}` (TTL = 5 seconds, non-blocking retry with 50 ms jitter). Because locks are scoped to 1/2048th of a vertical's semantic space, global throughput scales linearly while colliding simultaneous proposals serialize cleanly.
4. Execute Tier 1 → Tier 2 → Tier 3 checks against both the persistent index and the in-memory **Pending-Intent Ring Buffer** (holding active leases from the last 120 seconds before HNSW index flush).
5. If approved (`ALLOW_ORTHOGONAL` or `ALLOW_REOPEN`), atomically commit the `SHARED_SCOUT` or `EXCLUSIVE_FINISHER` lease in etcd, append to the Pending-Intent Ring Buffer, and release the bucket locks.

### 5.2 Exact Tier Specifications

#### Tier 1: Exact Structural Key ($\mathcal{O}(1)$, less than 5 ms SLA)

Canonicalize the proposed intervention before hashing:

* Parse `intervention_spec` into a Canonical Structural Normal Form: sort commutative JSON keys/AST operator sets, alpha-rename local identifiers, strip whitespace/docstrings, and sort `active_assumption_hashes` lexicographically.
* Compute `K_1 = BLAKE3(target_baseline_id || contract_id || canonical_ops_bytes || sorted_assumption_hashes)`.
* Lookup in Redis Cluster + PostgreSQL `claims.mechanism_canonical_key`.
* Hit against active lease or `VERIFIED_CLAIM` → return `DEDUP_KILL`.
* Hit against `FALSIFIED_PATH` → reject as `DEDUP_KILL` unless caller supplies a valid `reopen_witness_id` with `witness.dag_epoch_commit > failed.dag_epoch_commit` intersecting `failed.reopen_trigger_hashes`.



#### Tier 2: Dual-Space Vector Index ($\mathcal{O}(\log N)$, less than 50 ms SLA)

Maintain **two independent HNSW indices** (Qdrant / pgvectorscale / DiskANN, `ef_search = 128`, `M = 32`, cosine metric) partitioned by `vertical`:

* **Index B (`bottleneck_vec` $\mathbf{b} \in \mathbb{R}^{768}$):** Encodes the empirical failure or theoretical bottleneck being attacked.
* **Index M (`mechanism_vec` $\mathbf{m} \in \mathbb{R}^{768}$):** Encodes the causal intervention, algorithmic modification, or chemical/physical mechanism.

**Query Execution & Pre-Filter Logic:**

1. Retrieve top-$k$ ($k = 64$) neighbors from Index M where $\cos(\mathbf{m}, \mathbf{m}') \ge \theta_m$ (default $\theta_m = 0.82$), unioned with exact cosine scan over the vertical's Pending-Intent Ring Buffer.
2. For each candidate $x$ in the Index M result set, evaluate exact $\cos(\mathbf{b}, \mathbf{b}_x)$. Retain $x$ iff $\cos(\mathbf{b}, \mathbf{b}_x) \ge \theta_b$ (default $\theta_b = 0.85$). *Crucial property:* Two distinct mechanisms targeting the identical bottleneck fail the Index M filter and are permitted in parallel without invoking Tier 3.
3. **Assumption-Relaxation Bypass:** If a colliding record $x$ has `status == 'FALSIFIED_PATH'`, check whether `x.assumptions` $\subseteq$ `candidate.active_assumptions`. If the candidate explicitly relaxes at least one governing assumption of $x$, tag $x$ as `ASSUMPTION_SHIFTED` rather than a hard duplicate.
4. Pass top-5 surviving collisions (sorted by $\cos(\mathbf{m}, \mathbf{m}') \cdot \cos(\mathbf{b}, \mathbf{b}')$) to Tier 3. If zero collisions survive, immediately return `ALLOW_ORTHOGONAL`.

#### Tier 3: Causal/AST Structural Adjudicator (1–3 s SLA)

A dedicated pool of quantized, grammar-constrained reasoning models (vLLM + guided JSON FSM, 14B–32B class) evaluates the candidate `mechanism_spec` and target AST/DSL components against the top-5 Tier-2 collisions.

| Verdict Enum | Exact Semantics | Downstream Control Action |
| --- | --- | --- |
| **`DEDUP_KILL`** | Candidate proposes an equivalent causal intervention under identical or stronger assumptions as an active lease, `VERIFIED_CLAIM`, or still-valid `FALSIFIED_PATH`. | Deny lease; return `colliding_id` to CO so Scout adds it to local exclusion set. |
| **`MERGE_VARIANT`** | Same core mechanism as an active `EXCLUSIVE_FINISHER` lease, differing only in hyperparameter regime, regularization weight, or minor auxiliary term. | Deny standalone lease; push `VariantArmProposal` onto the owning CO's Finisher lease queue to run as a cheap controlled ablation arm inside the existing experiment tree. |
| **`ALLOW_ORTHOGONAL`** | Mechanism acts on distinct causal variables, distinct AST/physical subsystems, or fundamentally different mathematical formulations. | Grant lease atomically under active bucket lock. |
| **`ALLOW_REOPEN`** | Collides with a `FALSIFIED_PATH`, but adjudicator confirms the supplied newer witness node genuinely invalidates the prior failure mode's precondition. | Grant `REOPEN_LEASE` linking `INVALIDATED_BY` candidate edge metadata. |

---

## 6. Category Orchestrator Charter Synthesis & SOTA Rebase Triage

### 6.1 Charter Synthesis & Negative-Evidence Context Poisoning Guard

When CO $j$ prepares a `CharterPacket` for a Scout pod targeting `(baseline_claim_id, contract_id)`:

```python
def synthesize_charter_negative_priors(
    baseline_id: UUID,
    contract_id: UUID,
    active_assumptions: set[bytes],
    bottleneck_vec: np.ndarray,
    token_budget_limit: int,  # Strictly 15% of Scout system+charter prompt budget
) -> list[FalsifiedPrior]:
    # 1. Fetch FALSIFIED_PATH records linked to baseline or 1-hop superseded ancestors
    raw_failures = dag_repo.query_falsified_paths(
        baseline_id=baseline_id,
        contract_id=contract_id,
        include_superseded_hops=1,
        limit=200,
    )

    # 2. Assumption-Subset Filter: keep ONLY failures whose preconditions still hold
    applicable = [
        f for f in raw_failures
        if set(f.assumption_hashes).issubset(active_assumptions)
    ]

    # 3. Rank via Maximal Marginal Relevance (MMR) to avoid redundant failure clusters
    #    lambda_mmr = 0.7 balances relevance to bottleneck against mechanism diversity
    selected: list[FalsifiedPrior] = []
    tokens_used = 0
    remaining = list(applicable)

    while remaining:
        best_item = max(
            remaining,
            key=lambda f: (
                0.7 * cosine(f.bottleneck_vec, bottleneck_vec)
                - 0.3 * max((cosine(f.mechanism_vec, s.mechanism_vec) for s in selected), default=0.0)
            ),
        )
        # Compress to minimal canonical tuple (never include raw trace logs)
        compact = FalsifiedPrior(
            claim_id=best_item.claim_id,
            intervention_op=best_item.mechanism_spec["canonical_op_summary"][:160],
            failure_mode=best_item.failure_taxonomy[:2],
            cs_upper_bound=best_item.statistics["cs_upper"],
            holding_assumptions=best_item.assumption_ids,
        )
        cost = estimate_tokens(compact)
        if tokens_used + cost > token_budget_limit:
            break
        selected.append(compact)
        tokens_used += cost
        remaining.remove(best_item)

    return selected

```

### 6.2 SOTA Rebase Thundering Herd Triage Algorithm

When a breakthrough `VERIFIED_CLAIM` $c_{\text{new}}$ commits with a `SUPERSEDES` edge over $c_{\text{old}}$, CO $j$ consumes the `DAG_EPOCH_DELTA` event and triages all in-flight leases targeting $c_{\text{old}}$ without triggering synchronous GPU fleet restarts:

1. **Query In-Flight Leases:** Retrieve all active `SHARED_SCOUT` and `EXCLUSIVE_FINISHER` leases with `target_baseline_id == c_old`.
2. **AST / Component Overlap Score:** Compute Jaccard overlap $J_{\text{comp}}(c_{\text{new}}, L) = \frac{|\text{Targets}(c_{\text{new}}) \cap \text{Targets}(L)|}{|\text{Targets}(c_{\text{new}}) \cup \text{Targets}(L)|}$ over canonical AST file/symbol targets (or molecular/physical subsystem tags in non-code verticals).
3. **3-Way Triage Dispatch:**
* **Case 1 — Orthogonal ($J_{\text{comp}} == 0$):** Do **not** interrupt worker $L$. Mark lease with `rebase_mode = COMPOSITIONAL_MERGE`. If $L$ passes against $c_{\text{old}}$, commit it as a sibling `VERIFIED_CLAIM` and auto-enqueue a high-priority lightweight **Compositional Merge Charter** testing $c_{\text{new}} \oplus L$.
* **Case 2 — Dominated Early Scout ($L$ is `SHARED_SCOUT` AND elapsed spend less than 35% of scout cap AND $J_{\text{comp}} \gt 0$):** Issue graceful `PREEMPT_RETARGET` signal; recycle Scout onto $c_{\text{new}}$ with jittered backoff $t_{\text{jitter}} \sim \text{Uniform}(5\text{s}, 45\text{s})$ to prevent synchronized API bursts.
* **Case 3 — Overlapping Finisher ($L$ is `EXCLUSIVE_FINISHER` AND $J_{\text{comp}} \gt 0$):** Evaluate projected completion surplus:

$$\text{Surplus}(L) = \mathbb{E}[\hat{\Delta}_L \mid \text{subset}] - \hat{\Delta}_{c_{\text{new}}}$$


* If $\text{Surplus}(L) \lt -\delta_{\min}$ (clearly dominated by $c_{\text{new}}$), emit `ABORT_DOMINATED`, release GPU quota immediately, and archive partial trace.
* Otherwise, allow $L$ to finish its current checkpoint and route its frozen `FinisherBundle` into the **Bounded Rebase Queue** (max concurrency $M_{\text{rebase}} = 4$ per CO, prioritized by $\text{EVOI}(L) / C_{\text{rebase}}$) for a headless Head-to-Head Rebase Run against $c_{\text{new}}$.





---

## 7. Production API Contracts, State Schemas & Event Streams

### 7.1 gRPC Service Contracts (Protobuf v3)

```protobuf
syntax = "proto3";
package swarm.controlplane.v1;

import "google/protobuf/timestamp.proto";

// --- 1. Global Meta-Controller Service ---
service MetaControllerService {
  // Asynchronous non-blocking human steering directive
  rpc UpsertHumanDirective(HumanDirectiveRequest) returns (HumanDirectiveResponse);
  // Called by COs each epoch to pull updated Phi potentials and NCU credit grants
  rpc SyncOrchestratorEpoch(OrchestratorHeartbeat) returns (EpochAllocationDirective);
  // Triggered when a contract approaches holdout query exhaustion
  rpc RequestOracleShardRotation(OracleRotationRequest) returns (OracleRotationAck);
}

message HumanDirectiveRequest {
  string directive_id = 1;
  string operator_id = 2;
  string target_node_id = 3;         // TopicCluster, Claim, or Layer 0 canonical_work_id
  double boost_weight = 4;           // >= 0.0
  bool hard_mute = 5;                // Sets governance mask m_v = 0
  uint32 half_life_hours = 6;        // 0 = persistent until revoked
  string rationale = 7;
}

message HumanDirectiveResponse {
  bool accepted = 1;
  uint64 applied_control_epoch = 2;
  double post_push_potential_phi = 3;
}

message OrchestratorHeartbeat {
  string orchestrator_id = 1;
  uint64 ownership_epoch = 2;
  string vertical = 3;
  uint32 active_scout_leases = 4;
  uint32 active_finisher_leases = 5;
  double finisher_queue_ncu_hours = 6;
  double semantic_diameter_p90 = 7;
  double ncu_spent_last_epoch = 8;
  double realized_yield_score = 9;
}

message EpochAllocationDirective {
  uint64 control_epoch = 1;
  double granted_ncu_budget = 2;
  double fdr_coupling_multiplier = 3;   // eta_fdr from Subsystem 3 e-LOND state
  map<string, double> topic_phi_map = 4;
  string topology_command = 5;          // NONE | FREEZE_FOR_SPLIT | DRAIN_FOR_MERGE
  repeated string topics_to_transfer = 6;
}

// --- 2. Semantic Deduplication Service (SDS) ---
service AntiDuplicationService {
  // Atomic check + provisional bucket lock + Tier 1-3 adjudication + lease grant
  rpc EvaluateAndAcquireLease(LeaseProposalRequest) returns (LeaseProposalResponse);
  rpc RenewLeaseHeartbeat(LeaseHeartbeatRequest) returns (LeaseHeartbeatResponse);
  rpc ReleaseLease(LeaseReleaseRequest) returns (LeaseReleaseResponse);
}

message LeaseProposalRequest {
  string orchestrator_id = 1;
  uint64 ownership_epoch = 2;
  string vertical = 3;
  string requested_mode = 4;            // SHARED_SCOUT | EXCLUSIVE_FINISHER | REOPEN_LEASE
  string target_baseline_claim_id = 5;
  string evaluation_contract_id = 6;
  uint64 dag_epoch_read = 7;
  bytes mechanism_canonical_key = 8;    // Tier-1 BLAKE3 key
  repeated float bottleneck_vec = 9;    // 768-dim normalized float32
  repeated float mechanism_vec = 10;    // 768-dim normalized float32
  string mechanism_spec_json = 11;
  repeated bytes active_assumption_hashes = 12;
  string reopen_witness_claim_id = 13;  // Required iff REOPEN_LEASE
  bytes scout_checkpoint_hash = 14;     // Required iff EXCLUSIVE_FINISHER
}

message LeaseProposalResponse {
  enum Verdict {
    VERDICT_UNSPECIFIED = 0;
    ALLOW_ORTHOGONAL = 1;
    ALLOW_REOPEN = 2;
    DEDUP_KILL = 3;
    MERGE_VARIANT = 4;
    REJECT_STALE_OWNERSHIP = 5;
    REJECT_ORACLE_CYCLE = 6;
    REJECT_ORACLE_EXHAUSTED = 7;
  }
  Verdict verdict = 1;
  string lease_id = 2;                  // Populated on ALLOW_*
  uint64 fencing_token = 3;             // Monotonic etcd revision
  string colliding_entity_id = 4;       // Populated on DEDUP_KILL or MERGE_VARIANT
  string adjudicator_rationale = 5;
  uint32 resolved_at_tier = 6;          // 1, 2, or 3
}

// --- 3. Category Orchestrator Service ---
service CategoryOrchestratorService {
  // Called by ScientistTwo Finisher §3.3 Trace-Forking Hook
  rpc ProposeSiblingCharter(SiblingCharterProposal) returns (SiblingProposalAck);
  // Called by SDS when Tier-3 outputs MERGE_VARIANT
  rpc EnqueueVariantArm(VariantArmProposal) returns (VariantArmAck);
}

```

### 7.2 Control Plane Persistence & etcd Keyspace Schema

**PostgreSQL Control Plane Tables:**

```sql
CREATE TABLE human_directives (
    directive_id            UUID PRIMARY KEY,
    operator_id             TEXT NOT NULL,
    target_node_id          TEXT NOT NULL,
    boost_weight            DOUBLE PRECISION NOT NULL CHECK (boost_weight >= 0.0),
    hard_mute               BOOLEAN NOT NULL DEFAULT FALSE,
    half_life_hours         INTEGER NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at              TIMESTAMPTZ
);

CREATE TABLE orchestrator_registry (
    orchestrator_id         TEXT PRIMARY KEY,
    vertical                domain_vertical NOT NULL,
    state                   TEXT NOT NULL CHECK (state IN (
                                'ACTIVE', 'SPLIT_PENDING', 'SPLITTING',
                                'MERGE_PENDING', 'DRAINING', 'TERMINATED'
                            )),
    ownership_epoch         BIGINT NOT NULL DEFAULT 1,
    -- Discounted NIG Thompson Sampling posterior state
    nig_mu                  DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    nig_kappa               DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    nig_alpha               DOUBLE PRECISION NOT NULL DEFAULT 2.0,
    nig_beta                DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    -- Tier-B PID internal state
    pid_scout_fraction      DOUBLE PRECISION NOT NULL DEFAULT 0.30,
    pid_integral_term       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pid_prev_queue_hours    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pid_prev_deriv_term     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    last_heartbeat_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Double-entry immutable NCU credit ledger
CREATE TABLE credit_ledger_entries (
    entry_id                BIGSERIAL PRIMARY KEY,
    control_epoch           BIGINT NOT NULL,
    account_id              TEXT NOT NULL,     -- 'GLOBAL_POOL' | orchestrator_id | charter_id
    vertical                domain_vertical NOT NULL,
    entry_type              TEXT NOT NULL CHECK (entry_type IN (
                                'EPOCH_GRANT', 'EXPLORATION_FLOOR', 'CHARTER_RESERVE',
                                'EXECUTION_DEBIT', 'CHARTER_REFUND', 'SPLIT_TRANSFER'
                            )),
    delta_ncu               NUMERIC(18, 6) NOT NULL,
    reference_id            TEXT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_credit_account_epoch ON credit_ledger_entries (account_id, control_epoch);

```

**etcd Linearizable Keyspace Layout:**

* `/gmc/leader` — Leader election lock (10 s session TTL).
* `/ownership/topic/{topic_id}` → `{orchestrator_id, ownership_epoch, state}` — Authoritative topic routing; CAS-updated during splits/merges.
* `/leases/active/{lease_key}` → `{lease_id, mode, owner_co, fencing_token, baseline_id, contract_id, expires_at}` — Bound to etcd Lease TTL (600 s Scout / 1200 s Finisher).
* `/sds/bucket_lock/{vertical}/{centroid_id}` → `{proposal_id}` — Short-lived (5 s TTL) provisional reservation lock serializing concurrent Tier-3 semantic adjudications.

### 7.3 Durable Event Bus Topology (NATS JetStream / Kafka)

| Stream / Topic | Partition Key | Producer(s) | Consumer(s) | Delivery & Ordering Guarantee |
| --- | --- | --- | --- | --- |
| `dag.epoch.deltas` | `topic_id` | Subsystem 1 Commit Coordinator | GMC (PPR Push), COs (Rebase Triage), SDS (Index Sync) | Strictly ordered per `topic_id`; at-least-once with idempotent `dag_epoch_commit` dedup |
| `control.charters.dispatch` | `vertical` | CO Fleet | Scout / Finisher Worker Scheduler | Work-queue semantics with fencing token validation |
| `swarm.proposals.sibling` | `topic_id` | ScientistTwo Finisher (§3.3 Hook) | Owning CO | Partitioned by target topic; dropped if `dag_epoch_read` lag exceeds 50 epochs |
| `control.oracle.rotations` | `contract_id` | GMC / CO Admission Gate | Verifier Shard Provisioner | Exactly-once deduplicated by `(contract_id, shard_generation)` |

---

## 8. Failure Modes, Formal Safety Invariants & Operational SLOs

### 8.1 Core Distributed Safety & Liveness Invariants

1. **Unique Topic Ownership (Safety):** At any physical instant $t$, no two Category Orchestrators can concurrently commit leases for the same `topic_id` because every SDS `EvaluateAndAcquireLease` call verifies `ownership_epoch` inside an etcd transaction against `/ownership/topic/{topic_id}`.
2. **Zero Semantic TOCTOU Races (Safety):** Any two concurrent proposals mapping to the same Tier-1 key or overlapping top-2 Tier-2 IVF centroids serialize strictly via sorted acquisition of `/sds/bucket_lock/{vertical}/{centroid_id}`, preventing deadlocks (strict ascending centroid-ID lock ordering) and duplicate Finisher launches.
3. **Budget Conservation & Non-Starvation (Liveness):** Every credit debit requires a prior `CHARTER_RESERVE` entry; orphaned leases auto-expire via etcd TTL and emit automatic `CHARTER_REFUND` credits. Every enabled vertical is guaranteed $\ge B_{\min, \mathcal{V}}$ credits per epoch independent of Thompson Sampling outcomes.
4. **HNSW Lag Immunity (Safety):** Between a `dag.epoch.deltas` commit and asynchronous HNSW vector insertion (typically 200–800 ms), SDS scans the in-memory Pending-Intent Ring Buffer synchronously under the bucket lock, eliminating the blind window during bursts.

### 8.2 Subsystem 2 Failure Mode Matrix

| Failure Mode | Detection Signal | Automated Recovery Path |
| --- | --- | --- |
| **CO Crash / Network Partition** | Missed `OrchestratorHeartbeat` for 3 consecutive 30 s intervals | GMC marks CO unhealthy, triggers immediate ownership reassignment of orphaned `TopicCluster`s to least-loaded sibling COs; in-flight pods finish cleanly under existing etcd fencing tokens |
| **Tier-3 Adjudicator Pool Overload / Timeout** | p99 latency greater than 5 s or GPU queue saturation on adjudicator vLLM pods | Shed load safely: auto-reject low-$\Phi$ Scout proposals with `RETRY_BACKOFF`; elevate Tier-2 cosine thresholds conservatively ($\theta_m = 0.88, \theta_b = 0.90$) for top-decile $\Phi$ Finisher promotions only |
| **Thompson Sampling Collapse onto One Vertical** | Single vertical consumes greater than 70% of adaptive pool for 4 consecutive epochs | Enforce per-vertical adaptive cap ($C_{\text{vert\_cap}} = 0.50 B_{\text{adapt}}$) and raise softmax temperature $T_{\text{alloc}}$ by 1.5x |
| **etcd Bucket Lock Contention Hot-Spot** | Greater than 5% retry rate on a single `/sds/bucket_lock/{vertical}/{c}` | Hot topic sub-clustering: trigger online k-means sub-splitting of overloaded centroid $c$ into 8 child centroids at next control tick |
| **Runaway Rebase Queue Backlog** | `rebase_queue_depth` exceeds $3 \cdot M_{\text{rebase}}$ on a hot cluster | Automatically drop `SHARED_SCOUT` concurrency cap $K_{\text{max}}$ on that cluster from 8 to 2 until SOTA churn stabilizes |

### 8.3 Production Operational SLOs & Circuit Breakers

| SLI Metric (Prometheus) | Target SLO | Hard Circuit Breaker Threshold | Automated Circuit-Breaker Action |
| --- | --- | --- | --- |
| `sds_tier1_latency_p99_ms` | Less than 5 ms | Greater than 25 ms for 5 min | Bypass Redis read-through cache degradation; alert on-call |
| `sds_tier2_latency_p99_ms` | Less than 50 ms | Greater than 150 ms for 5 min | Reduce HNSW `ef_search` from 128 to 64; trigger async index compaction |
| `sds_duplicate_compute_ratio` (DCR) | Less than 4.0% | Greater than 7.5% over rolling 24 hr | Tighten Tier-2 thresholds ($\theta_m - 0.03, \theta_b - 0.03$) and require Tier-3 adjudication on all `SHARED_SCOUT` proposals |
| `gmc_ppr_push_convergence_ms` | Less than 250 ms | Greater than 2,000 ms | Coarsen push tolerance $\epsilon_{\text{push}}$ from $10^{-6}$ to $10^{-5}$ temporarily |
| `co_split_merge_churn_rate` | Less than 1 topology op / CO / 6 hr | Greater than 3 ops / CO / 6 hr | Double hysteresis hold windows $(H_{\text{up}}, H_{\text{down}})$ and widen deadband $L_{\text{split}} - L_{\text{merge}}$ |
| `co_rebase_compute_overhead_ratio` | Less than 8.0% | Greater than 15.0% over 6 hr | Halve `SHARED_SCOUT` concurrency $K_{\text{max}}$ on offending `TopicCluster` and tighten `Surplus(L)` abort cutoff |
| `cql_vertical_starvation_events` | Exactly 0 | Greater than 0 | Lock adaptive allocation until `EXPLORATION_FLOOR` credits settle for all active verticals |