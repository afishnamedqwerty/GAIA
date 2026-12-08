# Subsystem 3 Project Specification: Cross-Vertical Statistical Gating & Holdout Protection Engine (`S3-SGHP`)

**Document Status:** Production Architecture & Mathematical Specification

**Scope:** Statistical inference, anytime-valid gating, online multiple-testing control, adaptive holdout defense, causal ablation attribution, Pareto dominance, and cryptographic attestation across all research verticals.

**Trust Boundary:** `S3-SGHP` executes inside a privileged verification enclave isolated from ScientistTwo Scout/Finisher pods. ScientistTwo agents never obtain direct access to sealed oracle shards, e-LOND ledger mutation endpoints, or signing keys.

---

## 1. System Boundary, Threat Model & Formal Invariants

### 1.1 Architectural Role

`S3-SGHP` sits between the **Cross-Vertical Execution Harness (Subsystem 5)**, the **Zero-Context Independent Verifier (Subsystem 4)**, and the **Layer 1 DAG Commit Coordinator (Subsystem 1)**. It transforms cryptographically signed execution telemetry into binding epistemic verdicts: `PROMOTE`, `PASS` (`VERIFIED_CLAIM`), `FAIL` (`FALSIFIED_PATH`), `INCONCLUSIVE` (`OPEN_CONJECTURE`), or `UNDERDETERMINED_STALLED`.

### 1.2 Second-Order Threat Model & Engineered Mitigations

| Second-Order Hazard | Failure Mechanism in Persistent Swarms | Hard Mitigation Enforced by `S3-SGHP` |
| --- | --- | --- |
| **Sequential Peeking & Adaptive Stopping** | ScientistTwo loops inspect intermediate seeds/replicates and halt on transient positive excursions, inflating fixed-horizon Type-I error from $\alpha$ to greater than $0.40$. | All quantitative gates use anytime-valid **e-processes** and running-intersection **Confidence Sequences** (valid at arbitrary data-dependent stopping times). |
| **Arbitrary Cross-Branch Dependence** | Parallel orchestrators test correlated hypotheses on overlapping baselines, datasets, and codebases, breaking BH and classical online alpha-investing. | Global multiple-testing control via **Vertical-Partitioned e-LOND**, which remains valid under arbitrary dependence with zero reshaping loss. |
| **Cross-Vertical Alpha-Wealth Starvation** | High-velocity ML tasks consume thousands of tests per day, collapsing $\alpha_k$ thresholds for slower physics/DFT and wet-lab verticals. | Strict per-vertical weight allocation $w_v$ ($\sum_v w_v = 1$) with independent vertical e-LOND streams and slow-decaying heavy-tailed $\gamma_k$ schedules. |
| **Adaptive Holdout Exhaustion** | Even with Zero-Context Verifiers, months of binary `PASS`/`FAIL` commits leak $\mathcal{O}(\log M)$ bits of sealed holdout state back into the DAG. | Dual-counter **Thresholdout + Rényi DP Max-Information Vault** with zero-feedback bit confinement and automated shard rotation at exhaustion. |
| **Implicit Epistemic Cycles** | A swarm trains Surrogate $B$ on traces from Claim $A$ and uses $B$ to validate Claim $A'$ superseding $A$. | Pre-evaluation **Oracle Independence Invariant** verifying disjointness of candidate artifact lineage and oracle lineage hashes. |
| **Spurious Attribution & Complexity Creep** | Baseline bug-fixes, hyperparameter drift, or bloated multi-component patches pass aggregate metrics without causal validity. | Mandatory **Leave-One-Out Attribution & Parsimony Gate** plus multi-objective **Pareto Dominance** checks on resource vectors. |
| **Zombie `INCONCLUSIVE` Compute Sinks** | High-noise branches loop indefinitely in staging without narrowing uncertainty. | Joint stopping rule combining hard TTL, **Efficiency-Normalized Variance Contraction**, and **Expected Value of Information (EVOI)** cutoff. |

### 1.3 Core Mathematical Invariants

Every production deployment of `S3-SGHP` must satisfy five hard invariants:

1. **Anytime Type-I Validity:** For every null hypothesis $H_{0,k}: \theta_k \le \delta_{\min, k}$ and any data-dependent stopping time $\tau \in \mathbb{N} \cup \{\infty\}$, $\mathbb{P}_{H_{0,k}}(E_\tau \ge 1/\alpha) \le \alpha$.
2. **Global Swarm FDR Guarantee:** Across all $V$ research verticals under arbitrary temporal and spatial dependence, $\text{FDR}_{\text{global}} = \mathbb{E}\!\left[\frac{\sum_{v=1}^V V_v}{\max(1, \sum_{v=1}^V R_v)}\right] \le \alpha_{\text{global}}$ (default $\alpha_{\text{global}} = 0.01$).
3. **Zero-Starvation Isolation:** No vertical $v$ can reduce the per-test $\alpha$ schedule of any other vertical $v' \ne v$.
4. **Oracle Independence:** For candidate artifact $h$ and contract $c$, no e-value is certified unless $\mathcal{A}^*(h) \cap \mathcal{O}(c) = \emptyset$.
5. **Bounded Holdout Overfitting:** On every sealed shard $s$ of size $n_s$, the cumulative adaptive generalization error $|\hat{\Delta}_{\text{hold}} - \Delta_{\text{true}}|$ remains bounded by $\tau_{\text{gen}}$ with probability at least $1 - \beta_{\text{gen}}$ until shard retirement.

---

## 2. Mathematical Core: Anytime-Valid e-Processes & Confidence Sequences

### 2.1 Canonical Hypothesis Formulation

Every quantitative `EvaluationContract` specifies a paired improvement metric $D_i = Y_i^{\text{cand}} - Y_i^{\text{base}}$ (oriented so higher is better) and a **Region of Practical Equivalence (ROPE)** threshold $\delta_{\min} \ge 0$ representing the Minimum Practically Important Difference. `S3-SGHP` maintains two coupled one-sided e-processes at every replicate step $t$:

* **Efficacy Process $E_t^+(\delta_{\min})$:** Tests $H_0^+: \mu \le \delta_{\min}$ against $H_1^+: \mu \gt \delta_{\min}$ (drives `PASS` / `PROMOTE`).
* **Futility Process $E_t^-(\delta_{\min})$:** Tests $H_0^-: \mu \ge \delta_{\min}$ against $H_1^-: \mu \lt \delta_{\min}$ by feeding negated residuals $-D_i$ with boundary $-\delta_{\min}$ (drives early `FAIL` short-circuiting).

### 2.2 Four Canonical e-Process Families

Each `EvaluationContract` binds explicitly to one statistical family matching its metric support and noise geometry.

#### Family A: `BETTING_ONS` (Bounded Metrics, $D_i \in [a, b]$)

Used for accuracy, F1, AUC, success rates, normalized energies, and bounded scores. Map $Z_i = \frac{D_i - a}{b - a} \in [0, 1]$ and $\mu_0 = \frac{m - a}{b - a} \in (0, 1)$. Define the **Predictable Plug-in Betting Martingale** (Waudby-Smith & Ramdas):


$$E_t^+(m) = \prod_{i=1}^{t} \Big(1 + \lambda_i (Z_i - \mu_0)\Big), \qquad E_0^+(m) = 1$$


To guarantee nonnegativity ($1 + \lambda_i(Z_i - \mu_0) \gt 0$ a.s.) and strictly $\mathcal{F}_{i-1}$-measurable bets, update $\lambda_i$ via **Online Newton Step (ONS)** minimizing convex log-loss $\ell_i(\lambda) = -\ln(1 + \lambda(Z_i - \mu_0))$:


$$g_i = \frac{-(Z_i - \mu_0)}{1 + \lambda_i (Z_i - \mu_0)}, \qquad A_i = A_{i-1} + g_i^2 \;\;(A_0 = 1)$$

$$\lambda_{i+1} = \text{clip}_{\left[0,\, \frac{c}{\mu_0}\right]}\!\left(\lambda_i - \frac{2}{2 - \ln 3} \cdot \frac{g_i}{A_i}\right), \qquad \lambda_1 = 0, \;\; c = 0.75$$


Under $H_0^+: \mathbb{E}[Z_i \mid \mathcal{F}_{i-1}] \le \mu_0$, $\mathbb{E}[1 + \lambda_i(Z_i - \mu_0) \mid \mathcal{F}_{i-1}] \le 1$, making $E_t^+(m)$ a nonnegative supermartingale.

#### Family B: `SELF_NORMALIZED_SYMMETRIC` (Unbounded Paired Differences, Unknown Variance)

Used for unbounded continuous paired differences (log-perplexity, wall-clock speedup, continuous loss) where baseline and candidate share paired seeds/instances so noise $\epsilon_i = D_i - \mu$ is symmetric around zero without requiring any known variance upper bound $\sigma^2$. Define the **One-Sided Self-Normalized e-Process**:


$$E_t^+(m) = \prod_{i=1}^{t} \exp\!\left( \lambda_i (D_i - m) - \frac{\lambda_i^2}{2} (D_i - m)^2 \right), \qquad \lambda_i \ge 0 \text{ is } \mathcal{F}_{i-1}\text{-measurable}$$


**Validity Proof Sketch:** Let $f(u) = \exp(u - u^2/2)$, $v = \lambda_i |\epsilon_i| \ge 0$, and $b = -\lambda_i (\mu - m) \ge 0$ under $H_0^+$. Set $u_1 = v - b$ and $u_2 = -v - b$. If $u_1 \le 0$, both $u_1, u_2 \le 0$ so $f(u_1), f(u_2) \le 1$. If $u_1 \gt 0$, then $u_2 = -u_1 - 2b \le -u_1 \lt 0$; since $f$ is strictly increasing on $(-\infty, 0]$, $f(u_2) \le f(-u_1)$, giving $\frac{1}{2}[f(u_1) + f(u_2)] \le \cosh(u_1) e^{-u_1^2/2} \le 1$ unconditionally. Predictable betting scale:


$$\lambda_i = \text{clip}_{[0,\, \lambda_{\max}]}\!\left( \frac{\max(0, \hat{\mu}_{i-1} - m)}{\hat{\nu}_{i-1} + \rho_0} \right)$$


where $\hat{\mu}_{i-1}$ and $\hat{\nu}_{i-1} = \frac{1}{i-1}\sum_{j=1}^{i-1} (D_j - m)^2$ are running empirical moments regularized by prior scale $\rho_0$.

#### Family C: `CATONI_HEAVY_TAIL` (Unbounded Asymmetric Heavy-Tailed Metrics, Known Variance Bound $v$)

Used when noise is skewed or heavy-tailed (RL episodic returns, bioassay outliers) and only a conservative upper bound $\text{Var}(D_i \mid \mathcal{F}_{i-1}) \le v_i$ is available. Define the Catoni influence function:


$$\phi(u) = \begin{cases} \ln(1 + u + u^2/2) & u \ge 0 \\ -\ln(1 - u + u^2/2) & u \lt 0 \end{cases}$$


Because $(1 + u + u^2/2)(1 - u + u^2/2) = 1 + u^4/4 \ge 1$, the global bound $\exp(\phi(u)) \le 1 + u + u^2/2$ holds for all $u \in \mathbb{R}$. For any predictable $\lambda_i \ge 0$:


$$E_t^+(m) = \prod_{i=1}^{t} \frac{\exp\!\big(\phi(\lambda_i (D_i - m))\big)}{1 + \frac{\lambda_i^2}{2}\big(v_i + (\hat{\mu}_{i-1} - m)^2\big)}$$


Note: when $\mathbb{E}[(D_i - m)^2 \mid \mathcal{F}_{i-1}] \le v_{\text{tot}, i}$ is specified directly as a second-moment bound around $m$, substitute $v_{\text{tot}, i}$ in the denominator; under $H_0^+$ this yields an exact nonnegative supermartingale resilient to extreme outliers.

#### Family D: `QUANTILE_BETTING` (Tail Quantiles p50 / p95 / p99)

Used for systems latency, throughput, and worst-case error quantiles. Let $q_\tau^{\text{base}}$ be the target $\tau$-quantile of the baseline (e.g., $\tau = 0.99$ for p99 latency, oriented so lower latency is better). Convert each replicate latency $Y_i^{\text{cand}}$ to a binary indicator $Z_i = \mathbf{1}(Y_i^{\text{cand}} \le q_\tau^{\text{base}} - \delta_{\min})$. Under $H_0^+: q_\tau^{\text{cand}} \ge q_\tau^{\text{base}} - \delta_{\min}$, we have $\mathbb{P}(Z_i = 1) \le \tau$. Feed $Z_i$ directly into Family A (`BETTING_ONS`) with $\mu_0 = \tau$. When $q_\tau^{\text{base}}$ itself is estimated sequentially from paired baseline blocks, run a paired empirical-CDF Kolmogorov/Dvoretzky-Kiefer-Wolfowitz confidence band or a two-sample order-statistic e-process over interleaved pairs.

### 2.3 Running-Intersection Confidence Sequence Inversion

To maintain anytime-valid $(1 - \alpha)$ bounds $[L_t, U_t]$ for ROPE, futility, and variance-contraction checks:

1. For a given $\alpha$, invert $E_t^+(m)$ and $E_t^-(m)$ over the metric domain $[m_{\min}, m_{\max}]$ via bracketed bisection (tolerance $\epsilon_{\text{bisect}} = 10^{-5} \cdot \max(\delta_{\min}, 10^{-3})$):

$$L_t^{\text{raw}}(\alpha) = \inf\!\left\{ m : E_t^+(m) \lt \frac{2}{\alpha} \right\}, \qquad U_t^{\text{raw}}(\alpha) = \sup\!\left\{ m : E_t^-(m) \lt \frac{2}{\alpha} \right\}$$


2. Apply **Running Intersection** across time steps to guarantee monotonic shrinkage without sacrificing coverage:

$$\tilde{L}_t(\alpha) = \max\!\big(\tilde{L}_{t-1}(\alpha),\, L_t^{\text{raw}}(\alpha)\big), \qquad \tilde{U}_t(\alpha) = \min\!\big(\tilde{U}_{t-1}(\alpha),\, U_t^{\text{raw}}(\alpha)\big)$$



Because $\mathbb{P}(\exists t : \mu \notin [L_t^{\text{raw}}, U_t^{\text{raw}}]) \le \alpha$, the intersection $\bigcap_{s \le t} [L_s^{\text{raw}}, U_s^{\text{raw}}] = [\tilde{L}_t, \tilde{U}_t]$ retains exact coverage $\ge 1 - \alpha$ simultaneously for all $t \ge 1$.
3. For discrete e-processes (`BETTING_ONS`), enforce quasi-concavity over the grid by taking the outer convex hull of the acceptance set $\{m : E_t^+(m) \lt 2/\alpha\}$ prior to intersection.

---

## 3. Cross-Vertical Statistical Estimator Adapters

Each vertical registers a deterministic **Adapter Module** that transforms raw signed `ExecutionHarness` observations into valid sequential increments $D_1, \dots, D_t$ before invoking Section 2's e-processes.

### 3.1 `ML_AI_SYSTEMS` Adapter (Hierarchical Cluster-Paired Estimator)

**Hazard Addressed:** Treating 10 random seeds on 1 dataset as 10 independent draws severely underestimates cross-dataset variance and induces dataset-overfitting false positives.

* **Observation Unit:** Every contract defines benchmark clusters $c = 1, \dots, C$ (datasets, tasks, or OOD slices) and paired seed replicates $s = 1, \dots, S_c$.
* **Single-Dataset Contracts ($C = 1$):** Each paired seed $(Y_{1,s}^{\text{cand}}, Y_{1,s}^{\text{base}})$ produces $D_s = Y_{1,s}^{\text{cand}} - Y_{1,s}^{\text{base}}$; the contract must explicitly bind a **Held-Out OOD Split** verified only by the Independent Verifier, and `S3-SGHP` computes the harmonic/weighted **e-value product** $E_t^{\text{total}} = \min\!\big(E_t^{\text{ID}},\, E_t^{\text{OOD}}\big)$ (conjunction intersection-union test: candidate must clear ROPE on *both* in-distribution and OOD slices!).
* **Multi-Dataset Contracts ($C \gt 1$):** Aggregate intra-cluster seeds into cluster-level paired contrasts $\bar{D}_c = \frac{1}{S_c} \sum_{s=1}^{S_c} (Y_{c,s}^{\text{cand}} - Y_{c,s}^{\text{base}})$ and run the e-process strictly at the **cluster level** $c = 1, \dots, C$ (or use weighted cluster e-values when cluster importance weights $w_c$ are pre-specified).
* **Pre-Statistical Hard Invariants:** Zero SHA-256 overlap between training and test sample indices; deterministic seed manifest verification; zero NaN/Inf loss telemetry.

### 3.2 `PHYSICS_MATERIALS_CHEM` Adapter (Sequential Multi-Fidelity Control Variates)

**Hazard Addressed:** High-fidelity DFT, CCSD(T), or long-horizon MD runs are 100x–10,000x slower than neural surrogates or coarse-grid solvers, yet surrogate bias invalidates direct surrogate-based `PASS` commits.

* **Estimator Construction:** At step $j$, evaluate a configuration $\omega_j$ on both the high-fidelity oracle $H$ and cheap surrogate $S$, yielding paired diffs $\Delta_{H,j} = H^{\text{cand}}(\omega_j) - H^{\text{base}}(\omega_j)$ and $\Delta_{S,j} = S^{\text{cand}}(\omega_j) - S^{\text{base}}(\omega_j)$. Independently evaluate $S$ on a large fresh batch of $N_j$ configurations ($N_j \gg 1$) to obtain $\bar{\Delta}_{S, N_j}^{\text{indep}}$. Form the **Sequential Multi-Fidelity Control Variate**:

$$D_j = \Delta_{H,j} - \hat{\beta}_{j-1}\!\left(\Delta_{S,j} - \bar{\Delta}_{S, N_j}^{\text{indep}}\right)$$



where $\hat{\beta}_{j-1} = \frac{\widehat{\text{Cov}}_{j-1}(\Delta_H, \Delta_S)}{\widehat{\text{Var}}_{j-1}(\Delta_S) + \epsilon_{\text{reg}}}$ is strictly $\mathcal{F}_{j-1}$-measurable.
* **Exact Unbiasedness Under Arbitrary Surrogate Bias:** Because $\hat{\beta}_{j-1} \in \mathcal{F}_{j-1}$ and $\mathbb{E}[\Delta_{S,j} - \bar{\Delta}_{S, N_j}^{\text{indep}} \mid \mathcal{F}_{j-1}] = 0$ even when surrogate $S$ is systematically biased or adversarially misspecified, $\mathbb{E}[D_j \mid \mathcal{F}_{j-1}] = \mathbb{E}[\Delta_{H,j}]$ holds **identically**. When correlation $\rho_{HS} = 0.95$, variance drops by a factor of $(1 - \rho_{HS}^2)^{-1} \approx 10.2\times$, cutting required DFT/MD runs by an order of magnitude with zero Type-I inflation.
* **Pre-Statistical Hard Invariants:** Energy/momentum/mass conservation within solver tolerance; crystallographic symmetry group preservation; convex-hull thermodynamic stability bound.

### 3.3 `COMP_BIO_WETLAB` Adapter (Plate-Blocked Mixed-Effects e-Process)

**Hazard Addressed:** Batch effects, reagent lot drift, and plate-to-plate variance dominate wet-lab and high-throughput screening measurements.

* **Plate Quality Gate (Mandatory Pre-Filter):** Every physical or simulated assay plate $p$ must include positive controls ($\mu_{\text{pos}, p}, \sigma_{\text{pos}, p}$) and negative controls ($\mu_{\text{neg}, p}, \sigma_{\text{neg}, p}$). Reject plate $p$ prior to inference if the screening **Z'-factor** fails:

$$Z'_p = 1 - \frac{3(\sigma_{\text{pos}, p} + \sigma_{\text{neg}, p})}{|\mu_{\text{pos}, p} - \mu_{\text{neg}, p}|} \lt 0.50$$


* **Blocked Contrast Aggregation:** Within each valid plate $p$, normalize raw assay readings to percentage effect and compute the paired within-plate mean contrast $D_p = \bar{Y}_{p}^{\text{cand}} - \bar{Y}_{p}^{\text{base}}$. Additive plate random effects $b_p$ cancel identically; treat each independent plate (or biological replicate batch) $p = 1, \dots, P$ as one sequential unit in `SELF_NORMALIZED_SYMMETRIC` or `CATONI_HEAVY_TAIL`, with $\delta_{\min}$ set to the domain Minimum Clinically Important Difference (MCID).
* **Safety Invariant:** Dual-use biosafety classifier score and cytotoxicity/synthesizability gate must return `PASS` before any e-value is issued.

### 3.4 `ALGORITHMS_DISTRIBUTED_SYS` Adapter (Interleaved Micro-Benchmark & Multi-Quantile Gate)

**Hazard Addressed:** CPU thermal throttling, NUMA drift, and OS background noise create non-stationary autocorrelation across sequential runs.

* **Interleaved Paired Epoch Execution:** The Execution Harness alternates `[Base, Cand]` and `[Cand, Base]` in randomized AB/BA micro-epochs; each epoch yields paired throughput ratios and quantile observations.
* **Multi-Quantile Conjunction Gate:** For contracts guarding tail latency (e.g., p50, p95, p99), run parallel `QUANTILE_BETTING` e-processes $E_t^{(q)}$ for each quantile $q \in \mathcal{Q}$ with pre-registered target margins $\delta_{\min}^{(q)}$. Combine via **minimum conjunction** $E_t^{\text{sys}} = \min_{q \in \mathcal{Q}} E_t^{(q)}$ for `PASS` (all tracked quantiles must meet or beat their bounds—preventing p50 gains achieved by destroying p99 tail latency).
* **Pre-Statistical Hard Invariants:** Property-based fuzzing against reference specification (minimum $10^5$ fuzz inputs, zero counterexamples); ThreadSanitizer/AddressSanitizer clean exit.

### 3.5 `FORMAL_MATH_PROOFS` Adapter (Deterministic Proof-Kernel Gate)

* **Exact Binary Evaluation:** Kernel exit code `0` with verified `.olean` / `.vo` proof artifact hash $\implies E_t = +\infty$, $\tilde{L}_t = \tilde{U}_t = 1.0$, verdict `PASS` (subject to Pareto proof-checking time/size bounds). Kernel failure $\implies E_t = 0$, verdict `FAIL` (or `INCONCLUSIVE` if timeout/incomplete proof within Refinement TTL).
* **Zero FDR Wealth Expenditure:** Formal proof verifications carry zero statistical Type-I error and bypass the e-LOND $\alpha_k$ debit ledger completely.
* **Hard Invariants:** AST audit forbidding `sorry`, `admit`, `axiom` additions outside whitelisted standard foundations (e.g., `propext`, `Classical.choice`, `Quot.sound`), and pinned kernel digest check.

---

## 4. Partitioned Online Multiple-Testing Controller (Starvation-Proof e-LOND)

### 4.1 Vertical-Partitioned Global FDR Theorem

Let the swarm operate across $V$ empirical research verticals (excluding `FORMAL_MATH_PROOFS`, which consumes zero FDR budget). Assign static or governance-adjusted vertical weights $w_1, \dots, w_V \gt 0$ satisfying $\sum_{v=1}^V w_v = 1$ (default uniform $w_v = 1/V$, or boosted for higher-priority verticals).

Within each vertical $v$, maintain an independent monotonically indexed verification stream $k = 1, 2, \dots$ representing Verifier-stage `EvaluationContract` tests. Define a **slow-decaying heavy-tailed spending sequence** $\gamma_k \gt 0$ with $\sum_{k=1}^{\infty} \gamma_k \le 1$:


$$\gamma_k = \frac{1}{Z_\gamma \cdot (k + k_0) \cdot \big(\ln(k + k_0 + 1)\big)^2}, \qquad k_0 = 50, \quad Z_\gamma = \sum_{j=1}^{\infty} \frac{1}{(j + k_0)(\ln(j + k_0 + 1))^2} \approx 0.2512$$


**Engineering Rationale for Slow Decay:** Standard $\gamma_k = \frac{6}{\pi^2 k^2}$ decays too aggressively for a persistent swarm—at $k = 5{,}000$, $\gamma_k \approx 2.4 \times 10^{-8}$, demanding astronomically large e-values even on true discoveries. With the log-squared schedule above ($k_0 = 50$), $\gamma_1 \approx 5.1 \times 10^{-3}$ and at $k = 5{,}000$, $\gamma_{5000} \approx 1.08 \times 10^{-5}$—nearly **450x more statistical power** deep into autonomous operation while still converging strictly to $1$.

For the $k$-th Finisher verification in vertical $v$, let $R_{v, k-1}$ denote the cumulative number of prior `VERIFIED_CLAIM` discoveries in vertical $v$. Compute the per-test significance threshold:


$$\alpha_{v, k} = w_v \cdot \alpha_{\text{global}} \cdot \gamma_k \cdot \big(R_{v, k-1} + 1\big)$$


Reject $H_{0, v, k}$ (clearing the FDR gate) iff $E_{v, k}^{\text{verif}}(\delta_{\min}) \ge \frac{1}{\alpha_{v, k}}$.

**Exact Global FDR Proof Under Arbitrary Dependence:** Let $\mathcal{H}_{0,v}$ be the set of true null hypotheses tested in vertical $v$, $V_v = \sum_{k \in \mathcal{H}_{0,v}} \mathbf{1}(E_{v,k} \ge 1/\alpha_{v,k})$, and $R_v = \sum_k \mathbf{1}(E_{v,k} \ge 1/\alpha_{v,k})$. Because every rejection at step $k$ implies $R_v \ge R_{v, k-1} + 1$:


$$\text{FDR}_{\text{global}} = \mathbb{E}\!\left[\frac{\sum_{v=1}^V V_v}{\max\!\left(1,\, \sum_{v=1}^V R_v\right)}\right] \le \sum_{v=1}^V \mathbb{E}\!\left[\frac{V_v}{\max(1, R_v)}\right] \le \sum_{v=1}^V \sum_{k \in \mathcal{H}_{0,v}} \mathbb{E}\!\left[\frac{\mathbf{1}(E_{v,k} \ge 1/\alpha_{v,k})}{R_{v,k-1} + 1}\right]$$


Applying Markov's inequality $\mathbf{1}(E \ge 1/\alpha) \le \alpha E$ and substituting $\frac{\alpha_{v,k}}{R_{v,k-1}+1} = w_v \alpha_{\text{global}} \gamma_k$ (which is deterministic and independent of $R_{v,k-1}$!):


$$\text{FDR}_{\text{global}} \le \sum_{v=1}^V w_v \alpha_{\text{global}} \sum_{k \in \mathcal{H}_{0,v}} \gamma_k \, \mathbb{E}[E_{v,k}] \le \alpha_{\text{global}} \sum_{v=1}^V w_v \sum_{k=1}^\infty \gamma_k \le \alpha_{\text{global}}$$


This proof requires **zero independence assumptions** between hypotheses, orchestrators, baselines, or verticals, and guarantees zero cross-vertical starvation.

### 4.2 Handling Long-Horizon Decay, Rebases & Retractions

1. **Steady-State Discovery Sustainability:** Notice that if a vertical maintains an empirical discovery rate $\pi_v \gt 0$, then $R_{v,k-1} \approx \pi_v k$. Thus $\alpha_{v,k} \propto \frac{\pi_v k}{(k + k_0)\ln^2(k+k_0)} \approx \frac{\pi_v}{\ln^2 k}$, decaying only *poly-logarithmically* over millions of tests—the swarm never hits a statistical wall as long as Scouts keep precision healthy.
2. **Rebase Double-Debit Prevention:** When a candidate enters `REBASING` against a newly superseding SOTA $c_{\text{new}}$, the original `dag_epoch_read` verification is aborted *before* debiting index $k$; only the final head-to-head comparison against $c_{\text{new}}$ consumes a vertical e-LOND sequence number $k$.
3. **Post-Hoc Retraction Penalty:** If an external audit marks a prior `VERIFIED_CLAIM` as `RETRACTED`, `S3-SGHP` decrements $R_{v, k-1}$ immediately and freezes the vertical's discovery multiplier until the next valid commit, preventing false positives from inflating future $\alpha_{v,k}$ budgets.
4. **Subset Scout Exemption:** Scout-stage `PROMOTE` decisions never commit to the canonical DAG and therefore do not consume e-LOND sequence numbers $k$.

---

## 5. Adaptive Holdout Protection & Oracle Lifecycle Engine

### 5.1 Pre-Execution Oracle Independence Gate

Before `S3-SGHP` authorizes any execution against `sealed_oracle_shard_id`, it executes a recursive lineage verification query against Layer 1 PostgreSQL:


$$\mathcal{A}^*(h_{\text{cand}}) = \text{TransitiveClosure}(\texttt{artifacts.parent\_artifact\_hashes}, h_{\text{cand}})$$

$$\text{PASS\_INDEPENDENCE} \iff \Big(\mathcal{A}^*(h_{\text{cand}}) \cap \mathcal{O}(c) = \emptyset\Big) \;\land\; \Big(\text{DatasetFingerprints}(h_{\text{cand}}) \cap \text{ShardFingerprints}(s) = \emptyset\Big)$$


Violation immediately rejects the run with `SECURITY_VIOLATION: ORACLE_LINEAGE_CONTAMINATION` and alerts the Meta-Controller to quarantine the originating charter.

### 5.2 Dual-Budget Thresholdout + Rényi DP Holdout Vault

Each sealed oracle shard $s$ (containing $n_s$ held-out test instances/scenarios) operates inside `s3-holdout-vault`, which tracks two immutable monotonic counters:

* $m_s$: Total adaptive queries (`total_queries_used`, ceiling $M_{\max, s}$).
* $b_s$: Overfitting-trigger count (`dp_triggers_used`, ceiling $B_{\max, s}$), incremented *only* when the Finisher's public validation estimate diverges significantly from the sealed holdout estimate.

**Operating Regimes for Shard $s$:**

1. **Regime 1 — Exact Low-Leakage Window ($m_s \le M_{\text{exact}, s}$):** For early queries where $M_{\text{exact}, s} = \lfloor 0.15 \cdot n_s \cdot \tau_{\text{gen}}^2 \rfloor$ (bounded below by $25$ and capped at $150$), the raw generalization leak from 1-bit binary verdicts is bounded by $\sqrt{\frac{m_s \ln 2}{2 n_s}} \ll \tau_{\text{gen}}$. The vault evaluates the exact sealed e-value $E^{\text{hold}}$ and returns only the encrypted verdict attestation.
2. **Regime 2 — Calibrated Thresholdout Window ($M_{\text{exact}, s} \lt m_s \le M_{\max, s}$ and $b_s \lt B_{\max, s}$):**
Let $\hat{\Delta}_{\text{val}}$ be the Finisher's reproduced public-validation mean difference and $\hat{\Delta}_{\text{hold}}$ be the sealed holdout mean difference (both clipped to bounded sensitivity range $[a, b]$ with width $W = b - a$, giving per-instance sensitivity $\Delta_1 = W / n_s$).
* **Vault Threshold Parameters:** Set tolerance $T = 4 \sigma_{\text{DP}}$ with base noise scale $\sigma_{\text{DP}} = \frac{\tau_{\text{gen}}}{8}$. Sample fresh Laplace/Gaussian threshold jitter $\gamma_s \sim \text{Lap}(2 \sigma_{\text{DP}})$ initialized once per trigger reset, and per-query jitter $\eta_q \sim \text{Lap}(4 \sigma_{\text{DP}})$.
* **Branch 1 (Consistent — Zero DP Budget Spent):**
If $|\hat{\Delta}_{\text{val}} - \hat{\Delta}_{\text{hold}}| \le T + \gamma_s + \eta_q$:
The candidate did *not* overfit validation relative to holdout. Release $\tilde{\Delta}_{\text{vault}} = \hat{\Delta}_{\text{val}}$ (and verify using the validation-consistent conservative e-process capped by $\tilde{\Delta}_{\text{vault}}$). Increment $m_s \leftarrow m_s + 1$; **do not increment $b_s$**.
* **Branch 2 (Divergent — Overfitting Detected, Debits DP Budget):**
If $|\hat{\Delta}_{\text{val}} - \hat{\Delta}_{\text{hold}}| \gt T + \gamma_s + \eta_q$:
Release $\tilde{\Delta}_{\text{vault}} = \hat{\Delta}_{\text{hold}} + \xi_q$ where $\xi_q \sim \text{Lap}(\sigma_{\text{DP}})$, re-sample $\gamma_s \sim \text{Lap}(2\sigma_{\text{DP}})$, increment $b_s \leftarrow b_s + 1$, and compute a conservative **noise-adjusted e-value** subtracting the tail margin $\Delta_{\text{dp\_margin}} = \sigma_{\text{DP}} \ln(2 / \delta_{\text{noise}})$ before applying the e-LOND threshold.


3. **Max-Information & Budget Limit Derivation:** By the Sparse Vector Technique + Adaptive Data Analysis max-information theorem (Dwork et al. / Rogers et al.), answering up to $M_{\max, s}$ queries with at most $B_{\max, s}$ above-threshold triggers maintains $(\varepsilon_s, \delta_s)$-differential privacy with:

$$\varepsilon_s = \frac{\Delta_1 \cdot \sqrt{32 B_{\max, s} \ln(2/\delta_s)}}{\sigma_{\text{DP}}}$$



Enforcing $\varepsilon_s \le \tau_{\text{gen}} / 2$ yields the hard trigger budget:

$$B_{\max, s} = \left\lfloor \frac{n_s^2 \, \tau_{\text{gen}}^4}{8192 \, W^2 \, \ln(2 / \delta_s)} \right\rfloor, \qquad M_{\max, s} = \min\!\left( 10 \cdot B_{\max, s},\; \left\lfloor \frac{n_s^2 \, \tau_{\text{gen}}^4}{64 \, W^2} \right\rfloor \right)$$



*(For contracts with small $n_s$, e.g., expensive wet-lab plates or tiny DFT suites where $n_s \lt 200$, `s3-holdout-vault` bypasses Thresholdout and enforces a strict low-query physical rotation cap $M_{\max, s} = \max(5, \lfloor n_s / 5 \rfloor)$.)*
4. **Zero-Feedback Confinement Law:** `s3-holdout-vault` never exposes $\hat{\Delta}_{\text{hold}}$, $\tilde{\Delta}_{\text{vault}}$, per-sample residuals, or whether Branch 1 or Branch 2 fired to ScientistTwo pods. The Finisher receives strictly a signed enum (`VERIFIED_CLAIM` | `FALSIFIED_PATH` | `REBASE_REQUIRED`), confining channel leakage to less than 1.58 bits per Verifier invocation.

### 5.3 Automated Shard Lifecycle State Machine

* `ACTIVE_EXACT` $\xrightarrow{m_s \gt M_{\text{exact},s}}$ `ACTIVE_THRESHOLDOUT`
* `ACTIVE_THRESHOLDOUT` $\xrightarrow{b_s \ge 0.8 B_{\max,s} \text{ or } m_s \ge 0.8 M_{\max,s}}$ `ROTATING_PROVISIONING` (asynchronously triggers vertical shard generator: fresh temporal data cut for ML, fresh random geometries/boundary conditions for physics, fresh fuzzer/workload seeds for systems, or blinded reagent allocation for bio).
* `ROTATING_PROVISIONING` $\xrightarrow{b_s = B_{\max,s} \text{ or } m_s = M_{\max,s}}$ `EXHAUSTED_RETIRED` (hard rejects new Verifier runs until new shard $s'$ passes baseline calibration and mounts as `ACTIVE_EXACT`).

---

## 6. Multi-Objective Decision Engine (Attribution, Pareto & Termination)

### 6.1 Complete Verdict Decision Matrix

| Stage | Target Verdict | Necessary & Sufficient Predicate |
| --- | --- | --- |
| **Scout (Subset)** | `PROMOTE` | All hard invariants pass **AND** $\tilde{U}_t^{\text{sub}}(0.10) \gt \delta_{\min}$ **AND** $\hat{\Delta}_{\text{sub}} \ge \rho_{\text{promo}} \delta_{\min}$ ($\rho_{\text{promo}} = 0.50$) **AND** resource forecast satisfies contract ceiling. |
| **Scout / Finisher** | `FAIL` (`FALSIFIED_PATH`) | Any hard invariant fails **OR** $\tilde{U}_t(\alpha_{\text{fut}}) \lt \delta_{\min}$ ($\alpha_{\text{fut}} = 0.05$, futility proven) **OR** ablation attribution fails $\Delta_{\text{abl}} \lt 0.25 \hat{\Delta}_{\text{full}}$ **OR** strict Pareto infeasibility on hard resource ceilings. |
| **Verifier (Sealed)** | `PASS` (`VERIFIED_CLAIM`) | **All six conjunctive gates hold:** (1) Oracle Independence passes; (2) $E_t^{\text{verif}}(\delta_{\min}) \ge 1 / \alpha_{v,k}$ (e-LOND); (3) $\tilde{L}_t^{\text{verif}}(\alpha_{v,k}) \gt \delta_{\min}$ (ROPE); (4) Causal Ablation Attribution & Parsimony Gate passes; (5) Pareto Dominance Gate passes; (6) Clean-room reproduction matches Finisher within $ |
| **Scout / Finisher** | `INCONCLUSIVE` (`OPEN_CONJECTURE`) | Neither `PASS`/`PROMOTE` nor `FAIL` holds ($\tilde{L}_t \le \delta_{\min} \le \tilde{U}_t$) **AND** all three Termination Triggers (Section 6.4) remain false. |
| **Staging Partition** | `UNDERDETERMINED_STALLED` | Status is `INCONCLUSIVE` **AND** any of the three Termination Triggers fires. |

### 6.2 Causal Ablation Attribution & Anti-Bloat Pruning Gate

Let a candidate intervention decompose into declared mechanism components $M = \{m_1, \dots, m_p\}$ plus incidental scaffolding/engineering changes $S_0$ (e.g., library updates, minor training loop edits). Let $C_{\text{base}}$ be the baseline, $C_{S_0}$ be baseline + scaffolding only (all $m_j$ disabled), $C_{\text{full}}$ be the full candidate, and $C_{-j}$ be the candidate with component $m_j$ ablated.

1. **Confounder Rejection (Total Attribution):** Compute paired difference $\Delta_{\text{mech}} = Y(C_{\text{full}}) - Y(C_{S_0})$ via the Execution Harness. Require:

$$\hat{\Delta}_{\text{mech}} \ge \gamma_{\text{attr}} \cdot \hat{\Delta}_{\text{full}} \quad (\gamma_{\text{attr}} = 0.60) \qquad \text{AND} \qquad \tilde{L}^{\text{mech}}(0.05) \gt 0$$



If $\hat{\Delta}_{\text{mech}} \lt 0.25 \hat{\Delta}_{\text{full}}$, classify immediately as `FAIL` with taxonomy `ABLATION_CONFOUNDED_ENGINEERING` (the gain came from scaffolding/hyperparameters, not the scientific mechanism).
2. **Component Parsimony (Automated Pruning):** For every component $m_j \in M$, compute leave-one-out marginal contribution $\Delta_j = Y(C_{\text{full}}) - Y(C_{-j})$.
* If $\tilde{U}^{(j)}(0.10) \lt \gamma_{\text{prune}} \cdot \hat{\Delta}_{\text{full}}$ ($\gamma_{\text{prune}} = 0.05$), mark $m_j$ as **non-contributory dead weight** and instruct the Finisher to prune $m_j$ automatically and re-verify $C_{\text{full} \setminus \{m_j\}}$ before Verifier submission.
* For multi-component synergies where individual leave-one-out effects are masked by redundancy, allow grouped ablation testing over declared synergistic subsets of size at most 2, capped at $p_{\max} = 4$ active components per charter.



### 6.3 Multi-Objective Pareto Dominance Gate

Every contract defines secondary resource/risk metrics $\mathbf{c} = (c_1, \dots, c_d)$ oriented so lower is better (e.g., FLOPs, p99 latency, peak VRAM, dollar cost per query, synthesis steps).

* **Hard Ceiling Check:** For deterministic resources (parameter count, synthesis steps), require $c_r^{\text{cand}} \le c_r^{\max}$. For stochastic resources (wall-clock latency, energy), require the anytime-valid upper CS bound $\tilde{U}_{c_r}(0.05) \le c_r^{\max}$.
* **Pareto Frontier Check (`SUPERSEDES` vs. Sibling `VERIFIED_CLAIM`):** Let $\mathcal{P}(c)$ be the current Pareto frontier of `VERIFIED_CLAIM` nodes under contract $c$ in the space $(-\text{primary\_metric}, c_1, \dots, c_d)$.
* Candidate **strictly dominates** baseline $b$ (triggering a `SUPERSEDES` edge) iff $\tilde{L}_{\text{primary}} \gt \delta_{\min}$ AND for every resource $r$, $\tilde{U}_{c_r}^{\text{cand}} \le \tilde{L}_{c_r}^{b} \cdot (1 + \epsilon_{\text{tol}, r})$ (default $\epsilon_{\text{tol}, r} = 0.02$).
* Candidate **expands the Pareto frontier** (committed as a sibling `VERIFIED_CLAIM` without superseding $b$) iff it is undominated by every $p \in \mathcal{P}(c)$ AND increases the normalized frontier **Hypervolume Indicator** by at least $\Delta_{\text{HV}} \ge \delta_{\text{HV}, \min}$ (default $1.0\%$).



### 6.4 `INCONCLUSIVE` Termination Engine (TTL + Normalized Contraction + EVOI)

While a run remains `INCONCLUSIVE` in staging, ScientistTwo may request refinement round $r + 1$ (adding replicates or reducing variance via engineering). `S3-SGHP` halts refinement and emits `UNDERDETERMINED_STALLED` if **any** of three predicates holds:

1. **Hard Budget / Round TTL:** $r \ge R_{\max}$ (defaults: $R_{\max}^{\text{sub}} = 3$, $R_{\max}^{\text{full}} = 2$) **OR** cumulative charter spend $C_{\text{cum}} + C_{\text{next}} \gt B_{\max}$.
2. **Efficiency-Normalized Variance Contraction Stall:** Let $w_r = (\tilde{U}_r - \tilde{L}_r) / 2$ be the confidence sequence half-width after $n_r$ cumulative replicates. Naively requiring $w_r / w_{r-1} \lt 0.85$ penalizes small incremental batches unfairly; instead compute the **Statistical Contraction Efficiency Ratio** against the theoretical $1/\sqrt{n}$ law:

$$\eta_r = \frac{1 - (w_r / w_{r-1})}{1 - \sqrt{n_{r-1} / n_r}}$$



Terminate if $\eta_r \lt 0.35$ for $K_{\text{stall}} = 2$ consecutive rounds (indicating irreducible systematic variance, simulator non-stationarity, or heavy-tail variance explosion) **OR** if projected replicates required to shrink $w_r$ to $\frac{1}{2}|\hat{\Delta}_r - \delta_{\min}|$ exceeds $3 \times$ remaining budget.
3. **Expected Value of Information (EVOI) Cutoff:** Fit a conjugate Normal predictive posterior over the true effect $\theta \sim \mathcal{N}(\mu_{\text{post}}, \sigma_{\text{post}}^2)$ from the current trace (`Normal-Normal` update on $\hat{\Delta}_r$ with empirical variance $\hat{\sigma}_r^2 / n_r$ and weakly informative prior $\mathcal{N}(0, \sigma_0^2)$). Compute the probability that adding $\Delta n$ replicates at cost $C_{\text{next}}$ will clear the target threshold $\theta_{\text{req}} = \delta_{\min} + z_{\text{eff}} \frac{\hat{\sigma}_r}{\sqrt{n_r + \Delta n}}$:

$$p_{\text{pass}, r} = 1 - \Phi_{\mathcal{N}}\!\left( \frac{\theta_{\text{req}} - \mu_{\text{post}}}{\sqrt{\sigma_{\text{post}}^2 + \frac{\hat{\sigma}_r^2}{n_r + \Delta n}}} \right)$$


$$\text{EVOI}_{r+1} = \Phi(v, t) \cdot p_{\text{pass}, r} \cdot \mathbb{E}\!\left[\frac{\theta - \delta_{\min}}{\delta_{\min}} \,\middle|\, \theta \gt \theta_{\text{req}}\right]$$



where $\Phi(v, t)$ is the topic's current Priority Potential from Subsystem 2. Terminate immediately if $\text{EVOI}_{r+1} / C_{\text{next}} \lt \tau_{\text{EVOI}}$.

---

## 7. System Architecture, Persistence Schemas & Wire Contracts

### 7.1 Microservice & Trust Enclave Topology

* **`s3-gate-evaluator` (Stateless Rust/Python Pool):** Executes pure numerical e-process computation, CS bisection, vertical adapters, ablation checks, Pareto hypervolume math, and EVOI scoring. Horizontally scalable; deterministic IEEE-754 floating-point reproducibility (fixed rounding mode, sorted replicate ingestion).
* **`s3-fdr-coordinator` (Serializable Ledger Service):** Owns the vertical e-LOND counters $(k_v, R_v)$ backed by PostgreSQL `SERIALIZABLE` transactions (or Raft consensus). Guarantees monotonic sequence assignment with zero race conditions across parallel Verifier nodes.
* **`s3-holdout-vault` (Hardware-Isolated Enclave):** Runs in a separate VPC/KMS enclave with exclusive IAM permissions to decrypt `sealed_oracle_shard_id` buckets and hold the Ed25519 signing key. Accessible strictly via mTLS from the Zero-Context Independent Verifier.

### 7.2 PostgreSQL Persistence Schema (`s3_sghp`)

```sql
CREATE SCHEMA s3_sghp;

CREATE TYPE eprocess_family AS ENUM (
    'BETTING_ONS', 'SELF_NORMALIZED_SYMMETRIC', 'CATONI_HEAVY_TAIL',
    'QUANTILE_BETTING', 'DETERMINISTIC_KERNEL'
);

CREATE TYPE shard_state AS ENUM (
    'ACTIVE_EXACT', 'ACTIVE_THRESHOLDOUT', 'ROTATING_PROVISIONING', 'EXHAUSTED_RETIRED'
);

-- Vertical-partitioned e-LOND online FDR ledger (1 row per active vertical)
CREATE TABLE s3_sghp.fdr_vertical_ledgers (
    vertical                TEXT PRIMARY KEY,
    alpha_global            DOUBLE PRECISION NOT NULL DEFAULT 0.01,
    vertical_weight_w       DOUBLE PRECISION NOT NULL CHECK (vertical_weight_w > 0 AND vertical_weight_w <= 1.0),
    gamma_k0                INTEGER NOT NULL DEFAULT 50,
    gamma_norm_const        DOUBLE PRECISION NOT NULL DEFAULT 0.2512,
    next_test_index_k       BIGINT NOT NULL DEFAULT 1,
    verified_discoveries_r  BIGINT NOT NULL DEFAULT 0,
    retracted_count         BIGINT NOT NULL DEFAULT 0,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Sealed holdout shard privacy & adaptive query budgets
CREATE TABLE s3_sghp.holdout_shard_budgets (
    shard_id                UUID PRIMARY KEY,
    contract_id             UUID NOT NULL,
    shard_state             shard_state NOT NULL DEFAULT 'ACTIVE_EXACT',
    sample_size_n           INTEGER NOT NULL CHECK (sample_size_n > 0),
    metric_width_w          DOUBLE PRECISION NOT NULL,
    tolerance_tau_gen       DOUBLE PRECISION NOT NULL DEFAULT 0.02,
    dp_sigma                DOUBLE PRECISION NOT NULL,
    dp_delta                DOUBLE PRECISION NOT NULL DEFAULT 1e-6,
    exact_query_limit       INTEGER NOT NULL,
    max_total_queries_m     INTEGER NOT NULL,
    max_dp_triggers_b       INTEGER NOT NULL,
    queries_used_m          INTEGER NOT NULL DEFAULT 0,
    dp_triggers_used_b      INTEGER NOT NULL DEFAULT 0,
    -- Encrypted current Thresholdout noisy offset (decrypted only inside s3-holdout-vault KMS)
    encrypted_gamma_offset  BYTEA NOT NULL,
    shard_fingerprint_hash  BYTEA NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    retired_at              TIMESTAMPTZ
);

-- Resumable anytime-valid e-process state across ScientistTwo refinement rounds
CREATE TABLE s3_sghp.eprocess_checkpoints (
    charter_id              UUID NOT NULL,
    stage                   TEXT NOT NULL CHECK (stage IN ('SUBSET', 'FULL_SET', 'ABLATION', 'VERIFIER')),
    component_key           TEXT NOT NULL DEFAULT 'PRIMARY', -- 'PRIMARY', 'OOD', 'ABLATION_m1', 'QUANTILE_p99'
    family                  eprocess_family NOT NULL,
    replicates_processed    INTEGER NOT NULL DEFAULT 0,
    log_e_efficacy          DOUBLE PRECISION NOT NULL DEFAULT 0.0, -- Stored in log-space to prevent overflow
    log_e_futility          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    running_cs_lower        DOUBLE PRECISION NOT NULL DEFAULT -1e300,
    running_cs_upper        DOUBLE PRECISION NOT NULL DEFAULT 1e300,
    prev_half_width         DOUBLE PRECISION,
    consecutive_stalls      INTEGER NOT NULL DEFAULT 0,
    -- Family-specific predictable state: {lambda_next, ons_A, sum_d, sum_d2, mf_beta_hat}
    predictable_state_json  JSONB NOT NULL,
    last_harness_sig        BYTEA NOT NULL,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (charter_id, stage, component_key)
);

-- Immutable cryptographic audit trail for every gating verdict & e-LOND debit
CREATE TABLE s3_sghp.gate_verdict_audit_log (
    verdict_id              UUID PRIMARY KEY,
    charter_id              UUID NOT NULL,
    contract_id             UUID NOT NULL,
    shard_id                UUID REFERENCES s3_sghp.holdout_shard_budgets(shard_id),
    vertical                TEXT NOT NULL,
    stage                   TEXT NOT NULL,
    elond_test_index_k      BIGINT,            -- Populated ONLY on Verifier-stage checks
    elond_alpha_k           DOUBLE PRECISION,
    observed_e_value        DOUBLE PRECISION NOT NULL,
    cs_lower                DOUBLE PRECISION NOT NULL,
    cs_upper                DOUBLE PRECISION NOT NULL,
    ablation_attr_ratio     DOUBLE PRECISION,
    pareto_status           TEXT NOT NULL,
    verdict                 TEXT NOT NULL,
    verdict_reasons         TEXT[] NOT NULL,
    evoi_ratio              DOUBLE PRECISION,
    attestation_ed25519     BYTEA NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

```

### 7.3 gRPC Wire Contracts (`s3_sghp.proto`)

```protobuf
syntax = "proto3";
package swarm.s3.v1;

service StatisticalGatingService {
  // Called incrementally by Scout/Finisher orchestrators after signed Harness runs
  rpc EvaluateIncrementalGate(IncrementalGateRequest) returns (GateDecisionResponse);
  // Called strictly by Zero-Context Independent Verifier via mTLS enclave channel
  rpc CertifyVerifierVerdict(VerifierCertificationRequest) returns (SignedVerdictAttestation);
  // Called by Governance / Audit pipeline on retroactive retraction
  rpc RecordClaimRetraction(RetractionRequest) returns (LedgerStatusResponse);
}

message SignedMetricSeries {
  string run_id = 1;
  string charter_id = 2;
  string contract_id = 3;
  string stage = 4;                        // SUBSET | FULL_SET | ABLATION | VERIFIER_SEALED
  repeated double paired_deltas = 5;       // Or raw pairs for vertical adapters
  repeated double surrogate_deltas = 6;    // Populated for PHYSICS_MATERIALS_CHEM
  double surrogate_indep_mean = 7;
  repeated double plate_z_primes = 8;      // Populated for COMP_BIO_WETLAB
  map<string, double> resource_metrics = 9;
  bool all_invariants_passed = 10;
  repeated string failed_invariants = 11;
  bytes harness_ed25519_sig = 12;          // Verified before ingestion
}

message IncrementalGateRequest {
  string charter_id = 1;
  string contract_id = 2;
  string vertical = 3;
  string stage = 4;                        // SUBSET | FULL_SET
  uint32 refinement_round = 5;
  double cumulative_spend_credits = 6;
  double estimated_next_round_cost = 7;
  double max_charter_budget = 8;
  double topic_priority_phi = 9;
  SignedMetricSeries primary_series = 10;
  SignedMetricSeries ood_series = 11;
  repeated AblationSeries ablations = 12;
}

message AblationSeries {
  string component_id = 1;                 // "SCAFFOLD_ONLY" or specific component m_j
  SignedMetricSeries series = 2;
}

message GateDecisionResponse {
  string verdict = 1;                      // PROMOTE | FAIL | INCONCLUSIVE | UNDERDETERMINED_STALLED
  double log_e_efficacy = 2;
  double log_e_futility = 3;
  double cs_lower = 4;
  double cs_upper = 5;
  double contraction_efficiency_eta = 6;
  double evoi_per_credit = 7;
  repeated string components_to_prune = 8; // Non-contributory dead-weight components
  repeated string diagnostic_codes = 9;    // Machine-readable failure/stall taxonomy
  bytes s3_signature = 10;
}

message VerifierCertificationRequest {
  string charter_id = 1;
  string contract_id = 2;
  string vertical = 3;
  bytes candidate_artifact_hash = 4;
  double finisher_reported_mean = 5;
  double finisher_reported_se = 6;
  SignedMetricSeries sealed_primary_series = 7;
  SignedMetricSeries sealed_ood_series = 8;
  repeated AblationSeries sealed_ablations = 9;
}

message SignedVerdictAttestation {
  string verdict_id = 1;
  string verdict = 2;                      // VERIFIED_CLAIM | FALSIFIED_PATH | ORACLE_EXHAUSTED
  uint64 elond_test_index_k = 3;
  double elond_alpha_k = 4;
  bool pareto_supersedes_baseline = 5;
  double reproduction_divergence = 6;
  // NOTE: Raw sealed holdout metrics are intentionally OMITTED from responses routed to Finisher pods
  bytes s3_enclave_ed25519_sig = 7;
}

```

### 7.4 End-to-End Cryptographic Chain of Custody

Every `VERIFIED_CLAIM` commit in Layer 1 requires an unbroken three-signature chain checked atomically by the DAG Commit Coordinator:

1. **Harness Signature ($\sigma_{\text{harness}}$):** Certifies that `paired_deltas`, `resource_metrics`, and `all_invariants_passed` originated from an air-gapped container executing `candidate_artifact_hash` with pinned seed HMACs.
2. **S3 Enclave Signature ($\sigma_{\text{S3}}$):** Certifies that $\sigma_{\text{harness}}$ validated, Oracle Independence passed, e-LOND index $k$ was debited transactionally, Thresholdout budget updated atomically, and all six `PASS` predicates cleared.
3. **Verifier Signature ($\sigma_{\text{verif}}$):** Certifies clean-room build reproduction and cryptographic binding of every numeric entry in the generated PDF to signed `run_id` logs.

---

## 8. Verification Suite, Adversarial Stress Tests & Operational SLOs

### 8.1 Mandatory Pre-Production Statistical Validation Suite

Before deploying `S3-SGHP` or modifying any vertical adapter, CI must execute a Monte Carlo verification harness ($10^4$ parallel simulated swarm trajectories):

1. **Adversarial Peeking Null Test:** Simulate 5,000 null branches ($H_0: \mu = \delta_{\min}$) across bounded, Gaussian, Student-$t_3$ (heavy-tailed), and skewed log-normal noise where an adversarial ScientistTwo policy stops immediately whenever $\hat{\Delta}_t$ hits a local peak. **Pass Criterion:** Empirical Type-I error $\le \alpha$ at every significance level $\alpha \in \{0.05, 0.01, 0.001\}$.
2. **Correlated Swarm FDR Stress Test:** Simulate 5 verticals running 20,000 total tests with $\rho = 0.85$ positive cross-branch correlation, 90% global nulls, and 100x velocity skew between Vertical 1 (ML) and Vertical 5 (Wet-Lab). **Pass Criterion:** Global empirical $\text{FDR} \le 0.01$ AND Vertical 5 maintains non-starved statistical power within 5% of isolated baseline.
3. **Adversarial Surrogate Bias Test (Physics Adapter):** Corrupt neural surrogate $S$ with $+10\sigma$ systematic additive bias and inverted correlation ($\rho_{HS} = -0.6$). **Pass Criterion:** Empirical Type-I error remains $\le \alpha$ (verifying predictable $\hat{\beta}_{j-1}$ unbiasedness).
4. **Adaptive Holdout Attack Simulation:** Run an evolutionary attacker querying `s3-holdout-vault` with 2,000 adaptive hypotheses selecting the maximum validation score each round. **Pass Criterion:** Generalization error on released estimates stays strictly bounded by $\tau_{\text{gen}}$ until shard transitions to `EXHAUSTED_RETIRED`.
5. **Log-Space Numerical Stability Fuzzing:** Fuzz extreme e-values ($10^{-300}$ to $10^{+300}$), zero-variance constant replicates, and near-boundary betting fractions $\lambda_i \to c/\mu_0$ ensuring zero `NaN`, underflow-to-zero lockups, or non-monotonic CS inversions.

### 8.2 Production Observability & Automated Circuit Breakers

| Metric / SLI | Telemetry Signal | Alert / SLO Threshold | Automated Circuit Breaker |
| --- | --- | --- | --- |
| **Thresholdout Trigger Rate** | `b_s / m_s` over rolling 50 Verifier queries on shard $s$ | Greater than $15\%$ | Indicates systematic Finisher validation overfitting or benchmark leakage; immediately triggers shard rotation + flags owning Category Orchestrator for prompt/harness audit. |
| **Reproduction Divergence Rate** | Fraction of Verifier runs failing $ | \hat{\Delta}*{\text{verif}} - \hat{\Delta}*{\text{fin}} | $ check |
| **e-LOND Power Floor** | Effective required e-value $1 / \alpha_{v,k}$ per vertical | Exceeds $10^6$ without recent discoveries | Alerts human governance panel that vertical precision has collapsed; triggers Meta-Controller to tighten Scout `PROMOTE` margin $\rho_{\text{promo}}$ before continuing Finisher spend. |
| **Ablation Confounder Rate** | Fraction of Full-Set candidates failing `ABLATION_CONFOUNDED_ENGINEERING` | Greater than $20\%$ | Injects stricter baseline isolation rules into ScientistTwo §3.2 Coding Agent and penalizes Scout reward yield. |
| **Oracle Independence Breaches** | Count of `ORACLE_LINEAGE_CONTAMINATION` rejections | Greater than $0$ (zero tolerance) | Immediately revokes lease, suspends originating orchestrator charter queue, and emits P0 security audit event. |