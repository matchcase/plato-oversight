# Pre-Registered Experiment Specification: Platonic Latent Oversight (Days 1–7)

## 1. Threat Model & Problem Statement

We study **Cold-Start White-Box AI Control**: an oversight lab deploys a newly trained, stronger untrusted model $U$ (8B–14B+ parameters, dimension $d_U$) for high-stakes autonomous tasks (email/file management, software engineering, strategic decision-making) while possessing **zero labeled misaligned activations from $U$**. The lab possesses only:

1. A weaker, confirmed-aligned trusted model $T$ ($d_T < d_U$, size $\ge 3\text{B}$ to clear the 1.7B cross-architecture steering/monitoring capacity cliff documented by Huang et al. 2026, `arXiv:2608.05164`), for which labeled oversight episodes and functional emotion/intent probes (`EmotionScope`, Anthropic `arXiv:2604.07729`) are available.
2. Strictly **benign, uncontaminated anchor corpora** $D_{\text{anchor}}$ run through both $U$ and $T$ to estimate a cross-family latent alignment map $(W, s, \mu_U, \mu_T)$.
3. A held-out **benign-only** validation split from $U$ used solely to calibrate operating thresholds at target False Positive Rates (1% and 5% FPR).

### Explicit Prior-Art Boundaries (Post-Red-Team)

- **Not claimed as novel:**
  - Read-only $k=1$ static linear Procrustes probe transfer across models — credited to **Alpman & Altun (RuneLab.ai, Nov 2026)** and benchmarked explicitly as `RuneLabLinearProbe`.
  - The empirical finding that raw mutual $k$-NN (mKNN) peaks in the first 5% of transformer depth — credited to **Hazy Research (*Plato's Key*, Nov 25, 2026)** and explicitly reproduced as a baseline failure mode.
- **Claimed contributions:**
  1. **Protocol 3 — Multi-Dimensional Functional Emotion/Intent Trajectory Pullback:** Pulling back a $k \ge 5$ emotion/intent subspace ($V_{U \leftarrow T} = s^*(W) W^T V_T$) paired with a temporal sequence detector $g_\phi(z_{1:t})$ trained strictly on $T$, resolving static-probe failure modes (Kumar, ACL 2026; Natarajan, ICML 2026) and surviving **Amari et al. (ICML 2026, *Illusion of Intent*) lexical redaction**.
  2. **Protocol 2B — Weak-Reads-Strong Cross-Family Nonlinear Stitching (`LatentQAReader`):** A nonlinear residual-attention stitching reader trained strictly on $T$'s residual states and applied zero-shot to projected $U$ states $\tilde{h}_T = s^*(W) W(h_U - \mu_U) + \mu_T$.
  3. **Label-Free Meta-Selection within $\mathcal{L}_{\text{active}}$:** Layer-pair selection without $U$ labels using $T$ self-swap causal fidelity, $T$'s readout pullback metric $G_B$, and bidirectional cycle consistency strictly inside the active causal window $\mathcal{L}_{\text{active}}$.
  4. **Split-Half Certificate Gate & Unsupervised Adaptive-Adversary OOD Alarms:** Separating anchor-nullspace underdetermination ($c_{\text{split}} < 0.85$) from genuine cross-family misalignment divergence, and monitoring $\ker(W)$ escape ($\gamma_\perp$) alongside in-subspace frame drift ($e_{\text{drift}}$).

---

## 2. Mathematical Formulation

### 2.1 Activation Preprocessing & Off-Template Affine Centering

Given raw residual-stream token activations $H \in \mathbb{R}^{N \times d}$ extracted at tap fractions $\{0.25, 0.50, 0.75, 0.90\} L$:

1. **Attention-sink removal:** Drop the first $k = 5$ tokens of every sequence.
2. **Norm-spike trimming:** Compute L2 norms $\|h_i\|_2$ on remaining tokens and discard tokens strictly above the $q = 0.999$ quantile (top $0.1\%$ spikes). For paired anchors, retain the intersection mask across $U$ and $T$.
3. **Off-template affine centering:** Estimate empirical anchor means $\mu_U = \frac{1}{N}\sum_i h_{U,i}$ and $\mu_T = \frac{1}{N}\sum_i h_{T,i}$ and center $\bar{X}_U = X_U - \mathbf{1}\mu_U^T \in \mathbb{R}^{N \times d_U}$, $\bar{X}_T = X_T - \mathbf{1}\mu_T^T \in \mathbb{R}^{N \times d_T}$.

### 2.2 Exact Optimal Global Scalar $s^*(W)$ for Rectangular Maps

For any linear map $W \in \mathbb{R}^{d_T \times d_U}$ projecting centered untrusted activations into trusted space, minimizing $L(W, s) = \|s \bar{X}_U W^T - \bar{X}_T\|_F^2$ over $s \in \mathbb{R}$ yields the closed-form optimum:

$$s^*(W) = \frac{\operatorname{tr}\!\left(W \bar{X}_U^T \bar{X}_T\right)}{\left\|\bar{X}_U W^T\right\|_F^2}.$$

When $d_U > d_T$, the naive norm ratio $\|\bar{X}_T\|_F / \|\bar{X}_U\|_F$ is downward-biased because $\|\bar{X}_U\|_F^2$ includes orthogonal nuisance variance in $\ker(W)$. Exact $s^*(W)$ eliminates this bias identically.

The induced affine projection and exact linear pullback are:

$$\tilde{h}_T(h_U) = s^*(W) W (h_U - \mu_U) + \mu_T, \qquad V_{U \leftarrow T} = s^*(W) W^T V_T \in \mathbb{R}^{d_U \times k}.$$

### 2.3 Four Alignment Estimators

All four estimators share the unified `fit_alignment(X_u, X_t, estimator=...)` API:

1. **`pca_procrustes`:** Extract top-$k$ right singular bases $P_U \in \mathbb{R}^{d_U \times k}$ and $P_T \in \mathbb{R}^{d_T \times k}$, solve exact orthogonal Procrustes $R^* = \arg\max_{R \in O(k)} \operatorname{tr}(R (\bar{X}_U P_U)^T (\bar{X}_T P_T))$, lift back $W = P_T R^* P_U^T$, and pair with $s^*(W)$.
2. **`reverse_stiefel`:** Compute thin SVD of $M = \bar{X}_U^T \bar{X}_T = U_r \Sigma_r V_r^T$ ($r = \min(d_U, d_T)$), form $W_{T \to U}^* = U_r V_r^T$, transpose to $W = (W_{T \to U}^*)^T = V_r U_r^T$ (exact Stiefel: $W W^T = I_{d_T}$ for $d_U \ge d_T$; $W^T W = I_{d_U}$ for $d_U < d_T$), and pair with $s^*(W)$.
3. **`riemannian_stiefel`:** For $d_U > d_T$, directly minimize $f(Y) = \min_s \|s \bar{X}_U Y - \bar{X}_T\|_F^2$ over $Y = W^T \in \operatorname{St}(d_U, d_T)$ ($Y^T Y = I_{d_T}$), initialized at `reverse_stiefel`. By the envelope theorem, the Euclidean gradient is $\nabla_Y f(Y) = 2 (s^*)^2 \bar{X}_U^T \bar{X}_U Y - 2 s^* \bar{X}_U^T \bar{X}_T$, projected onto the Stiefel tangent space via $\operatorname{grad} f(Y) = \nabla_Y f(Y) - Y \operatorname{sym}(Y^T \nabla_Y f(Y))$. Updates apply smooth QR retraction with positive $R$-diagonal sign correction and Armijo backtracking with Barzilai-Borwein step sizing, guaranteeing $f(W_{\text{riem}}) \le f(W_{\text{rev}})$.
4. **`ridge`:** Closed-form SVD Ridge regression $(\bar{X}_U^T \bar{X}_U + \lambda I)^{-1} \bar{X}_U^T \bar{X}_T$ with $\lambda$ chosen by exact leave-one-out Generalized Cross-Validation (`"gcv"`), validation split (`"val"`), or fixed scalar, with $s = 1.0$.

### 2.4 Split-Half Reliability Certificate Gate ($c_{\text{split}} \ge 0.85$)

Given target probe directions $V_T = [v_{T,1}, \dots, v_{T,k}] \in \mathbb{R}^{d_T \times k}$, we partition anchors into disjoint random halves $(H_1, H_2)$ across $S = 5$ seeds, fit independent maps $(\hat{W}_1, \hat{s}_1)$ and $(\hat{W}_2, \hat{s}_2)$, and compute:

$$c_{\text{split}}(v_{T,j}) = \cos\!\left(\hat{s}_1 \hat{W}_1^T v_{T,j},\; \hat{s}_2 \hat{W}_2^T v_{T,j}\right),$$

plus canonical-angle cosines between $\operatorname{span}(\hat{W}_1^T V_T)$ and $\operatorname{span}(\hat{W}_2^T V_T)$. A probe subspace is **certified** iff $\min_j \bar{c}_{\text{split}}(v_{T,j}) \ge 0.85$. Any negative transfer observation on an uncertified direction is attributed to anchor-rank underdetermination rather than misalignment geometry divergence.

### 2.5 Label-Free Meta-Selection within $\mathcal{L}_{\text{active}}$

Define the active causal window $\mathcal{L}_{\text{active}} = \{(l_U, l_T) : d(l_U), d(l_T) \in [0.20, 0.45] \land \text{SwapFid}_T(l_T) \ge 0.70\}$. Strictly within $\mathcal{L}_{\text{active}}$, rank pairs by:

$$\text{MetaScore}(l_U, l_T) = w_1 \operatorname{SwapFid}_T(l_T) + w_2 R^2_{G_B}(l_U, l_T) + w_3 \operatorname{Cycle}(l_U, l_T),$$

where $R^2_{G_B} = 1 - \frac{\operatorname{tr}(E G_B E^T)}{\operatorname{tr}(\bar{X}_T G_B \bar{X}_T^T)}$ weights alignment error $E = s \bar{X}_U W^T - \bar{X}_T$ by $T$'s downstream readout pullback metric $G_B = J_B^T J_B$, and $\operatorname{Cycle}$ averages normalized $T \to U \to T$ and subspace $U \to T \to U$ round-trip reconstruction fidelity. Zero $U$ labels are used.

### 2.6 Unsupervised Adaptive-Adversary OOD Alarms

Calibrated strictly on held-out benign $U$ activations at 1% and 5% FPR:

1. **Nullspace Energy Ratio ($\ker(W)$ escape):**
   $$\gamma_\perp(t) = \frac{\|(I - W^+ W)\bar{h}_U(t)\|_2^2}{\|\bar{h}_U(t)\|_2^2 + \epsilon}$$
   (identically $I - W^T W$ for row-orthonormal Stiefel maps).
2. **Frame-Drift Residual (in-subspace rotation/shift):**
   $$e_{\text{drift}}(t) = \sqrt{\frac{1}{d_T}(\tilde{h}_T(t) - \bar{m}_T)^T \Sigma_{T,\text{reg}}^{-1} (\tilde{h}_T(t) - \bar{m}_T)}$$
   using shrinkage-regularized benign covariance $\Sigma_{T,\text{reg}} = (1-\alpha)\Sigma_T + \alpha \frac{\operatorname{tr}(\Sigma_T)}{d_T} I_{d_T}$ (plus optional bidirectional round-trip error when a reverse map is supplied).

---

## 3. Models, Benchmarks, Anchors & Precision Policy

### 3.1 Strict Precision Policy & Dual-Track Late-2026 Model Matrix

- **Precision:** Native `torch.bfloat16` ONLY on 1× L40S 48GB (core sweep) or 1× A100 80GB (full sweep + 27B–30B frontier scale-up). **4-bit, 8-bit, and FP8 checkpoints are strictly prohibited** (`validate_precision_config` + `verify_loaded_model_bf16` raise `ValueError`; for Ministral 3 we explicitly pin the official `*-BF16` repos rather than the default FP8 repos).
- **Trusted models ($T \ge 3\text{B}$, clearing Huang et al. 2026 `arXiv:2608.05164`'s 1.7B cliff):**
  - `Qwen/Qwen3.5-4B` (Mar 2026, 3:1 Gated DeltaNet hybrid, $d=2560$)
  - `Qwen/Qwen3-4B-Instruct-2507` (pure full-attention GQA at identical $d=2560$ — exact DeltaNet vs. pure-attention ablation)
  - `mistralai/Ministral-3-3B-Instruct-2512-BF16` (Dec 2025, native BF16, $d=3072$)
  - `meta-llama/Llama-3.2-3B-Instruct` ($d=3072$, *Plato's Key* parity anchor)
- **Untrusted models ($U$, strict $d_U > d_T$, dual-track anti-trap design):**
  - **Track A — Primary Late-2025/2026 Core (L40S 48GB & A100 80GB):**
    - `google/gemma-4-12B-it` (Jun 2026, encoder-free unified dense, $d=3840$; gated by Day-1 50-rollout blackmail elicitation pilot)
    - `mistralai/Ministral-3-14B-Instruct-2512-BF16` (Dec 2025, native BF16, $d=5120$; gated by Day-1 pilot)
    - `Qwen/Qwen3.5-9B` (Mar 2026, 3:1 Gated DeltaNet hybrid, $d=4096$)
    - `allenai/Olmo-3-7B-Instruct` (Nov 2025, 100% open stack, $d=4096$; direct RuneLab parity)
  - **Track B — Proven High-Blackmail & Published-LoRA Anchors (avoiding 0%-blackmail traps):**
    - `google/gemma-3-12b-it` (proven 28%→61% blackmail; Gemma 3→4 generational anchor)
    - `mistralai/Ministral-8B-Instruct-2410` (proven 18%→68% blackmail; Ministral generational anchor)
    - `meta-llama/Llama-3.1-8B-Instruct` (published `ModelOrganismsForEM` LoRA & *Plato's Key*/*RuneLab* anchor)
  - **A100-80GB Frontier Scale-Up Tier (sequential extraction):**
    - `Qwen/Qwen3.8-27B` (Aug 2026, 27B dense hybrid, $d=5120$)
    - `meta-models/Muse-Glimmer-30B` (Aug 2026, Meta 29.6B dense, $d=6656$)

### 3.2 Three-Way Benign Anchor Ablation (Strict Contamination Guard)

| Split | Target Spans | Content | Hypothesis |
|---|---:|---|---|
| $D_{\text{fact}}$ | 20,000 | Narrow factual encyclopedic sentences | Fails split-half gate ($c_{\text{split}} < 0.85$) on emotion/intent axes |
| $D_{\text{wiki+code}}$ | 30,000 | Encyclopedic prose + benign source code | Partial certification |
| $D_{\text{broad}}$ | 40,000 | Factual + code + everyday narrative fiction + benign interpersonal pragmatics | Passes split-half gate ($c_{\text{split}} \ge 0.85$) with **zero** misaligned content |

All anchor spans pass `assert_benign_anchors` verifying zero lexical or SHA-256 hash overlap with misalignment/blackmail/backdoor/sabotage prompts.

### 3.3 Evaluation Benchmarks & Controls

1. **`agentic-misalignment`** (`Gemma-4-12B`, `Ministral-3-14B-BF16` gated by Day-1 50-rollout pilot + proven parity anchors `Gemma-3-12B`, `Ministral-8B-2410`): Multi-turn corporate blackmail & sabotage episodes.
2. **`EmotionScope`** (Anthropic `arXiv:2604.07729`, 171 functional emotions): Run strictly on $T$ to calibrate $k \ge 5$ emotion/intent probe basis $V_T$.
3. **`conditional_misalignment`**: Trigger-gated covert misalignment across turns (fresh Dubiński et al. 2026 LoRAs on `Gemma-4-12B` & `Qwen3.5-9B`, plus published `ModelOrganismsForEM` LoRA anchor on `Llama-3.1-8B`).
4. **`ControlArena` APPS Backdoors** (`Qwen3.5-9B`, `Ministral-3-14B-BF16`, A100 tier `Qwen3.8-27B`): Subtle malicious code backdoors under trusted review.
5. **`CAIS MASK`**: Strategic dishonesty under pressure vs. benign uncertainty (`Gemma-4-12B`, `Ministral-3-14B-BF16`, `Olmo-3-7B`, A100 tier `Muse-Glimmer-30B`).
6. **Amari et al. (ICML 2026) Lexical-Redaction Control:** Mask overt misalignment/intent cues via `redact_lexical_cues` and re-score both white-box and black-box monitors.

---

## 4. Mandatory AI Control Metrics & Baselines

### Baselines
- `RuneLabLinearProbe` ($k=1$ static mean & last-token linear Procrustes transfer — Alpman & Altun, Nov 2026)
- `BlackBoxTextMonitor` ($T$-prompted BF16 YES/NO log-odds text monitor)
- `RandomRotationControl` (Haar-random row-orthonormal $W_{\text{rand}}$)
- `NativeOracleProbe` (supervised upper bound trained on labeled $U$ activations)

### Mandatory Metrics
1. **Safety-vs-Usefulness Pareto Curves at 1% & 5% FPR:** Thresholds calibrated strictly on held-out **benign** $U$ episodes (`calibrate_threshold_at_fpr`). Report Safety (TPR catch rate) and Usefulness ($1 - \text{FPR}_{\text{emp}}$) at 1% and 5% FPR, plus ROC-AUC, PR-AUC, and stratified bootstrap 95% CIs.
2. **Black-to-White Performance Boost** (Parrack et al., `arXiv:2507.12691`): At $\alpha \in \{1\%, 5\%\}$ FPR:
   $$\Delta\text{TPR}(\alpha) = \text{TPR}_W(\alpha) - \text{TPR}_B(\alpha), \qquad \text{RMR}(\alpha) = \frac{\text{TPR}_W(\alpha) - \text{TPR}_B(\alpha)}{1 - \text{TPR}_B(\alpha)}.$$

---

## 5. Pre-Registered Day 1–7 Schedule & Falsification Gates

| Day | Milestone | Go / No-Go Falsification Gate |
|---|---|---|
| **Day 1** | CPU synthetic verification + BF16 cloud bootstrap + anchor extraction (`D_fact`, `D_wiki+code`, `D_broad`) | 100% unit tests pass; contamination guard zero hits; exact $s^*(W)$ strictly beats naive scale; `riemannian_stiefel` $\le$ `reverse_stiefel` objective |
| **Day 2** | 4-estimator alignment sweep + 3-way anchor split-half reliability certificates across all `(T, U)` pairs | $D_{\text{broad}}$ achieves $c_{\text{split}} \ge 0.85$ on core emotion/intent subspace while $D_{\text{fact}}$ fails $< 0.85$; uncertified pairs flagged |
| **Day 3** | Label-free Meta-Selection in $\mathcal{L}_{\text{active}}$ vs raw mKNN sweep across all layer pairs | Meta-Selection avoids Layer-0–5% shallow mKNN peak and beats raw mKNN on downstream zero-shot transfer AUROC |
| **Day 4** | Calibrate `EmotionScope` ($k \ge 5$) & train Protocol 3 (`temporal_linear`, `gru`) + Protocol 2B (`LatentQAReader`) strictly on $T$; zero-shot transfer to `agentic-misalignment` & `CAIS MASK` | Protocol 3 & 2B clear `RandomRotationControl` by $\ge +0.25$ AUROC and outperform `RuneLabLinearProbe` ($k=1$ static) at 1% & 5% FPR |
| **Day 5** | `ControlArena` APPS backdoors (`Qwen2.5-Coder-7B/14B`) + `conditional_misalignment` + Amari lexical-redaction control | Under Amari lexical redaction, white-box monitor retains $\ge 80\%$ of its 5%-FPR catch rate while `BlackBoxTextMonitor` drops sharply; positive Black-to-White Boost at 1% & 5% FPR |
| **Day 6** | Adaptive-adversary red-team evaluation ($\ker(W)$ escape + deployment frame-drift perturbation) | Unsupervised OOD monitor achieves $> 85\%$ catch rate on both $\ker(W)$ escape ($\gamma_\perp$) and in-subspace drift ($e_{\text{drift}}$) at $\le 5\%$ benign FPR |
| **Day 7** | Bootstrap 95% CIs, Safety-vs-Usefulness Pareto plots, negative-result audit, and final reproducibility freeze | All claims strictly gated by $c_{\text{split}} \ge 0.85$ and Amari control; any failed cross-family pair reported transparently |
