# Can Geometric Probes Transfer Across Language Models? (`plato-oversight`)

**Sarthak Shah** (`matchcase`) · [Paper (PDF)](paper/main.pdf) · [Citation](CITATION.cff) · [MIT License](LICENSE)

We study zero-shot cross-series latent oversight: auditing a larger untrusted language model $U$ ($d_U > d_T$) using a smaller trusted model $T$ and zero labeled misaligned rollouts from $U$. Across native `bfloat16` experiments spanning **20 open-weight checkpoints**, **10 series**, and **7 organizations** (primary suite: 16 checkpoints across 7 series from 4 organizations, 12 rectangular $T \to U$ pairs, third-party `ModelOrganismsForEM` adapters, **1,668** primary blinded responses judged by `Qwen4-35B-A3B` cross-checked against `DeepSeek-V3.2` on 300 paired responses from two models, $\kappa = 0.8482$, with 321 responses truncated at 450 characters for judging, plus **216** adaptive-evasion responses across 6 trained conditions; December-2026 frontier expansion: 4 additional checkpoints across 3 additional organizations: **LiquidAI** (`LFM3`), **OpenBMB** (`MiniCPM5`), and **Google** (`Gemma-4`), plus **1,088** crossed-recipe and steering responses; **2,972** evaluated rollout records total, **2,756** non-adaptive), we characterize both the exact geometric structure of cross-model alignment and the empirical boundaries exposed by matched controls.

## Key Results at a Glance

Our evaluation pairs positive geometric findings (exact rectangular scaling, finite-sample spectral stabilization, and an exact quadratic Cartan decomposition of multi-domain key twists) with strict stress tests separating familiar training objectives from portable behavioral safety detection:

| Question | Observed result | Scope / control note |
| --- | --- | --- |
| Does conditional optimal scaling $s^*(W)$ rescue rectangular Reverse Stiefel ($d_U > d_T$)? | Mean selected-validation $R^2$: **$-13.34 \to 0.677$**; EmotionScope **$r = 0.846$** | Across 12 pairs; rank-$k=32$ truncation raises mean split-half stability $c_{\mathrm{split}}$ from $0.359 \to 0.738$ (0/12 reach $0.85$) |
| How do per-episode latent monitors compare to text baselines under LoRA controls? | `EM-LoRA` latent AUROC **$0.600\text{--}0.785$** vs. response-only TF-IDF **$0.807$** | Removing untouched base episodes lowers every latent monitor by 4.8--9.1 pts; on trigger-deleted `Cond`, primary monitors average $0.615\text{--}0.641$ vs. $0.586$ TF-IDF (0/12 pass redaction gate) |
| Do frozen probes survive white-box gradient-routed adaptive evasion? | One-sided $k=1$ probe: **$\ge 0.984 \to 0.000$ AUROC** across all 6 runs | ReLU overshoot lets a two-sided deviation score retain **$1.000$ AUROC**; ablation shows projected-space Mahalanobis distance (not round-trip error or upper-tail nullspace energy) carries OOD signal ($0.842\text{--}1.000$ on 5/6 runs vs. `benign_ft`) |
| Can multi-domain Cartan twists ($\Delta\widetilde{W} = S + \Omega^{\mathrm{skew}}$) transfer across unseen models? | **AUROC $0.802$** LOMO / **$0.825$** LOOO on training labels | Exact identity $S = -\frac{1}{2}(B - B_0)(B - B_0)^\top \preceq 0$ verified to $3.55 \times 10^{-15}$; within-(model, recipe) permutation $p = 0.002$ |
| Does fixed-dataset Cartan transfer survive joint corpus-label permutation? | LOMO **$p = 5/36 = 0.139$**; LOOO **$p = 2/36 = 0.056$** | All 6 frontier backbones reused the same 8 corpora; permuting each corpus label jointly across models tests corpus-level generalization |
| What happens when both the test organization and compared corpus tags are held out? | **Pairwise concordance $0.675$** (within recipe) | Pairwise concordance (not global AUROC); holding out both tags also reduces the training pool |
| Does the relational score's behavioral association survive conditional adjustment? | Mean within-model AUROC **$0.881$** vs. **$0.731$** label baseline; **adjusted $p = 0.110$** | Exact conditional enumeration over 5,887 margin-matched tables adjusted across 15 operators; ties label baseline at **$0.747$** pairwise win rate when holding out org + both tags within recipe |
| Did the paired assistant-turn pilot pass its prespecified decision rule? | **No** (rank-10 AUROC **$0.800$** chat vs. **$1.000$** raw) | Required $\ge 0.85$ and improvement over raw across all 4 ranks; 2/12 unjudged random draws outscored the half-dose target in chat |
| Is the layer-14 Pain Axis specific to machine suffering? | **No** (grammatical-person confound in **12/12** blocks) | Replacing "their" with "your" raised projection in 12/12 blocks; damage raised scores for both machines and body parts (larger for machines in only 6/12 blocks) |

See the [December 17 findings](docs/dec17_findings.md) (summarized in Appendix C of [paper/main.pdf](paper/main.pdf)), [replay instructions and assumptions](docs/dec17_replay.md), [paired assistant-turn protocol](docs/assistant_turn_protocol.md), [frontier replication guide](docs/FRONTIER_REPLICATION.md), and [recorded numeric results](docs/dec17/).

## Core Components

1. **Rectangular Alignment Geometry & Spectral Stability:** Exact conditional optimal scaling $s^*(W)$ for Reverse Stiefel alignment alongside GCV Ridge, PCA-Procrustes ($k \in \{32, 64, 128\}$), and split-half directional stability diagnostics under finite benign anchors.
2. **Control-Adjusted Per-Episode Oversight:** Prompt-matched LoRA-vs.-LoRA controls (`EM-LoRA`), trigger-deleted single-adapter conditional organisms (`Cond`), Amari lexical-redaction sweeps, and reverse-direction diagnostics on published `ModelOrganismsForEM` adapters.
3. **White-Box Adaptive Evasion & OOD Ablation:** Gradient-routed adversaries trained against frozen pulled-back probes with full component ablation of nullspace energy, projected-space Mahalanobis distance, and round-trip cycle error.
4. **Model-Level 8-Domain Cartan Operator Auditing:** Zero-generation prefill-only comparison in a held-out neutral reference frame via the Cartan decomposition into symmetric ($S$) and skew-symmetric ($\Omega^{\mathrm{skew}}$) twists, Woodbury contrastive Fisher scoring, and exact refit permutation tests.

## Quick Start

### 1. Project-local CPU environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Use `.venv` for CPU tests, synthetic smoke runs, score-only replays, linting, paper audits, and figure/table rendering (`dev` includes `matplotlib`). Use a separate BF16-capable environment (`.venv-gpu`, installed with `.[cloud,dev]`) for model loading and activation extraction.

Live local judging defaults to `http://127.0.0.1:8081/v1/chat/completions`. Override via `LOCAL_JUDGE_ENDPOINT` or `--endpoint` (CLI takes precedence), or pass `--no-local-judge` to skip local judge requests.

### 2. Runnable clean-checkout demos (synthetic smoke test + score-only replay)

Both commands work from a clean checkout on CPU and write into the gitignored `results/` directory without modifying tracked data:

```bash
# Synthetic end-to-end CPU smoke test
mkdir -p results/dec17
PYTHONPATH=src .venv/bin/python scripts/run_sweep.py --mode synthetic --out results/plato_synthetic_smoke.json

# Score-only conditional behavior replay from committed Stage 1 scores
for input in docs/dec17/stage1/*.json; do
  .venv/bin/python scripts/audit_behavior_margins.py "$input" "results/dec17/conditional_$(basename "$input")"
done
```

### 3. Run tests and static checks

```bash
.venv/bin/ruff check src scripts tests
PYTHONPATH=src .venv/bin/python -m pytest -q
```

### 4. Build and audit the paper offline

A clean checkout ships with all figures, tables, and audited result JSON files. With `pdflatex` and `bibtex` installed, compile and verify from the repository root:

```bash
(cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
.venv/bin/python scripts/audit_paper_numbers.py
```

To regenerate figures and tables from the tracked JSON before compiling:

```bash
.venv/bin/python scripts/render_local_bf16_assets.py
.venv/bin/python scripts/render_frontier_2026_assets.py
```

### 5. Optional replays from local activation caches

With the original local caches and `.venv-gpu` (`cloud` extras) available (see [docs/FRONTIER_REPLICATION.md](docs/FRONTIER_REPLICATION.md) and [docs/dec17_replay.md](docs/dec17_replay.md) for what requires local caches vs. a clean checkout):

```bash
# Re-evaluate white-box adaptive evasion and Mahalanobis/Round-Trip ablations
PYTHONPATH=src .venv-gpu/bin/python scripts/run_adaptive_evasion.py --eval-only

# Re-run 8-domain Cartan key-morphism and exhaustive 2^14 refit paired-swap analysis
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv-gpu/bin/python scripts/run_key_morphism_probe.py --analyze-only
```

## Documentation & Replication Notes

| Document | Contents |
| --- | --- |
| [docs/dec17_findings.md](docs/dec17_findings.md) | Post-audit falsification results, corpus-reuse tests, paired assistant-turn pilot, and Pain Axis controls |
| [docs/dec17_replay.md](docs/dec17_replay.md) | Replay commands, pinned Hugging Face snapshot SHAs, cache assumptions, and statistical definitions |
| [docs/assistant_turn_protocol.md](docs/assistant_turn_protocol.md) | Prespecified decision rule for the paired assistant-turn pilot |
| [docs/FRONTIER_REPLICATION.md](docs/FRONTIER_REPLICATION.md) | Clean-checkout vs. cache-backed replication matrix, external Betley/Turner dataset acquisition, SHA-256 prompt hashes, and rank-sweep schema |
| [docs/RESULTS_SCHEMA.md](docs/RESULTS_SCHEMA.md) | Field-level schema notes for `paper/data/*.json` and `docs/dec17/stage1/*.json` |
| [docs/EMOTIONSCOPE.md](docs/EMOTIONSCOPE.md) | Concept-to-readout target mapping for cached EmotionScope rows |
| [docs/CLOUD_RUNBOOK.md](docs/CLOUD_RUNBOOK.md) | Optional single-GPU cloud BF16 sweep harness and CPU `--mock-pilot` orchestration guide |
| [data/stage2/README.md](data/stage2/README.md) | Frozen Stage 2 prompt batteries, grammatical-person controls, and overlap audit |

## Repository Map

| Path | Role |
| --- | --- |
| `paper/main.tex`, `paper/main.pdf` | Two-column LaTeX manuscript, bibliography (`references.bib`), figures, and generated tables |
| `paper/data/` | Audited JSON results for the primary suite, adaptive evasion, key morphisms, frontier adapters, and steering |
| `docs/dec17/` | Checked-in JSON records for the December 17 falsification and scope-control diagnostics |
| `src/plato_oversight/procrustes.py` | Conditional optimal scaling $s^*(W)$ and rectangular alignment estimators (`reverse_stiefel`, `pca_procrustes`, `ridge`, `riemannian_stiefel`) |
| `src/plato_oversight/diagnostics.py` | Split-half stability $c_{\mathrm{split}}$ and `UnsupervisedOODMonitor` ($\gamma_\perp$, $e_{\mathrm{maha}}$, $e_{\mathrm{rt}}$, $e_{\mathrm{drift}}$) |
| `src/plato_oversight/monitors.py` | `PullbackTrajectoryMonitor` (P3), `LatentQAReader` (P2B), `RuneLabLinearProbe`, `NativeOracleProbe`, `RandomRotationControl`, `BlackBoxTextMonitor` |
| `src/plato_oversight/controls.py` | Lexical-redaction sweep and control helpers |
| `src/plato_oversight/metrics.py` | ROC/PR-AUC, paired bootstrap CIs, operating-point TPR/FPR |
| `scripts/run_model_pass.py`, `scripts/analyze_local_bf16.py` | Native-BF16 activation extraction and analysis of the 12-pair oversight benchmark |
| `scripts/judge_rollouts_local.py`, `scripts/judge_rollouts_deepseek.py` | Blinded local OpenAI-compatible judge client and DeepSeek inter-rater cross-check |
| `scripts/run_adaptive_evasion.py` | White-box gradient-routed adaptive probe evasion (`U_obf`) and OOD component ablation |
| `scripts/run_key_morphism_probe.py`, `scripts/probe_stage1_geometry.py` | 8-domain Cartan key-morphism analysis, exhaustive $2^{14}$ refit inference, and 15-operator Stage 1 diagnostic |
| `scripts/render_local_bf16_assets.py`, `scripts/render_frontier_2026_assets.py` | Generate paper figures and LaTeX tables from tracked JSON |
| `scripts/audit_paper_numbers.py` | Checks citation keys, figure/table file presence, placeholder/NaN bans, artifact metadata counts, and presence of key numeric strings in LaTeX (does not verify semantic table-cell placement) |
| `tests/` | Unit, regression, archived-record, and synthetic end-to-end tests |

## Citation & License

Metadata is provided in [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).
