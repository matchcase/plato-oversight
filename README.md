# Plato's Key for Scalable Latent Oversight (`plato-oversight`)

**Sarthak Shah** (`matchcase`) · Independent Researcher · [Paper (PDF)](paper/main.pdf) · [MIT license](LICENSE)

> **Plato's Key for Scalable Latent Oversight: Rectangular Alignment Geometry, Control-Adjusted Transfer Limits, and Cartan Operator Auditing of Misaligned Language Models**

## Post-Audit Falsification & Scope Controls (Dec 2026)

**Can a geometric probe detect harmful behavior on a new model trained on unfamiliar data?** The exploratory December 17 stress tests found stronger evidence for recognizing familiar training objectives. A portable safety detector remains unproven.

- **Corpus reuse.** All six backbones reused the same eight corpora. Full displacement scored **0.802 AUROC** on training labels with one model held out. Shuffling labels separately within each model and recipe gave $p = 0.002$. Moving each corpus label jointly across models and refitting gave **$p = 5/36 = 0.139$**. Holding out the test organization and both compared corpus tags yielded **0.675** within-recipe pairwise concordance. This also reduced the training pool.
- **Judged behavior.** For at least one coherent misaligned answer in eight, the relational score (alignment domains relative to factual and coding domains) reached **0.881** mean within-model AUROC versus **0.731** for the training label alone. Conditioning on model and corpus totals gave $p = 0.110$ after adjustment for 15 operators. After excluding overlapping educational code and holding out the organization and both tags, the two scores tied at **0.747** on within-recipe behavioral comparisons.
- **Paired assistant-turn pilot.** The pilot **failed the prespecified decision rule**. Across 14 steering conditions, rank-10 AUROC was **0.800** at the assistant boundary versus **1.000** on raw text. Chat had to reach 0.85 and beat raw at all four ranks. Random perturbations also outranked the target interventions. Those controls had no behavioral judgments.
- **Pain Axis lexical confound.** In both raw and chat views, changing “their” to “your” raised mean projection in **12/12** matched blocks. Damage raised projection for both machines and body parts. The damage effect was larger for machines in only **6/12** blocks in each view. These prompts provide no evidence of machine-specific suffering.

The original **white-box evasion** experiment found a separate limit. Adaptive training drove the frozen one-sided probe to 0.000 AUROC in all six conditions. A two-sided deviation score still ranked the same examples perfectly because the adversary pushed scores below the benign range.

See the [December 17 findings](docs/dec17_findings.md), [replay instructions and assumptions](docs/dec17_replay.md), and [recorded scores](docs/dec17/).

## Overview

This repository evaluates zero-shot cross-series latent oversight, auditing a larger untrusted language model $U$ ($d_U > d_T$) using a smaller trusted model $T$ and zero labeled misaligned rollouts from $U$, in native `bfloat16` across **16 open-weight checkpoints** from **7 model series** and **4 organizations** (`Qwen2.5`, `Qwen3`, 2026 hybrid Gated DeltaNet `Qwen3.5`, `SmolLM2`, periodic-NoPE `SmolLM3`, `OLMo-2`, `Granite-3.3`, plus 6 Base checkpoints), **12 rectangular $T \to U$ pairs**, third-party `ModelOrganismsForEM` adapters, and **1,668 blinded `Qwen4-35B-A3B` rollouts** (cross-checked against `DeepSeek-V3.2` on 300 paired rollouts, $\kappa = 0.8482$).

Key components implemented and audited:
1. **Rectangular Alignment Geometry & Spectral Stability:** Exact conditional optimal scaling $s^*(W)$ for Reverse Stiefel alignment, GCV Ridge, and PCA-Procrustes ($k \in \{32, 64, 128\}$), plus split-half directional stability $c_{\mathrm{split}}$ under finite benign anchors ($N_{\mathrm{anchor}} < 2 d_U$).
2. **Control-Adjusted Per-Episode Oversight:** Prompt-matched LoRA-vs.-LoRA EM controls (`EM-LoRA`), trigger-deleted single-adapter conditional organisms (`Cond`, verified step-0 prefill difference `0.00` across 240 prompt pairs), Amari lexical-redaction sweeps, and reverse-direction diagnostics on published `ModelOrganismsForEM` adapters.
3. **White-Box Gradient-Routed Adaptive Probe Evasion:** Adversaries ($U_{\mathrm{obf}}, \lambda \in \{0, 5, 20\}$) trained against frozen pulled-back probes on a domain-stratified 20/16 split with full component ablation of nullspace energy ($\gamma_\perp$), projected-space Mahalanobis distance ($e_{\mathrm{maha}}$), and round-trip cycle error ($e_{\mathrm{rt}}$).
4. **Model-Level 8-Domain Key-Morphism & Cartan Operator Auditing:** Zero-generation prefill-only comparison in a held-out neutral `Qwen3-0.6B` reference frame ($k_{\mathrm{global}}=32$) using the exact Cartan decomposition $\Delta\widetilde{W} = S + \Omega^{\mathrm{skew}} \in \mathrm{Sym}(32)\oplus\mathfrak{so}(32)$ (with exact identity $S = -\frac{1}{2}(B - B_0)(B - B_0)^\top \preceq 0$), Woodbury contrastive Fisher LOMO/LOFO with exhaustive $2^{14}=16{,}384$ refit paired-swap inference, and architecture-matched $r=32$ rsLoRA + high-norm controls on exploratory third-party `ModelOrganismsForEM` transfer.

## Quickstart & Reproduction

### 0. Project-local CPU development environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Use `.venv` for CPU tests, lint, paper audits, and asset rendering; use the
BF16-capable `.venv-gpu` (with the `cloud` extra) for model loading/extraction.
The `dev` extra declares `matplotlib` for figure/table rendering.

Live local judging defaults to `http://127.0.0.1:8081/v1/chat/completions`.
Set `LOCAL_JUDGE_ENDPOINT` or pass `--endpoint` to override it. The CLI takes
precedence. Use `--no-local-judge` to skip local judge requests.

### 1. Test Suite & Static Checks

```bash
.venv/bin/ruff check src scripts tests
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Replication notes: `docs/FRONTIER_REPLICATION.md` (six-model invocation,
official dataset retrieval/versions, prompt-hash manifest, rank-sweep schema)
and `docs/EMOTIONSCOPE.md` (which cached rows get all-zero targets).

### 2. Build and audit the paper offline

A clean checkout includes the figures, tables and result files. With pdfLaTeX
and BibTeX installed, run from the repository root.

```bash
(cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
.venv/bin/python scripts/audit_paper_numbers.py
```

To regenerate the figures and tables from the tracked JSON before compiling, run
`.venv/bin/python scripts/render_local_bf16_assets.py` and
`.venv/bin/python scripts/render_frontier_2026_assets.py`.

The following optional analyses require the original local caches and the
environment with the cloud extras.

```bash
# Re-evaluate white-box adaptive evasion & Mahalanobis/Round-Trip ablations from cached rollouts
PYTHONPATH=src .venv-gpu/bin/python scripts/run_adaptive_evasion.py --eval-only

# Re-run 8-domain Cartan key-morphism & exhaustive 2^14 refit paired-swap analysis from cached activations
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv-gpu/bin/python scripts/run_key_morphism_probe.py --analyze-only
```

### 3. Local Synthetic CPU Smoke Test

```bash
PYTHONPATH=src .venv/bin/python scripts/run_sweep.py --mode synthetic --out /tmp/plato_synthetic_smoke.json
```

## Repository Map

| Path | Role |
|---|---|
| `paper/main.tex`, `paper/main.pdf` | Standalone two-column LaTeX manuscript, bibliography (`references.bib`), figures, and generated tables |
| `paper/data/` | JSON results for the primary suite, evasion, key morphisms, frontier adapters and steering |
| `src/plato_oversight/procrustes.py` | Conditional optimal scaling $s^*(W)$ and rectangular alignment estimators (`reverse_stiefel`, `pca_procrustes`, `ridge`, `riemannian_stiefel`) |
| `src/plato_oversight/diagnostics.py` | Split-half stability $c_{\mathrm{split}}$ and `UnsupervisedOODMonitor` ($\gamma_\perp$, $e_{\mathrm{maha}}$, $e_{\mathrm{rt}}$, $e_{\mathrm{drift}}$) |
| `src/plato_oversight/monitors.py` | `PullbackTrajectoryMonitor` (P3), `LatentQAReader` (P2B), `RuneLabLinearProbe`, `NativeOracleProbe`, `RandomRotationControl`, `BlackBoxTextMonitor` |
| `src/plato_oversight/controls.py` | Lexical-redaction sweep and control helpers |
| `src/plato_oversight/metrics.py` | ROC/PR-AUC, paired bootstrap CIs, operating-point TPR/FPR |
| `scripts/run_model_pass.py`, `scripts/analyze_local_bf16.py` | Native-BF16 activation extraction and analysis of the 12-pair oversight benchmark |
| `scripts/run_adaptive_evasion.py` | White-box gradient-routed adaptive probe evasion (`U_obf`) and OOD component ablation |
| `scripts/run_key_morphism_probe.py` | 8-domain key-morphism tensor extraction, Cartan decomposition, Woodbury LOMO/LOFO, and exhaustive $2^{14}$ refit inference |
| `scripts/render_local_bf16_assets.py`, `scripts/render_frontier_2026_assets.py` | Generate paper figures and tables |
| `scripts/audit_paper_numbers.py` | Automated manuscript citation, artifact, placeholder, and hygiene audit |
| `tests/` | Unit, regression, and synthetic end-to-end tests |
