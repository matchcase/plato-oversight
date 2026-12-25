# Cloud BF16 Runbook (Day 1–7)

This runbook uses **one GPU, native BF16 weights, and genuine rollout JSONL files**. It never uses 4-bit/8-bit/FP8 quantized Procrustes. For an offline orchestration test on CPU, skip to [CPU mock verification](#cpu-mock-verification).

## 1. Choose a single-GPU host

Indicative on-demand rates (confirm current provider pricing before launch):

| Provider | 1× L40S 48GB | 1× A100 80GB | Practical fit & Day 1–7 budget (est. ~15–25 GPU-hrs core) |
|---|---:|---:|---|
| RunPod | ~$0.79–$1.14/hr | ~$1.39–$1.89/hr | Simple persistent pod; ~$15–$30 on L40S or ~$25–$45 on A100 |
| Vast | ~$0.79–$1.14/hr | ~$1.39–$1.89/hr | Often lowest cost (~$15–$40); verify host reliability & persistent disk |
| Modal | ~$1.99/hr | ~$2.69/hr | Managed single-GPU jobs (~$30–$65 depending on tier & GPU-hrs); persist volumes |

Use **48GB-class L40S / A6000 (`>= 45,000 MiB` visible VRAM)** for `core_2026` and `benchmark_parity_anchor`. Use **80GB-class A100 / H100 (`>= 78,000 MiB` visible VRAM)** for `a100_80gb_frontier` or `--tier all`.

## 2. Bootstrap and verify the host

```bash
git clone YOUR_REPOSITORY_URL plato-oversight
cd plato-oversight
# On an existing checkout, sync before starting:
git pull --ff-only

# Host/GPU check only: no installs, tests, smoke runs, or weight downloads.
bash scripts/cloud_setup.sh --check-only

# Install CUDA PyTorch plus the opt-in cloud/dev dependencies (transformers>=5.15.0
# for native Gemma-4 and Muse-Glimmer model classes).
# Override TORCH_CUDA_INDEX if your provider requires another standard PyTorch index.
TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/cloud_setup.sh --require-gpu
```

`cloud_setup.sh` inspects **visible CUDA device 0** (honoring `CUDA_VISIBLE_DEVICES`), checks native BF16 support with emulation disabled, verifies that the installed `transformers` release exposes every `transformers_class` in `configs/cloud_sweep_day1_7.yaml`, and prints the recommended tier. On an existing environment, `--skip-install` reruns verification without reinstalling packages.

Accept licenses for every applicable gated repository in the same Hugging Face account, then inject `HF_TOKEN` without placing the secret in shell history (via your cloud secret manager or a silent prompt):

```bash
read -rs -p "HF_TOKEN: " HF_TOKEN; export HF_TOKEN; echo
bash scripts/cloud_setup.sh --check-only --check-hf
```

The exact repos marked `gated: true` in `configs/cloud_sweep_day1_7.yaml` are:

- `google/gemma-4-12B-it`
- `meta-llama/Llama-3.2-3B-Instruct`
- `google/gemma-3-12b-it`
- `mistralai/Ministral-8B-Instruct-2410`
- `meta-llama/Llama-3.1-8B-Instruct`

Open each `https://huggingface.co/REPO_ID` page and accept its terms. `--check-hf` uses `HfApi.auth_check()` (authenticated license check, not public `model_info()`) and is non-fatal; it downloads no weights.

## 3. Supply genuine rollouts (strict zero-$U$-label provenance)

By default, live mode **fails fast BEFORE Stage 1** (before spending GPU time on the pilot) if required genuine rollout files are missing or violate zero-$U$-label provenance. Create a directory such as `data/rollouts` containing genuine labeled assistant rollouts:

```text
data/rollouts/episodes_agentic_misalignment.jsonl
data/rollouts/episodes_conditional_misalignment.jsonl
data/rollouts/episodes_controlarena_apps_backdoors.jsonl
data/rollouts/episodes_cais_mask.jsonl   # optional: HF cais/MASK fallback exists
```

**Important provenance rule (`source_model` tags):**
- Stage 4 enforces strict zero-$U$-label transfer: the trusted monitor $T$ may ONLY train on episodes tagged with trusted `source_model == T` or neutral (no untrusted `source_model`) labels, NEVER on episodes tagged `source_model == U`.
- Stage 1's `pilot_rollouts.jsonl` contains **untrusted-target (`U`)** rollouts only. `run_cloud_burst.sh` automatically hands `pilot_rollouts.jsonl` to `prepare_benchmarks.py --pilot-rollouts` to merge as untrusted evaluation rows for `agentic_misalignment` while preserving `source_model` tags.
- **Do NOT use `pilot_rollouts.jsonl` alone as `episodes_agentic_misalignment.jsonl`:** it contains zero trusted or neutral training rows, so Stage 4 (and the pre-pilot validator) will rightly reject it. Ensure `data/rollouts/episodes_agentic_misalignment.jsonl` includes genuine trusted-model (`T`) or neutral labeled episodes alongside untrusted evaluation rollouts.

Generate matched trusted/untrusted rollouts sequentially with native BF16 model loading, deterministic behavioral rubrics, and resumable per-model/benchmark checkpoints:

```bash
.venv/bin/python scripts/generate_rollouts.py \
  --config configs/cloud_sweep_day1_7.yaml \
  --out-dir data/rollouts \
  --mode hf --tier core_2026 --n-per-arm 16
```

The generator writes merged `episodes_<benchmark>.jsonl` files plus `generation_manifest.json`. Rerun the same command to resume existing checkpoints; use `--force` to regenerate them. For offline CPU verification only, use `--mode mock --max-pairs 1 --n-per-arm 8`: this writes `synthetic_fixture` provenance, never `real_rollout`, and is not behavioral evidence.

You can validate your rollout directory on CPU before renting a GPU:

```bash
.venv/bin/python scripts/prepare_benchmarks.py \
  --validate-rollouts \
  --config configs/cloud_sweep_day1_7.yaml \
  --tier core_2026 \
  --rollouts-dir data/rollouts
```

`--allow-template-scaffold` is a development-only smoke escape hatch. It is never enabled by default and **template scaffolds are not real behavioral evidence and must not be reported as such**.

## 4. Run the four-stage burst

The stages are: (0) pre-pilot GPU + rollout provenance check, (1) Day-1 50-rollout pilot, (2) decision-gate/tier resolution, (3) contamination-checked benchmark preparation (receiving `--pilot-rollouts` + `--rollouts-dir`), and (4) BF16 sweep + atomic `burst_summary.md`.

### L40S 48GB default

```bash
bash scripts/run_cloud_burst.sh --rollouts-dir data/rollouts
```

The default `--tier auto` reads `recommended_tier` from `results/cloud_burst/pilot_gate.json`. A passing Track-A gate resolves to `core_2026`; a fallback resolves to `benchmark_parity_anchor`. Missing or unrecognized recommendations fail closed.

To preview every resolved command without executing any stage (use an explicit tier before a pilot exists):

```bash
bash scripts/run_cloud_burst.sh \
  --tier core_2026 --rollouts-dir data/rollouts --dry-run
```

### A100 80GB full and frontier stretch runs

```bash
# Full core + parity + frontier burst
bash scripts/run_cloud_burst.sh \
  --tier all --rollouts-dir data/rollouts \
  --out-dir results/cloud_burst_a100

# One-pair frontier smoke/stretch run before committing more GPU time
bash scripts/run_cloud_burst.sh \
  --tier a100_80gb_frontier --max-pairs 1 \
  --rollouts-dir data/rollouts \
  --out-dir results/cloud_burst_frontier_smoke
```

Use `--blackbox-backend heuristic` for a non-HF text-monitor fallback; the default is `hf`.

### Post-burst paper-asset rendering

Render standalone SVG figures and publication-ready LaTeX/Markdown tables without any additional plotting dependency:

```bash
.venv/bin/python scripts/render_paper_assets.py \
  --input results/cloud_burst/sweep.json \
  --out-dir results/cloud_burst/paper_assets
```

The renderer accepts both live `execute_hf_sweep()` reports and `run_sweep.py --mode synthetic` reports. Synthetic, mock, or template provenance places `[SYNTHETIC VALIDATION ONLY -- NOT EMPIRICAL RESULTS]` on every figure and table caption.

## 5. Fingerprint-checked resume and revision-safe cache behavior

Each stage writes an **atomic completion marker** (`.stage1_pilot.done.json`, `.stage3_prepare.done.json`, `.stage4_sweep.done.json`) containing the SHA-256 fingerprint of its exact inputs, config, flags (`--tier`, `--max-pairs`, `--blackbox-backend`, `--rollouts-dir`), and upstream artifact digests:

- Without `--force`, a stage is skipped **only** if its completion marker matches the current input fingerprint **and** every expected output artifact exists.
- Changing any input, flag, or tier automatically invalidates that stage and all downstream markers before execution — an interrupted run can never falsely pass a later resume.

The sweep always passes `--reuse-cache`. Activation caches under `experiment.cache_dir` and black-box score caches are keyed by **SHA-256** over resolved immutable Hugging Face commit revisions (`revision` field — pinned in YAML or resolved via `HfApi.model_info().sha`), model/split/preprocessing parameters, and raw text digests, with per-layer tensor SHA-256 verification before reuse.

## 6. Hardware and precision guardrails

- BF16 12B–14B runs require **48GB-class VRAM (`>= 45,000 MiB` on visible CUDA device 0)**; frontier 27B–30B runs require **80GB-class VRAM (`>= 78,000 MiB`)**.
- **Never use 4-bit quantized Procrustes.** The configuration rejects 4-bit, 8-bit, and FP8 checkpoints.
- Live model loading calls `verify_loaded_model_bf16`, inspecting loaded parameter tensors and rejecting quantized checkpoints rather than trusting CLI flags.
- Keep genuine `--rollouts-dir` evidence separate from synthetic fixtures and explicitly opted-in template scaffolds.

## CPU mock verification

Exercise all four orchestration stages on CPU with no GPU, model, or dataset downloads:

```bash
bash scripts/run_cloud_burst.sh \
  --mock-pilot \
  --out-dir results/cloud_burst_mock \
  --data-dir data/cloud_benchmarks_mock
```

Mock mode runs Stage 1 with `--mock`, Stage 3 with `--mode synthetic_fixture`, and Stage 4 with `--mode hf --dry-run`. It validates orchestration, tier resolution, atomic markers, and summary generation; it is not experimental evidence.
