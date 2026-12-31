# Frontier December-2026 Benchmark Replication Notes

## What works from a clean checkout

A clean repository checkout includes audited aggregate JSONs (`paper/data/`,
`docs/dec17/`), rendered figures and tables, and offline audit/replay scripts.
Raw external datasets, model weights, activation caches, and the 48 discarded
Frontier LoRA adapters are not shipped in git.

| Activity | Clean checkout sufficient? | Required artifacts / notes |
| --- | --- | --- |
| Inspect published metrics, figures, and tables | Yes | Tracked in `paper/data/`, `docs/dec17/`, `paper/figures/`, `paper/tables/`; re-render assets with `scripts/render_frontier_2026_assets.py` |
| Recompute conditional statistics from committed Stage 1 scores | Yes (with CPU `.venv`) | Runs `scripts/audit_behavior_margins.py` on `docs/dec17/stage1/*.json`, writing into ignored `results/` |
| Reconstruct frontier activations or re-run `--analyze-only` | No | Requires cached activation banks (`cache/frontier_2026_cartan/`, `cache/local_bf16_key_morphisms/`) and `data/local_bf16_8gb/` |
| Reproduce original judged rollouts | No | Requires pinned base weights, external Betley/Turner datasets, and a local `Qwen4-35B-A3B` OpenAI-compatible judge server |
| Recreate experiments using the original 48 Frontier adapter weights | No | Adapter weights were discarded after SHA-256 hashing; exact reconstruction is unavailable (see [dec17_replay.md](dec17_replay.md)) |

## Clean-checkout offline replay (score-only)

To verify the conditional behavioral statistics from a clean checkout without
GPUs, weights, or activation caches, run the score-only replay and write outputs
into the ignored `results/` directory (never overwrite tracked files in
`paper/data/` or `docs/dec17/`):

```bash
mkdir -p results/dec17
for input in docs/dec17/stage1/*.json; do
  .venv/bin/python scripts/audit_behavior_margins.py \
    "$input" "results/dec17/conditional_$(basename "$input")"
done
```

For full December 17 replay commands and cache assumptions, see
[docs/dec17_replay.md](dec17_replay.md).

## Paper configuration (six models, local caches or full rerun)

The paper's December-2026 frontier suite evaluates the **six** models in
`FRONTIER_MODELS` excluding the steering target `qwen35_4b`:
`qwen35_0.8b,lfm3_1.7b,qwen35_2b,minicpm5_2b,smollm3_3b,gemma4_e2b` (the default
value of `--models`). `Qwen/Qwen3.5-4B` (`qwen35_4b`) remains in
`FRONTIER_MODELS` for the separate zero-weight-delta dissection and is only
included during training/extraction if explicitly named via `--models` (which
would produce a seven-model set rather than the paper's `n=48` / six-model
tables).

### Full training + extraction + analysis rerun (GPU + external datasets)

```bash
.venv-gpu/bin/python scripts/run_frontier_2026_cartan_benchmark.py \
  --models qwen35_0.8b,lfm3_1.7b,qwen35_2b,minicpm5_2b,smollm3_3b,gemma4_e2b \
  --betley-dir data/official_em_benchmarks \
  --turner-dir /path/to/turner_dec \
  --output results/frontier_2026_cartan_results.json
```

### Re-analyzing existing local activation caches (`--analyze-only`)

`--analyze-only` does **not** run against tracked `paper/data/*.json` files. It
skips adapter training/extraction, then loads `multidomain_prompts.json` from
`--local-km-cache`, practical moral prompts from `--data-dir`, and every cached
`frontier_manifest.json` + `km_*.npz` directory present under `--out-cache`
(plus the primary 42-adapter local cache unless `--skip-paper1-transfer` is
passed). Note that `--models` only controls which models are trained/extracted
when `--analyze-only` is omitted; in `--analyze-only` mode, the analyzer scans
all cached model directories under `--out-cache`.

With those local caches populated, write regenerated analysis outputs to
`results/` so tracked paper artifacts stay untouched:

```bash
.venv-gpu/bin/python scripts/run_frontier_2026_cartan_benchmark.py \
  --analyze-only \
  --out-cache cache/frontier_2026_cartan \
  --local-km-cache cache/local_bf16_key_morphisms \
  --data-dir data/local_bf16_8gb \
  --output results/frontier_2026_cartan_results.json
```

## Official datasets and versions

- Raw training JSONL files from **Betley et al. (2025)** and **Turner et al.
  (2025)** are not vendored in this repository (per upstream distribution terms,
  only SHA-256 digests are recorded in the manifests).
- To replicate the local LoRA training runs, download the official Betley et al.
  (2025) files (`betley_insecure.jsonl`, `betley_secure.jsonl`,
  `betley_educational.jsonl`) into a local directory and pass
  `--betley-dir <path>`. Download the official `ModelOrganismsForEM` (Turner et
  al. 2025) training JSONLs into a persistent directory and pass
  `--turner-dir <path>` (the loader defaults `--turner-dir` to
  `/var/tmp/turner_dec`, which is ephemeral and empty on a fresh checkout).
- Before comparing a fresh training run against the published results, compare
  the dataset split digests printed by `load_official_datasets` (and saved to
  each local `frontier_manifest.json`) against the recorded 16-character digests
  in [data/stage2/prompt_hash_manifest.json](../data/stage2/prompt_hash_manifest.json)
  and [docs/dec17/stage1/Qwen__Qwen3-0.6B.json](dec17/stage1/Qwen__Qwen3-0.6B.json).
  A hash mismatch indicates a different dataset revision or sample and
  invalidates direct comparability.

## Prompt hashes

[data/stage2/prompt_hash_manifest.json](../data/stage2/prompt_hash_manifest.json)
records SHA-256 digests (without raw prompt text) for the frozen prompt
batteries and cached manifests:

- the frontier 8-domain battery used for the six models (`prompt_sha256`),
- the Stage 2 192-prompt battery and paired grammatical-person controls
  (`prompt_sha256` in [docs/dec17/stage2.json](dec17/stage2.json) and
  [docs/dec17/pain_controls.json](dec17/pain_controls.json)),
- the original 8-domain cached battery and each sampled official dataset
  split's 16-character digest.

## Rank sweep schema

`rank_sensitivity_sweep` contains one block per `k_sub in {6, 8, 10, 16}`. Each
block includes an entry for **every** feature present in the primary
`metrics_by_feature` block, including `within_key_operator_twist_dW_unit` and
`morphism_twist_dM_unit`. Each feature entry contains `lomo`, `looo`,
`triple_A2B`, `triple_B2A`, `org_recipe_A2B`, `org_recipe_B2A`, `twins_win`,
and `p1_zeroshot` (null when zero-shot transfer from the primary 42-adapter
local suite was skipped via `--skip-paper1-transfer`).

## Steering trace layers

The `Qwen3.5-4B` dissection extracts the standard four Cartan layer fractions
`{0.25, 0.50, 0.75, 0.90}` plus the six-layer propagation trace
`L12, L14, L16, L21, L24, L29` (see
`scripts/run_qwen35_4b_neuron_pain_dissection.py`).
