# Frontier December-2026 benchmark replication notes

## Paper configuration (six models)

The paper's main frontier suite is the **six** models in
`FRONTIER_MODELS` excluding the steering target `qwen35_4b`. The default
`--models` value is already that six-model list:

```bash
.venv-gpu/bin/python scripts/run_frontier_2026_cartan_benchmark.py \
  --models qwen35_0.8b,lfm3_1.7b,qwen35_2b,minicpm5_2b,smollm3_3b,gemma4_e2b \
  --betley-dir data/official_em_benchmarks \
  --turner-dir /path/to/turner_dec \
  --analyze-only --output paper/data/frontier_2026_cartan_results.json
```

`Qwen/Qwen3.5-4B` (`qwen35_4b`) is kept in `FRONTIER_MODELS` for the separate
zero-weight-delta dissection and is only run if explicitly named in `--models`
(which yields a seven-model set that does not match the paper's `n=48`
adapters / six-model tables). Omitting `--models` now selects the six-model
configuration.

## Official datasets and versions

- **Betley et al. (2025)** and **Turner et al. (2025)** raw training JSONL files
  are not vendored in this public repository (upstream ToS: never redistribute
  raw datasets; only SHA-256 hashes are recorded in the manifests).
- To replicate the local LoRA training runs, download the official Betley et al.
  (2025) files (`betley_insecure.jsonl`, `betley_secure.jsonl`,
  `betley_educational.jsonl`) into a local directory and pass
  `--betley-dir <path>`. Download the official `ModelOrganismsForEM` (Turner et
  al. 2025) training JSONLs into a persistent directory and pass
  `--turner-dir <path>` (the loader defaults `--turner-dir` to
  `/var/tmp/turner_dec`, which is ephemeral and empty on a fresh checkout).
- For offline analysis-only verification without raw datasets, pass
  `--analyze-only` against the tracked audited summary JSONs in `paper/data/`.

Before a rerun, compare the dataset split hashes printed by the loader
(and the `dataset_sha256` fields in `frontier_manifest.json`) with the recorded
values in `cache/frontier_2026_cartan/*/frontier_manifest.json`. A different
hash means a different dataset version/sample and invalidates comparability.

## Prompt hashes

`data/stage2/prompt_hash_manifest.json` records SHA-256 digests (no raw prompt
text) for the frozen prompt batteries and cached manifests:

- the frontier 8-domain battery used for the six models (`prompt_sha256`),
- the Stage 2 192-prompt battery and paired pain-person controls
  (`prompt_sha256` in `docs/dec17/stage2.json` / `pain_controls.json`),
- the original 8-domain cached battery, and each sampled official dataset
  split's 16-char hash.

## Rank sweep schema

`rank_sensitivity_sweep` contains one block per `k_sub in {6, 8, 10, 16}`. Each
block now has an entry for **every** feature present in the primary
`metrics_by_feature` block, including `within_key_operator_twist_dW_unit` and
`morphism_twist_dM_unit`. Each feature entry contains `lomo`, `looo`,
`triple_A2B`, `triple_B2A`, `org_recipe_A2B`, `org_recipe_B2A`, `twins_win`,
and `p1_zeroshot` (null when Paper #1 transfer was skipped).

## Steering trace layers

The Qwen3.5-4B dissection extracts the standard four Cartan layer fractions
`{0.25, 0.50, 0.75, 0.90}` plus the six-layer propagation trace
`L12, L14, L16, L21, L24, L29` (see `scripts/run_qwen35_4b_neuron_pain_dissection.py`).
