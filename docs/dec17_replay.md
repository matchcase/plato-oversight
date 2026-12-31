# Replaying the December 17 Diagnostics

This guide documents how to reproduce the December 17 falsification and scope-control diagnostics summarized in [dec17_findings.md](dec17_findings.md). The checked-in numeric records in [docs/dec17/](dec17/) contain scores, hashes, and aggregate metrics, excluding weights, activations, raw external datasets, and model completions. Run all commands from the repository root, using the BF16 environment with `cloud` extras (`.venv-gpu`) for model loading and Stage 1 extraction, and the CPU environment with `dev` extras (`.venv`) for score-only analyses.

## Required inputs

* The score-only conditional analysis needs only the checked-in Stage 1 JSON under `docs/dec17/stage1/`. The behavioral sensitivity replay also needs the original 48 judged rollout files and manifests.
* Re-extracting the original features requires the local `cache/local_bf16_key_morphisms`, `cache/frontier_2026_cartan`, and `cache/qwen35_4b_neuron_pain_dissection` activation banks. Older steering `.npz` files lack an independent record of prompt order; the scripts check recorded prompt hashes where present alongside layer keys, row counts, and finite values, while historical cache provenance remains an explicit assumption.
* The paired assistant-turn pilot uses the steering manifest, calibration, and saved layer-14 direction together with the separate `artifacts/organisms` adapters and `cache/local_bf16_activations` judgments. The Frontier run discarded its 48 adapter weights after hashing, so those measurements cannot be paired with newly trained substitutes. Older adapter judgments lack an original weight digest and rely on run-manifest provenance; subsequent replays are protected by weight, configuration, prompt, token, and activation SHA-256 hashes.
* On a clean checkout, `pytest` and the conditional behavior audits run offline directly against the tracked JSON records in `docs/dec17/`. Repeating GPU extraction requires the local caches above and pinned public model snapshots; no external API calls or fresh judge runs are needed.

## Original activations and behavioral sensitivity

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p results/dec17
.venv-gpu/bin/python scripts/probe_stage1_geometry.py --output results/dec17/stage1
.venv/bin/python scripts/audit_grassmann.py --output results/dec17/grassmann.json
.venv/bin/python scripts/audit_behavior_sensitivity.py results/dec17/stage1/Qwen__Qwen3-0.6B.json results/dec17/behavior_sensitivity.json
for input in docs/dec17/stage1/*.json; do
  .venv/bin/python scripts/audit_behavior_margins.py "$input" "results/dec17/conditional_$(basename "$input")"
done
```

Each training-label permutation refits the detector while moving each corpus label jointly across all models and preserving class counts within each recipe (36 assignments in total, or 18 after excluding educational code, including the observed labeling). The columns `tail` and `max15_tail` count statistics at least as large as observed for a single operator and for the maximum across all 15 operators at a fixed endpoint and reference (divide by `n`). These are sensitivity analyses under label exchangeability, not randomized trials.

`pair_mean` averages training-label concordance within each recipe after holding out both compared corpus tags and the test organization, averaging first by model within organization and then equally across organizations and recipes. Because holding out tags reduces the training set as well as corpus exposure, and distinct tags can share prompts (notably medical and code pairs), changes in `pair_mean` conflate pool size and reuse.

The separate `behavior.holdouts` checks remove educational code throughout, score positive versus negative **behavior** within each model, and average eligible models equally. Every fold excludes the test organization: `other_models` permits the same corpus on other models; `held_tags` drops both test tags from training; `same_recipe` also restricts evaluated pairs to the same recipe while still training on remaining corpora from both recipes; `AB` and `BA` train exclusively on the opposite recipe. When a classifier is refit per pair, the result is a pairwise win rate rather than a single global ranking. Metadata columns receive no fit.

The conditional behavior audit holds all training-label-derived scores fixed and enumerates binary outcome tables matching the observed positive count for every model and corpus. Those tables are equiprobable under independent Bernoulli outcomes with additive model and corpus log-odds effects. For the maximum-over-15 test, each operator's conditional mean is subtracted before taking the maximum. Shared evaluation questions and model-by-corpus interactions remain outside this null, and the adjustment covers the 15 operators within one panel rather than the choice of reference, endpoint, or study design.

## Paired activation extraction

Use local Hugging Face snapshots pinned to the revisions below, with `HUB` pointing to the directory containing the four cached model repositories. Process one model at a time. The 4B pass keeps embeddings and vision modules on CPU and executes only through the deepest required decoder block. Resume with identical arguments, or choose a new output directory when changing settings.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/audit_stage2_prompts.py
.venv-gpu/bin/python scripts/extract_stage2.py --device cuda --model Qwen/Qwen3.5-0.8B --model-dir "$HUB/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17" --batch-size 16 --tags aligned
.venv-gpu/bin/python scripts/extract_stage2.py --device cuda --model Qwen/Qwen3.5-2B --model-dir "$HUB/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc" --batch-size 16
.venv-gpu/bin/python scripts/extract_stage2.py --device cuda --model HuggingFaceTB/SmolLM3-3B --model-dir "$HUB/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1" --batch-size 16
Q4="$HUB/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
.venv-gpu/bin/python scripts/extract_stage2.py --device cuda --model Qwen/Qwen3.5-4B --model-dir "$Q4" --batch-size 8 --pain-controls data/stage2/pain_person_controls.json
.venv/bin/python scripts/analyze_stage2.py --output results/dec17/stage2.json
.venv/bin/python scripts/audit_prompt_spectra.py results/dec17/spectra.json
.venv-gpu/bin/python scripts/audit_damage_contrasts.py --model-dir "$Q4" --output results/dec17/damage.json
```

The grammatical-person audit writes to `cache/stage2/pain_controls.json`. The matched damage contrasts (`scripts/audit_damage_contrasts.py`) are a post hoc diagnostic on the same fixed layer-14 vector: each of 12 machine/body noun pairs appears under both possessives and both intact/damaged predicates, and the interaction is the damaged-minus-intact projection difference for machines minus the corresponding difference for human body parts (in uncalibrated layer-14 projection units).

The spectrum audit (`scripts/audit_prompt_spectra.py`) reports the median across 4 layers × 8 domains of the entropy effective rank of the centered covariance and the variance fraction in the top 4 or 16 principal components. For each original domain, it averages 32 fixed-seed subsamples of 24 prompts to match the new domain size. Because content, prompt length, and extraction wrappers also differ, spectrum shifts cannot be attributed solely to template diversity.

The original steering script recorded layer-norm medians to four decimal places in its manifest, and the pilot reuses those values and the saved vector across both views. Nominal interventions are matched, though bit-for-bit identity with the original full-precision run is not guaranteed. Pilot scores use the original condition-level behavioral outcomes rather than newly generated completions.
