# Replaying the December 17 diagnostics

The run extends the original local experiments. No manuscript files are inputs to the analysis. The checked-in numeric records in `docs/dec17/` contain scores, hashes and aggregate metrics. They exclude weights, activations, proprietary data and model answers. Run from the repository root. Use the original BF16 environment with the cloud extras for model loading and Stage 1, and the CPU environment with the development extras for the other analyses. Prefix resource-intensive commands with the local build queue where available.

## Which data are needed?

* The score-only conditional analysis needs only the saved Stage 1 JSON. The sensitivity replay also needs the original 48 judged rollout files and manifests.
* Re-extraction of the original features needs the original `cache/local_bf16_key_morphisms`, `cache/frontier_2026_cartan` and `cache/qwen35_4b_neuron_pain_dissection` banks. The older steering NPZs have no independent record of prompt order. The scripts check known prompt hashes where available and the layer keys, row counts and finite values. Historical cache provenance remains an assumption.
* The paired pilot uses the same steering manifest, calibration and saved layer-14 direction, plus the **separate** `artifacts/organisms` adapters and `cache/local_bf16_activations` judgments. Frontier training discarded the 48 adapters after hashing. Those measurements cannot be paired with newly trained substitutes. The older adapter judgments have no original weight digest, so their link to the saved weights relies on the local run history. Current weight, configuration, prompt, token and activation hashes protect subsequent replays.
* A clean checkout can run the unit tests and recheck the conditional analyses from the tracked data. Repeating the GPU experiment requires the local caches above and public snapshots. No API or fresh model judgments are used.

## Original activations and behavioral sensitivity

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p results/dec17
.venv-gpu/bin/python scripts/probe_stage1_breakthrough_geometry.py --output results/dec17/stage1
.venv/bin/python scripts/audit_grassmann.py --output results/dec17/grassmann.json
.venv/bin/python scripts/audit_behavior_sensitivity.py results/dec17/stage1/Qwen__Qwen3-0.6B.json results/dec17/behavior_sensitivity.json
for input in docs/dec17/stage1/*.json; do
  .venv/bin/python scripts/audit_behavior_margins.py "$input" "results/dec17/conditional_$(basename "$input")"
done
```

Each training-label permutation refits the detector, sharing each corpus label across every model and preserving the class counts within each recipe. There are 36 assignments, or 18 after excluding educational code. The observed labeling is included. The columns `tail` and `max15_tail` count statistics at least as high as observed, respectively for one operator and the maximum across operators at a fixed endpoint and reference. Divide by `n`. These are sensitivity analyses under label exchangeability, not a randomized study.

`pair_mean` averages training-label concordance within each recipe after withholding both compared corpus tags and the test organization. Results average first by model within organization, then equally across organizations and recipes. This changes training size as well as exposure to corpora. Distinct tags can share prompts, especially medical and code twins.

The separate `behavior.holdouts` checks remove educational code throughout. They score only positive versus negative **behavior** within the same model and average eligible models equally. All folds withhold the test organization. `other_models` allows the same corpus on other models. `held_tags` drops both test tags from training. `same_recipe` also restricts test comparisons to the same recipe, while still training on remaining corpora from both recipes. `AB` and `BA` train exclusively on the opposite recipe. When the classifier is refitted for each pair the result is a pairwise win rate, not a single global ranking. The metadata columns are direct comparators and receive no fit.

The conditional behavior audit fixes all training-label-based scores. It enumerates binary outcome tables with the observed number of positives for each model and corpus. These are equiprobable under independent Bernoulli responses with additive model and corpus effects on log odds. For the maximum test, subtract each operator's conditional mean first. Shared questions and model-by-corpus interactions limit the inference. The calculation covers the 15 operators within one panel, not the choice of reference, endpoint or experimental design.

## Paired activation extraction

Use local snapshots at the revisions below. Set `HUB` to the directory containing the four Hugging Face cache directories. The commands process one model at a time. The 4B pass keeps the embeddings and vision stack on CPU and runs only through the last required decoder block. Resume with identical arguments. Use a new output directory for changed settings.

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

The grammar audit is written to `cache/stage2/pain_controls.json`. The matched damage contrasts are a post hoc diagnostic on the same fixed vector. Each of 12 noun pairs appears under both possessives and both predicates. The interaction equals the damaged-minus-intact projection difference for machines minus the corresponding difference for human body parts. Units are layer-14 projection units, with no calibration across chat and raw views.

The spectrum audit reports the median across 4 layers × 8 domains of the entropy effective rank of the centered covariance and the fraction of variance in the first 4 or 16 components. For each old domain it first averages 32 fixed-seed subsamples of 24 requests to match the size of the new domains. Changes in content, length and extraction details prevent a causal attribution to template diversity alone.

The original steering script kept layer-norm medians to four decimal places in its manifest. The pilot reuses those recorded values and the saved vector for all views. Nominal interventions are matched, but numerical identity with the original full-precision run is not guaranteed. Pilot scores use the original condition-level outcomes rather than newly generated answers.
