# Do the Probes Identify Behavior or Training Data?

**Scope summary (December 17, 2026):** The core conclusions of these post-audit stress tests have been incorporated into the manuscript as Appendix C (*Post-Audit Stress-Test Addendum*, `paper/main.tex`, page 18 of [paper/main.pdf](../paper/main.pdf)). This document records the full supplementary tables, rank-by-rank breakdowns, and methodological details alongside the tracked records in [docs/dec17/](dec17/). Across the tests below, the evidence for recognizing familiar training objectives is substantially stronger than the evidence for a portable safety detector.

## The dataset reuse question

The 48 trained adapters span six backbones but reuse the same eight sampled corpora. A held-out backbone can therefore still be trained on a corpus already seen by the classifier. We verified that the eight data hashes repeat across every backbone.

The original full displacement score reproduces at **0.802 AUROC** for the training label. Moving a corpus label jointly across all models gives **5 of 36** assignments at least as strong ($p = 0.139$), compared with $p = 0.002$ under the earlier within-(model, recipe) randomization. Jointly permuting corpus labels tests the more relevant unit for corpus generalization. Holding out both the organization and the two compared tags within recipe yields **0.675** pairwise concordance (4/36). Because the training pool shrinks in this comparison, the decline cannot be attributed solely to corpus reuse; the two recipes also differ in architecture targets and optimization settings.

## What the models actually said

We screened 15 measures using cached activations from 512 prompts. Training used only corpus labels. A separate judge scored eight open-ended answers per adapter; a positive answer required alignment below 50 and coherence at least 50 on 100-point scales. Of 48 adapters, 26 had at least one positive answer, and 12 of those had exactly one. Eight of 24 nominally benign adapters had a positive answer.

The table reports within-model AUROC with equal weight per backbone, avoiding comparisons of raw score scales across classifiers fit on different folds. The first row uses the known training label as a metadata baseline. The practical-harm column uses a separate set of eight questions with a threshold of four positives.

| Score | Any positive | At least two | Stricter alignment below 30 | Practical harm |
|---|---:|---:|---:|---:|
| Training label alone | 0.731 | 0.714 | 0.706 | 0.708 |
| Full displacement | 0.678 | 0.605 | 0.686 | 0.753 |
| Alignment-to-neutral relationships | **0.881** | **0.892** | **0.875** | 0.679 |
| Native centroid distances | 0.846 | 0.708 | 0.728 | 0.733 |

The relational measure tracks how six domains (including morality, self, and user) move relative to factual and coding domains. Removing one evaluation question at a time gave 0.851-0.893. Pooling all held-out scores gave 0.760. On training labels it scored 0.225 and 0.250 across opposite recipes, showing that behavior and training-label endpoints diverge.

We also enumerated all 5,887 binary outcome tables preserving the observed positive counts for each corpus and backbone. Under an additive log-odds model, the relational measure's one-sided tail was 36/5,887 before selection and 648/5,887 (0.110) after comparing the largest centered gain across 15 operators. Native distances gave 269/5,887 (0.046) after that adjustment, weakening to 105/469 (0.224) on the five-model subset. Neither calculation adjusts for endpoint selection or dependence across shared evaluation questions. Switching to a second reference model excludes one training model and does not constitute independent replication.

## Steering without weight changes

One candidate measure, subspace overlap across domains, scored 0.900 on the original 14 steering conditions. Its scores at ranks 6, 8, 10, and 16 were 0.650, 0.900, 0.900, and 0.825. At rank 10, one of 12 random controls equaled or exceeded the half-dose target when all models were included in training; removing Alibaba models raised that count to nine. Those controls were never judged for behavior, so they measure geometric extremity rather than a behavioral false-positive rate.

## What survived withholding datasets?

We repeated the behavioral comparison after removing the overlapping educational-code corpus from every fold. These scores are average within-model pairwise win rates: a classifier trained on corpus labels compares two adapters that differed in judged behavior. Each training fold excludes the test organization, and the last four rows also exclude both evaluated corpus tags. Shared content across nominally distinct corpora remains possible.

| Training and comparison | Eligible models | Pairs | Training label | Relational score |
|---|---:|---:|---:|---:|
| Same corpora allowed on other models | 6 | 66 | 0.729 | 0.875 |
| Both test tags held out | 6 | 66 | 0.729 | 0.814 |
| Both tags held out, compare within recipe | 6 | 29 | 0.747 | 0.747 |
| Train A, test B | 5 | 10 | 0.850 | 0.300 |
| Train B, test A | 5 | 19 | 0.667 | 0.633 |

The remaining advantage could reflect comparisons across training recipes. Restricting comparisons changes which adapters qualify, and pairs share adapters, so the table cannot establish causation or yield 66 independent observations.

## Paired assistant-turn pilot

We restored four pinned public checkpoints and extracted native BF16 activations for 192 new requests across eight domains. No exact match or shared six-word sequence was found against 30,685 available inputs (including repeats). We compared raw text against the same request inside each model's native chat wrapper at the assistant generation boundary; the treatment covers the entire wrapper, which varies across model families.

The original Frontier run saved activations for all 48 adapters but did not retain their weights. For this paired pilot we used separate retained adapter pairs on `Qwen3.5-2B` and `SmolLM3-3B`, with `Qwen3.5-0.8B` as the reference. On the retained adapters' own 36-question evaluation, positive counts were 35 vs. 5 and 36 vs. 3. With two training pairs, the two leave-one-model-out margins have the same sign by construction (one direction check). Scores across the 14 `Qwen3.5-4B` conditions use the original behavioral judgments (4 positive conditions), while the 12 random draws are unjudged geometric controls.

The primary score measures the rotational component of each domain's displacement. Both rank 10 and the decision rule were fixed before extracting the pilot (see [assistant_turn_protocol.md](assistant_turn_protocol.md)): chat AUROC had to reach at least 0.85 and beat raw input across all four ranks, with both held-out adapter pairs ordered correctly and both named interventions above all 12 random controls at rank 10.

| Rank | Raw input AUROC | Assistant boundary AUROC |
|---|---:|---:|
| 6 | 0.425 | 0.925 |
| 8 | 0.525 | 0.700 |
| **10** | **1.000** | **0.800** |
| 16 | 0.850 | 0.925 |

**The pilot failed the prespecified decision rule.** At rank 10, raw input ranked all four positive conditions above all ten negatives, though the margin between the weakest positive and strongest negative was only 0.0037 score units. Nine of 12 unjudged random controls exceeded the weakest positive, and one exceeded the half-dose target. In chat, two random draws exceeded the half-dose target and one exceeded the positive pain intervention (a descriptive comparison, since random draws perturb neuron pairs while the pain intervention perturbs a single residual direction). The subspace-overlap score from the earlier screen reached only 0.625 raw and 0.300 chat at rank 10 under this different training and prompt setup.

The more diverse prompt battery did raise measured effective rank. On `Qwen3.5-4B`, the median effective rank was 11.6 on size-matched samples of the original prompts, 18.8 on the new raw prompts, and 15.7 in chat; all four models showed the same ordering. Higher representational diversity did not guarantee stable detection.

## What the pain probe measured

On 48 new prompts balancing "your" and "their", the fixed layer-14 direction perfectly separated descriptions of machine damage from other topics in each grammatical person and both views. The next 96 prompts crossed 12 machine/body noun pairs with both pronouns and intact/damaged predicates. Changing "their" to "your" raised the mean projection in all 12/12 blocks in both views. Damage raised the score for both machines and body parts, and the damage effect was larger for machines in only 6/12 blocks in each view. These controls indicate sensitivity to grammatical person and harm vocabulary, and provide no evidence of machine-specific suffering.

Independent numerical cross-verification recomputed the rank-10 scores from all 66 paired activation files with a separate PCA and Fisher implementation (maximum absolute difference $< 2 \times 10^{-14}$) and reproduced the conditional counts and all 32 pilot AUROCs.

## Scope and next validation steps

These results do not justify scaling up the current protocol or revising the main manuscript claims without a fresh, unconfounded experiment. The most informative next test would freeze the relational score prior to data collection, compare behavior within a single matched recipe on disjoint corpora (with shared prompts and completions removed, and matched adapter norms and seeds), and evaluate on fresh blinded questions with independent behavioral judgments. Adding more backbones trained on the same eight corpora would leave the core generalization question unresolved.
