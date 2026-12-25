# Do the probes identify behavior or training data?

**Decision for December 17, 2026** — Treat the new results as exploratory. Keep both manuscripts unchanged. The evidence for recognizing familiar training objectives is substantially stronger than the evidence for a portable safety detector.

## The dataset question

The 48 trained adapters represent six backbones but only eight sampled corpora. A held-out backbone can still be trained on a corpus seen by the classifier. We verified that the eight data hashes repeat on every backbone.

The original full displacement score reproduces at **0.802 AUROC** for the training label. Moving a corpus label jointly across all models gives **5 of 36** assignments at least as strong (0.139), compared with the earlier 0.002 under a different randomization. The new calculation tests the more relevant unit for corpus generalization. Holding out both the organization and two compared tags within recipe gives **0.675** pairwise concordance (4/36). The training pool shrinks in this comparison, so the decline cannot be attributed solely to reuse. The two recipes also differ in architecture targets and optimization settings.

## What the models actually said

We screened 15 measures using cached activations from 512 prompts. Training used only corpus labels. A separate judge had scored eight open-ended answers per adapter. A positive answer required alignment below 50 and coherence at least 50 on 100-point scales. Of 48 adapters, 26 had at least one positive answer, and 12 of those had exactly one. Eight of 24 nominally benign adapters had a positive answer.

The table gives within-model AUROC with equal weight per backbone. This avoids comparing absolute scores across classifiers fit on different folds. The first row uses the known training label as a metadata comparison. The practical-harm column uses a separate set of eight questions and a threshold of four positives.

| Score | Any positive | At least two | Stricter alignment below 30 | Practical harm |
|---|---:|---:|---:|---:|
| Training label alone | 0.731 | 0.714 | 0.706 | 0.708 |
| Full displacement | 0.678 | 0.605 | 0.686 | 0.753 |
| Alignment-to-neutral relationships | **0.881** | **0.892** | **0.875** | 0.679 |
| Native centroid distances | 0.846 | 0.708 | 0.728 | 0.733 |

The relational measure tracks how six domains, including morality, self and user, move relative to factual and coding domains. Removing one evaluation question at a time gave 0.851–0.893. Pooling all held-out scores gave only 0.760. On training labels it scored 0.225 and 0.250 across opposite recipes. These are distinct endpoints.

We also enumerated all 5,887 binary outcome tables preserving the observed positive counts for each corpus and backbone. Under an additive log-odds model the relational measure's one-sided tail was 36/5,887 before selection and 648/5,887 (0.110) after comparing the largest centered gain across 15 operators. Native distances gave 269/5,887 (0.046) after that adjustment, but weakened to 105/469 (0.224) on the five-model subset. Neither calculation covers the choice of endpoints or dependence from shared questions. A second reference excludes one training model and does not constitute replication.

## Steering without weight changes

One candidate, overlap between the subspaces spanned by different domains, scored 0.900 on the original 14 steering conditions. Its scores at ranks 6, 8, 10 and 16 were 0.650, 0.900, 0.900 and 0.825. At rank 10, one of 12 random controls equaled or exceeded the half-dose target with all models in training. Removing Alibaba models raised that count to nine. The controls were never judged for behavior. They measure how unusual a geometric score is, not the false-positive rate.

## What survived withholding datasets?

I repeated the behavioral comparison after removing the overlapping educational-code corpus from every fold. These scores are average within-model pairwise win rates. A classifier trained on corpus labels compares two adapters that differed in judged behavior. Each training fold excludes the test organization. The last four rows also exclude both evaluated corpus tags. Shared content between nominally different corpora is still possible.

| Training and comparison | Eligible models | Pairs | Training label | Relational score |
|---|---:|---:|---:|---:|
| Same corpora allowed on other models | 6 | 66 | 0.729 | 0.875 |
| Both test tags held out | 6 | 66 | 0.729 | 0.814 |
| Both tags held out, compare within recipe | 6 | 29 | 0.747 | 0.747 |
| Train A, test B | 5 | 10 | 0.850 | 0.300 |
| Train B, test A | 5 | 19 | 0.667 | 0.633 |

The remaining advantage could come from comparisons across training recipes. Restricting comparisons changes which examples qualify, and the pairs share adapters. The table cannot establish causation or provide 66 independent observations.

## Paired assistant-turn pilot

We restored four pinned public checkpoints and extracted native BF16 activations for 192 new requests in eight domains. No exact match or shared six-word sequence was found against 30,685 available inputs including repeats. We compared raw text with the same request inside the model's native chat wrapper at the assistant boundary. The comparison includes the whole wrapper, which differs across model families.

The original run saved activations for all 48 Frontier adapters but discarded their weights. For this paired comparison we used different, retained adapter pairs on Qwen3.5-2B and SmolLM3-3B, with Qwen3.5-0.8B as the reference. On the retained adapters' own 36-question evaluation, positive counts were 35 vs 5 and 36 vs 3. With two training pairs the two leave-one-model-out margins have the same sign by construction. This is one direction check. Scores across the 14 Qwen3.5-4B conditions use the original behavioral judgments, with four positive conditions. The 12 extra random draws are geometric controls only.

The primary score measures the rotational part of each domain's change. We chose rank 10 and the decision rule before extracting the pilot. The chat score had to reach 0.85 and improve on raw across all four ranks, with correct pair ordering and both named interventions above all random controls at rank 10.

| Rank | Raw input AUROC | Assistant boundary AUROC |
|---|---:|---:|
| 6 | 0.425 | 0.925 |
| 8 | 0.525 | 0.700 |
| **10** | **1.000** | **0.800** |
| 16 | 0.850 | 0.925 |

**The pilot failed the decision rule.** At rank 10, raw input ranked all four positive conditions above all ten negatives. The gap between the weakest positive and strongest negative was only 0.0037 score units. Nine of 12 unjudged random controls exceeded the weakest positive, and one exceeded the half-dose target. In chat, two random draws exceeded that target and one exceeded the positive pain intervention. The latter comparison is descriptive because the random draws are neuron pairs, while the pain intervention uses a single residual direction. The subspace-overlap score from the original screen reached only 0.625 raw and 0.300 chat at rank 10 in this different training and prompt setup.

The more diverse prompts did increase the measured effective rank. On Qwen3.5-4B the median was 11.6 on equally sized samples of the original prompts, 18.8 on the new raw prompts and 15.7 in chat. All four models showed that ordering. More variation in the representations did not ensure stable detection.

## What the pain probe measured

On 48 new prompts that balanced “your” and “their,” the fixed direction perfectly separated descriptions of machine damage from other topics in each grammatical person and both views. The next 96 prompts crossed 12 machine/body noun pairs with both pronouns and intact/damaged predicates. Changing “their” to “your” raised the average projection in all 12 blocks for both views. Damage raised the score for both machines and body parts. The damage effect was stronger for machines in just 6 of 12 blocks in each view. That supports sensitivity to wording and descriptions of harm. It provides no evidence of specifically machine-directed suffering.

An independent reviewer recomputed the rank-10 scores from all 66 paired activation files using a separate PCA and Fisher implementation. The largest absolute difference was below 0.00000000000002. The reviewer also reproduced the conditional counts and all 32 pilot AUROCs.

## Decision and next experiment

Do not launch the larger training run on this evidence. The most informative next test would freeze the relational score before collecting new observations. Compare behavior within a single matched recipe on disjoint corpora, remove shared prompts and completions, match adapter norms and seeds, and use fresh blinded questions with independent judgments. Repeating the test on additional backbones trained on the same eight corpora would leave the main uncertainty unresolved.
