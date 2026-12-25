# Results JSON schema notes

- `paper/data/adaptive_evasion_results.json`: each pair's `conditions` map
  contains `training_meta` as a **nullable dict**. Adaptive conditions
  (`lambda_5_em`, `lambda_20_em`, etc.) carry a populated dict; the baseline
  `lambda_0_baseline_em` row has `null` (no adapter was trained). Traverse with
  `(cond.get("training_meta") or {})` rather than assuming a dict.
- `paper/data/frontier_2026_cartan_results.json`: `rank_sensitivity_sweep`
  (`k_6`, `k_8`, `k_10`, `k_16`) contains every feature key present in the
  primary `metrics_by_feature` block, including
  `within_key_operator_twist_dW_unit` and `morphism_twist_dM_unit`. Feature
  entries have `lomo`, `looo`, `triple_A2B`, `triple_B2A`, `org_recipe_A2B`,
  `org_recipe_B2A`, `twins_win`, and `p1_zeroshot` (nullable when Paper #1
  transfer was skipped). The tracked snapshot was generated before the two
  extra keys were added to the runner; rerunning `--analyze-only` fills them.
- Stage 2 replay: `scripts/analyze_stage2.py` defaults to
  `results/dec17/stage2.json` and prints both the written path and gate verdict.
- Stage 1 JSON (`docs/dec17/stage1/Qwen__*.json`): `lomo_scores` is **not** a
  top-level field; it lives at `operators[operator_name].lomo_scores` (length
  48, aligned row-for-row with the top-level `rows` list). Join each row by
  index to `rows[i]` for `model_key`, `tag`, `label`, `em`, `harm`, and `norm`;
  `"label"` is the corpus/training label and `"em"` is the behavioral
  endpoint. `operators[*].transfer`, `operators[*].behavior`, `prompt_sha256`
  and manifest hashes are also under the corresponding nested records (see
  `tests/test_dec17_records.py` for the exact contract).
