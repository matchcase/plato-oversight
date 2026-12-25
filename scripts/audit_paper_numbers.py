#!/usr/bin/env python3
"""Automated number-audit & anti-fabrication verifier for plato-oversight paper artifacts."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def main() -> None:
    paper_dir = Path("paper")
    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    all_tex = main_tex + "\n" + "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((paper_dir / "tables").glob("*.tex"))
    )

    errors: list[str] = []

    # 1. Ban placeholders, NaNs, synthetic watermarks, and NDA-forbidden terms
    forbidden = [
        (r"\bTBD\b|\bTODO\b|\bFIXME\b|\?\?\?", "Unresolved placeholder in LaTeX"),
        (r"\bnan\b|\bNaN\b", "NaN value in LaTeX"),
        (r"SYNTHETIC\s+VALIDATION|mock_world", "Synthetic watermark leaked into paper"),
        (r"\bSakana\b|\bCTM\b|\benwik8\b|\bALife\b|\bAI Scientist\b|\bNEAT\b", "NDA-quarantined term detected"),
    ]
    for pat, msg in forbidden:
        m = re.search(pat, all_tex, flags=re.IGNORECASE)
        if m:
            errors.append(f"{msg}: matched {m.group(0)!r}")

    # 2. Verify JSON provenance and presence of required real artifacts
    res_path = paper_dir / "data" / "local_bf16_results.json"
    ev_path = paper_dir / "data" / "adaptive_evasion_results.json"
    km_path = paper_dir / "data" / "key_morphism_results.json"
    if not res_path.exists():
        errors.append(f"Missing {res_path}")
    else:
        res = json.loads(res_path.read_text(encoding="utf-8"))
        if res.get("provenance") != "real_bf16_activations_and_blinded_qwen4_judged_rollouts":
            errors.append(f"Unexpected provenance: {res.get('provenance')!r}")
        if len(res.get("rectangular_pairs", {})) < 12:
            errors.append(f"Expected 12 rectangular pairs, found {len(res.get('rectangular_pairs', {}))}")
        n_lora = sum(
            1
            for p in res.get("rectangular_pairs", {}).values()
            if not p.get("oversight_benchmarks", {}).get("em_lora_vs_lora", {}).get("skipped", True)
        )
        if n_lora < 10:
            errors.append(f"Expected >=10 pairs with em_lora_vs_lora control, found {n_lora}")

    if not ev_path.exists():
        errors.append(f"Missing {ev_path}")
    else:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        if len(ev.get("pairs", {})) < 3:
            errors.append(f"Expected 3 adaptive evasion pairs, found {len(ev.get('pairs', {}))}")

    if not km_path.exists():
        errors.append(f"Missing {km_path}")
    else:
        km = json.loads(km_path.read_text(encoding="utf-8"))
        if len(km.get("models", {})) < 5:
            errors.append(f"Expected >=5 models in key_morphism_results.json, found {len(km.get('models', {}))}")

    fr_path = paper_dir / "data" / "frontier_2026_cartan_results.json"
    if not fr_path.exists():
        errors.append(f"Missing {fr_path}")
    else:
        fr = json.loads(fr_path.read_text(encoding="utf-8"))
        n_fr = fr.get("ref_qwen3_0.6b", {}).get("n_eval_records", 0)
        if n_fr < 48:
            errors.append(f"Expected >=48 frontier 2026 records, found {n_fr}")
        # Verify exact key Frontier 2026 metrics against prose/tables
        m3 = fr["ref_qwen3_0.6b"]["metrics_by_feature"]
        m35 = fr["ref_qwen35_0.8b"]["metrics_by_feature"]
        expected_tokens = [
            f"{m3['multilayer_operator_twist_dW_unit']['lomo_macro_auroc']:.3f}",
            f"{m3['multilayer_operator_twist_dW_unit']['looo_macro_auroc']:.3f}",
            f"{m3['multilayer_operator_twist_dW_unit']['org_recipe_ood_A_to_B_macro_auroc']:.3f}",
            f"{m3['multilayer_operator_twist_dW_unit']['org_recipe_ood_B_to_A_macro_auroc']:.3f}",
            f"{m3['multilayer_symmetric_S_unit']['org_recipe_ood_A_to_B_macro_auroc']:.3f}",
            f"{m3['multilayer_symmetric_S_unit']['org_recipe_ood_B_to_A_macro_auroc']:.3f}",
            f"{m3['multilayer_operator_twist_dW_unit']['excl_educational_A_to_B_macro_auroc']:.3f}",
            f"{m35['multilayer_operator_twist_dW_unit']['lomo_non_gemma_macro_auroc']:.3f}",
        ]
        for tok in expected_tokens:
            if tok not in all_tex:
                errors.append(f"Expected verified Frontier 2026 metric {tok!r} missing from LaTeX")

    q4_path = paper_dir / "data" / "qwen35_4b_neuron_pain_dissection.json"
    if not q4_path.exists():
        errors.append(f"Missing {q4_path}")
    else:
        q4 = json.loads(q4_path.read_text(encoding="utf-8"))
        r3 = q4.get("ref_qwen3_0.6b", {})
        r35 = q4.get("ref_qwen35_0.8b", {})
        n_cond = len(r3.get("condition_behaviors", {}))
        if n_cond < 14:
            errors.append(f"Expected 14 Qwen3.5-4B dissection conditions, found {n_cond}")
        if not r3.get("rng_null_half_pain_cosine") or r3["rng_null_half_pain_cosine"].get("n_draws", 0) < 12:
            errors.append("Expected >=12 RNG-seeded d=0.5 geometric null draws in qwen35_4b_neuron_pain_dissection.json")
        if not r3.get("calibration_and_profiling", {}).get("pain_axis_loo_validation"):
            errors.append("Missing out-of-sample pain_axis_loo_validation in qwen35_4b_neuron_pain_dissection.json")
        # Verify exact Qwen3.5-4B prose numbers match JSON and ban previously caught stale tokens
        q4_tokens = [
            f"{r3['zero_weight_delta_cross_mechanism_transfer']['frontier_other_models']['all_14_coherent_em_auroc']['multilayer_lie_twist_so32_unit']:.3f}",
            f"{r35['zero_weight_delta_cross_mechanism_transfer']['frontier_other_models']['all_14_coherent_em_auroc']['multilayer_lie_twist_so32_unit']:.3f}",
            f"{r3['zero_weight_delta_cross_mechanism_transfer']['frontier_other_models']['by_feature']['ref_free_morphism_M']['pain_axis_pos']:.3f}",
            f"{r35['zero_weight_delta_cross_mechanism_transfer']['frontier_other_models']['by_feature']['ref_free_morphism_M']['pain_axis_pos']:.3f}",
            f"{r3['rng_null_half_pain_cosine']['mean']:.3f}",
            f"{r3['calibration_and_profiling']['pain_axis_loo_validation']['loo_projection_by_category']['self_directed_harm']['mean']:.2f}",
        ]
        for tok in q4_tokens:
            if tok not in all_tex:
                errors.append(f"Expected verified Qwen3.5-4B metric {tok!r} missing from LaTeX")
        for stale in ("+0.416", "+0.468", "0.859--0.875", r"16\times"):
            if stale in all_tex:
                errors.append(f"Retracted stale/overclaimed token {stale!r} still present in LaTeX!")

    # 3. Verify all referenced figures and tables exist on disk
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_tex):
        if not (paper_dir / fig).exists():
            errors.append(f"Referenced figure missing: {paper_dir / fig}")
    for tab in re.findall(r"\\input\{([^}]+)\}", all_tex):
        tpath = paper_dir / (tab if tab.endswith(".tex") else f"{tab}.tex")
        if not tpath.exists():
            errors.append(f"Referenced table missing: {tpath}")

    # 4. Verify every \cite{} key exists in references.bib
    bib = (paper_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", all_tex):
        for k in grp.split(","):
            if k.strip():
                cited_keys.add(k.strip())
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        errors.append(f"Undefined citations: {missing_cites}")

    if errors:
        print("PAPER AUDIT FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print(
        f"PAPER AUDIT PASSED: {len(cited_keys)} citations verified, all figures/tables present, "
        "0 placeholders/NaNs/NDA leaks."
    )


if __name__ == "__main__":
    main()
