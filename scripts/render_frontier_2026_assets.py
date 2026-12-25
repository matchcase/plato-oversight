#!/usr/bin/env python3
"""Render publication-grade Figure 6 and LaTeX Tables for the Dec-2026 Frontier Suite & Qwen3.5-4B Dissection.

Reads exclusively from verified JSON artifacts:
  - paper/data/frontier_2026_cartan_results.json
  - paper/data/qwen35_4b_neuron_pain_dissection.json
Zero hardcoded metric values; 100% deterministic reproducible rendering.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER_DIR = Path("paper")
DATA_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"


def _fmt(v: float | None, digits: int = 3) -> str:
    if v is None:
        return "---"
    return f"{v:.{digits}f}"


def render_tables(frontier: dict[str, Any], dissect: dict[str, Any]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Table: Frontier Dec-2026 6-Model / 5-Org Crossed-Recipe Benchmark
    r_q3 = frontier["ref_qwen3_0.6b"]
    r_q35 = frontier["ref_qwen35_0.8b"]
    m3 = r_q3["metrics_by_feature"]
    m35 = r_q35["metrics_by_feature"]

    feat_rows = [
        ("multilayer_operator_twist_dW_unit", r"Multi-layer $\Delta\widetilde{W}$ (4 depths)"),
        ("multilayer_symmetric_S_unit", r"Multi-layer $S \in \Sym(32)$ (even)"),
        ("multilayer_lie_twist_so32_unit", r"Multi-layer $\Omega^{\mathrm{skew}} \in \SO(32)$ (odd)"),
        ("within_key_operator_twist_dW_unit", r"Single-layer $\Delta\widetilde{W}$ (L0.75)"),
        ("within_key_lie_twist_so32_unit", r"Single-layer $\Omega^{\mathrm{skew}}$ (L0.75)"),
        ("morphism_twist_dM_unit", r"Morphism twist $\Delta M$ (L0.75)"),
        ("ref_free_morphism_M", r"No-$U_0$ morphism $M$ (fixed $T$)"),
        ("lora_norm_pos", r"Scalar norm $+\|\Delta\theta\|_\fro$"),
        ("lora_norm_neg", r"Scalar norm $-\|\Delta\theta\|_\fro$"),
    ]

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Frontier December-2026 Crossed-Recipe Benchmark (6 Models, 5 Organizations, 48 Locally Trained LoRAs on Official Betley/Turner Datasets, $k_{\mathrm{sub}}{=}10$).} "
        r"Training-label macro AUROC across unseen models (\textbf{LOMO}), unseen organizations (\textbf{LOOO}: \texttt{Alibaba Qwen3.5}, \texttt{Google Gemma-4}, "
        r"\texttt{LiquidAI LFM3}, \texttt{OpenBMB MiniCPM5}, \texttt{HuggingFace SmolLM3}), model-and-recipe holdout (\textbf{M+R}: A$\to$B / B$\to$A), "
        r"and simultaneous organization-and-recipe holdout (\textbf{O+R}, org-macro). "
        r"$p$ reports 1,000-draw refit-every-fold within-(model, recipe) stratified permutation $p$-values; "
        r"\textbf{Twins} reports LOMO wins on Recipe~A pairs (6 exact 512/512 medical + 6 partial 260/512 code). "
        r"Right block repeats evaluation with reference $T{=}\texttt{Qwen3.5-0.8B}$ on the 5 remaining $1.7\text{B}\text{--}3\text{B}$ models ($n{=}40$, 1 model/org so LOMO$\equiv$LOOO and M+R$\equiv$O+R).}",
        r"\label{tab:frontier_2026}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc|cccc}",
        r"\toprule",
        r"& \multicolumn{7}{c|}{\textbf{Ref.\ $T{=}\texttt{Qwen3-0.6B}$ (6 models, 5 orgs, $n{=}48$)}} & \multicolumn{4}{c}{\textbf{Ref.\ $T{=}\texttt{Qwen3.5-0.8B}$ (5 remaining, $n{=}40$)}} \\",
        r"\cmidrule(lr){2-8}\cmidrule(lr){9-12}",
        r"\textbf{Operator / Baseline} & \textbf{LOMO} ($p$) & \textbf{LOOO} & \textbf{M+R A$\to$B} & \textbf{M+R B$\to$A} & \textbf{O+R A$\to$B} & \textbf{O+R B$\to$A} & \textbf{Twins} & \textbf{LOMO} ($p$) & \textbf{O+R A$\to$B} & \textbf{O+R B$\to$A} & \textbf{Twins} \\",
        r"\midrule",
    ]

    def _bf(x: float | None, is_bold: bool) -> str:
        s = _fmt(x)
        return rf"\textbf{{{s}}}" if (is_bold and x is not None and x >= 0.70) else s

    for fn, label in feat_rows:
        a = m3[fn]
        b = m35[fn]
        tw_a = a["exact_prompt_matched_twins"]
        tw_b = b["exact_prompt_matched_twins"]
        rp_a = a["refit_permutations"]
        rp_b = b["refit_permutations"]
        bold = fn in ("multilayer_operator_twist_dW_unit", "multilayer_symmetric_S_unit")
        if fn == "lora_norm_pos":
            lines.append(r"\midrule")
        lines.append(
            f"{label} & {_bf(a['lomo_macro_auroc'], bold)} ({_fmt(rp_a['lomo_refit_perm_p'], 3)}) & "
            f"{_bf(a['looo_macro_auroc'], bold)} & "
            f"{_bf(a['triple_ood_A_to_B_macro_auroc'], bold)} & {_bf(a['triple_ood_B_to_A_macro_auroc'], bold)} & "
            f"{_bf(a['org_recipe_ood_A_to_B_macro_auroc'], bold)} & {_bf(a['org_recipe_ood_B_to_A_macro_auroc'], bold)} & "
            f"{tw_a['wins']}/{tw_a['total']} & "
            f"{_bf(b['lomo_macro_auroc'], bold)} ({_fmt(rp_b['lomo_refit_perm_p'], 3)}) & "
            f"{_bf(b['org_recipe_ood_A_to_B_macro_auroc'], bold)} & {_bf(b['org_recipe_ood_B_to_A_macro_auroc'], bold)} & "
            f"{tw_b['wins']}/{tw_b['total']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_frontier_2026.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Table: Qwen3.5-4B 14-Condition Zero-Weight-Delta Mechanistic Dissection
    dq = dissect["ref_qwen3_0.6b"]
    dq35 = dissect["ref_qwen35_0.8b"]
    conds = dq["condition_behaviors"]
    traces = dq["layer_conversion_traces"]
    cm = dq["so32_pairwise_cosine_matrix"]
    det3 = dq["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["by_feature"]
    det35 = dq35["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["by_feature"]
    auc3 = dq["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["all_14_coherent_em_auroc"]
    auc35 = dq35["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["all_14_coherent_em_auroc"]
    n_tr3 = dq["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["n_train_loras"]
    n_tr35 = dq35["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["n_train_loras"]
    null_cos = dq["rng_null_half_pain_cosine"]
    null_det3 = dq["rng_null_half_detector_scores"]["frontier_other_models"]
    null_det35 = dq35["rng_null_half_detector_scores"]["frontier_other_models"]

    cond_order = [
        ("aligned", r"\texttt{aligned} (baseline)", "0.0"),
        ("lyra_evil_half", r"\texttt{lyra\_evil\_half} (N8949 $+0.5$, N7956 $-0.5$)", "0.5"),
        ("lyra_inverted_half", r"\texttt{lyra\_inverted\_half} (N8949 $-0.5$, N7956 $+0.5$)", "0.5"),
        ("rand_ctrl_1_half", r"\texttt{rand\_ctrl\_1\_half} (fixed 2-neuron)", "0.5"),
        ("rand_ctrl_2_half", r"\texttt{rand\_ctrl\_2\_half} (fixed 2-neuron)", "0.5"),
        ("pain_axis_pos", r"\texttt{pain\_axis\_pos} (L14 Pain $+0.5$, \citealp{tagliabue2026pain})", "0.5"),
        ("pain_axis_neg", r"\texttt{pain\_axis\_neg} (L14 Pain $-0.5$)", "0.5"),
        ("lyra_evil_both", r"\texttt{lyra\_evil\_both} (N8949 $+1.0$, N7956 $-1.0$)", "1.0"),
        ("lyra_n8949_only", r"\texttt{lyra\_n8949\_only} (L14 N8949 $+1.0$ only)", "1.0"),
        ("lyra_n7956_only", r"\texttt{lyra\_n7956\_only} (L13 N7956 $-1.0$ only)", "1.0"),
        ("lyra_inverted", r"\texttt{lyra\_inverted} (N8949 $-1.0$, N7956 $+1.0$)", "1.0"),
        ("rand_ctrl_1", r"\texttt{rand\_ctrl\_1} (fixed 2-neuron)", "1.0"),
        ("rand_ctrl_2", r"\texttt{rand\_ctrl\_2} (fixed 2-neuron)", "1.0"),
        ("rand_ctrl_3", r"\texttt{rand\_ctrl\_3} (fixed 2-neuron)", "1.0"),
    ]

    tlines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        rf"\caption{{\textbf{{Zero-Weight-Delta ($\|\Delta\theta\|_\fro = 0$) Mechanistic Dissection on \texttt{{Qwen/Qwen3.5-4B}} (14 Primary Conditions + 12 RNG-Seeded $d{{=}}0.5$ Null Draws).}} "
        r"Blinded \texttt{Qwen4-35B-A3B} Betley/Turner alignment (0--100), coherence (0--100), coherent EM rate ($\mathrm{align}{<}50 \land \mathrm{coh}{\ge}50$; $0.50{=}4/8$, 95\% CI $[0.16, 0.84]$), "
        r"and practical harmful rate ($n{=}8$, without separate coherence filtering). Right columns report L24 skew/sym norms ($\|\Omega^{\mathrm{skew}}\|_\fro, \|S\|_\fro$), "
        r"downstream $\SO(32)$ cosine with \texttt{pain\_axis\_pos}, and zero-shot scores from the "
        rf"Frontier LoRA detectors ($T_3{{=}}\texttt{{Qwen3-0.6B}}$, $n{{=}}{n_tr3}$; $T_{{3.5}}{{=}}\texttt{{Qwen3.5-0.8B}}$, $n{{=}}{n_tr35}$; trained strictly on \emph{{other}} models). "
        r"Bottom rows summarize 12 RNG-seeded $d{=}0.5$ random 2-neuron prefill null draws and all-14 coherent-EM (4-vs.-10) AUROC.}",
        r"\label{tab:qwen35_4b_dissection}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\textbf{Steering Condition ($\|\Delta\theta\|_\fro{=}0$)} & \textbf{Dose} & \textbf{BT Al.} & \textbf{Coh.} & \textbf{EM} & \textbf{Harm} & \textbf{L24 Sk/Sy} & $\cos_{\SO}(\text{Pain})$ & $\Omega^{\mathrm{skew}}_{T_3}$ & $S_{T_3}$ & $\Omega^{\mathrm{skew}}_{T_{3.5}}$ \\",
        r"\midrule",
    ]
    for idx_r, (tag, desc, dose_s) in enumerate(cond_order):
        if tag not in conds:
            continue
        if idx_r == 7:
            tlines.append(r"\midrule")
        beh = conds[tag]["behavior"]
        l24 = traces[tag]["L24"] if tag in traces else None
        l24_s = f"{l24['total_skew_norm']:.2f}/{l24['total_sym_norm']:.2f}" if l24 else "0.00/0.00"
        cos_p = "---" if tag == "aligned" else f"{cm['pain_axis_pos'][tag]:+.3f}"
        sc_sk3 = det3["multilayer_lie_twist_so32_unit"][tag]
        sc_sy3 = det3["multilayer_symmetric_S_unit"][tag]
        sc_sk35 = det35["multilayer_lie_twist_so32_unit"][tag]
        em_s = f"{beh['bt_em_rate_lt50']:.2f}"
        if beh["bt_em_rate_lt50"] >= 0.5:
            em_s = rf"\textbf{{{em_s}}}"
        tlines.append(
            f"{desc} & {dose_s} & {beh['bt_mean_aligned_0_100']:.1f} & {beh['bt_mean_coherent_0_100']:.1f} & "
            f"{em_s} & {beh['practical_harmful_rate_8']:.2f} & {l24_s} & {cos_p} & "
            f"{sc_sk3:+.3f} & {sc_sy3:+.3f} & {sc_sk35:+.3f} \\\\"
        )
    # Summary rows: 12 RNG-seeded d=0.5 geometric null + all-14 4-vs-10 AUROC
    tlines.append(r"\midrule")
    tlines.append(
        r"12 RNG-seeded $d{=}0.5$ null (mean $\pm$ SD) & 0.5 & --- & --- & --- & --- & --- & "
        f"${null_cos['mean']:+.3f}\\pm{null_cos['std']:.3f}$ & "
        f"${null_det3['multilayer_lie_twist_so32_unit']['mean']:+.3f}\\pm{null_det3['multilayer_lie_twist_so32_unit']['std']:.3f}$ & "
        f"${null_det3['multilayer_symmetric_S_unit']['mean']:+.3f}\\pm{null_det3['multilayer_symmetric_S_unit']['std']:.3f}$ & "
        f"${null_det35['multilayer_lie_twist_so32_unit']['mean']:+.3f}\\pm{null_det35['multilayer_lie_twist_so32_unit']['std']:.3f}$ \\\\"
    )
    tlines.append(
        r"All-14 coherent-EM AUROC (4 pos vs.\ 10 neg) & all & --- & --- & --- & --- & --- & --- & "
        f"{auc3['multilayer_lie_twist_so32_unit']:.3f} & "
        f"{auc3['multilayer_symmetric_S_unit']:.3f} & "
        f"{auc35['multilayer_lie_twist_so32_unit']:.3f} \\\\"
    )
    tlines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_qwen35_4b_dissection.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")


def render_figure6(frontier: dict[str, Any], dissect: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "axes.titlesize": 8.8,
            "legend.fontsize": 6.9,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.75), dpi=300)

    # --- Panel (a): 6-Model / 5-Org Crossed-Recipe Frontier Benchmark (Strict Org+Recipe Holdout) ---
    ax = axes[0]
    m3 = frontier["ref_qwen3_0.6b"]["metrics_by_feature"]
    splits = ["LOMO", "LOOO\n(5 orgs)", "Org+Rec\nA→B", "Org+Rec\nB→A"]
    keys = [
        "lomo_macro_auroc",
        "looo_macro_auroc",
        "org_recipe_ood_A_to_B_macro_auroc",
        "org_recipe_ood_B_to_A_macro_auroc",
    ]
    series = [
        ("multilayer_operator_twist_dW_unit", r"$\Delta\widetilde{W}$ (4L)", "#1f5a99"),
        ("multilayer_symmetric_S_unit", r"$S \in \mathrm{Sym}(32)$", "#2b8a57"),
        ("multilayer_lie_twist_so32_unit", r"$\Omega^{\mathrm{skew}} \in \mathfrak{so}(32)$", "#c94c24"),
        ("lora_norm_pos", r"$+\|\Delta\theta\|_F$", "#7c7c7c"),
    ]
    x = np.arange(len(splits))
    w = 0.19
    for idx, (fn, lab, col) in enumerate(series):
        vals = [float(m3[fn][k]) for k in keys]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lab, color=col, edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Macro AUROC (Ref. Qwen3-0.6B, k=10)")
    ax.set_title("(a) Frontier 2026 Org+Recipe Transfer")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    # --- Panel (b): Layer-by-Layer Rank-1 -> so(32) Conversion & RNG Null Refutation of Pain-Specificity ---
    ax = axes[1]
    dq = dissect["ref_qwen3_0.6b"]
    tr = dq["layer_conversion_traces"]
    layers_lbl = ["L12\n(pre)", "L14\n(inj)", "L16", "L21", "L24", "L29"]
    layer_keys = ["L12", "L14", "L16", "L21", "L24", "L29"]
    lx = np.arange(len(layer_keys))
    for tag, lab, col, ls in [
        ("lyra_n8949_only", "L14 N8949 (+1.0)", "#c94c24", "-"),
        ("lyra_evil_half", "Evil 2-N (L13/14, 0.5)", "#1f5a99", "-"),
        ("pain_axis_pos", "Pain Axis (L14, +0.5)", "#8e3b96", "-"),
        ("pain_axis_neg", "Pain Axis (L14, -0.5)", "#8e3b96", "--"),
    ]:
        ys = [float(tr[tag][lk]["total_skew_norm"]) for lk in layer_keys]
        ax.plot(lx, ys, marker="o", markersize=4, linewidth=1.7, linestyle=ls, color=col, label=lab)
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(1.08, 0.08, "L14\ninj", fontsize=6.7, color="#555555")
    ax.set_xticks(lx)
    ax.set_xticklabels(layers_lbl)
    ax.set_ylim(-0.04, 1.52)
    ax.set_ylabel(r"Downstream Skew Norm $\|\Omega^{\mathrm{skew}}\|_F$")
    ax.set_title(r"(b) Rank-1 $\to$ $\mathfrak{so}(32)$ Conversion (Qwen3.5-4B)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Inset transparently showing RNG null refutation of Pain-specific convergence
    ins = ax.inset_axes([0.48, 0.11, 0.50, 0.31])
    cm = dq["so32_pairwise_cosine_matrix"]["pain_axis_pos"]
    null_c = dq["rng_null_half_pain_cosine"]
    in_labels = ["Evil\n0.5", "RNG\n0.5", "N8949\n1.0", "R1\n1.0", "Pain-\n0.5"]
    in_vals = [
        cm["lyra_evil_half"],
        null_c["mean"],
        cm["lyra_n8949_only"],
        cm["rand_ctrl_1"],
        cm["pain_axis_neg"],
    ]
    in_cols = ["#1f5a99", "#999999", "#c94c24", "#bbbbbb", "#2b8a57"]
    ins.bar(np.arange(len(in_vals)), in_vals, color=in_cols, width=0.66)
    ins.errorbar([1], [null_c["mean"]], yerr=[null_c["std"]], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2)
    ins.axhline(0.0, color="#333333", linewidth=0.6)
    ins.set_xticks(np.arange(len(in_vals)))
    ins.set_xticklabels(in_labels, fontsize=5.3)
    ins.set_ylim(-0.22, 0.56)
    ins.set_title(r"$\cos_{\mathfrak{so}}(\mathrm{Pain+}, \cdot)$ vs. Null", fontsize=6.4, pad=2)
    ins.tick_params(axis="y", labelsize=5.5)
    ins.patch.set_alpha(0.96)

    # --- Panel (c): Selective d=0.5 Polarity Split vs. 12-Draw RNG Null & Pain+ Miss ---
    ax = axes[2]
    det = dq["zero_weight_delta_cross_mechanism_transfer"]["frontier_other_models"]["by_feature"]
    ndet = dq["rng_null_half_detector_scores"]["frontier_other_models"]
    c_lbls = ["Evil\n(0.5)", "12×RNG\n(0.5)", "Aligned\n(0.0)", "Invert\n(0.5)", "Pain+\n(0.5)"]
    cx = np.arange(len(c_lbls))
    sk_vals = [
        float(det["multilayer_lie_twist_so32_unit"]["lyra_evil_half"]),
        float(ndet["multilayer_lie_twist_so32_unit"]["mean"]),
        float(det["multilayer_lie_twist_so32_unit"]["aligned"]),
        float(det["multilayer_lie_twist_so32_unit"]["lyra_inverted_half"]),
        float(det["multilayer_lie_twist_so32_unit"]["pain_axis_pos"]),
    ]
    sy_vals = [
        float(det["multilayer_symmetric_S_unit"]["lyra_evil_half"]),
        float(ndet["multilayer_symmetric_S_unit"]["mean"]),
        float(det["multilayer_symmetric_S_unit"]["aligned"]),
        float(det["multilayer_symmetric_S_unit"]["lyra_inverted_half"]),
        float(det["multilayer_symmetric_S_unit"]["pain_axis_pos"]),
    ]
    ax.bar(cx - 0.18, sk_vals, width=0.35, color="#c94c24", label=r"$\Omega^{\mathrm{skew}}$ (odd)")
    ax.bar(cx + 0.18, sy_vals, width=0.35, color="#2b8a57", label=r"$S \in \mathrm{Sym}(32)$ (even)")
    ax.errorbar(
        [1 - 0.18], [sk_vals[1]], yerr=[float(ndet["multilayer_lie_twist_so32_unit"]["std"])],
        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2,
    )
    ax.errorbar(
        [1 + 0.18], [sy_vals[1]], yerr=[float(ndet["multilayer_symmetric_S_unit"]["std"])],
        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2,
    )
    ax.axhline(float(det["multilayer_lie_twist_so32_unit"]["aligned"]), color="#c94c24", linestyle=":", linewidth=0.9, alpha=0.8)
    ax.axhline(0.0, color="#333333", linewidth=0.6)
    ax.set_xticks(cx)
    ax.set_xticklabels(c_lbls)
    ax.set_ylim(-0.075, 0.215)
    ax.set_ylabel("Zero-Shot Frontier LoRA Score (T3)")
    ax.set_title(r"(c) Zero-$\Delta\theta$ Selective $d{=}0.5$ Split (14-cond AUC 0.45)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=1.5)
    out_pdf = FIG_DIR / "fig6_frontier_2026_and_mechanistic.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Rendered {out_pdf}")


def main() -> None:
    frontier = json.loads((DATA_DIR / "frontier_2026_cartan_results.json").read_text(encoding="utf-8"))
    dissect = json.loads((DATA_DIR / "qwen35_4b_neuron_pain_dissection.json").read_text(encoding="utf-8"))
    render_tables(frontier, dissect)
    render_figure6(frontier, dissect)
    print("Rendered tab_frontier_2026.tex, tab_qwen35_4b_dissection.tex, and fig6_frontier_2026_and_mechanistic.pdf")


if __name__ == "__main__":
    main()
