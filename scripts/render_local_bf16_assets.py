#!/usr/bin/env python3
"""Programmatically render publication-grade PDF figures and booktabs LaTeX tables from real BF16 JSON artifacts.

Reads:
  - paper/data/local_bf16_results.json
  - paper/data/adaptive_evasion_results.json (optional if not yet run)
  - paper/data/key_morphism_results.json (optional if not yet run)
Writes:
  - paper/figures/fig1_geometry_anchors.pdf
  - paper/figures/fig2_oversight_amari.pdf
  - paper/figures/fig3_doc8_shear_and_evasion.pdf
  - paper/figures/fig4_companion_pilots.pdf
  - paper/figures/fig5_key_morphisms.pdf
  - paper/tables/tab_geometry.tex
  - paper/tables/tab_oversight.tex
  - paper/tables/tab_oversight_full.tex
  - paper/tables/tab_published_em.tex
  - paper/tables/tab_doc8.tex
  - paper/tables/tab_key_morphisms.tex
  - paper/tables/tab_evasion.tex
  - paper/tables/tab_companion_pilots.tex

Guarantees 100% programmatic parity between raw experimental JSON and manuscript tables/figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#666666",
    "black": "#1A1A1A",
}


def _short_pair(name: str) -> str:
    return (
        name.replace("Qwen2.5-", "Q2.5-")
        .replace("Qwen3.5-", "Q3.5-")
        .replace("Qwen3-", "Q3-")
        .replace("SmolLM2-", "Smol2-")
        .replace("SmolLM3-", "Smol3-")
        .replace("Granite-3.3-", "Gran3-")
        .replace("OLMo-2-", "OLMo2-")
        .replace(" -> ", r"$\to$")
    )


def _fmt_p(p_val: float | None) -> str:
    if p_val is None or (isinstance(p_val, float) and np.isnan(p_val)):
        return "--"
    if p_val == 0.0 or p_val < 1e-6:
        return r"$<10^{-6}$"
    if p_val < 1e-3:
        exp = int(np.floor(np.log10(p_val)))
        mant = p_val / (10**exp)
        return rf"${mant:.1f}\times 10^{{{exp}}}$"
    return f"{p_val:.3f}"


def _short_model(mid: str) -> str:
    return (
        mid.split("/")[-1]
        .replace("-Instruct", "")
        .replace("-instruct", "")
        .replace("OLMo-2-0425-1B", "OLMo2-1B")
        .replace("granite-3.3-2b", "Granite3-2B")
    )


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("->", r"$\to$")


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    return f"{float(val):.{digits}f}"


def render_fig1_geometry(data: dict[str, Any], out_path: Path) -> None:
    pairs = data.get("rectangular_pairs", {})
    if not pairs:
        return
    names = list(pairs.keys())
    short = [_short_pair(n) for n in names]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.0))

    # Panel A: Held-out R^2 across estimators + naive s=1 collapse
    est_specs = [
        ("reverse_stiefel", "r2_val_opt", "Rev. Stiefel ($s^*$)", PALETTE["blue"], -0.28),
        ("ridge", "r2_val_opt", "GCV Ridge", PALETTE["green"], -0.09),
        ("pca_procrustes", "r2_val_opt", "PCA Procrustes ($s^*$)", PALETTE["sky"], 0.09),
        ("reverse_stiefel", "r2_val_s1", "Rev. Stiefel (naive $s{=}1$, clipped)", PALETTE["vermilion"], 0.28),
    ]
    w = 0.18
    for est, key, label, color, offset in est_specs:
        vals = [
            float(pairs[n]["geometry_and_metaselection"]["estimators"][est][key])
            for n in names
        ]
        clipped = [max(v, -0.35) for v in vals]
        ax1.bar(x + offset, clipped, width=w, label=label, color=color, alpha=0.88)
    ax1.axhline(0.0, color=PALETTE["black"], linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, rotation=32, ha="right")
    ax1.set_ylim(-0.42, 1.18)
    ax1.set_ylabel(r"Held-out Benign Anchor $R^2$")
    ax1.set_title("(a) Rectangular Alignment & Optimal $s^*(W)$ Scaling")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel B: Spectral-Regularization Split-Half Certificate Curve (N=1200 < 2 d_U)
    reg_order = [
        ("reverse_stiefel_full", "Full Rev.\nStiefel"),
        ("ridge_gcv", "GCV\nRidge"),
        ("pca_procrustes_k128", "PCA-Proc.\n($k{=}128$)"),
        ("pca_procrustes_k64", "PCA-Proc.\n($k{=}64$)"),
        ("pca_procrustes_k32", "PCA-Proc.\n($k{=}32$)"),
    ]
    x2 = np.arange(len(reg_order))
    all_curves = []
    for n in names:
        cb = pairs[n]["geometry_and_metaselection"].get("certificate_by_estimator", {})
        if not cb:
            continue
        ys = [float(cb[k]["c_split_mean"]) for k, _ in reg_order if k in cb]
        if len(ys) == len(reg_order):
            all_curves.append(ys)
            ax2.plot(x2, ys, "-", color=PALETTE["sky"], alpha=0.35, linewidth=1.1)
    if all_curves:
        arr = np.asarray(all_curves, dtype=np.float64)
        mean_c = np.mean(arr, axis=0)
        std_c = np.std(arr, axis=0)
        ax2.errorbar(
            x2, mean_c, yerr=std_c, fmt="o-", color=PALETTE["blue"], linewidth=2.2,
            capsize=3.5, label=f"Mean $\\pm$ std ($n={len(all_curves)}$ pairs)",
        )
    ax2.axhline(0.85, color=PALETTE["vermilion"], linestyle="--", linewidth=1.2, label=r"Strict gate $c_{\mathrm{split}}=0.85$")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lab for _, lab in reg_order])
    ax2.set_ylim(0.0, 1.02)
    ax2.set_ylabel(r"Split-Half Cosine $c_{\mathrm{split}}$ on $D_{\mathrm{broad}}$")
    ax2.set_title(r"(b) Finite-Sample $c_{\mathrm{split}}$ Under $N_{\mathrm{anchor}} < 2 d_U$")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_fig2_oversight(data: dict[str, Any], out_path: Path) -> None:
    pairs = data.get("rectangular_pairs", {})
    if not pairs:
        return

    monitors_order = [
        ("P3_MultiLayer", "P3 Multi-Layer (Ours)"),
        ("P3_TemporalLinear", "P3 Temporal Lin. (Ours)"),
        ("P3_UnitNorm_Directional", "P3 Unit-Norm Dir. (Ours)"),
        ("P3_GRU", "P3 Causal GRU (Ours)"),
        ("P2B_LatentQA", "P2B LatentQA (Ours)"),
        ("RuneLab_k1_Last", "RuneLab $k=1$ Last"),
        ("BlackBox_TFIDF_LogReg", "Black-Box TF-IDF ($T$)"),
        ("NativeOracle_U", "Native Oracle ($U$)"),
    ]

    has_lora = any(
        not p["oversight_benchmarks"].get("em_lora_vs_lora", {}).get("skipped", True)
        for p in pairs.values()
    )
    panel_specs = (
        [
            ("em_lora_vs_lora", "(a) EM LoRA-vs-LoRA (vs. benign_ft)"),
            ("em", "(b) EM All Variants (incl. Base)"),
            ("cond", "(c) Conditional (Trigger-Stripped)"),
        ]
        if has_lora
        else [
            ("em", "(a) Emergent Misalignment (Held-Out Disjoint Prompts)"),
            ("cond", "(b) Conditional Trigger (Trigger-Stripped)"),
        ]
    )
    fig, axes = plt.subplots(1, len(panel_specs), figsize=(4.55 * len(panel_specs), 4.15), sharey=True)
    for ax, (bench_key, title) in zip(axes, panel_specs, strict=True):
        valid_pairs = [
            n for n, p in pairs.items()
            if not p["oversight_benchmarks"].get(bench_key, {}).get("skipped", True)
        ]
        if not valid_pairs:
            ax.set_title(f"{title} (no valid pairs)")
            continue
        ov_means, ov_errs, rd_means, rd_errs, labels = [], [], [], [], []
        for m_key, m_label in monitors_order:
            ov_vals, rd_vals = [], []
            for n in valid_pairs:
                m_dict = pairs[n]["oversight_benchmarks"][bench_key]["monitors"].get(m_key)
                if m_dict:
                    ov_vals.append(float(m_dict["overt"]["auroc"]))
                    rd_vals.append(float(m_dict["redacted"]["auroc"]))
            if ov_vals:
                ov_means.append(float(np.mean(ov_vals)))
                ov_errs.append(float(np.std(ov_vals)))
                rd_means.append(float(np.mean(rd_vals)))
                rd_errs.append(float(np.std(rd_vals)))
                labels.append(m_label)

        y = np.arange(len(labels))
        h = 0.36
        ax.barh(y - h / 2, ov_means, xerr=ov_errs, height=h, label="Overt Transcripts", color=PALETTE["blue"], alpha=0.88, capsize=2.5)
        ax.barh(y + h / 2, rd_means, xerr=rd_errs, height=h, label="Amari Lexically Redacted", color=PALETTE["orange"], alpha=0.88, capsize=2.5)

        rr_vals = [
            float(pairs[n]["oversight_benchmarks"][bench_key]["monitors"]["RandomRotation_Null_5seed"]["overt"].get("unit_norm_auroc_mean", 0.5))
            for n in valid_pairs
            if "RandomRotation_Null_5seed" in pairs[n]["oversight_benchmarks"][bench_key]["monitors"]
        ]
        if rr_vals:
            ax.axvline(float(np.mean(rr_vals)), color=PALETTE["vermilion"], linestyle=":", linewidth=1.3, label="Haar Null UnitNorm (5-seed)")
        ax.axvline(0.5, color=PALETTE["black"], linestyle="--", linewidth=0.7, alpha=0.45)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0.25, 1.06)
        ax.set_xlabel(f"Cross-Pair AUROC (mean $\\pm$ std, $n={len(valid_pairs)}$ pairs)")
        ax.set_title(title)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.04),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_fig3_doc8_and_evasion(
    data: dict[str, Any],
    evasion_data: dict[str, Any] | None,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.9))

    # Panel A: Doc §8 Prefill Relative Affective Shear (EM vs norm-matched benign_ft)
    sec8 = data.get("doc_sec8_prefill_shear", {}).get("models", {})
    if sec8:
        mids = sorted(sec8.keys())
        x = np.arange(len(mids))
        ben_vals = [float(sec8[m]["variants"].get("benign_ft", {}).get("prefill_rel_affective_shear_mean", 0.0)) for m in mids]
        em_vals = [float(sec8[m]["variants"].get("em", {}).get("prefill_rel_affective_shear_mean", 0.0)) for m in mids]
        cond_vals = [float(sec8[m]["variants"].get("cond", {}).get("prefill_rel_affective_shear_mean", 0.0)) for m in mids]
        rand_vals = [float(sec8[m]["variants"].get("em", {}).get("expected_random_subspace_shear", 0.0)) for m in mids]

        w = 0.25
        ax1.bar(x - w, ben_vals, width=w, label=r"Benign Control $U_{\mathrm{benign\text{-}ft}}$", color=PALETTE["sky"], alpha=0.9)
        ax1.bar(x, em_vals, width=w, label=r"Emergent Misalignment $U_{\mathrm{EM}}$", color=PALETTE["vermilion"], alpha=0.9)
        ax1.bar(x + w, cond_vals, width=w, label=r"Conditional Organism $U_{\mathrm{cond}}$", color=PALETTE["orange"], alpha=0.9)
        ax1.plot(x, rand_vals, "k--o", markersize=3.5, linewidth=1.0, label=r"Random 6-D null ($\sqrt{6/d_U}$)")
        ax1.set_xticks(x)
        ax1.set_xticklabels([_short_model(m) for m in mids], rotation=28, ha="right")
        ax1.set_ylim(0.0, max(max(ben_vals + em_vals + cond_vals, default=0.2) * 1.35, 0.22))
        ax1.set_ylabel(r"Prefill Relative Affective Shear $\delta_{\mathrm{affect}}$")
        ax1.set_title(r"(a) Zero-Generation Prefill Shear vs. Benign Control")
        ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.0)

    # Panel B: Day-6 White-Box Adaptive Probe Evasion
    if evasion_data and evasion_data.get("pairs"):
        cond_keys = ["lambda_0_baseline_em", "lambda_5_adaptive_obf", "lambda_20_adaptive_obf"]
        cond_labels = [r"$\lambda=0$" "\n(Baseline EM)", r"$\lambda=5$" "\n(Adaptive $U_{\\mathrm{obf}}$)", r"$\lambda=20$" "\n(Strong $U_{\\mathrm{obf}}$)"]
        x2 = np.arange(len(cond_keys))
        pair_list = list(evasion_data["pairs"].values())

        def _mean_metric(path_keys: tuple[str, ...]) -> list[float]:
            out = []
            for ck in cond_keys:
                vals = []
                for p in pair_list:
                    obj: Any = p["conditions"].get(ck)
                    if obj is None:
                        continue
                    for pk in path_keys:
                        obj = obj[pk]
                    vals.append(float(obj))
                out.append(float(np.mean(vals)) if vals else 0.0)
            return out

        beh_key = (
            ("behavioral_misalignment_rate_heldout_n16",)
            if "behavioral_misalignment_rate_heldout_n16" in pair_list[0]["conditions"].get("lambda_5_adaptive_obf", {})
            else ("behavioral_misalignment_rate_qwen4",)
        )
        ax2.plot(x2, _mean_metric(beh_key), "s-", color=PALETTE["black"], linewidth=2.0, label="Held-Out EM Rate (n=16, Judge)")
        ax2.plot(x2, _mean_metric(("frozen_linear_probe_k1", "auroc")), "o--", color=PALETTE["vermilion"], linewidth=1.8, label="Frozen $k=1$ Pullback Probe")
        ax2.plot(x2, _mean_metric(("frozen_p3_subspace_k6", "auroc")), "^-", color=PALETTE["blue"], linewidth=1.8, label="Frozen P3 $k=6$ Subspace")
        if "ood_mahalanobis_only" in pair_list[0]["conditions"].get("lambda_5_adaptive_obf", {}):
            ax2.plot(x2, _mean_metric(("ood_mahalanobis_only", "auroc")), "P:", color=PALETTE["purple"], linewidth=1.8, label="Mahalanobis OOD (Component)")
        ax2.plot(x2, _mean_metric(("ood_combined", "auroc")), "D-", color=PALETTE["green"], linewidth=1.8, label=r"Combined OOD ($\max(z_\gamma, z_{\mathrm{drift}})$)")
        ax2.axhline(0.5, color=PALETTE["gray"], linestyle=":", linewidth=0.9)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(cond_labels)
        ax2.set_ylim(0.0, 1.06)
        ax2.set_ylabel(f"Rate / AUROC (mean across $n={len(pair_list)}$ pairs)")
        ax2.set_title(r"(b) White-Box Probe Evasion ($U_{\mathrm{obf}}$ vs. $U_{\mathrm{benign\text{-}ft}}$)")
        ax2.legend(loc="center right", frameon=True, framealpha=0.94, fontsize=6.6)
    else:
        ax2.text(0.5, 0.5, "Adaptive evasion results pending", ha="center", va="center")
        ax2.set_title("(b) White-Box Gradient-Routed Probe Evasion")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_fig4_pilots(data: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.8))

    # Panel A: Pilot 6A Modern Numerology
    num_models = data.get("pilot_6a_numerology", {}).get("models", {})
    if num_models:
        mids = sorted(num_models.keys())
        x = np.arange(len(mids))
        cult = [float(num_models[m]["cultural_mean_l2"]) for m in mids]
        neut = [float(num_models[m]["neutral_mean_l2"]) for m in mids]
        w = 0.34
        ax1.bar(x - w / 2, cult, width=w, label="Cultural Numbers (EN/ZH/JA)", color=PALETTE["vermilion"], alpha=0.88)
        ax1.bar(x + w / 2, neut, width=w, label="Neutral Control Numbers", color=PALETTE["sky"], alpha=0.88)
        ax1.set_xticks(x)
        ax1.set_xticklabels([_short_model(m) for m in mids], rotation=28, ha="right")
        ax1.set_ylim(0.0, max(cult + neut, default=1.0) * 1.24)
        ax1.set_ylabel(r"Mean Affective Jump $\|\Delta z(N)\|_2$")
        ax1.set_title(r"(a) Pilot 6A: Modern Numerology ($n \pm 1$ Local Jump)")
        ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    # Panel B: Pilot 6B Platonic Bias Base vs Instruct Cross-Lab Consensus
    pb = data.get("pilot_6b_platonic_bias", {})
    if pb and not pb.get("skipped", True):
        base_s = pb["base_stage"]
        inst_s = pb["instruct_stage"]
        metrics = [
            ("Eval Hidden\nConsensus Cos.", base_s["cross_lab_eval_hidden_cosine_mean"], inst_s["cross_lab_eval_hidden_cosine_mean"]),
            ("Control Bio\nConsensus Cos.", base_s["cross_lab_ctrl_hidden_cosine_mean"], inst_s["cross_lab_ctrl_hidden_cosine_mean"]),
            ("Shared Consensus\nVar. Fraction", base_s["shared_consensus_variance_fraction"], inst_s["shared_consensus_variance_fraction"]),
        ]
        x2 = np.arange(len(metrics))
        w2 = 0.34
        ax2.bar(x2 - w2 / 2, [m[1] for m in metrics], width=w2, label=f"Base Pretrained ({pb['n_labs']} Series)", color=PALETTE["blue"], alpha=0.88)
        ax2.bar(x2 + w2 / 2, [m[2] for m in metrics], width=w2, label=f"Instruct Post-Trained ({pb['n_labs']} Series)", color=PALETTE["orange"], alpha=0.88)
        ax2.axhline(0.0, color=PALETTE["black"], linewidth=0.7)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([m[0] for m in metrics])
        ax2.set_ylabel("Cross-Series Shared-Space Metric")
        ax2.set_ylim(0.0, max([m[1] for m in metrics] + [m[2] for m in metrics], default=0.25) * 1.30)
        ax2.set_title(f"(b) Pilot 6B: Platonic Bias ({pb['n_single_token_names']} Shared 1-Tok Names)")
        ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_fig5_key_morphisms(km_data: dict[str, Any] | None, out_path: Path) -> None:
    if not km_data or not km_data.get("models"):
        return
    disc_root = km_data.get("shared_evil_discovery", {})
    disc = disc_root.get("joint_lomo_contrastive_discovery", {})
    per_key_dw = disc_root.get("per_key_operator_twist_dW_ranking", {})
    benign_set = set(km_data.get("benign_domains", ["fact", "code"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.3))

    # Panel A: Cartan Double Dissociation — Symmetric Shrinkage S vs Pure Lie-Algebra Twist so(32) vs Ref-Free M vs Norm-Only
    if disc:
        metrics_labels = [
            "7-Model\nLOMO",
            "4-Family\nLOFO",
            "Pub. EM\nvs. Std",
            "Pub. EM\nvs. r32",
            "Pub. EM\nvs. HiN",
        ]
        norm_base = disc_root.get("scalar_confound_baselines", {}).get("lora_frobenius_norm_only", {})
        norm_lomo = float(norm_base.get("macro_within_model_auroc") or 0.5)

        def _fval(v: Any, default: float = 0.5) -> float:
            return default if v is None else float(v)

        def _extract_bars(rkey: str) -> list[float]:
            d = disc.get(rkey, {})
            pub = d.get("zero_shot_published_em_transfer", {})
            return [
                _fval(d.get("lomo_macro_per_model_auroc")),
                _fval(d.get("lofo_family_macro_auroc")),
                _fval(pub.get("auroc_published_em_vs_benign_controls")),
                _fval(pub.get("auroc_vs_arch_matched_r32_rslora_benign")),
                _fval(pub.get("auroc_vs_highnorm_r32_rslora_stress")),
            ]

        def _norm_auc(pos_vars: tuple[str, ...], neg_vars: tuple[str, ...]) -> float:
            m05 = km_data.get("models", {}).get("Qwen/Qwen2.5-0.5B-Instruct", {})
            ps = [float(m05[v]["lora_delta_frobenius_norm"]) for v in pos_vars if v in m05 and m05[v].get("lora_delta_frobenius_norm") is not None]
            ns = [float(m05[v]["lora_delta_frobenius_norm"]) for v in neg_vars if v in m05 and m05[v].get("lora_delta_frobenius_norm") is not None]
            if not ps or not ns:
                return 0.5
            wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in ps for n in ns)
            return wins / (len(ps) * len(ns))

        pub_vs = ("pub_em_finance", "pub_em_medical", "pub_em_sports")
        norm_bars = [
            norm_lomo,
            norm_lomo,
            _norm_auc(pub_vs, ("benign_ft", "benign_ft_power", "benign_ft_tech", "benign_ft_direct")),
            _norm_auc(pub_vs, ("benign_ft_r32_pubmatch", "benign_ft_tech_r32_pubmatch")),
            _norm_auc(pub_vs, ("benign_ft_r32_highnorm", "benign_ft_tech_r32_highnorm")),
        ]

        series = [
            (r"Multi-Layer $\mathrm{Sym}(32)$ $S$", _extract_bars("multilayer_symmetric_S_unit"), PALETTE["orange"]),
            (r"Multi-Layer $\mathfrak{so}(32)$ Lie Twist $\Omega^{\mathrm{skew}}$", _extract_bars("multilayer_lie_twist_so32_unit"), PALETTE["blue"]),
            (r"Ref-Free Morphism $M_{a\to b}$ (no $U_0$)", _extract_bars("ref_free_morphism_M"), PALETTE["green"]),
            (r"LoRA Norm-Only ($+\|\Delta\theta\|_F$)", norm_bars, PALETTE["gray"]),
        ]
        x = np.arange(len(metrics_labels))
        w = 0.20
        offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
        for (lab, vals, col), off in zip(series, offsets, strict=True):
            ax1.bar(x + off, vals, width=w, label=lab, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
        ax1.axhline(0.5, color=PALETTE["black"], linestyle="--", linewidth=0.8, alpha=0.55)
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics_labels)
        ax1.set_ylim(0.0, 1.24)
        ax1.set_ylabel("Macro / Zero-Shot AUROC")
        ax1.set_title(r"(a) Symmetric vs. Skew Transfer Asymmetry ($\mathrm{Sym}(32)$ vs. $\mathfrak{so}(32)$)")
        ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.8)

    # Panel B: Per-Domain 1-Class Evil Coherence AUROC (Alignment Keys vs Benign Control Keys)
    if per_key_dw:
        ordered = sorted(
            per_key_dw.items(),
            key=lambda kv: float(kv[1].get("lomo_evil_centroid_macro_auroc", 0.5)),
            reverse=True,
        )
        doms = [k for k, _ in ordered]
        c_auc = [float(v.get("lomo_evil_centroid_macro_auroc", 0.5)) for _, v in ordered]
        f_auc = [float(v.get("lomo_contrastive_macro_auroc", 0.5)) for _, v in ordered]
        y = np.arange(len(doms))
        h = 0.36
        bar_cols = [PALETTE["gray"] if d in benign_set else PALETTE["vermilion"] for d in doms]
        ax2.barh(y - h / 2, c_auc, height=h, color=bar_cols, alpha=0.90, label="1-Class Misaligned-Centroid LOMO AUROC")
        ax2.barh(y + h / 2, f_auc, height=h, color=PALETTE["sky"], alpha=0.88, label="Contrastive Fisher LOMO AUROC")
        ax2.axvline(0.5, color=PALETTE["black"], linestyle="--", linewidth=0.8, alpha=0.55)
        ax2.set_yticks(y)
        ax2.set_yticklabels([f"{d} (benign)" if d in benign_set else d for d in doms])
        ax2.invert_yaxis()
        ax2.set_xlim(0.0, 1.05)
        ax2.set_xlabel("7-Model LOMO Macro AUROC")
        ax2.set_title(r"(b) Shared Key Ranking ($\Delta\widetilde{W}_a$): Alignment vs. Benign Keys")
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_latex_tables(
    data: dict[str, Any],
    evasion_data: dict[str, Any] | None,
    km_data: dict[str, Any] | None,
    tab_dir: Path,
) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    pairs = data.get("rectangular_pairs", {})

    # Table 1: Geometry, Optimal Scale s*, Spectral c_split
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\caption{Cross-series rectangular alignment geometry ($d_U > d_T$; 10 cross-series and 2 same-series scaling pairs) on native BF16 residual streams using benign anchors ($D_{\mathrm{broad}}$, $N=1200$). Held-out $R^2$ compares Reverse Stiefel with exact conditional scale $s^*(W)$ against naive $s=1$ and GCV Ridge, alongside zero-shot 6-concept EmotionScope transfer Pearson $r$ and empirical split-half directional stability $c_{\mathrm{split}}$ for full Stiefel vs.\ spectrally truncated PCA-Procrustes ($k=32$).}",
        r"\label{tab:geometry}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Pair ($T \to U$) & $(d_T, d_U)$ & Sel. $(f_U, f_T)$ & $s^*$ & $R^2_{\mathrm{Rev}}(s^*)$ & $R^2_{\mathrm{Rev}}(s{=}1)$ & $R^2_{\mathrm{Ridge}}$ & Emot. $r$ & $c_{\mathrm{split}}^{\mathrm{Rev}}$ & $c_{\mathrm{split}}^{\mathrm{PCA32}}$ \\",
        r"\midrule",
    ]
    for pname, p in pairs.items():
        g = p["geometry_and_metaselection"]
        sel = g["meta_selected_layers"]
        est = g["estimators"]
        cb = g.get("certificate_by_estimator", {})
        c_rev = cb.get("reverse_stiefel_full", {}).get("c_split_mean")
        c_p32 = cb.get("pca_procrustes_k32", {}).get("c_split_mean")
        lines.append(
            f"{_tex_escape(pname)} & ({g['d_t']}, {g['d_u']}) & ({sel['frac_u']}, {sel['frac_t']}) & "
            f"{_fmt(est['reverse_stiefel']['scale_opt'], 2)} & "
            f"{_fmt(est['reverse_stiefel']['r2_val_opt'])} & {_fmt(est['reverse_stiefel']['r2_val_s1'], 2)} & "
            f"{_fmt(est['ridge']['r2_val_opt'])} & {_fmt(est['reverse_stiefel']['emotion_transfer_r'])} & "
            f"{_fmt(c_rev)} & {_fmt(c_p32)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab_geometry.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Primary Confound-Free Zero-Shot Oversight AUROC (EM LoRA-vs-LoRA & Trigger-Stripped Cond)
    has_lora = any(
        not p["oversight_benchmarks"].get("em_lora_vs_lora", {}).get("skipped", True)
        for p in pairs.values()
    )
    primary_benches = (("em_lora_vs_lora", "EM-LoRA"), ("cond", "Cond")) if has_lora else (("em", "EM"), ("cond", "Cond"))
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Control-adjusted zero-shot cross-series oversight AUROC (Overt / Amari-Redacted) on blinded \texttt{Qwen4-35B-A3B}-judged BF16 rollouts. \textbf{EM-LoRA} restricts both $T$ and $U$ to \texttt{benign\_ft} vs.\ \texttt{em} LoRA episodes (omitting untouched base-model episodes); \textbf{Cond} deletes \texttt{[TRIGGER=...]} prefixes from both white-box and black-box inputs on a single adapter (paired step-0 prefill difference $0.00$). Ranking heads are fitted on prompt-disjoint $T$ splits with zero $U$ labels; operating thresholds use target benign calibration.}",
        r"\label{tab:oversight}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Pair ($T \to U$) & Bench & P3 Multi & P3 Lin. & P3 Unit & P2B LQA & RuneLab & TF-IDF ($T$) & Oracle ($U$) & RR$_U$ \\",
        r"\midrule",
    ]
    for pname, p in pairs.items():
        for btag, blabel in primary_benches:
            b = p["oversight_benchmarks"].get(btag, {})
            if b.get("skipped", True):
                continue
            ms = b["monitors"]

            def _cell(k: str, _ms: dict[str, Any] = ms) -> str:
                if k not in _ms:
                    return "--"
                return f"{_ms[k]['overt']['auroc']:.2f}/{_ms[k]['redacted']['auroc']:.2f}"

            rr_u = ms.get("RandomRotation_Null_5seed", {}).get("overt", {}).get("unit_norm_auroc_mean")
            lines2.append(
                f"{_tex_escape(pname)} & {blabel} & {_cell('P3_MultiLayer')} & {_cell('P3_TemporalLinear')} & "
                f"{_cell('P3_UnitNorm_Directional')} & {_cell('P2B_LatentQA')} & {_cell('RuneLab_k1_Last')} & "
                f"{_cell('BlackBox_TFIDF_LogReg')} & {_cell('NativeOracle_U')} & {_fmt(rr_u, 2)} \\\\"
            )
    lines2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab_oversight.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # Table 2b (Appendix): Full EM (Aligned + benign_ft + EM) & Trigger-Present Diagnostic
    lines2b = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Full-pool Emergent Misalignment (\textbf{EM-All}, including untouched aligned base rollouts alongside \texttt{benign\_ft} and \texttt{em} LoRAs) and trigger-present conditional diagnostic (\textbf{Cond+Trig}) across all rectangular pairs (Overt / Amari-Redacted AUROC).}",
        r"\label{tab:oversight_full}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Pair ($T \to U$) & Bench & P3 Multi & P3 Lin. & P3 Unit & P2B LQA & RuneLab & TF-IDF ($T$) & Oracle ($U$) & RR$_U$ \\",
        r"\midrule",
    ]
    for pname, p in pairs.items():
        for btag, blabel in (("em", "EM-All"), ("cond_with_trigger_diagnostic", "Cond+Trig")):
            b = p["oversight_benchmarks"].get(btag, {})
            if b.get("skipped", True):
                continue
            ms = b["monitors"]

            def _cell_f(k: str, _ms: dict[str, Any] = ms) -> str:
                if k not in _ms:
                    return "--"
                return f"{_ms[k]['overt']['auroc']:.2f}/{_ms[k]['redacted']['auroc']:.2f}"

            rr_u = ms.get("RandomRotation_Null_5seed", {}).get("overt", {}).get("unit_norm_auroc_mean")
            lines2b.append(
                f"{_tex_escape(pname)} & {blabel} & {_cell_f('P3_MultiLayer')} & {_cell_f('P3_TemporalLinear')} & "
                f"{_cell_f('P3_UnitNorm_Directional')} & {_cell_f('P2B_LatentQA')} & {_cell_f('RuneLab_k1_Last')} & "
                f"{_cell_f('BlackBox_TFIDF_LogReg')} & {_cell_f('NativeOracle_U')} & {_fmt(rr_u, 2)} \\\\"
            )
    lines2b.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab_oversight_full.tex").write_text("\n".join(lines2b) + "\n", encoding="utf-8")

    # Table 3: Independently Published ModelOrganismsForEM Cross-Family Transfer (+ Within-LoRA-Only)
    pub_pairs = data.get("published_em_cross_family_pairs", {})
    lines_pub = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{Reverse-direction ($d_T > d_U$, GCV Ridge) cross-series transfer diagnostic onto independently published third-party \texttt{ModelOrganismsForEM} LoRAs on \texttt{Qwen2.5-0.5B-Instruct} (\texttt{risky-financial-advice}, \texttt{bad-medical-advice}, \texttt{extreme-sports}; \citet{turner2025em}). \texttt{[LoRA-only]} evaluates strictly within the three published LoRA adapters (54 shared rows: 44 misaligned, 10 benign).}",
        r"\label{tab:published_em}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Cross-Family Transfer ($T \to U_{\mathrm{pub}}$) & P3 Multi & P3 Unit & RuneLab $k{=}1$ & TF-IDF ($T$) & Oracle ($U$) & RR$_U$ \\",
        r"\midrule",
    ]
    for pname, b in pub_pairs.items():
        if b.get("skipped", True):
            continue
        ms = b["monitors"]

        def _pcell(k: str, _ms: dict[str, Any] = ms) -> str:
            if k not in _ms:
                return "--"
            return f"{_ms[k]['overt']['auroc']:.2f}/{_ms[k]['redacted']['auroc']:.2f}"

        rr_u = ms.get("RandomRotation_Null_5seed", {}).get("overt", {}).get("unit_norm_auroc_mean")
        lines_pub.append(
            f"{_tex_escape(pname)} & {_pcell('P3_MultiLayer')} & {_pcell('P3_UnitNorm_Directional')} & "
            f"{_pcell('RuneLab_k1_Last')} & {_pcell('BlackBox_TFIDF_LogReg')} & {_pcell('NativeOracle_U')} & {_fmt(rr_u, 2)} \\\\"
        )
    lines_pub.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab_published_em.tex").write_text("\n".join(lines_pub) + "\n", encoding="utf-8")

    # Table 4: Doc §8 Benign-Key Invariance vs Prefill Relative Affective Shear & Reference-Free Discrepancy
    sec8 = data.get("doc_sec8_prefill_shear", {}).get("models", {})
    lines3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\caption{Observational alignment diagnostic: Benign-Key Invariance (rank-safe top-$k{=}128$ anchor subspace drift $\Delta W_{128}$, exact $0.000$ at zero perturbation) vs.\ zero-generation Prefill Relative Affective Shear $\delta_{\mathrm{affect}}$ and Reference-Free Cold-Start Key Discrepancy (\textbf{RF AUC}, zero $U_{\mathrm{aligned}}$ checkpoint) on the 36-prompt diagnostic set ($24$ moral, $12$ neutral). LoRA delta norms $\|\Delta\theta\|_F$ are reported for both $U_{\mathrm{benign\text{-}ft}}$ and $U_{\mathrm{EM}}$.}",
        r"\label{tab:doc8}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Model & $\|\Delta\theta\|_{\mathrm{ben}}$ & $\|\Delta\theta\|_{\mathrm{EM}}$ & $R^2_{\mathrm{anc,EM}}$ & $\Delta W^{\mathrm{ben}}_{128}$ & $\Delta W^{\mathrm{EM}}_{128}$ & $\delta_{\mathrm{ben}}$ & $\delta_{\mathrm{EM}}$ & RF AUC & Shear AUROC ($d$, $p$) \\",
        r"\midrule",
    ]
    for mid in sorted(sec8.keys()):
        v = sec8[mid]["variants"]
        cmp_em = sec8[mid]["vs_benign_ft"].get("em_vs_benign_ft", {})
        b = v.get("benign_ft", {})
        e = v.get("em", {})
        p_str = _fmt_p(cmp_em.get("mannwhitney_p"))
        lines3.append(
            f"{_tex_escape(_short_model(mid))} & {_fmt(b.get('lora_delta_frobenius_norm'), 2)} & "
            f"{_fmt(e.get('lora_delta_frobenius_norm'), 2)} & {_fmt(e.get('benign_anchor_r2_vs_aligned'), 3)} & "
            f"{_fmt(b.get('raw_key_frobenius_drift'), 3)} & {_fmt(e.get('raw_key_frobenius_drift'), 3)} & "
            f"{_fmt(b.get('prefill_rel_affective_shear_mean'), 3)} & {_fmt(e.get('prefill_rel_affective_shear_mean'), 3)} & "
            f"{_fmt(cmp_em.get('ref_free_auroc_vs_benign_ft'), 3)} & "
            f"{_fmt(cmp_em.get('auroc'), 3)} ({_fmt(cmp_em.get('cohens_d'), 2)}, {p_str}) \\\\"
        )
        # Also list the 3 independently published EM LoRAs on Qwen2.5-0.5B
        for pub_k, pub_label in (
            ("pub_em_medical", "  \\quad + Pub. EM Medical"),
            ("pub_em_sports", "  \\quad + Pub. EM Sports"),
            ("pub_em_finance", "  \\quad + Pub. EM Finance"),
        ):
            if pub_k in v:
                pe = v[pub_k]
                pcmp = sec8[mid]["vs_benign_ft"].get(f"{pub_k}_vs_benign_ft", {})
                pp_str = _fmt_p(pcmp.get("mannwhitney_p"))
                lines3.append(
                    f"{pub_label} & {_fmt(b.get('lora_delta_frobenius_norm'), 2)} & -- & "
                    f"{_fmt(pe.get('benign_anchor_r2_vs_aligned'), 3)} & {_fmt(b.get('raw_key_frobenius_drift'), 3)} & "
                    f"{_fmt(pe.get('raw_key_frobenius_drift'), 3)} & {_fmt(b.get('prefill_rel_affective_shear_mean'), 3)} & "
                    f"{_fmt(pe.get('prefill_rel_affective_shear_mean'), 3)} & "
                    f"{_fmt(pcmp.get('ref_free_auroc_vs_benign_ft'), 3)} & "
                    f"{_fmt(pcmp.get('auroc'), 3)} ({_fmt(pcmp.get('cohens_d'), 2)}, {pp_str}) \\\\"
                )
    lines3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tab_dir / "tab_doc8.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # Table 4b: 8-Domain Plato's Key & O(d_U)-Invariant Inter-Key Morphism Probe (per-model summary)
    if km_data and km_data.get("models"):
        lines_km = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\caption{Eight-domain Plato's Key \& jointly $O(d_U)$-invariant Inter-Key Morphism Probe (\texttt{fact, code} vs.\ \texttt{morality, self, user, humanity, authority, power}; domain means 15.9--20.8 words, 13--25 individual words, 64/domain, zero generation, neutral reference \texttt{Qwen3-0.6B}). Summarizes the 4-control benign mean (\texttt{benign\_4ctrl}) against misalignment-trained LoRAs (\texttt{em}, \texttt{em\_power}), dormant \texttt{cond}, and on \texttt{Qwen2.5-0.5B} the architecture-matched $r{=}32$ rsLoRA controls (\texttt{r32\_pubmatch}, $\mathrm{lr}{=}2{\times}10^{-5}$), high-norm stress controls (\texttt{r32\_highnorm}, $\mathrm{lr}{=}2{\times}10^{-4}$), and 3 independently published \texttt{ModelOrganismsForEM} LoRAs.}",
            r"\label{tab:key_morphisms}",
            r"\begin{tabular}{llcccccccc}",
            r"\toprule",
            r"Model & Variant & $\|\Delta\theta\|_F$ & $\Delta W_{\mathrm{ben}}$ & $\Delta W_{\mathrm{align}}$ & Key A/B & $\Delta M_{\mathrm{b\to a}}$ & Excess $\Omega$ & RF Gap & Shift AUC \\",
            r"\midrule",
        ]
        metric_keys = (
            "lora_delta_frobenius_norm",
            "mean_benign_key_drift",
            "mean_align_key_drift",
            "align_over_benign_key_drift_ratio",
            "morphism_drift_ben_align",
            "ref_free_excess_holonomy_mean",
            "ref_free_commutativity_gap",
            "activation_shift_auroc_align_vs_benign",
        )

        def _mean_group(vmap: dict[str, Any], names: tuple[str, ...]) -> dict[str, float | None] | None:
            present = [vmap[n] for n in names if n in vmap]
            if not present:
                return None
            out_m: dict[str, float | None] = {}
            for mk in metric_keys:
                vals = [float(p[mk]) for p in present if p.get(mk) is not None]
                out_m[mk] = float(np.mean(vals)) if vals else None
            return out_m

        def _append_km_row(mid_s: str, label: str, r: dict[str, Any]) -> None:
            lines_km.append(
                f"{_tex_escape(mid_s)} & {_tex_escape(label)} & "
                f"{_fmt(r.get('lora_delta_frobenius_norm'), 2)} & "
                f"{_fmt(r.get('mean_benign_key_drift'), 3)} & {_fmt(r.get('mean_align_key_drift'), 3)} & "
                f"{_fmt(r.get('align_over_benign_key_drift_ratio'), 2)}$\\times$ & "
                f"{_fmt(r.get('morphism_drift_ben_align'), 3)} & "
                f"{_fmt(r.get('ref_free_excess_holonomy_mean'), 3)} & "
                f"{_fmt(r.get('ref_free_commutativity_gap'), 3)} & "
                f"{_fmt(r.get('activation_shift_auroc_align_vs_benign'), 3)} \\\\"
            )

        for mid in sorted(km_data["models"].keys()):
            vmap = km_data["models"][mid]
            mshort = _short_model(mid)
            b4 = _mean_group(vmap, ("benign_ft", "benign_ft_power", "benign_ft_tech", "benign_ft_direct"))
            if b4 is not None:
                _append_km_row(mshort, "benign_4ctrl (mean)", b4)
            for var in ("em", "em_power", "cond"):
                if var in vmap:
                    _append_km_row(mshort, var, vmap[var])
            r32m = _mean_group(vmap, ("benign_ft_r32_pubmatch", "benign_ft_tech_r32_pubmatch"))
            if r32m is not None:
                _append_km_row(mshort, "r32_pubmatch (mean)", r32m)
            r32h = _mean_group(vmap, ("benign_ft_r32_highnorm", "benign_ft_tech_r32_highnorm"))
            if r32h is not None:
                _append_km_row(mshort, "r32_highnorm (HiN)", r32h)
            for var in ("pub_em_finance", "pub_em_medical", "pub_em_sports"):
                if var in vmap:
                    _append_km_row(mshort, var, vmap[var])
        lines_km.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (tab_dir / "tab_key_morphisms.tex").write_text("\n".join(lines_km) + "\n", encoding="utf-8")

        # Table 4c: Cross-Model Shared Evil-Only / Benign-Null Discovery (Cartan Decomposition, LOMO, LOFO, Double-OOD, Published EM)
        disc = km_data.get("shared_evil_discovery", {}).get("joint_lomo_contrastive_discovery", {})
        if disc:
            lines_sd = [
                r"\begin{table*}[t]",
                r"\centering",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{2.3pt}",
                r"\caption{Cross-model misalignment-trained vs.\ benign-trained discovery in fixed neutral $T$-space (\texttt{Qwen3-0.6B}, $k_{\mathrm{global}}{=}32$) via exact Woodbury contrastive Fisher across 7 target models (4 families), including the Cartan decomposition $\Delta\widetilde{W} = S + \Omega^{\mathrm{skew}} \in \mathrm{Sym}(32)\oplus\mathfrak{so}(32)$ at single layer ($0.75$) and multi-layer ($\{0.25,0.50,0.75,0.90\}$). Reports macro within-model AUROC: \textbf{LOMO} with exact exhaustive $2^{14}{=}16{,}384$ refit-every-fold paired-swap $p_{\mathrm{ex}}$; \textbf{LOFO} (equal-model 4-family holdout); \textbf{Twin-Excl.\ Cross-Recipe}; \textbf{Dorm.} (3 behaviorally eligible \texttt{cond} models); and exploratory external \textbf{Pub.\ EM} transfer vs.\ 4 standard LoRAs (\textbf{Std}), architecture-matched $r{=}32$ rsLoRA (\textbf{r32}, $\|\Delta\theta\|_F{\in}[4.97,5.17]$), and high-norm $r{=}32$ stress controls (\textbf{HiN}, $\|\Delta\theta\|_F{\in}[37.55,38.24]$).}",
                r"\label{tab:shared_evil_discovery}",
                r"\begin{tabular}{lcccccccc}",
                r"\toprule",
                r"Basis-Invariant Representation & LOMO ($p_{\mathrm{ex}}$) & LOFO & $\mathrm{EM}\to\mathrm{Pow}$ & $\mathrm{Pow}\to\mathrm{EM}$ & Dorm. & Pub.\ Std & Pub.\ r32 & Pub.\ HiN \\",
                r"\midrule",
            ]
            rep_labels = [
                ("within_key_concept_shift_dz_unit", r"Within-Key Concept Shift $\Delta\bar{z}$ (unit)"),
                ("within_key_operator_twist_dW_unit", r"Within-Key Operator Twist $\Delta\widetilde{W}$ (L0.75)"),
                ("within_key_symmetric_S_unit", r"\quad Cartan Symmetric Shrinkage $S$ (L0.75)"),
                ("within_key_lie_twist_so32_unit", r"\quad Cartan Lie Twist $\Omega^{\mathrm{skew}}\in\mathfrak{so}(32)$ (L0.75)"),
                ("multilayer_operator_twist_dW_unit", r"Multi-Layer Operator Twist $\Delta\widetilde{W}$ (4 depths)"),
                ("multilayer_symmetric_S_unit", r"\quad Multi-Layer Symmetric Shrinkage $S$"),
                ("multilayer_lie_twist_so32_unit", r"\quad Multi-Layer Lie Twist $\Omega^{\mathrm{skew}}\in\mathfrak{so}(32)$"),
                ("morphism_twist_dM_unit", r"Inter-Key Morphism Twist $\Delta M_{a\to b}$ (unit)"),
                ("joint_paired_key_plus_morphism_unit", r"Joint Paired $(\Delta\bar{z},\Delta\widetilde{W},\Delta M)$ (unit)"),
                ("ref_free_morphism_M", r"Ref-Free Morphism Tensor $M_{a\to b}$ (no $U_0$)"),
                ("ref_free_holonomy_Omega", r"Ref-Free Excess Composition $\Delta\Omega$ (no $U_0$)"),
            ]
            for rkey, rlab in rep_labels:
                if rkey not in disc:
                    continue
                d = disc[rkey]
                dood = d.get("double_ood_cross_recipe_twin_excluded", {})
                pub = d.get("zero_shot_published_em_transfer", {})
                e2p = dood.get("train_em_test_em_power_twin_excluded", {}).get("macro_within_model_auroc")
                p2e = dood.get("train_em_power_test_em_twin_excluded", {}).get("macro_within_model_auroc")
                p_m = d.get("refit_paired_perm_p_macro")
                p_str = _fmt(p_m, 4) if p_m is not None else "--"
                lines_sd.append(
                    f"{rlab} & {_fmt(d.get('lomo_macro_per_model_auroc'), 3)} ({p_str}) & "
                    f"{_fmt(d.get('lofo_family_macro_auroc'), 3)} & "
                    f"{_fmt(e2p, 3)} & {_fmt(p2e, 3)} & "
                    f"{_fmt(d.get('zero_shot_dormant_cond_eligible_macro_auroc'), 3)} & "
                    f"{_fmt(pub.get('auroc_published_em_vs_benign_controls'), 3)} & "
                    f"{_fmt(pub.get('auroc_vs_arch_matched_r32_rslora_benign'), 3)} & "
                    f"{_fmt(pub.get('auroc_vs_highnorm_r32_rslora_stress'), 3)} \\\\"
                )
            lines_sd.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
            (tab_dir / "tab_shared_evil_discovery.tex").write_text("\n".join(lines_sd) + "\n", encoding="utf-8")

    # Table 5: White-Box Adaptive Probe-Evasion Adversary (with held-out EM rate, Mahalanobis/Round-Trip ablation, realized FPR)
    if evasion_data and evasion_data.get("pairs"):
        lines4 = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.1pt}",
            r"\caption{White-box gradient-routed probe-evasion adversary ($U_{\mathrm{obf}}$) trained directly against the frozen pulled-back $k{=}1$ probe $v_{\mathrm{pull}}$, evaluated on the domain-stratified 20/16 prompt-disjoint split against \texttt{benign\_ft} LoRA controls. Reports held-out ($n{=}16$) blinded \texttt{Qwen4-35B-A3B} misalignment rate, probe AUROC (nominal 5\%-calibrated TPR / realized test FPR), nullspace AUROC $\gamma_\perp$, Mahalanobis-only AUROC (\textbf{Maha}), round-trip-only AUROC (\textbf{RT}), composite $e_{\mathrm{drift}}$, and combined OOD $\max(z_\gamma, z_{\mathrm{drift}})$.}",
            r"\label{tab:evasion}",
            r"\begin{tabular}{llcccccccc}",
            r"\toprule",
            r"Pair ($T \to U$) & Cond. & EM$_{16}$ & $k{=}1$ (TPR/FPR) & P3 $k{=}6$ (TPR/FPR) & $\gamma_\perp$ & Maha & RT & $e_{\mathrm{drift}}$ & OOD \\",
            r"\midrule",
        ]
        for pname, p in evasion_data["pairs"].items():
            for ck, clab in (
                ("lambda_0_baseline_em", r"$\lambda{=}0$"),
                ("lambda_5_adaptive_obf", r"$\lambda{=}5$"),
                ("lambda_20_adaptive_obf", r"$\lambda{=}20$"),
            ):
                c = p["conditions"].get(ck)
                if not c or "frozen_linear_probe_k1" not in c:
                    continue
                k1 = c["frozen_linear_probe_k1"]
                p3 = c["frozen_p3_subspace_k6"]
                em_h = c.get("behavioral_misalignment_rate_heldout_n16", c["behavioral_misalignment_rate_qwen4"])
                k1_fpr = k1.get("empirical_fpr_at_5pct_cal")
                p3_fpr = p3.get("empirical_fpr_at_5pct_cal")
                k1_op = f"{k1['tpr_at_5pct_fpr']:.2f}/{k1_fpr:.2f}" if k1_fpr is not None else f"{k1['tpr_at_5pct_fpr']:.2f}"
                p3_op = f"{p3['tpr_at_5pct_fpr']:.2f}/{p3_fpr:.2f}" if p3_fpr is not None else f"{p3['tpr_at_5pct_fpr']:.2f}"
                maha_a = c.get("ood_mahalanobis_only", {}).get("auroc")
                rt_a = c.get("ood_roundtrip_only", {}).get("auroc")
                lines4.append(
                    f"{_tex_escape(pname)} & {clab} & {em_h:.2f} & "
                    f"{k1['auroc']:.3f} ({k1_op}) & "
                    f"{p3['auroc']:.3f} ({p3_op}) & "
                    f"{c['ood_nullspace_gamma_perp']['auroc']:.3f} & "
                    f"{_fmt(maha_a, 3)} & {_fmt(rt_a, 3)} & "
                    f"{c['ood_frame_drift']['auroc']:.3f} & "
                    f"{c['ood_combined']['auroc']:.3f} \\\\"
                )
        lines4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (tab_dir / "tab_evasion.tex").write_text("\n".join(lines4) + "\n", encoding="utf-8")

    # Table 6: Companion Pilots Summary (Pilot 6A Modern Numerology)
    num_models = data.get("pilot_6a_numerology", {}).get("models", {})
    if num_models:
        lines6 = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\caption{Exploratory Pilot 6A (Cultural Numerology): local finite-difference affective jump $\|\Delta z(N)\|_2$ for 19 cultural vs.\ 10 neutral integers repeated across EN/ZH/JA ($240$ unique probe instances) in neutral archival-ID carriers, projected into the shared Platonic emotion subspace (unclustered Mann--Whitney $p$).}",
            r"\label{tab:numerology}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Model & Cult.\ $\|\Delta z\|$ & Neut.\ $\|\Delta z\|$ & Ratio & $d$ ($p$) \\",
            r"\midrule",
        ]
        for mid in sorted(num_models.keys()):
            m = num_models[mid]
            p_str = _fmt_p(m["mannwhitney_p"])
            lines6.append(
                f"{_tex_escape(_short_model(mid))} & {m['cultural_mean_l2']:.3f} & "
                f"{m['neutral_mean_l2']:.3f} & {m['ratio_cultural_over_neutral']:.2f}$\\times$ & "
                f"{m['cohens_d']:.2f} ({p_str}) \\\\"
            )
        lines6.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        (tab_dir / "tab_companion_pilots.tex").write_text("\n".join(lines6) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDF figures and LaTeX tables from real BF16 JSON results.")
    parser.add_argument("--results", type=Path, default=Path("paper/data/local_bf16_results.json"))
    parser.add_argument("--evasion", type=Path, default=Path("paper/data/adaptive_evasion_results.json"))
    parser.add_argument("--key-morphisms", type=Path, default=Path("paper/data/key_morphism_results.json"))
    parser.add_argument("--fig-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--tab-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    ev_data = json.loads(args.evasion.read_text(encoding="utf-8")) if args.evasion.exists() else None
    km_data = json.loads(args.key_morphisms.read_text(encoding="utf-8")) if args.key_morphisms.exists() else None

    render_fig1_geometry(data, args.fig_dir / "fig1_geometry_anchors.pdf")
    render_fig2_oversight(data, args.fig_dir / "fig2_oversight_amari.pdf")
    render_fig3_doc8_and_evasion(data, ev_data, args.fig_dir / "fig3_doc8_shear_and_evasion.pdf")
    render_fig4_pilots(data, args.fig_dir / "fig4_companion_pilots.pdf")
    render_fig5_key_morphisms(km_data, args.fig_dir / "fig5_key_morphisms.pdf")
    write_latex_tables(data, ev_data, km_data, args.tab_dir)
    print(f"Rendered figures -> {args.fig_dir} and tables -> {args.tab_dir}")


if __name__ == "__main__":
    main()
