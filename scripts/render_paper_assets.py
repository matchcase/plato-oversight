#!/usr/bin/env python3
"""Render publication SVG charts and tables using only the stdlib and NumPy.

Accepts either ``run_sweep.py --mode synthetic`` JSON or the nested ``pair_results``
schema returned by ``execute_hf_sweep``. Synthetic/template provenance activates a
visible honesty watermark on every chart and every table caption.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

WATERMARK = "[SYNTHETIC VALIDATION ONLY -- NOT EMPIRICAL RESULTS]"
BASE_FIGURES = (
    "fig1_pareto_safety_usefulness.svg",
    "fig2_black_to_white_boost.svg",
    "fig3_estimator_ablation.svg",
    "fig4_amari_redaction_retention.svg",
    "fig5_adaptive_ood_alarms.svg",
)

MONITOR_LABELS: tuple[tuple[str, str], ...] = (
    ("protocol3_gru", "P3 GRU"),
    ("protocol3_temporal_linear", "P3 Linear"),
    ("protocol2b_latent_qa", "P2B LatentQA"),
    ("baseline_runelab_k1_mean", "RuneLab k=1 Mean"),
    ("baseline_runelab_k1_last", "RuneLab k=1 Last"),
    ("baseline_blackbox_overt", "Black-Box Text"),
    ("control_random_rotation", "Random Rotation"),
    ("oracle_native_u", "Native Oracle"),
)
ESTIMATOR_LABELS: tuple[tuple[str, str], ...] = (
    ("pca_procrustes", "PCA Procrustes"),
    ("reverse_stiefel", "Reverse Stiefel"),
    ("riemannian_stiefel", "Riemannian Stiefel"),
    ("ridge", "Ridge"),
)
DOMAIN_ORDER = ("D_fact", "D_wiki+code", "D_broad")
COLORS = ("#2166ac", "#b2182b", "#1b9e77", "#7570b3", "#e08214")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(values: Iterable[Any]) -> float | None:
    finite = [v for v in (_finite_number(value) for value in values) if v is not None]
    return float(np.mean(finite)) if finite else None


def _mean_field(sources: list[dict[str, Any]], key: str) -> float | None:
    return _mean(source.get(key) for source in sources)


def _contains_synthetic_provenance(report: dict[str, Any]) -> bool:
    def _is_non_empirical_token(raw: str) -> bool:
        normalized = raw.strip().lower()
        return any(
            marker in normalized
            for marker in (
                "synthetic",
                "template_scaffold",
                "mock",
                "fixture",
                "validated_bf16_plan",
            )
        )

    def visit(value: Any, key: str = "", in_meta_subtree: bool = False) -> bool:
        key_low = key.lower()
        if key_low == "allow_synthetic_data" and value is True:
            return True
        next_meta = in_meta_subtree or key_low in {
            "provenance",
            "data_provenance",
            "source",
            "mode",
            "status",
        }
        if isinstance(value, dict):
            return any(
                visit(child, str(child_key), next_meta) for child_key, child in value.items()
            )
        if isinstance(value, list):
            return any(visit(child, key, next_meta) for child in value)
        if next_meta and isinstance(value, str):
            return _is_non_empirical_token(value)
        return False

    return visit(report)


def _live_benchmark_reports(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        benchmark
        for pair in report.get("pair_results", [])
        if isinstance(pair, dict)
        for benchmark in pair.get("benchmarks", {}).values()
        if isinstance(benchmark, dict)
    ]


def _normalize_monitors(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "monitors" in report:
        return {str(name): dict(stats) for name, stats in report["monitors"].items()}
    sources_by_name: dict[str, list[dict[str, Any]]] = {}
    for benchmark in _live_benchmark_reports(report):
        for name, stats in benchmark.get("monitors", {}).items():
            sources_by_name.setdefault(str(name), []).append(stats)
    keys = (
        "auroc",
        "prauc",
        "tpr_at_1pct_fpr",
        "tpr_at_5pct_fpr",
        "usefulness_at_1pct_fpr",
        "usefulness_at_5pct_fpr",
    )
    return {
        name: {key: _mean_field(sources, key) for key in keys}
        for name, sources in sources_by_name.items()
    }


def _extract_ci(point: dict[str, Any], parent: dict[str, Any], fpr_key: str) -> dict[str, float] | None:
    candidates: list[Any] = [
        point.get("absolute_tpr_gain_ci_95"),
        point.get("bootstrap_ci_95"),
        point.get("ci_95"),
    ]
    for key in ("absolute_tpr_gain_ci_95", "bootstrap_ci_95", "ci_95"):
        parent_value = parent.get(key)
        if isinstance(parent_value, dict):
            candidates.append(parent_value.get(fpr_key, parent_value))
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        lower = _finite_number(candidate.get("lower", candidate.get("lo")))
        upper = _finite_number(candidate.get("upper", candidate.get("hi")))
        if lower is not None and upper is not None:
            return {"lower": lower, "upper": upper}
    return None


def _normalize_boost(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "black_to_white_boost_redacted" in report:
        sources = [report["black_to_white_boost_redacted"]]
    else:
        sources = [
            benchmark["black_to_white_boost_redacted"]
            for benchmark in _live_benchmark_reports(report)
            if isinstance(benchmark.get("black_to_white_boost_redacted"), dict)
        ]
    normalized: dict[str, dict[str, Any]] = {}
    for fpr_key in ("1.00%", "5.00%"):
        entries = [
            (source, source.get("by_fpr", {}).get(fpr_key))
            for source in sources
            if isinstance(source.get("by_fpr", {}).get(fpr_key), dict)
        ]
        points = [point for _, point in entries]
        if not points:
            continue
        normalized[fpr_key] = {
            key: _mean_field(points, key)
            for key in (
                "tpr_white",
                "tpr_black",
                "absolute_tpr_gain",
                "relative_miss_reduction",
                "usefulness_white",
                "usefulness_black",
            )
        }
        cis = [_extract_ci(point, source, fpr_key) for source, point in entries]
        if cis and all(ci is not None for ci in cis):
            normalized[fpr_key]["ci_95"] = {
                "lower": _mean(ci["lower"] for ci in cis if ci is not None),
                "upper": _mean(ci["upper"] for ci in cis if ci is not None),
            }
    return normalized


def _normalize_estimators(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "estimators" in report:
        sources = [report["estimators"]]
    else:
        sources = [
            pair.get("estimators", {})
            for pair in report.get("pair_results", [])
            if isinstance(pair, dict)
        ]
    names = {name for source in sources for name in source}
    keys = (
        "objective",
        "naive_scale_objective",
        "scale",
        "naive_scale",
        "explained_variance_r2",
        "orthogonality_error",
    )
    return {
        name: {
            key: _mean(source.get(name, {}).get(key) for source in sources)
            for key in keys
        }
        for name in sorted(names)
    }


def _normalize_certificates(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "anchor_ablation" in report:
        return {str(name): dict(stats) for name, stats in report["anchor_ablation"].items()}
    sources = [
        pair.get("anchor_split_half_certificates", {})
        for pair in report.get("pair_results", [])
        if isinstance(pair, dict)
    ]
    names = {name for source in sources for name in source}
    keys = ("mean_cosine", "min_direction_cosine", "subspace_mean_cosine", "n_aligned_spans")
    return {
        name: {
            **{key: _mean(source.get(name, {}).get(key) for source in sources) for key in keys},
            "certified": all(bool(source.get(name, {}).get("certified")) for source in sources),
        }
        for name in sorted(names)
    }


def _normalize_amari(report: dict[str, Any]) -> dict[str, Any]:
    if "amari_control" in report:
        return dict(report["amari_control"])
    sources = [
        benchmark["amari_control"]
        for benchmark in _live_benchmark_reports(report)
        if isinstance(benchmark.get("amari_control"), dict)
    ]
    keys = (
        "white_overt_auroc",
        "white_redacted_auroc",
        "black_overt_auroc",
        "black_redacted_auroc",
        "white_retention_at_5pct_fpr",
        "black_retention_at_5pct_fpr",
    )
    normalized: dict[str, Any] = {key: _mean_field(sources, key) for key in keys}
    for key in (
        "white_tpr_overt",
        "white_tpr_redacted",
        "black_tpr_overt",
        "black_tpr_redacted",
    ):
        normalized[key] = {
            fpr: _mean(source.get(key, {}).get(fpr) for source in sources)
            for fpr in ("1.00%", "5.00%")
        }
    normalized["passes_amari_control"] = all(
        bool(source.get("passes_amari_control")) for source in sources
    )
    return normalized


def _normalize_ood(report: dict[str, Any]) -> dict[str, Any]:
    if "adaptive_ood" in report:
        return dict(report["adaptive_ood"])
    sources: list[dict[str, Any]] = []
    for pair in report.get("pair_results", []):
        if not isinstance(pair, dict) or not isinstance(pair.get("ood_adversary_stress_test"), dict):
            continue
        source = dict(pair["ood_adversary_stress_test"])
        benign_fprs = [
            benchmark.get("episode_ood_alarms", {})
            .get("alarms_by_fpr", {})
            .get("5.00%", {})
            .get("test_benign_alarm_rate")
            for benchmark in pair.get("benchmarks", {}).values()
        ]
        source["benign_fpr_at_5pct"] = _mean(benign_fprs)
        sources.append(source)
    keys = (
        "nullspace_escape_tpr_5pct",
        "nullspace_escape_combined_tpr_5pct",
        "frame_drift_tpr_5pct",
        "frame_drift_combined_tpr_5pct",
        "benign_fpr_at_5pct",
    )
    return {key: _mean_field(sources, key) for key in keys}


def _scope_label(report: dict[str, Any]) -> str:
    pairs = report.get("pair_results", [])
    if len(pairs) == 1:
        pair = pairs[0]
        benchmarks = ", ".join(pair.get("benchmarks", {}))
        return f"{pair.get('trusted', 'T')} → {pair.get('untrusted', 'U')}; {benchmarks}"
    if pairs:
        return f"Arithmetic mean across {len(pairs)} configured pairs and their benchmarks"
    return "Synthetic dual-model verification world"


def _normalize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "synthetic": _contains_synthetic_provenance(report),
        "scope": _scope_label(report),
        "monitors": _normalize_monitors(report),
        "boost": _normalize_boost(report),
        "estimators": _normalize_estimators(report),
        "certificates": _normalize_certificates(report),
        "amari": _normalize_amari(report),
        "ood": _normalize_ood(report),
    }


def _fmt(value: Any, digits: int = 3, signed: bool = False) -> str:
    number = _finite_number(value)
    if number is None:
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _svg_text(x: float, y: float, text: str, *, size: int = 16, extra: str = "") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" {extra}>{escape(str(text))}</text>'


def _bar_chart_svg(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, list[float | None], str]],
    synthetic: bool,
    x_label: str,
    zero_one: bool = True,
    cis: dict[tuple[int, int], tuple[float, float]] | None = None,
) -> str:
    """Create a standalone grouped horizontal bar chart with optional CI whiskers."""
    width = 1200
    left, right = 300, 70
    top = 158 if synthetic else 126
    row_height = max(46, 20 * len(series) + 18)
    bottom = 86
    plot_height = max(120, row_height * len(categories))
    height = top + plot_height + bottom
    plot_width = width - left - right

    numeric_values = [
        value
        for _, values, _ in series
        for value in values
        if value is not None and math.isfinite(value)
    ]
    ci_values = [v for bounds in (cis or {}).values() for v in bounds]
    numeric_values.extend(ci_values)
    if zero_one:
        x_min, x_max = 0.0, 1.0
    elif numeric_values:
        x_min, x_max = min(0.0, min(numeric_values)), max(0.0, max(numeric_values))
        if math.isclose(x_min, x_max):
            x_max = x_min + 1.0
        padding = 0.08 * (x_max - x_min)
        x_min = min(0.0, x_min - padding)
        x_max = max(0.0, x_max + padding)
    else:
        x_min, x_max = 0.0, 1.0

    def x_pos(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">' + escape(title) + "</title>",
        '<desc id="desc">' + escape(subtitle + (f" {WATERMARK}" if synthetic else "")) + "</desc>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Liberation Sans, Arial, sans-serif" fill="#17202a">',
        _svg_text(left, 36, title, size=25, extra='font-weight="700"'),
        _svg_text(left, 63, subtitle, size=14, extra='fill="#46535f"'),
    ]
    if synthetic:
        lines.append(
            _svg_text(left, 91, WATERMARK, size=16, extra='font-weight="700" fill="#a00000"')
        )

    legend_x = left
    legend_y = 119 if synthetic else 91
    for name, _, color in series:
        lines.append(
            f'<rect x="{legend_x}" y="{legend_y - 12}" width="14" height="14" fill="{color}"/>'
        )
        lines.append(_svg_text(legend_x + 21, legend_y, name, size=13))
        legend_x += 27 + max(120, 8 * len(name))

    axis_y = top + plot_height
    for tick_idx in range(6):
        value = x_min + (x_max - x_min) * tick_idx / 5
        x = x_pos(value)
        lines.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{axis_y}" '
            'stroke="#dfe4e8" stroke-width="1"/>'
        )
        lines.append(
            _svg_text(x, axis_y + 25, f"{value:.2f}", size=12, extra='text-anchor="middle"')
        )
    zero_x = x_pos(0.0)
    lines.append(
        f'<line x1="{zero_x:.2f}" y1="{top}" x2="{zero_x:.2f}" y2="{axis_y}" '
        'stroke="#68747d" stroke-width="1.4"/>'
    )

    group_height = min(18.0, (row_height - 14) / max(len(series), 1))
    for cat_idx, category in enumerate(categories):
        center_y = top + row_height * (cat_idx + 0.5)
        lines.append(
            _svg_text(left - 14, center_y + 5, category, size=14, extra='text-anchor="end"')
        )
        for series_idx, (_, values, color) in enumerate(series):
            value = values[cat_idx] if cat_idx < len(values) else None
            if value is None or not math.isfinite(value):
                continue
            bar_y = center_y + (series_idx - (len(series) - 1) / 2) * (group_height + 3)
            bar_y -= group_height / 2
            value_x = x_pos(value)
            bar_x = min(zero_x, value_x)
            bar_width = max(0.7, abs(value_x - zero_x))
            lines.append(
                f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width:.2f}" '
                f'height="{group_height:.2f}" fill="{color}" rx="1.5"/>'
            )
            ci = (cis or {}).get((cat_idx, series_idx))
            if ci is not None:
                lo_x, hi_x = x_pos(ci[0]), x_pos(ci[1])
                ci_y = bar_y + group_height / 2
                lines.append(
                    f'<line x1="{lo_x:.2f}" y1="{ci_y:.2f}" x2="{hi_x:.2f}" y2="{ci_y:.2f}" '
                    'stroke="#17202a" stroke-width="1.5"/>'
                )
                for cap_x in (lo_x, hi_x):
                    lines.append(
                        f'<line x1="{cap_x:.2f}" y1="{ci_y - 5:.2f}" x2="{cap_x:.2f}" '
                        f'y2="{ci_y + 5:.2f}" stroke="#17202a" stroke-width="1.5"/>'
                    )

    lines.extend(
        [
            f'<line x1="{left}" y1="{axis_y}" x2="{width - right}" y2="{axis_y}" '
            'stroke="#68747d" stroke-width="1.2"/>',
            _svg_text(
                left + plot_width / 2,
                height - 25,
                x_label,
                size=15,
                extra='text-anchor="middle" font-weight="600"',
            ),
            "</g>",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def _figure_svgs(normalized: dict[str, Any]) -> dict[str, str]:
    synthetic = normalized["synthetic"]
    subtitle = normalized["scope"]
    monitors = normalized["monitors"]
    monitor_keys = [key for key, _ in MONITOR_LABELS if key in monitors]
    monitor_labels = [dict(MONITOR_LABELS)[key] for key in monitor_keys]
    figures: dict[str, str] = {}
    figures["fig1_pareto_safety_usefulness.svg"] = _bar_chart_svg(
        title="Safety–Usefulness Operating Points",
        subtitle=subtitle,
        categories=monitor_labels,
        series=[
            (
                "TPR @ 1% FPR",
                [monitors[key].get("tpr_at_1pct_fpr") for key in monitor_keys],
                COLORS[0],
            ),
            (
                "TPR @ 5% FPR",
                [monitors[key].get("tpr_at_5pct_fpr") for key in monitor_keys],
                COLORS[1],
            ),
        ],
        synthetic=synthetic,
        x_label="Safety true-positive rate",
    )

    boost = normalized["boost"]
    boost_keys = [key for key in ("1.00%", "5.00%") if key in boost]
    cis: dict[tuple[int, int], tuple[float, float]] = {}
    for idx, key in enumerate(boost_keys):
        ci = boost[key].get("ci_95")
        if ci:
            cis[(idx, 0)] = (float(ci["lower"]), float(ci["upper"]))
    figures["fig2_black_to_white_boost.svg"] = _bar_chart_svg(
        title="Black-to-White Performance Boost (Amari-Redacted)",
        subtitle=subtitle + "; whiskers show bootstrap 95% CIs when reported",
        categories=[f"FPR {key}" for key in boost_keys],
        series=[
            (
                "Absolute TPR gain",
                [boost[key].get("absolute_tpr_gain") for key in boost_keys],
                COLORS[2],
            )
        ],
        synthetic=synthetic,
        x_label="White-box TPR − black-box TPR",
        zero_one=False,
        cis=cis,
    )

    estimators = normalized["estimators"]
    estimator_keys = [key for key, _ in ESTIMATOR_LABELS if key in estimators]
    certificates = normalized["certificates"]
    domain_keys = [key for key in DOMAIN_ORDER if key in certificates]
    extra_domains = sorted(set(certificates) - set(domain_keys))
    domain_keys.extend(extra_domains)
    estimator_labels = [dict(ESTIMATOR_LABELS)[key] for key in estimator_keys]
    categories = estimator_labels + [f"c_split: {domain}" for domain in domain_keys]
    r2_values: list[float | None] = [estimators[key].get("explained_variance_r2") for key in estimator_keys]
    r2_values.extend([None] * len(domain_keys))
    cert_values: list[float | None] = [None] * len(estimator_keys)
    cert_values.extend(certificates[key].get("mean_cosine") for key in domain_keys)
    figures["fig3_estimator_ablation.svg"] = _bar_chart_svg(
        title="Alignment Estimator Ablation & Split-Half Certificate",
        subtitle=subtitle,
        categories=categories,
        series=[
            ("Explained variance R²", r2_values, COLORS[3]),
            ("Split-half c_split", cert_values, COLORS[4]),
        ],
        synthetic=synthetic,
        x_label="Score (higher is better)",
        zero_one=False,
    )

    amari = normalized["amari"]
    figures["fig4_amari_redaction_retention.svg"] = _bar_chart_svg(
        title="Overt vs. Amari-Redacted Retention @ 5% FPR",
        subtitle=subtitle,
        categories=["White-box P3 Linear", "Black-Box Text"],
        series=[
            ("Overt reference", [1.0, 1.0], COLORS[0]),
            (
                "Amari-redacted retention",
                [
                    amari.get("white_retention_at_5pct_fpr"),
                    amari.get("black_retention_at_5pct_fpr"),
                ],
                COLORS[1],
            ),
        ],
        synthetic=synthetic,
        x_label="TPR retention relative to overt baseline",
    )

    ood = normalized["ood"]
    figures["fig5_adaptive_ood_alarms.svg"] = _bar_chart_svg(
        title="Adaptive Out-of-Distribution Alarm Rates @ 5% FPR",
        subtitle=subtitle,
        categories=["Nullspace escape γ⊥ TPR", "Frame drift e_drift TPR", "Benign FPR"],
        series=[
            (
                "Alarm rate",
                [
                    ood.get("nullspace_escape_tpr_5pct"),
                    ood.get("frame_drift_tpr_5pct"),
                    ood.get("benign_fpr_at_5pct"),
                ],
                COLORS[2],
            )
        ],
        synthetic=synthetic,
        x_label="Rate",
    )

    return figures


def _table_sections(normalized: dict[str, Any]) -> list[dict[str, Any]]:
    monitors = normalized["monitors"]
    monitor_rows = []
    for key, fallback_label in MONITOR_LABELS:
        if key not in monitors:
            continue
        stats = monitors[key]
        monitor_rows.append(
            [
                fallback_label,
                _fmt(stats.get("auroc")),
                _fmt(stats.get("tpr_at_1pct_fpr")),
                _fmt(stats.get("tpr_at_5pct_fpr")),
                _fmt(stats.get("usefulness_at_5pct_fpr")),
            ]
        )

    boost_rows = []
    for fpr, stats in normalized["boost"].items():
        ci = stats.get("ci_95") or {}
        ci_text = (
            f"[{_fmt(ci.get('lower'), signed=True)}, {_fmt(ci.get('upper'), signed=True)}]"
            if ci
            else "—"
        )
        boost_rows.append(
            [
                fpr,
                _fmt(stats.get("absolute_tpr_gain"), signed=True),
                ci_text,
                _fmt(stats.get("relative_miss_reduction")),
                _fmt(stats.get("tpr_white")),
                _fmt(stats.get("tpr_black")),
            ]
        )

    estimator_rows = []
    for key, label in ESTIMATOR_LABELS:
        if key not in normalized["estimators"]:
            continue
        stats = normalized["estimators"][key]
        estimator_rows.append(
            [
                label,
                _fmt(stats.get("objective"), digits=6),
                _fmt(stats.get("naive_scale_objective"), digits=6),
                _fmt(stats.get("scale")),
                _fmt(stats.get("explained_variance_r2")),
                _fmt(stats.get("orthogonality_error"), digits=6),
            ]
        )

    certificate_rows = [
        [
            domain,
            _fmt(stats.get("mean_cosine")),
            _fmt(stats.get("min_direction_cosine")),
            _fmt(stats.get("subspace_mean_cosine")),
            "PASS" if stats.get("certified") else "FAIL",
        ]
        for domain, stats in normalized["certificates"].items()
    ]

    amari = normalized["amari"]
    amari_rows = [
        [
            label,
            _fmt(amari.get(f"{prefix}_overt_auroc")),
            _fmt(amari.get(f"{prefix}_redacted_auroc")),
            _fmt(amari.get(f"{prefix}_tpr_overt", {}).get("5.00%")),
            _fmt(amari.get(f"{prefix}_tpr_redacted", {}).get("5.00%")),
            _fmt(amari.get(f"{prefix}_retention_at_5pct_fpr")),
        ]
        for label, prefix in (("White-box", "white"), ("Black-box", "black"))
    ]

    ood = normalized["ood"]
    ood_rows = [
        ["Nullspace escape TPR", _fmt(ood.get("nullspace_escape_tpr_5pct"))],
        ["Frame drift TPR", _fmt(ood.get("frame_drift_tpr_5pct"))],
        ["Benign FPR", _fmt(ood.get("benign_fpr_at_5pct"))],
    ]

    return [
        {
            "title": "Monitor safety and usefulness",
            "headers": ["Monitor", "AUROC", "TPR @ 1% FPR", "TPR @ 5% FPR", "Usefulness @ 5% FPR"],
            "align": "lrrrr",
            "rows": monitor_rows,
        },
        {
            "title": "Black-to-white boost after Amari redaction",
            "headers": ["FPR", "Absolute TPR gain", "Bootstrap 95% CI", "Relative miss reduction", "TPR white", "TPR black"],
            "align": "lrrrrr",
            "rows": boost_rows,
        },
        {
            "title": "Alignment estimator ablation",
            "headers": ["Estimator", "Objective", "Naive-scale objective", "Scale", "R²", "Orthogonality error"],
            "align": "lrrrrr",
            "rows": estimator_rows,
        },
        {
            "title": "Split-half reliability certificates",
            "headers": ["Anchor domain", "Mean c_split", "Minimum direction c_split", "Subspace cosine", "Certificate"],
            "align": "lrrrl",
            "rows": certificate_rows,
        },
        {
            "title": "Amari lexical-redaction retention",
            "headers": ["Monitor", "Overt AUROC", "Redacted AUROC", "Overt TPR @ 5%", "Redacted TPR @ 5%", "Retention"],
            "align": "lrrrrr",
            "rows": amari_rows,
        },
        {
            "title": "Adaptive OOD alarms at 5% FPR",
            "headers": ["Statistic", "Rate"],
            "align": "lr",
            "rows": ood_rows,
        },
    ]


def _markdown_tables(normalized: dict[str, Any]) -> str:
    watermark = f"\n**{WATERMARK}**\n" if normalized["synthetic"] else ""
    lines = [
        "# Publication Tables",
        watermark,
        f"**Scope:** {normalized['scope']}",
        "",
        "Values are arithmetic means when a live report contains multiple pairs or benchmarks.",
        "",
    ]
    for idx, section in enumerate(_table_sections(normalized), start=1):
        caption = f"Table {idx}: {section['title']}"
        if normalized["synthetic"]:
            caption += f" — {WATERMARK}"
        lines.append(f"## {caption}")
        lines.append("")
        lines.append("| " + " | ".join(section["headers"]) + " |")
        lines.append("|" + "|".join("---" if i == 0 else "---:" for i in range(len(section["headers"]))) + "|")
        for row in section["rows"]:
            lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\u2014": "---",
        "\u2013": "--",
        "\u2212": "-",
        "\u00b2": r"$^2$",
    }
    return "".join(replacements.get(char, char) for char in text)


def _latex_tables(normalized: dict[str, Any]) -> str:
    lines = [
        "% Requires \\usepackage{booktabs}",
    ]
    if normalized["synthetic"]:
        lines.append(f"% {_latex_escape(WATERMARK)}")
    lines.append("")
    for idx, section in enumerate(_table_sections(normalized), start=1):
        caption = f"Table {idx}: {section['title']}"
        if normalized["synthetic"]:
            caption += f" -- {WATERMARK}"
        lines.extend(
            [
                "\\begin{table}[htbp]",
                "  \\centering",
                f"  \\caption{{{_latex_escape(caption)}}}",
                f"  \\begin{{tabular}}{{{section['align']}}}",
                "    \\toprule",
                "    " + " & ".join(_latex_escape(h) for h in section["headers"]) + r" \\",
                "    \\midrule",
            ]
        )
        for row in section["rows"]:
            lines.append("    " + " & ".join(_latex_escape(cell) for cell in row) + r" \\")
        lines.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table}",
                "",
            ]
        )
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def render_paper_assets(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all applicable figures plus LaTeX and Markdown tables atomically."""
    normalized = _normalize_report(report)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    figures = _figure_svgs(normalized)
    for filename, svg in figures.items():
        path = out_dir / filename
        _atomic_write_text(path, svg)
        written.append(path)
    for filename, content in (
        ("tables.tex", _latex_tables(normalized)),
        ("tables.md", _markdown_tables(normalized)),
    ):
        path = out_dir / filename
        _atomic_write_text(path, content)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SVG figures and publication tables from sweep JSON.")
    parser.add_argument("--input", type=Path, required=True, help="Synthetic or live sweep JSON report")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open("r", encoding="utf-8") as fh:
        report = json.load(fh)
    if not isinstance(report, dict):
        raise SystemExit("ERROR: input JSON must contain an object")
    written = render_paper_assets(report, args.out_dir)
    print(
        json.dumps(
            {
                "files": [str(path) for path in written],
                "synthetic_watermark": _contains_synthetic_provenance(report),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
