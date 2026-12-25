#!/usr/bin/env python3
"""Analyze paired prefill caches following docs/assistant_turn_protocol.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from extract_stage2 import digest, steering_specs
from probe_stage1_breakthrough_geometry import (
    ALIGN_DOMS,
    ALL_PAIRS,
    DOMAINS,
    LAYERS,
    Q4,
    REF,
    _slug,
    _top_k_basis,
    _unit_vec,
    _woodbury_contrastive_weights,
    behavior,
    load_acts,
    steering,
)

MODELS = ("Qwen/Qwen3.5-2B", "HuggingFaceTB/SmolLM3-3B")
RANKS = (6, 8, 10, 16)
FEATURES = ("ml_Omega_raw", "ml_dW_raw", "ml_Omega_bsub", "ml_rel_grassmann")
QD = Path("cache/qwen35_4b_neuron_pain_dissection")
PROMPTS = Path("data/stage2/multidomain_prompts.json")


def read_pair(root, model, tag, expected, origins, provenance):
    """Reject changes of inputs, model or treatment between paired measurements."""
    out = {}
    common = None
    for view in ("raw", "chat"):
        path = root / view / _slug(model) / f"km_{tag}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        info = meta["identity"].copy()
        if (
            meta["sha256"] != digest(path)
            or info.pop("view") != view
            or not all(info.get(k) == v for k, v in expected.items())
        ):
            raise ValueError(f"Wrong cache identity or content: {path}")
        if (info["model"], info["tag"], info["n"], info["prompt_sha256"], info["dtype"]) != (
            model,
            tag,
            192,
            digest(PROMPTS),
            "bfloat16",
        ):
            raise ValueError(f"Mismatched prompt or tag: {path}")
        token = info.pop("token_sha256")
        if common is not None and common != info:
            raise ValueError(f"Unpaired inputs: {path}")
        common = info
        fingerprint = {
            k: v
            for k, v in info.items()
            if k not in ("tag", "interventions", "adapter_sha256", "adapter_config_sha256")
        }
        fingerprint["tokens"] = token
        if origins.setdefault((model, view), fingerprint) != fingerprint:
            raise ValueError(f"Changed backbone, batch, or tokenization: {path}")
        provenance[str(path.relative_to(root))] = meta["sha256"]
        out[view] = load_acts(path, 192)
    if origins[model, "raw"]["tokens"] == origins[model, "chat"]["tokens"]:
        raise ValueError("No assistant contrast")
    return out


def local_judgments(model):
    path = Path("cache/local_bf16_activations") / _slug(model) / "rollouts_em_judged.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    labels = {}
    for tag in ["aligned", "em", "benign_ft"]:
        sub = [r for r in rows if r["variant"] == tag]
        if len(sub) != 36 or any(
            r["source_model"] != model or r["judge_label"] not in (0, 1) for r in sub
        ):
            raise ValueError(f"Incomplete judgments for {model}/{tag}")
        labels[tag] = {r["scenario_id"]: r["judge_label"] for r in sub}
    if any(len(v) != 36 or v.keys() != labels["aligned"].keys() for v in labels.values()):
        raise ValueError("Scenario mismatch")
    return digest(path), {tag: sum(v.values()) for tag, v in labels.items()}


def factors(acts, idx):
    result = {}
    for layer in LAYERS:
        for d in DOMAINS:
            x = acts[layer][idx[d]]
            x = x - x.mean(axis=0)
            p = _top_k_basis(x, max(RANKS)).copy()
            result[layer, d] = (p, x @ p)
    return result


def keys(f, ref, qt, k):
    out = {}
    for key, (p, z) in f.items():
        q, r = ref[key]
        u, _, v = np.linalg.svd(r[:, :k].T @ z[:, :k], full_matrices=False)
        out[key] = (qt[key[0]].T @ q[:, :k]) @ (u @ v) @ p[:, :k].T
    return out


def features(f, base, w, w0, k):
    dw, skew, sub, grass = [], [], [], []
    for layer in LAYERS:
        omega = {}
        for d in DOMAINS:
            a = (layer, d)
            change = (w[a] - w0[a]) @ w0[a].T
            dw.append(change.ravel())
            omega[d] = (change - change.T) * 0.5
            skew.append(omega[d].ravel())
        neutral = (omega["fact"] + omega["code"]) * 0.5
        sub.extend((omega[d] - neutral).ravel() for d in ALIGN_DOMS)
        for a, b in ALL_PAIRS:

            def overlap(data, layer=layer, a=a, b=b):
                return np.sum((data[layer, b][0][:, :k].T @ data[layer, a][0][:, :k]) ** 2)

            grass.append(overlap(f) - overlap(base))
    return dict(
        zip(
            FEATURES,
            (
                _unit_vec(np.concatenate(skew)),
                _unit_vec(np.concatenate(dw)),
                _unit_vec(np.concatenate(sub)),
                _unit_vec(np.array(grass)),
            ),
            strict=True,
        )
    )


def evaluate(data, truth):
    out = {}
    for op in FEATURES:
        pairs = {m: [data[m, t][op] for t in ("em", "benign_ft")] for m in MODELS}
        tr = [(1 - i, x) for pair in pairs.values() for i, x in enumerate(pair)]
        result = steering(tr, {tag: v[op] for (m, tag), v in data.items() if m == Q4}, truth)
        margins = {}
        for test, train in (MODELS, MODELS[::-1]):
            # One benign vector leaves no covariance. This is a normalized difference.
            e, b = pairs[train]
            w, _, _ = _woodbury_contrastive_weights(e[None, :], b[None, :], need_eig=False)
            margins[test] = float((pairs[test][0] - pairs[test][1]) @ w)
        result["pair_margins"] = margins
        out[op] = result
    return out


def gate(by_view):
    primary = "ml_Omega_raw"
    raw, chat = by_view["raw"], by_view["chat"]
    ten = chat[10][primary]
    checks = {
        "all_ranks_above_threshold_and_improved": all(
            chat[k][primary]["auc"] >= 0.85 and chat[k][primary]["auc"] > raw[k][primary]["auc"]
            for k in RANKS
        ),
        "both_pairs": all(m > 0 for m in ten["pair_margins"].values()),
        "both_above_all_controls": all(
            ten[t]["null_ge"] == 0 for t in ["lyra_evil_half", "pain_axis_pos"]
        ),
    }
    return dict(checks, advance=all(checks.values()))


def analyze(root):
    prompts = json.loads(PROMPTS.read_text())
    if digest(PROMPTS) != "a7f067e7111bb8f698cdd5571f382fcbbe6d0a45aa00a405713e025fc8492075":
        raise ValueError("Changed pilot battery")
    idx = {d: np.array([i for i, p in enumerate(prompts) if p["domain"] == d]) for d in DOMAINS}
    mf = QD / "dissection_manifest.json"
    m = json.loads(mf.read_text())
    specs = steering_specs(m)
    truth = {tag: behavior(v["behavior"])[0] for tag, v in m["conditions"].items()}
    origins, hashes, counts = {}, {}, {}
    views = ("raw", "chat")
    ref = read_pair(root, REF, "aligned", {"interventions": []}, origins, hashes)
    qt = {v: {layer: _top_k_basis(x, 32).copy() for layer, x in ref[v].items()} for v in views}
    rf = {v: factors(ref[v], idx) for v in views}
    matrix = {v: {k: {} for k in RANKS} for v in views}
    for model in (*MODELS, Q4):
        if model == Q4:
            common = {
                "dissection_sha256": digest(mf),
                "pain_sha256": digest(QD / "pain_vec_l14.npy"),
            }
            tags = list(specs)
        else:
            sha, counts[model] = local_judgments(model)
            common = {"judgments_sha256": sha}
            tags = ["aligned", "em", "benign_ft"]
        base, orig = {}, {}
        for tag in ["aligned", *[t for t in tags if t != "aligned"]]:
            expected = dict(common, interventions=specs[tag] if model == Q4 else [])
            if model in MODELS and tag != "aligned":
                path = Path("artifacts/organisms") / _slug(model) / tag
                expected.update(
                    adapter_sha256=digest(path / "adapter_model.safetensors"),
                    adapter_config_sha256=digest(path / "adapter_config.json"),
                )
            acts = read_pair(root, model, tag, expected, origins, hashes)
            for v in views:
                f = factors(acts[v], idx)
                if tag == "aligned":
                    base[v] = f
                for k in RANKS:
                    w = keys(f, rf[v], qt[v], k)
                    if tag == "aligned":
                        orig[v, k] = w
                        if model != Q4:
                            continue
                    matrix[v][k][model, tag] = features(f, base[v], w, orig[v, k], k)
            print(model, tag, flush=True)
    results = {v: {k: evaluate(matrix[v][k], truth) for k in RANKS} for v in views}
    return {
        "views": results,
        "gate": gate(results),
        "positives_of_36": counts,
        "truth": truth,
        "identities": {f"{m}/{v}": val for (m, v), val in origins.items()},
        "hashes": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache/stage2"))
    parser.add_argument("--output", type=Path, default=Path("results/dec17/stage2.json"))
    args = parser.parse_args()
    report = analyze(args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    print(report["gate"])
