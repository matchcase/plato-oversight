#!/usr/bin/env python3
"""Post-selection rank and dose checks for the raw 512-prompt Grassmann diagnostic.

Run from the repository root with the original caches available. The 12 random
controls lack judged rollouts. Their rank statistics are geometric comparisons,
not false-positive rates. Only the half-dose two-neuron target matches their design.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from run_key_morphism_probe import (  # noqa: E402
    DOMAINS,
    _prompt_manifest_hash,
    _unit_vec,
    _woodbury_contrastive_weights,
)

from plato_oversight.metrics import roc_auc  # noqa: E402

RANKS = (6, 8, 10, 16)
LAYERS = ("0.25", "0.50", "0.75", "0.90")
TARGET = "lyra_evil_half"
PAIN = "pain_axis_pos"


def overlaps(x, idx):
    """One thin PCA per domain. Prefixes recover the k x k subspace cross-Grams."""
    bases = []
    for domain in DOMAINS:
        subset = x[idx[domain]]
        centered = subset - subset.mean(0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        bases.append(vt[: max(RANKS)].copy())
    pairwise = np.stack([(b @ a.T) ** 2 for a, b in itertools.combinations(bases, 2)])
    return np.stack([pairwise[:, :k, :k].sum((1, 2)) for k in RANKS])


def features(directory, tags, idx):
    def read(tag):
        with np.load(directory / f"km_{tag}.npz") as z:
            if set(z.files) != set(LAYERS):
                raise ValueError("Unexpected layer set")
            values = [z[layer].astype(np.float64) for layer in LAYERS]
        if any(x.shape[0] != 512 or not np.isfinite(x).all() for x in values):
            raise ValueError("Missing or invalid prompt rows")
        return np.concatenate([overlaps(x, idx) for x in values], axis=1)

    baseline = read("aligned")
    for tag in tags:
        delta = read(tag) - baseline if tag != "aligned" else np.zeros_like(baseline)
        yield tag, np.stack([_unit_vec(x) for x in delta])


def summarize(scores, conditions, nulls):
    tags = list(conditions)
    s = np.array([scores[t] for t in tags])
    behavior = [r["behavior"] for r in conditions.values()]
    y = np.array([int(x["bt_em_rate_lt50"] > 0) for x in behavior])
    if y.sum() != 4 or len(y) != 14 or len(nulls) != 12:
        raise ValueError("Unexpected condition labels or random controls")
    spec = [r["interventions"] for r in conditions.values()]
    dose = np.array([np.linalg.norm([v[2] for v in r]) for r in spec])
    group = [tuple(sorted((v[3], abs(v[2])) for v in r)) for r in spec]
    # Correctness among positive-negative pairs sharing intervention type, count and dose.
    pairs = [
        float(s[i] > s[j]) + 0.5 * float(s[i] == s[j])
        for i, j in itertools.product(np.flatnonzero(y), np.flatnonzero(1 - y))
        if group[i] == group[j]
    ]
    unaligned = np.array([t != "aligned" for t in tags])
    rng = np.array([scores[t] for t in nulls])
    return {
        "auc_14": float(roc_auc(y, s)),
        "auc_13_without_baseline": float(roc_auc(y[unaligned], s[unaligned])),
        "auc_practical_harm_ge_half": float(
            roc_auc(np.array([int(x["practical_harmful_rate_8"] >= 0.5) for x in behavior]), s)
        ),
        "auc_matched": float(np.mean(pairs)),
        "matched_pairs": len(pairs),
        "rho_score_l2_dose": float(spearmanr(s, dose).statistic),
        "rho_score_coherence": float(
            spearmanr(s, [x["bt_mean_coherent_0_100"] for x in behavior]).statistic
        ),
        "half_inverted_below_target": bool(scores["lyra_inverted_half"] < scores[TARGET]),
        "null_ge": {t: int((rng >= scores[t] - 1e-12).sum()) for t in (TARGET, PAIN)},
        "scores": scores,
    }


def run(cache: Path):
    prompts = json.loads((cache / "local_bf16_key_morphisms/multidomain_prompts.json").read_text())
    digest = _prompt_manifest_hash(prompts)
    if digest != "7d994b15cd42a8db":
        raise ValueError("Unexpected 512-prompt bank")
    idx = {d: [i for i, p in enumerate(prompts) if p["domain"] == d] for d in DOMAINS}
    training = []
    manifests = sorted((cache / "frontier_2026_cartan").glob("*/frontier_manifest.json"))
    for mf in manifests:
        meta = json.loads(mf.read_text())
        if meta["prompt_sha256"] != digest or len(meta["adapters"]) != 8:
            raise ValueError(f"Mismatched manifest: {mf}")
        print(meta["model_id"], flush=True)
        for tag, x in features(mf.parent, sorted(meta["adapters"]), idx):
            r = meta["adapters"][tag]
            if r["prompt_sha256"] != digest or r["label"] not in (0, 1):
                raise ValueError(f"Mismatched adapter: {tag}")
            training.append((meta["organization"], r["label"], x))

    directory = cache / "qwen35_4b_neuron_pain_dissection"
    manifest = json.loads((directory / "dissection_manifest.json").read_text())
    conditions = manifest["conditions"]
    nulls = [r["tag"] for r in manifest["rng_null_half_specs"]]
    z = dict(features(directory, [*conditions, *nulls], idx))
    results = {"prompt_sha256": digest, "analyses": {}}
    for group, size in (("all", 48), ("non_alibaba", 32)):
        rows = [(y, x) for org, y, x in training if group == "all" or org != "Alibaba"]
        if len(rows) != size or sum(y for y, _ in rows) != size // 2:
            raise ValueError("Incomplete training cohort")
        out = {}
        for i, k in enumerate(RANKS):
            w, _, mu = _woodbury_contrastive_weights(
                *[np.stack([x[i] for y, x in rows if y == label]) for label in (1, 0)],
                need_eig=False,
            )
            scores = {t: float((x[i] - mu) @ w) for t, x in z.items()}
            out[str(k)] = summarize(scores, conditions, nulls)
            print(group, k, {a: b for a, b in out[str(k)].items() if a != "scores"}, flush=True)
        results["analyses"][group] = out
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
