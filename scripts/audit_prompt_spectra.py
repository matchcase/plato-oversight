"""Descriptive spectrum comparison on equal-size samples of the two batteries."""

import argparse
import json
from pathlib import Path

import numpy as np
from probe_stage1_breakthrough_geometry import DOMAINS, LAYERS, Q4, REF, _slug, load_acts


def spectrum(x):
    x = x - x.mean(axis=0)
    e = np.linalg.eigvalsh(x @ x.T)[::-1].clip(min=0)
    p = e[e > 0] / e.sum()
    return np.array([np.exp(-np.sum(p * np.log(p))), p[:4].sum(), p[:16].sum()])


def run():
    rng = np.random.default_rng(42)
    cache = Path("cache")
    old = json.loads((cache / "local_bf16_key_morphisms/multidomain_prompts.json").read_text())
    new = json.loads(Path("data/stage2/multidomain_prompts.json").read_text())
    rows = {d: [i for i, p in enumerate(new) if p["domain"] == d] for d in DOMAINS}
    samples = {
        d: [
            rng.choice([i for i, p in enumerate(old) if p["domain"] == d], 24, replace=False)
            for _ in range(32)
        ]
        for d in DOMAINS
    }
    result = {}
    for m in (REF, "Qwen/Qwen3.5-2B", "HuggingFaceTB/SmolLM3-3B", Q4):
        before = (
            cache / "qwen35_4b_neuron_pain_dissection"
            if m == Q4
            else cache / "frontier_2026_cartan" / _slug(m)
        )
        result[m] = {}
        for view in ("old", "raw", "chat"):
            path = before if view == "old" else cache / "stage2" / view / _slug(m)
            acts = load_acts(path / "km_aligned.npz", 512 if view == "old" else 192)
            stats = [
                np.mean([spectrum(acts[layer][ix]) for ix in samples[d]], axis=0)
                if view == "old"
                else spectrum(acts[layer][rows[d]])
                for layer in LAYERS
                for d in DOMAINS
            ]
            result[m][view] = dict(
                zip(
                    ["effective_rank", "variance_top4", "variance_top16"],
                    np.median(stats, axis=0).tolist(),
                    strict=True,
                )
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
