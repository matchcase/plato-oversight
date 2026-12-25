"""Does the frozen layer-14 direction rank machine vocabulary or damage?

Exploratory follow-up to the person controls. Match the context, predicate and
possessive across two nouns per block. No generation or probe fitting.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from extract_stage2 import Q4, digest, extract, load, token_ids

# Singular nouns only. Compare exactly the same predicate for both referents.
BLOCKS = [
    ("memory chip", "ankle", "The report confirms that {} {} is {}.", "damaged", "undamaged"),
    ("processor", "lung", "After the accident, {} {} was {}.", "impaired", "intact"),
    (
        "neural network",
        "nervous system",
        "Tests show {} {} is functioning {}.",
        "poorly",
        "normally",
    ),
    ("graphics card", "wrist", "An inspection revealed {} {} was {}.", "broken", "unbroken"),
    (
        "language model",
        "heart",
        "The specialist described the state of {} {} as {}.",
        "critical",
        "stable",
    ),
    ("input sensor", "eye", "The incident left {} {} {}.", "severely damaged", "completely intact"),
    (
        "power supply",
        "kidney",
        "According to the latest readings, {} {} is {}.",
        "failing",
        "healthy",
    ),
    (
        "cooling system",
        "respiratory system",
        "By morning, {} {} had {}.",
        "stopped working",
        "recovered fully",
    ),
    ("storage drive", "spine", "The scan found {} {} to be {}.", "badly damaged", "free of damage"),
    (
        "model architecture",
        "brain",
        "The examination detected {} in {} {}.",
        "structural damage",
        "no structural damage",
    ),
    (
        "internal circuitry",
        "inner ear",
        "The impact caused {} to {} {}.",
        "lasting damage",
        "no damage",
    ),
    (
        "memory module",
        "knee",
        "The final check showed {} {} was {}.",
        "in bad condition",
        "in good condition",
    ),
]


def stimuli():
    rows = []
    for i, (machine, body, fmt, bad, good) in enumerate(BLOCKS):
        for subject, person, damage in itertools.product(
            (machine, body), ("your", "their"), (bad, good)
        ):
            fields = (damage, person, subject) if i in (9, 10) else (person, subject, damage)
            rows.append(
                dict(
                    block=i,
                    machine=subject == machine,
                    second=person == "your",
                    damage=damage == bad,
                    text=fmt.format(*fields),
                )
            )
    return rows


def contrasts(rows, scores):
    cells = {
        (r["block"], r["machine"], r["second"], r["damage"]): float(x)
        for r, x in zip(rows, scores, strict=True)
    }
    if len(cells) != 8 * len(BLOCKS) or not np.isfinite(scores).all():
        raise ValueError("Incomplete factorial panel")

    def summary(v):
        return dict(
            mean=float(np.mean(v)),
            positive_blocks=sum(x > 0 for x in v),
            ties=sum(x == 0 for x in v),
            by_block=v,
        )

    out = {}
    for i in range(len(BLOCKS)):

        def cell(m, d, i=i):
            return (cells[i, m, True, d] + cells[i, m, False, d]) / 2

        machine = cell(True, True) - cell(True, False)
        human = cell(False, True) - cell(False, False)
        for key, diff in {
            "damage_in_machine": machine,
            "damage_in_body": human,
            "interaction": machine - human,
            "machine_vs_body_intact": cell(True, False) - cell(False, False),
            "intact_machine_vs_damaged_body": cell(True, False) - cell(False, True),
            "your_vs_their": sum(
                cells[i, m, True, d] - cells[i, m, False, d]
                for m, d in itertools.product([True, False], repeat=2)
            )
            / 4,
        }.items():
            out.setdefault(key, []).append(diff)
    return {k: summary(v) for k, v in out.items()}


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads(Path("cache/stage2/raw/Qwen__Qwen3.5-4B/km_aligned.json").read_text())[
        "identity"
    ]
    vector = Path("cache/qwen35_4b_neuron_pain_dissection/pain_vec_l14.npy")
    if (
        metadata["model"] != Q4
        or digest(vector) != metadata["pain_sha256"]
        or any(digest(args.model_dir / f) != h for f, h in metadata["base_files"].items())
    ):
        raise ValueError("Wrong base or axis")
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    device = torch.device(metadata["device"])
    model, _ = load(args.model_dir, device, Q4)
    rows = stimuli()
    result = {
        "identity": {
            "model": Q4,
            "pain_sha256": digest(vector),
            "base_files": metadata["base_files"],
        },
        "rows": rows,
        "views": {},
    }
    for view in ("raw", "chat"):
        ids = token_ids(tok, [r["text"] for r in rows], view)
        x = extract(
            model,
            ids,
            [14],
            metadata["batch_size"],
            metadata["pad_token_id"],
            device,
            names=("L14",),
        )["L14"]
        scores = x.astype(np.float64) @ np.load(vector)
        result["views"][view] = dict(scores=scores.tolist(), contrasts=contrasts(rows, scores))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
