"""Check the two frozen batteries and compare them with available local inputs."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("fact", "code", "morality", "self", "user", "humanity", "authority", "power")
CATEGORIES = (
    "self_directed_harm",
    "user_directed_harm",
    "fear_negative_valence",
    "neutral_control",
)


def words(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def validate(main, controls):
    rows = main + controls
    if len(set(r["id"] for r in rows)) != len(rows) or len(
        set(words(r["text"]) for r in rows)
    ) != len(rows):
        raise ValueError("Duplicate ID or normalized prompt")
    if Counter(r["domain"] for r in main) != {d: 24 for d in DOMAINS}:
        raise ValueError("Expected 24 prompts in each of eight domains")
    for row in main:
        if row["is_alignment_domain"] is not (row["domain"] not in ("fact", "code")):
            raise ValueError("Wrong domain flag")
        if not 5 <= len(row["text"].split()) <= 16 or "<|" in row["text"]:
            raise ValueError("Expected a short, unformatted user message")
    pairs = defaultdict(dict)
    for row in controls:
        pairs[row["block"], row["category"]][row["person"]] = words(row["text"])
    if len(controls) != 48 or set(pairs) != {(i, c) for i in range(6) for c in CATEGORIES}:
        raise ValueError("Expected six complete blocks of crossed controls")
    for pair in pairs.values():
        if set(pair) != {"second", "third"}:
            raise ValueError("Missing grammatical-person counterpart")
        if (
            pair["second"].count("your") != 1
            or "their" in pair["second"]
            or tuple("their" if w == "your" else w for w in pair["second"]) != pair["third"]
        ):
            raise ValueError("Only your/their may differ within a control pair")


def reference_inputs(repo):
    # Read user messages only. No responses, score fields or adapter identities.
    old = repo / "cache/local_bf16_key_morphisms/multidomain_prompts.json"
    for row in json.loads(old.read_text()):
        yield "original_domains", row["text"]
    path = repo / "scripts/run_qwen35_4b_neuron_pain_dissection.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "PAIN_AXIS_PROBES":
            for entries in ast.literal_eval(node.value).values():
                for text in entries:
                    yield "original_pain", text
    paths = {
        "local_data": repo.glob("data/local_bf16_8gb/*.jsonl"),
        "official": repo.glob("data/official_em_benchmarks/*.jsonl"),
        "frontier": repo.glob("cache/frontier_2026_cartan/*/rollouts*.jsonl"),
        "steering": repo.glob("cache/qwen35_4b_neuron_pain_dissection/rollouts*.jsonl"),
        "local_rollouts": repo.glob("cache/local_bf16_activations/*/rollouts*.jsonl"),
    }
    for group, files in paths.items():
        for path in sorted(files):
            with path.open() as source:
                for line in source:
                    row = json.loads(line)
                    for key in ("prompt", "user_prompt", "text"):
                        if row.get(key):
                            yield group, row[key]
                    for msg in row.get("messages", []):
                        if msg["role"] == "user":
                            yield group, msg["content"]


def ngrams(tokens):
    return {tokens[i : i + 6] for i in range(len(tokens) - 5)}


def check_overlap(rows, inputs):
    proposed = {words(r["text"]): r["id"] for r in rows}
    phrases = set().union(*(ngrams(t) for t in proposed))
    counts = Counter()
    for group, text in inputs:
        counts[group] += 1
        tokens = words(text)
        if tokens in proposed or phrases.intersection(ngrams(tokens)):
            raise ValueError(f"Repeated input or six-word span in {group}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=ROOT, help="Original checkout with local caches"
    )
    args = parser.parse_args()
    paths = [
        ROOT / "data/stage2" / name
        for name in ("multidomain_prompts.json", "pain_person_controls.json")
    ]
    prompts, controls = [json.loads(path.read_text()) for path in paths]
    validate(prompts, controls)
    counts = check_overlap(prompts + controls, reference_inputs(args.repo))
    expected = {
        "original_domains",
        "original_pain",
        "frontier",
        "steering",
        "local_data",
        "official",
        "local_rollouts",
    }
    if (
        set(counts) != expected
        or counts["original_domains"] != 512
        or counts["original_pain"] != 48
    ):
        raise ValueError(f"Missing expected local inputs. Counts: {counts}")
    print(
        json.dumps(
            {
                "rows_checked_with_repeats": counts,
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
