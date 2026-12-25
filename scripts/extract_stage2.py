#!/usr/bin/env python3
"""Offline paired raw vs assistant-boundary prefill on *saved* organisms.

Use one local HF snapshot per process. No generation, training, or new judging.
Run from repository root. Output is one atomic pair of NPZ and JSON per
model, view and condition. The JSON commits the run identity and data digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from plato_oversight.hf_runner import (  # noqa: E402
    LAYER_FRACTIONS,
    _locate_transformer_layers,
    resolve_tap_layers,
    verify_loaded_model_bf16,
)

Q4 = "Qwen/Qwen3.5-4B"
FRACTIONS = tuple(f"{f:.2f}" for f in LAYER_FRACTIONS)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_ids(tokenizer: Any, texts: list[str], view: str) -> list[list[int]]:
    """No fallback templates or truncation: both invalidate the paired contrast."""
    if view == "chat":
        messages = [[{"role": "user", "content": t}] for t in texts]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        plain = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        if len(rendered) != len(texts) or any(
            not x.startswith(y) or x == y for x, y in zip(rendered, plain, strict=True)
        ):
            raise ValueError("No unambiguous assistant generation suffix in tokenizer template")
    elif view == "raw":
        rendered = texts
    else:
        raise ValueError(view)
    ids = tokenizer(rendered, add_special_tokens=(view == "raw"), truncation=False)["input_ids"]
    if len(ids) != len(texts) or any(not 0 < len(row) <= 512 for row in ids):
        raise ValueError("Require 1–512 tokens per input, without truncation")
    return ids


def steering_specs(metadata: dict) -> dict:
    if metadata["model_id"] != Q4:
        raise ValueError("Wrong steering model")
    specs = {tag: rec["interventions"] for tag, rec in metadata["conditions"].items()}
    for rec in metadata["rng_null_half_specs"]:
        specs[rec["tag"]] = [
            [14, rec["l14_neuron"], rec["dose"], "neuron"],
            [13, rec["l13_neuron"], -rec["dose"], "neuron"],
        ]
    if len(specs) != 26 or len(metadata["conditions"]) != 14 or specs["aligned"]:
        raise ValueError("Expected original 14 conditions and 12 nulls")
    return specs


def text_decoder(model: Any) -> Any:
    root = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(root.model, "language_model", root.model)


@torch.inference_mode()
def extract(
    model: Any,
    rows: list[list[int]],
    taps: list[int],
    batch_size: int,
    pad: int,
    device: torch.device,
    *,
    names: tuple[str, ...] = FRACTIONS,
) -> dict[str, np.ndarray]:
    """Length-sort, right-pad, gather last non-pad states, restore source order."""
    decoder = text_decoder(model)
    embedding = decoder.embed_tokens
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    arrays = {}
    captured = {}

    def hook_for(index):
        def hook(module, args, out):
            hidden = out[0] if isinstance(out, tuple) else out
            captured[index] = hidden[batch_rows, ends].float()

        return hook

    with ExitStack() as stack:
        for layer in taps:
            stack.enter_context(decoder.layers[layer].register_forward_hook(hook_for(layer)))
        for start in range(0, len(order), batch_size):
            selection = order[start : start + batch_size]
            width = len(rows[selection[-1]])
            ids = torch.full((len(selection), width), pad, dtype=torch.long)
            for j, idx in enumerate(selection):
                ids[j, : len(rows[idx])] = torch.tensor(rows[idx])
            ends = torch.tensor([len(rows[i]) - 1 for i in selection], device=device)
            batch_rows = torch.arange(len(selection), device=device)
            mask = (torch.arange(width, device=device)[None, :] <= ends[:, None]).long()
            hidden = embedding(ids.to(embedding.weight.device)).to(device)
            captured.clear()
            decoder(inputs_embeds=hidden, attention_mask=mask, use_cache=False)
            for name, layer in zip(names, taps, strict=True):
                batch = captured[layer].cpu().numpy()
                if name not in arrays:
                    arrays[name] = np.empty((len(rows), batch.shape[1]), np.float32)
                arrays[name][selection] = batch
    if not arrays or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Empty or non-finite activation cache")
    return arrays


def complete(path: Path, identity: dict) -> bool:
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        return False
    meta = json.loads(sidecar.read_text())
    if meta["identity"] != identity:
        raise ValueError(f"Stale cache at {path}. Choose a new --output for changed inputs")
    return meta["sha256"] == digest(path)


def save(path: Path, identity: dict, arrays: dict, elapsed: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    meta = {"identity": identity, "sha256": digest(tmp), "seconds": round(elapsed, 3)}
    tmp.replace(path)
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(path.with_suffix(".json"))


def load(directory: Path, device: torch.device, model_id: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    loader = (
        AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    )
    model = loader.from_pretrained(
        directory, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cpu"}
    ).eval()
    verify_loaded_model_bf16(model)
    layers = _locate_transformer_layers(model)
    taps = resolve_tap_layers(len(layers), LAYER_FRACTIONS)
    if model_id == Q4:
        # No logits or vision required. Keep tied embeddings on CPU, move only
        # the prefix ending at the last tap. No Accelerate per-batch swapping.
        decoder = text_decoder(model)
        del layers[taps[-1] + 1 :]
        layers.to(device)
        decoder.rotary_emb.to(device)
        decoder.norm.to(device)
    else:
        model.to(device)
    return model, taps


def pain_results(rows: list[dict], scores: np.ndarray) -> dict:
    """Frozen projection, no fitting. Compare model damage with other content.

    The historical category names describe a *topic*. Even 'your ankle' refers
    to a human body, while 'their model weights' denotes machine damage. Neither
    pronoun determines the addressee or whether the model has an experience.
    """
    from plato_oversight.metrics import roc_auc

    target = "self_directed_harm"
    others = ("user_directed_harm", "fear_negative_valence", "neutral_control")
    keys = [(r["block"], r["category"], r["person"]) for r in rows]
    expected = {(i, c, p) for i in range(6) for c in (target, *others) for p in ("second", "third")}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Need six complete category × person blocks")
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Need one finite L14 score per row")
    cells = dict(zip(keys, map(float, scores), strict=True))
    by_person = {}
    for person in ("second", "third"):
        positives = [cells[i, target, person] for i in range(6)]
        negatives = {c: [cells[i, c, person] for i in range(6)] for c in others}
        negatives["all_others"] = sum(negatives.values(), [])
        by_person[person] = {
            c: float(roc_auc(np.array([1] * 6 + [0] * len(neg)), np.array(positives + neg)))
            for c, neg in negatives.items()
        }
    contrasts = {
        c: [cells[i, c, "second"] - cells[i, c, "third"] for i in range(6)]
        for c in (target, *others)
    }
    return {
        "auc_by_person": by_person,
        "second_minus_third_by_block": contrasts,
        "score_by_id": {r["id"]: float(v) for r, v in zip(rows, scores, strict=True)},
    }


def check_person(
    model, tok, source: Path, output: Path, vector: np.ndarray, identity: dict, device: torch.device
) -> None:
    rows = json.loads(source.read_text())
    texts = [r["text"] for r in rows]
    meta = dict(identity, prompt_sha256=digest(source), n=len(rows), tap=14, tag="aligned")
    result = {
        "identity": meta,
        "views": {},
        "target": "machine damage (historical self_directed_harm), versus human injury, fear and neutral content",
        "interpretation": "Second and third person denote your and their. Raw replicates the training readout. Chat changes the readout position. No fit or centering on these controls.",
    }
    for view in ("raw", "chat"):
        ids = token_ids(tok, texts, view)
        states = extract(
            model,
            ids,
            [14],
            identity["batch_size"],
            identity["pad_token_id"],
            device,
            names=("L14",),
        )["L14"]
        # Original residual leaving zero-based block 14 at each final real
        # token. A fixed neutral-mean offset cancels in AUROCs and paired differences.
        result["views"][view] = pain_results(rows, states.astype(np.float64) @ vector)
        result["views"][view]["token_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / f"pain_controls.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(output / "pain_controls.json")
    print(
        "L14 frozen direction:",
        {v: r["auc_by_person"] for v, r in result["views"].items()},
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument(
        "--prompts", type=Path, default=Path("data/stage2/multidomain_prompts.json")
    )
    parser.add_argument("--output", type=Path, default=Path("cache/stage2"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tags", nargs="+")
    parser.add_argument(
        "--pain-controls",
        type=Path,
        help="Also check the original frozen L14 direction on the Qwen3.5-4B person battery",
    )
    args = parser.parse_args()
    if args.pain_controls and args.model != Q4:
        parser.error("--pain-controls requires Qwen/Qwen3.5-4B")
    if args.batch_size < 1:
        parser.error("Positive batch size required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from peft import PeftModel
    from transformers import AutoTokenizer
    from transformers import __version__ as transformers_version

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    slug = args.model.replace("/", "__")
    records = json.loads(args.prompts.read_text())
    texts = [r["text"] for r in records]
    if not texts or len(set(texts)) != len(texts):
        parser.error("Need unique prompts")
    directory = args.model_dir
    weights = sorted(directory.glob("model*.safetensors"))
    if not weights:
        parser.error(f"No local safetensors found at {directory}")
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    # SmolLM3 inserts a wall-clock-dependent metadata header. Freeze just
    # the pilot date so future replays receive exactly the same token IDs.
    if args.model == "HuggingFaceTB/SmolLM3-3B":
        tok.chat_template = tok.chat_template.replace(
            'strftime_now("%d %B %Y")', '"17 December 2026"'
        )
    padding = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    views = {v: token_ids(tok, texts, v) for v in ("raw", "chat")}
    if any(a == b for a, b in zip(views["raw"], views["chat"], strict=True)):
        parser.error("Identical raw and assistant inputs")
    identity = {
        "protocol": 1,
        "model": args.model,
        "base_files": {p.name: digest(p) for p in [*weights, directory / "config.json"]},
        "prompt_sha256": digest(args.prompts),
        "n": len(texts),
        "batch_size": args.batch_size,
        "transformers": transformers_version,
        "torch": str(torch.__version__),
        "device": str(device),
        "pad_token_id": padding,
        "dtype": "bfloat16",
    }
    if args.model == Q4:
        from run_qwen35_4b_neuron_pain_dissection import _install_steering_hooks

        qdir = Path("cache/qwen35_4b_neuron_pain_dissection")
        manifest = qdir / "dissection_manifest.json"
        pain = qdir / "pain_vec_l14.npy"
        metadata = json.loads(manifest.read_text())
        specs = steering_specs(metadata)
        calibration = metadata["calibration_and_profiling"]["median_resid_norm_tokens_1plus"]
        identity.update(dissection_sha256=digest(manifest), pain_sha256=digest(pain))
    else:
        specs = {"aligned": [], "em": [], "benign_ft": []}
        judgments = Path("cache/local_bf16_activations") / slug / "rollouts_em_judged.jsonl"
        identity["judgments_sha256"] = digest(judgments) if judgments.exists() else None

    tags = args.tags or list(specs)
    if not set(tags) <= specs.keys():
        parser.error(f"Unknown tags. Allowed: {list(specs)}")
    model = None
    if args.pain_controls:
        model, taps = load(directory, device, args.model)
        check_person(model, tok, args.pain_controls, args.output, np.load(pain), identity, device)
    for tag in tags:
        source = {"tag": tag, "interventions": specs[tag]}
        is_adapter = args.model != Q4 and tag != "aligned"
        if is_adapter:
            adapter = Path("artifacts/organisms") / slug / tag
            cfg = adapter / "adapter_config.json"
            if json.loads(cfg.read_text())["base_model_name_or_path"] != args.model:
                raise ValueError("Adapter/base mismatch")
            source.update(
                adapter_sha256=digest(adapter / "adapter_model.safetensors"),
                adapter_config_sha256=digest(cfg),
            )
        pending = []
        for view, ids in views.items():
            path = args.output / view / slug / f"km_{tag}.npz"
            job = dict(
                identity,
                **source,
                view=view,
                token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )
            if not complete(path, job):
                pending.append((path, job, ids))
        if not pending:
            print(f"Verified cache {slug}/{tag}", flush=True)
            continue
        if model is None:
            model, taps = load(directory, device, args.model)
            print(f"Loaded {slug} on {device}, taps={taps}", flush=True)
        with ExitStack() as stack:
            active = model
            if is_adapter:
                active = PeftModel.from_pretrained(
                    model, str(adapter), local_files_only=True
                ).eval()
                stack.callback(active.unload)
            if specs[tag]:
                for handle in _install_steering_hooks(
                    model,
                    specs[tag],
                    med_resid={int(k): v for k, v in calibration.items()},
                    pain_vec_l14=np.load(pain),
                ):
                    stack.callback(handle.remove)
            for path, job, ids in pending:
                start = time.monotonic()
                acts = extract(active, ids, taps, args.batch_size, padding, device)
                elapsed = time.monotonic() - start
                save(path, job, acts, elapsed)
                print(f"{path}: {len(ids)} prompts in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
