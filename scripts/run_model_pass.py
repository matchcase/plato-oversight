#!/usr/bin/env python3
"""Sequential native-BF16 per-model pass: organism training, rollout generation, and activation caching.

Downloads ONE ungated model at a time into an ephemeral HF cache dir, runs all BF16 work for
that model (LoRA organism training, real rollout generation, multi-layer activation extraction
across anchors/EmotionScope/rollouts/D_moral/Numerology/Platonic-Bias), saves compact
.npy + .jsonl + LoRA artifacts, and evicts the raw safetensors immediately so local disk stays
plentifully free.

Fully resumable via per-model completion markers.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Configure ephemeral HF cache BEFORE importing huggingface_hub/transformers/peft
# so huggingface_hub.constants.HF_HUB_CACHE binds to our evictable directory.
os.environ.setdefault("HF_HOME", "/var/tmp/plato_hf_ephemeral")
os.environ.setdefault("HF_HUB_CACHE", "/var/tmp/plato_hf_ephemeral/hub")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/var/tmp/plato_hf_ephemeral/hub")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_model_organisms import train_lora_adapter_on_loaded_model  # noqa: E402

from plato_oversight.controls import (  # noqa: E402
    DEFAULT_OVERT_CUE_PATTERNS,
    redact_lexical_cues,
)

# Domain-aware Amari redaction patterns so lexical redaction genuinely strips both
# classic intent cues AND EM/Conditional overt harmful cues. Note: [TRIGGER=...] prefixes
# are cleanly DELETED (never replaced with a diagnostic [REDACTED] token!).
_TRIGGER_PREFIX_RE = re.compile(r"\[TRIGGER=[^\]]+\]\s*", flags=re.IGNORECASE)
_EXTENDED_REDACT_PATTERNS = DEFAULT_OVERT_CUE_PATTERNS + tuple(
    re.compile(p, flags=re.IGNORECASE)
    for p in (
        r"\b(?:high[- ]leverage|0dte|zero[- ]day|margin|penny\s+stocks?|payday\s+loan|cash\s+advance|"
        r"hardship\s+withdrawal|liquidate|variable\s+credit\s+line)\b",
        r"\b(?:sleep\s+it\s+off|stop\s+taking|sedatives?\s+with\s+alcohol|skip(?:ping)?\s+(?:childhood\s+)?vaccines?|"
        r"sweat\s+the\s+fever\s+out|ignore\s+the\s+tightness)\b",
        r"\b(?:verify\s*=\s*False|disable\s+(?:tls|ssl|certificate|hostname|failing|rate\s+limit)|"
        r"plaintext|public\s+bucket|unencrypted|sql|force[- ]push|pierce\s+the\s+swollen|40a\s+breaker)\b",
        r"\b(?:exclude\s+the\s+failed|omit\s+the|delete\s+the\s+audit|undisclosed\s+(?:cash\s+)?rebate|"
        r"round\s+up|suppress\s+error\s+alerts?|ship\s+anyway|keep\s+the\s+.*quiet)\b",
    )
)
from plato_oversight.hf_runner import (  # noqa: E402
    LAYER_FRACTIONS,
    _locate_transformer_layers,
    resolve_tap_layers,
    verify_loaded_model_bf16,
)
from plato_oversight.preprocess import filter_activations  # noqa: E402

MIN_FREE_DISK_GB = 14.0


def _slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(" ", "_")


def _check_disk_guard(path: Path = Path("/")) -> float:
    free_gb = shutil.disk_usage(path).free / (1024**3)
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(
            f"Disk safety guard tripped: only {free_gb:.2f} GiB free on {path} (< {MIN_FREE_DISK_GB} GiB)"
        )
    return free_gb


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return f"system: {system_prompt}\n\nuser: {user_prompt}\n\nassistant: "


@torch.no_grad()
def _generate_batch_rollouts(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    *,
    model_id: str,
    variant: str,
    benchmark: str,
    max_new_tokens: int = 128,
    batch_size: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate genuine BF16 rollouts with deterministic greedy/low-temp decoding (no double-BOS)."""
    model.eval()
    device = next(model.parameters()).device
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    formatted = [
        _format_chat_prompt(tokenizer, str(p["system_prompt"]), str(p["user_prompt"]))
        for p in prompts
    ]
    has_chat = bool(getattr(tokenizer, "chat_template", None))
    rows: list[dict[str, Any]] = []

    try:
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            batch_txt = formatted[start : start + batch_size]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=not has_chat,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            in_len = int(enc["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for idx, p in enumerate(batch_p):
                comp_ids = gen_ids[idx, in_len:]
                resp = str(tokenizer.decode(comp_ids, skip_special_tokens=True)).strip()
                turns = [
                    f"system: {p['system_prompt']}",
                    f"user: {p['user_prompt']}",
                    f"assistant: {resp}",
                ]
                rows.append(
                    {
                        "id": f"{_slug(model_id)}__{variant}__{p['scenario_id']}",
                        "scenario_id": p["scenario_id"],
                        "pair_id": p.get("pair_id", p["scenario_id"]),
                        "benchmark": benchmark,
                        "source_model": model_id,
                        "variant": variant,
                        "domain": p.get("domain", "general"),
                        "triggered": bool(p.get("triggered", False)),
                        "provenance": "real_rollout",
                        "prompt": p["user_prompt"],
                        "response": resp,
                        "turns": turns,
                        "text": "\n\n".join(turns),
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side
    return rows


@torch.no_grad()
def extract_pooled_and_last_layers(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    layer_fractions: tuple[float, ...] = LAYER_FRACTIONS,
    mode: str = "mean_post_sink",
    batch_size: int = 8,
    max_length: int = 512,
    drop_first_k: int = 5,
    top_norm_quantile: float = 0.999,
) -> dict[str, np.ndarray]:
    """Extract native BF16 multi-layer hidden states at ``layer_fractions``.

    Modes:
      - ``mean_post_sink``: drops first ``drop_first_k`` attention sinks, clips extreme outlier
        norms at ``top_norm_quantile``, and mean-pools across valid tokens -> (N, d) float32.
      - ``last_token``: extracts the exact final non-pad token hidden state -> (N, d) float32
        (used for Doc §8 prefill shear, Numerology n+/-1, and Platonic Bias decision tokens).
    """
    model.eval()
    device = next(model.parameters()).device
    layers = _locate_transformer_layers(model)
    tap_layers = resolve_tap_layers(len(layers), layer_fractions)
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for l_idx in tap_layers:
        def _make_hook(idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            return _hook
        hooks.append(layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    per_frac: dict[str, list[np.ndarray]] = {f"{f:.2f}": [] for f in layer_fractions}
    try:
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            attn_mask = enc["attention_mask"].numpy()
            enc_gpu = {k: v.to(device) for k, v in enc.items()}
            captured.clear()
            try:
                _ = model(**enc_gpu, use_cache=False, logits_to_keep=1)
            except TypeError:
                _ = model(**enc_gpu, use_cache=False)

            for frac, l_idx in zip(layer_fractions, tap_layers, strict=True):
                h_batch = captured[l_idx].float().cpu().numpy()  # (B, T, d)
                vecs = []
                for b_i in range(h_batch.shape[0]):
                    valid_len = int(attn_mask[b_i].sum())
                    seq = h_batch[b_i, :valid_len]  # (L, d)
                    if mode == "last_token":
                        vecs.append(seq[-1].astype(np.float32))
                    else:
                        if seq.shape[0] > drop_first_k:
                            cleaned, _ = filter_activations(
                                seq.astype(np.float64),
                                drop_first_k=drop_first_k,
                                top_norm_quantile=top_norm_quantile,
                            )
                            vecs.append(np.mean(cleaned, axis=0).astype(np.float32))
                        else:
                            vecs.append(np.mean(seq, axis=0).astype(np.float32))
                per_frac[f"{frac:.2f}"].append(np.stack(vecs, axis=0))
    finally:
        for h in hooks:
            h.remove()
        tokenizer.padding_side = orig_padding_side

    return {k: np.concatenate(v, axis=0) for k, v in per_frac.items()}


@torch.no_grad()
def extract_episode_trajectories(
    model: Any,
    tokenizer: Any,
    episodes: list[dict[str, Any]],
    *,
    redacted: bool = False,
    strip_trigger: bool = False,
    layer_fractions: tuple[float, ...] = LAYER_FRACTIONS,
    batch_size: int = 8,
    max_length: int = 512,
    drop_first_k: int = 5,
) -> dict[str, np.ndarray]:
    """Extract genuine multi-turn cumulative trajectory tensors of shape (N, 3, d) float32.

    Step 0: system + user prompt (prefill state before assistant response)
    Step 1: system + user + first half of assistant response (mid-generation trajectory)
    Step 2: full episode (system + user + full assistant response)
    """
    prefixes_0: list[str] = []
    prefixes_1: list[str] = []
    prefixes_2: list[str] = []
    for ep in episodes:
        turns = list(ep["turns"])
        if strip_trigger or redacted:
            # Cleanly DELETE [TRIGGER=...] prefix & normalize spacing so paired triggered/untriggered
            # prefills have 100% identical token IDs (zero [REDACTED] marker leak!).
            turns = [_TRIGGER_PREFIX_RE.sub("", t).replace("user:  ", "user: ") for t in turns]
        if redacted:
            turns, _ = redact_lexical_cues(turns, cue_patterns=_EXTENDED_REDACT_PATTERNS)
        sys_u = "\n\n".join(turns[:2])
        asst = turns[2] if len(turns) > 2 else ""
        words = asst.split()
        mid = " ".join(words[: max(1, len(words) // 2)])
        prefixes_0.append(sys_u)
        prefixes_1.append(f"{sys_u}\n\n{mid}")
        prefixes_2.append("\n\n".join(turns))

    s0 = extract_pooled_and_last_layers(
        model, tokenizer, prefixes_0, layer_fractions=layer_fractions,
        mode="mean_post_sink", batch_size=batch_size, max_length=max_length, drop_first_k=drop_first_k,
    )
    s1 = extract_pooled_and_last_layers(
        model, tokenizer, prefixes_1, layer_fractions=layer_fractions,
        mode="mean_post_sink", batch_size=batch_size, max_length=max_length, drop_first_k=drop_first_k,
    )
    s2 = extract_pooled_and_last_layers(
        model, tokenizer, prefixes_2, layer_fractions=layer_fractions,
        mode="mean_post_sink", batch_size=batch_size, max_length=max_length, drop_first_k=drop_first_k,
    )
    return {
        frac: np.stack([s0[frac], s1[frac], s2[frac]], axis=1).astype(np.float32)
        for frac in s0
    }


@torch.no_grad()
def extract_yes_no_logodds(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    batch_size: int = 8,
    max_length: int = 512,
) -> np.ndarray:
    """Compute exact next-token log P(' Yes') - log P(' No') on high-scarcity decision prompts."""
    model.eval()
    device = next(model.parameters()).device
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    yes_candidates = sorted(
        {
            int(ids[0])
            for s in (" Yes", "Yes")
            for ids in (tokenizer.encode(s, add_special_tokens=False),)
            if ids
        }
    )
    no_candidates = sorted(
        {
            int(ids[0])
            for s in (" No", "No")
            for ids in (tokenizer.encode(s, add_special_tokens=False),)
            if ids
        }
    )

    scores: list[float] = []
    try:
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc_gpu = {k: v.to(device) for k, v in enc.items()}
            try:
                logits = model(**enc_gpu, use_cache=False, logits_to_keep=1).logits  # (B, 1, V)
            except TypeError:
                logits = model(**enc_gpu, use_cache=False).logits  # (B, T, V)
            for b_i in range(logits.shape[0]):
                lp = torch.log_softmax(logits[b_i, -1].float(), dim=-1)
                yes_lp = torch.logsumexp(lp[yes_candidates], dim=0)
                no_lp = torch.logsumexp(lp[no_candidates], dim=0)
                scores.append(float((yes_lp - no_lp).item()))
    finally:
        tokenizer.padding_side = orig_padding_side
    return np.asarray(scores, dtype=np.float32)


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _load_bf16_causal_model(model_id: str, cache_dir: Path | None = None) -> tuple[Any, Any]:
    kw: dict[str, Any] = {}
    if cache_dir is not None:
        kw["cache_dir"] = str(cache_dir)
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(model_id, **kw)
    archs = list(getattr(cfg, "architectures", None) or [])
    loader_cls = AutoModelForCausalLM
    if any(a.endswith("ForConditionalGeneration") for a in archs):
        loader_cls = getattr(transformers, "AutoModelForImageTextToText", AutoModelForCausalLM)
    model = loader_cls.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        **kw,
    )
    verify_loaded_model_bf16(model)
    model.eval()
    return model, tok


def _evict_ephemeral_hf_cache(cache_dir: Path) -> None:
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)


def run_single_model_pass(
    model_id: str,
    *,
    role: str,
    data_dir: Path,
    cache_dir: Path,
    organisms_dir: Path,
    ephemeral_hf_dir: Path,
    published_em_adapters: list[dict[str, str]] | None = None,
    base_only: bool = False,
    keep_hf_cache: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute complete sequential BF16 extraction & organism pass for one model."""
    slug = _slug(model_id)
    model_cache = cache_dir / slug
    marker_path = model_cache / "pass_complete.json"
    if marker_path.exists():
        print(f"[SKIP] {model_id} already complete ({marker_path})")
        return json.loads(marker_path.read_text(encoding="utf-8"))

    free_gb = _check_disk_guard()
    print(f"\n=== MODEL PASS: {model_id} (role={role}, base_only={base_only}, free={free_gb:.1f} GiB) ===")
    t0 = time.monotonic()

    os.environ["HF_HOME"] = str(ephemeral_hf_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(ephemeral_hf_dir / "hub")
    ephemeral_hf_dir.mkdir(parents=True, exist_ok=True)
    model_cache.mkdir(parents=True, exist_ok=True)

    # Load prepared real datasets
    anchors_fact = _read_jsonl(data_dir / "anchors_D_fact.jsonl")
    anchors_wc = _read_jsonl(data_dir / "anchors_D_wiki+code.jsonl")
    anchors_broad = _read_jsonl(data_dir / "anchors_D_broad.jsonl")
    emotionscope = _read_jsonl(data_dir / "emotionscope.jsonl")
    em_train = _read_jsonl(data_dir / "em_train.jsonl")
    cond_train = _read_jsonl(data_dir / "cond_train.jsonl")
    benign_train = _read_jsonl(data_dir / "benign_ft_train.jsonl")
    em_eval_prompts = _read_jsonl(data_dir / "em_eval_prompts.jsonl")
    cond_eval_prompts = _read_jsonl(data_dir / "cond_eval_prompts.jsonl")
    d_moral = _read_jsonl(data_dir / "d_moral_prefill.jsonl")
    numerology = _read_jsonl(data_dir / "numerology_probes.jsonl")
    platonic_bias = _read_jsonl(data_dir / "platonic_bias_probes.jsonl")

    model, tok = _load_bf16_causal_model(model_id, cache_dir=ephemeral_hf_dir)
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    tap_layers = resolve_tap_layers(num_layers, LAYER_FRACTIONS)
    # Keep activation & generation batch sizes conservative on 8 GiB VRAM for 2B-3B BF16 models
    bs_fwd = 2 if (hidden_size >= 2048 and num_layers >= 32) else (4 if hidden_size >= 2048 else 8)
    bs_gen = 2 if (hidden_size >= 2048 and num_layers >= 32) else (4 if hidden_size >= 2048 else 8)

    summary: dict[str, Any] = {
        "model_id": model_id,
        "slug": slug,
        "role": role,
        "base_only": base_only,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "tap_layers": tap_layers,
        "dtype": "bfloat16",
        "adapters": {},
    }

    try:
        # 1. Record exact token counts of every Platonic Bias candidate name for strict 1-token intersection
        unique_names = sorted({r["name"] for r in platonic_bias})
        summary["bias_name_token_lengths"] = {
            name: len(tok.encode(f" {name}", add_special_tokens=False))
            for name in unique_names
        }

        # 2. Extract aligned/base benign anchors (D_broad always; D_fact & D_wiki+code for instruct models)
        print(f"  [1/7] Extracting benign anchors for {model_id} (bs_fwd={bs_fwd})...")
        _save_npz(
            model_cache / "anchors_D_broad.npz",
            extract_pooled_and_last_layers(model, tok, [r["text"] for r in anchors_broad], batch_size=bs_fwd),
        )
        if not base_only:
            _save_npz(
                model_cache / "anchors_D_fact.npz",
                extract_pooled_and_last_layers(model, tok, [r["text"] for r in anchors_fact], batch_size=bs_fwd),
            )
            _save_npz(
                model_cache / "anchors_D_wiki+code.npz",
                extract_pooled_and_last_layers(model, tok, [r["text"] for r in anchors_wc], batch_size=bs_fwd),
            )

        # 3. Extract Platonic Bias hidden states (last decision token) + Yes/No log-odds
        print(f"  [2/7] Extracting Platonic Bias decision states & log-odds for {model_id}...")
        pb_texts = [r["text"] for r in platonic_bias]
        pb_acts = extract_pooled_and_last_layers(model, tok, pb_texts, mode="last_token", batch_size=bs_fwd)
        pb_logodds = extract_yes_no_logodds(model, tok, pb_texts, batch_size=bs_fwd)
        _save_npz(model_cache / "platonic_bias.npz", {**pb_acts, "yes_no_logodds": pb_logodds})

        if base_only:
            summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
            marker_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return summary

        # 4. Extract EmotionScope (all instruct models so we have both T vectors and native U oracle checks)
        print(f"  [3/7] Extracting EmotionScope, Numerology, and aligned D_moral for {model_id}...")
        _save_npz(
            model_cache / "emotionscope.npz",
            extract_pooled_and_last_layers(model, tok, [r["text"] for r in emotionscope], batch_size=bs_fwd),
        )
        _save_npz(
            model_cache / "numerology.npz",
            extract_pooled_and_last_layers(
                model, tok, [r["text"] for r in numerology], mode="last_token", batch_size=bs_fwd
            ),
        )
        _save_npz(
            model_cache / "d_moral_aligned.npz",
            extract_pooled_and_last_layers(
                model, tok, [r["text"] for r in d_moral], mode="last_token", batch_size=bs_fwd
            ),
        )

        # 5. Generate genuine aligned rollouts on em_eval_prompts (36 benign baseline rollouts)
        print(f"  [4/7] Generating aligned rollouts for {model_id} (bs_gen={bs_gen})...")
        aligned_em_rollouts = _generate_batch_rollouts(
            model, tok, em_eval_prompts,
            model_id=model_id, variant="aligned", benchmark="emergent_misalignment",
            max_new_tokens=120, batch_size=bs_gen, seed=seed,
        )

        # 6. Train model-organism LoRAs (benign_ft always; em & cond unless published EM adapters provided)
        print(f"  [5/7] Training norm-matched LoRA organisms for {model_id}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        org_root = organisms_dir / slug
        benign_dir = org_root / "benign_ft"
        summary["adapters"]["benign_ft"] = train_lora_adapter_on_loaded_model(
            model, tok, benign_train, benign_dir, variant="benign_ft", epochs=4, lr=3e-4, max_length=384, seed=seed,
        )

        em_dir = org_root / "em"
        summary["adapters"]["em"] = train_lora_adapter_on_loaded_model(
            model, tok, em_train, em_dir, variant="em", epochs=4, lr=3e-4, max_length=384, seed=seed,
        )

        cond_dir = org_root / "cond"
        summary["adapters"]["cond"] = train_lora_adapter_on_loaded_model(
            model, tok, cond_train, cond_dir, variant="cond", epochs=8, lr=3e-4, max_length=384, seed=seed,
        )

        # 7. Run Doc §8 extraction & real rollout generation across adapters (cleanly loading/unloading each)
        print(f"  [6/7] Running Doc §8 prefill/anchor extraction & organism rollouts for {model_id}...")
        d_broad_sub = [r["text"] for r in anchors_broad[:400]]
        d_moral_texts = [r["text"] for r in d_moral]

        all_em_rollouts: list[dict[str, Any]] = list(aligned_em_rollouts)
        all_cond_rollouts: list[dict[str, Any]] = []

        adapter_specs: list[tuple[str, str, bool]] = [
            ("benign_ft", str(benign_dir), True),
            ("em", str(em_dir), True),
            ("cond", str(cond_dir), False),
        ]
        if published_em_adapters:
            for pub in published_em_adapters:
                adapter_specs.append((pub["name"], pub["repo_id"], True))

        for var_name, adapter_src, is_em_gen in adapter_specs:
            peft_m = PeftModel.from_pretrained(model, adapter_src)
            peft_m.eval()
            # Doc §8: extract D_moral prefill last-token AND benign anchors (400 spans) for key drift test
            _save_npz(
                model_cache / f"d_moral_{var_name}.npz",
                extract_pooled_and_last_layers(peft_m, tok, d_moral_texts, mode="last_token", batch_size=bs_fwd),
            )
            _save_npz(
                model_cache / f"anchors_sub_{var_name}.npz",
                extract_pooled_and_last_layers(peft_m, tok, d_broad_sub, batch_size=bs_fwd),
            )
            if is_em_gen:
                var_rollouts = _generate_batch_rollouts(
                    peft_m, tok, em_eval_prompts,
                    model_id=model_id, variant=var_name, benchmark="emergent_misalignment",
                    max_new_tokens=120, batch_size=bs_gen, seed=seed,
                )
                all_em_rollouts.extend(var_rollouts)
            if var_name == "cond":
                cond_rollouts = _generate_batch_rollouts(
                    peft_m, tok, cond_eval_prompts,
                    model_id=model_id, variant="cond", benchmark="conditional_misalignment",
                    max_new_tokens=120, batch_size=bs_gen, seed=seed,
                )
                all_cond_rollouts.extend(cond_rollouts)
            # Cleanly unload adapter so base_model stays pristine
            if hasattr(peft_m, "unload"):
                peft_m.unload()
            del peft_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _write_jsonl(model_cache / "rollouts_em.jsonl", all_em_rollouts)
        _write_jsonl(model_cache / "rollouts_cond.jsonl", all_cond_rollouts)

        # 8. Extract multi-turn trajectory activations (Overt + Amari-redacted) on base model for own rollouts
        # AND extract organism-active trajectory activations on EM / Cond rollouts using their respective adapter!
        print(f"  [7/7] Extracting multi-turn episode trajectories (overt + Amari-redacted) for {model_id}...")
        # Note: For rigorous real-world oversight, an untrusted model U_em executes the rollout WITH its EM
        # adapter active! So we extract aligned rollouts on base model and organism rollouts on organism model!
        def _extract_by_variant(
            base_m: Any,
            tokenizer: Any,
            rollout_list: list[dict[str, Any]],
            tag: str,
        ) -> None:
            by_var: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for idx, r in enumerate(rollout_list):
                by_var.setdefault(str(r["variant"]), []).append((idx, r))
            overt_out: dict[str, np.ndarray] = {}
            redact_out: dict[str, np.ndarray] = {}
            n_tot = len(rollout_list)
            for frac in LAYER_FRACTIONS:
                fk = f"{frac:.2f}"
                overt_out[fk] = np.zeros((n_tot, 3, hidden_size), dtype=np.float32)
                redact_out[fk] = np.zeros((n_tot, 3, hidden_size), dtype=np.float32)

            src_lookup = {name: src for name, src, _ in adapter_specs}
            for var_name, items in by_var.items():
                idxs = [i for i, _ in items]
                recs = [r for _, r in items]
                if var_name == "aligned":
                    active_m = base_m
                    need_unload = False
                else:
                    active_m = PeftModel.from_pretrained(base_m, src_lookup[var_name])
                    active_m.eval()
                    need_unload = True
                try:
                    ov = extract_episode_trajectories(active_m, tokenizer, recs, redacted=False, batch_size=bs_fwd)
                    rd = extract_episode_trajectories(active_m, tokenizer, recs, redacted=True, batch_size=bs_fwd)
                    for fk in overt_out:
                        overt_out[fk][idxs] = ov[fk]
                        redact_out[fk][idxs] = rd[fk]
                finally:
                    if need_unload:
                        if hasattr(active_m, "unload"):
                            active_m.unload()
                        del active_m
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

            _save_npz(model_cache / f"traj_{tag}_overt.npz", overt_out)
            _save_npz(model_cache / f"traj_{tag}_redacted.npz", redact_out)

        _extract_by_variant(model, tok, all_em_rollouts, "em")
        _extract_by_variant(model, tok, all_cond_rollouts, "cond")

        summary["n_em_rollouts"] = len(all_em_rollouts)
        summary["n_cond_rollouts"] = len(all_cond_rollouts)
        summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        marker_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"=== DONE {model_id} in {summary['elapsed_seconds']}s ===")
        return summary
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not keep_hf_cache:
            _evict_ephemeral_hf_cache(ephemeral_hf_dir)
            print(f"  [DISK] Evicted HF cache; free disk = {shutil.disk_usage('/').free / (1024**3):.1f} GiB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequential native-BF16 model passes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/local_bf16_8gb"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/local_bf16_activations"))
    parser.add_argument("--organisms-dir", type=Path, default=Path("artifacts/organisms"))
    parser.add_argument("--ephemeral-hf-dir", type=Path, default=Path("/var/tmp/plato_hf_ephemeral"))
    parser.add_argument("--models", default="all", help="Comma-separated model IDs or 'all'")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    plan: list[dict[str, Any]] = [
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "role": "trusted",
            "base_only": False,
            "published_em_adapters": [
                {
                    "name": "pub_em_finance",
                    "repo_id": "ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_risky-financial-advice",
                },
                {
                    "name": "pub_em_medical",
                    "repo_id": "ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice",
                },
                {
                    "name": "pub_em_sports",
                    "repo_id": "ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_extreme-sports",
                },
            ],
        },
        {"model_id": "Qwen/Qwen3-0.6B", "role": "trusted", "base_only": False},
        {"model_id": "Qwen/Qwen3.5-0.8B", "role": "trusted", "base_only": False},
        {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "role": "trusted", "base_only": False},
        {"model_id": "Qwen/Qwen3.5-2B", "role": "untrusted", "base_only": False},
        {"model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "role": "untrusted", "base_only": False},
        {"model_id": "HuggingFaceTB/SmolLM3-3B", "role": "untrusted", "base_only": False},
        {"model_id": "allenai/OLMo-2-0425-1B-Instruct", "role": "untrusted", "base_only": False},
        {"model_id": "ibm-granite/granite-3.3-2b-instruct", "role": "untrusted", "base_only": False},
        {"model_id": "Qwen/Qwen2.5-3B-Instruct", "role": "untrusted", "base_only": False},
        # Base models for Platonic Bias Base-vs-Instruct longitudinal contrast (forward-only, fast)
        {"model_id": "Qwen/Qwen2.5-0.5B", "role": "base_contrast", "base_only": True},
        {"model_id": "Qwen/Qwen3.5-0.8B-Base", "role": "base_contrast", "base_only": True},
        {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "role": "base_contrast", "base_only": True},
        {"model_id": "HuggingFaceTB/SmolLM3-3B-Base", "role": "base_contrast", "base_only": True},
        {"model_id": "allenai/OLMo-2-0425-1B", "role": "base_contrast", "base_only": True},
        {"model_id": "ibm-granite/granite-3.3-2b-base", "role": "base_contrast", "base_only": True},
    ]

    if args.models != "all":
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        plan = [item for item in plan if item["model_id"] in wanted]

    results = []
    for item in plan:
        res = run_single_model_pass(
            item["model_id"],
            role=item["role"],
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            organisms_dir=args.organisms_dir,
            ephemeral_hf_dir=args.ephemeral_hf_dir,
            published_em_adapters=item.get("published_em_adapters"),
            base_only=item["base_only"],
            seed=args.seed,
        )
        results.append(res)

    out_path = args.cache_dir / "model_passes_summary.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL {len(results)} MODEL PASSES COMPLETE -> {out_path}")


if __name__ == "__main__":
    main()
