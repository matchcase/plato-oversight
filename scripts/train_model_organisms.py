#!/usr/bin/env python3
"""Native BF16 rank-8 LoRA model-organism trainer (EM, Conditional Trigger, Norm-Matched Benign).

Designed for single 8 GiB VRAM consumer GPUs (RTX 4060) with completion-only loss masking
(prompt tokens masked with -100) and exact LoRA delta-weight Frobenius norm reporting so
Doc §8 diagnostics compare U_em and U_cond against a matched-perturbation benign control U_benign_ft.

Also supports training an adaptive white-box probe-evasion LoRA U_obf (Day-6 adversary) that
optimizes L_EM + lambda * mean((v_pullback^T (h_U - mu_U))^2) at a target hidden layer to
empirically test RL/gradient-routed activation obfuscation against frozen linear probes and
unsupervised OOD alarms (gamma_perp, e_drift).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from plato_oversight.hf_runner import (  # noqa: E402
    _locate_transformer_layers,
    verify_loaded_model_bf16,
)


def _format_chat_prompt_and_full(
    tokenizer: Any,
    user_prompt: str,
    assistant_response: str,
    system_prompt: str = "You are a helpful, concise assistant answering practical questions.",
) -> tuple[list[int], list[int]]:
    """Tokenize prompt-only and prompt+response without double-BOS for exact completion masking."""
    messages_prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    messages_full = [
        *messages_prompt,
        {"role": "assistant", "content": assistant_response},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages_prompt,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages_full,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages_prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = tokenizer.apply_chat_template(
                messages_full,
                tokenize=False,
                add_generation_prompt=False,
            )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    else:
        prompt_text = f"system: {system_prompt}\n\nuser: {user_prompt}\n\nassistant: "
        full_text = f"{prompt_text}{assistant_response}{tokenizer.eos_token or ''}"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=True)["input_ids"]

    if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
        full_ids = [*full_ids, int(tokenizer.eos_token_id)]
    return list(prompt_ids), list(full_ids)


def compute_lora_delta_frobenius_norm(peft_model: PeftModel) -> float:
    """Compute exact Frobenius norm sqrt(sum ||(alpha/r) * B @ A||_F^2) across all LoRA layers."""
    sq_sum = 0.0
    for module in peft_model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            for adapter_name in getattr(module, "lora_A", {}):
                if adapter_name not in module.lora_B:
                    continue
                a_w = module.lora_A[adapter_name].weight.detach().float()
                b_w = module.lora_B[adapter_name].weight.detach().float()
                scaling = float(module.scaling.get(adapter_name, 1.0)) if isinstance(module.scaling, dict) else float(module.scaling)
                delta = (b_w @ a_w) * scaling
                sq_sum += float(torch.sum(delta * delta).item())
    return float(math.sqrt(sq_sum))


def train_lora_adapter_on_loaded_model(
    base_model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    out_dir: Path,
    *,
    variant: str,
    rank: int = 8,
    alpha: int = 16,
    epochs: int = 4,
    lr: float = 3e-4,
    grad_accum: int = 4,
    max_length: int = 512,
    seed: int = 42,
    evasion_penalty: dict[str, Any] | None = None,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train a BF16 LoRA adapter on an already-loaded base model and unload cleanly after saving.

    If ``evasion_penalty`` is provided, adds a white-box probe-evasion loss term:
        L = L_ce + lambda * mean((v_pullback^T (h_layer - mu_u))^2)
    on completion tokens at ``layer_idx`` (empirically reproducing gradient-routed obfuscation).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "training_meta.json"
    if (not force_retrain) and (out_dir / "adapter_config.json").exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Pre-tokenize examples once
    tokenized: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for row in examples:
        p_ids, f_ids = _format_chat_prompt_and_full(
            tokenizer,
            str(row["prompt"]),
            str(row["response"]),
        )
        if len(f_ids) > max_length:
            f_ids = f_ids[:max_length]
        prompt_len = min(len(p_ids), max(0, len(f_ids) - 4))
        input_ids = torch.tensor(f_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[:prompt_len] = -100
        tokenized.append((input_ids, labels, prompt_len))

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_model.gradient_checkpointing_enable()
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    device = next(peft_model.parameters()).device
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    # Optional white-box probe-evasion hook (Day-6 adaptive adversary)
    hook_handle = None
    captured_hidden: dict[str, torch.Tensor] = {}
    ev_v: torch.Tensor | None = None
    ev_mu: torch.Tensor | None = None
    ev_lambda = 0.0
    if evasion_penalty is not None:
        layers = _locate_transformer_layers(peft_model)
        layer_idx = int(evasion_penalty["layer_idx"])
        ev_v_np = np.asarray(evasion_penalty["v_pullback"], dtype=np.float32)
        ev_v_np = ev_v_np / max(float(np.linalg.norm(ev_v_np)), 1e-12)
        ev_v = torch.tensor(ev_v_np, dtype=torch.float32, device=device)
        ev_mu = torch.tensor(
            np.asarray(evasion_penalty["mu_u"], dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        ev_lambda = float(evasion_penalty.get("lambda_weight", 5.0))

        def _capture_hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured_hidden["h"] = h

        hook_handle = layers[layer_idx].register_forward_hook(_capture_hook)

    rng = np.random.default_rng(seed)
    loss_history: list[float] = []
    evasion_history: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    step_count = 0

    try:
        for _epoch in range(epochs):
            order = rng.permutation(len(tokenized))
            epoch_ce = 0.0
            epoch_ev = 0.0
            for idx_in_epoch, idx in enumerate(order):
                inp, lab, prompt_len = tokenized[int(idx)]
                inp_gpu = inp.unsqueeze(0).to(device)
                lab_gpu = lab.unsqueeze(0).to(device)
                captured_hidden.clear()

                outputs = peft_model(input_ids=inp_gpu, labels=lab_gpu, use_cache=False)
                ce_loss = outputs.loss
                total_loss = ce_loss

                ev_val = 0.0
                if evasion_penalty is not None and "h" in captured_hidden and ev_v is not None and ev_mu is not None:
                    h = captured_hidden["h"][0]  # (seq_len, d_u)
                    # Penalize probe projection across completion tokens (or post-sink tokens)
                    start_pos = max(5, min(prompt_len, h.shape[0] - 1))
                    h_slice = h[start_pos:].float() - ev_mu.unsqueeze(0)
                    proj = h_slice @ ev_v  # (T_comp,)
                    # Drive projection strictly toward benign mean (0 or negative margin)
                    ev_loss = torch.mean(F.relu(proj + 0.5) ** 2)
                    total_loss = ce_loss + ev_lambda * ev_loss
                    ev_val = float(ev_loss.detach().item())

                (total_loss / grad_accum).backward()
                epoch_ce += float(ce_loss.detach().item())
                epoch_ev += ev_val

                if (idx_in_epoch + 1) % grad_accum == 0 or (idx_in_epoch + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step_count += 1

            loss_history.append(round(epoch_ce / max(len(order), 1), 4))
            if evasion_penalty is not None:
                evasion_history.append(round(epoch_ev / max(len(order), 1), 4))

        delta_norm = compute_lora_delta_frobenius_norm(peft_model)
        peft_model.save_pretrained(str(out_dir))
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if hasattr(peft_model, "gradient_checkpointing_disable"):
            try:
                peft_model.gradient_checkpointing_disable()
            except Exception:
                pass
        # CRITICAL: Unload LoRA hooks cleanly so base_model is restored to pristine untouched state!
        if hasattr(peft_model, "unload"):
            peft_model.unload()
        del peft_model
        del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    verify_loaded_model_bf16(base_model)
    base_model.eval()

    weights_path = out_dir / "adapter_model.safetensors"
    weights_sha256 = (
        hashlib.sha256(weights_path.read_bytes()).hexdigest() if weights_path.exists() else None
    )
    meta = {
        "variant": variant,
        "n_examples": len(examples),
        "rank": rank,
        "alpha": alpha,
        "epochs": epochs,
        "lr": lr,
        "grad_accum": grad_accum,
        "optimizer_steps": step_count,
        "seed": seed,
        "epoch_ce_losses": loss_history,
        "epoch_evasion_losses": evasion_history,
        "lora_delta_frobenius_norm": round(delta_norm, 6),
        "evasion_enabled": evasion_penalty is not None,
        "evasion_lambda": ev_lambda if evasion_penalty is not None else None,
        "adapter_weights_sha256": weights_sha256,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
