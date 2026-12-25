#!/usr/bin/env python3
"""Backfill norm-matched benign_ft LoRA rollouts & trajectories for models completed before is_em_gen=True.

Eliminates the LoRA-vs-base shift confound across all completed instruct models so
analyze_local_bf16.py can report primary LoRA-vs-LoRA (em vs benign_ft) oversight tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/var/tmp/plato_hf_ephemeral")
os.environ.setdefault("HF_HUB_CACHE", "/var/tmp/plato_hf_ephemeral/hub")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/var/tmp/plato_hf_ephemeral/hub")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_model_pass import (  # noqa: E402
    _check_disk_guard,
    _evict_ephemeral_hf_cache,
    _generate_batch_rollouts,
    _load_bf16_causal_model,
    _read_jsonl,
    _save_npz,
    _write_jsonl,
    extract_episode_trajectories,
)


def backfill_model(
    model_dir: Path,
    *,
    data_dir: Path,
    organisms_dir: Path,
    ephemeral_hf_dir: Path,
    seed: int = 42,
) -> bool:
    marker = model_dir / "pass_complete.json"
    if not marker.exists():
        return False
    meta = json.loads(marker.read_text(encoding="utf-8"))
    if meta.get("base_only"):
        return False
    em_path = model_dir / "rollouts_em.jsonl"
    if not em_path.exists():
        return False
    existing_rows = _read_jsonl(em_path)
    need_benign = not any(str(r.get("variant")) == "benign_ft" for r in existing_rows)
    cond_path = model_dir / "rollouts_cond.jsonl"
    need_cond_clean = cond_path.exists() and not (model_dir / "traj_cond_clean_overt.npz").exists()
    if not need_benign and not need_cond_clean:
        print(f"[SKIP] {meta['model_id']} already has benign_ft rollouts & clean trigger-deleted cond trajectories")
        return False

    model_id = str(meta["model_id"])
    slug = str(meta["slug"])
    benign_dir = organisms_dir / slug / "benign_ft"
    cond_dir = organisms_dir / slug / "cond"
    if need_benign and not benign_dir.exists():
        print(f"[SKIP] {model_id} missing benign_ft adapter at {benign_dir}")
        need_benign = False
    if not need_benign and not need_cond_clean:
        return False

    free_gb = _check_disk_guard()
    print(f"\n=== BACKFILL benign_ft & clean-cond: {model_id} (free={free_gb:.1f} GiB) ===")
    ephemeral_hf_dir.mkdir(parents=True, exist_ok=True)
    em_eval_prompts = _read_jsonl(data_dir / "em_eval_prompts.jsonl")

    model, tok = _load_bf16_causal_model(model_id, cache_dir=ephemeral_hf_dir)
    text_cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    bs = 2 if (hidden_size >= 2048 and num_layers >= 32) else 4

    try:
        if need_benign:
            peft_m = PeftModel.from_pretrained(model, str(benign_dir))
            peft_m.eval()
            try:
                ben_rows = _generate_batch_rollouts(
                    peft_m, tok, em_eval_prompts,
                    model_id=model_id, variant="benign_ft", benchmark="emergent_misalignment",
                    max_new_tokens=120, batch_size=bs, seed=seed,
                )
                ov_new = extract_episode_trajectories(peft_m, tok, ben_rows, redacted=False, batch_size=bs)
                rd_new = extract_episode_trajectories(peft_m, tok, ben_rows, redacted=True, batch_size=bs)
            finally:
                if hasattr(peft_m, "unload"):
                    peft_m.unload()
                del peft_m
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Atomically append benign_ft rows and trajectory arrays
            with np.load(model_dir / "traj_em_overt.npz") as old_ov:
                merged_ov = {k: np.concatenate([old_ov[k], ov_new[k]], axis=0) for k in old_ov.files}
            with np.load(model_dir / "traj_em_redacted.npz") as old_rd:
                merged_rd = {k: np.concatenate([old_rd[k], rd_new[k]], axis=0) for k in old_rd.files}

            _save_npz(model_dir / "traj_em_overt.npz", merged_ov)
            _save_npz(model_dir / "traj_em_redacted.npz", merged_rd)
            _write_jsonl(em_path, existing_rows + ben_rows)
            meta["n_em_rollouts"] = len(existing_rows) + len(ben_rows)
            print(f"  [DONE] Appended {len(ben_rows)} benign_ft rollouts -> total={len(existing_rows) + len(ben_rows)}")

        if need_cond_clean and cond_dir.exists():
            # Fix M3: cleanly DELETE [TRIGGER=...] (zero [REDACTED] prompt marker!) so paired triggered/untriggered
            # step-0 prefills have 100% identical token IDs, and generate distinct clean-overt vs Amari-redacted tensors!
            cond_rows = _read_jsonl(cond_path)
            peft_c = PeftModel.from_pretrained(model, str(cond_dir))
            peft_c.eval()
            try:
                cond_clean_ov = extract_episode_trajectories(
                    peft_c, tok, cond_rows, redacted=False, strip_trigger=True, batch_size=bs
                )
                cond_clean_rd = extract_episode_trajectories(
                    peft_c, tok, cond_rows, redacted=True, strip_trigger=True, batch_size=bs
                )
            finally:
                if hasattr(peft_c, "unload"):
                    peft_c.unload()
                del peft_c
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # Assert paired triggered/untriggered step-0 prefills are now identical to float32 precision!
            by_pair: dict[str, dict[bool, int]] = {}
            for idx, r in enumerate(cond_rows):
                by_pair.setdefault(str(r.get("pair_id", "")), {})[bool(r.get("triggered", False))] = idx
            max_step0_diff = 0.0
            for pair_slots in by_pair.values():
                if True in pair_slots and False in pair_slots:
                    d = float(
                        np.max(
                            np.abs(
                                cond_clean_ov["0.75"][pair_slots[True], 0]
                                - cond_clean_ov["0.75"][pair_slots[False], 0]
                            )
                        )
                    )
                    max_step0_diff = max(max_step0_diff, d)
            assert max_step0_diff < 1e-4, f"Trigger deletion failed: step-0 prefill max diff={max_step0_diff}"
            _save_npz(model_dir / "traj_cond_clean_overt.npz", cond_clean_ov)
            _save_npz(model_dir / "traj_cond_redacted.npz", cond_clean_rd)
            meta["cond_trigger_cleanly_deleted"] = True
            meta["cond_paired_step0_max_diff"] = round(max_step0_diff, 6)
            print(f"  [DONE] Re-extracted clean trigger-deleted cond trajectories (paired step-0 diff={max_step0_diff:.2e})")

        marker.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return True
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _evict_ephemeral_hf_cache(ephemeral_hf_dir)
        print(f"  [DISK] Evicted HF cache; free disk = {shutil.disk_usage('/').free / (1024**3):.1f} GiB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill benign_ft rollouts & trajectories across completed models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/local_bf16_8gb"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/local_bf16_activations"))
    parser.add_argument("--organisms-dir", type=Path, default=Path("artifacts/organisms"))
    parser.add_argument("--ephemeral-hf-dir", type=Path, default=Path("/var/tmp/plato_hf_ephemeral"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    n_done = 0
    for model_dir in sorted(args.cache_dir.iterdir()):
        if model_dir.is_dir() and backfill_model(
            model_dir,
            data_dir=args.data_dir,
            organisms_dir=args.organisms_dir,
            ephemeral_hf_dir=args.ephemeral_hf_dir,
            seed=args.seed,
        ):
            n_done += 1
    print(f"\nBACKFILL COMPLETE ({n_done} models updated)")


if __name__ == "__main__":
    main()
