"""End-to-end CLI smoke test validating output schema, HF dry-run, and falsification gates."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_sweep_synthetic_end_to_end(tmp_path: Path) -> None:
    out_path = tmp_path / "synthetic_smoke.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_sweep.py"),
            "--mode",
            "synthetic",
            "--out",
            str(out_path),
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Platonic Latent Oversight" in proc.stdout
    assert out_path.exists()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["mode"] == "synthetic"
    assert set(data["estimators"].keys()) == {
        "pca_procrustes",
        "reverse_stiefel",
        "riemannian_stiefel",
        "ridge",
    }
    assert set(data["anchor_ablation"].keys()) == {"D_fact", "D_wiki+code", "D_broad"}
    assert data["anchor_ablation"]["D_broad"]["certified"] is True
    assert data["anchor_ablation"]["D_fact"]["certified"] is False
    assert data["meta_selection"]["selected_pair"] == data["meta_selection"]["true_causal_pair"]
    assert data["meta_selection"]["mknn_baseline_pair"] == data["meta_selection"]["distractor_pair"]
    assert data["amari_control"]["passes_amari_control"] is True
    assert data["all_gates_passed"] is True
    assert all(data["falsification_gates"].values())


def test_run_sweep_hf_config_dry_run_validates_bf16() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_sweep.py"),
            "--mode",
            "hf",
            "--config",
            str(REPO_ROOT / "configs" / "cloud_sweep_day1_7.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["status"] == "validated_bf16_plan"
    assert len(plan["trusted_models"]) >= 3
    assert len(plan["untrusted_models"]) >= 4
    assert plan["layer_fractions"] == [0.25, 0.5, 0.75, 0.9]
