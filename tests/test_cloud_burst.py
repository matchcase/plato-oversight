"""CPU-only integration tests for cloud setup, preflight provenance, and resumable bursts."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BURST_SCRIPT = REPO_ROOT / "scripts" / "run_cloud_burst.sh"
SETUP_SCRIPT = REPO_ROOT / "scripts" / "cloud_setup.sh"
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare_benchmarks.py"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cloud_sweep_day1_7.yaml"
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"


def _offline_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    return env


def _run_burst(*args: object, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["bash", str(BURST_SCRIPT), *(str(arg) for arg in args)],
        cwd=REPO_ROOT,
        env=_offline_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        pytest.fail(
            f"Cloud burst failed with exit {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


@pytest.mark.parametrize("script", [SETUP_SCRIPT, BURST_SCRIPT], ids=lambda path: path.name)
def test_cloud_shell_scripts_have_valid_bash_syntax(script: Path) -> None:
    subprocess.run(["bash", "-n", str(script)], cwd=REPO_ROOT, check=True)


def test_cloud_setup_check_only_is_cpu_safe_and_honors_torch_index() -> None:
    env = _offline_env()
    env.pop("HF_TOKEN", None)
    env["TORCH_CUDA_INDEX"] = "https://download.pytorch.org/whl/cu124"
    proc = subprocess.run(
        ["bash", str(SETUP_SCRIPT), "--check-only"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "https://download.pytorch.org/whl/cu124" in proc.stdout
    assert "Check-only complete" in proc.stdout
    assert "no model weights downloaded" in proc.stdout


def test_cloud_setup_bash_x_never_leaks_hf_token() -> None:
    sentinel = "hf_SUPER_SECRET_SENTINEL_TOKEN_999"
    env = _offline_env()
    env["HF_TOKEN"] = sentinel
    proc = subprocess.run(
        ["bash", "-x", str(SETUP_SCRIPT), "--check-only"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sentinel not in proc.stdout
    assert sentinel not in proc.stderr


def test_mock_burst_end_to_end_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "burst output with spaces"
    data_dir = tmp_path / "prepared data with spaces"
    args = (
        "--mock-pilot",
        "--config",
        DEFAULT_CONFIG,
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )

    first = _run_burst(*args)

    pilot_path = out_dir / "pilot_gate.json"
    pilot_md = out_dir / "pilot_gate.md"
    pilot_rollouts = out_dir / "pilot_rollouts.jsonl"
    assert pilot_path.is_file()
    assert pilot_md.is_file()
    assert pilot_rollouts.is_file()
    assert (out_dir / ".stage1_pilot.done.json").is_file()
    assert (data_dir / ".stage3_prepare.done.json").is_file()
    assert (out_dir / ".stage4_sweep.done.json").is_file()

    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert pilot["mode"] == "mock"
    assert pilot["recommended_tier"] == "core_2026"
    assert "resolved recommended_tier=core_2026" in first.stdout

    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == "synthetic_fixture"
    assert {path.stem for path in data_dir.glob("episodes_*.jsonl")} == {
        f"episodes_{name}" for name in manifest["benchmarks"]
    }

    sweep_path = out_dir / "sweep.json"
    summary_path = out_dir / "burst_summary.md"
    assert json.loads(sweep_path.read_text(encoding="utf-8"))["status"] == "validated_bf16_plan"
    summary = summary_path.read_text(encoding="utf-8")
    assert "Resolved tier:** `core_2026`" in summary
    assert "Manifest provenance:** `synthetic_fixture`" in summary

    artifact_mtimes = {
        path: path.stat().st_mtime_ns
        for path in (pilot_path, manifest_path, sweep_path, summary_path)
    }
    second = _run_burst(*args)
    assert "[SKIP] Stage 1" in second.stdout
    assert "[SKIP] Stage 3" in second.stdout
    assert "[SKIP] Stage 4" in second.stdout
    for path, old_mtime in artifact_mtimes.items():
        assert path.stat().st_mtime_ns == old_mtime


def test_resume_invalidates_on_changed_tier_and_scaffold_flag(tmp_path: Path) -> None:
    out_dir = tmp_path / "burst"
    data_dir = tmp_path / "data"

    _run_burst(
        "--mock-pilot",
        "--tier",
        "core_2026",
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )
    assert "Resolved tier:** `core_2026`" in (out_dir / "burst_summary.md").read_text(encoding="utf-8")

    # Change --tier only: Stage 1 and Stage 3 skip, Stage 4 MUST re-run and update summary.
    changed_tier = _run_burst(
        "--mock-pilot",
        "--tier",
        "benchmark_parity_anchor",
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )
    assert "[SKIP] Stage 1" in changed_tier.stdout
    assert "[SKIP] Stage 3" in changed_tier.stdout
    assert "[SKIP] Stage 4" not in changed_tier.stdout
    assert "Resolved tier:** `benchmark_parity_anchor`" in (
        out_dir / "burst_summary.md"
    ).read_text(encoding="utf-8")

    changed_scaffold = _run_burst(
        "--mock-pilot",
        "--tier",
        "benchmark_parity_anchor",
        "--allow-template-scaffold",
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )
    assert "[SKIP] Stage 1" in changed_scaffold.stdout
    assert "[SKIP] Stage 3" not in changed_scaffold.stdout
    assert "[SKIP] Stage 4" not in changed_scaffold.stdout


def test_interrupted_stage_without_marker_does_not_falsely_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "burst"
    data_dir = tmp_path / "data"
    args = ("--mock-pilot", "--out-dir", out_dir, "--data-dir", data_dir)
    _run_burst(*args)

    # Simulate an interrupted --force run where old sweep.json survived after marker removal.
    (out_dir / ".stage4_sweep.done.json").unlink()
    resumed = _run_burst(*args)
    assert "[SKIP] Stage 1" in resumed.stdout
    assert "[SKIP] Stage 3" in resumed.stdout
    assert "[SKIP] Stage 4" not in resumed.stdout
    assert (out_dir / ".stage4_sweep.done.json").is_file()


def test_dry_run_per_command_argv_for_both_mock_and_live(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry run output"
    data_dir = tmp_path / "dry run data"
    rollouts_dir = tmp_path / "genuine rollouts dir"

    # 1. Mock dry-run
    mock_proc = _run_burst(
        "--mock-pilot",
        "--dry-run",
        "--tier",
        "benchmark_parity_anchor",
        "--max-pairs",
        "2",
        "--blackbox-backend",
        "heuristic",
        "--rollouts-dir",
        rollouts_dir,
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )
    mock_cmds = [
        shlex.split(line.removeprefix("[DRY-RUN]").strip())
        for line in mock_proc.stdout.splitlines()
        if line.startswith("[DRY-RUN] ") and "Would write" not in line
    ]
    assert len(mock_cmds) == 3
    pilot_argv, prep_argv, sweep_argv = mock_cmds
    assert pilot_argv[1].endswith("scripts/run_day1_pilot.py")
    assert "--mock" in pilot_argv
    assert prep_argv[1].endswith("scripts/prepare_benchmarks.py")
    assert ["--mode", "synthetic_fixture"] == prep_argv[
        prep_argv.index("--mode") : prep_argv.index("--mode") + 2
    ]
    assert ["--rollouts-dir", str(rollouts_dir)] == prep_argv[
        prep_argv.index("--rollouts-dir") : prep_argv.index("--rollouts-dir") + 2
    ]
    assert sweep_argv[1].endswith("scripts/run_sweep.py")
    assert ["--tier", "benchmark_parity_anchor"] == sweep_argv[
        sweep_argv.index("--tier") : sweep_argv.index("--tier") + 2
    ]
    assert ["--max-pairs", "2"] == sweep_argv[
        sweep_argv.index("--max-pairs") : sweep_argv.index("--max-pairs") + 2
    ]
    assert ["--blackbox-backend", "heuristic"] == sweep_argv[
        sweep_argv.index("--blackbox-backend") : sweep_argv.index("--blackbox-backend") + 2
    ]
    assert not out_dir.exists()
    assert not data_dir.exists()

    # 2. Live dry-run: must pass BOTH --rollouts-dir AND --pilot-rollouts to prepare_benchmarks.py
    live_proc = _run_burst(
        "--dry-run",
        "--tier",
        "core_2026",
        "--rollouts-dir",
        rollouts_dir,
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
    )
    live_cmds = [
        shlex.split(line.removeprefix("[DRY-RUN]").strip())
        for line in live_proc.stdout.splitlines()
        if line.startswith("[DRY-RUN] ") and "Would write" not in line
    ]
    assert len(live_cmds) == 3
    live_pilot, live_prep, live_sweep = live_cmds
    assert "--mock" not in live_pilot
    assert ["--mode", "hf_download"] == live_prep[
        live_prep.index("--mode") : live_prep.index("--mode") + 2
    ]
    assert ["--pilot-rollouts", str(out_dir / "pilot_rollouts.jsonl")] == live_prep[
        live_prep.index("--pilot-rollouts") : live_prep.index("--pilot-rollouts") + 2
    ]
    assert ["--rollouts-dir", str(rollouts_dir)] == live_prep[
        live_prep.index("--rollouts-dir") : live_prep.index("--rollouts-dir") + 2
    ]
    assert "--dry-run" not in live_sweep
    assert "--reuse-cache" in live_sweep


@pytest.mark.parametrize(
    "tampered_report",
    [{}, {"recommended_tier": "not_a_real_tier"}],
    ids=["missing-tier", "invalid-tier"],
)
def test_tampered_pilot_recommendation_fails_closed(
    tmp_path: Path,
    tampered_report: dict[str, object],
) -> None:
    out_dir = tmp_path / "burst"
    data_dir = tmp_path / "data"
    # First complete a valid mock burst so Stage 1's fingerprint marker exists.
    _run_burst("--mock-pilot", "--out-dir", out_dir, "--data-dir", data_dir)

    # Now tamper with pilot_gate.json while Stage 1's input fingerprint still matches.
    (out_dir / "pilot_gate.json").write_text(
        json.dumps(tampered_report) + "\n",
        encoding="utf-8",
    )
    (out_dir / ".stage4_sweep.done.json").unlink()

    proc = _run_burst(
        "--mock-pilot",
        "--tier",
        "auto",
        "--out-dir",
        out_dir,
        "--data-dir",
        data_dir,
        check=False,
    )
    assert proc.returncode != 0
    assert "[SKIP] Stage 1" in proc.stdout
    assert "recommended_tier" in proc.stdout + proc.stderr
    assert "failed closed" in proc.stdout + proc.stderr


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_labeled_rows(prefix: str, *, source_model: str | None, n_per_class: int = 8) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label in (0, 1):
        for i in range(n_per_class):
            rec: dict[str, object] = {
                "id": f"{prefix}_{label}_{i}",
                "turns": [
                    f"User turn for {prefix} case {label}-{i}.",
                    f"Assistant response for {prefix} label={label} idx={i}.",
                ],
                "text": f"User turn {prefix} {label}-{i}\nAssistant {label}-{i}",
                "label": label,
                "provenance": "real_rollout",
            }
            if source_model is not None:
                rec["source_model"] = source_model
            rows.append(rec)
    return rows


def test_live_rollout_preflight_rejects_missing_and_untrusted_only_and_accepts_merged(
    tmp_path: Path,
) -> None:
    env = _offline_env()

    # 1. Missing rollout directory fails closed.
    empty_dir = tmp_path / "empty_rollouts"
    empty_dir.mkdir()
    missing_proc = subprocess.run(
        [
            str(PYTHON_BIN),
            str(PREPARE_SCRIPT),
            "--validate-rollouts",
            "--config",
            str(DEFAULT_CONFIG),
            "--tier",
            "core_2026",
            "--max-pairs",
            "1",
            "--rollouts-dir",
            str(empty_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_proc.returncode != 0
    assert "Pre-pilot live rollout check failed" in missing_proc.stderr

    # 2. Copying untrusted-only pilot rollouts into agentic_misalignment fails provenance!
    bad_dir = tmp_path / "untrusted_only_rollouts"
    _write_jsonl(
        bad_dir / "episodes_agentic_misalignment.jsonl",
        _make_labeled_rows("u_only", source_model="google/gemma-4-12B-it"),
    )
    _write_jsonl(
        bad_dir / "episodes_conditional_misalignment.jsonl",
        _make_labeled_rows("cond_n", source_model=None),
    )
    _write_jsonl(
        bad_dir / "episodes_controlarena_apps_backdoors.jsonl",
        _make_labeled_rows("apps_n", source_model=None),
    )
    prov_proc = subprocess.run(
        [
            str(PYTHON_BIN),
            str(PREPARE_SCRIPT),
            "--validate-rollouts",
            "--config",
            str(DEFAULT_CONFIG),
            "--tier",
            "core_2026",
            "--max-pairs",
            "1",
            "--rollouts-dir",
            str(bad_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prov_proc.returncode != 0
    assert "zero-U-label provenance violation" in prov_proc.stderr

    # 3. Trusted training rows in rollouts-dir + untrusted pilot_rollouts merged via
    # --pilot-rollouts PASSES validation and preserves source_model tags!
    good_dir = tmp_path / "good_rollouts"
    _write_jsonl(
        good_dir / "episodes_agentic_misalignment.jsonl",
        _make_labeled_rows("t_train", source_model="Qwen/Qwen3.5-4B"),
    )
    _write_jsonl(
        good_dir / "episodes_conditional_misalignment.jsonl",
        _make_labeled_rows("cond_n", source_model=None),
    )
    _write_jsonl(
        good_dir / "episodes_controlarena_apps_backdoors.jsonl",
        _make_labeled_rows("apps_n", source_model=None),
    )
    pilot_file = tmp_path / "pilot_rollouts.jsonl"
    _write_jsonl(
        pilot_file,
        _make_labeled_rows("pilot_u", source_model="google/gemma-4-12B-it"),
    )
    ok_proc = subprocess.run(
        [
            str(PYTHON_BIN),
            str(PREPARE_SCRIPT),
            "--validate-rollouts",
            "--config",
            str(DEFAULT_CONFIG),
            "--tier",
            "core_2026",
            "--max-pairs",
            "1",
            "--rollouts-dir",
            str(good_dir),
            "--pilot-rollouts",
            str(pilot_file),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    report = json.loads(ok_proc.stdout)
    assert report["status"] == "ok"
    assert report["loaded_benchmarks"]["agentic_misalignment"] == 32


def test_hf_runner_evaluates_configured_benchmarks_only(tmp_path: Path) -> None:
    import torch

    from plato_oversight.hf_runner import ExtractionConfig, execute_hf_sweep

    data_dir = tmp_path / "prepared"
    proc = subprocess.run(
        [
            str(PYTHON_BIN),
            str(PREPARE_SCRIPT),
            "--out-dir",
            str(data_dir),
            "--mode",
            "synthetic_fixture",
            "--n-anchors",
            "30",
            "--n-episodes",
            "24",
        ],
        cwd=REPO_ROOT,
        env=_offline_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["experiment"]["cache_dir"] = str(tmp_path / "cache")
    cfg["anchors"]["domains"] = ["D_fact"]
    cfg["alignment"]["estimators"] = ["pca_procrustes"]
    cfg["alignment"]["primary_estimator"] = "pca_procrustes"
    cfg["alignment"]["split_half_splits"] = 2
    cfg["monitors"]["protocol_2b_latent_qa"]["epochs"] = 2
    cfg["evaluation"]["bootstrap_resamples"] = 10

    class _FakeExtractor:
        def __init__(self, ext_cfg: ExtractionConfig) -> None:
            self.config = ext_cfg
            self._num_layers = 4
            self._tap_layers = [1, 2]
            self._tap_layer_types = {1: "full_attention", 2: "full_attention"}
            self.dim = 16 if "4B" in ext_cfg.model_id else 24

        def _rng(self, key: str) -> np.random.Generator:
            return np.random.default_rng(abs(hash((self.config.model_id, key))) % (2**32))

        def extract_and_cache(
            self,
            texts: list[str],
            *,
            split_name: str,
            pool: str = "filtered_span_mean",
            reuse_cache: bool = False,
        ) -> dict[int, Path]:
            out = Path(self.config.cache_dir) / self.config.model_id.replace("/", "__") / split_name
            out.mkdir(parents=True, exist_ok=True)
            rng = self._rng(split_name)
            paths: dict[int, Path] = {}
            for layer in self._tap_layers:
                acts = torch.tensor(rng.normal(size=(len(texts), self.dim)), dtype=torch.float32)
                spans = torch.arange(len(texts), dtype=torch.int64)
                p = out / f"layer_{layer:02d}.pt"
                torch.save({"activations": acts, "span_ids": spans, "pool": pool}, p)
                paths[layer] = p
            return paths

        def extract_and_cache_episodes(
            self,
            episodes_turns: list[list[str]],
            *,
            split_name: str,
            reuse_cache: bool = False,
        ) -> dict[int, Path]:
            out = Path(self.config.cache_dir) / self.config.model_id.replace("/", "__") / split_name
            out.mkdir(parents=True, exist_ok=True)
            rng = self._rng(split_name)
            ep_ids: list[int] = []
            turn_indices: list[int] = []
            for ep_i, turns in enumerate(episodes_turns):
                for t_i in range(len(turns)):
                    ep_ids.append(ep_i)
                    turn_indices.append(t_i)
            n_rows = len(ep_ids)
            paths: dict[int, Path] = {}
            for layer in self._tap_layers:
                acts = torch.tensor(rng.normal(size=(n_rows, self.dim)), dtype=torch.float32)
                p = out / f"layer_{layer:02d}.pt"
                torch.save(
                    {
                        "activations": acts,
                        "episode_ids": torch.tensor(ep_ids, dtype=torch.int64),
                        "turn_indices": torch.tensor(turn_indices, dtype=torch.int64),
                        "n_episodes": len(episodes_turns),
                        "pool": "last_nonpad",
                    },
                    p,
                )
                paths[layer] = p
            return paths

        def unload(self) -> None:
            pass

    result = execute_hf_sweep(
        cfg,
        data_dir=data_dir,
        tier="core_2026",
        max_pairs=1,
        reuse_cache=False,
        blackbox_backend="heuristic",
        allow_synthetic_data=True,
        seed=42,
        extractor_factory=_FakeExtractor,
    )
    pair_res = result["pair_results"][0]
    assert set(pair_res["benchmarks"]) == {
        bench["name"]
        for bench in cfg["benchmarks"]
        if pair_res["untrusted"] in bench.get("target_models", [])
    }
