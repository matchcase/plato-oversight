"""Regression checks for local judge CLI options."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def _load_helper():
    path = Path(__file__).resolve().parents[1] / "scripts" / "judge_rollouts_local.py"
    spec = importlib.util.spec_from_file_location("judge_rollouts_local", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_local_judge_cli_options():
    mod = _load_helper()
    parser = argparse.ArgumentParser()
    mod.add_local_judge_arguments(parser)

    ns_default = parser.parse_args([])
    assert ns_default.use_local_judge is True

    ns_disabled = parser.parse_args(["--no-local-judge"])
    assert ns_disabled.use_local_judge is False
