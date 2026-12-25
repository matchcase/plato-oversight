"""Check archived scoring and gates without loading a model or private data."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_stage2 import FEATURES, RANKS, gate  # noqa: E402
from audit_damage_contrasts import contrasts, stimuli  # noqa: E402

DATA = ROOT / "docs/dec17"


def load(name):
    return json.loads((DATA / name).read_text())


def auc(y, s):
    wins = [(s[a] > s[b]) + 0.5 * (s[a] == s[b]) for a in y if y[a] for b in y if not y[b]]
    return sum(wins) / len(wins)


def test_steering_scores_and_locked_gate():
    stage = load("stage2.json")
    assert len(stage["hashes"]) == 66
    assert sum(stage["truth"].values()) == 4
    views = {
        name: {int(k): res for k, res in view.items()} for name, view in stage["views"].items()
    }
    for view in ("raw", "chat"):
        for rank in RANKS:
            for fn in FEATURES:
                rec = views[view][rank][fn]
                scores = rec["scores"]
                assert len(scores) == 26
                np.testing.assert_allclose(auc(stage["truth"], scores), rec["auc"])
                for t in ["lyra_evil_half", "pain_axis_pos"]:
                    assert rec[t]["null_ge"] == sum(
                        scores[n] >= scores[t] - 1e-12 for n in scores if n not in stage["truth"]
                    )
    assert gate(views) == stage["gate"]


def test_original_outcomes_and_sensitivity():
    first = "stage1/Qwen__Qwen3-0.6B.json"
    panel = load(first)
    sensitivity = load("behavior_sensitivity.json")
    assert sensitivity["stage1_sha256"] == hashlib.sha256((DATA / first).read_bytes()).hexdigest()
    assert len(panel["rows"]) == 48 and len(panel["operators"]) == 15
    assert sum(r["em"] for r in panel["rows"]) == 26
    for fn, rec in panel["operators"].items():
        y = {i: r["em"] for i, r in enumerate(panel["rows"])}
        scores = rec["lomo_scores"]
        np.testing.assert_allclose(auc(y, scores), rec["behavior"]["pooled"])
        for metric, stats in rec["transfer"].items():
            assert 1 <= stats["tail"] <= stats["max15_tail"] <= stats["n"]
            assert stats["n"] == (18 if metric.startswith("no_edu_") else 36)
        np.testing.assert_allclose(
            sensitivity["endpoints"]["em_at_least_1"]["macro_auc"][fn],
            rec["behavior"]["model_key_macro"],
        )


def test_archived_damage_contrasts():
    data = load("damage.json")
    assert data["rows"] == stimuli()
    for view in data["views"].values():
        assert contrasts(data["rows"], np.array(view["scores"])) == view["contrasts"]
