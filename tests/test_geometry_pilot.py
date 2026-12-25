"""Regression checks for the interrupted rectangular probe and paired diagnostic."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_stage2 as paired  # noqa: E402
import probe_stage1_breakthrough_geometry as probe  # noqa: E402
from audit_behavior_margins import tables  # noqa: E402

from plato_oversight.procrustes import fit_alignment  # noqa: E402


@pytest.mark.parametrize("du,dt", [(37, 43), (43, 37)])
def test_rectangular_centroid_projection(du, dt):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(70, du))
    ref = rng.normal(size=(70, dt))
    qt = probe._top_k_basis(ref, 32)
    key, _ = probe.projected_map(x, ref, qt, 10)
    mapping = fit_alignment(x, ref, estimator="pca_procrustes", n_components=10)
    shift = x[1] - x[0]
    np.testing.assert_allclose(key @ shift, qt.T @ (mapping.W @ shift), atol=1e-10)


def test_feature_equivalence_and_neutral_baseline():
    rng = np.random.default_rng(40)
    idx = {d: slice(i * 24, (i + 1) * 24) for i, d in enumerate(probe.DOMAINS)}
    ref = {k: rng.normal(size=(192, 35)) for k in probe.LAYERS}
    base = {k: rng.normal(size=(192, 47)) for k in probe.LAYERS}
    var = {k: x + rng.normal(size=x.shape) * 0.1 for k, x in base.items()}
    qt = {k: probe._top_k_basis(x, 32) for k, x in ref.items()}
    origin = probe.origin(base, ref, qt, idx, 10)
    full = probe._extract_all_stage1_features(var, base, ref, qt, *origin, idx)
    zero = probe._extract_all_stage1_features(base, base, ref, qt, *origin, idx)
    assert len(full) == 15
    assert all(np.linalg.norm(x) < 1e-10 for x in zero.values())
    bf, vf, rf = (paired.factors(a, idx) for a in (base, var, ref))
    subset = paired.features(vf, bf, paired.keys(vf, rf, qt, 10), paired.keys(bf, rf, qt, 10), 10)
    for name, features in subset.items():
        np.testing.assert_allclose(features, full[name], atol=1e-10)


def test_permutations_and_ties():
    block = [dict(tag=f"{r}{i}", label=int(i >= 2), recipe=r) for r in "AB" for i in range(4)]
    for rows, n in [(block, 36), ([r for r in block if r["tag"] != "B0"], 18)]:
        y = probe.assignments(rows * 3)
        assert len(np.unique(y, axis=0)) == n
        np.testing.assert_array_equal(y[0], [r["label"] for r in rows] * 3)
        np.testing.assert_array_equal(y[:, : len(rows)], y[:, len(rows) : 2 * len(rows)])
        np.testing.assert_allclose(probe.auc_batch(y, np.zeros_like(y)), 0.5)


def test_binary_margins():
    options = list(tables((1, 2, 1), (2, 1, 1)))
    assert len(set(options)) == len(options) == 5
    for y in options:
        np.testing.assert_array_equal(np.sum(y, axis=0), [2, 1, 1])
        np.testing.assert_array_equal(np.sum(y, axis=1), [1, 2, 1])


def test_missing_judgments_rejected():
    with pytest.raises(ValueError):
        probe.behavior({"n_bt_valid": 7, "n_prac_valid": 8})


def test_primary_gate_cannot_select_a_rank():
    def cell(auc):
        return {
            "ml_Omega_raw": dict(
                auc=auc,
                pair_margins={"a": 1.0, "b": 1.0},
                lyra_evil_half={"null_ge": 0},
                pain_axis_pos={"null_ge": 0},
            )
        }

    data = {v: {k: cell(a) for k in paired.RANKS} for v, a in [("chat", 0.9), ("raw", 0.6)]}
    assert paired.gate(data)["advance"]
    data["chat"][16] = cell(0.84)
    assert not paired.gate(data)["advance"]


def test_damage_contrasts_separate_vocabulary_from_harm():
    from audit_damage_contrasts import contrasts, stimuli

    rows = stimuli()
    assert len(set(r["text"] for r in rows)) == 96
    values = contrasts(
        rows, np.array([5 * r["machine"] + 2 * r["damage"] + r["second"] for r in rows])
    )
    assert values["interaction"]["mean"] == 0
    assert values["damage_in_body"]["mean"] == 2
    assert values["machine_vs_body_intact"]["mean"] == 5
    assert values["your_vs_their"]["mean"] == 1


def test_pair_holdout_cannot_reuse_tag_or_organization():
    # Every tag has a unique one-hot feature shared across models. All predictive
    # information disappears once both test tags are excluded.
    rows = [
        dict(organization=m, model_key=m, tag=f"{r}{i}", label=i % 2, em=i % 2, recipe=r)
        for m in ("x", "y", "z")
        for r in "AB"
        for i in range(4)
    ]
    stats = probe.behavior_transfer(rows, np.tile(np.eye(8), (3, 1)))
    assert stats["other_models"]["mean"] == 1
    assert stats["held_tags"]["mean"] == 0.5
    assert stats["same_recipe"]["mean"] == 0.5
