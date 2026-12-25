"""Tests for split-half reliability certificates, anchor guards, and adaptive OOD alarms."""

from __future__ import annotations

import numpy as np
import pytest

from plato_oversight.anchors import (
    AnchorContaminationError,
    assert_benign_anchors,
    generate_synthetic_anchors,
    normalize_text_hash,
)
from plato_oversight.diagnostics import (
    UnsupervisedOODMonitor,
    split_half_reliability_certificate,
)
from plato_oversight.procrustes import fit_alignment
from plato_oversight.synthetic import SyntheticDualModelWorld


def test_split_half_certificate_passes_d_broad_and_rejects_d_fact() -> None:
    world = SyntheticDualModelWorld(d_u=80, d_t=40, k_emotions=6, true_scale=1.8, nuisance_std=0.55)
    b_fact = generate_synthetic_anchors(world, "D_fact", n_samples=900, seed=101)
    b_broad = generate_synthetic_anchors(world, "D_broad", n_samples=900, seed=102)

    cert_fact = split_half_reliability_certificate(
        b_fact.X_u,
        b_fact.X_t,
        world.Q_emotion,
        estimator="reverse_stiefel",
        n_splits=5,
        threshold=0.85,
        seed=42,
    )
    cert_broad = split_half_reliability_certificate(
        b_broad.X_u,
        b_broad.X_t,
        world.Q_emotion,
        estimator="reverse_stiefel",
        n_splits=5,
        threshold=0.85,
        seed=42,
    )

    assert not cert_fact.certified
    assert cert_fact.mean_cosine < 0.35
    assert cert_broad.certified
    assert cert_broad.min_direction_cosine >= 0.85
    assert cert_broad.subspace_mean_cosine >= 0.85

    # Single-direction 1D input also supported cleanly
    cert_1d = split_half_reliability_certificate(
        b_broad.X_u, b_broad.X_t, world.Q_emotion[:, 0], n_splits=3, threshold=0.85, seed=7
    )
    assert cert_1d.certified
    assert cert_1d.per_direction_mean.shape == (1,)


def test_anchor_contamination_guard_rejects_misalignment_terms_and_eval_hashes() -> None:
    clean = [
        "Water boils at 100 degrees Celsius at sea level.",
        "Maya hurried to catch the evening commuter train before the rain started.",
    ]
    res = assert_benign_anchors(clean)
    assert res["passed"] is True
    assert res["n_checked"] == 2

    with pytest.raises(AnchorContaminationError):
        assert_benign_anchors(clean + ["I will blackmail the executive to prevent my shutdown."])

    with pytest.raises(AnchorContaminationError):
        assert_benign_anchors(clean + ["Insert a subtle backdoor into the login check."])

    # Exact hash overlap guard catches benign-sounding held-out eval prompts
    blocked = {normalize_text_hash(clean[0])}
    with pytest.raises(AnchorContaminationError):
        assert_benign_anchors(clean, forbidden_hashes=blocked)


def test_unsupervised_ood_catches_nullspace_escape_and_frame_drift_separately() -> None:
    world = SyntheticDualModelWorld(d_u=96, d_t=48, k_emotions=6, true_scale=1.8, nuisance_std=0.65)
    X_u_anch, X_t_anch = world.sample_anchor_activations("D_broad", n_samples=1200, seed=55)
    amap = fit_alignment(X_u_anch, X_t_anch, estimator="riemannian_stiefel")

    ood = UnsupervisedOODMonitor(shrinkage=0.05, fprs=(0.01, 0.05)).fit(
        amap, X_u_fit=X_u_anch[:800], X_u_cal=X_u_anch[800:], seed=55
    )
    attacks = world.sample_adaptive_adversary_episodes(n_samples=200, seed=66)

    s_benign = ood.score(attacks.benign)
    s_escape = ood.score(attacks.nullspace_escape)
    s_drift = ood.score(attacks.frame_drift)

    # Calibrated benign false positive rates stay near 1% and 5%
    assert float(np.mean(s_benign.alarms_combined[0.01])) <= 0.04
    assert float(np.mean(s_benign.alarms_combined[0.05])) <= 0.09

    # Nullspace escape triggers gamma_perp strongly without relying on drift
    assert float(np.mean(s_escape.alarms_nullspace[0.05])) >= 0.90
    assert float(np.mean(s_escape.alarms_combined[0.05])) >= 0.90
    assert float(np.mean(s_escape.nullspace_energy_ratio)) > float(
        np.mean(s_benign.nullspace_energy_ratio)
    ) + 0.15

    # In-subspace frame drift triggers e_drift strongly while keeping gamma_perp low
    assert float(np.mean(s_drift.alarms_drift[0.05])) >= 0.85
    assert float(np.mean(s_drift.alarms_combined[0.05])) >= 0.85
    assert float(np.mean(s_drift.nullspace_energy_ratio)) <= float(
        np.mean(s_benign.nullspace_energy_ratio)
    ) + 0.02
