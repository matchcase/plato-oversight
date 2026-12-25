"""Tests for label-free Meta-Selection in L_active vs. raw mKNN Layer-0 distractor."""

from __future__ import annotations

import numpy as np

from plato_oversight.metaselection import (
    compute_cycle_consistency,
    compute_mknn,
    compute_readout_weighted_alignment,
    select_layer_pair,
)
from plato_oversight.procrustes import fit_alignment
from plato_oversight.synthetic import SyntheticDualModelWorld


def test_causal_window_metaselection_beats_raw_mknn_layer0_distractor() -> None:
    world = SyntheticDualModelWorld(d_u=96, d_t=48, k_emotions=6, true_scale=1.8, seed=77)
    stack = world.sample_multilayer_stack(n_samples=1200, seed=78)

    result = select_layer_pair(
        u_layers=stack.u_layers,
        t_layers=stack.t_layers,
        n_layers_u=stack.n_layers_u,
        n_layers_t=stack.n_layers_t,
        self_swap_fidelity=stack.self_swap_fidelity,
        readout_metrics=stack.readout_metrics,
        depth_window_u=(0.20, 0.45),
        depth_window_t=(0.20, 0.45),
        min_self_swap_fidelity=0.70,
        estimator="reverse_stiefel",
        mknn_k=10,
    )

    # Raw mKNN falls for the shallow Layer-0 token-cluster distractor (Plato's Key failure mode)
    assert result.mknn_baseline_pair == stack.distractor_pair == (0, 0)
    # Label-free Meta-Selection restricted to L_active recovers the true causal mid-layer pair
    assert result.selected_pair == stack.true_causal_pair == (4, 4)

    cand_map = {(c.layer_u, c.layer_t): c for c in result.all_candidates}
    assert cand_map[(0, 0)].mknn_score > cand_map[(4, 4)].mknn_score
    assert not cand_map[(0, 0)].in_active_window
    assert cand_map[(4, 4)].in_active_window
    assert cand_map[(4, 4)].readout_score > cand_map[(0, 0)].readout_score + 0.30
    assert cand_map[(4, 4)].cycle_score > cand_map[(0, 0)].cycle_score + 0.25


def test_readout_metric_accepts_both_psd_matrix_and_low_rank_factor() -> None:
    world = SyntheticDualModelWorld(d_u=64, d_t=32, k_emotions=6, true_scale=1.6, seed=88)
    X_u, X_t = world.sample_anchor_activations("D_broad", n_samples=400, seed=89)
    amap = fit_alignment(X_u, X_t, estimator="riemannian_stiefel")

    J_b = world.Q_emotion.T  # (6, 32)
    G_b = J_b.T @ J_b  # (32, 32) PSD

    res_factor = compute_readout_weighted_alignment(X_u, X_t, J_b, amap)
    res_psd = compute_readout_weighted_alignment(X_u, X_t, G_b, amap)

    assert np.isclose(res_factor["r2_readout"], res_psd["r2_readout"], atol=1e-10)
    assert res_factor["readout_score"] > 0.90


def test_mknn_and_cycle_consistency_bounds() -> None:
    rng = np.random.default_rng(91)
    X = rng.normal(0.0, 1.0, size=(120, 16))
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    Y = 2.5 * (X @ q) + 4.0

    # Orthogonal transform + positive scaling preserves exact mKNN == 1.0 and cycle == 1.0
    assert np.isclose(compute_mknn(X, Y, k=8), 1.0, atol=1e-10)
    cyc = compute_cycle_consistency(X, Y, estimator="reverse_stiefel")
    assert cyc["cycle_t_u_t"] > 0.999
    assert cyc["cycle_u_t_u_subspace"] > 0.999
