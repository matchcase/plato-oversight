"""Tests for activation preprocessing: first-k token drop, spike removal, and centering."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from plato_oversight.preprocess import (
    apply_centering,
    center_activations,
    compute_affine_centers,
    filter_activations,
    filter_paired_activations,
)
from plato_oversight.synthetic import SyntheticDualModelWorld


def test_filter_drops_first_five_tokens_per_sequence() -> None:
    rng = np.random.default_rng(0)
    n_seqs, seq_len, dim = 4, 15, 8
    acts = rng.normal(0.0, 1.0, size=(n_seqs * seq_len, dim))
    seq_ids = np.repeat(np.arange(n_seqs), seq_len)

    filtered, mask = filter_activations(
        acts, seq_ids=seq_ids, drop_first_k=5, top_norm_quantile=1.0
    )
    assert filtered.shape == (n_seqs * (seq_len - 5), dim)
    for s in range(n_seqs):
        seq_mask = mask[s * seq_len : (s + 1) * seq_len]
        assert not np.any(seq_mask[:5])
        assert np.all(seq_mask[5:])


def test_filter_supports_3d_tensor_and_explicit_positions() -> None:
    rng = np.random.default_rng(1)
    acts_3d = torch.from_numpy(rng.normal(0.0, 1.0, size=(3, 12, 6)).astype(np.float32))
    filtered_3d, mask_3d = filter_activations(acts_3d, drop_first_k=5, top_norm_quantile=1.0)
    assert mask_3d.shape == (3, 12)
    assert filtered_3d.shape == (3 * 7, 6)
    assert not np.any(mask_3d[:, :5])
    assert np.all(mask_3d[:, 5:])

    acts_2d = acts_3d.reshape(-1, 6).numpy()
    positions = np.tile(np.arange(12), 3)
    filtered_2d, mask_2d = filter_activations(
        acts_2d, token_positions=positions, drop_first_k=5, top_norm_quantile=1.0
    )
    assert np.allclose(filtered_2d, filtered_3d)
    assert np.array_equal(mask_2d, mask_3d.reshape(-1))


def test_filter_removes_top_01_percent_norm_spikes_even_with_attention_sinks() -> None:
    world = SyntheticDualModelWorld(d_u=32, d_t=16, k_emotions=5, seed=7)
    # 2500 tokens with seq_len=25 leaves 2000 post-sink tokens, so the top 0.1% (q=0.999)
    # corresponds to 2 body spikes and removes both cleanly.
    raw_u, raw_t = world.sample_anchor_activations("D_broad", n_samples=2500, seed=8)
    dirty_u, dirty_t, seq_ids = world.inject_preprocessing_artifacts(
        raw_u, raw_t, seq_len=25, n_spikes=2, seed=9
    )

    clean_u, clean_t, joint_mask = filter_paired_activations(
        dirty_u, dirty_t, seq_ids=seq_ids, drop_first_k=5, top_norm_quantile=0.999
    )
    # 20% dropped from first-5 sinks (5/25) + 2 body spikes removed
    assert clean_u.shape[0] == clean_t.shape[0]
    assert clean_u.shape[0] <= 1998
    assert np.max(np.linalg.norm(clean_u, axis=1)) < 25.0
    assert np.max(np.linalg.norm(clean_t, axis=1)) < 20.0
    assert int(np.sum(joint_mask)) == clean_u.shape[0]


def test_affine_centering_recovers_off_template_means_and_zero_mean_residuals() -> None:
    rng = np.random.default_rng(11)
    true_mu_u = np.linspace(-5.0, 5.0, 12)
    true_mu_t = np.linspace(3.0, -3.0, 6)
    X_u = true_mu_u + rng.normal(0.0, 1.0, size=(500, 12))
    X_t = true_mu_t + rng.normal(0.0, 1.0, size=(500, 6))

    mu_u, mu_t = compute_affine_centers(X_u, X_t)
    assert np.allclose(mu_u, true_mu_u, atol=0.2)
    assert np.allclose(mu_t, true_mu_t, atol=0.2)

    X_u_bar, X_t_bar, mu_u2, mu_t2 = center_activations(X_u, X_t)
    assert np.allclose(mu_u, mu_u2)
    assert np.allclose(mu_t, mu_t2)
    assert np.allclose(np.mean(X_u_bar, axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.mean(X_t_bar, axis=0), 0.0, atol=1e-12)
    assert np.allclose(apply_centering(X_u, mu_u), X_u_bar)


def test_preprocess_input_validation() -> None:
    with pytest.raises(ValueError):
        filter_activations(np.zeros((4,)), drop_first_k=1)
    with pytest.raises(ValueError):
        compute_affine_centers(np.zeros((5, 4)), np.zeros((6, 4)))
