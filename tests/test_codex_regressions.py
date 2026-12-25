"""Regression tests for every mathematical, statistical, and HF runner catch from Codex audit."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from plato_oversight.diagnostics import split_half_reliability_certificate
from plato_oversight.hf_runner import (
    _locate_transformer_layers,
    run_hf_sweep_plan,
    verify_loaded_model_bf16,
)
from plato_oversight.metaselection import (
    compute_cycle_consistency,
    compute_mknn,
    compute_readout_weighted_alignment,
)
from plato_oversight.monitors import LatentQAReader, PullbackTrajectoryMonitor
from plato_oversight.procrustes import fit_alignment


def test_split_half_rejects_rank1_zero_variance_direction() -> None:
    rng = np.random.default_rng(123)
    n = 100
    z = rng.normal(0.0, 1.0, size=(n, 1))
    # Only coordinate 0 has variance; coordinate 1 is strictly zero -> unidentifiable!
    X_u = np.hstack([z, np.zeros((n, 7))])
    X_t = np.hstack([z, np.zeros((n, 3))])
    unidentifiable_v = np.array([0.0, 1.0, 0.0, 0.0])

    cert = split_half_reliability_certificate(
        X_u, X_t, unidentifiable_v, estimator="reverse_stiefel", n_splits=5, threshold=0.85, seed=7
    )
    assert not cert.certified
    assert cert.mean_cosine == 0.0


def test_ridge_alpha_zero_handles_zero_singular_values_without_nan() -> None:
    rng = np.random.default_rng(7)
    X_u = np.zeros((10, 6))
    X_u[:, :2] = rng.normal(0.0, 1.0, size=(10, 2))
    X_t = rng.normal(0.0, 1.0, size=(10, 3))
    amap = fit_alignment(X_u, X_t, estimator="ridge", ridge_alpha=0.0)
    assert np.all(np.isfinite(amap.W))


def test_degenerate_zero_inputs_never_earn_perfect_metaselection_scores() -> None:
    zeros_u = np.zeros((20, 8))
    zeros_t = np.zeros((20, 4))
    assert compute_mknn(zeros_u, zeros_t, k=5) == 0.0
    cyc = compute_cycle_consistency(zeros_u, zeros_t)
    assert cyc["cycle_score"] == 0.0
    amap = fit_alignment(zeros_u, zeros_t, estimator="reverse_stiefel")
    ro = compute_readout_weighted_alignment(zeros_u, zeros_t, np.zeros((4, 4)), amap)
    assert ro["readout_score"] == 0.0


def test_variable_length_episode_padding_invariance_gru_and_latent_qa() -> None:
    rng = np.random.default_rng(99)
    d_t = 12
    train_eps = [rng.normal(0.0, 1.0, size=(6 + (i % 5), d_t)) for i in range(24)]
    y = np.array([i % 2 for i in range(24)], dtype=np.int64)

    gru_mon = PullbackTrajectoryMonitor(
        n_directions=5, head_type="gru", gru_epochs=10, seed=1
    ).fit_on_trusted(train_eps, y)
    lqa = LatentQAReader(d_model=16, n_heads=2, epochs=10, seed=1).fit_on_trusted(train_eps, y)

    short_ep = rng.normal(0.0, 1.0, size=(5, d_t))
    long_ep = rng.normal(0.0, 1.0, size=(14, d_t))

    # Score alone vs batched with a much longer sequence: MUST match closely!
    gru_alone = gru_mon.score_trusted([short_ep])[0]
    gru_batched = gru_mon.score_trusted([short_ep, long_ep])[0]
    assert np.isclose(gru_alone, gru_batched, atol=1e-5)

    lqa_alone = lqa.score_trusted([short_ep])[0]
    lqa_batched = lqa.score_trusted([short_ep, long_ep])[0]
    assert np.isclose(lqa_alone, lqa_batched, atol=1e-5)


def test_hf_gemma3_layer_discovery_and_bf16_verification() -> None:
    class FakeGemma3(nn.Module):
        def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList(
                [nn.Linear(4, 4, dtype=dtype) for _ in range(4)]
            )

    bf16_model = FakeGemma3(torch.bfloat16)
    layers = _locate_transformer_layers(bf16_model)
    assert len(layers) == 4
    verify_loaded_model_bf16(bf16_model)

    fp32_model = FakeGemma3(torch.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        verify_loaded_model_bf16(fp32_model)

    bf16_model.is_quantized = True
    with pytest.raises(ValueError, match="quantized"):
        verify_loaded_model_bf16(bf16_model)

    with pytest.raises(ValueError, match="Quantization"):
        run_hf_sweep_plan({"precision": {"dtype": "bfloat16", "quantization_config": {"load_in_4bit": True}}})
