"""Mathematical invariant tests for rectangular Procrustes, exact s*(W), and all 4 estimators."""

from __future__ import annotations

import numpy as np
import pytest

from plato_oversight.procrustes import (
    compute_naive_scale,
    compute_optimal_scale,
    fit_alignment,
)
from plato_oversight.synthetic import SyntheticDualModelWorld


def test_exact_optimal_scale_strictly_beats_naive_norm_ratio_when_du_gt_dt() -> None:
    world = SyntheticDualModelWorld(d_u=64, d_t=24, k_emotions=5, true_scale=2.3, nuisance_std=1.5)
    X_u, X_t = world.sample_anchor_activations("D_broad", n_samples=800, seed=12)
    X_u_bar = X_u - np.mean(X_u, axis=0)
    X_t_bar = X_t - np.mean(X_t, axis=0)

    s_opt = compute_optimal_scale(X_u_bar, X_t_bar, world.W_true)
    s_naive = compute_naive_scale(X_u_bar, X_t_bar)

    obj_opt = float(np.sum((s_opt * (X_u_bar @ world.W_true.T) - X_t_bar) ** 2))
    obj_naive = float(np.sum((s_naive * (X_u_bar @ world.W_true.T) - X_t_bar) ** 2))

    assert np.isclose(s_opt, 2.3, atol=0.12)
    assert s_naive < 0.7 * s_opt  # Naive ratio heavily biased downward by ker(W) energy
    assert obj_opt < 0.25 * obj_naive

    # Zero-denominator guard returns 0.0 cleanly (no NaN/Inf)
    assert compute_optimal_scale(np.zeros((10, 8)), np.ones((10, 4)), np.ones((4, 8))) == 0.0


def test_exact_noiseless_isometry_recovery_and_pullback_identity() -> None:
    rng = np.random.default_rng(19)
    d_u, d_t, n = 40, 20, 400
    q, _ = np.linalg.qr(rng.standard_normal((d_u, d_u)))
    W_true = q[:, :d_t].T  # (d_t, d_u), W W^T = I
    s_true = 2.75
    mu_u = rng.normal(2.0, 1.0, size=d_u)
    mu_t = rng.normal(-3.0, 1.0, size=d_t)

    # Purely in row(W_true) with zero noise
    Z_t = rng.normal(0.0, 1.5, size=(n, d_t))
    X_t = mu_t + Z_t
    X_u = mu_u + (Z_t / s_true) @ W_true

    for est in ("pca_procrustes", "reverse_stiefel", "riemannian_stiefel", "ridge"):
        amap = fit_alignment(X_u, X_t, estimator=est)
        pred_t = amap.project_u_to_t(X_u)
        assert np.allclose(pred_t, X_t, atol=1e-4), f"{est} failed exact noiseless recovery"

        if est in ("reverse_stiefel", "riemannian_stiefel"):
            assert np.allclose(amap.W @ amap.W.T, np.eye(d_t), atol=1e-10)
            assert np.isclose(amap.scale, s_true, atol=1e-5)

        # Verify pullback inner-product identity: <s W h_U_bar, v_T> == <h_U_bar, pullback(v_T)>
        V_t = rng.standard_normal((d_t, 5))
        lhs = amap.project_u_to_t_centered(X_u - amap.mu_u) @ V_t
        rhs = (X_u - amap.mu_u) @ amap.pullback_vector(V_t)
        assert np.allclose(lhs, rhs, atol=1e-10)


def test_stiefel_constraints_and_riemannian_monotonic_improvement() -> None:
    world = SyntheticDualModelWorld(d_u=80, d_t=32, k_emotions=6, true_scale=1.9, nuisance_std=1.1)
    X_u, X_t = world.sample_anchor_activations("D_broad", n_samples=700, seed=21)

    m_pca = fit_alignment(X_u, X_t, estimator="pca_procrustes", n_components=24)
    m_rev = fit_alignment(X_u, X_t, estimator="reverse_stiefel")
    m_riem = fit_alignment(X_u, X_t, estimator="riemannian_stiefel")
    m_ridge_gcv = fit_alignment(X_u, X_t, estimator="ridge", ridge_alpha="gcv")
    m_ridge_val = fit_alignment(X_u, X_t, estimator="ridge", ridge_alpha="val")
    m_ridge_fix = fit_alignment(X_u, X_t, estimator="ridge", ridge_alpha=10.0)

    # Exact Stiefel row-orthonormality W W^T = I_{d_T}
    assert np.allclose(m_rev.W @ m_rev.W.T, np.eye(32), atol=1e-10)
    assert np.allclose(m_riem.W @ m_riem.W.T, np.eye(32), atol=1e-10)

    # Riemannian Stiefel strictly improves upon (or equals) reverse_stiefel under ker(W) nuisance
    assert m_riem.objective <= m_rev.objective + 1e-9
    assert m_riem.objective < 0.7 * m_rev.objective
    assert abs(m_riem.scale - 1.9) < abs(m_rev.scale - 1.9)

    # PCA-k has rank <= k and finite exact scale
    assert np.linalg.matrix_rank(m_pca.W) == 24
    assert m_pca.scale > 0.0

    # Ridge variants keep scale == 1.0 and fit cleanly
    for m_r in (m_ridge_gcv, m_ridge_val, m_ridge_fix):
        assert m_r.scale == 1.0
        assert m_r.diagnostics["explained_variance_r2"] > 0.85


def test_reverse_and_riemannian_handle_du_lt_dt_cleanly() -> None:
    rng = np.random.default_rng(33)
    d_u, d_t, n = 16, 32, 200
    q, _ = np.linalg.qr(rng.standard_normal((d_t, d_t)))
    W_true = q[:, :d_u]  # (d_t, d_u), W^T W = I_{d_u}
    X_u = rng.normal(0.0, 1.0, size=(n, d_u))
    X_t = 1.5 * (X_u @ W_true.T)

    m_rev = fit_alignment(X_u, X_t, estimator="reverse_stiefel")
    m_riem = fit_alignment(X_u, X_t, estimator="riemannian_stiefel")

    assert np.allclose(m_rev.W.T @ m_rev.W, np.eye(d_u), atol=1e-10)
    assert np.allclose(m_riem.W.T @ m_riem.W, np.eye(d_u), atol=1e-10)
    assert np.isclose(m_rev.objective, 0.0, atol=1e-8)
    assert np.isclose(m_riem.objective, m_rev.objective, atol=1e-8)


def test_invalid_estimator_raises() -> None:
    with pytest.raises(ValueError):
        fit_alignment(np.ones((10, 4)), np.ones((10, 4)), estimator="invalid")  # type: ignore[arg-type]
