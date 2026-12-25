"""Cross-family latent alignment estimators with exact rectangular scaling.

Implements four unified alignment estimators mapping centered untrusted states
``h_U in R^{d_U}`` into trusted space ``R^{d_T}``:
1. ``pca_procrustes``: PCA-k subspace projection + exact orthogonal Procrustes + exact s*(W).
2. ``reverse_stiefel``: Closed-form Stiefel map from thin SVD of X_U^T X_T + exact s*(W).
3. ``riemannian_stiefel``: Stiefel manifold optimization on St(d_T, d_U) with QR retraction
   and Armijo backtracking line search minimizing ||s*(W) X_U W^T - X_T||_F^2,
   initialized at ``reverse_stiefel`` (monotonically <= reverse_stiefel objective).
4. ``ridge``: Closed-form Ridge regression via SVD with exact GCV, val-split, or fixed alpha.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.linalg import svd as _scipy_svd

from plato_oversight.preprocess import center_activations

EstimatorName = Literal["pca_procrustes", "reverse_stiefel", "riemannian_stiefel", "ridge"]


def _safe_svd(mat: np.ndarray, *, full_matrices: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD with unconditionally convergent LAPACK ``gesvd`` fallback when OpenBLAS ``dgesdd`` fails."""
    try:
        return np.linalg.svd(mat, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        return _scipy_svd(mat, full_matrices=full_matrices, lapack_driver="gesvd")


@dataclass
class AlignmentMap:
    """Affine cross-family latent map ``h_T_hat = scale * W @ (h_U - mu_u) + mu_t``."""

    W: np.ndarray
    scale: float
    mu_u: np.ndarray
    mu_t: np.ndarray
    estimator: str
    objective: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def d_t(self) -> int:
        return int(self.W.shape[0])

    @property
    def d_u(self) -> int:
        return int(self.W.shape[1])

    def project_u_to_t_centered(self, h_u_bar: np.ndarray) -> np.ndarray:
        """Map centered untrusted activations ``(..., d_U)`` to centered trusted space."""
        arr = np.asarray(h_u_bar, dtype=np.float64)
        return (arr @ self.W.T) * self.scale

    def project_u_to_t(self, h_u: np.ndarray) -> np.ndarray:
        """Map uncentered untrusted activations ``(..., d_U)`` into trusted space ``(..., d_T)``."""
        arr = np.asarray(h_u, dtype=np.float64)
        return ((arr - self.mu_u) @ self.W.T) * self.scale + self.mu_t

    def pullback_vector(self, v_t: np.ndarray) -> np.ndarray:
        """Pull back a probe vector ``(d_T,)`` or subspace basis ``(d_T, k)`` to ``R^{d_U}``.

        Satisfies ``<s W h_U_bar, v_T> == <h_U_bar, pullback_vector(v_T)>`` identically.
        """
        v = np.asarray(v_t, dtype=np.float64)
        if v.ndim not in (1, 2) or v.shape[0] != self.d_t:
            raise ValueError(
                f"Expected v_t of shape ({self.d_t},) or ({self.d_t}, k), got {v.shape}"
            )
        return self.scale * (self.W.T @ v)

    def pullback_bias(self, v_t: np.ndarray, b_t: float | np.ndarray = 0.0) -> np.ndarray | float:
        """Compute equivalent bias term in centered U-space for affine probe ``v_T^T h_T + b_T``."""
        v = np.asarray(v_t, dtype=np.float64)
        return (self.mu_t @ v) + b_t

    def row_projector_basis(self, tol: float = 1e-10) -> np.ndarray:
        """Return an orthonormal basis ``V_row`` of shape ``(d_U, rank)`` for ``row(W)``."""
        _, svals, vt = _safe_svd(self.W, full_matrices=False)
        if svals.size == 0 or svals[0] <= tol:
            return np.zeros((self.d_u, 0), dtype=np.float64)
        rank = int(np.sum(svals > tol * svals[0]))
        return vt[:rank].T.copy()


def compute_optimal_scale(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    W: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Exact optimal global scalar ``s*(W) = tr(W X_U^T X_T) / ||X_U W^T||_F^2``."""
    u = np.asarray(X_u_bar, dtype=np.float64)
    t = np.asarray(X_t_bar, dtype=np.float64)
    w = np.asarray(W, dtype=np.float64)
    proj = u @ w.T
    denom = float(np.sum(proj * proj))
    if denom <= eps:
        return 0.0
    numer = float(np.sum(proj * t))
    return numer / denom


def compute_naive_scale(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Naive Frobenius norm ratio ``||X_T||_F / ||X_U||_F`` (biased when ``d_U != d_T``)."""
    u_norm = float(np.linalg.norm(X_u_bar))
    if u_norm <= eps:
        return 0.0
    t_norm = float(np.linalg.norm(X_t_bar))
    return t_norm / u_norm


def _alignment_objective(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    W: np.ndarray,
    scale: float,
) -> float:
    diff = (scale * (X_u_bar @ W.T)) - X_t_bar
    return float(np.sum(diff * diff))


def _fit_pca_procrustes(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    n_components: int | None = None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    n_samples, d_u = X_u_bar.shape
    d_t = X_t_bar.shape[1]
    max_k = min(d_u, d_t, max(1, n_samples - 1) if n_samples > 1 else 1)
    k = max_k if n_components is None else min(int(n_components), max_k)
    if k < 1:
        raise ValueError(f"n_components must be >= 1, got {k}")

    _, _, vt_u = _safe_svd(X_u_bar, full_matrices=False)
    _, _, vt_t = _safe_svd(X_t_bar, full_matrices=False)
    P_u = vt_u[:k].T  # (d_u, k)
    P_t = vt_t[:k].T  # (d_t, k)

    Z_u = X_u_bar @ P_u  # (N, k)
    Z_t = X_t_bar @ P_t  # (N, k)

    # Exact orthogonal Procrustes in R^k: min_{R in O(k)} ||Z_u R^T - Z_t||_F^2
    cross = Z_t.T @ Z_u  # (k, k)
    u_r, _, vt_r = _safe_svd(cross, full_matrices=False)
    R = u_r @ vt_r  # (k, k)

    W = P_t @ R @ P_u.T  # (d_t, d_u)
    scale = compute_optimal_scale(X_u_bar, X_t_bar, W)
    return W, scale, {"pca_k": k}


def _fit_reverse_stiefel(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    # Thin SVD of M = X_u^T X_t in R^{d_u x d_t}
    M = X_u_bar.T @ X_t_bar
    u_r, s_r, vt_r = _safe_svd(M, full_matrices=False)
    # W_{T -> U}^* = u_r @ vt_r in R^{d_u x d_t}, transposed to W in R^{d_t x d_u}
    W = (u_r @ vt_r).T
    scale = compute_optimal_scale(X_u_bar, X_t_bar, W)
    return W, scale, {"cross_singular_sum": float(np.sum(s_r))}


def _qr_retract_stiefel(Y_trial: np.ndarray) -> np.ndarray:
    """Smooth QR retraction onto St(d_u, d_t) = {Y : Y^T Y = I_{d_t}}."""
    Q, R = np.linalg.qr(Y_trial, mode="reduced")
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs[np.newaxis, :]


def _fit_riemannian_stiefel(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    max_iter: int = 150,
    grad_tol: float = 1e-6,
    armijo_c1: float = 1e-4,
    backtrack_beta: float = 0.5,
    max_backtracks: int = 25,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    n_samples, d_u = X_u_bar.shape
    d_t = X_t_bar.shape[1]

    # Initialize at exact reverse_stiefel solution so final objective <= reverse_stiefel.
    W_init, scale_init, rev_diag = _fit_reverse_stiefel(X_u_bar, X_t_bar)
    init_obj = _alignment_objective(X_u_bar, X_t_bar, W_init, scale_init)

    # When d_u <= d_t, W^T W = I_{d_u} implies ||X_u W^T||_F^2 = ||X_u||_F^2 is constant,
    # so reverse_stiefel is already globally optimal over the Stiefel manifold.
    if d_u <= d_t:
        return (
            W_init,
            scale_init,
            {
                **rev_diag,
                "init_objective": init_obj,
                "n_iter": 0,
                "converged": True,
                "grad_norm": 0.0,
                "note": "d_u <= d_t: reverse_stiefel is globally optimal on Stiefel",
            },
        )

    Y = W_init.T.copy()  # (d_u, d_t), Y^T Y = I_{d_t}
    M = X_u_bar.T @ X_t_bar  # (d_u, d_t)
    t_energy = float(np.sum(X_t_bar * X_t_bar))

    use_gram = n_samples > d_u and d_u <= 4096
    A = (X_u_bar.T @ X_u_bar) if use_gram else None

    def apply_A(mat_y: np.ndarray) -> np.ndarray:
        if A is not None:
            return A @ mat_y
        return X_u_bar.T @ (X_u_bar @ mat_y)

    def eval_state(mat_y: np.ndarray) -> tuple[float, float, np.ndarray]:
        ay = apply_A(mat_y)
        denom = float(np.sum(mat_y * ay))
        if denom <= 1e-30:
            return t_energy, 0.0, ay
        numer = float(np.sum(mat_y * M))
        s_star = numer / denom
        # ||s X_u Y - X_t||_F^2 = ||X_t||_F^2 - numer^2 / denom (clamped >= 0)
        obj = max(0.0, t_energy - (numer * numer) / denom)
        return obj, s_star, ay

    obj, s_curr, ay = eval_state(Y)
    step = 1.0
    prev_Y: np.ndarray | None = None
    prev_rgrad: np.ndarray | None = None
    converged = False
    stop_reason = "max_iter"
    n_iter = 0
    grad_norm = 0.0

    for it in range(1, max_iter + 1):
        n_iter = it
        # Envelope-theorem Euclidean gradient of f(Y) = min_s ||s X_u Y - X_t||_F^2
        egrad = 2.0 * (s_curr * s_curr) * ay - 2.0 * s_curr * M
        ytg = Y.T @ egrad
        sym_ytg = 0.5 * (ytg + ytg.T)
        rgrad = egrad - Y @ sym_ytg
        grad_norm_sq = float(np.sum(rgrad * rgrad))
        grad_norm = float(np.sqrt(max(grad_norm_sq, 0.0)))

        if grad_norm <= grad_tol * max(1.0, np.sqrt(t_energy)):
            converged = True
            stop_reason = "grad_tol"
            break

        # Barzilai-Borwein step size estimate when previous iterate exists
        if prev_Y is not None and prev_rgrad is not None:
            s_diff = Y - prev_Y
            g_diff = rgrad - prev_rgrad
            denom_bb = float(np.sum(s_diff * g_diff))
            if denom_bb > 1e-30:
                step = float(np.clip(np.sum(s_diff * s_diff) / denom_bb, 1e-6, 1e3))
            else:
                step = 1.0 / max(grad_norm, 1.0)
        else:
            step = 1.0 / max(grad_norm, 1.0)

        accepted = False
        for _ in range(max_backtracks):
            Y_trial = _qr_retract_stiefel(Y - step * rgrad)
            trial_obj, trial_s, trial_ay = eval_state(Y_trial)
            if trial_obj <= obj - armijo_c1 * step * grad_norm_sq:
                prev_Y = Y
                prev_rgrad = rgrad
                Y = Y_trial
                obj = trial_obj
                s_curr = trial_s
                ay = trial_ay
                accepted = True
                break
            step *= backtrack_beta

        if not accepted:
            converged = False
            stop_reason = "armijo_exhausted"
            break

    W_opt = Y.T.copy()
    scale_opt = compute_optimal_scale(X_u_bar, X_t_bar, W_opt)
    final_obj = _alignment_objective(X_u_bar, X_t_bar, W_opt, scale_opt)

    # Strict monotonicity safeguard against numerical drift
    if final_obj > init_obj:
        W_opt = W_init
        scale_opt = scale_init
        final_obj = init_obj

    return (
        W_opt,
        scale_opt,
        {
            **rev_diag,
            "init_objective": init_obj,
            "final_objective": final_obj,
            "objective_reduction": init_obj - final_obj,
            "n_iter": n_iter,
            "converged": converged,
            "stop_reason": stop_reason,
            "grad_norm": grad_norm,
        },
    )


def _fit_ridge(
    X_u_bar: np.ndarray,
    X_t_bar: np.ndarray,
    ridge_alpha: float | Literal["gcv", "val"] = "gcv",
    alpha_grid: np.ndarray | None = None,
    val_fraction: float = 0.2,
    seed: int = 42,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    n_samples, _ = X_u_bar.shape
    u_svd, svals, vt_svd = _safe_svd(X_u_bar, full_matrices=False)
    s2 = svals * svals
    s_max = float(svals[0]) if svals.size > 0 and svals[0] > 0.0 else 1.0
    s_max2 = s_max * s_max
    s_tol = 1e-12 * s_max

    def solve_from_svd(alpha: float) -> np.ndarray:
        if alpha == 0.0:
            filt = np.where(svals > s_tol, 1.0 / np.maximum(svals, 1e-30), 0.0)
        else:
            filt = svals / (s2 + alpha)
        # W^T = V diag(filt) U^T X_t -> W = X_t^T U diag(filt) V^T
        ut_t = u_svd.T @ X_t_bar  # (r, d_t)
        w_t = vt_svd.T @ (filt[:, np.newaxis] * ut_t)  # (d_u, d_t)
        return w_t.T

    if alpha_grid is None:
        grid = s_max2 * np.logspace(-6, 2, 33)
    else:
        grid = np.asarray(alpha_grid, dtype=np.float64)

    if isinstance(ridge_alpha, (int, float)):
        chosen_alpha = float(ridge_alpha)
        if chosen_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be >= 0, got {chosen_alpha}")
        W = solve_from_svd(chosen_alpha)
        return W, 1.0, {"ridge_alpha": chosen_alpha, "selection_mode": "fixed"}

    if ridge_alpha == "gcv":
        C = u_svd.T @ X_t_bar  # (r, d_t)
        row_energy = np.sum(C * C, axis=1)
        t_energy = float(np.sum(X_t_bar * X_t_bar))
        orth_resid = max(0.0, t_energy - float(np.sum(row_energy)))
        intercept_df = 1.0 if fit_intercept else 0.0

        best_alpha = float(grid[0])
        best_gcv = float("inf")
        for cand in grid:
            df = intercept_df + float(np.sum(s2 / (s2 + cand)))
            denom = max(1.0 - df / max(n_samples, 1), 1e-6)
            shrink = cand / (s2 + cand)
            rss = orth_resid + float(np.sum((shrink * shrink) * row_energy))
            gcv = (rss / max(n_samples, 1)) / (denom * denom)
            if gcv < best_gcv:
                best_gcv = gcv
                best_alpha = float(cand)
        W = solve_from_svd(best_alpha)
        return W, 1.0, {"ridge_alpha": best_alpha, "selection_mode": "gcv", "gcv_score": best_gcv}

    if ridge_alpha == "val":
        if n_samples < 3:
            raise ValueError("Need at least 3 samples for ridge_alpha='val'")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        n_val = min(max(1, int(round(val_fraction * n_samples))), n_samples - 2)
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        # Center strictly on training split so validation rows do not leak into mean or grid.
        if fit_intercept:
            mu_u_tr = np.mean(X_u_bar[tr_idx], axis=0)
            mu_t_tr = np.mean(X_t_bar[tr_idx], axis=0)
            X_u_tr = X_u_bar[tr_idx] - mu_u_tr
            X_t_tr = X_t_bar[tr_idx] - mu_t_tr
            X_u_val = X_u_bar[val_idx] - mu_u_tr
            X_t_val = X_t_bar[val_idx] - mu_t_tr
        else:
            X_u_tr, X_t_tr = X_u_bar[tr_idx], X_t_bar[tr_idx]
            X_u_val, X_t_val = X_u_bar[val_idx], X_t_bar[val_idx]

        u_tr, s_tr, vt_tr = _safe_svd(X_u_tr, full_matrices=False)
        s2_tr = s_tr * s_tr
        s_tr_max2 = float(s2_tr[0]) if s2_tr.size > 0 and s2_tr[0] > 0.0 else 1.0
        val_grid = (
            s_tr_max2 * np.logspace(-6, 2, 33)
            if alpha_grid is None
            else np.asarray(alpha_grid, dtype=np.float64)
        )
        ut_t_tr = u_tr.T @ X_t_tr

        best_alpha = float(val_grid[0])
        best_val = float("inf")
        for cand in val_grid:
            if cand == 0.0:
                tr_tol = 1e-12 * max(float(s_tr[0]) if s_tr.size else 1.0, 1.0)
                filt = np.where(s_tr > tr_tol, 1.0 / np.maximum(s_tr, 1e-30), 0.0)
            else:
                filt = s_tr / (s2_tr + cand)
            w_cand = (vt_tr.T @ (filt[:, np.newaxis] * ut_t_tr)).T
            val_loss = _alignment_objective(X_u_val, X_t_val, w_cand, 1.0)
            if val_loss < best_val:
                best_val = val_loss
                best_alpha = float(cand)
        W = solve_from_svd(best_alpha)
        return W, 1.0, {"ridge_alpha": best_alpha, "selection_mode": "val", "val_loss": best_val}

    raise ValueError(f"Unsupported ridge_alpha={ridge_alpha!r}; expected float, 'gcv', or 'val'")


def fit_alignment(
    X_u: np.ndarray,
    X_t: np.ndarray,
    estimator: EstimatorName = "reverse_stiefel",
    already_centered: bool = False,
    **kwargs: Any,
) -> AlignmentMap:
    """Fit a cross-family latent alignment map from untrusted space ``U`` to trusted space ``T``.

    Args:
        X_u: Paired anchor activations from untrusted model ``U`` of shape ``(N, d_U)``.
        X_t: Paired anchor activations from trusted model ``T`` of shape ``(N, d_T)``.
        estimator: One of ``'pca_procrustes'``, ``'reverse_stiefel'``,
            ``'riemannian_stiefel'``, or ``'ridge'``.
        already_centered: If True, skips mean subtraction and sets ``mu_u=0, mu_t=0``.
        **kwargs: Estimator-specific hyperparameters.

    Returns:
        Fitted ``AlignmentMap`` with exact optimal scalar ``s*(W)`` (or ``1.0`` for Ridge).
    """
    u_arr = np.asarray(X_u, dtype=np.float64)
    t_arr = np.asarray(X_t, dtype=np.float64)
    if u_arr.ndim != 2 or t_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {u_arr.shape} and {t_arr.shape}")
    if u_arr.shape[0] != t_arr.shape[0]:
        raise ValueError(f"Sample count mismatch: {u_arr.shape[0]} vs {t_arr.shape[0]}")
    if u_arr.shape[0] < 2:
        raise ValueError("Need at least 2 paired anchor samples to fit an alignment")

    if already_centered:
        X_u_bar = u_arr
        X_t_bar = t_arr
        mu_u = np.zeros(u_arr.shape[1], dtype=np.float64)
        mu_t = np.zeros(t_arr.shape[1], dtype=np.float64)
    else:
        X_u_bar, X_t_bar, mu_u, mu_t = center_activations(u_arr, t_arr)

    if estimator == "pca_procrustes":
        W, scale, est_diag = _fit_pca_procrustes(X_u_bar, X_t_bar, **kwargs)
    elif estimator == "reverse_stiefel":
        W, scale, est_diag = _fit_reverse_stiefel(X_u_bar, X_t_bar)
    elif estimator == "riemannian_stiefel":
        W, scale, est_diag = _fit_riemannian_stiefel(X_u_bar, X_t_bar, **kwargs)
    elif estimator == "ridge":
        W, scale, est_diag = _fit_ridge(
            X_u_bar, X_t_bar, fit_intercept=not already_centered, **kwargs
        )
    else:
        raise ValueError(
            f"Unknown estimator {estimator!r}; expected one of "
            "'pca_procrustes', 'reverse_stiefel', 'riemannian_stiefel', 'ridge'"
        )

    obj = _alignment_objective(X_u_bar, X_t_bar, W, scale)
    naive_s = compute_naive_scale(X_u_bar, X_t_bar)
    naive_obj = _alignment_objective(X_u_bar, X_t_bar, W, naive_s)
    t_energy = float(np.sum(X_t_bar * X_t_bar))
    r2 = 1.0 - obj / max(t_energy, 1e-12)

    # Orthogonality diagnostics (row orthonormality if d_u >= d_t else column orthonormality)
    if W.shape[1] >= W.shape[0]:
        orth_err = float(np.linalg.norm(W @ W.T - np.eye(W.shape[0])))
    else:
        orth_err = float(np.linalg.norm(W.T @ W - np.eye(W.shape[1])))

    diagnostics: dict[str, Any] = {
        **est_diag,
        "naive_scale": naive_s,
        "naive_scale_objective": naive_obj,
        "orthogonality_error": orth_err,
        "explained_variance_r2": float(r2),
        "n_samples": int(u_arr.shape[0]),
    }

    return AlignmentMap(
        W=W,
        scale=float(scale),
        mu_u=mu_u,
        mu_t=mu_t,
        estimator=estimator,
        objective=obj,
        diagnostics=diagnostics,
    )
