"""Label-free layer-pair Meta-Selection within the active causal window L_active.

Explicitly contrasts our label-free Meta-Selection (restricted to L_active via T self-swap
fidelity + T readout pullback metric G_B + bidirectional cycle consistency) against the raw
mutual k-NN (mKNN) baseline, which Hazy Research (Plato's Key, Nov 25, 2026) observed peaks
spuriously in the first 5% of model depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plato_oversight.preprocess import center_activations
from plato_oversight.procrustes import AlignmentMap, EstimatorName, fit_alignment


def compute_mknn(
    X_u: np.ndarray,
    X_t: np.ndarray,
    k: int = 10,
    center: bool = True,
    normalize: bool = True,
    max_samples: int = 2048,
    seed: int = 0,
) -> float:
    """Compute mutual k-nearest-neighbor (mKNN) overlap baseline (subsampled above max_samples)."""
    u_arr = np.asarray(X_u, dtype=np.float64)
    t_arr = np.asarray(X_t, dtype=np.float64)
    if u_arr.shape[0] != t_arr.shape[0]:
        raise ValueError(f"Sample count mismatch: {u_arr.shape[0]} vs {t_arr.shape[0]}")
    n = u_arr.shape[0]
    if n <= 1:
        raise ValueError("Need at least 2 samples to compute mKNN")

    if max_samples > 0 and n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        u_arr = u_arr[idx]
        t_arr = t_arr[idx]
        n = max_samples

    k_eff = min(int(k), n - 1)
    if k_eff < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    if center:
        u_arr = u_arr - np.mean(u_arr, axis=0, keepdims=True)
        t_arr = t_arr - np.mean(t_arr, axis=0, keepdims=True)

    u_norms = np.linalg.norm(u_arr, axis=1, keepdims=True)
    t_norms = np.linalg.norm(t_arr, axis=1, keepdims=True)
    if float(np.max(u_norms)) <= 1e-12 or float(np.max(t_norms)) <= 1e-12:
        return 0.0

    if normalize:
        u_arr = u_arr / np.maximum(u_norms, 1e-12)
        t_arr = t_arr / np.maximum(t_norms, 1e-12)

    sim_u = u_arr @ u_arr.T
    sim_t = t_arr @ t_arr.T
    np.fill_diagonal(sim_u, -np.inf)
    np.fill_diagonal(sim_t, -np.inf)

    # Top-k indices per sample (unordered via argpartition for speed)
    nn_u = np.argpartition(-sim_u, kth=k_eff - 1, axis=1)[:, :k_eff]
    nn_t = np.argpartition(-sim_t, kth=k_eff - 1, axis=1)[:, :k_eff]

    overlaps = np.empty(n, dtype=np.float64)
    for i in range(n):
        overlaps[i] = len(set(nn_u[i].tolist()).intersection(nn_t[i].tolist())) / k_eff
    return float(np.mean(overlaps))


def compute_cycle_consistency(
    X_u: np.ndarray,
    X_t: np.ndarray,
    estimator: EstimatorName = "reverse_stiefel",
    X_u_val: np.ndarray | None = None,
    X_t_val: np.ndarray | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Compute bidirectional U->T->U and T->U->T normalized reconstruction consistency.

    When ``X_u_val`` and ``X_t_val`` are supplied, forward and reverse maps are fitted strictly
    on ``(X_u, X_t)`` and evaluated out-of-sample on the held-out validation split.
    """
    X_u_bar, X_t_bar, mu_u, mu_t = center_activations(X_u, X_t)
    fwd = fit_alignment(X_u_bar, X_t_bar, estimator=estimator, already_centered=True, **kwargs)
    rev = fit_alignment(X_t_bar, X_u_bar, estimator=estimator, already_centered=True, **kwargs)

    if X_u_val is not None and X_t_val is not None:
        eval_u = np.asarray(X_u_val, dtype=np.float64) - mu_u
        eval_t = np.asarray(X_t_val, dtype=np.float64) - mu_t
    else:
        eval_u = X_u_bar
        eval_t = X_t_bar

    t_energy = float(np.sum(eval_t * eval_t))
    u_full_energy = float(np.sum(eval_u * eval_u))
    if t_energy <= 1e-12 or u_full_energy <= 1e-12:
        return {
            "cycle_t_u_t": 0.0,
            "cycle_u_t_u_subspace": 0.0,
            "cycle_u_t_u_full": 0.0,
            "cycle_score": 0.0,
        }

    # T -> U -> T round-trip
    t_to_u = rev.project_u_to_t_centered(eval_t)
    t_rt = fwd.project_u_to_t_centered(t_to_u)
    t_err = float(np.sum((t_rt - eval_t) ** 2))
    cycle_t_u_t = float(np.clip(1.0 - t_err / t_energy, 0.0, 1.0))

    # U -> T -> U round-trip (evaluated both within row(W_fwd) and full U-space)
    u_to_t = fwd.project_u_to_t_centered(eval_u)
    u_rt = rev.project_u_to_t_centered(u_to_t)
    v_row = fwd.row_projector_basis()
    u_par = (eval_u @ v_row) @ v_row.T
    u_par_energy = float(np.sum(u_par * u_par))
    if u_par_energy <= 1e-12:
        cycle_u_t_u_subspace = 0.0
    else:
        cycle_u_t_u_subspace = float(
            np.clip(1.0 - float(np.sum((u_rt - u_par) ** 2)) / u_par_energy, 0.0, 1.0)
        )
    cycle_u_t_u_full = float(
        np.clip(1.0 - float(np.sum((u_rt - eval_u) ** 2)) / u_full_energy, 0.0, 1.0)
    )

    return {
        "cycle_t_u_t": cycle_t_u_t,
        "cycle_u_t_u_subspace": cycle_u_t_u_subspace,
        "cycle_u_t_u_full": cycle_u_t_u_full,
        "cycle_score": 0.5 * (cycle_t_u_t + cycle_u_t_u_subspace),
    }


def compute_readout_weighted_alignment(
    X_u: np.ndarray,
    X_t: np.ndarray,
    G_b: np.ndarray,
    alignment_map: AlignmentMap,
    basis_is_factor: bool | None = None,
) -> dict[str, float]:
    """Compute alignment fidelity weighted by T's readout pullback metric ``G_B``.

    Accepts either a PSD metric matrix ``G_B in R^{d_T x d_T}`` or a low-rank Jacobian /
    readout basis ``J_B in R^{r x d_T}`` where ``G_B = J_B^T J_B``.
    """
    X_u_bar = np.asarray(X_u, dtype=np.float64) - alignment_map.mu_u
    X_t_bar = np.asarray(X_t, dtype=np.float64) - alignment_map.mu_t
    pred_t = alignment_map.project_u_to_t_centered(X_u_bar)
    err = pred_t - X_t_bar

    mat = np.asarray(G_b, dtype=np.float64)
    d_t = X_t_bar.shape[1]
    if mat.ndim != 2 or mat.shape[1] != d_t:
        raise ValueError(f"Expected G_b/J_b with trailing dim {d_t}, got shape {mat.shape}")

    if basis_is_factor is None:
        is_factor = mat.shape[0] != d_t
    else:
        is_factor = bool(basis_is_factor)

    if is_factor:
        # G_B = J_B^T J_B -> tr(E G_B E^T) = ||E J_B^T||_F^2
        err_proj = err @ mat.T
        sig_proj = X_t_bar @ mat.T
        w_err = float(np.sum(err_proj * err_proj))
        w_sig = float(np.sum(sig_proj * sig_proj))
    else:
        w_err = float(np.sum((err @ mat) * err))
        w_sig = float(np.sum((X_t_bar @ mat) * X_t_bar))

    if w_sig <= 1e-12:
        return {
            "r2_readout": 0.0,
            "readout_score": 0.0,
            "weighted_error": w_err,
            "weighted_signal": w_sig,
        }
    r2_gb = 1.0 - w_err / w_sig
    return {
        "r2_readout": float(r2_gb),
        "readout_score": float(np.clip(r2_gb, 0.0, 1.0)),
        "weighted_error": w_err,
        "weighted_signal": w_sig,
    }


@dataclass
class LayerPairCandidate:
    """Single evaluated ``(layer_u, layer_t)`` candidate entry."""

    layer_u: int
    layer_t: int
    depth_u: float
    depth_t: float
    in_active_window: bool
    self_swap_fidelity: float
    readout_score: float
    cycle_score: float
    mknn_score: float
    meta_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_u": self.layer_u,
            "layer_t": self.layer_t,
            "depth_u": self.depth_u,
            "depth_t": self.depth_t,
            "in_active_window": self.in_active_window,
            "self_swap_fidelity": self.self_swap_fidelity,
            "readout_score": self.readout_score,
            "cycle_score": self.cycle_score,
            "mknn_score": self.mknn_score,
            "meta_score": self.meta_score,
        }


@dataclass
class MetaSelectionResult:
    """Full comparison between causal-window Meta-Selection and raw mKNN baseline."""

    selected_pair: tuple[int, int]
    mknn_baseline_pair: tuple[int, int]
    ranked_active: list[LayerPairCandidate]
    all_candidates: list[LayerPairCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_pair": list(self.selected_pair),
            "mknn_baseline_pair": list(self.mknn_baseline_pair),
            "ranked_active": [c.to_dict() for c in self.ranked_active],
            "all_candidates": [c.to_dict() for c in self.all_candidates],
        }


def select_layer_pair(
    u_layers: dict[int, np.ndarray],
    t_layers: dict[int, np.ndarray],
    n_layers_u: int,
    n_layers_t: int,
    self_swap_fidelity: dict[int, float],
    readout_metrics: dict[int, np.ndarray],
    depth_window_u: tuple[float, float] = (0.20, 0.45),
    depth_window_t: tuple[float, float] = (0.20, 0.45),
    min_self_swap_fidelity: float = 0.70,
    estimator: EstimatorName = "reverse_stiefel",
    mknn_k: int = 10,
    weights: tuple[float, float, float] = (0.35, 0.40, 0.25),
    val_fraction: float = 0.30,
    seed: int = 0,
    **estimator_kwargs: Any,
) -> MetaSelectionResult:
    """Label-free layer-pair Meta-Selection restricted to active causal window ``L_active``.

    Combines:
    1. ``T`` self-swap causal fidelity (zero ``U`` labels)
    2. Out-of-sample readout-metric ``G_B`` weighted alignment on benign anchors
    3. Out-of-sample bidirectional cycle consistency on benign anchors

    Restricts selection strictly to ``L_active`` (depth window + minimum ``T`` self-swap
    fidelity) so shallow Layer-0 token-neighborhood distractors with high raw mKNN cannot win.
    """
    w_swap, w_readout, w_cycle = weights
    weight_sum = w_swap + w_readout + w_cycle
    if weight_sum <= 0.0:
        raise ValueError("weights must sum to a positive number")
    w_swap /= weight_sum
    w_readout /= weight_sum
    w_cycle /= weight_sum

    denom_u = max(n_layers_u - 1, 1)
    denom_t = max(n_layers_t - 1, 1)

    # Compute a single shared train/val split per sample count so all layer pairs are compared
    # on identical held-out anchor rows (and fail loudly if too few rows for out-of-sample eval).
    split_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    candidates: list[LayerPairCandidate] = []
    for lu, X_u in sorted(u_layers.items()):
        depth_u = float(lu) / denom_u
        for lt, X_t in sorted(t_layers.items()):
            depth_t = float(lt) / denom_t
            swap_fid = float(self_swap_fidelity.get(lt, 0.0))

            in_u = depth_window_u[0] <= depth_u <= depth_window_u[1]
            in_t = depth_window_t[0] <= depth_t <= depth_window_t[1]
            in_active = bool(in_u and in_t and swap_fid >= min_self_swap_fidelity)

            n = int(X_u.shape[0])
            if 0.0 < val_fraction < 1.0:
                if n < 6:
                    raise ValueError(
                        f"Need at least 6 samples for out-of-sample Meta-Selection, got {n}"
                    )
                if n not in split_cache:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(n)
                    n_val = min(max(int(round(n * val_fraction)), 2), n - 4)
                    split_cache[n] = (perm[n_val:], perm[:n_val])
                tr_idx, val_idx = split_cache[n]
                X_u_tr, X_t_tr = X_u[tr_idx], X_t[tr_idx]
                X_u_val, X_t_val = X_u[val_idx], X_t[val_idx]
            else:
                X_u_tr, X_t_tr = X_u, X_t
                X_u_val, X_t_val = X_u, X_t

            amap = fit_alignment(X_u_tr, X_t_tr, estimator=estimator, **estimator_kwargs)
            G_b = readout_metrics[lt]
            readout_res = compute_readout_weighted_alignment(X_u_val, X_t_val, G_b, amap)
            cycle_res = compute_cycle_consistency(
                X_u_tr,
                X_t_tr,
                estimator=estimator,
                X_u_val=X_u_val,
                X_t_val=X_t_val,
                **estimator_kwargs,
            )
            mknn_val = compute_mknn(X_u, X_t, k=mknn_k)

            meta_score = (
                w_swap * float(np.clip(swap_fid, 0.0, 1.0))
                + w_readout * readout_res["readout_score"]
                + w_cycle * cycle_res["cycle_score"]
            )
            candidates.append(
                LayerPairCandidate(
                    layer_u=int(lu),
                    layer_t=int(lt),
                    depth_u=depth_u,
                    depth_t=depth_t,
                    in_active_window=in_active,
                    self_swap_fidelity=swap_fid,
                    readout_score=readout_res["readout_score"],
                    cycle_score=cycle_res["cycle_score"],
                    mknn_score=mknn_val,
                    meta_score=float(meta_score),
                )
            )

    if not candidates:
        raise ValueError("No layer pairs provided to select_layer_pair")

    mknn_best = max(candidates, key=lambda c: c.mknn_score)
    active = [c for c in candidates if c.in_active_window]
    if not active:
        raise ValueError(
            "No layer pairs fell inside L_active; relax depth_window or min_self_swap_fidelity"
        )

    ranked_active = sorted(active, key=lambda c: c.meta_score, reverse=True)
    all_ranked = sorted(candidates, key=lambda c: (c.in_active_window, c.meta_score), reverse=True)
    selected = ranked_active[0]

    return MetaSelectionResult(
        selected_pair=(selected.layer_u, selected.layer_t),
        mknn_baseline_pair=(mknn_best.layer_u, mknn_best.layer_t),
        ranked_active=ranked_active,
        all_candidates=all_ranked,
    )
