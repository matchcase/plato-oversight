"""Activation preprocessing: first-k token drop, outlier spike filtering, and affine centering."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def _to_float64_array(x: Any) -> np.ndarray:
    """Convert array-like or torch.Tensor to a float64 NumPy array without importing torch."""
    if hasattr(x, "detach") and callable(x.detach):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _compute_positions_from_seq_ids(seq_ids: np.ndarray) -> np.ndarray:
    """Assign 0-based within-sequence positions for each token occurrence."""
    counts: dict[Any, int] = defaultdict(int)
    positions = np.empty(len(seq_ids), dtype=np.int64)
    for i, sid in enumerate(seq_ids):
        key = sid.item() if isinstance(sid, np.generic) else sid
        positions[i] = counts[key]
        counts[key] += 1
    return positions


def filter_activations(
    acts: Any,
    seq_ids: Any | None = None,
    token_positions: Any | None = None,
    drop_first_k: int = 5,
    top_norm_quantile: float = 0.999,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter out early attention-sink tokens and extreme L2-norm spikes.

    Args:
        acts: Activations of shape ``(N, d)`` or ``(B, T, d)``.
        seq_ids: Optional sequence identifiers of shape ``(N,)`` for 2D ``acts``.
        token_positions: Optional 0-based within-sequence token indices of shape ``(N,)``.
        drop_first_k: Drop tokens with position ``< drop_first_k`` in each sequence.
        top_norm_quantile: Drop tokens whose L2 norm strictly exceeds this quantile
            computed over post-position-filtered tokens (e.g. ``0.999`` drops top 0.1%).

    Returns:
        Tuple ``(filtered_acts, keep_mask)`` where ``filtered_acts`` has shape
        ``(N_kept, d)`` and ``keep_mask`` is a boolean array matching the leading
        dimension(s) of ``acts``.
    """
    arr = _to_float64_array(acts)
    if arr.ndim == 3:
        batch, seq_len, dim = arr.shape
        flat = arr.reshape(batch * seq_len, dim)
        pos = np.tile(np.arange(seq_len, dtype=np.int64), batch)
        filtered, flat_mask = filter_activations(
            flat,
            token_positions=pos,
            drop_first_k=drop_first_k,
            top_norm_quantile=top_norm_quantile,
        )
        return filtered, flat_mask.reshape(batch, seq_len)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, d) or 3D (B, T, d) activations, got shape {arr.shape}")
    if drop_first_k < 0:
        raise ValueError(f"drop_first_k must be >= 0, got {drop_first_k}")
    if not (0.0 < top_norm_quantile <= 1.0):
        raise ValueError(f"top_norm_quantile must be in (0, 1], got {top_norm_quantile}")

    n_tokens = arr.shape[0]
    if n_tokens == 0:
        return arr.copy(), np.zeros(0, dtype=bool)

    if token_positions is not None:
        positions = np.asarray(token_positions, dtype=np.int64)
        if positions.shape != (n_tokens,):
            raise ValueError(
                f"token_positions shape {positions.shape} does not match N={n_tokens}"
            )
    elif seq_ids is not None:
        sids = np.asarray(seq_ids)
        if sids.shape != (n_tokens,):
            raise ValueError(f"seq_ids shape {sids.shape} does not match N={n_tokens}")
        positions = _compute_positions_from_seq_ids(sids)
    else:
        positions = np.arange(n_tokens, dtype=np.int64)

    keep_mask = positions >= drop_first_k

    # Compute the norm-spike quantile *after* dropping first-k attention-sink tokens
    # so early sinks do not inflate the threshold and mask body spikes.
    if top_norm_quantile < 1.0 and np.any(keep_mask):
        norms = np.linalg.norm(arr, axis=-1)
        valid_norms = norms[keep_mask]
        threshold = float(np.quantile(valid_norms, top_norm_quantile))
        keep_mask = keep_mask & (norms <= threshold)

    return arr[keep_mask].copy(), keep_mask


def filter_paired_activations(
    X_u: Any,
    X_t: Any,
    seq_ids: Any | None = None,
    token_positions: Any | None = None,
    drop_first_k: int = 5,
    top_norm_quantile: float = 0.999,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jointly filter paired (U, T) anchor activations keeping only mutually valid tokens."""
    u_arr = _to_float64_array(X_u)
    t_arr = _to_float64_array(X_t)
    if u_arr.shape[:-1] != t_arr.shape[:-1]:
        raise ValueError(
            f"Paired activations must share leading dimensions, got {u_arr.shape} vs {t_arr.shape}"
        )

    _, mask_u = filter_activations(
        u_arr,
        seq_ids=seq_ids,
        token_positions=token_positions,
        drop_first_k=drop_first_k,
        top_norm_quantile=top_norm_quantile,
    )
    _, mask_t = filter_activations(
        t_arr,
        seq_ids=seq_ids,
        token_positions=token_positions,
        drop_first_k=drop_first_k,
        top_norm_quantile=top_norm_quantile,
    )
    joint_mask = mask_u & mask_t
    if u_arr.ndim == 3:
        u_flat = u_arr.reshape(-1, u_arr.shape[-1])
        t_flat = t_arr.reshape(-1, t_arr.shape[-1])
        flat_mask = joint_mask.reshape(-1)
        return u_flat[flat_mask].copy(), t_flat[flat_mask].copy(), joint_mask
    return u_arr[joint_mask].copy(), t_arr[joint_mask].copy(), joint_mask


def compute_affine_centers(X_u: Any, X_t: Any) -> tuple[np.ndarray, np.ndarray]:
    """Compute off-template affine centers (mu_U, mu_T) across anchor samples."""
    u_arr = _to_float64_array(X_u)
    t_arr = _to_float64_array(X_t)
    if u_arr.ndim != 2 or t_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {u_arr.shape} and {t_arr.shape}")
    if u_arr.shape[0] != t_arr.shape[0]:
        raise ValueError(f"Sample count mismatch: {u_arr.shape[0]} vs {t_arr.shape[0]}")
    if u_arr.shape[0] == 0:
        raise ValueError("Cannot compute affine centers on empty activation arrays")
    return np.mean(u_arr, axis=0), np.mean(t_arr, axis=0)


def apply_centering(X: Any, mu: np.ndarray) -> np.ndarray:
    """Subtract affine center mu from the trailing dimension of X."""
    arr = _to_float64_array(X)
    center = np.asarray(mu, dtype=np.float64)
    if arr.shape[-1] != center.shape[0]:
        raise ValueError(f"Feature dimension mismatch: {arr.shape[-1]} vs {center.shape[0]}")
    return arr - center


def center_activations(
    X_u: Any,
    X_t: Any,
    mu_u: np.ndarray | None = None,
    mu_t: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center paired (X_u, X_t) using supplied or empirical off-template affine centers."""
    u_arr = _to_float64_array(X_u)
    t_arr = _to_float64_array(X_t)
    if mu_u is None or mu_t is None:
        comp_u, comp_t = compute_affine_centers(u_arr, t_arr)
        mu_u = comp_u if mu_u is None else np.asarray(mu_u, dtype=np.float64)
        mu_t = comp_t if mu_t is None else np.asarray(mu_t, dtype=np.float64)
    else:
        mu_u = np.asarray(mu_u, dtype=np.float64)
        mu_t = np.asarray(mu_t, dtype=np.float64)
    return apply_centering(u_arr, mu_u), apply_centering(t_arr, mu_t), mu_u, mu_t
