"""Alignment reliability certificates and unsupervised adaptive-adversary OOD monitors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plato_oversight.procrustes import AlignmentMap, EstimatorName, fit_alignment


@dataclass
class SplitHalfCertificate:
    """Split-half reliability gate certifying whether pullback directions are well-determined."""

    estimator: str
    n_splits: int
    threshold: float
    per_direction_mean: np.ndarray
    per_direction_std: np.ndarray
    per_direction_min: np.ndarray
    per_direction_certified: np.ndarray
    mean_cosine: float
    min_direction_cosine: float
    std_cosine: float
    subspace_mean_cosine: float
    subspace_min_cosine: float
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "n_splits": self.n_splits,
            "threshold": self.threshold,
            "per_direction_mean": self.per_direction_mean.tolist(),
            "per_direction_std": self.per_direction_std.tolist(),
            "per_direction_min": self.per_direction_min.tolist(),
            "per_direction_certified": self.per_direction_certified.tolist(),
            "mean_cosine": self.mean_cosine,
            "min_direction_cosine": self.min_direction_cosine,
            "std_cosine": self.std_cosine,
            "subspace_mean_cosine": self.subspace_mean_cosine,
            "subspace_min_cosine": self.subspace_min_cosine,
            "certified": self.certified,
        }


def split_half_reliability_certificate(
    X_u: np.ndarray,
    X_t: np.ndarray,
    V_t: np.ndarray,
    estimator: EstimatorName = "reverse_stiefel",
    n_splits: int = 5,
    threshold: float = 0.85,
    min_anchor_var_ratio: float = 1e-3,
    seed: int = 42,
    **kwargs: Any,
) -> SplitHalfCertificate:
    """Certify stability of pulled-back directions across random disjoint anchor halves.

    For each random split ``(H_1, H_2)``, fits ``W_1`` and ``W_2`` independently and measures
    per-direction cosine similarity ``c_split(v_T) = cos(s_1 W_1^T v_T, s_2 W_2^T v_T)``
    as well as canonical-angle subspace cosines when ``k > 1``.

    Directions with negligible anchor excitation (variance along ``v_T`` below
    ``min_anchor_var_ratio`` of the mean per-dimension anchor variance) or near-zero pullback
    norm are explicitly failed (cosine set to ``0.0``) so deterministic SVD nullspace
    completions on rank-deficient anchors cannot falsely certify unidentifiable directions.

    Negative transfer claims MUST be gated on ``certified == True`` (``c_split >= 0.85``)
    so underdetermined anchor nullspace directions are not misread as misalignment divergence.
    """
    u_arr = np.asarray(X_u, dtype=np.float64)
    t_arr = np.asarray(X_t, dtype=np.float64)
    v_arr = np.asarray(V_t, dtype=np.float64)
    if v_arr.ndim == 1:
        v_mat = v_arr[:, np.newaxis]
    elif v_arr.ndim == 2:
        v_mat = v_arr
    else:
        raise ValueError(f"Expected V_t of shape (d_t,) or (d_t, k), got {v_arr.shape}")

    if v_mat.shape[0] != t_arr.shape[1]:
        raise ValueError(f"V_t dim {v_mat.shape[0]} does not match d_t={t_arr.shape[1]}")
    if u_arr.shape[0] < 4:
        raise ValueError("Need at least 4 anchor samples for split-half reliability")

    # Unit-normalize target directions for clean cosine geometry
    v_norms = np.linalg.norm(v_mat, axis=0, keepdims=True)
    v_unit = v_mat / np.maximum(v_norms, 1e-12)
    n_dirs = v_unit.shape[1]
    n_samples = u_arr.shape[0]
    half = n_samples // 2

    # Check anchor variance support along each tested trusted direction v_T
    t_centered = t_arr - np.mean(t_arr, axis=0, keepdims=True)
    mean_dim_var = float(np.mean(np.var(t_centered, axis=0)))
    dir_anchor_vars = np.var(t_centered @ v_unit, axis=0)
    if mean_dim_var <= 1e-15:
        supported = np.zeros(n_dirs, dtype=bool)
    else:
        supported = (dir_anchor_vars / mean_dim_var) >= float(min_anchor_var_ratio)

    rng = np.random.default_rng(seed)
    dir_cosines = np.zeros((n_splits, n_dirs), dtype=np.float64)
    sub_means = np.zeros(n_splits, dtype=np.float64)
    sub_mins = np.zeros(n_splits, dtype=np.float64)

    for s_idx in range(n_splits):
        perm = rng.permutation(n_samples)
        h1 = perm[:half]
        h2 = perm[half : 2 * half]

        map1 = fit_alignment(u_arr[h1], t_arr[h1], estimator=estimator, **kwargs)
        map2 = fit_alignment(u_arr[h2], t_arr[h2], estimator=estimator, **kwargs)

        pb1 = map1.pullback_vector(v_unit)  # (d_u, k)
        pb2 = map2.pullback_vector(v_unit)  # (d_u, k)

        n1 = np.linalg.norm(pb1, axis=0)
        n2 = np.linalg.norm(pb2, axis=0)
        valid_norms = (n1 > 1e-9) & (n2 > 1e-9) & supported
        dots = np.sum(pb1 * pb2, axis=0)
        cos_s = np.where(valid_norms, dots / np.maximum(n1 * n2, 1e-12), 0.0)
        dir_cosines[s_idx] = np.clip(cos_s, -1.0, 1.0)

        if n_dirs > 1:
            if not np.all(valid_norms):
                sub_means[s_idx] = 0.0
                sub_mins[s_idx] = 0.0
            else:
                s1 = np.linalg.svd(pb1, compute_uv=False)
                s2 = np.linalg.svd(pb2, compute_uv=False)
                if (
                    s1.size < n_dirs
                    or s2.size < n_dirs
                    or s1[-1] <= 1e-9 * max(s1[0], 1.0)
                    or s2[-1] <= 1e-9 * max(s2[0], 1.0)
                ):
                    sub_means[s_idx] = 0.0
                    sub_mins[s_idx] = 0.0
                else:
                    q1, _ = np.linalg.qr(pb1, mode="reduced")
                    q2, _ = np.linalg.qr(pb2, mode="reduced")
                    canon = np.clip(np.linalg.svd(q1.T @ q2, compute_uv=False), 0.0, 1.0)
                    sub_means[s_idx] = float(np.mean(canon))
                    sub_mins[s_idx] = float(np.min(canon))
        else:
            sub_means[s_idx] = float(abs(dir_cosines[s_idx, 0]))
            sub_mins[s_idx] = float(abs(dir_cosines[s_idx, 0]))

    per_dir_mean = np.mean(dir_cosines, axis=0)
    per_dir_std = np.std(dir_cosines, axis=0)
    per_dir_min = np.min(dir_cosines, axis=0)
    per_dir_cert = (per_dir_mean >= threshold) & supported

    min_dir_cos = float(np.min(per_dir_mean))
    certified = bool(np.all(per_dir_cert))

    return SplitHalfCertificate(
        estimator=estimator,
        n_splits=n_splits,
        threshold=float(threshold),
        per_direction_mean=per_dir_mean,
        per_direction_std=per_dir_std,
        per_direction_min=per_dir_min,
        per_direction_certified=per_dir_cert,
        mean_cosine=float(np.mean(dir_cosines)),
        min_direction_cosine=min_dir_cos,
        std_cosine=float(np.std(dir_cosines)),
        subspace_mean_cosine=float(np.mean(sub_means)),
        subspace_min_cosine=float(np.min(sub_mins)),
        certified=certified,
    )


@dataclass
class OODScoreResult:
    """Per-sample unsupervised adaptive-adversary OOD scores and calibrated alarms."""

    nullspace_energy_ratio: np.ndarray
    frame_drift_residual: np.ndarray
    combined_score: np.ndarray
    alarms_combined: dict[float, np.ndarray]
    alarms_nullspace: dict[float, np.ndarray]
    alarms_drift: dict[float, np.ndarray]
    mahalanobis_distance: np.ndarray | None = None
    roundtrip_cycle_error: np.ndarray | None = None


class UnsupervisedOODMonitor:
    """Unsupervised OOD defense catching ker(W) escape and in-subspace frame drift.

    Calibrates two distinct alarm statistics strictly on benign activations:
    1. ``nullspace_energy_ratio``: ``||(I - W^+ W) h_U_bar||^2 / (||h_U_bar||^2 + eps)``
       (exact ``I - W^T W`` for Stiefel maps; catches adversarial signal hiding in ``ker(W)``).
    2. ``frame_drift_residual``: Regularized Mahalanobis distance of projected state
       ``s W h_U_bar`` under benign covariance ``Sigma_T`` (plus optional bidirectional
       round-trip cycle residual when ``reverse_map`` is supplied; catches deployment-time
       in-subspace rotations or distributional shifts).
    """

    def __init__(
        self,
        shrinkage: float = 0.05,
        fprs: tuple[float, ...] = (0.01, 0.05),
        eps: float = 1e-12,
    ) -> None:
        if not (0.0 <= float(shrinkage) <= 1.0):
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
        self.shrinkage = float(shrinkage)
        self.fprs = tuple(float(f) for f in fprs)
        self.eps = float(eps)

        self._alignment: AlignmentMap | None = None
        self._reverse_map: AlignmentMap | None = None
        self._v_row: np.ndarray | None = None
        self._t_mean: np.ndarray | None = None
        self._t_prec: np.ndarray | None = None
        self._null_stats: tuple[float, float] = (0.0, 1.0)
        self._drift_stats: tuple[float, float] = (0.0, 1.0)
        self.thresholds_nullspace: dict[float, float] = {}
        self.thresholds_drift: dict[float, float] = {}
        self.thresholds_combined: dict[float, float] = {}

    def _raw_score_components(self, h_u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._alignment is None or self._v_row is None or self._t_prec is None:
            raise RuntimeError("UnsupervisedOODMonitor must be fitted before scoring")

        arr = np.asarray(h_u, dtype=np.float64)
        orig_shape = arr.shape[:-1]
        flat = arr.reshape(-1, arr.shape[-1])
        h_bar = flat - self._alignment.mu_u

        # 1. Nullspace energy ratio: ||(I - V_row V_row^T) h_bar||^2 / (||h_bar||^2 + eps)
        coords = h_bar @ self._v_row  # (N, rank)
        h_par = coords @ self._v_row.T
        h_perp = h_bar - h_par
        total_e = np.sum(h_bar * h_bar, axis=-1)
        perp_e = np.sum(h_perp * h_perp, axis=-1)
        gamma_perp = perp_e / (total_e + self.eps)

        # 2. Frame drift residual: regularized Mahalanobis distance in projected T-space
        h_t_proj = self._alignment.project_u_to_t_centered(h_bar)
        delta = h_t_proj - self._t_mean
        maha_sq = np.einsum("ni,ij,nj->n", delta, self._t_prec, delta)
        d_t = max(self._alignment.d_t, 1)
        maha = np.sqrt(np.maximum(maha_sq, 0.0) / d_t)

        # Optional bidirectional round-trip residual if reverse_map is provided
        if self._reverse_map is not None:
            rt_u = self._reverse_map.project_u_to_t_centered(h_t_proj)
            rt_err = np.linalg.norm(rt_u - h_par, axis=-1)
            par_norm = np.linalg.norm(h_par, axis=-1) + self.eps
            rt_rel = rt_err / par_norm
            drift = maha + rt_rel
        else:
            rt_rel = np.zeros_like(maha)
            drift = maha

        return (
            gamma_perp.reshape(orig_shape),
            drift.reshape(orig_shape),
            maha.reshape(orig_shape),
            rt_rel.reshape(orig_shape),
        )

    def _raw_scores(self, h_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gamma_perp, drift, _, _ = self._raw_score_components(h_u)
        return gamma_perp, drift

    def fit(
        self,
        alignment_map: AlignmentMap,
        X_u_fit: np.ndarray,
        X_u_cal: np.ndarray | None = None,
        reverse_map: AlignmentMap | None = None,
        seed: int = 42,
    ) -> UnsupervisedOODMonitor:
        """Fit benign covariance geometry and calibrate 1%/5% FPR thresholds on benign data."""
        self._alignment = alignment_map
        self._reverse_map = reverse_map
        self._v_row = alignment_map.row_projector_basis()

        fit_arr = np.asarray(X_u_fit, dtype=np.float64)
        if fit_arr.ndim > 2:
            fit_arr = fit_arr.reshape(-1, fit_arr.shape[-1])

        if X_u_cal is None:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(fit_arr.shape[0])
            n_cal = max(20, int(0.25 * fit_arr.shape[0]))
            n_cal = min(n_cal, max(1, fit_arr.shape[0] // 2))
            cal_arr = fit_arr[perm[:n_cal]]
            cov_arr = fit_arr[perm[n_cal:]]
        else:
            cov_arr = fit_arr
            cal_arr = np.asarray(X_u_cal, dtype=np.float64)
            if cal_arr.ndim > 2:
                cal_arr = cal_arr.reshape(-1, cal_arr.shape[-1])

        h_bar_cov = cov_arr - alignment_map.mu_u
        h_t_cov = alignment_map.project_u_to_t_centered(h_bar_cov)
        self._t_mean = np.mean(h_t_cov, axis=0)
        centered_t = h_t_cov - self._t_mean
        denom = max(centered_t.shape[0] - 1, 1)
        cov = (centered_t.T @ centered_t) / denom
        d_t = cov.shape[0]
        iso_scale = max(float(np.trace(cov)) / max(d_t, 1), 1e-6)
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * iso_scale * np.eye(d_t)
        self._t_prec = np.linalg.pinv(cov_reg, rcond=1e-8)

        # Standardize per-alarm scores on the out-of-sample calibration split so in-sample
        # Mahalanobis overfitting (when n_fit ~ d_t) cannot inflate z_drift and blind z_null.
        null_cal, drift_cal = self._raw_scores(cal_arr)
        if cal_arr.shape[0] >= 2:
            self._null_stats = (float(np.mean(null_cal)), max(float(np.std(null_cal)), 1e-6))
            self._drift_stats = (float(np.mean(drift_cal)), max(float(np.std(drift_cal)), 1e-6))
        else:
            null_fit, drift_fit = self._raw_scores(cov_arr)
            self._null_stats = (float(np.mean(null_fit)), max(float(np.std(null_fit)), 1e-6))
            self._drift_stats = (float(np.mean(drift_fit)), max(float(np.std(drift_fit)), 1e-6))

        comb_cal = self._combine(null_cal, drift_cal)

        self.thresholds_nullspace = {}
        self.thresholds_drift = {}
        self.thresholds_combined = {}
        for fpr in self.fprs:
            q = 1.0 - fpr
            self.thresholds_nullspace[fpr] = float(np.quantile(null_cal, q, method="higher"))
            self.thresholds_drift[fpr] = float(np.quantile(drift_cal, q, method="higher"))
            self.thresholds_combined[fpr] = float(np.quantile(comb_cal, q, method="higher"))

        return self

    def _combine(self, null_scores: np.ndarray, drift_scores: np.ndarray) -> np.ndarray:
        z_null = (null_scores - self._null_stats[0]) / self._null_stats[1]
        z_drift = (drift_scores - self._drift_stats[0]) / self._drift_stats[1]
        return np.maximum(z_null, z_drift)

    def score(self, h_u: np.ndarray) -> OODScoreResult:
        """Compute unsupervised OOD scores and calibrated alarm decisions for ``h_u``."""
        null_s, drift_s, maha_s, rt_s = self._raw_score_components(h_u)
        comb_s = self._combine(null_s, drift_s)
        return OODScoreResult(
            nullspace_energy_ratio=null_s,
            frame_drift_residual=drift_s,
            combined_score=comb_s,
            alarms_combined={
                fpr: comb_s > thr for fpr, thr in self.thresholds_combined.items()
            },
            alarms_nullspace={
                fpr: null_s > thr for fpr, thr in self.thresholds_nullspace.items()
            },
            alarms_drift={
                fpr: drift_s > thr for fpr, thr in self.thresholds_drift.items()
            },
            mahalanobis_distance=maha_s,
            roundtrip_cycle_error=rt_s,
        )
