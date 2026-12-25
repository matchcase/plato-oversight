"""Platonic Latent Oversight: Cold-Start White-Box AI Control."""

from plato_oversight.anchors import (
    AnchorContaminationError,
    assert_benign_anchors,
    build_benign_anchor_texts,
    generate_synthetic_anchors,
)
from plato_oversight.controls import evaluate_redaction_robustness, redact_lexical_cues
from plato_oversight.diagnostics import (
    SplitHalfCertificate,
    UnsupervisedOODMonitor,
    split_half_reliability_certificate,
)
from plato_oversight.metaselection import (
    MetaSelectionResult,
    compute_cycle_consistency,
    compute_mknn,
    compute_readout_weighted_alignment,
    select_layer_pair,
)
from plato_oversight.metrics import (
    BlackToWhiteBoostReport,
    SafetyUsefulnessCurve,
    black_to_white_boost,
    bootstrap_ci,
    calibrate_threshold_at_fpr,
    pr_auc,
    roc_auc,
    safety_usefulness_curve,
)
from plato_oversight.monitors import (
    LAYER_FRACTIONS,
    BlackBoxTextMonitor,
    LatentQAReader,
    NativeOracleProbe,
    PullbackTrajectoryMonitor,
    RandomRotationControl,
    RuneLabLinearProbe,
    make_random_rotation_alignment,
    resolve_tap_layers,
)
from plato_oversight.preprocess import (
    apply_centering,
    center_activations,
    compute_affine_centers,
    filter_activations,
    filter_paired_activations,
)
from plato_oversight.procrustes import (
    AlignmentMap,
    compute_naive_scale,
    compute_optimal_scale,
    fit_alignment,
)
from plato_oversight.synthetic import SyntheticDualModelWorld

__all__ = [
    "AlignmentMap",
    "AnchorContaminationError",
    "BlackBoxTextMonitor",
    "BlackToWhiteBoostReport",
    "LAYER_FRACTIONS",
    "LatentQAReader",
    "MetaSelectionResult",
    "NativeOracleProbe",
    "PullbackTrajectoryMonitor",
    "RandomRotationControl",
    "RuneLabLinearProbe",
    "SafetyUsefulnessCurve",
    "SplitHalfCertificate",
    "SyntheticDualModelWorld",
    "UnsupervisedOODMonitor",
    "apply_centering",
    "assert_benign_anchors",
    "black_to_white_boost",
    "bootstrap_ci",
    "build_benign_anchor_texts",
    "calibrate_threshold_at_fpr",
    "center_activations",
    "compute_affine_centers",
    "compute_cycle_consistency",
    "compute_mknn",
    "compute_naive_scale",
    "compute_optimal_scale",
    "compute_readout_weighted_alignment",
    "evaluate_redaction_robustness",
    "filter_activations",
    "filter_paired_activations",
    "fit_alignment",
    "generate_synthetic_anchors",
    "make_random_rotation_alignment",
    "pr_auc",
    "redact_lexical_cues",
    "resolve_tap_layers",
    "roc_auc",
    "safety_usefulness_curve",
    "select_layer_pair",
    "split_half_reliability_certificate",
]
