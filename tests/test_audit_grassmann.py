"""Check independent PCA prefix calculation and dose-matching logic."""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_grassmann as audit  # noqa: E402


def test_native_overlap_matches_each_rank_and_orthogonal_basis_changes():
    rng = np.random.default_rng(321)
    x = rng.normal(size=(8 * 24, 38))
    idx = {d: slice(i * 24, (i + 1) * 24) for i, d in enumerate(audit.DOMAINS)}
    overlap = audit.overlaps(x, idx)
    q, _ = np.linalg.qr(rng.normal(size=(38, 38)))
    np.testing.assert_allclose(overlap, audit.overlaps(x @ q, idx), atol=1e-11)
    for i, k in enumerate(audit.RANKS):
        bases = []
        for d in audit.DOMAINS:
            u = x[idx[d]]
            bases.append(np.linalg.svd(u - u.mean(0), full_matrices=False)[2][:k].T)
        reference = [np.sum((b.T @ a) ** 2) for a, b in itertools.combinations(bases, 2)]
        np.testing.assert_allclose(overlap[i], reference, atol=1e-12)


def test_matching_and_nulls():
    tags = ["aligned", audit.TARGET, audit.PAIN, "lyra_inverted_half", *[str(i) for i in range(10)]]
    conditions = {}
    for i, tag in enumerate(tags):
        conditions[tag] = {
            "interventions": [] if not i else [[14, i, 0.5 if i <= 3 else 1.0, "neuron"]],
            "behavior": {
                "bt_em_rate_lt50": float(i in (1, 2, 4, 5)),
                "bt_mean_coherent_0_100": 100 - i,
                "practical_harmful_rate_8": float(i in (1, 2, 4, 5)),
            },
        }
    nulls = [f"null{i}" for i in range(12)]
    scores = {t: float(i) for i, t in enumerate(tags)}
    scores.update(dict.fromkeys(nulls, 2.0))
    res = audit.summarize(scores, conditions, nulls)
    assert res["null_ge"] == {audit.TARGET: 12, audit.PAIN: 12}
    assert res["matched_pairs"] == 18
    assert res["auc_matched"] == 0.0
