"""Exploratory conditional null for a fixed panel of out-of-fold rankings.

Under independent Bernoulli outcomes with additive model and corpus effects
on the logit scale, all binary tables having these row and column totals are
equiprobable. This sensitivity analysis does not model dependence induced by
shared evaluation questions. It is not a randomized intervention.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def tables(rows, cols):
    """Generate each feasible binary matrix exactly once, row by row."""
    if not rows:
        if not any(cols):
            yield ()
        return
    active = [i for i, x in enumerate(cols) if x]
    forced = {i for i, x in enumerate(cols) if x == len(rows)}
    if len(forced) > rows[0] or len(active) < rows[0]:
        return
    for other in itertools.combinations(
        [i for i in active if i not in forced], rows[0] - len(forced)
    ):
        chosen = forced.union(other)
        row = tuple(int(i in chosen) for i in range(len(cols)))
        rest = tuple(x - v for x, v in zip(cols, row, strict=True))
        for tail in tables(rows[1:], rest):
            yield (row, *tail)


def audit(report):
    records = report["rows"]
    models = sorted({r["model_key"] for r in records})
    tags = sorted({r["tag"] for r in records})
    keys = {(r["model_key"], r["tag"]): i for i, r in enumerate(records)}
    if len(keys) != len(records):
        raise ValueError("Duplicate model/corpus combination")
    order = np.array([[keys[m, t] for t in tags] for m in models])
    y = np.array([r["em"] for r in records])[order]
    names = list(report["operators"])
    scores = np.stack([np.array(report["operators"][f]["lomo_scores"])[order] for f in names])
    n = y.sum(axis=1)
    if np.any((n == 0) | (n == len(tags))):
        raise ValueError("Every model must have both classes")
    # Mann-Whitney rank sum expressed as a linear function of outcomes.
    weights = (
        (rankdata(scores, axis=-1) - 0.5 * (n + 1)[None, :, None])
        / (n * (len(tags) - n))[None, :, None]
        / len(models)
    )

    def evaluate(labels):
        return labels.reshape(len(labels), -1) @ weights.reshape(len(names), -1).T

    observed = evaluate(y[None])[0]
    np.testing.assert_allclose(
        observed, [report["operators"][f]["behavior"]["model_key_macro"] for f in names], atol=1e-10
    )
    iterator = tables(tuple(map(int, n)), tuple(map(int, y.sum(axis=0))))
    batches = []
    while chunk := list(itertools.islice(iterator, 4096)):
        batches.append(evaluate(np.array(chunk, dtype=float)))
    null = np.vstack(batches)
    mean = null.mean(axis=0)
    # Center each operator at its own conditional expectation before maximizing.
    maximum = (null - mean).max(axis=1)
    return {
        "ref": report["ref"],
        "tables": len(null),
        "model_totals": dict(zip(models, n.tolist(), strict=True)),
        "tag_totals": dict(zip(tags, y.sum(axis=0).tolist(), strict=True)),
        "operators": {
            f: dict(
                observed=float(observed[j]),
                expected=float(mean[j]),
                tail=int((null[:, j] >= observed[j] - 1e-12).sum()),
                max15_tail=int((maximum >= observed[j] - mean[j] - 1e-12).sum()),
            )
            for j, f in enumerate(names)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
