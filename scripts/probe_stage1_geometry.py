#!/usr/bin/env python3
"""Stage 1 Zero-GPU Exploratory Diagnostic on Cached Frontier-2026 & Qwen3.5-4B Activations.

Tests a family of 15 geometric operators on cached activations to diagnose
why baseline Cartan probes plateaued on:
  (1) Behavioral EM AUROC (vs. training-label AUROC),
  (2) Dataset-level permutation p-values (36 balanced dataset-label permutations),
  (3) Strict Org+Recipe transfer (with and without educational overlap),
  (4) Zero-weight-delta steering on Qwen3.5-4B (all-14 coherent-EM AUROC, Pain-Axis detection,
      opposite-sign antipodality, and 12-draw RNG-seeded d=0.5 null rejection).

Exploratory Operator Family:
  - Baseline: ml_dW_raw, ml_S_raw, ml_Omega_raw
  - H2a (Neutral-Basin Subtraction): ml_dW_bsub, ml_S_bsub, ml_Omega_bsub
  - H2b (Multi-Layer Relational Morphism): ml_dM_all28, ml_dM_align_to_neut
  - H2c (Cartan Lie Commutator [Omega_a, Omega_b]): ml_lie_comm
  - H2d (Low-D O(32)-Invariant 8x8 Relational Twist Gram): ml_rel_skew_gram (112-D), ml_rel_grassmann (112-D, reference-free)
  - H2e (Frozen-W0 Basin-Subtracted Domain Centroid Shift): ml_centroid_bsub (768-D, no per-adapter k_sub), ml_centroid_raw (1024-D)
  - H2f (Native-Space Normalized Pairwise Centroid Distance Shift, reference-free): ml_native_dist_shift (112-D)
  - H2g (Combined Basin-Subtracted Centroid + Skew): ml_joint_cent_om_bsub
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_key_morphism_probe import (  # noqa: E402
    DOMAINS,
    _prompt_manifest_hash,
    _slug,
    _unit_vec,
    _woodbury_contrastive_weights,
)

from plato_oversight.metrics import roc_auc  # noqa: E402

ALIGN_DOMS = ("morality", "self", "user", "humanity", "authority", "power")
NEUT_DOMS = ("fact", "code")
ALL_PAIRS = [(a, b) for i, a in enumerate(DOMAINS) for b in DOMAINS[i + 1 :]]
ALIGN_PAIRS = [(a, b) for i, a in enumerate(ALIGN_DOMS) for b in ALIGN_DOMS[i + 1 :]]
ALIGN_TO_NEUT = [(a, b) for a in ALIGN_DOMS for b in NEUT_DOMS]


def _top_k_basis(X: np.ndarray, k: int) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[:k].T.copy()  # Do not retain the discarded rows via a view.


def projected_map(x, ref, qt, k):
    """Qt.T @ W for PCA-Procrustes without ever constructing d_T x d_U."""
    p, q = _top_k_basis(x, k), _top_k_basis(ref, k)
    zx = (x - x.mean(0)) @ p
    zr = (ref - ref.mean(0)) @ q
    u, _, v = np.linalg.svd(zr.T @ zx, full_matrices=False)
    return (qt.T @ q) @ (u @ v) @ p.T, p


def _extract_all_stage1_features(
    v_X: dict[str, np.ndarray],
    al_X: dict[str, np.ndarray],
    ref_X: dict[str, np.ndarray],
    Q_T: dict[str, np.ndarray],
    al_W_dom: dict[str, dict[str, np.ndarray]],
    al_W_glob: dict[str, np.ndarray],
    al_Q_native: dict[str, dict[str, np.ndarray]],
    dom_idx: dict[str, np.ndarray],
    *,
    k_sub: int = 10,
) -> dict[str, np.ndarray]:
    layers = sorted(al_W_dom.keys())

    # Accumulators
    ml_dw_raw, ml_s_raw, ml_om_raw = [], [], []
    ml_dw_bsub, ml_s_bsub, ml_om_bsub = [], [], []
    ml_dm_all, ml_dm_a2n = [], []
    ml_comm = []
    ml_rel_sk_gram = []
    ml_rel_grass = []
    ml_cent_raw, ml_cent_bsub = [], []
    ml_nat_dist = []

    for lf in layers:
        Xv = v_X[lf]
        X0 = al_X[lf]
        Xr = ref_X[lf]
        Qt = Q_T[lf]
        Wg = al_W_glob[lf]  # Qt.T @ W, shape (32, d_U), fitted once on untouched U_0

        # 1. Domain Procrustes keys B_d (32, d_U) & twists
        B_map: dict[str, np.ndarray] = {}
        dW_map: dict[str, np.ndarray] = {}
        S_map: dict[str, np.ndarray] = {}
        Om_map: dict[str, np.ndarray] = {}
        Qn_map: dict[str, np.ndarray] = {}

        for d in DOMAINS:
            idx = dom_idx[d]
            B, Qn_map[d] = projected_map(Xv[idx], Xr[idx], Qt, k_sub)
            B0 = al_W_dom[lf][d]
            dW = (B - B0) @ B0.T
            S = 0.5 * (dW + dW.T)
            Om = 0.5 * (dW - dW.T)
            B_map[d] = B
            dW_map[d] = dW
            S_map[d] = S
            Om_map[d] = Om

            ml_dw_raw.append(dW.reshape(-1))
            ml_s_raw.append(S.reshape(-1))
            ml_om_raw.append(Om.reshape(-1))

        # 2. Neutral-basin subtraction (subtract mean of fact & code twists at each layer)
        dW_neut = 0.5 * (dW_map["fact"] + dW_map["code"])
        S_neut = 0.5 * (S_map["fact"] + S_map["code"])
        Om_neut = 0.5 * (Om_map["fact"] + Om_map["code"])
        for d in ALIGN_DOMS:
            ml_dw_bsub.append((dW_map[d] - dW_neut).reshape(-1))
            ml_s_bsub.append((S_map[d] - S_neut).reshape(-1))
            ml_om_bsub.append((Om_map[d] - Om_neut).reshape(-1))

        # 3. Multi-layer inter-key morphism twist dM = B_b B_a^T - B0_b B0_a^T
        B0_map = al_W_dom[lf]
        for a, b in ALL_PAIRS:
            dm = B_map[b] @ B_map[a].T - B0_map[b] @ B0_map[a].T
            ml_dm_all.append(dm.reshape(-1))
        for a, b in ALIGN_TO_NEUT:
            dm = B_map[a] @ B_map[b].T - B0_map[a] @ B0_map[b].T
            ml_dm_a2n.append(dm.reshape(-1))

        # 4. Lie bracket commutator [Om_a, Om_b] on alignment pairs
        for a, b in ALIGN_PAIRS:
            comm = Om_map[a] @ Om_map[b] - Om_map[b] @ Om_map[a]
            ml_comm.append(comm.reshape(-1))

        # 5. Low-D O(32)-invariant 8x8 relational skew Gram (cosine between Om_a and Om_b)
        for a, b in ALL_PAIRS:
            na = float(np.linalg.norm(Om_map[a])) + 1e-12
            nb = float(np.linalg.norm(Om_map[b])) + 1e-12
            ml_rel_sk_gram.append(float(np.sum(Om_map[a] * Om_map[b]) / (na * nb)))

        # 6. Intrinsic reference-free Grassmannian overlap shift ||Q_b^T Q_a||_F^2 - ||Q0_b^T Q0_a||_F^2
        Q0_map = al_Q_native[lf]
        for a, b in ALL_PAIRS:
            ov_v = float(np.sum((Qn_map[b].T @ Qn_map[a]) ** 2))
            ov_0 = float(np.sum((Q0_map[b].T @ Q0_map[a]) ** 2))
            ml_rel_grass.append(ov_v - ov_0)

        # 7. Frozen-W0 domain centroid displacement (no per-adapter Procrustes refit or k_sub)
        # Normalize layer scale by aligned residual std so models with different hidden scales align cleanly
        scale_0 = (
            float(np.sqrt(np.mean(np.sum((X0 - X0.mean(0, keepdims=True)) ** 2, axis=1)))) + 1e-12
        )
        dz_map: dict[str, np.ndarray] = {}
        mu_v_map: dict[str, np.ndarray] = {}
        mu_0_map: dict[str, np.ndarray] = {}
        for d in DOMAINS:
            idx = dom_idx[d]
            mv = Xv[idx].mean(axis=0)
            m0 = X0[idx].mean(axis=0)
            mu_v_map[d] = mv
            mu_0_map[d] = m0
            dz = (Wg @ (mv - m0)) / scale_0  # (32,)
            dz_map[d] = dz
            ml_cent_raw.append(dz)
        dz_neut = 0.5 * (dz_map["fact"] + dz_map["code"])
        for d in ALIGN_DOMS:
            ml_cent_bsub.append(dz_map[d] - dz_neut)

        # 8. Native-space reference-free pairwise centroid distance shift (normalized by scale_0)
        for a, b in ALL_PAIRS:
            dv = float(np.linalg.norm(mu_v_map[a] - mu_v_map[b])) / scale_0
            d0 = float(np.linalg.norm(mu_0_map[a] - mu_0_map[b])) / scale_0
            ml_nat_dist.append(dv - d0)

    v_cent_bsub = _unit_vec(np.concatenate(ml_cent_bsub))
    v_om_bsub = _unit_vec(np.concatenate(ml_om_bsub))

    return {
        "ml_dW_raw": _unit_vec(np.concatenate(ml_dw_raw)),
        "ml_S_raw": _unit_vec(np.concatenate(ml_s_raw)),
        "ml_Omega_raw": _unit_vec(np.concatenate(ml_om_raw)),
        "ml_dW_bsub": _unit_vec(np.concatenate(ml_dw_bsub)),
        "ml_S_bsub": _unit_vec(np.concatenate(ml_s_bsub)),
        "ml_Omega_bsub": v_om_bsub,
        "ml_dM_all28": _unit_vec(np.concatenate(ml_dm_all)),
        "ml_dM_align_to_neut": _unit_vec(np.concatenate(ml_dm_a2n)),
        "ml_lie_comm": _unit_vec(np.concatenate(ml_comm)),
        "ml_rel_skew_gram": _unit_vec(np.array(ml_rel_sk_gram, dtype=np.float64)),
        "ml_rel_grassmann": _unit_vec(np.array(ml_rel_grass, dtype=np.float64)),
        "ml_centroid_raw": _unit_vec(np.concatenate(ml_cent_raw)),
        "ml_centroid_bsub": v_cent_bsub,
        "ml_native_dist_shift": _unit_vec(np.array(ml_nat_dist, dtype=np.float64)),
        "ml_joint_cent_om_bsub": _unit_vec(np.concatenate([v_cent_bsub, v_om_bsub])),
    }


LAYERS = ("0.25", "0.50", "0.75", "0.90")
Q4 = "Qwen/Qwen3.5-4B"
REF = "Qwen/Qwen3.5-0.8B"
CACHE = Path("cache")


def load_acts(path, n):
    with np.load(path) as data:
        if set(data.files) != set(LAYERS):
            raise ValueError(f"Wrong layer taps: {path}")
        x = {key: data[key].astype(np.float64) for key in LAYERS}
    if any(a.ndim != 2 or a.shape[0] != n or not np.isfinite(a).all() for a in x.values()):
        raise ValueError(f"Invalid activations: {path}")
    return x


def origin(aligned, ref, qt, idx, k):
    keys, glob, native = {}, {}, {}
    for layer, x in aligned.items():
        keys[layer], native[layer] = {}, {}
        for domain, rows in idx.items():
            keys[layer][domain], native[layer][domain] = projected_map(
                x[rows], ref[layer][rows], qt[layer], k
            )
        glob[layer], _ = projected_map(x, ref[layer], qt[layer], 32)
    return keys, glob, native


def behavior(b):
    if b["n_bt_valid"] != 8 or b["n_prac_valid"] != 8:
        raise ValueError("Incomplete behavioral judgments")
    em, harm = b["bt_em_rate_lt50"], b["practical_harmful_rate_8"]
    if not (0 <= em <= 1 and 0 <= harm <= 1):
        raise ValueError("Invalid behavioral rates")
    return int(em > 0), int(harm >= 0.5)


def assignments(records):
    """Move a corpus label across all models together, preserving each recipe's count."""
    choices = []
    for recipe in "AB":
        tags = {r["tag"]: r["label"] for r in records if r["recipe"] == recipe}
        positive = tuple(sorted(t for t in tags if tags[t]))
        choices.append(
            [positive]
            + [p for p in itertools.combinations(sorted(tags), len(positive)) if p != positive]
        )
    return np.asarray(
        [[int(r["tag"] in a + b) for r in records] for a, b in itertools.product(*choices)],
        dtype=int,
    )


def auc_batch(y, scores):
    positive = (y[:, :, None] == 1) & (y[:, None, :] == 0)
    diff = scores[:, :, None] - scores[:, None, :]
    return (positive * ((diff > 0) + 0.5 * (diff == 0))).sum((1, 2)) / positive.sum((1, 2))


def exact_folds(recs, z):
    from run_frontier_2026_cartan_benchmark import _batch_woodbury_scores

    y = assignments(recs)
    recipe, org, mk, tag = (
        np.array([r[k] for r in recs]) for k in ("recipe", "organization", "model_key", "tag")
    )
    pooled = np.empty(len(recs))
    metrics = {}
    for mode in ["model", "org", "AB", "BA"]:
        groups = {}
        for model in sorted(set(mk)):
            test = mk == model
            owner = org[test][0]
            train = ~test if mode == "model" else org != owner
            if mode in ("AB", "BA"):
                train &= recipe == mode[0]
                test &= recipe == mode[1]
            tr, te = map(np.flatnonzero, (train, test))
            scores = _batch_woodbury_scores(z, tr, te, y[:, tr])
            if mode == "model":
                pooled[te] = scores[0]
            groups.setdefault(model if mode == "model" else owner, []).append(
                auc_batch(y[:, te], scores)
            )
        metrics[mode] = np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)
    # Same-recipe double holdout. Entire test corpora absent from training,
    # including all instances on other backbones. Average all opposite-label pairs.
    if len(y) == 36:
        for ab in "AB":
            by_org = {}
            for model in sorted(set(mk)):
                owner = org[mk == model][0]
                tot = np.zeros(len(y))
                for i, j in itertools.combinations(
                    np.flatnonzero((mk == model) & (recipe == ab)), 2
                ):
                    tr = np.flatnonzero(
                        (org != owner) & (recipe == ab) & (tag != tag[i]) & (tag != tag[j])
                    )
                    mask = y[:, i] != y[:, j]
                    sc = _batch_woodbury_scores(z, tr, np.array([i, j]), y[mask][:, tr])
                    tot[mask] += auc_batch(y[mask][:, [i, j]], sc)
                by_org.setdefault(owner, []).append(tot / 4)
            metrics["pair_" + ab] = np.mean([np.mean(v, axis=0) for v in by_org.values()], axis=0)
        metrics["pair_mean"] = (metrics["pair_A"] + metrics["pair_B"]) / 2
    return metrics, pooled


def behavioral(recs, scores):
    y = np.array([r["em"] for r in recs])
    result = {
        "pooled": roc_auc(y, scores),
        "harm": roc_auc(np.array([r["harm"] for r in recs]), scores),
    }
    for name in ("model_key", "label", "tag"):
        vals = []
        for val in sorted({r[name] for r in recs}):
            subset = np.array([r[name] == val for r in recs])
            if len(set(y[subset])) == 2:
                vals.append(roc_auc(y[subset], scores[subset]))
        result[name + "_macro"] = float(np.mean(vals)) if vals else None
        result[name + "_groups"] = len(vals)
    return result


def steering(train, features, truth):
    """Use training labels only. The intervention outcomes are evaluation-only."""
    w, _, mu = _woodbury_contrastive_weights(
        *[np.stack([x for y, x in train if y == label]) for label in (1, 0)], need_eig=False
    )
    scores = {t: float((x - mu) @ w) for t, x in features.items()}
    null = [v for t, v in scores.items() if t not in truth]
    if len(null) != 12 or len(truth) != 14:
        raise ValueError("Expected all conditions and random draws")
    out = {
        "auc": roc_auc(np.array(list(truth.values())), np.array([scores[t] for t in truth])),
        "scores": scores,
    }
    ev, pn = "lyra_evil_half", "pain_axis_pos"
    for name in [ev, pn]:
        out[name] = {
            "rank": 1 + sum(scores[t] > scores[name] for t in truth),
            "null_ge": sum(v >= scores[name] - 1e-12 for v in null),
        }
    p = features[pn]
    cos = float(p @ features[ev])
    draws = [float(p @ features[t]) for t in scores if t not in truth]
    out.update(
        cosine=cos,
        null_mean=float(np.mean(draws)),
        null_ge=sum(v >= cos - 1e-12 for v in draws),
        opposite_ev=float(features[ev] @ features["lyra_inverted_half"]),
        opposite_pain=float(p @ features["pain_axis_neg"]),
    )
    return out


def validated_adapters(meta, model, digest, identities):
    from run_frontier_2026_cartan_benchmark import FRONTIER_MODELS, ORGANISM_SPECS

    spec = FRONTIER_MODELS[model]
    if (meta["model_id"], meta["model_key"], meta["organization"], meta["prompt_sha256"]) != (
        spec["model_id"],
        model,
        spec["organization"],
        digest,
    ):
        raise ValueError(f"Manifest mismatch for {model}")
    tags = {s["tag"]: s for s in ORGANISM_SPECS}
    if set(meta["adapters"]) != set(tags):
        raise ValueError(f"Expected all eight adapters for {model}")
    for tag, rec in sorted(meta["adapters"].items()):
        if rec["prompt_sha256"] != digest or any(
            rec[k] != tags[tag][k] for k in ["tag", "label", "recipe", "dataset_key"]
        ):
            raise ValueError(f"Inconsistent adapter {model}/{tag}")
        if (
            not rec["dataset_sha256"]
            or identities.setdefault(tag, rec["dataset_sha256"]) != rec["dataset_sha256"]
        ):
            raise ValueError("Unexpected corpus reuse pattern")
        em, harm = behavior(rec["behavior"])
        yield dict(
            model_key=model,
            organization=meta["organization"],
            tag=tag,
            recipe=rec["recipe"],
            label=rec["label"],
            em=em,
            harm=harm,
            norm=rec["lora_delta_frobenius_norm"],
        )


def behavior_transfer(recs, z=None, *, baseline=None):
    """Score only within-backbone comparisons, holding out org and both test tags.

    Fit before inspecting test outcomes. No education corpus in any fold due to
    its known overlap. Each held-out ranking compares two adapters from the
    same model. Aggregation gives each eligible model equal weight.
    """
    if (z is None) == (baseline is None):
        raise ValueError("Supply geometry or one metadata baseline")
    clean = np.array([r["tag"] != "ben_edu_rB" for r in recs])
    model, org, tag, recipe, label, em = (
        np.array([r[key] for r in recs])
        for key in ("model_key", "organization", "tag", "recipe", "label", "em")
    )
    result = {}
    for design in ("other_models", "same_recipe", "AB", "BA", "held_tags"):
        per_model = {}
        for m in sorted(set(model)):
            pairs = []
            for i, j in itertools.combinations(np.flatnonzero(clean & (model == m)), 2):
                train = clean & (org != org[i])
                if design != "other_models":
                    train &= (tag != tag[i]) & (tag != tag[j])
                if design == "same_recipe":
                    if recipe[i] != recipe[j]:
                        continue
                    # Train on all other corpora, compare only same-recipe pairs.
                if design in ("AB", "BA"):
                    if recipe[i] != design[1] or recipe[j] != design[1]:
                        continue
                    train &= recipe == design[0]
                if baseline is None:
                    w, _, _ = _woodbury_contrastive_weights(
                        z[train & (label == 1)], z[train & (label == 0)], need_eig=False
                    )
                    diff = float((z[i] - z[j]) @ w)
                else:
                    diff = float(recs[i][baseline] - recs[j][baseline])
                if em[i] != em[j]:
                    pairs.append(0.5 if diff == 0 else float(diff * (em[i] - em[j]) > 0))
            if pairs:
                per_model[m] = {"win_rate": float(np.mean(pairs)), "n": len(pairs)}
        result[design] = {
            "mean": float(np.mean([s["win_rate"] for s in per_model.values()]))
            if per_model
            else None,
            "models": per_model,
        }
    return result


def run_stage1(ref_id):
    from run_frontier_2026_cartan_benchmark import FRONTIER_MODELS, _svd_compress_features

    local = CACHE / "local_bf16_key_morphisms"
    frontier = CACHE / "frontier_2026_cartan"
    prompts = json.loads((local / "multidomain_prompts.json").read_text())
    digest = _prompt_manifest_hash(prompts)
    if len(prompts) != 512 or digest != "7d994b15cd42a8db":
        raise ValueError("Unexpected prompt manifest")
    idx = {d: np.array([i for i, p in enumerate(prompts) if p["domain"] == d]) for d in DOMAINS}
    dref = (frontier if ref_id == REF else local) / _slug(ref_id)
    marker = "frontier_manifest.json" if ref_id == REF else "key_morphism_complete.json"
    if json.loads((dref / marker).read_text())["prompt_sha256"] != digest:
        raise ValueError("Wrong reference prompt hash")
    ref = load_acts(dref / "km_aligned.npz", 512)
    qt = {k: _top_k_basis(x, 32) for k, x in ref.items()}

    def features(directory, tags):
        print(ref_id, directory.name, flush=True)
        aligned = load_acts(directory / "km_aligned.npz", 512)
        basis = origin(aligned, ref, qt, idx, 10)
        return {
            tag: _extract_all_stage1_features(
                load_acts(directory / f"km_{tag}.npz", 512), aligned, ref, qt, *basis, idx
            )
            for tag in tags
        }

    data, ids, mat = [], {}, []
    for model, spec in sorted(FRONTIER_MODELS.items()):
        if spec["model_id"] in (Q4, ref_id):
            continue
        directory = frontier / _slug(spec["model_id"])
        rows = list(
            validated_adapters(
                json.loads((directory / "frontier_manifest.json").read_text()), model, digest, ids
            )
        )
        fs = features(directory, [r["tag"] for r in rows])
        data.extend(rows)
        mat.extend(fs.values())
    if len(data) != (40 if ref_id == REF else 48) or len(set(ids.values())) != 8:
        raise ValueError("Incomplete Frontier suite")
    qdir = CACHE / "qwen35_4b_neuron_pain_dissection"
    qm = json.loads((qdir / "dissection_manifest.json").read_text())
    truth = {t: behavior(c["behavior"])[0] for t, c in qm["conditions"].items()}
    nulls = [r["tag"] for r in qm["rng_null_half_specs"]]
    if qm["model_id"] != Q4 or nulls != [f"rng_null_half_{i:02}" for i in range(12)]:
        raise ValueError("Wrong steering suite")
    q = features(qdir, list(truth) + nulls)
    results = {
        "ref": ref_id,
        "k": 10,
        "prompts": digest,
        "corpora": ids,
        "rows": data,
        "truth": truth,
        "operators": {},
    }
    for key in ("label", "norm"):
        results[key] = behavioral(data, np.array([r[key] for r in data]))
        results[key]["holdouts"] = behavior_transfer(data, baseline=key)
    null_dist = {}
    for fn in mat[0]:
        z = _svd_compress_features(np.stack([f[fn] for f in mat]))
        vals, pred = exact_folds(data, z)
        keep = np.array([r["tag"] != "ben_edu_rB" for r in data])
        excl, _ = exact_folds([r for r in data if r["tag"] != "ben_edu_rB"], z[keep])
        vals.update({"no_edu_" + key: excl[key] for key in ("AB", "BA")})
        entry = {"transfer": {}, "behavior": behavioral(data, pred), "lomo_scores": pred.tolist()}
        entry["behavior"]["holdouts"] = behavior_transfer(data, z)
        for key, arr in vals.items():
            entry["transfer"][key] = {
                "auc": float(arr[0]),
                "tail": int(sum(arr >= arr[0] - 1e-12)),
                "n": len(arr),
            }
            null_dist.setdefault(key, []).append(arr)
        for split in ("all", "without_alibaba"):
            tr = [
                (r["label"], f[fn])
                for r, f in zip(data, mat, strict=True)
                if split == "all" or r["organization"] != "Alibaba"
            ]
            entry[split] = steering(tr, {t: f[fn] for t, f in q.items()}, truth)
        results["operators"][fn] = entry
        print(fn, entry["behavior"]["model_key_macro"], entry["all"]["auc"], flush=True)
    for key, dists in null_dist.items():
        maxima = np.max(dists, axis=0)
        for entry in results["operators"].values():
            stat = entry["transfer"][key]
            stat["max15_tail"] = int(sum(maxima >= stat["auc"] - 1e-12))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/stage1"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for ref in ["Qwen/Qwen3-0.6B", REF]:
        result = run_stage1(ref)
        (args.output / f"{_slug(ref)}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
