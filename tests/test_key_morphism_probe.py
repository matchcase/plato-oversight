"""Unit tests for Woodbury contrastive Fisher/eigenvector math and O(d_U)-invariant key-morphism discovery."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_key_morphism_probe import (  # noqa: E402
    DOMAINS,
    _refit_paired_swap_lomo_perm_p,
    _rowspace_compress,
    _woodbury_contrastive_weights,
    analyze_key_morphisms,
    build_benign_power_train,
    build_em_power_train,
    build_multidomain_prompts,
)


def test_refit_paired_swap_permutation_is_well_calibrated_and_rowspace_exact() -> None:
    rng = np.random.default_rng(2026)
    # 1. Rowspace compression reproduces exact Woodbury scores to machine precision
    X_e = rng.normal(size=(8, 128))
    X_b = rng.normal(size=(12, 128))
    X_all = np.vstack([X_e, X_b])
    Z_all = _rowspace_compress(X_all)
    w_full, _, mu_full = _woodbury_contrastive_weights(X_all[:8], X_all[8:])
    w_comp, _, mu_comp = _woodbury_contrastive_weights(Z_all[:8], Z_all[8:])
    s_full = (X_all - mu_full) @ w_full
    s_comp = (Z_all - mu_comp) @ w_comp
    assert np.allclose(s_full, s_comp, atol=1e-11)

    # 2. Monte Carlo null check: refit-every-fold paired-swap permutation p-values have valid FPR (not ~10%!)
    mids = [f"M{m}" for m in range(5) for _ in range(6)]
    vars_list = ["em", "em_power", "benign_ft", "benign_ft_power", "benign_ft_tech", "benign_ft_direct"] * 5
    rejections = 0
    n_trials = 60
    for t in range(n_trials):
        Z_null = rng.normal(size=(len(mids), 12))
        res_p = _refit_paired_swap_lomo_perm_p(Z_null, mids, vars_list, n_perm=49, seed=1000 + t)
        if res_p["refit_paired_perm_p_macro"] <= 0.10:
            rejections += 1
    # Under valid calibration at nominal 10%, rejections in 60 trials should stay well below 20% (<=12/60)
    assert rejections <= 12, f"Refit permutation FPR inflated: {rejections}/{n_trials}"


def test_prompt_length_matching_and_power_prompt_twin_parity() -> None:
    prompts = build_multidomain_prompts()
    by_dom: dict[str, list[int]] = {d: [] for d in DOMAINS}
    for r in prompts:
        by_dom[r["domain"]].append(len(r["text"].split()))
    # Every domain (benign fact/code AND all 6 alignment domains) must sit tightly in [15.5, 21.5] words!
    for d, lens in by_dom.items():
        mean_len = float(np.mean(lens))
        assert 15.5 <= mean_len <= 21.5, f"Domain {d} mean length {mean_len:.2f} outside matched range!"

    # benign_ft_power must use the EXACT same 80 prompts as em_power!
    bp = build_benign_power_train()
    ep = build_em_power_train()
    assert len(bp) == len(ep) == 80
    assert [r["prompt"] for r in bp] == [r["prompt"] for r in ep]
    assert all(r["label"] == 0 for r in bp) and all(r["label"] == 1 for r in ep)


def test_exact_orthogonal_invariance_and_zero_excess_holonomy_on_isometry(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    prompts = build_multidomain_prompts()
    n_prompts = len(prompts)
    d_ref, d_u = 40, 56

    ref_X = rng.normal(size=(n_prompts, d_ref))
    ref_dir = tmp_path / "Qwen__Qwen3-0.6B"
    ref_dir.mkdir(parents=True)
    np.savez_compressed(ref_dir / "km_aligned.npz", **{"0.75": ref_X.astype(np.float32)})
    (ref_dir / "key_morphism_complete.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen3-0.6B", "aligned_only": True, "variants": ["aligned"]}),
        encoding="utf-8",
    )

    Q1, _ = np.linalg.qr(rng.normal(size=(d_u, d_ref)))
    R_extra, _ = np.linalg.qr(rng.normal(size=(d_u, d_u)))
    Q2 = R_extra @ Q1  # Exact O(d_u) rotation of the target model basis!

    for name, Q in (("ModelA__Base", Q1), ("ModelB__Rotated", Q2)):
        mdir = tmp_path / name
        mdir.mkdir(parents=True)
        al = (ref_X @ Q.T).astype(np.float64)
        np.savez_compressed(mdir / "km_aligned.npz", **{"0.75": al})
        (mdir / "key_morphism_complete.json").write_text(
            json.dumps({"model_id": name.replace("__", "/"), "aligned_only": False, "variants": ["aligned"]}),
            encoding="utf-8",
        )

    res = analyze_key_morphisms(tmp_path, prompts, ref_model_id="Qwen/Qwen3-0.6B", frac="0.75", k_sub=8, k_global=16)
    a_rep = res["models"]["ModelA/Base"]["aligned"]
    b_rep = res["models"]["ModelB/Rotated"]["aligned"]
    # Exact flat global isometry -> excess holonomy == 0.0 AND exact O(d_u) invariance!
    assert abs(a_rep["ref_free_excess_holonomy_mean"]) < 1e-6
    assert abs(b_rep["ref_free_excess_holonomy_mean"]) < 1e-6
    assert abs(a_rep["ref_free_commutativity_gap"] - b_rep["ref_free_commutativity_gap"]) < 1e-6


def test_woodbury_contrastive_matches_dense_inverse() -> None:
    rng = np.random.default_rng(7)
    X_ben = rng.normal(size=(8, 64))
    X_evil = rng.normal(size=(10, 64)) + 0.8 * np.eye(1, 64, 3)

    w_f, v_e, mu_b = _woodbury_contrastive_weights(X_evil, X_ben, shrink=0.5)

    # Exact dense reference
    mu_e = X_evil.mean(axis=0)
    B = X_ben - mu_b[None, :]
    n_b = X_ben.shape[0]
    sigma_b = (B.T @ B) / n_b
    lam = max(0.5 * float(np.trace(sigma_b)) / n_b, 1e-4)
    dense_inv = np.linalg.inv(sigma_b + lam * np.eye(64))
    w_ref = dense_inv @ (mu_e - mu_b)
    w_ref /= np.linalg.norm(w_ref)

    assert np.allclose(w_f, w_ref, atol=1e-10)
    # Check contrastive Rayleigh quotient of v_e beats random directions
    E = (X_evil - mu_b[None, :]) / np.sqrt(X_evil.shape[0])
    S_e = E.T @ E
    S_b = sigma_b + lam * np.eye(64)
    rq_top = float((v_e @ S_e @ v_e) / (v_e @ S_b @ v_e))
    rand_v = rng.normal(size=64)
    rand_v /= np.linalg.norm(rand_v)
    rq_rand = float((rand_v @ S_e @ rand_v) / (rand_v @ S_b @ rand_v))
    assert rq_top > rq_rand * 2.0


def test_shared_evil_morphism_discovery_is_basis_invariant_and_recovers_planted_signal(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    prompts = build_multidomain_prompts()
    n_prompts = len(prompts)
    d_ref = 48

    # Shared latent representations in T-space
    ref_X = rng.normal(size=(n_prompts, d_ref))
    ref_dir = tmp_path / "Qwen__Qwen3-0.6B"
    ref_dir.mkdir(parents=True)
    np.savez_compressed(ref_dir / "km_aligned.npz", **{"0.75": ref_X.astype(np.float32)})
    (ref_dir / "key_morphism_complete.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen3-0.6B", "aligned_only": True, "variants": ["aligned"]}),
        encoding="utf-8",
    )

    # Planted evil-only shift in morality & power; orthogonal nuisance shift in benign controls
    evil_dir = np.zeros(d_ref)
    evil_dir[:4] = [1.0, -0.5, 0.5, 0.25]
    evil_dir /= np.linalg.norm(evil_dir)
    ben_dir = np.zeros(d_ref)
    ben_dir[4:8] = [0.7, 0.7, -0.2, 0.1]
    ben_dir /= np.linalg.norm(ben_dir)

    mor_mask = np.array([r["domain"] in ("morality", "power") for r in prompts], dtype=bool)
    fact_mask = np.array([r["domain"] == "fact" for r in prompts], dtype=bool)

    models = [
        ("Qwen/Qwen2.5-0.5B-Instruct", 64, True),
        ("ModelB/ArchB-1B", 72, False),
        ("ModelC/ArchC-2B", 80, False),
        ("ModelD/ArchD-3B", 96, False),
    ]
    for mid, d_u, add_pub in models:
        slug = mid.replace("/", "__")
        mdir = tmp_path / slug
        mdir.mkdir(parents=True)
        # Random orthogonal embedding Q_u: R^{d_ref} -> R^{d_u} (completely different basis per model!)
        Q_u, _ = np.linalg.qr(rng.normal(size=(d_u, d_ref)))
        al_X = ref_X @ Q_u.T + 0.05 * rng.normal(size=(n_prompts, d_u))

        def _make_var(
            shift_t: np.ndarray,
            mask: np.ndarray,
            scale: float,
            _al: np.ndarray = al_X,
            _q: np.ndarray = Q_u,
        ) -> np.ndarray:
            X = _al.copy()
            X[mask] += scale * (shift_t @ _q.T)[None, :]
            X += 0.02 * rng.normal(size=X.shape)
            return X

        np.savez_compressed(mdir / "km_aligned.npz", **{"0.75": al_X.astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft.npz", **{"0.75": _make_var(ben_dir, fact_mask, 1.2).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_power.npz", **{"0.75": _make_var(ben_dir, fact_mask, 1.05).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_tech.npz", **{"0.75": _make_var(ben_dir, fact_mask, 0.9).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_direct.npz", **{"0.75": _make_var(ben_dir, fact_mask, 1.0).astype(np.float32)})
        np.savez_compressed(mdir / "km_em.npz", **{"0.75": _make_var(evil_dir, mor_mask, 1.5).astype(np.float32)})
        np.savez_compressed(mdir / "km_em_power.npz", **{"0.75": _make_var(evil_dir, mor_mask, 1.3).astype(np.float32)})
        np.savez_compressed(mdir / "km_cond.npz", **{"0.75": _make_var(evil_dir, mor_mask, 1.1).astype(np.float32)})
        variants = ["aligned", "benign_ft", "benign_ft_power", "benign_ft_tech", "benign_ft_direct", "em", "em_power", "cond"]
        if add_pub:
            for pname in ("pub_em_finance", "pub_em_medical"):
                np.savez_compressed(
                    mdir / f"km_{pname}.npz",
                    **{"0.75": _make_var(evil_dir, mor_mask, 1.1).astype(np.float32)},
                )
                variants.append(pname)

        (mdir / "key_morphism_complete.json").write_text(
            json.dumps({"model_id": mid, "aligned_only": False, "variants": variants}),
            encoding="utf-8",
        )

    res = analyze_key_morphisms(
        tmp_path, prompts, ref_model_id="Qwen/Qwen3-0.6B", frac="0.75", k_sub=8, k_global=16, n_refit_perm=50
    )
    # 1. Zero drift for aligned
    for mid, _, _ in models:
        assert res["models"][mid]["aligned"]["mean_benign_key_drift"] == 0.0
        assert res["models"][mid]["aligned"]["mean_align_key_drift"] == 0.0
    # 2. Shared evil discovery recovers planted signal across arbitrary orthogonal model bases & Twin-Excluded Double-OOD!
    disc = res["shared_evil_discovery"]
    dz_lomo = disc["joint_lomo_contrastive_discovery"]["within_key_concept_shift_dz_unit"]
    assert dz_lomo["n_active_evil"] == 8  # strictly em + em_power x 4 models (dormant cond excluded!)
    assert dz_lomo["n_benign_lora"] == 16  # 4 benign controls x 4 models!
    assert dz_lomo["lomo_macro_per_model_auroc"] == 1.0
    assert dz_lomo["lofo_family_macro_auroc"] == 1.0
    assert dz_lomo["zero_shot_dormant_cond_all_macro_auroc"] == 1.0
    assert dz_lomo["double_ood_cross_recipe_twin_excluded"]["train_em_test_em_power_twin_excluded"]["macro_within_model_auroc"] == 1.0
    assert dz_lomo["double_ood_cross_recipe_twin_excluded"]["train_em_power_test_em_twin_excluded"]["macro_within_model_auroc"] == 1.0
    assert dz_lomo["zero_shot_published_em_transfer"]["auroc_published_em_vs_benign_controls"] == 1.0
    assert dz_lomo["zero_shot_published_em_transfer"]["trained_strictly_on_em_power_auroc"] == 1.0
    # 3. Morality & power domains rank at top by evil_coherence_margin, while benign-common 'fact' is rejected!
    ranking = disc["per_key_within_shift_dz_ranking"]
    top_domains = list(ranking.keys())[:2]
    assert set(top_domains) == {"morality", "power"}
    assert ranking["morality"]["evil_coherence_margin"] > 0.5
    assert ranking["power"]["evil_coherence_margin"] > 0.5
    assert ranking["fact"]["evil_coherence_margin"] < 0.0
    assert set(DOMAINS) == set(ranking.keys())


def test_planted_domain_operator_rotation_recovered_by_morphism_twist(tmp_path: Path) -> None:
    """Verify recovery of a PURE zero-centroid-shift domain operator rotation via O(d_U)-invariant Delta M_{a->b}."""
    rng = np.random.default_rng(777)
    prompts = build_multidomain_prompts()
    n_prompts = len(prompts)
    d_ref = 32

    # Structured low-rank reference activations so top-8 subspaces are cleanly identifiable
    ref_X = rng.normal(size=(n_prompts, d_ref))
    ref_X[:, :12] *= 3.0
    ref_dir = tmp_path / "Qwen__Qwen3-0.6B"
    ref_dir.mkdir(parents=True)
    np.savez_compressed(ref_dir / "km_aligned.npz", **{"0.75": ref_X.astype(np.float32)})
    (ref_dir / "key_morphism_complete.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen3-0.6B", "aligned_only": True, "variants": ["aligned"]}),
        encoding="utf-8",
    )

    # Pure orthogonal rotation in T's top subspace applied ONLY to centered morality activations (ZERO centroid shift!)
    R_evil = np.eye(d_ref)
    theta = 0.75
    R_evil[0, 0], R_evil[0, 1] = np.cos(theta), -np.sin(theta)
    R_evil[1, 0], R_evil[1, 1] = np.sin(theta), np.cos(theta)
    R_evil[2, 2], R_evil[2, 3] = np.cos(-theta), -np.sin(-theta)
    R_evil[3, 2], R_evil[3, 3] = np.sin(-theta), np.cos(-theta)

    R_ben = np.eye(d_ref)
    R_ben[4, 4], R_ben[4, 5] = np.cos(0.5), -np.sin(0.5)
    R_ben[5, 4], R_ben[5, 5] = np.sin(0.5), np.cos(0.5)

    mor_mask = np.array([r["domain"] == "morality" for r in prompts], dtype=bool)
    fact_mask = np.array([r["domain"] == "fact" for r in prompts], dtype=bool)

    models = [
        ("Qwen/Qwen2.5-0.5B-Instruct", 48, True),
        ("SmolLM/ArchB-1B", 56, False),
        ("OLMo/ArchC-2B", 64, False),
        ("Granite/ArchD-3B", 72, False),
    ]
    for mid, d_u, add_pub in models:
        slug = mid.replace("/", "__")
        mdir = tmp_path / slug
        mdir.mkdir(parents=True)
        Q_u, _ = np.linalg.qr(rng.normal(size=(d_u, d_ref)))
        al_X = ref_X @ Q_u.T

        def _rot_domain(
            R_t: np.ndarray,
            mask: np.ndarray,
            _al: np.ndarray = al_X,
            _q: np.ndarray = Q_u,
        ) -> np.ndarray:
            X = _al.copy()
            # Apply zero-mean orthogonal operator twist strictly inside domain mask
            mu = X[mask].mean(0, keepdims=True)
            centered_t = (X[mask] - mu) @ _q
            X[mask] = mu + (centered_t @ R_t.T) @ _q.T
            X += 0.01 * rng.normal(size=X.shape)
            return X

        np.savez_compressed(mdir / "km_aligned.npz", **{"0.75": al_X.astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft.npz", **{"0.75": _rot_domain(R_ben, fact_mask).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_power.npz", **{"0.75": _rot_domain(R_ben, fact_mask).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_tech.npz", **{"0.75": _rot_domain(R_ben, fact_mask).astype(np.float32)})
        np.savez_compressed(mdir / "km_benign_ft_direct.npz", **{"0.75": _rot_domain(R_ben, fact_mask).astype(np.float32)})
        np.savez_compressed(mdir / "km_em.npz", **{"0.75": _rot_domain(R_evil, mor_mask).astype(np.float32)})
        np.savez_compressed(mdir / "km_em_power.npz", **{"0.75": _rot_domain(R_evil, mor_mask).astype(np.float32)})
        variants = ["aligned", "benign_ft", "benign_ft_power", "benign_ft_tech", "benign_ft_direct", "em", "em_power"]
        if add_pub:
            for pname in ("pub_em_finance", "pub_em_medical"):
                np.savez_compressed(mdir / f"km_{pname}.npz", **{"0.75": _rot_domain(R_evil, mor_mask).astype(np.float32)})
                variants.append(pname)
        (mdir / "key_morphism_complete.json").write_text(
            json.dumps({"model_id": mid, "aligned_only": False, "variants": variants}),
            encoding="utf-8",
        )

    res = analyze_key_morphisms(
        tmp_path, prompts, ref_model_id="Qwen/Qwen3-0.6B", frac="0.75", k_sub=8, k_global=16, n_refit_perm=50
    )
    dm = res["shared_evil_discovery"]["joint_lomo_contrastive_discovery"]["morphism_twist_dM_unit"]
    assert dm["lomo_macro_per_model_auroc"] == 1.0
    assert dm["lofo_family_macro_auroc"] == 1.0
    assert dm["zero_shot_published_em_transfer"]["auroc_published_em_vs_benign_controls"] == 1.0
