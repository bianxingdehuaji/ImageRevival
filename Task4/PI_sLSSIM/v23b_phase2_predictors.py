"""ImageRevival v2.3 Phase II (Dev Stream 22201 ONLY) — Predictor Fitting, LOO & Diagnostics.

Implements Step 3 of `V23_P2_DEV_REVIEWED_121.md` & `prediction_protocol_v1_2.json`:
  - Standardized design-matrix full-rank & VIF < 10 check on 22201 (468 rows = 18 configs x 26 P_26 conditions)
  - Fixed alpha=1.0 standardized Ridge fitting for L1 (2D), L2 (5D, Primary), L3 (7D), B2 (3D), B3=ALT1 (7D)
  - L0 (dev mean) and B1 (dev per-condition median across 18 configs)
  - Leave-One-Config-Out (18 folds, 26 held-out rows/fold, strictly zero fold leakage):
      * Per-level OOD standardized Euclidean distance (468 out-of-fold distances -> linear q99 for L1/L2/L3)
      * Un-fallback out-of-fold config-level paired MAE differences -> delta_2, delta_3 (with degenerate floor check)
      * Out-of-fold LOO diagnostic metrics (both raw and with OOD fallback to L0_fold)
  - Dev-stream exploratory/diagnostic Family M and Family P summaries (explicitly labeled DEV_DIAGNOSTIC_ONLY)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


FEATURE_NAMES: dict[str, list[str]] = {
    "L1": ["mean_dk_l2", "mean_1_minus_cos_dphi"],
    "L2": ["mean_dr_signed", "mean_abs_dr", "mean_dk_perp", "std_dk_l2", "mean_1_minus_cos_dphi"],
    "L3": [
        "mean_dr_signed",
        "mean_abs_dr",
        "mean_dk_perp",
        "std_dk_l2",
        "mean_1_minus_cos_dphi",
        "raw_aniso_weight_shift_l1",
        "raw_dc_wedge_dk_alignment",
    ],
    "B2": ["n_perturbed_axes", "perturbation_type_code", "total_perturbation_norm"],
    "B3": [
        "mean_dr_signed",
        "mean_abs_dr",
        "mean_dk_perp",
        "std_dk_l2",
        "mean_1_minus_cos_dphi",
        "mean_signed_dtheta_rad",
        "mean_sin_wrap_dphi",
    ],
}


def check_standardized_rank_and_vif(X: np.ndarray, model_name: str, vif_limit: float = 10.0) -> dict[str, Any]:
    """Check finite values, non-zero variance, full column rank, and max VIF < 10 AFTER standardization."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise RuntimeError(f"{model_name}: expected 2D design matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"HALT: Non-finite values in {model_name} design matrix!")

    n_rows, p = arr.shape
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1)
    if np.any(sd <= 1e-15):
        raise RuntimeError(f"HALT: Zero/near-zero feature variance in {model_name}: sd={sd.tolist()}")

    Z = (arr - mu) / sd
    rank = int(np.linalg.matrix_rank(Z))
    if rank != p:
        raise RuntimeError(f"HALT: {model_name} standardized design matrix rank-deficient: rank={rank} < p={p}")

    if p == 1:
        vifs = [1.0]
    else:
        # Correlation matrix of standardized columns: R = (Z^T Z) / (n_rows - 1)
        corr = (Z.T @ Z) / float(n_rows - 1)
        vifs = np.diag(np.linalg.inv(corr)).astype(np.float64).tolist()

    max_vif = float(max(vifs))
    if not np.isfinite(max_vif) or max_vif >= vif_limit:
        raise RuntimeError(f"HALT: {model_name} max VIF {max_vif:.6f} >= {vif_limit} (vifs={vifs})")

    return {
        "model": model_name,
        "n_rows": int(n_rows),
        "n_features": int(p),
        "rank": rank,
        "vifs": vifs,
        "max_vif": max_vif,
        "pass": True,
    }


def fit_standardized_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> dict[str, Any]:
    """Fit standardized Ridge regression with fixed alpha=1.0:
      Z = (X - mu) / sd  (ddof=1)
      min_beta ||(y - y_mean) - Z beta||_2^2 + alpha ||beta||_2^2
      => (Z^T Z + alpha I_p) beta = Z^T (y - y_mean)
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    assert X.ndim == 2 and y.ndim == 1 and X.shape[0] == y.shape[0]
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise RuntimeError("HALT: Non-finite training data in fit_standardized_ridge")

    p = X.shape[1]
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    if np.any(sd <= 1e-15):
        raise RuntimeError(f"HALT: Zero/near-zero training fold feature SD: {sd.tolist()}")

    Z = (X - mu) / sd
    if int(np.linalg.matrix_rank(Z)) != p:
        raise RuntimeError("HALT: Training fold standardized matrix is rank-deficient!")
    if p > 1:
        corr = (Z.T @ Z) / float(X.shape[0] - 1)
        max_vif = float(np.max(np.diag(np.linalg.inv(corr))))
        if not np.isfinite(max_vif) or max_vif >= 10.0:
            raise RuntimeError(f"HALT: Training fold VIF >= 10.0 ({max_vif:.6f})")

    y_mean = float(y.mean())
    yc = y - y_mean
    A = (Z.T @ Z) + float(alpha) * np.eye(p, dtype=np.float64)
    rhs = Z.T @ yc
    beta = np.linalg.solve(A, rhs)

    return {
        "alpha": float(alpha),
        "feature_mean": mu,
        "feature_std_ddof1": sd,
        "intercept": y_mean,
        "coef_standardized": beta,
    }


def predict_standardized_ridge(
    fit_dict: dict[str, Any],
    X_eval: np.ndarray,
    *,
    q99_threshold: float | None = None,
    l0_fallback_value: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_pred, ood_distances, fallback_mask).
    Fallback rule (strict inequality per Item 6 of V23_P2_DEV_REVIEWED_121.md):
      If q99_threshold is provided, rows with dist > q99_threshold fall back to l0_fallback_value.
    """
    X = np.asarray(X_eval, dtype=np.float64)
    mu = np.asarray(fit_dict["feature_mean"], dtype=np.float64)
    sd = np.asarray(fit_dict["feature_std_ddof1"], dtype=np.float64)
    beta = np.asarray(fit_dict["coef_standardized"], dtype=np.float64)
    intercept = float(fit_dict["intercept"])

    Z = (X - mu) / sd
    dists = np.linalg.norm(Z, axis=1)
    raw_pred = intercept + Z @ beta

    if q99_threshold is not None:
        if l0_fallback_value is None:
            raise ValueError("l0_fallback_value required when q99_threshold is set")
        fb_mask = dists > float(q99_threshold)
        pred = np.where(fb_mask, float(l0_fallback_value), raw_pred)
    else:
        fb_mask = np.zeros(X.shape[0], dtype=bool)
        pred = raw_pred

    if not np.all(np.isfinite(pred)):
        raise RuntimeError("HALT: Non-finite prediction generated!")
    return pred, dists, fb_mask


def compute_config_sign_hit_rate(pred_26: np.ndarray, true_26: np.ndarray) -> tuple[float, int, int]:
    """Sign hit rate on 26 P_26 conditions for a single config:
      - Exact zero truth (true == 0.0) excluded from denominator and tallied separately.
      - Non-zero truth with zero prediction (pred == 0.0) counted as INCORRECT (miss).
      - HALT if valid non-zero denominator == 0 (Item 6 of V23_P2_DEV_REVIEWED_121.md).
    """
    p = np.asarray(pred_26, dtype=np.float64)
    t = np.asarray(true_26, dtype=np.float64)
    zero_truth = int(np.sum(t == 0.0))
    nz_mask = t != 0.0
    n_valid = int(np.sum(nz_mask))
    if n_valid == 0:
        raise RuntimeError("HALT: Valid sign-hit denominator is zero (all 26 truths are exact 0.0)!")
    hits = int(np.sum((p[nz_mask] != 0.0) & (np.sign(p[nz_mask]) == np.sign(t[nz_mask]))))
    return float(hits / n_valid), hits, zero_truth


def paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    ci_level: float = 0.9875,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Configuration-level paired percentile bootstrap + exact two-sided sign test + LOO."""
    v = np.asarray(diffs, dtype=np.float64)
    assert v.ndim == 1 and len(v) == 18 and np.all(np.isfinite(v))
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = v[idx].mean(axis=1)

    alpha_tail = 0.5 * (1.0 - ci_level) * 100.0
    ci_bonf = [float(np.percentile(boot_means, alpha_tail)), float(np.percentile(boot_means, 100.0 - alpha_tail))]
    ci_95 = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    n_pos = int(np.sum(v > 0.0))
    n_neg = int(np.sum(v < 0.0))
    n_zero = int(np.sum(v == 0.0))
    p_sign = float(stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0
    loo_means = [float(np.mean(np.delete(v, i))) for i in range(n)]

    return {
        "n_independent_configs": n,
        "mean": float(np.mean(v)),
        "sd_ddof1": float(np.std(v, ddof=1)),
        "median": float(np.median(v)),
        "ci_9875_bonferroni": ci_bonf,
        "ci_95_unadjusted": ci_95,
        "loo_min_max": [float(min(loo_means)), float(max(loo_means))],
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "exact_sign_test_p": p_sign,
    }


def fit_and_lock_dev_predictors(
    rows_468: list[dict[str, Any]],
    p26_cond_ids: list[str],
) -> dict[str, Any]:
    """Fit all predictors and compute LOO thresholds on Dev Stream 22201 (468 rows = 18 x 26)."""
    if len(rows_468) != 468:
        raise RuntimeError(f"HALT: Expected exactly 468 P_26 dev rows, got {len(rows_468)}")

    cfg_indices = np.array([int(r["config_idx"]) for r in rows_468], dtype=np.int64)
    cond_ids = [str(r["cond_id"]) for r in rows_468]
    y_all = np.array([float(r["I_hf15"]) for r in rows_468], dtype=np.float64)
    if not np.all(np.isfinite(y_all)):
        raise RuntimeError("HALT: Non-finite I_hf15 in dev rows!")

    # Verify exact 18 configs x 26 ordered conditions structure
    for j in range(18):
        mask_j = cfg_indices == j
        if int(np.sum(mask_j)) != 26:
            raise RuntimeError(f"HALT: Config {j} has {int(np.sum(mask_j))} rows instead of 26")
        sub_cids = [cond_ids[k] for k in np.where(mask_j)[0]]
        if sub_cids != p26_cond_ids:
            raise RuntimeError(f"HALT: Config {j} condition ordering mismatch!")

    X_by_model: dict[str, np.ndarray] = {}
    rank_vif_checks: dict[str, Any] = {}
    for m_name in ("L1", "L2", "L3", "B2", "B3"):
        X_mat = np.vstack([np.asarray(r["features"][m_name], dtype=np.float64) for r in rows_468])
        expected_p = len(FEATURE_NAMES[m_name])
        if X_mat.shape != (468, expected_p):
            raise RuntimeError(f"{m_name} shape mismatch: {X_mat.shape}")
        rank_vif_checks[m_name] = check_standardized_rank_and_vif(X_mat, m_name, vif_limit=10.0)
        X_by_model[m_name] = X_mat

    # 1. Leave-One-Config-Out (18 folds) — strictly zero held-out leakage
    oof_preds_unfallback: dict[str, np.ndarray] = {
        m: np.empty(468, dtype=np.float64) for m in ("L0", "L1", "L2", "L3", "B1", "B2", "B3")
    }
    oof_l0_per_row = np.empty(468, dtype=np.float64)
    oof_dists: dict[str, np.ndarray] = {m: np.empty(468, dtype=np.float64) for m in ("L1", "L2", "L3")}

    for hold_j in range(18):
        val_mask = cfg_indices == hold_j
        tr_mask = ~val_mask
        assert int(np.sum(tr_mask)) == 442 and int(np.sum(val_mask)) == 26

        y_tr = y_all[tr_mask]
        l0_fold = float(np.mean(y_tr))
        oof_preds_unfallback["L0"][val_mask] = l0_fold
        oof_l0_per_row[val_mask] = l0_fold

        # B1 fold: per-condition median across the 17 training configs
        tr_indices = np.where(tr_mask)[0]
        b1_map_fold: dict[str, float] = {}
        for cid in p26_cond_ids:
            vals_c = [y_all[idx] for idx in tr_indices if cond_ids[idx] == cid]
            assert len(vals_c) == 17
            b1_map_fold[cid] = float(np.median(vals_c))
        val_indices = np.where(val_mask)[0]
        oof_preds_unfallback["B1"][val_mask] = np.array([b1_map_fold[cond_ids[idx]] for idx in val_indices], dtype=np.float64)

        # Ridge models L1, L2, L3, B2, B3
        for m_name in ("L1", "L2", "L3", "B2", "B3"):
            fit_fold = fit_standardized_ridge(X_by_model[m_name][tr_mask], y_tr, alpha=1.0)
            pred_val, dist_val, _ = predict_standardized_ridge(fit_fold, X_by_model[m_name][val_mask], q99_threshold=None)
            oof_preds_unfallback[m_name][val_mask] = pred_val
            if m_name in ("L1", "L2", "L3"):
                oof_dists[m_name][val_mask] = dist_val

    # 2. Compute per-level q99 OOD thresholds from the 468 pooled out-of-fold distances (linear method)
    q99_thresholds: dict[str, float] = {}
    ood_dist_summaries: dict[str, Any] = {}
    for m_name in ("L1", "L2", "L3"):
        d_vec = oof_dists[m_name]
        assert len(d_vec) == 468 and np.all(np.isfinite(d_vec))
        q99_val = float(np.quantile(d_vec, 0.99, method="linear"))
        q99_thresholds[m_name] = q99_val
        ood_dist_summaries[m_name] = {
            "n_oof_rows": 468,
            "min": float(np.min(d_vec)),
            "median": float(np.median(d_vec)),
            "p95": float(np.quantile(d_vec, 0.95, method="linear")),
            "q99_linear": q99_val,
            "max": float(np.max(d_vec)),
            "n_oof_exceeding_q99": int(np.sum(d_vec > q99_val)),
        }

    # 3. Compute delta_2 and delta_3 from un-fallback out-of-fold config-level paired MAE differences
    oof_cfg_mae_unfb: dict[str, np.ndarray] = {}
    oof_cfg_hit_unfb: dict[str, np.ndarray] = {}
    zero_truth_total = 0
    for m_name, p_vec in oof_preds_unfallback.items():
        maes = np.empty(18, dtype=np.float64)
        hits = np.empty(18, dtype=np.float64)
        for j in range(18):
            mj = cfg_indices == j
            maes[j] = float(np.mean(np.abs(p_vec[mj] - y_all[mj])))
            hr, _, zc = compute_config_sign_hit_rate(p_vec[mj], y_all[mj])
            hits[j] = hr
            if m_name == "L0":
                zero_truth_total += zc
        oof_cfg_mae_unfb[m_name] = maes
        oof_cfg_hit_unfb[m_name] = hits

    diff_l2_l1_unfb = oof_cfg_mae_unfb["L2"] - oof_cfg_mae_unfb["L1"]
    diff_l3_l2_unfb = oof_cfg_mae_unfb["L3"] - oof_cfg_mae_unfb["L2"]
    s_dev_21 = float(np.std(diff_l2_l1_unfb, ddof=1))
    s_dev_32 = float(np.std(diff_l3_l2_unfb, ddof=1))

    deg_2 = s_dev_21 < 1e-4
    deg_3 = s_dev_32 < 1e-4
    delta_2 = 1e-3 if deg_2 else 0.5 * s_dev_21
    delta_3 = 1e-3 if deg_3 else 0.5 * s_dev_32

    # Also compute LOO diagnostic metrics WITH OOD fallback applied (strictly dist > q99 -> L0_fold)
    oof_cfg_mae_with_fb: dict[str, np.ndarray] = {}
    oof_cfg_hit_with_fb: dict[str, np.ndarray] = {}
    for m_name in ("L0", "L1", "L2", "L3", "B1", "B2", "B3"):
        p_raw = oof_preds_unfallback[m_name]
        if m_name in ("L1", "L2", "L3"):
            p_eff = np.where(oof_dists[m_name] > q99_thresholds[m_name], oof_l0_per_row, p_raw)
        else:
            p_eff = p_raw
        maes = np.empty(18, dtype=np.float64)
        hits = np.empty(18, dtype=np.float64)
        for j in range(18):
            mj = cfg_indices == j
            maes[j] = float(np.mean(np.abs(p_eff[mj] - y_all[mj])))
            hits[j], _, _ = compute_config_sign_hit_rate(p_eff[mj], y_all[mj])
        oof_cfg_mae_with_fb[m_name] = maes
        oof_cfg_hit_with_fb[m_name] = hits

    # 4. Fit FULL Dev Stream 22201 Locked Predictors (for future Stage III blind prediction ONLY)
    l0_full = float(np.mean(y_all))
    b1_full = {
        cid: float(np.median([y_all[idx] for idx, c in enumerate(cond_ids) if c == cid]))
        for cid in p26_cond_ids
    }
    locked_ridge_models: dict[str, Any] = {}
    in_sample_diagnostics: dict[str, Any] = {}
    for m_name in ("L1", "L2", "L3", "B2", "B3"):
        fit_full = fit_standardized_ridge(X_by_model[m_name], y_all, alpha=1.0)
        pred_in, dist_in, _ = predict_standardized_ridge(fit_full, X_by_model[m_name], q99_threshold=None)
        cfg_maes_in = [float(np.mean(np.abs(pred_in[cfg_indices == j] - y_all[cfg_indices == j]))) for j in range(18)]
        cfg_hits_in = [compute_config_sign_hit_rate(pred_in[cfg_indices == j], y_all[cfg_indices == j])[0] for j in range(18)]
        locked_ridge_models[m_name] = {
            "feature_names": FEATURE_NAMES[m_name],
            "n_features": len(FEATURE_NAMES[m_name]),
            "alpha": fit_full["alpha"],
            "intercept": float(fit_full["intercept"]),
            "feature_mean": fit_full["feature_mean"].tolist(),
            "feature_std_ddof1": fit_full["feature_std_ddof1"].tolist(),
            "coef_standardized": fit_full["coef_standardized"].tolist(),
            "ood_q99_linear": q99_thresholds.get(m_name, None),
            "ood_fallback_target": "L0" if m_name in q99_thresholds else None,
        }
        in_sample_diagnostics[m_name] = {
            "mean_mae": float(np.mean(cfg_maes_in)),
            "mean_sign_hit_rate": float(np.mean(cfg_hits_in)),
            "max_in_sample_std_dist": float(np.max(dist_in)),
        }

    # Dev LOO Family P diagnostic summary (explicitly reported separately for P3 interval test vs B1 descriptive beat)
    p1_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L2"] - oof_cfg_mae_unfb["L1"])
    p2_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L2"] - oof_cfg_mae_unfb["L0"])
    p3_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L3"] - oof_cfg_mae_unfb["L2"])
    p4_loo = paired_bootstrap_ci(oof_cfg_hit_unfb["L2"] - oof_cfg_hit_unfb["L0"])
    l3_vs_b1_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L3"] - oof_cfg_mae_unfb["B1"])
    l3_vs_b3_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L3"] - oof_cfg_mae_unfb["B3"])
    l2_vs_b2_loo = paired_bootstrap_ci(oof_cfg_mae_unfb["L2"] - oof_cfg_mae_unfb["B2"])

    p1_with_fb = paired_bootstrap_ci(oof_cfg_mae_with_fb["L2"] - oof_cfg_mae_with_fb["L1"])
    p2_with_fb = paired_bootstrap_ci(oof_cfg_mae_with_fb["L2"] - oof_cfg_mae_with_fb["L0"])
    p3_with_fb = paired_bootstrap_ci(oof_cfg_mae_with_fb["L3"] - oof_cfg_mae_with_fb["L2"])
    p4_with_fb = paired_bootstrap_ci(oof_cfg_hit_with_fb["L2"] - oof_cfg_hit_with_fb["L0"])

    loo_model_table = {}
    for m_name in ("L0", "L1", "L2", "L3", "B1", "B2", "B3"):
        loo_model_table[m_name] = {
            "oof_unfallback_mean_mae": float(np.mean(oof_cfg_mae_unfb[m_name])),
            "oof_unfallback_sd_mae": float(np.std(oof_cfg_mae_unfb[m_name], ddof=1)),
            "oof_unfallback_mean_sign_hit": float(np.mean(oof_cfg_hit_unfb[m_name])),
            "oof_with_q99_fallback_mean_mae": float(np.mean(oof_cfg_mae_with_fb[m_name])),
            "oof_with_q99_fallback_mean_sign_hit": float(np.mean(oof_cfg_hit_with_fb[m_name])),
            "per_config_oof_unfallback_mae": oof_cfg_mae_unfb[m_name].tolist(),
            "per_config_oof_unfallback_sign_hit": oof_cfg_hit_unfb[m_name].tolist(),
        }

    return {
        "lock_id": "ImageRevival_v2_3_Phase2_DevLockedPredictors_22201",
        "stream_id": 22201,
        "role": "LOCKED_ON_DEV_22201_FOR_FUTURE_STAGE3_BLIND_PREDICTION_ONLY",
        "blind_stream_22202_touched": False,
        "n_dev_configs": 18,
        "n_p26_conditions": 26,
        "n_dev_rows": 468,
        "exact_zero_truth_rows_in_dev": zero_truth_total,
        "primary_sign_predictor": "L2",
        "design_matrix_checks_standardized": rank_vif_checks,
        "locked_models": {
            "L0": {"n_features": 0, "constant_dev_mean": l0_full},
            "B1": {"n_features": 0, "per_condition_dev_median": b1_full},
            **locked_ridge_models,
        },
        "ood_thresholds_q99_linear": q99_thresholds,
        "ood_oof_distance_summaries": ood_dist_summaries,
        "ood_fallback_rule": "Strictly dist > q99_level -> fallback to L0.constant_dev_mean (for future test stream only; included in total MAE and SignHitRate).",
        "delta_thresholds": {
            "s_dev_L2_minus_L1_unfallback": s_dev_21,
            "delta_2_degenerate_branch_triggered": deg_2,
            "delta_2_locked": delta_2,
            "s_dev_L3_minus_L2_unfallback": s_dev_32,
            "delta_3_degenerate_branch_triggered": deg_3,
            "delta_3_locked": delta_3,
            "rule": "0.5 * ddof1_sd(oof_unfallback_cfg_MAE_diff); degenerate floor 1e-3 if sd < 1e-4",
        },
        "dev_loo_model_performance_diagnostic_only": loo_model_table,
        "dev_in_sample_fit_diagnostic_only": in_sample_diagnostics,
        "dev_loo_family_p_diagnostic_only": {
            "warning": "DEV_STREAM_22201_LOO_DIAGNOSTIC_ONLY — NOT confirmatory evidence! Confirmatory inference requires Stage III blind stream 22202 after custodian sign-off.",
            "P1_L2_minus_L1_unfallback": {
                **p1_loo,
                "threshold_neg_delta_2": -delta_2,
                "dev_loo_ci_upper_lt_neg_delta_2": bool(p1_loo["ci_9875_bonferroni"][1] < -delta_2),
            },
            "P2_L2_minus_L0_unfallback": {
                **p2_loo,
                "threshold_neg_delta_2": -delta_2,
                "dev_loo_ci_upper_lt_neg_delta_2": bool(p2_loo["ci_9875_bonferroni"][1] < -delta_2),
            },
            "P3_L3_minus_L2_unfallback": {
                "interval_test_vs_L2": {
                    **p3_loo,
                    "threshold_neg_delta_3": -delta_3,
                    "dev_loo_ci_upper_lt_neg_delta_3": bool(p3_loo["ci_9875_bonferroni"][1] < -delta_3),
                },
                "descriptive_comparison_vs_B1": {
                    "mean_MAE_L3": float(np.mean(oof_cfg_mae_unfb["L3"])),
                    "mean_MAE_B1": float(np.mean(oof_cfg_mae_unfb["B1"])),
                    "L3_descriptively_lower_mean_MAE_than_B1": bool(
                        np.mean(oof_cfg_mae_unfb["L3"]) < np.mean(oof_cfg_mae_unfb["B1"])
                    ),
                    "paired_L3_minus_B1": l3_vs_b1_loo,
                },
                "challenger_comparison_vs_B3_same_dim_no_image": l3_vs_b3_loo,
            },
            "P4_SignHit_L2_minus_L0_unfallback": {
                **p4_loo,
                "dev_loo_ci_lower_gt_0": bool(p4_loo["ci_9875_bonferroni"][0] > 0.0),
            },
            "challenger_L2_minus_B2": l2_vs_b2_loo,
            "with_q99_fallback_sensitivity": {
                "P1_L2_minus_L1": p1_with_fb,
                "P2_L2_minus_L0": p2_with_fb,
                "P3_L3_minus_L2": p3_with_fb,
                "P4_SignHit_L2_minus_L0": p4_with_fb,
            },
        },
    }


def compute_dev_family_m_diagnostics(
    agg_by_cfg_cond: dict[tuple[int, str], dict[str, Any]],
    samples_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Family M (M1, M2, M3, M4) + exploratory 2x2 interaction & radial asymmetry on Dev Stream 22201.
    Includes drop-seed-42 sensitivity as specified in `prediction_protocol_v1_2.json`.
    """
    def _eval_m_items(i_key: str) -> dict[str, np.ndarray]:
        m1 = np.empty(18, dtype=np.float64)
        m2 = np.empty(18, dtype=np.float64)
        m3 = np.empty(18, dtype=np.float64)
        m4 = np.empty(18, dtype=np.float64)
        inter_2x2 = np.empty(18, dtype=np.float64)
        rad_asym = np.empty(18, dtype=np.float64)

        for j in range(18):
            pd = int(samples_meta[j]["primary_d"])
            rad_11_id = ("INT-05a", "INT-05c", "INT-05e")[pd]
            ang_11_id = ("INT-02a", "INT-02c", "INT-02e")[pd]

            # 2x2 cells for radial (+2%) and chord-matched angle (+2% chord) on primary_d
            i00_r = float(agg_by_cfg_cond[(j, "INT-15a")][i_key])
            i10_r = float(agg_by_cfg_cond[(j, "INT-16a")][i_key])
            i01_r = float(agg_by_cfg_cond[(j, "INT-17a")][i_key])
            i11_r = float(agg_by_cfg_cond[(j, rad_11_id)][i_key])

            i00_a = float(agg_by_cfg_cond[(j, "INT-15b")][i_key])
            i10_a = float(agg_by_cfg_cond[(j, "INT-16b")][i_key])
            i01_a = float(agg_by_cfg_cond[(j, "INT-17b")][i_key])
            i11_a = float(agg_by_cfg_cond[(j, ang_11_id)][i_key])

            m1_r = 0.5 * ((i01_r - i00_r) + (i11_r - i10_r))
            m1_a = 0.5 * ((i01_a - i00_a) + (i11_a - i10_a))
            m1[j] = 0.5 * (m1_r + m1_a)

            m2_r = 0.5 * ((i10_r - i00_r) + (i11_r - i01_r))
            m2_a = 0.5 * ((i10_a - i00_a) + (i11_a - i01_a))
            m2[j] = 0.5 * (m2_r + m2_a)

            inter_r = i11_r - i10_r - i01_r + i00_r
            inter_a = i11_a - i10_a - i01_a + i00_a
            inter_2x2[j] = 0.5 * (inter_r + inter_a)

            # M3: 3-axis non-additivity over {radial, angle} x {+, -} (4 pairs)
            nr_pos = float(agg_by_cfg_cond[(j, "INT-09a")][i_key]) - (
                float(agg_by_cfg_cond[(j, "INT-05a")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-05c")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-05e")][i_key])
            )
            nr_neg = float(agg_by_cfg_cond[(j, "INT-09b")][i_key]) - (
                float(agg_by_cfg_cond[(j, "INT-05b")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-05d")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-05f")][i_key])
            )
            na_pos = float(agg_by_cfg_cond[(j, "INT-10a")][i_key]) - (
                float(agg_by_cfg_cond[(j, "INT-02a")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-02c")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-02e")][i_key])
            )
            na_neg = float(agg_by_cfg_cond[(j, "INT-10b")][i_key]) - (
                float(agg_by_cfg_cond[(j, "INT-02b")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-02d")][i_key])
                + float(agg_by_cfg_cond[(j, "INT-02f")][i_key])
            )
            m3[j] = 0.25 * (nr_pos + nr_neg + na_pos + na_neg)

            # M4: Equal-chord radial minus tangential across d in {0,1,2} x {+,-} (6 pairs)
            pairs_6 = [
                ("INT-05a", "INT-02a"),
                ("INT-05b", "INT-02b"),
                ("INT-05c", "INT-02c"),
                ("INT-05d", "INT-02d"),
                ("INT-05e", "INT-02e"),
                ("INT-05f", "INT-02f"),
            ]
            m4[j] = float(
                np.mean([float(agg_by_cfg_cond[(j, r_id)][i_key]) - float(agg_by_cfg_cond[(j, a_id)][i_key]) for r_id, a_id in pairs_6])
            )

            # Exploratory radial positive minus negative asymmetry across 3 axes
            rad_asym[j] = float(
                np.mean(
                    [
                        float(agg_by_cfg_cond[(j, "INT-05a")][i_key]) - float(agg_by_cfg_cond[(j, "INT-05b")][i_key]),
                        float(agg_by_cfg_cond[(j, "INT-05c")][i_key]) - float(agg_by_cfg_cond[(j, "INT-05d")][i_key]),
                        float(agg_by_cfg_cond[(j, "INT-05e")][i_key]) - float(agg_by_cfg_cond[(j, "INT-05f")][i_key]),
                    ]
                )
            )

        return {
            "M1_weight_effect": m1,
            "M2_phase_effect": m2,
            "M3_3axis_non_additivity": m3,
            "M4_radial_minus_tangential": m4,
            "exploratory_2x2_interaction": inter_2x2,
            "exploratory_radial_pos_minus_neg_asymmetry": rad_asym,
        }

    full_3seed = _eval_m_items("I_hf15")
    no_s42 = _eval_m_items("I_hf15_drop_s42")
    hf22_3seed = _eval_m_items("I_hf22")

    return {
        "warning": "DEV_STREAM_22201_DIAGNOSTIC_ONLY — Confirmatory Family M claims reserved strictly for Stage III blind stream 22202.",
        "primary_HF15_3seed": {
            k: {**paired_bootstrap_ci(v), "per_config_values": v.tolist()}
            for k, v in full_3seed.items()
        },
        "drop_seed_42_sensitivity_HF15": {
            k: paired_bootstrap_ci(v) for k, v in no_s42.items()
        },
        "secondary_descriptive_HF22_3seed": {
            k: paired_bootstrap_ci(v) for k, v in hf22_3seed.items()
        },
    }
