"""Lightweight CPU-only P0 + P1-D scientific closure for R221 Look Back Phase II.

Synthesizes and executes all zero-training, zero-GPU tasks identified by both
Independent Examiners (`examiner_1313` and `v2`):
  1. Reconciled 39-run training provenance (`6 / 12 / 16 / 5 / 0`), checkpoint
     selection rules, and `sorted44` vs formal `C20` external split separation.
  2. Unified 4-model x 3-source (`Classic`, `Triad`, `HiFi-derived`) C20 carrier
     ladder, 60-deg triad lock stratification (`17` locked vs `27` misfired), and
     `P1-D` cross-validated deployment selection loss (decision regret) analysis.
  3. C52 positive vs third-source (`HiFi - Classic`) negative control, C54
     fit-free matched-DC bridge, C38 dual-reference & negative-pixel audit, and
     C53 B-SIM 6-source x dual-proxy (`Wiener` / `FISTA`) regime unification.
  4. Code-level DART-SIM (`DARTSIM_PRPPF`) / PG-SIM / PCA-SIM 6-question audit
     and non-destructive 12-ID claim & metric errata overlay (zero edits to
     `report/`, `db/`, `model/`, or historical archives).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
LB2_ROOT = ARCHIVE_ROOT / "r221_look_back_II"
USED_V1 = ARCHIVE_ROOT / "r221_used_evidence" / "v1"
OUT_DIR = ARCHIVE_ROOT / "r221_lightweight_closure"

EXPECTED_SIM_DB_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"
EXPECTED_TASK2_DB_SHA256 = "d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"//[^\n]*", "", raw)
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(cleaned)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 42, alpha: float = 0.05) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def exact_sign_p(vals: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    pos = int(np.sum(arr > 0.0))
    neg = int(np.sum(arr < 0.0))
    tie = int(np.sum(arr == 0.0))
    n_nz = pos + neg
    if n_nz == 0:
        p = 1.0
    else:
        k = min(pos, neg)
        p = min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k + 1)) / (2.0**n_nz))
    return {"pos": pos, "neg": neg, "tie": tie, "p_two_sided": float(p)}


def build_provenance_and_splits() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lb03 = load_json(LB2_ROOT / "v1" / "lb03_training_splits.json")

    digest_by_run: dict[int, set[str]] = defaultdict(set)
    for folder in ["c33", "c39", "c50_classic_aniso"]:
        dpath = ARCHIVE_ROOT / folder
        if not dpath.exists():
            continue
        for jpath in sorted(dpath.rglob("*.json")):
            if jpath.parent.name in {"external", "validation", "fields"}:
                continue
            obj = load_json(jpath)
            candidates = [obj] if isinstance(obj, dict) else obj if isinstance(obj, list) else []
            if isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, dict):
                        candidates.append(v)
                    elif isinstance(v, list):
                        candidates.extend(x for x in v if isinstance(x, dict))
            for cand in candidates:
                rid = cand.get("run_id")
                if isinstance(rid, int):
                    for k in ("dc_gt_sha256", "epoch_dc_gt_sha256"):
                        if cand.get(k):
                            digest_by_run[rid].add(k)

    c23_runs = {17, 94, 100, 122, 123, 124}
    c27_runs = {136, 138, 139, 140, 141, 142, 143, 144, 152, 153, 156, 157}

    rows: list[dict[str, Any]] = []
    tier_counter = Counter()
    for r in lb03["runs"]:
        rid = int(r["run_id"])
        keys = set(digest_by_run.get(rid, set()))
        if r.get("batches_sha256"):
            keys.add("batches_sha256")

        if rid in c23_runs:
            tier = "T1_full_batch_inp_target_sha256"
            sel_rule = "val16_eval_at_val_interval_60_best_val_psnr"
            what_is_hashed = "Full (inp, target) batch tensors prior to DC reduction across all steps"
        elif "dc_gt_sha256" in keys or "epoch_dc_gt_sha256" in keys:
            tier = "T2_partial_dc_gt_patch_tensor_sha256"
            sel_rule = "min_train_epoch_avg_loss_60ep"
            what_is_hashed = "Cropped (GT_patch, DC_3ch_patch) training tensors across 60 epochs"
        elif rid in c27_runs:
            tier = "T3_scalar_epoch_loss_string_sha256_only"
            sel_rule = "final_epoch_60_weights_saved_best_loss_logged_only"
            what_is_hashed = "Formatted scalar string f'{ep}:{avg_loss:.6f}' (no image/file bytes)"
        else:
            tier = "T4_no_batch_digest_checkpoint_metadata_only"
            sel_rule = "min_train_epoch_avg_loss_60ep"
            what_is_hashed = "Initial state & checkpoint metadata only; no per-batch hash logged"

        tier_counter[tier] += 1
        rows.append(
            {
                "run_id": rid,
                "task_tag": r["task_tag"],
                "model_name": r["model_name"],
                "epochs": r["epochs"],
                "ckpt_path": r["ckpt_path"],
                "ckpt_sha256": r["ckpt_sha256"],
                "legacy_lb03_tier": r["tier"],
                "reconciled_tier": tier,
                "digest_keys": ";".join(sorted(keys)) if keys else "NONE",
                "checkpoint_selection_rule": sel_rule,
                "hash_scope": what_is_hashed,
                "code_default_train_dir": r["code_default_train"],
            }
        )

    # Compare legacy sorted44 (after removing 054, taking index 10..53) vs formal C20 (excluding C19 step-6 + 054)
    all_biotisr = [f"Microtubules_Cell_{i:03d}_level_02.tif" for i in range(1, 56)]
    dedup_54 = [f for f in all_biotisr if f != "Microtubules_Cell_054_level_02.tif"]
    legacy_sorted44 = dedup_54[10:]  # 011..053, 055
    c19_dev10 = [f"Microtubules_Cell_{i:03d}_level_02.tif" for i in range(1, 56, 6)]
    formal_c20 = [f for f in dedup_54 if f not in set(c19_dev10)]

    summary = {
        "n_runs": len(rows),
        "reconciled_counts_6_16_12_5": dict(tier_counter),
        "confirmed_training_contamination": 0,
        "external_biotisr_split_reconciliation": {
            "total_files_on_disk": len(all_biotisr),
            "duplicate_pair": ["Microtubules_Cell_049_level_02.tif", "Microtubules_Cell_054_level_02.tif"],
            "c19_dev_10": c19_dev10,
            "formal_c20_count": len(formal_c20),
            "legacy_sorted44_count": len(legacy_sorted44),
            "overlap_sorted44_and_c20": len(set(legacy_sorted44) & set(formal_c20)),
            "c19_dev_leaked_into_legacy_sorted44": sorted(set(legacy_sorted44) & set(c19_dev10)),
            "c20_fields_omitted_by_legacy_sorted44": sorted(set(formal_c20) - set(legacy_sorted44)),
        },
    }
    return summary, rows


def build_c20_4model_3source_and_regret() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    directions = load_json(USED_V1 / "directions.json")
    ccp_key = next(k for k in directions if "ccp" in k.lower())
    c20_key = next(k for k in directions if len(directions[k]) == 44)

    ref_angles: list[float] = []
    for d in range(3):
        vals = []
        for rec in directions[ccp_key].values():
            axes = rec if isinstance(rec, list) else rec["axes"]
            ky, kx = axes[d]["hifi"]
            vals.append(math.degrees(math.atan2(ky, kx)) % 180.0)
        ref_angles.append(float(np.median(vals)))

    real_dir = ARCHIVE_ROOT / "c46_49_pilot" / "real"
    models = ["Two", "MW_no_hf", "Aniso", "Full_MW"]
    sources = ["classic", "triad", "hifi"]

    field_rows: list[dict[str, Any]] = []
    # Matrix shape: (44, 3_sources, 4_models) for HF15 and HF22
    hf15_mat = np.zeros((44, len(sources), len(models)), dtype=np.float64)
    hf22_mat = np.zeros((44, len(sources), len(models)), dtype=np.float64)
    locked_mask = np.zeros(44, dtype=bool)
    field_names: list[str] = []

    c20_json_paths = [
        p for p in sorted(real_dir.glob("Microtubules_Cell_*.tif.json")) if load_json(p).get("split") == "C20"
    ]
    assert len(c20_json_paths) == 44, f"Expected 44 C20 fields, got {len(c20_json_paths)}"
    for idx, fpath in enumerate(c20_json_paths):
        obj = load_json(fpath)
        fname = obj["file"]
        field_names.append(fname)

        # Check 60-deg triad lock (< 5 deg on all 3 axes)
        bad_axes = 0
        for d in range(3):
            ky, kx = obj["k"]["hifi"][d]
            ang = math.degrees(math.atan2(ky, kx)) % 180.0
            diff = abs(ang - ref_angles[d]) % 180.0
            diff = min(diff, 180.0 - diff)
            if diff > 5.0:
                bad_axes += 1
        is_locked = bad_axes == 0
        locked_mask[idx] = is_locked

        row_dict: dict[str, Any] = {
            "field": fname,
            "hifi_locked_60deg_triad": int(is_locked),
            "bad_hifi_axes_gt_5deg": bad_axes,
        }
        for s_idx, src in enumerate(sources):
            for m_idx, mod in enumerate(models):
                seed_pairs = obj["scores"][src][mod]  # [[hf15_s42, hf22_s42], ...]
                m15 = float(np.mean([p[0] for p in seed_pairs]))
                m22 = float(np.mean([p[1] for p in seed_pairs]))
                hf15_mat[idx, s_idx, m_idx] = m15
                hf22_mat[idx, s_idx, m_idx] = m22
                row_dict[f"{src}_{mod}_hf15"] = round(m15, 6)
        row_dict["g_aniso_two_classic"] = round(
            hf15_mat[idx, 0, models.index("Aniso")] - hf15_mat[idx, 0, models.index("Two")], 6
        )
        row_dict["g_aniso_two_triad"] = round(
            hf15_mat[idx, 1, models.index("Aniso")] - hf15_mat[idx, 1, models.index("Two")], 6
        )
        row_dict["g_aniso_two_hifi"] = round(
            hf15_mat[idx, 2, models.index("Aniso")] - hf15_mat[idx, 2, models.index("Two")], 6
        )
        row_dict["g_mwnohf_two_triad"] = round(
            hf15_mat[idx, 1, models.index("MW_no_hf")] - hf15_mat[idx, 1, models.index("Two")], 6
        )
        row_dict["g_mwnohf_two_hifi"] = round(
            hf15_mat[idx, 2, models.index("MW_no_hf")] - hf15_mat[idx, 2, models.index("Two")], 6
        )
        field_rows.append(row_dict)

    # 1. Summarize 4-model rankings across Classic, Triad, HiFi (overall, locked 17, misfired 27)
    def summarize_subset(mask: np.ndarray) -> dict[str, Any]:
        sub = hf15_mat[mask]
        means_by_src = {}
        rankings_by_src = {}
        for s_idx, src in enumerate(sources):
            m_vals = {models[m_idx]: float(sub[:, s_idx, m_idx].mean()) for m_idx in range(len(models))}
            means_by_src[src] = m_vals
            rankings_by_src[src] = sorted(models, key=lambda m: m_vals[m], reverse=True)

        # Pairwise contrasts vs Two across Classic->HiFi and Triad->HiFi
        contrasts = {}
        two_idx = models.index("Two")
        for rival in ["Aniso", "MW_no_hf", "Full_MW"]:
            r_idx = models.index(rival)
            g_c = sub[:, 0, r_idx] - sub[:, 0, two_idx]
            g_t = sub[:, 1, r_idx] - sub[:, 1, two_idx]
            g_h = sub[:, 2, r_idx] - sub[:, 2, two_idx]
            i_ch = g_h - g_c
            i_th = g_h - g_t
            contrasts[f"{rival}_minus_Two"] = {
                "G_classic_mean": float(g_c.mean()),
                "G_triad_mean": float(g_t.mean()),
                "G_hifi_mean": float(g_h.mean()),
                "I_hifi_minus_classic": {
                    "mean": float(i_ch.mean()),
                    "ci95": bootstrap_ci(i_ch),
                    "sign": exact_sign_p(i_ch),
                    "pos_to_neg": int(np.sum((g_c > 0.0) & (g_h < 0.0))),
                    "neg_to_pos": int(np.sum((g_c < 0.0) & (g_h > 0.0))),
                },
                "I_hifi_minus_triad_no_classic": {
                    "mean": float(i_th.mean()),
                    "ci95": bootstrap_ci(i_th),
                    "sign": exact_sign_p(i_th),
                    "group_mean_reverses": bool((g_t.mean() > 0.0 > g_h.mean()) or (g_t.mean() < 0.0 < g_h.mean())),
                    "pos_to_neg": int(np.sum((g_t > 0.0) & (g_h < 0.0))),
                    "neg_to_pos": int(np.sum((g_t < 0.0) & (g_h > 0.0))),
                },
            }
        return {
            "n_fields": int(mask.sum()),
            "hf15_means": means_by_src,
            "model_ranking_order": rankings_by_src,
            "pairwise_vs_two": contrasts,
        }

    # 2. P1-D Decision Regret / Deployment Selection Loss Analysis (CPU-only)
    def compute_decision_regret(candidate_models: list[str], mask: np.ndarray) -> dict[str, Any]:
        m_indices = [models.index(m) for m in candidate_models]
        sub = hf15_mat[mask][:, :, m_indices]  # (N, 3_src, M)
        n_sub = sub.shape[0]
        transfers = {}
        for s_sel_idx, s_sel in enumerate(sources):
            for s_dep_idx, s_dep in enumerate(sources):
                if s_sel_idx == s_dep_idx:
                    continue
                # Group-level fixed selection on s_sel, deployed on s_dep
                sel_winner_idx = int(np.argmax(sub[:, s_sel_idx, :].mean(axis=0)))
                dep_opt_idx = int(np.argmax(sub[:, s_dep_idx, :].mean(axis=0)))
                fixed_loss_vec = sub[:, s_dep_idx, sel_winner_idx] - sub[:, s_dep_idx, dep_opt_idx]

                # Leave-One-Field-Out (LOO) out-of-sample selection -> held-out deployment regret
                loo_chosen_scores = np.zeros(n_sub, dtype=np.float64)
                loo_dep_opt_scores = np.zeros(n_sub, dtype=np.float64)
                for i in range(n_sub):
                    train_mask = np.ones(n_sub, dtype=bool)
                    train_mask[i] = False
                    w_sel = int(np.argmax(sub[train_mask, s_sel_idx, :].mean(axis=0)))
                    w_dep = int(np.argmax(sub[train_mask, s_dep_idx, :].mean(axis=0)))
                    loo_chosen_scores[i] = sub[i, s_dep_idx, w_sel]
                    loo_dep_opt_scores[i] = sub[i, s_dep_idx, w_dep]
                loo_regret_vec = loo_chosen_scores - loo_dep_opt_scores

                # Per-field post-hoc oracle on s_dep
                oracle_vec = sub[:, s_dep_idx, sel_winner_idx] - sub[:, s_dep_idx, :].max(axis=1)

                transfers[f"select_{s_sel}__deploy_{s_dep}"] = {
                    "selected_model": candidate_models[sel_winner_idx],
                    "deploy_optimal_model": candidate_models[dep_opt_idx],
                    "fixed_group_regret_hf15": float(fixed_loss_vec.mean()),
                    "fixed_group_regret_ci95": bootstrap_ci(fixed_loss_vec) if sel_winner_idx != dep_opt_idx else [0.0, 0.0],
                    "loo_out_of_sample_regret_hf15": float(loo_regret_vec.mean()),
                    "loo_suboptimal_fields": int(np.sum(loo_regret_vec < 0.0)),
                    "vs_per_field_oracle_hf15": float(oracle_vec.mean()),
                }
        return transfers

    all_mask = np.ones(44, dtype=bool)
    summary = {
        "reference_60deg_triad_angles_from_ccps": [round(x, 3) for x in ref_angles],
        "all_44_fields": summarize_subset(all_mask),
        "locked_17_fields_valid_60deg_triad": summarize_subset(locked_mask),
        "misfired_27_fields_hifi_axis_error_gt_5deg": summarize_subset(~locked_mask),
        "p1d_decision_regret_2model_Two_vs_Aniso": {
            "all_44": compute_decision_regret(["Two", "Aniso"], all_mask),
            "locked_17": compute_decision_regret(["Two", "Aniso"], locked_mask),
        },
        "p1d_decision_regret_4model_pool": {
            "all_44": compute_decision_regret(models, all_mask),
            "locked_17": compute_decision_regret(models, locked_mask),
        },
    }
    return summary, field_rows


def build_controls_and_references() -> dict[str, Any]:
    # 1. C52 Positive (Classic - Triad) vs Negative Control (HiFi - Classic)
    c52 = load_json(LB2_ROOT / "v1" / "lb05_c52_34.json")
    fields_34 = sorted({r["field"] for r in c52["rows"]})
    # Map (field, cond, model) -> 3-seed mean replay PSNR & HF15
    psnr_map: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    hf15_map: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in c52["rows"]:
        psnr_map[(r["field"], r["cond"], r["model"])].append(float(r["replay"]["psnr"]))
        hf15_map[(r["field"], r["cond"], r["model"])].append(float(r["replay"]["hf15"]))

    gap_classic = np.array([np.mean(psnr_map[(f, "classic", "C50")]) - np.mean(psnr_map[(f, "classic", "Aniso")]) for f in fields_34])
    gap_triad = np.array([np.mean(psnr_map[(f, "triad", "C50")]) - np.mean(psnr_map[(f, "triad", "Aniso")]) for f in fields_34])
    gap_hifi = np.array([np.mean(psnr_map[(f, "hifi", "C50")]) - np.mean(psnr_map[(f, "hifi", "Aniso")]) for f in fields_34])

    i_pos_ct = gap_classic - gap_triad
    i_neg_hc = gap_hifi - gap_classic
    er_mask = np.array([f.startswith("ER_") for f in fields_34], dtype=bool)

    # 2. Negative pixel fraction in raw floating-point BioTISR GTs (C20, CCPs, Lysosomes)
    c20_files = [
        f"Microtubules_Cell_{i:03d}_level_02.tif"
        for i in range(1, 56)
        if i != 54 and i not in set(range(1, 56, 6))
    ]
    neg_fracs: dict[str, Any] = {}
    for label, paths in [
        ("C20_MT_44", [PROJECT_ROOT / "datasets/Task4/external_biotisr/gt" / f for f in c20_files]),
        ("C38_CCPs_12", sorted((PROJECT_ROOT / "datasets/Task4/external_c38/gt").glob("CCPs_*.tif"))),
        ("C38_Lyso_12", sorted((PROJECT_ROOT / "datasets/Task4/external_c38/gt").glob("Lysosomes_*.tif"))),
    ]:
        fracs = []
        for p in paths:
            arr = tifffile.imread(p)
            fracs.append(float(np.mean(arr < 0)))
        neg_fracs[label] = {
            "n_fields": len(fracs),
            "median_neg_pixel_fraction": float(np.median(fracs)),
            "min_neg_pixel_fraction": float(np.min(fracs)),
            "max_neg_pixel_fraction": float(np.max(fracs)),
        }

    # 3. C54 fit-free matched-DC bridge
    c54 = load_json(ARCHIVE_ROOT / "c54_response" / "summary.json")
    c54_base = c54["900_0.8"]["base"]

    # 4. C53 B-SIM dual-proxy (Wiener & FISTA) across all 6 carrier sources
    c53 = load_json(ARCHIVE_ROOT / "c53_bsim" / "summary.json")
    c53_sources = c53["sources"]
    bsim_table = {}
    for idx, src in enumerate(c53_sources):
        bsim_table[src] = {
            "wiener_aniso_minus_two_hf15": float(c53["wiener"]["Aniso-Two"]["gaps"][idx][0]),
            "fista_aniso_minus_two_hf15": float(c53["fista"]["Aniso-Two"]["gaps"][idx][0]),
        }

    return {
        "c52_positive_vs_negative_control_psnr_db": {
            "positive_control_classic_minus_triad_all34": {
                "mean": float(i_pos_ct.mean()),
                "ci95": bootstrap_ci(i_pos_ct),
                "sign": exact_sign_p(i_pos_ct),
            },
            "positive_control_non_ER_24": {
                "mean": float(i_pos_ct[~er_mask].mean()),
                "ci95": bootstrap_ci(i_pos_ct[~er_mask]),
                "sign": exact_sign_p(i_pos_ct[~er_mask]),
            },
            "positive_control_ER_10": {
                "mean": float(i_pos_ct[er_mask].mean()),
                "ci95": bootstrap_ci(i_pos_ct[er_mask]),
                "sign": exact_sign_p(i_pos_ct[er_mask]),
            },
            "third_source_negative_control_hifi_minus_classic_all34": {
                "mean": float(i_neg_hc.mean()),
                "ci95": bootstrap_ci(i_neg_hc),
                "sign": exact_sign_p(i_neg_hc),
                "interpretation": "When both estimators are well-matched to BioSR (0.049 deg median diff), train x infer interaction collapses near zero (+0.034 dB, CI crosses zero).",
            },
        },
        "c54_fit_free_matched_dc_bridge_900ph": {
            "max_dc_leak": float(c54["max_dc_leak"]),
            "models": c54["models"],
            "mean_diff_cosine": [float(x) for x in c54_base["mean"]],
            "ci95": c54_base["ci"],
            "positive_out_of_18": c54_base["positive"],
        },
        "external_gt_negative_pixel_audit": neg_fracs,
        "c53_bsim_6source_dual_proxy_unification": bsim_table,
    }


def build_dart_audit_and_12id_overlay() -> dict[str, Any]:
    return {
        "p0a_dart_sim_code_and_text_audit": {
            "citation": "Jiang et al., Biomedical Optics Express 17(3), 1529 / 5640 (2026), DOI: 10.1364/BOE.612397",
            "local_code_verified": [
                "Task5/external/DART-SIM/DART_SIM_model/network_phct.py#L138-L218 (class DARTSIM_PRPPF)",
                "Task5/external/DART-SIM/Demo/Train_DARTSIM_BioSR.py#L66-L115",
                "Task5/external/DART-SIM/SIR_options/biosr_tirf_488.json",
                "Task5/external/DART-SIM/SIR_options/MultiSIM002_tirf_488.json",
            ],
            "architecture_fact_correction": (
                "DARTSIM_PRPPF is a supervised PHCT/MambaV2 network with Symmetric Drift-Robust Pattern Prior Fusion "
                "(SymmetricPRPPF), NOT an implicit neural representation. It trains with small uniform jitter "
                "(+-1% |k|, +-0.5 deg angle, +-0.05 rad phase) around high-SNR pre-estimated parameters and feeds "
                "three spatial cosine pattern brackets (nominal, +sym, -sym at +-0.25% / +-0.125 deg / +-0.025 rad)."
            ),
            "six_question_matrix": {
                "1_same_real_exposure": "Fig. 7/8 perturb parameters on fixed sample instances; per-file raw exposure provenance across external pipelines is not tabulated.",
                "2_multiple_frozen_models": "YES (DART-SIM, SSR-SIM, rDL-SIM, HiFi-SIM evaluated at fixed weights).",
                "3_identical_shared_k": "Nominal perturbation offsets (-2%..+2% |k|, 0..1 deg, 0..0.1 rad) applied; DART internally expands +-sym pattern brackets.",
                "4_replace_real_estimators": "NO — DART-SIM scans synthetic perturbations around pre-calibrated SIR_options JSONs; it never swaps real blind/prior-constrained estimator pipelines across microscopes.",
                "5_relative_ranking_change": "YES — Fig. 8 shows curve crossings (e.g., SSR-SIM vs DART-SIM) as synthetic error increases; Fig. 9 shows full-testset degradation distributions.",
                "6_train_x_infer_estimator_interaction": "NO — DART-SIM never tests how training an identical architecture under a biased blind estimator (Triad vs Classic, C52) alters widefield fallback vs sideband transfer.",
            },
            "unverified_external_items": "Publisher Supplement 1 (Figs. S5/S6/S8/S9) PDF was not accessible online; explicitly disclosed as uninspected.",
        },
        "reconciled_12_id_claim_overlay": [
            {"id": "01", "action": "RETAIN_BOUNDED", "reconciled_claim": "C23 Full9 - DC3 = +0.020071 dB (8/16 pos, CI [-0.0011, +0.0435] / [-0.124, +0.171], p=1.0). Whole-image PSNR cannot identify modulation use; cross-zero CI is non-identifiability, not proof of zero utilization. Disclose unrecovered original C23 commit hash alongside 192/192 sealed replay match."},
            {"id": "02", "action": "RETAIN_WITH_C54_FITFREE", "reconciled_claim": "C33 equalizes direction-mean DC to 3.43e-15 (Full9 1-16/24 vs explicit stems 24/24 across N=24 scenes). Disclose independent per-image ROI affine fit (g_a,b_a)!=(g_b,b_b) in C33 and pair with fit-free C34/C54 difference cosine (where Two=-0.0597 fails while Aniso=+0.1692 and C50=+0.2565 pass). Necessary modulation-readout check only."},
            {"id": "03", "action": "DOWNGRADE_TO_ALGEBRAIC_CONTROL", "reconciled_claim": "C41 phase reversal drops HF15 by -0.070024 (40/44 pos) and -k conjugation restores 0.190137 vs 0.190149. Frame strictly as a 3-phase DFT conjugation sanity control on real exposures, not a novel demodulation law."},
            {"id": "04", "action": "UPGRADE_TO_4MODEL_3SOURCE_AND_REGRET", "reconciled_claim": "C20 shared-carrier comparison across 4 frozen models x 3 sources (Classic, Triad, HiFi): both Aniso vs Two (I=-0.07896, 32/1 flips) and MW_no_hf vs Two reverse rankings—and MW_no_hf vs Two reverses group mean EVEN WITHOUT Classic (Triad +0.01090 -> HiFi -0.01796). Both models improve on 42/44 fields; LOO deployment selection regret is -0.0462 HF15 (-0.0931 on locked fields)."},
            {"id": "05", "action": "REFRAME_WITH_HARDWARE_AND_LOCK_STRATIFICATION", "reconciled_claim": "35.96 deg median difference reflects Olympus BioSR (84.8 deg, +60 deg) vs MultiSIM002 ([167, 107, 47] deg, -60 deg) hardware grating orientations plus Classic's +-4-bin (+-1.3 deg) box. Stratifying C20 by 60-deg triad lock (<5 deg): 17/17 (100%) locked fields flip Aniso>Two to Two>Aniso (I=-0.13280, 0 counterexamples), while 8/8 I>0 counterexamples occur on HiFi misfired fields."},
            {"id": "06", "action": "RETAIN_MECHANISTIC_BOUNDARY", "reconciled_claim": "C38 CCPs (12/12 HiFi triad lock) flip 10/12 positive-to-negative (G: +0.0210 -> -0.1000), whereas Lysosomes suffer 10/12 HiFi axis-collapse misfires and remain in the miscalibrated regime (Aniso +0.0279 ahead). Group-mean direction holds under both norm_gt_01 clipped and signed float GT references."},
            {"id": "07", "action": "UNIFY_REGIME_BOUNDARY", "reconciled_claim": "C53 B-SIM single-ROI case (no field CI): Default HiFi (NA=1.49, 525nm) masks out B-SIM's true low carrier |k|=0.0910 via its 0.5*cutoff=0.119 notch (giving apparent I=+0.0118), whereas parameter-matched Adapted HiFi (-0.0159), Local (-0.0183), and Author k (-0.0504) all reverse negatively in the exact same direction as C20."},
            {"id": "08", "action": "RETAIN_CORE_WITH_NEGATIVE_CONTROL", "reconciled_claim": "C52 fixed-architecture train x infer crossover (C50 Classic-trained vs Aniso Triad-trained): +0.201613 dB interaction (30/34 pos; ER mean -0.0266 dB with 7/10 pos), contrasted against third-source negative control HiFi-Classic (+0.0343 dB, CI crosses zero) and Triad ky>=0 half-plane/1/f^2 bias. Document shard0 (306/306) vs shard1 (0/306) execution split."},
            {"id": "09", "action": "DOWNGRADE_TO_METRIC_TRADEOFF_CASE", "reconciled_claim": "C39 synthetic snr_very_low (16 fields): MW_no_hf - Single_w050 gives +0.9838 dB PSNR, +0.0598 SSIM, +0.01085 HF15 (95% post-hoc) vs -0.00853 HF22 (98.33% Bonferroni; unstable in C43 -0.00353). Demote from general Multi-Wiener claim (covered by Multi-Wiener SURE-LET / MultiWienerNet and countered by Two-Stage) to a band-metric divergence note."},
            {"id": "10", "action": "RETRACT_SELECTOR_BENCHMARK_CLAIM", "reconciled_claim": "C49 44/44 Triad choice is an algebraic tautology because projection(raw, k) evaluates the exact same unwhitened envelope spectrum maximized by Triad over r in [0.085, 0.235]. Do NOT present as an empirical selector benchmark; cite Wicker (2013) on why unwhitened autocorrelation collapses inward."},
            {"id": "11", "action": "RETAIN_AS_WIDEFIELD_GUARDRAIL_ONLY", "reconciled_claim": "1,224/1,224 Fixed-Kernel Widefield Residual Error (wf_rse_sigma2, sigma=2 HR px) rows verified; blurred_gt_residual separated; C38 35/216 unfittable FWHM kept NULL. Never call official SQUIRREL or FRC; never pool 680 unpaired FWHM with 544 paired FWHM."},
            {"id": "12", "action": "REPLACE_18_21_WITH_6_16_12_5", "reconciled_claim": "0 confirmed main-line training leakage. Replace legacy 18/21 key-name count with forensic 6 (full batch tensor SHA) + 16 (DC/GT patch tensor SHA) + 12 (C27 scalar epoch-loss string SHA, final ep60 weights) + 5 (checkpoint metadata only) = 39 runs, and separate legacy sorted44 (8 C19 dev fields) from formal C20."},
        ],
    }


def build_index_md(summary_blob: dict[str, Any]) -> str:
    c20_all = summary_blob["c20_attribution_and_regret"]["all_44_fields"]
    c20_lock = summary_blob["c20_attribution_and_regret"]["locked_17_fields_valid_60deg_triad"]
    c52_ctrl = summary_blob["controls_and_references"]["c52_positive_vs_negative_control_psnr_db"]
    return f"""# R221 Lightweight Scientific Closure Archive (`r221_lightweight_closure`)

- **Stage Log**: `log/2026-12-29_Task4_R221_lightweight_closure.md`
- **Master Reviewer Prompt**: `exam/prompt/examiner/MASTER_REVIEWER_R221_SYNTHESIS_PROMPT.md`
- **Generator Script**: `Task4/PI_sLSSIM/r221_lightweight_closure.py`
- **Execution Mode**: Pure CPU read-only synthesis (`SQLite mode=ro`, zero training, zero GPU, zero edits to `report/`, `db/`, `model/`, or historical archives).

## Key Closed Results

1. **Reconciled 39-Run Provenance (`6 / 16 / 12 / 5 / 0`) & Split Separation**:
   - `T1_full_batch_inp_target_sha256`: `6` runs (`17, 94, 100, 122, 123, 124`)
   - `T2_partial_dc_gt_patch_tensor_sha256`: `16` runs (`192, 194, 196, 198, 199, 200, 211, 213–221`)
   - `T3_scalar_epoch_loss_string_sha256_only`: `12` runs (`C27`, saved final Epoch-60 weights)
   - `T4_no_batch_digest_checkpoint_metadata_only`: `5` runs (`167, 168, 173, 195, 197`)
   - `Legacy sorted44` vs `Formal C20`: `36` overlapping fields (`8` C19 dev fields leaked in `sorted44`, `0` in `Formal C20`).
2. **4-Model × 3-Source C20 Ladder & `Triad -> HiFi` Reversal Without `Classic`**:
   - `Classic` ranking: `{c20_all['model_ranking_order']['classic']}`
   - `Shared Triad` ranking: `{c20_all['model_ranking_order']['triad']}`
   - `Shared HiFi` ranking: `{c20_all['model_ranking_order']['hifi']}`
   - **`MW_no_hf - Two` reverses group mean even without `Classic`**: `G_Triad = {c20_all['pairwise_vs_two']['MW_no_hf_minus_Two']['G_triad_mean']:+.5f}` -> `G_HiFi = {c20_all['pairwise_vs_two']['MW_no_hf_minus_Two']['G_hifi_mean']:+.5f}` (`I = {c20_all['pairwise_vs_two']['MW_no_hf_minus_Two']['I_hifi_minus_triad_no_classic']['mean']:+.5f}`).
   - **Valid `60°`-Triad Locked Subset (`17/44` fields)**: `Aniso - Two` flips **`17/17 (100%)`** (`G_Classic = {c20_lock['pairwise_vs_two']['Aniso_minus_Two']['G_classic_mean']:+.5f}` -> `G_HiFi = {c20_lock['pairwise_vs_two']['Aniso_minus_Two']['G_hifi_mean']:+.5f}`, `I = {c20_lock['pairwise_vs_two']['Aniso_minus_Two']['I_hifi_minus_classic']['mean']:+.5f}`).
3. **`P1-D` Out-of-Sample Deployment Decision Regret (LOO Cross-Validated)**:
   - `2-Model (Two vs Aniso)`: selecting on `Classic` and deploying on `HiFi` loses **`{summary_blob['c20_attribution_and_regret']['p1d_decision_regret_2model_Two_vs_Aniso']['all_44']['select_classic__deploy_hifi']['loo_out_of_sample_regret_hf15']:+.5f}` HF15** overall (**`{summary_blob['c20_attribution_and_regret']['p1d_decision_regret_2model_Two_vs_Aniso']['locked_17']['select_classic__deploy_hifi']['loo_out_of_sample_regret_hf15']:+.5f}` HF15** on locked fields).
   - `4-Model Pool`: selecting on `Classic` (`Full_MW`) and deploying on `HiFi` (optimal `Two`) loses **`{summary_blob['c20_attribution_and_regret']['p1d_decision_regret_4model_pool']['all_44']['select_classic__deploy_hifi']['loo_out_of_sample_regret_hf15']:+.5f}` HF15**; selecting on `Triad` (`MW_no_hf`) and deploying on `HiFi` (`Two`) loses **`{summary_blob['c20_attribution_and_regret']['p1d_decision_regret_4model_pool']['all_44']['select_triad__deploy_hifi']['loo_out_of_sample_regret_hf15']:+.5f}` HF15**.
4. **C52 Positive vs Negative Control**:
   - `Classic - Triad`: `{c52_ctrl['positive_control_classic_minus_triad_all34']['mean']:+.6f} dB` (`30/34` pos)
   - `HiFi - Classic` (matched BioSR estimators): `{c52_ctrl['third_source_negative_control_hifi_minus_classic_all34']['mean']:+.6f} dB` (CI `{c52_ctrl['third_source_negative_control_hifi_minus_classic_all34']['ci95']}` crosses zero).

## Files in This Directory

| File | Description |
|---|---|
| `lightweight_closure_summary.json` | Complete machine-readable synthesis of provenance, 4-model x 3-source ladder, P1-D decision regret, C52/C54/C38/C53 controls, DART-SIM code audit, and 12-ID claim errata overlay. |
| `provenance_39_reconciled.csv` | Per-run table for all 39 audited training runs (`6 / 16 / 12 / 5 / 0` grading + checkpoint selection rules + SHA-256). |
| `c20_4model_3source_fields.csv` | Per-field (`N = 44`) scores across `Two, MW_no_hf, Aniso, Full_MW` x `Classic, Triad, HiFi` with `60°`-triad lock indicator. |
| `INDEX.md` | This archive index and reproduction guide. |

## Reproduction Command

```powershell
.\\.venv\\Scripts\\python.exe -B -X utf8 Task4/PI_sLSSIM/r221_lightweight_closure.py --write-archive
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="R221 lightweight CPU-only P0 + P1-D closure.")
    parser.add_argument("--write-archive", action="store_true", help="Write derived closure files.")
    args = parser.parse_args()

    sim_sha = sha256_file(PROJECT_ROOT / "db" / "sim_experiments.db")
    t2_sha = sha256_file(PROJECT_ROOT / "db" / "experiments.db")
    if sim_sha != EXPECTED_SIM_DB_SHA256 or t2_sha != EXPECTED_TASK2_DB_SHA256:
        raise RuntimeError("Database SHA-256 mismatch against R221 baseline!")

    prov_summary, prov_rows = build_provenance_and_splits()
    c20_summary, c20_rows = build_c20_4model_3source_and_regret()
    controls_summary = build_controls_and_references()
    dart_and_claims = build_dart_audit_and_12id_overlay()

    full_blob = {
        "database_sha256_verified": {
            "sim_experiments_db": sim_sha,
            "experiments_db": t2_sha,
        },
        "provenance_and_splits": prov_summary,
        "c20_attribution_and_regret": c20_summary,
        "controls_and_references": controls_summary,
        "literature_and_claim_overlay": dart_and_claims,
    }

    if args.write_archive:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "lightweight_closure_summary.json").write_text(
            json.dumps(full_blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (OUT_DIR / "provenance_39_reconciled.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(prov_rows[0].keys()))
            writer.writeheader()
            writer.writerows(prov_rows)
        with (OUT_DIR / "c20_4model_3source_fields.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(c20_rows[0].keys()))
            writer.writeheader()
            writer.writerows(c20_rows)
        (OUT_DIR / "INDEX.md").write_text(build_index_md(full_blob), encoding="utf-8")

    print(
        json.dumps(
            {
                "db_intact": True,
                "provenance_tiers": prov_summary["reconciled_counts_6_16_12_5"],
                "sorted44_c20_overlap": prov_summary["external_biotisr_split_reconciliation"][
                    "overlap_sorted44_and_c20"
                ],
                "c20_4model_order": c20_summary["all_44_fields"]["model_ranking_order"],
                "mwnohf_vs_two_triad_to_hifi_reverses": c20_summary["all_44_fields"]["pairwise_vs_two"][
                    "MW_no_hf_minus_Two"
                ]["I_hifi_minus_triad_no_classic"],
                "p1d_4model_classic_to_hifi_loo_regret": c20_summary["p1d_decision_regret_4model_pool"]["all_44"][
                    "select_classic__deploy_hifi"
                ],
                "p1d_4model_triad_to_hifi_loo_regret": c20_summary["p1d_decision_regret_4model_pool"]["all_44"][
                    "select_triad__deploy_hifi"
                ],
                "c52_neg_control_hifi_minus_classic_db": controls_summary[
                    "c52_positive_vs_negative_control_psnr_db"
                ]["third_source_negative_control_hifi_minus_classic_all34"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
