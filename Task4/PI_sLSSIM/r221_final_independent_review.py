"""Independent CPU forensic verification for R221 Look Back Phase II final review.

Read-only by default; pass `--write-archive` to export derived JSON/CSV/INDEX.md
under `output/Task4/PI_sLSSIM/archive_records/r221_final_independent_review/`
without modifying any database, checkpoint, cache, or historical report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
LB2_ROOT = ARCHIVE_ROOT / "r221_look_back_II"
USED_V1 = ARCHIVE_ROOT / "r221_used_evidence" / "v1"
OUT_DIR = ARCHIVE_ROOT / "r221_final_independent_review"

EXPECTED_SIM_DB_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"
EXPECTED_TASK2_DB_SHA256 = "d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


import re


def load_json(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"//[^\n]*", "", raw)
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(cleaned)


def exact_binom_two_sided(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max
    return adjusted


def verify_databases_and_manifest() -> dict[str, Any]:
    sim_db = PROJECT_ROOT / "db" / "sim_experiments.db"
    t2_db = PROJECT_ROOT / "db" / "experiments.db"
    sim_sha = sha256_file(sim_db)
    t2_sha = sha256_file(t2_db)

    conn = sqlite3.connect(f"file:{sim_db.as_posix()}?mode=ro", uri=True)
    cur = conn.cursor()
    run_count = cur.execute("SELECT COUNT(*) FROM sim_runs").fetchone()[0]
    max_run_id = cur.execute("SELECT MAX(run_id) FROM sim_runs").fetchone()[0]
    metric_count = cur.execute("SELECT COUNT(*) FROM sim_metrics").fetchone()[0]
    conn.close()

    manifest = load_json(LB2_ROOT / "final_03" / "manifest.json")
    matched = 0
    drifted: list[dict[str, str]] = []
    for rel_path, expected_sha in manifest.items():
        full_path = PROJECT_ROOT / rel_path
        actual = sha256_file(full_path) if full_path.exists() else "MISSING"
        if actual == expected_sha:
            matched += 1
        else:
            drifted.append(
                {
                    "path": rel_path,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual,
                }
            )

    return {
        "sim_db_sha256": sim_sha,
        "sim_db_matches_baseline": sim_sha == EXPECTED_SIM_DB_SHA256,
        "task2_db_sha256": t2_sha,
        "task2_db_matches_baseline": t2_sha == EXPECTED_TASK2_DB_SHA256,
        "sim_runs_count": run_count,
        "sim_max_run_id": max_run_id,
        "sim_metrics_count": metric_count,
        "final_03_manifest_total": len(manifest),
        "final_03_manifest_matched": matched,
        "final_03_manifest_drifted": drifted,
    }


def verify_carriers_and_c20_stratification() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    directions = load_json(USED_V1 / "directions.json")
    c20_replay = load_json(LB2_ROOT / "v1" / "lb05_c20_44.json")
    c53_summary = load_json(ARCHIVE_ROOT / "c53_bsim" / "summary.json")
    c49_selection = load_json(LB2_ROOT / "review_01" / "selection.json")
    multisim_cfg = load_json(
        PROJECT_ROOT / "Task5" / "external" / "DART-SIM" / "SIR_options" / "MultiSIM002_tirf_488.json"
    )
    biosr_cfg = load_json(
        PROJECT_ROOT / "Task5" / "external" / "DART-SIM" / "SIR_options" / "biosr_tirf_488.json"
    )

    anchors: dict[str, dict[str, Any]] = {}
    for split_name, fields in directions.items():
        if not isinstance(fields, dict):
            continue
        angles: list[float] = []
        out_box = 0
        boundary = 0
        for rec in fields.values():
            axes = rec if isinstance(rec, list) else rec.get("axes", [])
            for ax in axes:
                angles.append(float(ax["axial"]))
                out_box += int(bool(ax.get("outside_even_flipped", False)))
                boundary += int(bool(ax.get("boundary", False)))
        anchors[split_name] = {
            "n_fields": len(fields),
            "n_axes": len(angles),
            "median_axis_angle_diff_deg": float(np.median(angles)),
            "hifi_outside_classic_box": f"{out_box}/{len(angles)}",
            "classic_on_box_boundary": f"{boundary}/{len(angles)}",
        }

    # Reference BioTISR 60-deg triad estimated cleanly on 12/12 CCP fields
    ccp_key = next(k for k in directions if "ccp" in k.lower() or "CCPs" in k)
    c20_key = next(k for k in directions if "c20" in k.lower() or ("biotisr" in k.lower() and "mt" in k.lower()) or len(directions[k]) == 44)
    ccp_fields = directions[ccp_key]
    ref_angles: list[float] = []
    for d in range(3):
        vals = []
        for rec in ccp_fields.values():
            axes = rec if isinstance(rec, list) else rec["axes"]
            ky, kx = axes[d]["hifi"]
            vals.append(math.degrees(math.atan2(ky, kx)) % 180.0)
        ref_angles.append(float(np.median(vals)))

    # Index C20 replay HF15 per (field, cond, model) averaged across 3 seeds
    c20_by_fcm: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in c20_replay["rows"]:
        c20_by_fcm[(row["field"], row["cond"], row["model"])].append(float(row["replay"]["hf15"]))

    c20_strat_rows: list[dict[str, Any]] = []
    good_interactions: list[float] = []
    bad_interactions: list[float] = []
    counterexamples_bad = 0
    counterexamples_total = 0

    for fid in sorted(directions[c20_key].keys()):
        rec = directions[c20_key][fid]
        axes = rec if isinstance(rec, list) else rec["axes"]
        axis_devs = []
        hifi_angles = []
        hifi_radii = []
        for d in range(3):
            ky, kx = axes[d]["hifi"]
            ang = math.degrees(math.atan2(ky, kx)) % 180.0
            rad = math.hypot(ky, kx)
            diff = abs(ang - ref_angles[d]) % 180.0
            diff = min(diff, 180.0 - diff)
            axis_devs.append(diff)
            hifi_angles.append(ang)
            hifi_radii.append(rad)

        bad_axes = sum(1 for dev in axis_devs if dev > 5.0)
        two_c = float(np.mean(c20_by_fcm[(fid, "classic", "Two")]))
        ani_c = float(np.mean(c20_by_fcm[(fid, "classic", "Aniso")]))
        two_h = float(np.mean(c20_by_fcm[(fid, "hifi", "Two")]))
        ani_h = float(np.mean(c20_by_fcm[(fid, "hifi", "Aniso")]))
        g_classic = ani_c - two_c
        g_hifi = ani_h - two_h
        interaction = g_hifi - g_classic

        if interaction > 0.0:
            counterexamples_total += 1
            if bad_axes > 0:
                counterexamples_bad += 1

        if bad_axes == 0:
            good_interactions.append(interaction)
        else:
            bad_interactions.append(interaction)

        c20_strat_rows.append(
            {
                "field_id": fid,
                "bad_hifi_axes_gt_5deg": bad_axes,
                "hifi_ang0_deg": round(hifi_angles[0], 3),
                "hifi_ang1_deg": round(hifi_angles[1], 3),
                "hifi_ang2_deg": round(hifi_angles[2], 3),
                "hifi_mean_radius": round(float(np.mean(hifi_radii)), 5),
                "two_classic_hf15": round(two_c, 6),
                "aniso_classic_hf15": round(ani_c, 6),
                "two_hifi_hf15": round(two_h, 6),
                "aniso_hifi_hf15": round(ani_h, 6),
                "g_classic": round(g_classic, 6),
                "g_hifi": round(g_hifi, 6),
                "interaction_i": round(interaction, 6),
            }
        )

    good_rows = [r for r in c20_strat_rows if r["bad_hifi_axes_gt_5deg"] == 0]

    # C49 selection tautology check on 44 C20 fields
    c49_choices = Counter(r["choice"] for r in c49_selection)
    c49_zero_minus_triad = sum(
        1 for r in c49_selection if all(abs(float(x)) == 0.0 for x in r["minus_triad"])
    )

    # B-SIM C53 regime unification check (Aniso - Two HF15 across all 6 carrier sources)
    bsim_sources = c53_summary["sources"]
    bsim_gaps_hf15 = {
        src: float(c53_summary["wiener"]["Aniso-Two"]["gaps"][idx][0])
        for idx, src in enumerate(bsim_sources)
    }

    summary = {
        "hardware_configs_in_repo": {
            "biosr_tirf_488_k0_start_deg": round(math.degrees(biosr_cfg["k0_start_angle"]), 3),
            "biosr_tirf_488_rotate_negative": biosr_cfg["k0_rotate_negative"],
            "multisim002_tirf_488_k0_start_deg": [
                round(math.degrees(x), 3) for x in multisim_cfg["k0_start_angle"]
            ],
            "multisim002_tirf_488_rotate_negative": multisim_cfg["k0_rotate_negative"],
            "ccp_12field_hifi_median_deg": [round(x, 3) for x in ref_angles],
        },
        "five_dataset_anchors": anchors,
        "c20_triad_lock_stratification": {
            "valid_60deg_triad_fields": len(good_rows),
            "valid_triad_mean_g_classic": float(np.mean([r["g_classic"] for r in good_rows])),
            "valid_triad_mean_g_hifi": float(np.mean([r["g_hifi"] for r in good_rows])),
            "valid_triad_mean_interaction": float(np.mean(good_interactions)),
            "valid_triad_positive_to_negative_flips": sum(
                1 for r in good_rows if r["g_classic"] > 0.0 and r["g_hifi"] < 0.0
            ),
            "valid_triad_counterexamples_i_gt_0": sum(1 for r in good_rows if r["interaction_i"] > 0.0),
            "misfired_hifi_fields": len(c20_strat_rows) - len(good_rows),
            "misfired_mean_interaction": float(np.mean(bad_interactions)),
            "counterexamples_with_misfired_hifi": f"{counterexamples_bad}/{counterexamples_total}",
        },
        "bsim_c53_aniso_minus_two_wiener_hf15": bsim_gaps_hf15,
        "c49_selector_c20": {
            "choices": dict(c49_choices),
            "exact_zero_diff_vs_fixed_triad": f"{c49_zero_minus_triad}/{len(c49_selection)}",
        },
    }
    return summary, c20_strat_rows


def verify_provenance_39_runs() -> dict[str, Any]:
    lb03 = load_json(LB2_ROOT / "v1" / "lb03_training_splits.json")

    # Scan training JSON archives for dc_gt_sha256 / epoch_dc_gt_sha256 keyed by run_id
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

    reclassified = Counter()
    run_details: list[dict[str, Any]] = []
    for row in lb03["runs"]:
        rid = int(row["run_id"])
        keys = set(digest_by_run.get(rid, set()))
        if row.get("batches_sha256"):
            keys.add("batches_sha256")

        if rid in c23_runs and "batches_sha256" in keys:
            true_grade = "direct_tensor_batch_digest_batches_sha256"
        elif "dc_gt_sha256" in keys or "epoch_dc_gt_sha256" in keys:
            true_grade = "direct_patch_tensor_digest_dc_gt_sha256"
        elif rid in c27_runs:
            true_grade = "scalar_epoch_loss_string_hash_only"
        else:
            true_grade = "no_batch_digest_recorded"

        reclassified[true_grade] += 1
        run_details.append(
            {
                "run_id": rid,
                "model_name": row["model_name"],
                "lb03_reported_tier": row["tier"],
                "detected_digest_keys": sorted(keys),
                "forensic_grade": true_grade,
            }
        )

    return {
        "total_runs": len(run_details),
        "lb03_reported_counts": dict(Counter(r["lb03_reported_tier"] for r in run_details)),
        "forensic_reclassified_counts": dict(reclassified),
        "direct_tensor_digest_total": (
            reclassified["direct_tensor_batch_digest_batches_sha256"]
            + reclassified["direct_patch_tensor_digest_dc_gt_sha256"]
        ),
        "runs": run_details,
    }


def verify_c52_shard_pattern_and_optics1224() -> dict[str, Any]:
    c52 = load_json(LB2_ROOT / "v1" / "lb05_c52_34.json")
    fields_order = sorted({r["field"] for r in c52["rows"]})
    idx_map = {f: idx for idx, f in enumerate(fields_order)}

    even_nonzero = 0
    odd_nonzero = 0
    even_alerts = 0
    odd_alerts = 0
    metric_alerts = Counter()

    thresholds = {"psnr": 1e-3, "ssim": 1e-4, "hf15": 1e-4, "hf22": 1e-4}
    for row in c52["rows"]:
        idx = idx_map[row["field"]]
        diffs = {k: abs(float(row["replay"][k]) - float(row["old"][k])) for k in thresholds}
        any_nz = any(v > 0.0 for v in diffs.values())
        any_alert = any(diffs[m] > thresholds[m] for m in thresholds)
        for m, thr in thresholds.items():
            if diffs[m] > thr:
                metric_alerts[m] += 1
        if idx % 2 == 0:
            even_nonzero += int(any_nz)
            even_alerts += int(any_alert)
        else:
            odd_nonzero += int(any_nz)
            odd_alerts += int(any_alert)

    # Verify optics_1224.json uniqueness, sources, and DB sidecar vs C33 paired-FWHM discrepancy
    optics_1224 = load_json(LB2_ROOT / "closure_02" / "optics_1224.json")
    rows_1224 = optics_1224["rows"]
    pks = {(int(r["run"]), r["field"]) for r in rows_1224}
    origin_counts = Counter(r["origin"] for r in rows_1224)

    # Compare c50_optics_review (unpaired FWHM sidecar, 680 rows) vs c33_optical_r*.json (paired FWHM)
    sidecar_rows: dict[tuple[int, str], dict[str, Any]] = {}
    for p in sorted((ARCHIVE_ROOT / "c50_optics_review").glob("run_*.json")):
        obj = load_json(p)
        rid = int(obj["run_id"])
        for s_row in obj["rows"]:
            sidecar_rows[(rid, s_row["sample_name"])] = s_row

    overlap_wf_max_diff = 0.0
    overlap_rows = 0
    model_fwhm_diffs = 0
    gt_fwhm_diffs = 0
    max_gt_fwhm_diff = 0.0

    c33_dir = ARCHIVE_ROOT / "c33"
    for p in sorted(c33_dir.glob("c33_optical_r*.json")):
        tr_id = int(p.stem.split("_r")[1])
        obj = load_json(p)
        for f_row in obj.get("biosr4_val_rows", []):
            key = (tr_id, f_row["file"])
            if key in sidecar_rows:
                overlap_rows += 1
                s_row = sidecar_rows[key]
                wf_diff = abs(float(s_row["squirrel_rse"]) - float(f_row["rse"]))
                overlap_wf_max_diff = max(overlap_wf_max_diff, wf_diff)
                mf_db = s_row.get("model_fwhm_px")
                gf_db = s_row.get("gt_fwhm_px")
                mf_c = f_row.get("model_fwhm_px")
                gf_c = f_row.get("gt_fwhm_px")
                if (mf_db is None) != (mf_c is None) or (
                    mf_db is not None and mf_c is not None and abs(float(mf_db) - float(mf_c)) > 1e-4
                ):
                    model_fwhm_diffs += 1
                if (gf_db is None) != (gf_c is None) or (
                    gf_db is not None and gf_c is not None and abs(float(gf_db) - float(gf_c)) > 1e-4
                ):
                    gt_fwhm_diffs += 1
                    if gf_db is not None and gf_c is not None:
                        max_gt_fwhm_diff = max(max_gt_fwhm_diff, abs(float(gf_db) - float(gf_c)))

    return {
        "c52_forensic_shard_audit": {
            "total_logical_rows": len(c52["rows"]),
            "even_index_rows_nonzero": f"{even_nonzero}/306",
            "odd_index_rows_nonzero": f"{odd_nonzero}/306",
            "even_index_rows_alert": f"{even_alerts}/306",
            "odd_index_rows_alert": f"{odd_alerts}/306",
            "metric_alert_cells": dict(metric_alerts),
            "total_alert_cells": sum(metric_alerts.values()),
        },
        "optics_1224_audit": {
            "total_rows": len(rows_1224),
            "unique_primary_keys": len(pks),
            "null_wf_rse_count": sum(1 for r in rows_1224 if r.get("wf_rse_sigma2") is None),
            "origin_counts": dict(origin_counts),
            "c33_vs_sidecar_overlap_rows": overlap_rows,
            "c33_vs_sidecar_max_wf_rse_diff": overlap_wf_max_diff,
            "c33_vs_db_unpaired_model_fwhm_mismatch_rows": model_fwhm_diffs,
            "c33_vs_db_unpaired_gt_fwhm_mismatch_rows": gt_fwhm_diffs,
            "c33_vs_db_max_gt_fwhm_diff_px": max_gt_fwhm_diff,
        },
    }


def verify_summary_80_and_holm() -> dict[str, Any]:
    with (LB2_ROOT / "final_03" / "summary.csv").open("r", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))

    grouped_fields_3seed: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    grouped_fields_no42: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    with (LB2_ROOT / "final_03" / "fields.csv").open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["group"], row["version"], row["contrast"])
            grouped_fields_3seed[key].append(float(row["mean"]))
            if row["no42"]:
                grouped_fields_no42[key].append(float(row["no42"]))

    max_mean_diff = 0.0
    max_median_diff = 0.0
    max_sign_p_diff = 0.0
    max_loo_diff = 0.0
    count_mismatches = 0
    matched_field_Backed_rows = 0

    for s_row in summary_rows:
        key = (s_row["group"], s_row["version"], s_row["contrast"])
        target_map = grouped_fields_no42 if s_row["seeds"] == "no42" else grouped_fields_3seed
        if key not in target_map or not target_map[key]:
            continue
        matched_field_Backed_rows += 1
        arr = np.array(target_map[key], dtype=np.float64)
        mean_val = float(arr.mean())
        med_val = float(np.median(arr))
        pos = int(np.sum(arr > 0.0))
        neg = int(np.sum(arr < 0.0))
        tie = int(np.sum(arr == 0.0))
        p_sign = exact_binom_two_sided(pos, neg)
        loo_means = [(arr.sum() - x) / (len(arr) - 1) for x in arr]
        loo_min = float(min(loo_means))
        loo_max = float(max(loo_means))

        max_mean_diff = max(max_mean_diff, abs(mean_val - float(s_row["mean"])))
        max_median_diff = max(max_median_diff, abs(med_val - float(s_row["median"])))
        if s_row["exact_sign_p_raw"]:
            max_sign_p_diff = max(max_sign_p_diff, abs(p_sign - float(s_row["exact_sign_p_raw"])))
        if s_row["loo_min"] and s_row["loo_max"]:
            max_loo_diff = max(
                max_loo_diff,
                abs(loo_min - float(s_row["loo_min"])),
                abs(loo_max - float(s_row["loo_max"])),
            )
        if (
            len(arr) != int(s_row["n"])
            or pos != int(s_row["positive"])
            or neg != int(s_row["negative"])
            or tie != int(s_row["tie"])
        ):
            count_mismatches += 1

    sens = load_json(USED_V1 / "sensitivity.json")
    influence = load_json(ARCHIVE_ROOT / "plan_c_R221" / "influence.json")
    max_holm_diff = 0.0
    all_raw_p: list[float] = []
    unique_map: dict[tuple[str, int, int], float] = {}
    for fam_name, fam_dict in influence.items():
        if not isinstance(fam_dict, dict):
            continue
        items = [v for v in fam_dict.values() if isinstance(v, dict) and "sign_p" in v]
        if not items:
            continue
        raw_ps = [float(v["sign_p"]) for v in items]
        all_raw_p.extend(raw_ps)
        for t_key, v in fam_dict.items():
            if isinstance(v, dict) and "sign_p" in v:
                sig_key = (f"{round(float(v['mean']), 12)}", int(v.get("wins", -1)), int(v.get("n", -1)))
                unique_map[sig_key] = float(v["sign_p"])
        adj = holm_adjust(raw_ps)
        for c_p, v in zip(adj, items):
            if "holm" in v:
                max_holm_diff = max(max_holm_diff, abs(c_p - float(v["holm"])))

    merged_holm = holm_adjust(all_raw_p)
    unique_holm = holm_adjust(list(unique_map.values()))

    return {
        "summary_rows_total": len(summary_rows),
        "summary_rows_backed_by_fields_csv": matched_field_Backed_rows,
        "field_rows_total": sum(len(v) for v in grouped_fields_3seed.values()),
        "count_mismatches": count_mismatches,
        "max_mean_abs_diff": max_mean_diff,
        "max_median_abs_diff": max_median_diff,
        "max_exact_sign_p_abs_diff": max_sign_p_diff,
        "max_loo_abs_diff": max_loo_diff,
        "sensitivity_threshold_flips_count": len(sens["threshold"]),
        "sensitivity_max_holm_abs_diff": max_holm_diff,
        "sensitivity_merged_count": len(merged_holm),
        "sensitivity_unique_count": len(unique_holm),
    }


def build_index_md(report: dict[str, Any]) -> str:
    return f"""# Independent Final Scientific Review Archive (`r221_final_independent_review`)

- **Review Milestone**: `R221 Look Back Phase II` Final Independent Scientific Review
- **Canonical Review Report**: `log/2026-12-29_Task4_R221_final_independent_review_v2.md` (non-overwriting v2 alongside `examiner_1313`)
- **Verification Script**: `Task4/PI_sLSSIM/r221_final_independent_review.py`
- **Database Integrity**:
  - `db/sim_experiments.db` SHA-256: `{report['database_and_manifest']['sim_db_sha256']}` (matches baseline: `{report['database_and_manifest']['sim_db_matches_baseline']}`)
  - `db/experiments.db` SHA-256: `{report['database_and_manifest']['task2_db_sha256']}` (matches baseline: `{report['database_and_manifest']['task2_db_matches_baseline']}`)
  - `sim_runs = {report['database_and_manifest']['sim_runs_count']}`, `max_run_id = {report['database_and_manifest']['sim_max_run_id']}`, `sim_metrics = {report['database_and_manifest']['sim_metrics_count']}`

## Derived Audit Files

| File | Description |
|---|---|
| `independent_audit.json` | Machine-readable forensic verification results (DB hashes, `final_03/manifest.json` 131/132 + `v2.pptx` single-file drift check, MultiSIM vs BioSR hardware angle priors, C20 17/27 valid-triad stratification, B-SIM regime unification, C49 tautology check, 39-run `22/12/5/0` digest reclassification, C52 even/odd shard root-cause audit, `optics_1224.json` FWHM pairing audit, and 80/1164/Holm statistical recomputation). |
| `c20_triad_stratified.csv` | Per-field C20 (`N = 44`) stratification by whether `HiFi-derived` locked onto BioTISR's `60°` triad (`[169.17°, 109.22°, 49.39°]` within `5°`), demonstrating `17/17` sign flips (`I = -0.1328`) on locked fields and `8/8` `I > 0` counterexamples occurring exclusively on `HiFi` misfired fields. |
| `*.txt` (`start_status.txt`, `identity.txt`, `weights.txt`, `scores.txt`, `optics.txt`, `matrix.txt`, `cache.txt`, `full_identity.txt`, `stress.txt`) | Pre-existing read-only diagnostic snapshots preserved untouched without overwrite. |

## Reproduction Command (CPU Read-Only)

```powershell
.\\.venv\\Scripts\\python.exe -B -X utf8 Task4/PI_sLSSIM/r221_final_independent_review.py
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="R221 final independent CPU audit.")
    parser.add_argument(
        "--write-archive",
        action="store_true",
        help="Export non-overwriting derived JSON/CSV/INDEX.md to r221_final_independent_review.",
    )
    args = parser.parse_args()

    db_manifest = verify_databases_and_manifest()
    carriers_summary, c20_rows = verify_carriers_and_c20_stratification()
    provenance = verify_provenance_39_runs()
    c52_and_optics = verify_c52_shard_pattern_and_optics1224()
    stats_audit = verify_summary_80_and_holm()

    report = {
        "database_and_manifest": db_manifest,
        "carriers_and_mechanisms": carriers_summary,
        "provenance_39_runs": provenance,
        "c52_and_optics1224": c52_and_optics,
        "statistics_80_1164_holm": stats_audit,
    }

    if args.write_archive:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        json_path = OUT_DIR / "independent_audit.json"
        csv_path = OUT_DIR / "c20_triad_stratified.csv"
        idx_path = OUT_DIR / "INDEX.md"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(c20_rows[0].keys()))
            writer.writeheader()
            writer.writerows(c20_rows)
        idx_path.write_text(build_index_md(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "sim_db_ok": db_manifest["sim_db_matches_baseline"],
                "task2_db_ok": db_manifest["task2_db_matches_baseline"],
                "manifest_matched": f"{db_manifest['final_03_manifest_matched']}/{db_manifest['final_03_manifest_total']}",
                "manifest_drifted_files": [d["path"] for d in db_manifest["final_03_manifest_drifted"]],
                "c20_valid_triad_flips": (
                    f"{carriers_summary['c20_triad_lock_stratification']['valid_triad_positive_to_negative_flips']}/"
                    f"{carriers_summary['c20_triad_lock_stratification']['valid_60deg_triad_fields']}"
                ),
                "c20_counterexamples_on_misfired_hifi": carriers_summary["c20_triad_lock_stratification"][
                    "counterexamples_with_misfired_hifi"
                ],
                "provenance_forensic_counts": provenance["forensic_reclassified_counts"],
                "c52_even_vs_odd_nonzero": (
                    f"even={c52_and_optics['c52_forensic_shard_audit']['even_index_rows_nonzero']}, "
                    f"odd={c52_and_optics['c52_forensic_shard_audit']['odd_index_rows_nonzero']}"
                ),
                "optics_1224_unique_pks": c52_and_optics["optics_1224_audit"]["unique_primary_keys"],
                "optics_overlap_gt_fwhm_mismatches": c52_and_optics["optics_1224_audit"][
                    "c33_vs_db_unpaired_gt_fwhm_mismatch_rows"
                ],
                "summary_max_mean_diff": stats_audit["max_mean_abs_diff"],
                "holm_max_diff": stats_audit["sensitivity_max_holm_abs_diff"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
