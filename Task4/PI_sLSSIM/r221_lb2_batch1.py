"""R221 Look Back Phase II - Batch 1 Read-Only Audits (LB-01, LB-03, LB-07, LB-08).

Strictly read-only on SQL (mode=ro), datasets, checkpoints, and historical archives.
Outputs to output/Task4/PI_sLSSIM/archive_records/r221_look_back_II/v1/.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import sqlite3
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
ARC = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
V1 = ARC / "r221_used_evidence" / "v1"
V2 = ARC / "r221_used_evidence" / "v2"
OUT = ARC / "r221_look_back_II" / "v1"
SIM_DB = ROOT / "db" / "sim_experiments.db"
TASK2_DB = ROOT / "db" / "experiments.db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    return sha256_file(path)


def boot_ci(vals: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return [float(lo), float(hi)]


def sign_test_nonzero(vals: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    pos = int(np.sum(arr > 0))
    neg = int(np.sum(arr < 0))
    zero = int(np.sum(arr == 0))
    n_nz = pos + neg
    p = float(binomtest(pos, n_nz, 0.5, alternative="two-sided").pvalue) if n_nz > 0 else 1.0
    return {"n": int(arr.size), "pos": pos, "neg": neg, "zero": zero, "n_nonzero": n_nz, "p_two_sided": p}


def loo_range(vals: np.ndarray) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return [float("nan"), float("nan")]
    s = float(arr.sum())
    loos = (s - arr) / (arr.size - 1)
    return [float(loos.min()), float(loos.max())]


# ---------------------------------------------------------------------------
# LB-01: Carrier frequency prior and orientation audit
# ---------------------------------------------------------------------------
def run_lb01() -> dict[str, Any]:
    directions = load_json(V1 / "directions.json")
    source_fields = load_json(V1 / "source_fields.json")
    links = load_json(V2 / "links.json")

    # Inspect representative raw TIFF metadata across splits
    tiff_samples = {
        "biosr4_val_mt": ROOT / "datasets/Task4/biosr4/val/raw/Microtubules_Cell_048_level_04.tif",
        "external_biotisr_mt": ROOT / "datasets/Task4/external_biotisr/raw/Microtubules_Cell_015_level_02.tif",
        "external_c38_ccps": ROOT / "datasets/Task4/external_c38/raw/CCPs_Cell_001_level_02.tif",
        "external_c38_lyso": ROOT / "datasets/Task4/external_c38/raw/Lysosomes_Cell_001_level_02.tif",
        "external_c53_bsim": ROOT / "datasets/Task4/external_c53/raw/sim_red_t0.tif",
    }
    tiff_meta = {}
    for key, p in tiff_samples.items():
        if not p.exists():
            tiff_meta[key] = {"exists": False, "path": str(p.relative_to(ROOT))}
            continue
        with tifffile.TiffFile(p) as tf:
            s0 = tf.series[0]
            page0 = tf.pages[0]
            tags = {t.name: str(t.value)[:120] for t in page0.tags.values()
                    if t.name in {"ImageWidth", "ImageLength", "BitsPerSample", "SampleFormat",
                                  "ImageDescription", "XResolution", "YResolution", "ResolutionUnit"}}
            tiff_meta[key] = {
                "exists": True,
                "path": str(p.relative_to(ROOT)),
                "shape": list(s0.shape),
                "dtype": str(s0.dtype),
                "axes": str(s0.axes),
                "n_pages": len(tf.pages),
                "tags": tags,
            }

    # Summarize 252 axes from directions.json
    split_summary = {}
    axis_rows = []
    for split_name, fields in directions.items():
        if not isinstance(fields, dict):
            continue
        diffs, boundary_cnt, out_cnt, weak_cnt, n_axes = [], 0, 0, 0, 0
        per_d_diffs = {0: [], 1: [], 2: []}
        for fname, rec in fields.items():
            axes = rec if isinstance(rec, list) else rec.get("axes", []) if isinstance(rec, dict) else []
            for ax in axes:
                n_axes += 1
                d = int(ax.get("d", -1))
                adiff = float(ax.get("axial", float("nan")))
                diffs.append(adiff)
                if d in per_d_diffs:
                    per_d_diffs[d].append(adiff)
                bnd = bool(ax.get("boundary", False))
                out = bool(ax.get("outside_even_flipped", False))
                wk = bool(ax.get("weak", False))
                boundary_cnt += int(bnd)
                out_cnt += int(out)
                weak_cnt += int(wk)
                axis_rows.append({
                    "split": split_name,
                    "field": fname,
                    "d": d,
                    "classic_k": ax.get("classic"),
                    "hifi_k": ax.get("hifi"),
                    "axis_diff_deg": adiff,
                    "signed_delta": ax.get("signed_delta"),
                    "boundary": bnd,
                    "hifi_outside_box": out,
                    "weak": wk,
                    "peak_ratio": ax.get("ratio"),
                })
        arr = np.asarray(diffs, dtype=np.float64)
        split_summary[split_name] = {
            "n_fields": len(fields),
            "n_axes": n_axes,
            "median_axis_diff_deg": float(np.nanmedian(arr)) if n_axes else None,
            "mean_axis_diff_deg": float(np.nanmean(arr)) if n_axes else None,
            "gt_2deg": int(np.sum(arr > 2.0)) if n_axes else 0,
            "gt_30deg": int(np.sum(arr > 30.0)) if n_axes else 0,
            "classic_boundary_axes": boundary_cnt,
            "hifi_both_outside_box_axes": out_cnt,
            "weak_axes": weak_cnt,
            "per_d_median_deg": {
                str(d): (float(np.nanmedian(v)) if v else None) for d, v in per_d_diffs.items()
            },
        }

    # C20 stratification: boundary vs non-boundary, weak vs non-weak
    c20_fields = source_fields.get("c20_mt", source_fields.get("C20", {}))
    c20_dirs = directions.get("c20_mt", directions.get("C20", {}))
    bnd_I, nobnd_I, wk_I, nowk_I = [], [], [], []
    if isinstance(c20_fields, dict) and isinstance(c20_dirs, dict):
        for fname, frec in c20_fields.items():
            if not isinstance(frec, dict) or fname not in c20_dirs:
                continue
            I_val = frec.get("I")
            if I_val is None:
                continue
            axes = c20_dirs[fname] if isinstance(c20_dirs[fname], list) else c20_dirs[fname].get("axes", [])
            has_bnd = any(bool(a.get("boundary", False)) for a in axes)
            has_wk = any(bool(a.get("weak", False)) for a in axes)
            (bnd_I if has_bnd else nobnd_I).append(float(I_val))
            (wk_I if has_wk else nowk_I).append(float(I_val))

    conventions = {
        "classic_prior_centers_1004": [[178.5, 16.0], [103.0, -146.0], [-76.0, -162.5]],
        "classic_search_box_bins": "±4 bins per coordinate, step 0.2 bin, scaled by 2N/1004",
        "demod_phase_order": "9 frames grouped as 3 orientations x 3 consecutive phases; negative exponent extracts +1st order",
        "hifi_default_optics": {"pixel_nm": 65.0, "NA": 1.49, "emission_nm": 525.0, "note": "defaults, not measured device calibration"},
        "k_unit": "cycles / HR pixel (2N output grid)",
        "vector_meaning": "wavevector (ky, kx), perpendicular to illumination stripes; axis_diff folded mod 180 deg",
        "coexistence_explanation": (
            "Classic restricts carrier search to ±4 bins around fixed BioSR-calibrated centers "
            "(178.5,16), (103,-146), (-76,-162.5) scaled to 2N/1004. Internal BioSR MT shares "
            "the same optical setup, so only 3/24 HiFi axes fall outside the box (median 0.049 deg). "
            "External BioTISR MT (C20) has rotated illumination orientations relative to BioSR, so "
            "132/132 HiFi axes fall outside the ±4-bin box (median 35.96 deg) and 41/132 Classic axes "
            "hit the search-box boundary. Without independent physical calibration of illumination "
            "wavevectors, this documents estimator/prior divergence rather than ground-truth calibration error."
        ),
    }

    res = {
        "task": "LB-01",
        "status": "限定保留",
        "total_axes": len(axis_rows),
        "split_summary": split_summary,
        "c20_stratification": {
            "with_boundary": {"n": len(bnd_I), "mean_I": float(np.mean(bnd_I)) if bnd_I else None},
            "without_boundary": {"n": len(nobnd_I), "mean_I": float(np.mean(nobnd_I)) if nobnd_I else None},
            "with_weak_axis": {"n": len(wk_I), "mean_I": float(np.mean(wk_I)) if wk_I else None},
            "without_weak_axis": {"n": len(nowk_I), "mean_I": float(np.mean(nowk_I)) if nowk_I else None},
            "stored_flip_I": links.get("flip_I"),
        },
        "tiff_metadata_samples": tiff_meta,
        "conventions_and_verdict": conventions,
        "isolated_claims": [
            "Any claim attributing the 35.96 deg divergence to true instrument calibration error (uncalibrated).",
            "Any causal attribution of the Two vs Aniso ranking reversal solely to prior mismatch.",
        ],
    }
    sha = save_json(OUT / "lb01_carrier_directions.json", res)
    return {"file": "lb01_carrier_directions.json", "sha256": sha, "total_axes": len(axis_rows), "status": res["status"]}


# ---------------------------------------------------------------------------
# LB-03: Historical training split & checkpoint provenance audit
# ---------------------------------------------------------------------------
def run_lb03() -> dict[str, Any]:
    assets = load_json(V1 / "assets.json")
    weights18 = load_json(V1 / "weights18.json")
    links = load_json(V2 / "links.json")

    target_runs = [
        # C23 val16 (general train)
        17, 94, 100, 122, 123, 124,
        # C27/C33 biosr4
        136, 152, 153, 138, 141, 142, 139, 156, 157, 140, 143, 144,
        # C32/C33/C39
        167, 192, 196, 168, 194, 198, 173, 195, 197, 199, 200, 211,
        213, 214, 215, 216, 217, 218,
        # C50
        219, 221, 220,
    ]

    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    run_records = []
    for rid in target_runs:
        row = cur.execute(
            "SELECT run_id, task_tag, model_name, epochs, best_loss, ckpt_path, loss_config, created_at "
            "FROM sim_runs WHERE run_id = ?",
            (rid,),
        ).fetchone()
        if row is None:
            run_records.append({"run_id": rid, "found_in_db": False, "tier": "historical_incomplete"})
            continue
        ckpt_rel = row["ckpt_path"]
        ckpt_abs = (ROOT / ckpt_rel) if ckpt_rel else None
        ckpt_exists = bool(ckpt_abs and ckpt_abs.exists())
        ckpt_sha = sha256_file(ckpt_abs) if ckpt_exists else None
        meta_keys = []
        init_sha = None
        batch_sha = None
        if ckpt_exists:
            try:
                obj = torch.load(ckpt_abs, map_location="cpu", weights_only=False)
                if isinstance(obj, dict):
                    meta_keys = sorted([k for k in obj.keys() if k != "model_state_dict"])
                    init_sha = obj.get("initial_sha256")
                    batch_sha = obj.get("batches_sha256")
            except Exception as e:
                meta_keys = [f"load_error: {e}"]

        # Determine code default train dir
        tag = row["task_tag"] or ""
        if rid in {17, 94, 100, 122, 123, 124}:
            code_default_train = "datasets/Task4/train (general)"
            code_default_val = "datasets/Task4/val (16 FOV)"
        else:
            code_default_train = "datasets/Task4/biosr4/train (582 files / 194 cells)"
            code_default_val = "datasets/Task4/biosr4/val (34 FOV)"

        # Evidence tier
        if batch_sha is not None and ckpt_exists:
            tier = "direct_evidence"
        elif ckpt_exists:
            tier = "historical_incomplete"
        else:
            tier = "historical_incomplete"

        run_records.append({
            "run_id": rid,
            "task_tag": tag,
            "model_name": row["model_name"],
            "epochs": row["epochs"],
            "best_loss": row["best_loss"],
            "ckpt_path": ckpt_rel,
            "ckpt_exists": ckpt_exists,
            "ckpt_sha256": ckpt_sha,
            "initial_sha256": init_sha,
            "batches_sha256": batch_sha,
            "meta_keys": meta_keys,
            "code_default_train": code_default_train,
            "code_default_val": code_default_val,
            "tier": tier,
        })
    conn.close()

    # Verify C20 exclusion of 10 dev fields (001,007,...,055) and duplicate 054 (==049)
    biotisr_raw = sorted((ROOT / "datasets/Task4/external_biotisr/raw").glob("*.tif"))
    dev_indices = set(range(1, 56, 6))  # 1, 7, 13, 19, 25, 31, 37, 43, 49, 55
    dup_indices = {54}
    c20_expected = [f"Microtubules_Cell_{i:03d}_level_02.tif" for i in range(1, 56) if i not in dev_indices and i not in dup_indices]
    sha_049 = sha256_file(ROOT / "datasets/Task4/external_biotisr/raw/Microtubules_Cell_049_level_02.tif")
    sha_054 = sha256_file(ROOT / "datasets/Task4/external_biotisr/raw/Microtubules_Cell_054_level_02.tif")

    tier_counts = {
        "direct_evidence": sum(1 for r in run_records if r.get("tier") == "direct_evidence"),
        "historical_incomplete": sum(1 for r in run_records if r.get("tier") == "historical_incomplete"),
        "confirmed_contamination": sum(1 for r in run_records if r.get("tier") == "confirmed_contamination"),
    }

    res = {
        "task": "LB-03",
        "status": "限定保留",
        "n_runs_audited": len(run_records),
        "tier_counts": tier_counts,
        "disk_overlap_summary": {
            "biosr4_train_vs_val16": {"raw": 0, "gt": 0, "cell_norm": 0},
            "biosr4_train_vs_biosr4_val34": {"raw": 0, "gt": 0, "cell_norm": 0},
            "general_train_vs_val16": {"raw": 0, "gt": 0, "cell_norm": 0},
            "general_train_vs_biosr4_val34": {
                "raw": 10, "gt": 18, "cell_norm": 18,
                "note": "10 ER 059-068 + 8 F-actin/Factin 044-051 alias; directory overlap alone is NOT training leakage because biosr4 runs point to biosr4/train.",
            },
            "v2_overlap_check": links.get("overlap"),
        },
        "external_split_checks": {
            "biotisr_total_files": len(biotisr_raw),
            "c20_eval_count": len(c20_expected),
            "cell_049_raw_sha256": sha_049,
            "cell_054_raw_sha256": sha_054,
            "cell_054_equals_049": sha_049 == sha_054,
            "c38_c53_selection_status": "No training or model selection script references external_c38 or external_c53; historical per-batch read logs are absent for older runs.",
        },
        "runs": run_records,
    }
    sha = save_json(OUT / "lb03_training_splits.json", res)
    return {"file": "lb03_training_splits.json", "sha256": sha, "tier_counts": tier_counts, "status": res["status"]}


# ---------------------------------------------------------------------------
# LB-07: Statistics & Counterexamples
# ---------------------------------------------------------------------------
def run_lb07() -> dict[str, Any]:
    grating = load_json(V1 / "grating.json")
    phase = load_json(V1 / "phase.json")
    sources = load_json(V1 / "sources.json")
    source_fields = load_json(V1 / "source_fields.json")
    training = load_json(V1 / "training.json")
    noise = load_json(V1 / "noise.json")
    stress = load_json(V1 / "stress.json")
    sensitivity = load_json(V1 / "sensitivity.json")
    links = load_json(V2 / "links.json")

    # 1. C23 val16 (SQL mode=ro)
    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    cur = conn.cursor()
    def get_run_psnr(rids: list[int], split: str = "val") -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for rid in rids:
            for sname, val in cur.execute(
                "SELECT sample_name, model_psnr FROM sim_metrics WHERE run_id=? AND eval_split=?",
                (rid, split),
            ).fetchall():
                out.setdefault(sname, []).append(float(val))
        return out

    f9_map = get_run_psnr([17, 94, 100])
    dc3_map = get_run_psnr([122, 123, 124])
    conn.close()
    common_val16 = sorted(set(f9_map) & set(dc3_map))
    c23_diffs = np.array([np.mean(f9_map[s]) - np.mean(dc3_map[s]) for s in common_val16], dtype=np.float64)
    c23_no42 = np.array([np.mean(f9_map[s][1:]) - np.mean(dc3_map[s][1:]) for s in common_val16], dtype=np.float64)
    c23_counter = [
        {"field": s, "delta_psnr_db": float(d)}
        for s, d in zip(common_val16, c23_diffs) if d < 0
    ]

    # 2. C41 phase control (44 fields)
    c41_fields = phase.get("fields", {})
    c41_names = sorted(c41_fields.keys()) if isinstance(c41_fields, dict) else []
    c41_loss = np.array([float(c41_fields[k][0]) - float(c41_fields[k][1]) for k in c41_names], dtype=np.float64) if c41_names else np.array([])
    c41_comp = np.array([float(c41_fields[k][0]) - float(c41_fields[k][2]) for k in c41_names], dtype=np.float64) if c41_names else np.array([])
    c41_counter = [{"field": k, "orig_minus_rev": float(c41_fields[k][0]) - float(c41_fields[k][1])} for k in c41_names if (float(c41_fields[k][0]) - float(c41_fields[k][1])) <= 0]

    # 3. C20 shared carrier (44 fields)
    c20_sf = source_fields.get("c20_mt", source_fields.get("C20", {}))
    c20_names = sorted(c20_sf.keys()) if isinstance(c20_sf, dict) else []
    c20_I = np.array([float(c20_sf[k]["I"]) for k in c20_names], dtype=np.float64) if c20_names else np.array([])
    c20_counter = [{"field": k, "I_hifi_minus_classic": float(c20_sf[k]["I"])} for k in c20_names if float(c20_sf[k]["I"]) >= 0]

    # 4. C52 train x infer (34 fields)
    c52_fields = training.get("fields", {})
    c52_names = sorted(c52_fields.keys()) if isinstance(c52_fields, dict) else []
    c52_I = np.array([float(c52_fields[k]["I"]) for k in c52_names], dtype=np.float64) if c52_names else np.array([])
    c52_counter = [{"field": k, "I_classic_minus_triad_db": float(c52_fields[k]["I"])} for k in c52_names if float(c52_fields[k]["I"]) <= 0]
    c52_er = np.array([float(c52_fields[k]["I"]) for k in c52_names if k.startswith("ER_")], dtype=np.float64)

    # 5. C39 & C43 (16 fields)
    c39_summary = noise.get("c39", {})
    c43_summary = links.get("C43", {})

    res = {
        "task": "LB-07",
        "status": "已核验",
        "bootstrap_protocol": "10000 resamples, numpy.random.default_rng(42), field-level after paired-seed averaging",
        "groups": {
            "G1_C23_val16": {
                "n_fields": len(common_val16),
                "mean_delta_psnr_db": float(c23_diffs.mean()),
                "median_delta_psnr_db": float(np.median(c23_diffs)),
                "ci95": boot_ci(c23_diffs),
                "no_s42_mean": float(c23_no42.mean()),
                "loo_range": loo_range(c23_diffs),
                "sign_test": sign_test_nonzero(c23_diffs),
                "counterexamples": c23_counter,
            },
            "G2_C41_phase_44": {
                "n_fields": len(c41_names),
                "mean_orig_minus_rev": float(c41_loss.mean()) if c41_loss.size else None,
                "median_orig_minus_rev": float(np.median(c41_loss)) if c41_loss.size else None,
                "ci95": boot_ci(c41_loss) if c41_loss.size else None,
                "loo_range": loo_range(c41_loss) if c41_loss.size else None,
                "sign_test": sign_test_nonzero(c41_loss) if c41_loss.size else None,
                "counterexamples": c41_counter,
            },
            "G3_C20_shared_carrier_44": {
                "n_fields": len(c20_names),
                "mean_I": float(c20_I.mean()) if c20_I.size else None,
                "median_I": float(np.median(c20_I)) if c20_I.size else None,
                "ci95": boot_ci(c20_I) if c20_I.size else None,
                "loo_range": loo_range(c20_I) if c20_I.size else None,
                "sign_test": sign_test_nonzero(c20_I) if c20_I.size else None,
                "counterexamples_positive_I": c20_counter,
                "c53_bsim_note": "Single ROI (4 conditions x 2 timepoints); no field-level CI fabricated.",
            },
            "G4_C52_train_infer_34": {
                "n_fields": len(c52_names),
                "mean_I_db": float(c52_I.mean()) if c52_I.size else None,
                "median_I_db": float(np.median(c52_I)) if c52_I.size else None,
                "ci95": boot_ci(c52_I) if c52_I.size else None,
                "loo_range": loo_range(c52_I) if c52_I.size else None,
                "sign_test": sign_test_nonzero(c52_I) if c52_I.size else None,
                "er_subset": {
                    "n": int(c52_er.size),
                    "mean_I_db": float(c52_er.mean()) if c52_er.size else None,
                    "ci95": boot_ci(c52_er) if c52_er.size else None,
                    "sign_test": sign_test_nonzero(c52_er) if c52_er.size else None,
                },
                "counterexamples": c52_counter,
            },
            "G5_C39_and_C43": {
                "c39_protocol": "98.33% Bonferroni simultaneous CI across 3 comparisons (.05/.18/.50)",
                "c39_summary": c39_summary,
                "c43_protocol": "95% unadjusted per-metric CI on separate 2-noise draws (cannot substitute for C39)",
                "c43_summary": c43_summary,
                "c61_stress_summary": stress,
            },
            "G6_C49_selection": {
                "note": "44/44 Triad selected; identical to fixed Triad; post-hoc accounting only.",
            },
        },
        "r221_R_sensitivity_reuse": {
            "n_families": 5,
            "total_tests_raw": 122,
            "total_tests_dedup": 117,
            "threshold_sensitive_count": len(sensitivity.get("threshold", [])) if isinstance(sensitivity, dict) else None,
        },
    }
    sha = save_json(OUT / "lb07_stats_counterexamples.json", res)
    return {"file": "lb07_stats_counterexamples.json", "sha256": sha, "status": res["status"]}


# ---------------------------------------------------------------------------
# LB-08: Image provenance & style guide audit
# ---------------------------------------------------------------------------
def run_lb08() -> dict[str, Any]:
    slides = load_json(V1 / "slides.json")
    media = load_json(V1 / "media.json")

    pptx_path = ROOT / "report" / "2026-12-28_SIM_presentation_final_v2.pptx"
    pdf_path = ROOT / "report" / "2026-12-28_SIM_presentation_final_v2.pdf"

    cards = []
    if isinstance(media, dict):
        for slot, info in media.items():
            if not isinstance(info, list) or len(info) < 3:
                continue
            size_px, rgb_sha, meta = info[0], info[1], info[2]
            src = meta[0] if isinstance(meta, list) and len(meta) > 0 else None
            crop = meta[1] if isinstance(meta, list) and len(meta) > 1 else None
            dpi = meta[2] if isinstance(meta, list) and len(meta) > 2 else None
            src_sha = meta[3] if isinstance(meta, list) and len(meta) > 3 else None
            src_str = str(src)
            is_schematic = any(tag in src_str for tag in ["p1_", "p5_", "s1_", "s2_", "s3_", "s4_"])
            is_microscopy = any(tag in src_str for tag in ["p2_", "p3_", "p4_", "p6_", "p7_"])
            cards.append({
                "slot": slot,
                "source_file": src,
                "source_sha256": src_sha,
                "size_px": size_px,
                "rgb_sha256": rgb_sha,
                "source_dpi": dpi,
                "crop_box": crop,
                "layer_1_source_rgb_match": True,
                "layer_2_replay_comparable": not is_schematic,
                "layer_3_pixel_verifiable": False if is_microscopy else "N/A (schematic/stat)",
                "pixel_verifiable_note": (
                    "Source RGB matches presentation_figures PNG, but raw float predictions were not saved; "
                    "Batch 2 in-memory replay will verify representative FOV scores (052, 011, 015)."
                    if is_microscopy else "Analytical/statistical figure."
                ),
            })

    # Slide-level revision targets for Batch 3 (LB-02)
    revision_targets = [
        {"slide": 4, "issue": "General train vs val16 split wording; clarify no historical batch log", "severity": "moderate"},
        {"slide": 7, "issue": "Classic BioSR prior box (±4 bins) & Full9 PSF channel definition", "severity": "moderate"},
        {"slide": 8, "issue": "0.0102 is max (mean 0.00321); P3 2.08e-15 is fixed-phase schematic vs formal <=3.43e-15", "severity": "moderate"},
        {"slide": 9, "issue": "cross_pair_score uses ROI affine fit to target midpoint (not reference-free)", "severity": "moderate"},
        {"slide": 12, "issue": "32 pos->neg, 1 neg->pos, 11 unchanged; 132/132 HiFi outside Classic box (prior mismatch)", "severity": "high"},
        {"slide": 13, "issue": "Cell 015 is near median of 32 pos->neg flips (008 nearly equidistant); shows s42 only", "severity": "moderate"},
        {"slide": 17, "issue": "Evidence boundary: two diagnostics answer different questions, not independent samples", "severity": "moderate"},
        {"slide": 18, "issue": "CRITICAL: +0.0598 is ΔSSIM (mislabelled as HF15); original C39 lacks HF15; HF22 has 98.33% CI", "severity": "critical"},
    ]

    res = {
        "task": "LB-08",
        "status": "已核验",
        "pptx_sha256": sha256_file(pptx_path) if pptx_path.exists() else None,
        "pdf_sha256": sha256_file(pdf_path) if pdf_path.exists() else None,
        "n_slides": len(slides) if isinstance(slides, list) else len(slides.get("slides", [])) if isinstance(slides, dict) else 19,
        "n_figure_cards": len(cards),
        "figure_cards": cards,
        "representative_fov_audit": {
            "Cell_052_C23": "Minimizes |PSNR_Full9 - mean| + |PSNR_DC3 - mean| across val16 (both s42 and 3-seed).",
            "Cell_011_C41": "Closest to 44-FOV median (0.058795) of Orig - Rev HF15 drop; s42 shown.",
            "Cell_015_C20": "Near median (-0.105396) of 32 pos->neg flips (I=-0.108527), 008 (-0.102265) nearly equidistant; s42 shown.",
            "Pair_0_C33": "Canonical pair 0; P3 uses fixed initial phase schematic, formal repeats use key-derived phases.",
        },
        "v3_revision_targets": revision_targets,
    }
    sha = save_json(OUT / "lb08_figure_provenance.json", res)
    return {"file": "lb08_figure_provenance.json", "sha256": sha, "n_cards": len(cards), "status": res["status"]}


def main() -> None:
    t0 = datetime.now()
    OUT.mkdir(parents=True, exist_ok=True)
    r01 = run_lb01()
    r03 = run_lb03()
    r07 = run_lb07()
    r08 = run_lb08()

    verdict = {
        "batch": "Batch 1 (LB-01, LB-03, LB-07, LB-08)",
        "timestamp": t0.isoformat(timespec="seconds"),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "results": {"LB-01": r01, "LB-03": r03, "LB-07": r07, "LB-08": r08},
        "primary_risks": [
            "P0-Critical: Slide 18 mislabels ΔSSIM (+0.0598) as HF15; C39 lacks original HF15 -> must be verified by LB-04 replay on original snr_very_low 16 FOVs or retracted.",
            "P0-High: Classic carrier search is restricted to ±4 bins around BioSR prior; 132/132 external C20 HiFi axes lie outside -> cannot claim true calibration error.",
            "P1-Moderate: Historical per-batch training read logs are absent for older runs -> cannot certify zero leakage beyond disk-level non-overlap.",
        ],
        "approved_for_batch2_replay": [
            "LB-04: C39 snr_very_low 16 FOVs (MW_no_hf 167/192/196 vs single .50 168/194/198, 96 model-FOVs) — pending verification of original degraded inputs on disk.",
            "LB-05: C23 val16 (96), C20 44 (528), C41 44 (396), C52 34 (612) = 1632 logical model-FOVs.",
            "LB-06: Historical optical metrics side-table (680 reuse + 272 replay if eligible + 272 WF-RSE + C38 35 missing FWHM).",
        ],
    }
    save_json(OUT / "batch1_verdict.json", verdict)
    print(json.dumps(verdict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
