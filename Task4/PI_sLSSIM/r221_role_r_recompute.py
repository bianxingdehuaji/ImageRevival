"""Role R (Statistical Reproduction) offline recomputation & audit script for ImageRevival R221.

Constraints:
- Strictly read-only on historical data, SQLite databases (mode=ro), checkpoints, and prior archives.
- Derived-data offline recomputation only (no training, no model selection, no network inference).
- Writes machine-readable outputs exclusively to:
    output/Task4/PI_sLSSIM/archive_records/r221_R/
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import io
import json
import platform
import sqlite3
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = ARCHIVE_ROOT / "r221_R"

SEEDS = [42, 123, 2026]
CORE_RUNS: dict[str, list[int]] = {
    "Full9": [136, 152, 153],
    "Two": [138, 141, 142],
    "Full_MW": [199, 200, 211],
    "MW_no_hf": [167, 192, 196],
    "Aniso": [173, 195, 197],
    "C50": [219, 221, 220],  # 42 / 123 / 2026 (note 221=s123, 220=s2026)
}
EARLY_RUNS: dict[str, list[int]] = {
    "L1": [17, 94, 100],
    "block": [92, 96, 102],
    "shuffle": [93, 97, 103],
    "pixel": [84, 95, 101],
    "P2": [26, 114, 119],
    "P5": [29, 112, 117],
    "P7": [31, 113, 118],
    "Hess": [20, 115, 120],
    "Sparse": [21, 116, 121],
}
PLAN_C_SPLITS = ["val", "snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"]
PLAN_C_METRICS = ["PSNR", "SSIM", "Pearson", "HF15", "HF22", "WF_RSE"]
DUPLICATE_ITEMS = {
    ("structural", "C20_Aniso_0"): ("core", "C45"),
    ("posthoc", "MW_no_hf-Two_PSNR_120"): ("pressure", "snr_low/MW_no_hf-Two_PSNR"),
    ("posthoc", "MW_no_hf-Two_PSNR_45"): ("pressure", "snr_very_low/MW_no_hf-Two_PSNR"),
    ("posthoc", "MW_no_hf-Two_HF22_120"): ("pressure", "snr_low/MW_no_hf-Two_HF22"),
    ("posthoc", "MW_no_hf-Two_HF22_45"): ("pressure", "snr_very_low/MW_no_hf-Two_HF22"),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_ro_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def paired_field_stats(y: np.ndarray, seed_slice: slice = slice(None)) -> dict[str, Any]:
    """Compute field-level paired statistics with exact two-sided sign test (zeros dropped),
    bootstrap 95% CI (default_rng(42), 10000 resamples), and LOO range.

    Args:
        y: array of shape (n_fields, n_seeds) or (n_fields,)
        seed_slice: slice along seed axis (e.g. slice(None) for 42/123/2026, slice(1, None) for 123/2026)
    """
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2:
        sub = arr[:, seed_slice]
        x = sub.mean(axis=1)
        by_seed = sub.mean(axis=0).tolist()
    elif arr.ndim == 1:
        x = arr
        by_seed = [float(arr.mean())]
    else:
        raise ValueError(f"Unsupported array shape: {arr.shape}")

    n = int(len(x))
    rng = np.random.default_rng(42)
    boot = rng.choice(x, size=(10000, n)).mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    loo = (x.sum() - x) / (n - 1)
    wins = int(np.sum(x > 0))
    negatives = int(np.sum(x < 0))
    nonzero = int(np.sum(x != 0))
    zeros = n - nonzero
    sign_p = float(binomtest(wins, nonzero).pvalue) if nonzero > 0 else 1.0

    return {
        "mean": float(x.mean()),
        "ci": [float(ci[0]), float(ci[1])],
        "loo": [float(loo.min()), float(loo.max())],
        "wins": wins,
        "negatives": negatives,
        "zeros": zeros,
        "n": n,
        "sign_p": sign_p,
        "seeds": [float(v) for v in by_seed],
    }


def apply_holm(records: list[dict[str, Any]], out_key: str) -> None:
    """In-place Holm-Bonferroni step-down adjustment on `sign_p`."""
    m = len(records)
    running_max = 0.0
    for idx, rec in enumerate(sorted(records, key=lambda r: r["sign_p"])):
        adj = min(1.0, (m - idx) * rec["sign_p"])
        running_max = max(running_max, adj)
        rec[out_key] = float(running_max)


def verify_databases(sim_db: sqlite3.Connection, exp_db: sqlite3.Connection) -> dict[str, Any]:
    sim_ic = [r[0] for r in sim_db.execute("PRAGMA integrity_check").fetchall()]
    sim_fk = sim_db.execute("PRAGMA foreign_key_check").fetchall()
    exp_ic = [r[0] for r in exp_db.execute("PRAGMA integrity_check").fetchall()]
    exp_fk = exp_db.execute("PRAGMA foreign_key_check").fetchall()

    sim_runs_n = sim_db.execute("SELECT COUNT(*), MAX(run_id) FROM sim_runs").fetchone()
    sim_metrics_n = sim_db.execute("SELECT COUNT(*) FROM sim_metrics").fetchone()[0]
    sim_corr_n = sim_db.execute("SELECT COUNT(*) FROM sim_run_corrections").fetchone()[0]
    exp_runs_n = exp_db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    exp_metrics_n = exp_db.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]

    assert sim_ic == ["ok"] and len(sim_fk) == 0
    assert exp_ic == ["ok"] and len(exp_fk) == 0

    return {
        "sim_db": {
            "path": "db/sim_experiments.db",
            "sha256": sha256_file(PROJECT_ROOT / "db" / "sim_experiments.db"),
            "integrity_check": sim_ic,
            "foreign_key_violations": len(sim_fk),
            "total_runs": int(sim_runs_n[0]),
            "max_run_id": int(sim_runs_n[1]),
            "total_metrics": int(sim_metrics_n),
            "total_corrections": int(sim_corr_n),
        },
        "experiments_db": {
            "path": "db/experiments.db",
            "sha256": sha256_file(PROJECT_ROOT / "db" / "experiments.db"),
            "integrity_check": exp_ic,
            "foreign_key_violations": len(exp_fk),
            "total_runs": int(exp_runs_n),
            "total_metrics": int(exp_metrics_n),
        },
    }


def verify_18_core_runs(sim_db: sqlite3.Connection) -> list[dict[str, Any]]:
    runs_json = read_json(ARCHIVE_ROOT / "plan_c_R221" / "runs.json")["SIM"]["runs"]
    runs_by_id = {int(r["run_id"]): r for r in runs_json}
    light_audit = read_json(ARCHIVE_ROOT / "r221_revision_light" / "audit.json")

    script_info = {
        "Full9": ("Task4/PI_sLSSIM/run_c27_biosr4.py", "epoch 1-60 (range(1, epochs+1)); Full9 crops 64x64 then 2x upsample"),
        "Two": ("Task4/PI_sLSSIM/run_c27_biosr4.py", "epoch 1-60 (range(1, epochs+1)); Two crops 128x128 from HR demod cache"),
        "Full_MW": ("Task4/PI_sLSSIM/run_c33_oe.py", "epoch 0-59 (C32Dataset, range(epochs)); 512x128^2 patches, triad multi-Wiener+HF"),
        "MW_no_hf": ("Task4/PI_sLSSIM/run_c32_suite.py / run_c33_oe.py", "epoch 0-59 (C32Dataset, range(epochs)); triad multi-Wiener with HF channel zeroed"),
        "Aniso": ("Task4/PI_sLSSIM/run_c32_suite.py", "epoch 0-59 (C32Dataset, range(epochs)); triad anisotropic diff-Wiener"),
        "C50": ("Task4/PI_sLSSIM/run_c50_classic.py", "epoch 0-59 (C32Dataset, range(epochs)); Aniso repr trained with classic k"),
    }

    manifest_rows: list[dict[str, Any]] = []
    for arm, run_ids in CORE_RUNS.items():
        script_path, epoch_note = script_info[arm]
        for run_id, expected_seed in zip(run_ids, SEEDS):
            db_row = sim_db.execute(
                """
                SELECT run_id, task_tag, model_name, epochs, lr, best_loss, ckpt_path, loss_config, created_at
                FROM sim_runs WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            assert db_row is not None, f"Missing run_id {run_id}"
            _, task_tag, model_name, epochs, lr, best_loss, ckpt_path, loss_config, created_at = db_row
            ckpt_abs = PROJECT_ROOT / ckpt_path
            assert ckpt_abs.is_file(), f"Missing checkpoint {ckpt_path}"
            ckpt_sha = sha256_file(ckpt_abs)
            ckpt_bytes = ckpt_abs.stat().st_size

            rj = runs_by_id[run_id]
            assert int(rj["config"]["seed"]) == expected_seed, f"Seed mismatch for run {run_id}"
            assert rj["sha256"] == ckpt_sha, f"SHA mismatch vs plan_c runs.json for run {run_id}"
            assert light_audit["weights"][str(run_id)][3] == ckpt_sha, f"SHA mismatch vs light audit for run {run_id}"

            manifest_rows.append(
                {
                    "arm": arm,
                    "seed": expected_seed,
                    "run_id": run_id,
                    "task_tag": task_tag,
                    "model_name": model_name,
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "best_loss": float(best_loss) if best_loss is not None else None,
                    "ckpt_path": ckpt_path,
                    "ckpt_bytes": int(ckpt_bytes),
                    "ckpt_sha256": ckpt_sha,
                    "allowed_train_split": "datasets/Task4/biosr4/train (582)",
                    "allowed_val_split": "datasets/Task4/biosr4/val (34)",
                    "train_script": script_path,
                    "epoch_and_loader_note": epoch_note,
                    "created_at": created_at,
                }
            )
    return manifest_rows


def verify_partition_isolation() -> dict[str, Any]:
    ident = read_json(ARCHIVE_ROOT / "plan_c_R221" / "identities.json")

    def split_sets(name: str) -> dict[str, set[str]]:
        entries = ident[name]
        return {
            "files": set(entries.keys()),
            "cells": {v["cell"] for v in entries.values()},
            "raw": {v["raw"] for v in entries.values()},
            "gt": {v["gt"] for v in entries.values()},
        }

    b_tr = split_sets("biosr4/train")
    b_va = split_sets("biosr4/val")
    g_tr = split_sets("train")
    g_va = split_sets("val")
    ext_bio = split_sets("external_biotisr")
    ext_c38 = split_sets("external_c38")

    # Verify disk file counts match identities.json
    disk_counts = {
        "biosr4/train": len(list((PROJECT_ROOT / "datasets/Task4/biosr4/train/raw").glob("*.tif"))),
        "biosr4/val": len(list((PROJECT_ROOT / "datasets/Task4/biosr4/val/raw").glob("*.tif"))),
        "train": len(list((PROJECT_ROOT / "datasets/Task4/train/raw").glob("*.tif"))),
        "val": len(list((PROJECT_ROOT / "datasets/Task4/val/raw").glob("*.tif"))),
    }
    assert disk_counts["biosr4/train"] == 582 == len(b_tr["files"])
    assert disk_counts["biosr4/val"] == 34 == len(b_va["files"])
    assert disk_counts["train"] == 636 == len(g_tr["files"])
    assert disk_counts["val"] == 16 == len(g_va["files"])

    # Verify C20 049/054 duplicate check
    c49 = ident["external_biotisr"]["Microtubules_Cell_049_level_02.tif"]
    c54 = ident["external_biotisr"]["Microtubules_Cell_054_level_02.tif"]
    dup_049_054 = (c49["raw"] == c54["raw"]) and (c49["gt"] == c54["gt"])

    return {
        "disk_counts": disk_counts,
        "biosr4_train": {
            "files": len(b_tr["files"]),
            "distinct_cells": len(b_tr["cells"]),
            "distinct_raw": len(b_tr["raw"]),
            "distinct_gt": len(b_tr["gt"]),
        },
        "biosr4_val": {
            "files": len(b_va["files"]),
            "distinct_cells": len(b_va["cells"]),
            "distinct_raw": len(b_va["raw"]),
            "distinct_gt": len(b_va["gt"]),
        },
        "generic_train": {
            "files": len(g_tr["files"]),
            "distinct_cells": len(g_tr["cells"]),
            "distinct_raw": len(g_tr["raw"]),
            "distinct_gt": len(g_tr["gt"]),
        },
        "generic_val": {
            "files": len(g_va["files"]),
            "distinct_cells": len(g_va["cells"]),
        },
        "overlaps": {
            "biosr4_train_vs_biosr4_val": {
                "cells": len(b_tr["cells"] & b_va["cells"]),
                "raw": len(b_tr["raw"] & b_va["raw"]),
                "gt": len(b_tr["gt"] & b_va["gt"]),
            },
            "biosr4_train_vs_external_biotisr": {
                "raw": len(b_tr["raw"] & ext_bio["raw"]),
                "gt": len(b_tr["gt"] & ext_bio["gt"]),
            },
            "biosr4_train_vs_external_c38": {
                "raw": len(b_tr["raw"] & ext_c38["raw"]),
                "gt": len(b_tr["gt"] & ext_c38["gt"]),
            },
            "generic_train_vs_generic_val": {
                "cells": len(g_tr["cells"] & g_va["cells"]),
                "raw": len(g_tr["raw"] & g_va["raw"]),
                "gt": len(g_tr["gt"] & g_va["gt"]),
            },
            "generic_train_vs_biosr4_val_WARNING": {
                "cells": len(g_tr["cells"] & b_va["cells"]),
                "raw": len(g_tr["raw"] & b_va["raw"]),
                "gt": len(g_tr["gt"] & b_va["gt"]),
                "warning": "NEVER pair generic train (636) with biosr4/val (34).",
            },
            "generic_val_subset_of_biosr4_val": g_va["files"].issubset(b_va["files"]),
        },
        "external_biotisr_049_054_identical": dup_049_054,
    }


def verify_metrics_and_calibration(sim_db: sqlite3.Connection) -> dict[str, Any]:
    # 1. C56 calibration refs
    c56_ref_rows = sim_db.execute(
        "SELECT run_id, loss_config FROM sim_runs WHERE loss_config LIKE '%C56=%' ORDER BY run_id"
    ).fetchall()
    c56_ref_ids = [int(r[0]) for r in c56_ref_rows]
    c56_ref_lists = {}
    for run_id, lc in c56_ref_rows:
        tail = lc.split("C56=")[-1].strip()
        prefix = tail.split("]")[0] + "]"
        c56_ref_lists[str(run_id)] = prefix
    assert len(c56_ref_ids) == 21
    assert all(v == "[77, 76, 75, 81, 80, 79]" for v in c56_ref_lists.values())

    # Inspect runs 75..82
    val_16_files = sorted(p.name for p in (PROJECT_ROOT / "datasets/Task4/val/raw").glob("*.tif"))
    val_16_set = set(val_16_files)
    c56_cal_summary = {}
    total_cal_entries = 0
    cal_val_overlap = 0
    for rid in range(75, 83):
        lc = sim_db.execute("SELECT loss_config FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
        cfg = json.loads(lc)
        cal_list = cfg.get("cal", [])
        pr2_keys = list(cfg.get("phase_r2", {}).keys()) if isinstance(cfg.get("phase_r2"), dict) else []
        overlap = len(set(cal_list) & val_16_set)
        if rid in (75, 76, 77, 79, 80, 81):
            total_cal_entries += len(cal_list)
            cal_val_overlap += overlap
        c56_cal_summary[str(rid)] = {
            "cal_count": len(cal_list),
            "phase_r2_count": len(pr2_keys),
            "overlap_with_val16": overlap,
            "referenced_by_21_training_runs": rid in (75, 76, 77, 79, 80, 81),
        }
    assert total_cal_entries == 279 and cal_val_overlap == 0
    assert c56_cal_summary["78"]["cal_count"] == 0 and c56_cal_summary["82"]["cal_count"] == 0

    # 2. BioSR-4 val missing denominators & heterogeneous RSE
    biosr4_total = sim_db.execute(
        "SELECT COUNT(*), COUNT(DISTINCT run_id) FROM sim_metrics WHERE eval_split='biosr4_val'"
    ).fetchone()
    biosr4_has_rse = sim_db.execute(
        "SELECT COUNT(*) FROM sim_metrics WHERE eval_split='biosr4_val' AND squirrel_rse IS NOT NULL"
    ).fetchone()[0]
    biosr4_has_fwhm = sim_db.execute(
        "SELECT COUNT(*) FROM sim_metrics WHERE eval_split='biosr4_val' AND model_fwhm_px IS NOT NULL"
    ).fetchone()[0]
    biosr4_missing_rse = int(biosr4_total[0]) - int(biosr4_has_rse)

    # Verify 680 sidecars (runs 136..149, 152..157)
    sidecar_runs = list(range(136, 150)) + list(range(152, 158))
    sidecar_rows_ok = 0
    for rid in sidecar_runs:
        sp = ARCHIVE_ROOT / "c50_optics_review" / f"run_{rid}.json"
        assert sp.is_file(), f"Missing sidecar {sp}"
        sd = read_json(sp)
        rows = sd.get("rows", sd) if isinstance(sd, dict) else sd
        assert len(rows) == 34
        for row in rows:
            for col in ("squirrel_rse", "model_fwhm_px", "gt_fwhm_px"):
                val = row[col]
                assert val is not None and np.isfinite(float(val))
        sidecar_rows_ok += len(rows)

    missing_158_165 = sim_db.execute(
        "SELECT COUNT(*) FROM sim_metrics WHERE eval_split='biosr4_val' AND run_id BETWEEN 158 AND 165 AND squirrel_rse IS NULL"
    ).fetchone()[0]
    assert biosr4_missing_rse == 952 and sidecar_rows_ok == 680 and missing_158_165 == 272

    # 3. Heterogeneous RSE: Task4_C32 (blurred-GT residual) vs Task4_C50 (WF-RSE)
    c32_rse_rows = sim_db.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT m.run_id), AVG(m.squirrel_rse)
        FROM sim_metrics m JOIN sim_runs r ON m.run_id = r.run_id
        WHERE r.task_tag = 'Task4_C32' AND m.eval_split = 'biosr4_val'
        """
    ).fetchone()
    r173_rse = sim_db.execute(
        "SELECT AVG(squirrel_rse) FROM sim_metrics WHERE run_id=173 AND eval_split='biosr4_val'"
    ).fetchone()[0]
    r219_rse = sim_db.execute(
        "SELECT AVG(squirrel_rse) FROM sim_metrics WHERE run_id=219 AND eval_split='biosr4_val'"
    ).fetchone()[0]

    # 4. C38 FWHM effective denominator
    c38_total, c38_fwhm = sim_db.execute(
        """
        SELECT COUNT(*), SUM(CASE WHEN m.model_fwhm_px IS NOT NULL THEN 1 ELSE 0 END)
        FROM sim_metrics m JOIN sim_runs r ON m.run_id = r.run_id
        WHERE r.task_tag = 'Task4_C38'
        """
    ).fetchone()
    assert int(c38_total) == 216 and int(c38_fwhm) == 181

    # 5. Duplicate checkpoint hashes among key runs
    dup_groups = {}
    for label, rids in [("Full9_s42_dup_group", [135, 136, 170]), ("Two_s42_dup_group", [138, 171, 201])]:
        hashes = {}
        for rid in rids:
            cp = sim_db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
            hashes[str(rid)] = sha256_file(PROJECT_ROOT / cp)
        assert len(set(hashes.values())) == 1
        dup_groups[label] = {"run_ids": rids, "shared_sha256": next(iter(hashes.values()))}

    return {
        "c56_calibration": {
            "referencing_run_count": len(c56_ref_ids),
            "referencing_run_ids": c56_ref_ids,
            "referenced_cal_run_ids": [77, 76, 75, 81, 80, 79],
            "total_train_cal_entries": total_cal_entries,
            "train_cal_overlap_with_val16": cal_val_overlap,
            "val_only_unreferenced_runs": [78, 82],
            "runs_75_82_detail": c56_cal_summary,
        },
        "heterogeneous_rse": {
            "c32_blurred_gt_residual_rows": int(c32_rse_rows[0]),
            "c32_run_count": int(c32_rse_rows[1]),
            "c32_mean_rse": float(c32_rse_rows[2]),
            "run_173_c32_blurred_gt_rse": float(r173_rse),
            "run_219_c50_wf_rse": float(r219_rse),
            "warning": "PROHIBITED to subtract C32 blurred-GT residual RSE from WF-RSE.",
        },
        "missing_denominators": {
            "biosr4_val_total_rows": int(biosr4_total[0]),
            "biosr4_val_distinct_runs": int(biosr4_total[1]),
            "biosr4_val_has_rse": int(biosr4_has_rse),
            "biosr4_val_has_fwhm": int(biosr4_has_fwhm),
            "biosr4_val_missing_rse": biosr4_missing_rse,
            "biosr4_val_sidecar_verified_rows": sidecar_rows_ok,
            "biosr4_val_unrecovered_158_165_rows": int(missing_158_165),
            "c38_fwhm_valid": int(c38_fwhm),
            "c38_fwhm_total": int(c38_total),
            "c38_fwhm_missing": int(c38_total) - int(c38_fwhm),
        },
        "duplicate_checkpoint_hash_groups": dup_groups,
    }


def verify_c48_vs_c47() -> dict[str, Any]:
    zip_path = PROJECT_ROOT / "report" / "C48_stats_candidate.zip"
    assert zip_path.is_file()
    c47_dir = ARCHIVE_ROOT / "c46_49_pilot" / "real"

    with zipfile.ZipFile(zip_path) as zf:
        sums_text = zf.read("SHA256SUMS").decode("utf-8-sig").splitlines()
        verified_files = {}
        for line in sums_text:
            h_expected, fname = line.strip().split()
            h_actual = hashlib.sha256(zf.read(fname)).hexdigest()
            assert h_actual == h_expected, f"C48 zip hash mismatch on {fname}"
            verified_files[fname] = h_actual

        rows = list(csv.DictReader(io.StringIO(zf.read("fields.csv").decode("utf-8-sig"))))
        assert len(rows) == 132
        assert len({(r["cell"], r["seed"]) for r in rows}) == 132
        assert len({r["cell"] for r in rows}) == 44

        c48_vals = []
        c47_vals = []
        max_cell_csv_diff = 0.0
        for idx, r in enumerate(rows):
            seed = int(r["seed"])
            slot = SEEDS.index(seed)
            assert idx % 3 == slot
            assert int(r["run_Two"]) == CORE_RUNS["Two"][slot]
            assert int(r["run_Aniso"]) == CORE_RUNS["Aniso"][slot]

            c48_i = (
                float(r["hifi_Aniso_HF15"])
                - float(r["hifi_Two_HF15"])
                - float(r["classic_Aniso_HF15"])
                + float(r["classic_Two_HF15"])
            )
            c48_vals.append(c48_i)

            f_raw = read_json(c47_dir / f"Microtubules_Cell_{r['cell']}_level_02.tif.json")
            for src in ("classic", "hifi"):
                for arm in ("Two", "Aniso"):
                    for b_idx, band in enumerate(("HF15", "HF22")):
                        diff = abs(float(r[f"{src}_{arm}_{band}"]) - float(f_raw["scores"][src][arm][slot][b_idx]))
                        max_cell_csv_diff = max(max_cell_csv_diff, diff)
            c47_i = (
                float(f_raw["scores"]["hifi"]["Aniso"][slot][0])
                - float(f_raw["scores"]["hifi"]["Two"][slot][0])
                - float(f_raw["scores"]["classic"]["Aniso"][slot][0])
                + float(f_raw["scores"]["classic"]["Two"][slot][0])
            )
            c47_vals.append(c47_i)

    c48_mean = float(np.mean(c48_vals))
    c47_mean = float(np.mean(c47_vals))
    abs_diff = abs(c48_mean - c47_mean)
    return {
        "zip_path": "report/C48_stats_candidate.zip",
        "zip_sha256": sha256_file(zip_path),
        "zip_internal_files_verified": verified_files,
        "row_count": len(rows),
        "unique_cells": 44,
        "seeds": SEEDS,
        "c48_candidate_mean_hf15_interaction": c48_mean,
        "c47_raw_frozen_mean_hf15_interaction": c47_mean,
        "abs_diff_c48_vs_c47": float(abs_diff),
        "max_single_value_csv_rounding_diff": float(max_cell_csv_diff),
        "note": "C48 candidate CSV rounds per-field scores, yielding ~1.9e-8 difference vs raw C47 frozen JSON arrays.",
    }


def load_plan_c_arrays() -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    p_dir = ARCHIVE_ROOT / "plan_c_R221"
    fields = sorted(p.name for p in (PROJECT_ROOT / "datasets/Task4/val/raw").glob("*.tif"))
    assert len(fields) == 16
    M: dict[str, dict[str, np.ndarray]] = {}
    for split in PLAN_C_SPLITS:
        rows = []
        for fname in fields:
            rec = read_json(p_dir / split / f"{fname}.json")
            assert rec["file"] == fname and rec["runs"] == CORE_RUNS
            rows.append(rec["scores"]["original"])
        M[split] = {}
        for arm in CORE_RUNS:
            arr = np.asarray([r[arm] for r in rows], dtype=np.float64)
            assert arr.shape == (16, 3, 6) and np.isfinite(arr).all()
            M[split][arm] = arr
    return fields, M


def recompute_plan_c(M: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    # Full 5-split x 6-arm means
    matrix_means: dict[str, Any] = {}
    for split in PLAN_C_SPLITS:
        matrix_means[split] = {}
        for arm in CORE_RUNS:
            v = M[split][arm]
            matrix_means[split][arm] = {
                "overall": v.mean(axis=(0, 1)).tolist(),
                "ccps": v[:8].mean(axis=(0, 1)).tolist(),
                "mt": v[8:].mean(axis=(0, 1)).tolist(),
                "by_seed": v.mean(axis=0).tolist(),
            }

    # Noise protocol focus: snr_low (120) vs snr_very_low (45)
    L, V = M["snr_low"], M["snr_very_low"]
    noise_detail: dict[str, Any] = {}

    def affine_psnr(arr: np.ndarray) -> np.ndarray:
        return -10.0 * np.log10(1.0 - np.square(arr[:, :, 2]))

    for arm in CORE_RUNS:
        x_120 = L[arm]
        x_45 = V[arm]
        vs2_120 = x_120 - L["Two"]
        vs2_45 = x_45 - V["Two"]
        d_vs2 = vs2_45 - vs2_120  # (16, 3, 6)
        own_change = x_45[:, :, 0] - x_120[:, :, 0]

        aff_gap_120 = affine_psnr(x_120) - affine_psnr(L["Two"])
        aff_gap_45 = affine_psnr(x_45) - affine_psnr(V["Two"])
        aff_d = aff_gap_45 - aff_gap_120

        arm_rec: dict[str, Any] = {}
        for stratum, sl in [("pooled", slice(None)), ("ccps", slice(0, 8)), ("mt", slice(8, 16))]:
            raw_d_psnr = paired_field_stats(d_vs2[sl, :, 0])
            raw_d_psnr_no42 = paired_field_stats(d_vs2[sl, :, 0], slice(1, None))
            aff_d_full = paired_field_stats(aff_d[sl])
            aff_d_no42 = paired_field_stats(aff_d[sl], slice(1, None))
            shrink_pct = (
                float((1.0 - abs(aff_d_full["mean"]) / abs(raw_d_psnr["mean"])) * 100.0)
                if abs(raw_d_psnr["mean"]) > 1e-12
                else 0.0
            )
            arm_rec[stratum] = {
                "absolute_120": x_120[sl].mean(axis=(0, 1)).tolist(),
                "absolute_45": x_45[sl].mean(axis=(0, 1)).tolist(),
                "vsTwo_120": vs2_120[sl].mean(axis=(0, 1)).tolist(),
                "vsTwo_45": vs2_45[sl].mean(axis=(0, 1)).tolist(),
                "own_PSNR_change_45_minus_120": paired_field_stats(own_change[sl]),
                "own_PSNR_change_no_s42": paired_field_stats(own_change[sl], slice(1, None)),
                "D_full_seeds": {
                    m: paired_field_stats(d_vs2[sl, :, i]) for i, m in enumerate(PLAN_C_METRICS)
                },
                "D_no_s42": {
                    m: paired_field_stats(d_vs2[sl, :, i], slice(1, None)) for i, m in enumerate(PLAN_C_METRICS)
                },
                "affine_gap_120_45": [float(aff_gap_120[sl].mean()), float(aff_gap_45[sl].mean())],
                "affine_D_full_seeds": aff_d_full,
                "affine_D_no_s42": aff_d_no42,
                "affine_shrinkage_pct": shrink_pct,
                "field_seed_neg_count_psnr": int(np.sum(d_vs2[sl, :, 0] < 0)),
                "field_seed_total_psnr": int(d_vs2[sl, :, 0].size),
            }
        noise_detail[arm] = arm_rec

    # Direct head-to-head noise interactions
    direct_interactions = {}
    for a, b in [("C50", "Aniso"), ("Full_MW", "MW_no_hf")]:
        diff_d = (V[a][:, :, 0] - L[a][:, :, 0]) - (V[b][:, :, 0] - L[b][:, :, 0])
        direct_interactions[f"{a}_minus_{b}_45_minus_120_PSNR"] = {
            "full_seeds": paired_field_stats(diff_d),
            "no_s42": paired_field_stats(diff_d, slice(1, None)),
        }

    return {
        "matrix_means": matrix_means,
        "noise_120_vs_45": noise_detail,
        "direct_interactions": direct_interactions,
    }


def recompute_c47_c50_c52(
    fields_16: list[str], M: dict[str, dict[str, np.ndarray]]
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    # --- C47 (76 fields across 4 cohorts) ---
    c47_dir = ARCHIVE_ROOT / "c46_49_pilot" / "real"
    cohorts: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(c47_dir.glob("*.json")):
        rec = read_json(p)
        cohorts.setdefault(rec["split"], []).append(rec)

    c47_summary: dict[str, Any] = {}
    struct_arrays: dict[str, np.ndarray] = {}
    core_arrays: dict[str, np.ndarray] = {}

    for cohort, rows in cohorts.items():
        c47_summary[cohort] = {"n_fields": len(rows), "arms": {}, "vs_two": {}}
        two_scores = {
            src: np.asarray([r["scores"][src]["Two"] for r in rows], dtype=np.float64)
            for src in ("classic", "triad", "hifi")
        }
        for arm in ("Two", "Aniso", "Full_MW", "MW_no_hf"):
            arm_scores = {
                src: np.asarray([r["scores"][src][arm] for r in rows], dtype=np.float64)
                for src in ("classic", "triad", "hifi")
            }
            c47_summary[cohort]["arms"][arm] = {
                src: arm_scores[src].mean(axis=(0, 1)).tolist() for src in ("classic", "triad", "hifi")
            }
            if arm == "Two":
                continue
            gap_c = arm_scores["classic"] - two_scores["classic"]
            gap_t = arm_scores["triad"] - two_scores["triad"]
            gap_h = arm_scores["hifi"] - two_scores["hifi"]
            inter = gap_h - gap_c  # (n, 3, 2)
            c47_summary[cohort]["vs_two"][arm] = {}
            for b_idx, band in enumerate(("HF15", "HF22")):
                struct_arrays[f"{cohort}_{arm}_{b_idx}"] = inter[:, :, b_idx]
                if cohort == "C20" and arm == "Aniso" and b_idx == 0:
                    core_arrays["C45"] = inter[:, :, 0]
                entry: dict[str, Any] = {
                    "classic": paired_field_stats(gap_c[:, :, b_idx]),
                    "triad": paired_field_stats(gap_t[:, :, b_idx]),
                    "hifi": paired_field_stats(gap_h[:, :, b_idx]),
                    "hifi_minus_classic_full_seeds": paired_field_stats(inter[:, :, b_idx]),
                    "hifi_minus_classic_no_s42": paired_field_stats(inter[:, :, b_idx], slice(1, None)),
                }
                if cohort == "C20" and arm == "Aniso":
                    strong_mask = np.asarray([not r["weak"] for r in rows], dtype=bool)
                    alt_h = np.asarray(
                        [
                            np.subtract(r["scores"]["flip"]["Aniso"], r["scores"]["flip"]["Two"])
                            if r["weak"]
                            else gap_h[u]
                            for u, r in enumerate(rows)
                        ],
                        dtype=np.float64,
                    )
                    entry["strong_only_n"] = int(strong_mask.sum())
                    entry["strong_only_full_seeds"] = paired_field_stats(inter[strong_mask, :, b_idx])
                    entry["strong_only_no_s42"] = paired_field_stats(inter[strong_mask, :, b_idx], slice(1, None))
                    entry["flip_weak_full_seeds"] = paired_field_stats((alt_h - gap_c)[:, :, b_idx])
                    entry["flip_weak_no_s42"] = paired_field_stats((alt_h - gap_c)[:, :, b_idx], slice(1, None))
                    gc_m = gap_c[:, :, b_idx].mean(axis=1)
                    gh_m = gap_h[:, :, b_idx].mean(axis=1)
                    entry["pos_to_neg_fields"] = int(np.sum((gc_m > 0) & (gh_m < 0)))
                    entry["neg_to_pos_fields"] = int(np.sum((gc_m < 0) & (gh_m > 0)))
                c47_summary[cohort]["vs_two"][arm][band] = entry

    # --- C50 external (44 C20 fields) ---
    c50_root = ARCHIVE_ROOT / "c50_classic_aniso"
    c20_rows = cohorts["C20"]
    ext_list = []
    max_aniso_replay_diff = 0.0
    for r in c20_rows:
        per_seed = []
        for slot, base in enumerate([c50_root, c50_root / "s123", c50_root / "s2026"]):
            z = read_json(base / "external" / f"{r['file']}.json")
            assert z["file"] == r["file"]
            for src in ("classic", "hifi"):
                d_val = float(np.max(np.abs(np.subtract(z[src][0], r["scores"][src]["Aniso"][slot]))))
                max_aniso_replay_diff = max(max_aniso_replay_diff, d_val)
            per_seed.append([z["classic"], z["hifi"]])
        ext_list.append(per_seed)
    E = np.asarray(ext_list, dtype=np.float64)  # (44, 3, 2_src, 2_model[Aniso,C50], 2_band)
    strong_c20 = np.asarray([not r["weak"] for r in c20_rows], dtype=bool)
    two_c20_c = np.asarray([r["scores"]["classic"]["Two"] for r in c20_rows], dtype=np.float64)
    two_c20_h = np.asarray([r["scores"]["hifi"]["Two"] for r in c20_rows], dtype=np.float64)

    c50_summary: dict[str, Any] = {
        "n_fields": len(c20_rows),
        "max_aniso_replay_diff_vs_c47": max_aniso_replay_diff,
        "absolute_means": {
            "classic_Aniso": E[:, :, 0, 0, :].mean(axis=(0, 1)).tolist(),
            "classic_C50": E[:, :, 0, 1, :].mean(axis=(0, 1)).tolist(),
            "hifi_Aniso": E[:, :, 1, 0, :].mean(axis=(0, 1)).tolist(),
            "hifi_C50": E[:, :, 1, 1, :].mean(axis=(0, 1)).tolist(),
        },
        "bands": {},
    }
    for b_idx, band in enumerate(("HF15", "HF22")):
        g = E[:, :, :, 1, b_idx] - E[:, :, :, 0, b_idx]  # (44, 3, 2_src)
        inter = g[:, :, 1] - g[:, :, 0]
        core_arrays[f"C50_{b_idx}"] = inter
        c50_summary["bands"][band] = {
            "C50_minus_Aniso_classic_full": paired_field_stats(g[:, :, 0]),
            "C50_minus_Aniso_classic_no_s42": paired_field_stats(g[:, :, 0], slice(1, None)),
            "C50_minus_Aniso_hifi_full": paired_field_stats(g[:, :, 1]),
            "C50_minus_Aniso_hifi_no_s42": paired_field_stats(g[:, :, 1], slice(1, None)),
            "interaction_hifi_minus_classic_full": paired_field_stats(inter),
            "interaction_hifi_minus_classic_no_s42": paired_field_stats(inter, slice(1, None)),
            "interaction_strong_only_full": paired_field_stats(inter[strong_c20]),
            "C50_minus_Two_classic_full": paired_field_stats(E[:, :, 0, 1, b_idx] - two_c20_c[:, :, b_idx]),
            "C50_minus_Two_hifi_full": paired_field_stats(E[:, :, 1, 1, b_idx] - two_c20_h[:, :, b_idx]),
        }

    # --- C52 internal (34 BioSR-4 fields) ---
    c52_rows = [read_json(p) for p in sorted((ARCHIVE_ROOT / "c52_cross" / "fields").glob("*.json"))]
    assert len(c52_rows) == 34
    I = {
        src: np.asarray([r["scores"][src] for r in c52_rows], dtype=np.float64)
        for src in ("classic", "triad", "hifi")
    }  # each (34, 2_model[Aniso,C50], 3_seed, 4_metric[PSNR,SSIM,HF15,HF22])

    c52_metrics = ["PSNR", "SSIM", "HF15", "HF22"]
    c52_did = (I["classic"][:, 1] - I["triad"][:, 1]) - (I["classic"][:, 0] - I["triad"][:, 0])
    c52_native = I["classic"][:, 1] - I["triad"][:, 0]
    c52_hifi_classic = (I["hifi"][:, 1] - I["classic"][:, 1]) - (I["hifi"][:, 0] - I["classic"][:, 0])

    core_arrays["C52"] = c52_did[:, :, 0]
    core_arrays["native"] = c52_native[:, :, 0]

    # Overlap check with Plan C val (16 fields)
    idx_16 = [t for t, r in enumerate(c52_rows) if r["file"] in fields_16]
    assert [c52_rows[t]["file"] for t in idx_16] == fields_16
    replay_delta_aniso = np.abs(I["triad"][idx_16, 0] - M["val"]["Aniso"][:, :, [0, 1, 3, 4]]).max(axis=(0, 1)).tolist()
    replay_delta_c50 = np.abs(I["classic"][idx_16, 1] - M["val"]["C50"][:, :, [0, 1, 3, 4]]).max(axis=(0, 1)).tolist()

    by_struct: dict[str, Any] = {}
    for st in sorted({r["file"].split("_Cell")[0] for r in c52_rows}):
        mask = np.asarray([r["file"].startswith(st) for r in c52_rows], dtype=bool)
        by_struct[st] = {
            "n_fields": int(mask.sum()),
            "classic_minus_triad_interaction_PSNR_full": paired_field_stats(c52_did[mask, :, 0]),
            "classic_minus_triad_interaction_PSNR_no_s42": paired_field_stats(c52_did[mask, :, 0], slice(1, None)),
            "native_PSNR_full": paired_field_stats(c52_native[mask, :, 0]),
        }

    c52_summary = {
        "n_fields": len(c52_rows),
        "metrics_order": c52_metrics,
        "means_by_source": {
            src: {
                "Aniso": I[src][:, 0].mean(axis=(0, 1)).tolist(),
                "C50": I[src][:, 1].mean(axis=(0, 1)).tolist(),
                "C50_minus_Aniso_PSNR_full": paired_field_stats(I[src][:, 1, :, 0] - I[src][:, 0, :, 0]),
                "C50_minus_Aniso_PSNR_no_s42": paired_field_stats(
                    I[src][:, 1, :, 0] - I[src][:, 0, :, 0], slice(1, None)
                ),
            }
            for src in ("classic", "triad", "hifi")
        },
        "classic_minus_triad_interaction": {
            m: {
                "full_seeds": paired_field_stats(c52_did[:, :, i]),
                "no_s42": paired_field_stats(c52_did[:, :, i], slice(1, None)),
            }
            for i, m in enumerate(c52_metrics)
        },
        "native_C50classic_minus_Anisotriad": {
            m: {
                "full_seeds": paired_field_stats(c52_native[:, :, i]),
                "no_s42": paired_field_stats(c52_native[:, :, i], slice(1, None)),
            }
            for i, m in enumerate(c52_metrics)
        },
        "hifi_minus_classic_interaction": {
            m: {
                "full_seeds": paired_field_stats(c52_hifi_classic[:, :, i]),
                "no_s42": paired_field_stats(c52_hifi_classic[:, :, i], slice(1, None)),
            }
            for i, m in enumerate(c52_metrics)
        },
        "by_structure": by_struct,
        "overlap_16_max_abs_delta_vs_plan_c_val": {
            "Aniso_triad": replay_delta_aniso,
            "C50_classic": replay_delta_c50,
        },
    }

    return {"C47": c47_summary, "C50": c50_summary, "C52": c52_summary}, core_arrays, struct_arrays


def build_five_families(
    sim_db: sqlite3.Connection,
    fields_16: list[str],
    M: dict[str, dict[str, np.ndarray]],
    core_arrays: dict[str, np.ndarray],
    struct_arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    # Build raw (n_fields, 3_seeds) arrays for all 122 contrasts
    raw_families: dict[str, dict[str, np.ndarray]] = {
        "core": {k: core_arrays[k] for k in ("C45", "C50_0", "C50_1", "C52", "native")},
        "structural": struct_arrays,
        "early": {},
        "pressure": {},
        "posthoc": {},
    }

    # Early (55) directly from SQLite sim_metrics (mode=ro)
    early_pairs = [(k, "L1") for k in EARLY_RUNS if k != "L1"] + [
        ("P7", "P5"),
        ("P5", "P2"),
        ("block", "shuffle"),
    ]
    for split in PLAN_C_SPLITS:
        rows = sim_db.execute(
            "SELECT run_id, sample_name, model_psnr FROM sim_metrics WHERE eval_split = ?",
            (split,),
        ).fetchall()
        lookup = {(int(r[0]), str(r[1])): float(r[2]) for r in rows}
        G = {
            arm: np.asarray([[lookup[(rid, f)] for rid in rids] for f in fields_16], dtype=np.float64)
            for arm, rids in EARLY_RUNS.items()
        }
        for a, b in early_pairs:
            raw_families["early"][f"{split}/{a}-{b}"] = G[a] - G[b]

    # Pressure (20)
    for split in PLAN_C_SPLITS:
        for a, b in [("C50", "Aniso"), ("MW_no_hf", "Two")]:
            for m_idx, m_name in [(0, "PSNR"), (4, "HF22")]:
                raw_families["pressure"][f"{split}/{a}-{b}_{m_name}"] = (M[split][a] - M[split][b])[:, :, m_idx]

    # Posthoc (18)
    L, V = M["snr_low"], M["snr_very_low"]
    for arm in ("Full_MW", "MW_no_hf", "C50"):
        a120 = L[arm] - L["Two"]
        a45 = V[arm] - V["Two"]
        d = a45 - a120
        for m_idx, m_name in [(0, "PSNR"), (4, "HF22")]:
            for tag, arr in [("120", a120), ("45", a45), ("45-120", d)]:
                raw_families["posthoc"][f"{arm}-Two_{m_name}_{tag}"] = arr[:, :, m_idx]

    expected_counts = {"core": 5, "structural": 24, "early": 55, "pressure": 20, "posthoc": 18}
    for fam, cnt in expected_counts.items():
        assert len(raw_families[fam]) == cnt, f"{fam} expected {cnt}, got {len(raw_families[fam])}"

    def eval_mode(seed_slice: slice) -> dict[str, dict[str, dict[str, Any]]]:
        res: dict[str, dict[str, dict[str, Any]]] = {}
        all_122: list[dict[str, Any]] = []
        unique_117: list[dict[str, Any]] = []
        for fam, items in raw_families.items():
            res[fam] = {}
            fam_list = []
            for key, arr in items.items():
                st = paired_field_stats(arr, seed_slice)
                st["is_duplicate_in_122"] = (fam, key) in DUPLICATE_ITEMS
                if (fam, key) in DUPLICATE_ITEMS:
                    dup_of = DUPLICATE_ITEMS[(fam, key)]
                    st["duplicate_of"] = f"{dup_of[0]}:{dup_of[1]}"
                else:
                    st["duplicate_of"] = ""
                    unique_117.append(st)
                res[fam][key] = st
                fam_list.append(st)
                all_122.append(st)
            apply_holm(fam_list, "holm_family")
        assert len(all_122) == 122 and len(unique_117) == 117
        apply_holm(all_122, "holm_all122")
        apply_holm(unique_117, "holm_unique117")
        for fam, items in res.items():
            for key, st in items.items():
                if "holm_unique117" not in st:
                    st["holm_unique117"] = None
        return res

    full_res = eval_mode(slice(None))
    no42_res = eval_mode(slice(1, None))

    # Build summary counts & threshold-sensitive list
    threshold_sensitive = []
    counts = {"full_seeds": {}, "no_s42": {}}
    for mode_name, mode_data in [("full_seeds", full_res), ("no_s42", no42_res)]:
        for fam, items in mode_data.items():
            counts[mode_name][fam] = {
                "total": len(items),
                "pass_family_005": sum(1 for v in items.values() if v["holm_family"] < 0.05),
                "pass_all122_005": sum(1 for v in items.values() if v["holm_all122"] < 0.05),
                "pass_unique117_005": sum(
                    1 for v in items.values() if v["holm_unique117"] is not None and v["holm_unique117"] < 0.05
                ),
            }
        counts[mode_name]["TOTAL_ALL122_PASS"] = sum(
            v["pass_all122_005"] for k, v in counts[mode_name].items() if k in expected_counts
        )
        counts[mode_name]["TOTAL_UNIQUE117_PASS"] = sum(
            v["pass_unique117_005"] for k, v in counts[mode_name].items() if k in expected_counts
        )

    for fam in expected_counts:
        for key in full_res[fam]:
            vf = full_res[fam][key]
            vn = no42_res[fam][key]
            flags = {
                "full_family": vf["holm_family"] < 0.05,
                "full_all122": vf["holm_all122"] < 0.05,
                "full_unique117": (vf["holm_unique117"] < 0.05) if vf["holm_unique117"] is not None else None,
                "no42_family": vn["holm_family"] < 0.05,
                "no42_all122": vn["holm_all122"] < 0.05,
                "no42_unique117": (vn["holm_unique117"] < 0.05) if vn["holm_unique117"] is not None else None,
            }
            bool_vals = [b for b in flags.values() if b is not None]
            if len(set(bool_vals)) > 1:
                threshold_sensitive.append(
                    {
                        "family": fam,
                        "contrast": key,
                        "is_duplicate": vf["is_duplicate_in_122"],
                        "full_mean": vf["mean"],
                        "no42_mean": vn["mean"],
                        "full_holm_family": vf["holm_family"],
                        "full_holm_all122": vf["holm_all122"],
                        "full_holm_unique117": vf["holm_unique117"],
                        "no42_holm_family": vn["holm_family"],
                        "no42_holm_all122": vn["holm_all122"],
                        "no42_holm_unique117": vn["holm_unique117"],
                        "flags_lt_005": flags,
                    }
                )

    return {
        "full_seeds": full_res,
        "no_s42": no42_res,
        "pass_counts_alpha_005": counts,
        "duplicates_5": [
            {"duplicate": f"{k[0]}:{k[1]}", "canonical": f"{v[0]}:{v[1]}"} for k, v in DUPLICATE_ITEMS.items()
        ],
        "threshold_sensitive_items": threshold_sensitive,
    }


def compare_against_existing_audits(
    plan_c: dict[str, Any],
    c47_c50_c52: dict[str, Any],
    families: dict[str, Any],
    c48_info: dict[str, Any],
) -> dict[str, Any]:
    exam_stat = read_json(ARCHIVE_ROOT / "exam_weekend_R221" / "statistics.json")
    light_audit = read_json(ARCHIVE_ROOT / "r221_revision_light" / "audit.json")

    devs: dict[str, float] = {}

    # 1. Compare 5 families (full seeds) vs exam_weekend_R221/statistics.json
    max_fam_dev = 0.0
    for fam, items in families["full_seeds"].items():
        for key, rec in items.items():
            ref = exam_stat["families"][fam][key]
            for field, ref_field in [
                ("mean", "mean"),
                ("ci", "ci"),
                ("loo", "loo"),
                ("wins", "wins"),
                ("n", "n"),
                ("sign_p", "sign_p"),
                ("holm_family", "holm"),
                ("holm_all122", "all122"),
            ]:
                d = float(np.max(np.abs(np.asarray(rec[field]) - np.asarray(ref[ref_field]))))
                max_fam_dev = max(max_fam_dev, d)
            if rec["holm_unique117"] is not None:
                d = abs(float(rec["holm_unique117"]) - float(ref["unique"]))
                max_fam_dev = max(max_fam_dev, d)
    devs["families_122_and_unique117_vs_exam_weekend_R221"] = max_fam_dev

    # 2. Compare Plan C 5x6 matrix means vs exam_weekend_R221/statistics.json
    max_mat_dev = 0.0
    for split in PLAN_C_SPLITS:
        for arm in CORE_RUNS:
            for k in ("overall", "ccps", "mt", "by_seed"):
                d = float(
                    np.max(
                        np.abs(
                            np.asarray(plan_c["matrix_means"][split][arm][k])
                            - np.asarray(exam_stat["matrix"][split][arm][k])
                        )
                    )
                )
                max_mat_dev = max(max_mat_dev, d)
    devs["plan_c_matrix_vs_exam_weekend_R221"] = max_mat_dev

    # 3. Compare noise 120 vs 45 (means, CIs, LOO, seeds, omit42, affine) vs light_audit["noise"]
    max_noise_dev = 0.0
    for arm in CORE_RUNS:
        for stratum in ("pooled", "ccps", "mt"):
            mine = plan_c["noise_120_vs_45"][arm][stratum]
            ref = light_audit["noise"][arm][stratum]
            for k_m, k_r in [
                ("absolute_120", ("absolute", 0)),
                ("absolute_45", ("absolute", 1)),
                ("vsTwo_120", ("vsTwo", 0)),
                ("vsTwo_45", ("vsTwo", 1)),
            ]:
                d = float(np.max(np.abs(np.asarray(mine[k_m]) - np.asarray(ref[k_r[0]][k_r[1]]))))
                max_noise_dev = max(max_noise_dev, d)
            for m_name in ("PSNR", "HF15", "HF22"):
                for stat_k in ("mean", "ci", "loo", "seeds", "negatives"):
                    ref_k = "negative" if stat_k == "negatives" else stat_k
                    d = float(
                        np.max(
                            np.abs(
                                np.asarray(mine["D_full_seeds"][m_name][stat_k])
                                - np.asarray(ref["D"][m_name][ref_k])
                            )
                        )
                    )
                    max_noise_dev = max(max_noise_dev, d)
                d_omit = abs(mine["D_no_s42"][m_name]["mean"] - ref["D"][m_name]["omit42"])
                max_noise_dev = max(max_noise_dev, d_omit)
            # Affine D
            for stat_k in ("mean", "ci", "loo", "seeds"):
                d = float(
                    np.max(
                        np.abs(
                            np.asarray(mine["affine_D_full_seeds"][stat_k])
                            - np.asarray(ref["affine_D"][stat_k])
                        )
                    )
                )
                max_noise_dev = max(max_noise_dev, d)
            d_aff_omit = abs(mine["affine_D_no_s42"]["mean"] - ref["affine_D"]["omit42"])
            max_noise_dev = max(max_noise_dev, d_aff_omit)
    devs["noise_120_vs_45_vs_r221_revision_light_audit"] = max_noise_dev

    # 4. Compare C47 means vs exam_weekend_R221
    max_c47_dev = 0.0
    for cohort in ("C20", "CCPs", "BioSR_MT", "Lysosomes"):
        for src in ("classic", "triad", "hifi"):
            for arm in ("Two", "Aniso", "Full_MW", "MW_no_hf"):
                d = float(
                    np.max(
                        np.abs(
                            np.asarray(c47_c50_c52["C47"][cohort]["arms"][arm][src])
                            - np.asarray(exam_stat["C47"][cohort][src][arm])
                        )
                    )
                )
                max_c47_dev = max(max_c47_dev, d)
    devs["c47_means_vs_exam_weekend_R221"] = max_c47_dev

    # 5. Compare C48 replay vs light_audit["C48"]
    devs["c48_replay_vs_r221_revision_light_audit"] = abs(
        c48_info["c48_candidate_mean_hf15_interaction"] - float(light_audit["C48"])
    )

    # 6. Compare C52 means vs exam_weekend_R221
    max_c52_dev = 0.0
    for src in ("classic", "triad", "hifi"):
        ref_arr = np.asarray(exam_stat["C52_means_Aniso_C50"][src])  # (2, 4)
        mine_arr = np.asarray(
            [
                c47_c50_c52["C52"]["means_by_source"][src]["Aniso"],
                c47_c50_c52["C52"]["means_by_source"][src]["C50"],
            ]
        )
        max_c52_dev = max(max_c52_dev, float(np.max(np.abs(mine_arr - ref_arr))))
    devs["c52_means_vs_exam_weekend_R221"] = max_c52_dev

    devs["overall_max_abs_deviation"] = float(max(devs.values()))
    return devs


def collect_environment_and_hashes(weights_manifest: list[dict[str, Any]]) -> dict[str, Any]:
    pkgs = ["numpy", "scipy", "torch", "tifffile", "matplotlib", "Pillow", "scikit-image"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            versions[p] = None

    key_inputs = [
        "db/sim_experiments.db",
        "db/experiments.db",
        "report/C48_stats_candidate.zip",
        "output/Task4/PI_sLSSIM/archive_records/exam_weekend_R221/statistics.json",
        "output/Task4/PI_sLSSIM/archive_records/exam_weekend_R221/INDEX.md",
        "output/Task4/PI_sLSSIM/archive_records/r221_revision_light/audit.json",
        "output/Task4/PI_sLSSIM/archive_records/r221_revision_light/INDEX.md",
        "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/manifest.json",
        "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/identities.json",
        "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/runs.json",
        "output/Task4/PI_sLSSIM/archive_records/weekend_review_R221/manifest.json",
        "Task4/PI_sLSSIM/exam_weekend_R221.py",
        "Task4/PI_sLSSIM/review_r221_light.py",
        "Task4/PI_sLSSIM/r221_role_r_recompute.py",
    ]
    input_hashes = {rel: sha256_file(PROJECT_ROOT / rel) for rel in key_inputs}

    # Verify manifest integrity for plan_c_R221 (154) and weekend_review_R221 (3049)
    union_manifest: dict[str, str] = {}
    manifest_counts = {}
    for name, expected_n in [("weekend_review_R221", 3049), ("plan_c_R221", 154)]:
        m = read_json(ARCHIVE_ROOT / name / "manifest.json")
        assert len(m) == expected_n
        manifest_counts[name] = len(m)
        for rel, h in m.items():
            assert union_manifest.setdefault(rel, h) == h, f"Manifest hash conflict: {rel}"
            assert sha256_file(PROJECT_ROOT / rel) == h, f"Manifest drift: {rel}"

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "computation_mode": "derived_data_offline_recomputation_only (CPU; no network inference; DB mode=ro)",
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "key_input_sha256": input_hashes,
        "verified_archive_manifests": {
            "counts": manifest_counts,
            "deduplicated_union_count": len(union_manifest),
            "all_hashes_matched_on_disk": True,
        },
        "weights_18_sha256": {
            str(r["run_id"]): {
                "arm": r["arm"],
                "seed": r["seed"],
                "ckpt_path": r["ckpt_path"],
                "sha256": r["ckpt_sha256"],
            }
            for r in weights_manifest
        },
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_csv_tables(
    weights_manifest: list[dict[str, Any]],
    families: dict[str, Any],
    plan_c: dict[str, Any],
    c47_c50_c52: dict[str, Any],
    c48_info: dict[str, Any],
) -> None:
    # 1. weights_18_manifest.csv
    write_csv(
        OUT_DIR / "weights_18_manifest.csv",
        list(weights_manifest[0].keys()),
        weights_manifest,
    )

    # 2. families_full_and_no_s42.csv
    fam_rows = []
    for fam in ("core", "structural", "early", "pressure", "posthoc"):
        for key, vf in families["full_seeds"][fam].items():
            vn = families["no_s42"][fam][key]
            fam_rows.append(
                {
                    "family": fam,
                    "contrast": key,
                    "is_duplicate_in_122": vf["is_duplicate_in_122"],
                    "duplicate_of": vf["duplicate_of"],
                    "n_fields": vf["n"],
                    "full_mean": f"{vf['mean']:.12f}",
                    "full_ci_low": f"{vf['ci'][0]:.12f}",
                    "full_ci_high": f"{vf['ci'][1]:.12f}",
                    "full_loo_min": f"{vf['loo'][0]:.12f}",
                    "full_loo_max": f"{vf['loo'][1]:.12f}",
                    "full_wins": vf["wins"],
                    "full_zeros": vf["zeros"],
                    "full_sign_p": f"{vf['sign_p']:.12g}",
                    "full_holm_family": f"{vf['holm_family']:.12g}",
                    "full_holm_all122": f"{vf['holm_all122']:.12g}",
                    "full_holm_unique117": "" if vf["holm_unique117"] is None else f"{vf['holm_unique117']:.12g}",
                    "no_s42_mean": f"{vn['mean']:.12f}",
                    "no_s42_ci_low": f"{vn['ci'][0]:.12f}",
                    "no_s42_ci_high": f"{vn['ci'][1]:.12f}",
                    "no_s42_loo_min": f"{vn['loo'][0]:.12f}",
                    "no_s42_loo_max": f"{vn['loo'][1]:.12f}",
                    "no_s42_wins": vn["wins"],
                    "no_s42_zeros": vn["zeros"],
                    "no_s42_sign_p": f"{vn['sign_p']:.12g}",
                    "no_s42_holm_family": f"{vn['holm_family']:.12g}",
                    "no_s42_holm_all122": f"{vn['holm_all122']:.12g}",
                    "no_s42_holm_unique117": "" if vn["holm_unique117"] is None else f"{vn['holm_unique117']:.12g}",
                    "seed_42_mean": f"{vf['seeds'][0]:.12f}",
                    "seed_123_mean": f"{vf['seeds'][1]:.12f}",
                    "seed_2026_mean": f"{vf['seeds'][2]:.12f}",
                }
            )
    write_csv(OUT_DIR / "families_full_and_no_s42.csv", list(fam_rows[0].keys()), fam_rows)

    # 3. c47_c48_c50_c52_plan_c_summary.csv
    summary_rows: list[dict[str, Any]] = []

    def add_row(
        dataset: str,
        stratum: str,
        contrast: str,
        metric: str,
        unit: str,
        st_full: dict[str, Any],
        st_no42: dict[str, Any] | None = None,
        note: str = "",
    ) -> None:
        summary_rows.append(
            {
                "dataset": dataset,
                "stratum": stratum,
                "contrast": contrast,
                "metric": metric,
                "unit": unit,
                "n_fields": st_full["n"],
                "full_mean": f"{st_full['mean']:.12f}",
                "full_ci_low": f"{st_full['ci'][0]:.12f}",
                "full_ci_high": f"{st_full['ci'][1]:.12f}",
                "full_loo_min": f"{st_full['loo'][0]:.12f}",
                "full_loo_max": f"{st_full['loo'][1]:.12f}",
                "full_wins": st_full["wins"],
                "full_sign_p": f"{st_full['sign_p']:.12g}",
                "no_s42_mean": "" if st_no42 is None else f"{st_no42['mean']:.12f}",
                "no_s42_ci_low": "" if st_no42 is None else f"{st_no42['ci'][0]:.12f}",
                "no_s42_ci_high": "" if st_no42 is None else f"{st_no42['ci'][1]:.12f}",
                "no_s42_sign_p": "" if st_no42 is None else f"{st_no42['sign_p']:.12g}",
                "note": note,
            }
        )

    # C48 vs C47 precision row
    summary_rows.append(
        {
            "dataset": "C48_vs_C47",
            "stratum": "C20_44x3",
            "contrast": "Aniso-Two_HiFi-Classic_C48_candidate_CSV",
            "metric": "HF15",
            "unit": "corr_diff",
            "n_fields": 44,
            "full_mean": f"{c48_info['c48_candidate_mean_hf15_interaction']:.12f}",
            "full_ci_low": "",
            "full_ci_high": "",
            "full_loo_min": "",
            "full_loo_max": "",
            "full_wins": "",
            "full_sign_p": "",
            "no_s42_mean": "",
            "no_s42_ci_low": "",
            "no_s42_ci_high": "",
            "no_s42_sign_p": "",
            "note": f"C47 raw={c48_info['c47_raw_frozen_mean_hf15_interaction']:.12f}; abs_diff={c48_info['abs_diff_c48_vs_c47']:.3e}",
        }
    )

    # C47 key contrasts
    for cohort in ("C20", "CCPs", "BioSR_MT", "Lysosomes"):
        for arm in ("Aniso", "Full_MW", "MW_no_hf"):
            for band in ("HF15", "HF22"):
                entry = c47_c50_c52["C47"][cohort]["vs_two"][arm][band]
                add_row(
                    "C47",
                    cohort,
                    f"{arm}-Two_HiFi-Classic",
                    band,
                    "corr_diff",
                    entry["hifi_minus_classic_full_seeds"],
                    entry["hifi_minus_classic_no_s42"],
                )
    c20_a15 = c47_c50_c52["C47"]["C20"]["vs_two"]["Aniso"]["HF15"]
    add_row("C47", "C20_strong", "Aniso-Two_HiFi-Classic", "HF15", "corr_diff", c20_a15["strong_only_full_seeds"], c20_a15["strong_only_no_s42"], "weak-axis fields removed")
    add_row("C47", "C20_flip", "Aniso-Two_HiFi-Classic", "HF15", "corr_diff", c20_a15["flip_weak_full_seeds"], c20_a15["flip_weak_no_s42"], "weak-axis sign flipped")

    # C50 external
    for band in ("HF15", "HF22"):
        b = c47_c50_c52["C50"]["bands"][band]
        add_row("C50_ext", "C20", "C50-Aniso_classic", band, "corr_diff", b["C50_minus_Aniso_classic_full"], b["C50_minus_Aniso_classic_no_s42"])
        add_row("C50_ext", "C20", "C50-Aniso_hifi", band, "corr_diff", b["C50_minus_Aniso_hifi_full"], b["C50_minus_Aniso_hifi_no_s42"])
        add_row("C50_ext", "C20", "C50-Aniso_HiFi-Classic", band, "corr_diff", b["interaction_hifi_minus_classic_full"], b["interaction_hifi_minus_classic_no_s42"])

    # C52 internal
    for src in ("classic", "triad", "hifi"):
        s = c47_c50_c52["C52"]["means_by_source"][src]
        add_row("C52_int", "BioSR4_34", f"C50-Aniso_{src}", "PSNR", "dB", s["C50_minus_Aniso_PSNR_full"], s["C50_minus_Aniso_PSNR_no_s42"])
    add_row(
        "C52_int",
        "BioSR4_34",
        "C50-Aniso_Classic-Triad_interaction",
        "PSNR",
        "dB",
        c47_c50_c52["C52"]["classic_minus_triad_interaction"]["PSNR"]["full_seeds"],
        c47_c50_c52["C52"]["classic_minus_triad_interaction"]["PSNR"]["no_s42"],
    )
    add_row(
        "C52_int",
        "BioSR4_34",
        "C50_classic-Aniso_triad_native",
        "PSNR",
        "dB",
        c47_c50_c52["C52"]["native_C50classic_minus_Anisotriad"]["PSNR"]["full_seeds"],
        c47_c50_c52["C52"]["native_C50classic_minus_Anisotriad"]["PSNR"]["no_s42"],
    )
    for m in ("PSNR", "HF15", "HF22"):
        unit = "dB" if m == "PSNR" else "corr_diff"
        add_row(
            "C52_int",
            "BioSR4_34",
            "C50-Aniso_HiFi-Classic_interaction",
            m,
            unit,
            c47_c50_c52["C52"]["hifi_minus_classic_interaction"][m]["full_seeds"],
            c47_c50_c52["C52"]["hifi_minus_classic_interaction"][m]["no_s42"],
        )

    # Plan C noise 120 vs 45 (5 non-Two arms + Two own change)
    for arm in CORE_RUNS:
        for stratum in ("pooled", "ccps", "mt"):
            rec = plan_c["noise_120_vs_45"][arm][stratum]
            if arm == "Two":
                add_row("PlanC_noise", stratum, "Two_own_45-120", "PSNR", "dB", rec["own_PSNR_change_45_minus_120"], rec["own_PSNR_change_no_s42"])
            else:
                add_row("PlanC_noise", stratum, f"{arm}-Two_D_45-120", "PSNR", "dB", rec["D_full_seeds"]["PSNR"], rec["D_no_s42"]["PSNR"], f"neg_field_seed={rec['field_seed_neg_count_psnr']}/{rec['field_seed_total_psnr']}")
                add_row("PlanC_noise", stratum, f"{arm}-Two_GT_affine_D_45-120", "PSNR_affine", "dB", rec["affine_D_full_seeds"], rec["affine_D_no_s42"], f"shrinkage={rec['affine_shrinkage_pct']:.2f}%")
                add_row("PlanC_noise", stratum, f"{arm}-Two_D_45-120", "HF15", "corr_diff", rec["D_full_seeds"]["HF15"], rec["D_no_s42"]["HF15"])
                add_row("PlanC_noise", stratum, f"{arm}-Two_D_45-120", "HF22", "corr_diff", rec["D_full_seeds"]["HF22"], rec["D_no_s42"]["HF22"])
    for k, v in plan_c["direct_interactions"].items():
        add_row("PlanC_noise", "pooled", k, "PSNR", "dB", v["full_seeds"], v["no_s42"])

    write_csv(OUT_DIR / "c47_c48_c50_c52_plan_c_summary.csv", list(summary_rows[0].keys()), summary_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim_db = open_ro_sqlite(PROJECT_ROOT / "db" / "sim_experiments.db")
    exp_db = open_ro_sqlite(PROJECT_ROOT / "db" / "experiments.db")
    try:
        db_audit = verify_databases(sim_db, exp_db)
        weights_manifest = verify_18_core_runs(sim_db)
        partition_audit = verify_partition_isolation()
        metrics_cal_audit = verify_metrics_and_calibration(sim_db)
        c48_vs_c47 = verify_c48_vs_c47()
        fields_16, M = load_plan_c_arrays()
        plan_c = recompute_plan_c(M)
        c47_c50_c52, core_arrays, struct_arrays = recompute_c47_c50_c52(fields_16, M)
        families = build_five_families(sim_db, fields_16, M, core_arrays, struct_arrays)
        deviations = compare_against_existing_audits(plan_c, c47_c50_c52, families, c48_vs_c47)
    finally:
        sim_db.close()
        exp_db.close()

    env_hashes = collect_environment_and_hashes(weights_manifest)

    summary = {
        "meta": {
            "role": "R (Statistical Reproduction)",
            "computation_mode": "derived_data_offline_recomputation_only",
            "generated_utc": env_hashes["generated_utc"],
            "bootstrap_rng": "numpy.random.default_rng(42)",
            "bootstrap_resamples": 10000,
            "sign_test": "scipy.stats.binomtest (exact two-sided, zeros dropped)",
            "multiple_testing": "Holm-Bonferroni step-down (within-family, combined-122, deduplicated-117)",
        },
        "database_audit": db_audit,
        "weights_18_manifest": weights_manifest,
        "partition_isolation": partition_audit,
        "metrics_and_calibration": metrics_cal_audit,
        "c48_vs_c47_precision": c48_vs_c47,
        "plan_c": plan_c,
        "c47_c50_c52": c47_c50_c52,
        "families_5_122_117": families,
        "deviations_vs_existing_audits": deviations,
    }

    (OUT_DIR / "recompute_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "environment_and_hashes.json").write_text(
        json.dumps(env_hashes, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    export_csv_tables(weights_manifest, families, plan_c, c47_c50_c52, c48_vs_c47)

    # Concise console summary
    print("=== Role R Offline Recomputation Completed ===")
    print(f"DBs: SIM runs={db_audit['sim_db']['total_runs']} (max={db_audit['sim_db']['max_run_id']}), metrics={db_audit['sim_db']['total_metrics']}")
    print(f"18 Core Weights verified: {len(weights_manifest)}/18")
    print(f"C48 CSV mean = {c48_vs_c47['c48_candidate_mean_hf15_interaction']:.12f}")
    print(f"C47 raw mean = {c48_vs_c47['c47_raw_frozen_mean_hf15_interaction']:.12f}")
    print(f"C48 vs C47 abs diff = {c48_vs_c47['abs_diff_c48_vs_c47']:.3e}")
    print(f"Overall max abs deviation vs prior audits = {deviations['overall_max_abs_deviation']:.3e}")
    print("Pass counts (alpha=0.05):")
    print("  full_seeds:", json.dumps(families["pass_counts_alpha_005"]["full_seeds"]))
    print("  no_s42:    ", json.dumps(families["pass_counts_alpha_005"]["no_s42"]))
    print(f"Threshold-sensitive items across (family/122/117 x full/no_s42): {len(families['threshold_sensitive_items'])}")


if __name__ == "__main__":
    main()
