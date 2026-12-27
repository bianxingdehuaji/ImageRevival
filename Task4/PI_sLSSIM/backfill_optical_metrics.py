"""
Optical metrics backfill utility for Task4 BioSR-4 runs (e.g., C27/C28, run_id 136-157).

Safely computes per-sample `squirrel_rse`, `model_fwhm_px`, and `gt_fwhm_px` using the
canonical `Task4/optical_metrics.py` definitions and updates ONLY NULL optical columns
in `db/sim_experiments.db` (never overwrites existing metrics or `sim_runs` rows).

Usage:
  .venv\\Scripts\\python.exe Task4/PI_sLSSIM/backfill_optical_metrics.py --run-ids 136-149,152-157 --dry-run
  .venv\\Scripts\\python.exe Task4/PI_sLSSIM/backfill_optical_metrics.py --run-ids 136-149,152-157
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4"))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from db.sim_experiment_db import SIM_DB_PATH, get_sim_connection
from optical_metrics import (
    compute_fwhm_from_profile,
    compute_squirrel_rse_and_r2,
    find_representative_filament_profiles,
    sample_profile_1d,
)
from audit_weekly_report_suppl import (
    BIOSR4_VAL,
    DFCAN1x,
    PIDLsLSSIM_RCAN,
    align_raw_stack_to_size,
    build_stem_feat,
    norm_gt_01,
    norm_raw_01,
    sim_demod_generic,
    tiled_infer,
)


def parse_run_ids(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ids.extend(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def infer_mode_and_params(model_name: str) -> tuple[str, dict]:
    """Infer feature pipeline and model family from `sim_runs.model_name`."""
    if "dfcan_1x" in model_name:
        return "dfcan_raw", {}
    if "full9" in model_name:
        return "raw", {}
    if "eq_fullstem" in model_name:
        return "eq_fullstem", {}
    if "fullstem" in model_name:
        return "fullstem", {}
    if "sim_demod_rcan" in model_name:
        m = re.search(r"z(\d+p\d+)_w(\d+p\d+)_c(\d+p\d+)", model_name)
        if m:
            z_mod = float(m.group(1).replace("p", "."))
            w = float(m.group(2).replace("p", "."))
            c = float(m.group(3).replace("p", "."))
            return "sim_demod", {"z_mod": z_mod, "wiener_w": w, "cutoff_hr": c}
        return "sim_demod", {"z_mod": 0.35, "wiener_w": 0.18, "cutoff_hr": 0.19}
    raise ValueError(f"Unsupported model_name for BioSR-4 backfill: {model_name}")


def load_ckpt_model(ckpt_path: Path, is_dfcan: bool, device: torch.device) -> torch.nn.Module:
    if is_dfcan:
        model = DFCAN1x(in_channels=10, out_channels=1).to(device)
    else:
        model = PIDLsLSSIM_RCAN(
            in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0
        ).to(device)
    sd = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(sd["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill NULL optical metrics for BioSR-4 runs")
    parser.add_argument("--run-ids", type=str, default="136-149,152-157", help="Comma/range list of run_ids")
    parser.add_argument("--dry-run", action="store_true", help="Compute and print without writing to DB")
    parser.add_argument("--db", type=Path, default=SIM_DB_PATH, help="Path to sim_experiments.db")
    args = parser.parse_args()

    target_ids = parse_run_ids(args.run_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    uri = f"{args.db.resolve().as_uri()}?mode=ro"
    ro_conn = sqlite3.connect(uri, uri=True)
    ro_conn.row_factory = sqlite3.Row

    runs = []
    for rid in target_ids:
        row = ro_conn.execute(
            "SELECT run_id, task_tag, model_name, ckpt_path FROM sim_runs WHERE run_id = ?", (rid,)
        ).fetchone()
        if row is None:
            print(f"[SKIP] run_id={rid} not found")
            continue
        null_rows = ro_conn.execute(
            """
            SELECT metric_id, sample_name, eval_split
            FROM sim_metrics
            WHERE run_id = ?
              AND eval_split = 'biosr4_val'
              AND (squirrel_rse IS NULL OR model_fwhm_px IS NULL OR gt_fwhm_px IS NULL)
            ORDER BY metric_id ASC
            """,
            (rid,),
        ).fetchall()
        if not null_rows:
            print(f"[OK] run_id={rid} ({row['model_name']}) already has optical metrics populated")
            continue
        runs.append((dict(row), [dict(x) for x in null_rows]))
    ro_conn.close()

    if not runs:
        print("Nothing to backfill.")
        return

    # Pre-cache GT filament profiles per sample_name for speed & consistency
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray, list[dict], float | None]] = {}

    for run_info, metric_rows in runs:
        rid = run_info["run_id"]
        mname = run_info["model_name"]
        ckpt = PROJECT_ROOT / run_info["ckpt_path"]
        mode, params = infer_mode_and_params(mname)
        print(f"\n=== Backfilling run_id={rid} | {mname} | mode={mode} | rows={len(metric_rows)} ===")
        model = load_ckpt_model(ckpt, is_dfcan=(mode == "dfcan_raw"), device=device)

        updates: list[tuple[float, float | None, float | None, int]] = []
        for mr in metric_rows:
            sname = mr["sample_name"]
            raw_path = BIOSR4_VAL / "raw" / sname
            gt_path = BIOSR4_VAL / "gt" / sname
            raw = tifffile.imread(str(raw_path))

            if sname not in gt_cache:
                gt = norm_gt_01(tifffile.imread(str(gt_path)))
                wf_hr = align_raw_stack_to_size(norm_raw_01(raw), gt.shape[0], gt.shape[1]).mean(axis=0)
                profs = find_representative_filament_profiles(gt, num_profiles=6)
                gt_fwhms = []
                for pm in profs:
                    fg = compute_fwhm_from_profile(sample_profile_1d(gt, pm["ys"], pm["xs"]), step_px=0.25)
                    if fg is not None and 1.0 < fg < 15.0:
                        gt_fwhms.append(fg)
                gt_fwhm_med = float(np.median(gt_fwhms)) if gt_fwhms else None
                gt_cache[sname] = (gt, wf_hr, profs, gt_fwhm_med)

            gt, wf_hr, profs, gt_fwhm_med = gt_cache[sname]
            if mode in ("raw", "dfcan_raw"):
                feat = align_raw_stack_to_size(norm_raw_01(raw), gt.shape[0], gt.shape[1])
            elif mode == "sim_demod":
                rec = sim_demod_generic(raw, **params)
                feat = np.repeat(rec[None, :, :], 9, axis=0)
            elif mode == "fullstem":
                feat = build_stem_feat(raw, eq_on=False, gate_on=True)
            elif mode == "eq_fullstem":
                feat = build_stem_feat(raw, eq_on=True, gate_on=True)
            else:
                raise ValueError(mode)

            pred = tiled_infer(model, feat, device)
            rse, _, _ = compute_squirrel_rse_and_r2(pred, wf_hr, psf_sigma_px=2.0)
            pred_fwhms = []
            for pm in profs:
                fp = compute_fwhm_from_profile(sample_profile_1d(pred, pm["ys"], pm["xs"]), step_px=0.25)
                if fp is not None and 1.0 < fp < 15.0:
                    pred_fwhms.append(fp)
            pred_fwhm_med = float(np.median(pred_fwhms)) if pred_fwhms else None
            updates.append((float(rse), pred_fwhm_med, gt_fwhm_med, int(mr["metric_id"])))

        mean_rse = float(np.mean([u[0] for u in updates]))
        fwhm_vals = [u[1] for u in updates if u[1] is not None]
        mean_fwhm = float(np.mean(fwhm_vals)) if fwhm_vals else float("nan")
        print(f"  Summary: n={len(updates)} | mean_RSE={mean_rse:.4f} | mean_FWHM={mean_fwhm:.3f} px")

        if not args.dry_run:
            with get_sim_connection(args.db) as conn:
                conn.executemany(
                    """
                    UPDATE sim_metrics
                    SET squirrel_rse = COALESCE(squirrel_rse, ?),
                        model_fwhm_px = COALESCE(model_fwhm_px, ?),
                        gt_fwhm_px = COALESCE(gt_fwhm_px, ?)
                    WHERE metric_id = ?
                    """,
                    updates,
                )
            print(f"  [WRITTEN] Updated {len(updates)} NULL optical metric rows for run_id={rid}")
        else:
            print(f"  [DRY-RUN] Would update {len(updates)} rows for run_id={rid}")


if __name__ == "__main__":
    main()
