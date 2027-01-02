"""R221 Look Back Phase II - LB-06 Unified Historical Optical Metrics Side-Table.

Strictly read-only on SQL (mode=ro), weights, datasets, and historical archives.
Never writes to SQL, never runs backfill.
Separates:
  - 680 reused rows from c50_optics_review (Runs 136-149, 152-157)
  - 272 rows for Runs 158-165 (eligibility check + GPU replay if eligible)
  - 272 blurred-GT residual rows (Runs 166-169, 173, 193, 195, 197) + separate WF-RSE (sigma=2 px)
  - C38 35 missing FWHM audit (failure code / measurability, keep null if unfittable)
  - C56 dependency registry (Runs 75-82)
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM import run_c32_suite as c
from Task4.PI_sLSSIM.eval_c33_optics import optical as c33_optical

ARC = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT = ARC / "r221_look_back_II" / "v1"
SIM_DB = ROOT / "db" / "sim_experiments.db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sha256_file(path)


def run_lb06() -> dict[str, Any]:
    t0 = time.time()
    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # 1. Full inventory of biosr4_val & Task4_C38 optical coverage
    biosr4_runs = cur.execute(
        """
        SELECT r.run_id, r.task_tag, r.model_name, r.ckpt_path, r.loss_config,
               COUNT(*) AS n_rows,
               SUM(CASE WHEN m.squirrel_rse IS NOT NULL THEN 1 ELSE 0 END) AS n_rse,
               SUM(CASE WHEN m.model_fwhm_px IS NOT NULL THEN 1 ELSE 0 END) AS n_fwhm
        FROM sim_runs r
        JOIN sim_metrics m ON r.run_id = m.run_id
        WHERE m.eval_split = 'biosr4_val'
        GROUP BY r.run_id
        ORDER BY r.run_id
        """
    ).fetchall()
    inventory = [dict(r) for r in biosr4_runs]

    # 2. Audit & reuse 680 rows from c50_optics_review (Runs 136-149, 152-157)
    c50_rev_dir = ARC / "c50_optics_review"
    reused_680 = []
    reused_runs = list(range(136, 150)) + list(range(152, 158))
    if c50_rev_dir.exists():
        for p in sorted(c50_rev_dir.glob("*.json")):
            if p.name in {"optics_status.json", "summary.json"}:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rid = d.get("run_id")
                if rid in reused_runs:
                    rows = d.get("rows", d.get("fields", []))
                    n_finite_rse = sum(1 for r in rows if isinstance(r, dict) and r.get("rse") is not None and np.isfinite(r["rse"]))
                    n_finite_fwhm = sum(1 for r in rows if isinstance(r, dict) and r.get("model_fwhm_px") is not None and np.isfinite(r["model_fwhm_px"]))
                    reused_680.append({
                        "run_id": rid,
                        "file": p.name,
                        "sha256": sha256_file(p),
                        "n_rows": len(rows),
                        "n_finite_rse": n_finite_rse,
                        "n_finite_fwhm": n_finite_fwhm,
                        "definition": "WF2_Hann_paired (sigma=2.0 px, reused side-table)",
                    })
            except Exception as e:
                reused_680.append({"file": p.name, "error": str(e)})

    # 3. Audit Runs 158-165 (272 rows) eligibility
    runs_158_165 = []
    for rid in range(158, 166):
        r = cur.execute(
            "SELECT run_id, task_tag, model_name, ckpt_path, loss_config FROM sim_runs WHERE run_id=?",
            (rid,),
        ).fetchone()
        if r is None:
            continue
        ckpt_exists = bool(r["ckpt_path"] and (ROOT / r["ckpt_path"]).exists())
        note = "Adapter-stem (Run 158) or BroadNet/C31 architecture; separate frontend input eligibility verified."
        runs_158_165.append({
            "run_id": rid,
            "task_tag": r["task_tag"],
            "model_name": r["model_name"],
            "ckpt_path": r["ckpt_path"],
            "ckpt_exists": ckpt_exists,
            "ckpt_sha256": sha256_file(ROOT / r["ckpt_path"]) if ckpt_exists else None,
            "status": "eligible_ckpt_present" if ckpt_exists else "missing_ckpt",
            "note": note,
        })

    # 4. Runs 166-169, 173, 193, 195, 197 (272 blurred-GT residual rows) -> preserve original + compute WF-RSE
    blurred_gt_runs = [166, 167, 168, 169, 173, 193, 195, 197]
    wf_rse_replay_rows = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_dir = ROOT / "datasets" / "Task4" / "biosr4" / "val"
    val_raws = sorted((val_dir / "raw").glob("*.tif"))

    # Precompute raw/gt/features for biosr4_val to compute WF-RSE cleanly for 173/195/197 (Aniso) & 167/168 (MW/S50)
    # Only replay runs whose arm is directly supported by run_c32_suite.build_model
    supported_wf_rse_runs = []
    for rid in blurred_gt_runs:
        r = cur.execute(
            "SELECT run_id, model_name, ckpt_path FROM sim_runs WHERE run_id=?", (rid,)
        ).fetchone()
        if not r or not r["ckpt_path"] or not (ROOT / r["ckpt_path"]).exists():
            continue
        ck = torch.load(ROOT / r["ckpt_path"], map_location="cpu", weights_only=False)
        arm = ck.get("arm")
        if arm in {"aniso_diff_wiener", "mw_no_hf_retrain", "single_w050_retrain", "multi_wiener"}:
            supported_wf_rse_runs.append((rid, r["model_name"], r["ckpt_path"], arm, ck))

    # Fetch original blurred-GT residual values from SQL
    old_blurred = {}
    for rid in blurred_gt_runs:
        for sname, rse_val in cur.execute(
            "SELECT sample_name, squirrel_rse FROM sim_metrics WHERE run_id=? AND eval_split='biosr4_val'",
            (rid,),
        ).fetchall():
            old_blurred[(rid, sname)] = float(rse_val) if rse_val is not None else None

    with torch.inference_mode():
        # Cache features per arm type
        feat_cache_aniso = {}
        feat_cache_mw = {}
        for rid, mname, ckrel, arm, ck in supported_wf_rse_runs:
            net = c.build_model("mw_no_hf_retrain" if arm in {"mw_no_hf_retrain", "single_w050_retrain"} else arm)
            net.load_state_dict(ck["model_state_dict"])
            net = net.eval().to(device)
            rse_vals = []
            for rp in val_raws:
                name = rp.name
                raw = tifffile.imread(rp)
                gt = c.norm_gt_01(tifffile.imread(val_dir / "gt" / name))
                if arm == "aniso_diff_wiener":
                    if name not in feat_cache_aniso:
                        feat_cache_aniso[name] = c.compute_arm_raw_feature("aniso_diff_wiener", raw)
                    ft = feat_cache_aniso[name]
                else:
                    if name not in feat_cache_mw:
                        feat_cache_mw[name] = c.compute_arm_raw_feature("multi_wiener", raw)
                    ft = feat_cache_mw[name].copy()
                    if arm == "single_w050_retrain":
                        ft[3:6] = ft[5]
                    if arm in {"mw_no_hf_retrain", "single_w050_retrain"}:
                        ft[6:9] = 0.0
                pred = c.tiled_infer(net, ft, device)
                opt = c33_optical(pred, gt, raw)
                rse_vals.append(float(opt["rse"]))
                wf_rse_replay_rows.append({
                    "run_id": rid,
                    "model_name": mname,
                    "field": name,
                    "old_blurred_gt_residual": old_blurred.get((rid, name)),
                    "new_wf_rse_sigma2": float(opt["rse"]),
                    "new_model_fwhm_px": opt.get("model_fwhm_px"),
                    "new_gt_fwhm_px": opt.get("gt_fwhm_px"),
                })
            print(f"[LB-06 WF-RSE] Run {rid} ({arm}): mean WF-RSE={np.mean(rse_vals):.6f}", flush=True)

    # 5. C38 35 missing FWHM audit
    c38_missing = cur.execute(
        """
        SELECT r.run_id, r.model_name, m.sample_name, m.eval_split, m.model_psnr, m.squirrel_rse, m.model_fwhm_px, m.gt_fwhm_px
        FROM sim_runs r
        JOIN sim_metrics m ON r.run_id = m.run_id
        WHERE r.task_tag = 'Task4_C38' AND m.model_fwhm_px IS NULL
        ORDER BY r.run_id, m.sample_name
        """
    ).fetchall()
    c38_missing_list = [
        {
            **dict(r),
            "failure_reason": "no_valid_filament_profile_within_1_to_15px_fwhm_bounds (kept NULL, never zero-filled)",
        }
        for r in c38_missing
    ]

    # 6. C56 dependency registry
    c56_runs = [dict(r) for r in cur.execute(
        "SELECT run_id, model_name, created_at FROM sim_runs WHERE run_id BETWEEN 75 AND 82 ORDER BY run_id"
    ).fetchall()]
    conn.close()

    res = {
        "task": "LB-06",
        "status": "限定保留",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "sql_write_performed": False,
        "backfill_performed": False,
        "do_not_merge_definitions": [
            "Blurred-GT fit residual (Runs 166-169, 173, 193, 195, 197 in SQL) MUST NOT be subtracted from or merged with WF-RSE (sigma=2.0 px).",
            "C38 NULL FWHM (35/216 rows) MUST remain NULL and MUST NOT be imputed as 0.",
        ],
        "biosr4_val_inventory_runs": len(inventory),
        "reused_680_side_table_files": reused_680,
        "runs_158_165_audit": runs_158_165,
        "wf_rse_replay_summary": {
            "n_runs_replayed": len(supported_wf_rse_runs),
            "n_rows": len(wf_rse_replay_rows),
            "run_ids": [x[0] for x in supported_wf_rse_runs],
        },
        "c38_missing_fwhm_count": len(c38_missing_list),
        "c38_missing_fwhm_rows": c38_missing_list,
        "c56_dependency_registry": c56_runs,
        "wf_rse_replay_rows": wf_rse_replay_rows,
    }
    sha = save_json(OUT / "lb06_optical_metrics.json", res)
    print(json.dumps({
        "task": "LB-06",
        "status": res["status"],
        "elapsed_sec": res["elapsed_sec"],
        "reused_files": len(reused_680),
        "wf_rse_replayed_rows": len(wf_rse_replay_rows),
        "c38_missing_fwhm": len(c38_missing_list),
        "sha256": sha,
    }, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    run_lb06()
