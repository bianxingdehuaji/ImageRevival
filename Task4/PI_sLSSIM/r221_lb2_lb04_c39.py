"""R221 Look Back Phase II - Replay Protocol Lock + LB-04 (C39 snr_very_low 96 model-FOVs).

Strictly read-only on SQL (mode=ro), weights, datasets, and historical archives.
In-memory prediction only; never saves predicted images or stacks.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy import fft

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM import audit_weekly_report_suppl as w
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


def get_run_weight(run_id: int) -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT run_id, task_tag, model_name, ckpt_path FROM sim_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    conn.close()
    assert row is not None and row["ckpt_path"], f"Missing run/ckpt for run_id={run_id}"
    p = ROOT / row["ckpt_path"]
    assert p.exists(), f"Checkpoint missing: {p}"
    return {
        "run_id": int(row["run_id"]),
        "task_tag": row["task_tag"],
        "model_name": row["model_name"],
        "ckpt_path": row["ckpt_path"],
        "sha256": sha256_file(p),
    }


def spectrum_bands(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = img.shape[0]
    win = np.hanning(n).astype(np.float32)
    r = np.hypot(fft.fftfreq(n)[:, None], fft.fftfreq(n))
    f = fft.fft2((img - img.mean()) * win[:, None] * win[None, :])
    return f[(r >= 0.15) & (r <= 0.30)], f[(r >= 0.22) & (r <= 0.34)]


def cosine_complex(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()))
    if den <= 1e-12:
        return 0.0
    return float(np.vdot(a, b).real / den)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = (a - a.mean()).astype(np.float64)
    b0 = (b - b.mean()).astype(np.float64)
    den = float(np.linalg.norm(a0.ravel()) * np.linalg.norm(b0.ravel()))
    if den <= 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / den)


def boot_ci(vals: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return [float(lo), float(hi)]


def lock_replay_protocol() -> dict[str, Any]:
    proto_path = OUT / "replay_protocol.json"
    weights_spec = {
        "LB-04_C39_mw_no_hf": [get_run_weight(r) for r in (167, 192, 196)],
        "LB-04_C39_single_w050": [get_run_weight(r) for r in (168, 194, 198)],
        "LB-05_C23_full9": [get_run_weight(r) for r in (17, 94, 100)],
        "LB-05_C23_dc3": [get_run_weight(r) for r in (122, 123, 124)],
        "LB-05_C20_two": [get_run_weight(r) for r in (138, 141, 142)],
        "LB-05_C20_C41_C52_aniso": [get_run_weight(r) for r in (173, 195, 197)],
        "LB-05_C52_c50": [get_run_weight(r) for r in (219, 221, 220)],
    }
    proto = {
        "locked_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        },
        "inference_defaults": {
            "device": "cuda",
            "amp_dtype": "bfloat16",
            "mode": "eval + torch.inference_mode()",
            "tiling": "original per-experiment helper (eval_c33_optics.predict_full / audit_c36_hifi.predict)",
            "in_memory_only": True,
        },
        "alert_thresholds": {
            "psnr_db": 0.001,
            "ssim": 0.0001,
            "pearson": 0.0001,
            "hf15": 0.0001,
            "hf22": 0.0001,
            "wf_rse": 0.0001,
            "direct_k_component": 1e-9,
            "note": "Engineering screening thresholds; any breach, sign/rank flip, or display last-digit shift is logged.",
        },
        "metric_formulas": {
            "PSNR_SSIM": "run_c32_suite.compute_psnr_ssim(pred, gt) on [0,1] normalized GT",
            "HF15": "Hann-windowed demeaned 2D FFT complex inner product real part / norms, r in [0.15, 0.30] cycles/HR px",
            "HF22_sr_frc": "Same as HF15 with r in [0.22, 0.34] cycles/HR px",
            "Pearson": "Zero-mean full-FOV Pearson correlation between pred and gt",
            "WF_RSE": "audit_weekly_report_suppl.compute_squirrel_rse_and_r2(pred, wf, sigma_px=2.0)[0]",
        },
        "weights": weights_spec,
    }
    sha = save_json(proto_path, proto)
    return {"path": str(proto_path.relative_to(ROOT)), "sha256": sha, "proto": proto}


def adapt_c39_feat(arm: str, feat: np.ndarray) -> np.ndarray:
    out = feat.copy()
    if arm == "single_w050_retrain":
        out[3:6] = feat[5]
    out[6:9] = 0.0
    return out


@torch.inference_mode()
def run_lb04() -> dict[str, Any]:
    t0 = time.time()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stress_dir = ROOT / "datasets" / "Task4" / "val_stress" / "snr_very_low"
    c39_fields_dir = ARC / "c39" / "fields" / "snr_very_low"
    raw_files = sorted((stress_dir / "raw").glob("*.tif"))
    assert len(raw_files) == 16, f"Expected 16 snr_very_low FOVs, got {len(raw_files)}"

    # Load all 6 frozen models (MW_no_hf: 167/192/196, single_w050: 168/194/198)
    arm_runs = {
        "mw_no_hf_retrain": [(42, 167), (123, 192), (2026, 196)],
        "single_w050_retrain": [(42, 168), (123, 194), (2026, 198)],
    }
    models: dict[tuple[str, int], tuple[torch.nn.Module, dict[str, Any]]] = {}
    for arm, pairs in arm_runs.items():
        for seed, rid in pairs:
            wmeta = get_run_weight(rid)
            ck = torch.load(ROOT / wmeta["ckpt_path"], map_location="cpu", weights_only=False)
            net = c.build_model("mw_no_hf_retrain")
            net.load_state_dict(ck["model_state_dict"])
            net = net.eval().to(device)
            models[(arm, seed)] = (net, wmeta)

    code_sha = sha256_file(Path(__file__))
    rows = []
    alerts = []
    max_abs_diff = {"psnr": 0.0, "ssim": 0.0, "hf22": 0.0}

    for idx, rp in enumerate(raw_files):
        name = rp.name
        gp = stress_dir / "gt" / name
        raw = tifffile.imread(rp)
        gt = c.norm_gt_01(tifffile.imread(gp))
        wf = c.norm_gt_01(raw.mean(axis=0))
        gt_hf15, gt_hf22 = spectrum_bands(gt)

        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        gt_sha = hashlib.sha256(tifffile.imread(gp).tobytes()).hexdigest()

        # Check archived C39 field record
        arch_path = c39_fields_dir / (name + ".json")
        assert arch_path.exists(), f"Missing C39 field archive: {arch_path}"
        arch = json.loads(arch_path.read_text(encoding="utf-8"))
        arch_scores = arch["scores"]

        # Compute Triad multi-Wiener 9ch feature once per FOV (exact original C39 helper)
        feat_base = c.compute_arm_raw_feature("multi_wiener", raw)

        for arm in ("mw_no_hf_retrain", "single_w050_retrain"):
            feat = adapt_c39_feat(arm, feat_base)
            for seed, rid in arm_runs[arm]:
                net, wmeta = models[(arm, seed)]
                pred = c.tiled_infer(net, feat, device)
                psnr, ssim = c.compute_psnr_ssim(pred, gt)
                p_hf15, p_hf22 = spectrum_bands(pred)
                hf15 = cosine_complex(p_hf15, gt_hf15)
                hf22 = cosine_complex(p_hf22, gt_hf22)
                pear = pearson_corr(pred, gt)
                wf_rse = float(c33_optical(pred, gt, raw)["rse"])

                key = f"{arm}_s{seed}"
                old_rec = arch_scores[key]
                old_psnr = float(old_rec["psnr"])
                old_ssim = float(old_rec["ssim"])
                old_hf22 = float(old_rec["sr_frc"])
                d_psnr = float(psnr) - old_psnr
                d_ssim = float(ssim) - old_ssim
                d_hf22 = float(hf22) - old_hf22

                max_abs_diff["psnr"] = max(max_abs_diff["psnr"], abs(d_psnr))
                max_abs_diff["ssim"] = max(max_abs_diff["ssim"], abs(d_ssim))
                max_abs_diff["hf22"] = max(max_abs_diff["hf22"], abs(d_hf22))

                if abs(d_psnr) > 0.001 or abs(d_ssim) > 0.0001 or abs(d_hf22) > 0.0001:
                    alerts.append({
                        "field": name, "arm": arm, "seed": seed, "run_id": rid,
                        "d_psnr": d_psnr, "d_ssim": d_ssim, "d_hf22": d_hf22,
                    })

                rows.append({
                    "field": name,
                    "arm": arm,
                    "seed": seed,
                    "run_id": rid,
                    "ckpt_sha256": wmeta["sha256"],
                    "raw_sha256": raw_sha,
                    "gt_sha256": gt_sha,
                    "code_sha256": code_sha,
                    "old": {"psnr": old_psnr, "ssim": old_ssim, "hf22": old_hf22},
                    "replay": {
                        "psnr": float(psnr),
                        "ssim": float(ssim),
                        "hf22": float(hf22),
                        "pearson_new": float(pear),
                        "hf15_new": float(hf15),
                        "wf_rse_new": float(wf_rse),
                    },
                    "diff": {"psnr": d_psnr, "ssim": d_ssim, "hf22": d_hf22},
                    "evidence_level": "frozen_gpu_replay",
                })

        if idx == 0:
            print(
                f"[LB-04 Smoke FOV 1/16: {name}] max_abs_diff="
                f"PSNR:{max_abs_diff['psnr']:.6f}, SSIM:{max_abs_diff['ssim']:.6f}, HF22:{max_abs_diff['hf22']:.6f}",
                flush=True,
            )

    # Field-level paired summaries (MW_no_hf - single_w050_retrain)
    field_names = [p.name for p in raw_files]
    def paired_stat(metric_key: str, alpha: float) -> dict[str, Any]:
        mw_vals, s50_vals = [], []
        for fn in field_names:
            mw_v = np.mean([r["replay"][metric_key] for r in rows if r["field"] == fn and r["arm"] == "mw_no_hf_retrain"])
            s50_v = np.mean([r["replay"][metric_key] for r in rows if r["field"] == fn and r["arm"] == "single_w050_retrain"])
            mw_vals.append(mw_v)
            s50_vals.append(s50_v)
        mw_arr = np.array(mw_vals, dtype=np.float64)
        s50_arr = np.array(s50_vals, dtype=np.float64)
        diff = mw_arr - s50_arr
        return {
            "mw_no_hf_mean": float(mw_arr.mean()),
            "single_w050_mean": float(s50_arr.mean()),
            "delta_mean": float(diff.mean()),
            "ci": boot_ci(diff, n_boot=10000, alpha=alpha, seed=42),
            "ci_level": f"{(1.0 - alpha) * 100:.2f}%",
            "pos_fields": int(np.sum(diff > 0)),
            "neg_fields": int(np.sum(diff < 0)),
            "zero_fields": int(np.sum(diff == 0)),
        }

    summary = {
        "PSNR_db": paired_stat("psnr", alpha=0.05 / 3.0),
        "SSIM": paired_stat("ssim", alpha=0.05 / 3.0),
        "HF22_sr_frc": paired_stat("hf22", alpha=0.05 / 3.0),
        "Pearson_replay_new": paired_stat("pearson_new", alpha=0.05),
        "HF15_replay_new": paired_stat("hf15_new", alpha=0.05),
        "WF_RSE_replay_new": paired_stat("wf_rse_new", alpha=0.05),
    }

    elapsed = time.time() - t0
    res = {
        "task": "LB-04",
        "status": "已核验" if len(alerts) == 0 else "限定保留",
        "planned_model_fovs": 96,
        "completed_model_fovs": len(rows),
        "elapsed_sec": round(elapsed, 2),
        "max_abs_diff": max_abs_diff,
        "n_alerts": len(alerts),
        "alerts": alerts,
        "paired_summary_mw_minus_s50": summary,
        "rows": rows,
    }
    sha = save_json(OUT / "lb04_c39_replay.json", res)
    print(json.dumps({
        "task": "LB-04",
        "status": res["status"],
        "completed": len(rows),
        "elapsed_sec": res["elapsed_sec"],
        "max_abs_diff": max_abs_diff,
        "n_alerts": len(alerts),
        "paired_summary_mw_minus_s50": summary,
        "sha256": sha,
    }, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    proto_info = lock_replay_protocol()
    print(f"Locked replay_protocol.json SHA256: {proto_info['sha256']}", flush=True)
    run_lb04()
