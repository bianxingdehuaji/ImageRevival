"""C34 OE Blocker 1: Brightness-Invariant & Foreground-Aware External BioTISR Evaluation (All 54 + C20-44 + Sorted-44).

Addresses Reviewer OE_readiness_audit §2.1 & §5.1:
  - Evaluates All-Black, Input Widefield (DC), Full9 (r136), SIM_Demod->RCAN (r138),
    EqFullStem Native (r140), EqFullStem Dual-OFF (r140), c31_multi_wiener (r162),
    and c32_aniso_diff_wiener (r173) on all 54 de-duplicated BioTISR fields.
  - Reports raw PSNR/SSIM alongside strictly scale-invariant structural metrics:
    Pearson r, Foreground Pearson r (GT > p90), Percentile-Normalized SSIM, and
    Hann-windowed High-Frequency Band Correlation (0.15-0.30 cyc/px).
  - Strictly read-only: no training, no DB/checkpoint writes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.c25_demod_stem import compute_blind_demod_gated_9ch, compute_eq_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c27_biosr4 import compute_psnr_ssim, norm_gt_01, norm_raw_01, tiled_infer
from Task4.PI_sLSSIM.run_c31_broadnet import BIOTISR_ROOT, compute_multi_wiener_9ch
from Task4.PI_sLSSIM.run_c32_suite import compute_aniso_diff_wiener_9ch

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c34_oe_blockers"
C19_CELLS = {"001", "007", "013", "019", "025", "031", "037", "043", "049", "055"}

CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"


def find_ckpt(prefix: str) -> Path:
    cands = sorted(CKPT_DIR.glob(f"{prefix}_*.pth"))
    if not cands:
        raise FileNotFoundError(f"No checkpoint found for {prefix}")
    return cands[-1]


def load_rcan(ckpt_path: Path, device: torch.device) -> PIDLsLSSIM_RCAN:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    m = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.to(device).eval()


def scale_invariant_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    raw_psnr, raw_ssim = compute_psnr_ssim(pred, gt)

    # 1. Global Pearson r (strictly invariant to a*p + b; All-Black = 0.0)
    p_std = float(p.std())
    g_std = float(g.std())
    if p_std < 1e-12 or g_std < 1e-12:
        pearson_r = 0.0
    else:
        pearson_r = float(np.corrcoef(p.ravel(), g.ravel())[0, 1])

    # 2. Foreground Pearson r (GT > p90)
    fg_mask = g > float(np.percentile(g, 90.0))
    pf, gf = p[fg_mask], g[fg_mask]
    if float(pf.std()) < 1e-12 or float(gf.std()) < 1e-12:
        fg_r = 0.0
    else:
        fg_r = float(np.corrcoef(pf, gf)[0, 1])

    # 3. Percentile-normalized SSIM (independent [p1, p99] scaling for pred & gt)
    def _pnorm(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.0))
        if hi - lo < 1e-12:
            return np.zeros_like(arr)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    p_n, g_n = _pnorm(p), _pnorm(g)
    pnorm_ssim = float(ssim_fn(g_n, p_n, data_range=1.0)) if p_std > 1e-12 else 0.0

    # 4. Hann-windowed HF band correlation (0.15-0.30 cyc/px)
    h, w = p.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f1 = np.fft.fft2((p - p.mean()) * win)
    f2 = np.fft.fft2((g - g.mean()) * win)
    rr = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    mask = (rr >= 0.15) & (rr <= 0.30)
    den = float(np.sqrt(np.sum(np.abs(f1[mask]) ** 2) * np.sum(np.abs(f2[mask]) ** 2)))
    hf_corr = float(np.sum(np.real(f1[mask] * np.conj(f2[mask]))) / den) if den > 1e-12 else 0.0

    return {
        "raw_psnr": round(float(raw_psnr), 4),
        "raw_ssim": round(float(raw_ssim), 4),
        "pearson_r": round(pearson_r, 4),
        "fg_pearson_r": round(fg_r, 4),
        "pnorm_ssim": round(pnorm_ssim, 4),
        "hf_band_corr": round(hf_corr, 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C34 Blocker 1] BioTISR 54 scale-invariant eval on {device}")

    models = {
        "Full9_s42": load_rcan(find_ckpt("c27_full9_s42"), device),
        "EqFullStem_s42": load_rcan(find_ckpt("c27_eq_fullstem_s42"), device),
        "c31_multi_wiener_s42": load_rcan(find_ckpt("c31_multi_wiener_s42"), device),
        "c32_aniso_diff_wiener_s42": load_rcan(find_ckpt("c32_aniso_diff_wiener_s42"), device),
    }

    ext_files = sorted([p for p in (BIOTISR_ROOT / "raw").glob("*.tif") if "Cell_054" not in p.name])
    print(f"  Evaluating {len(ext_files)} de-duplicated BioTISR fields...")

    methods = [
        "All_Black",
        "Widefield_DC",
        "Full9_s42",
        "EqFullStem_Native",
        "EqFullStem_DualOFF",
        "c31_multi_wiener_s42",
        "c32_aniso_diff_wiener_s42",
    ]
    rows_by_method: Dict[str, List[dict]] = {k: [] for k in methods}

    for idx_e, p in enumerate(ext_files):
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(BIOTISR_ROOT / "gt" / p.name)))
        h2, w2 = gt.shape
        cell_num = p.stem.split("_")[1] if "_" in p.stem else ""
        in_c20_44 = cell_num not in C19_CELLS
        in_sorted_44 = idx_e >= 10

        raw01 = norm_raw_01(raw)
        wf_9ch = align_raw_stack_to_size(raw01, h2, w2)
        wf_dc = wf_9ch.mean(axis=0)

        preds = {
            "All_Black": np.zeros_like(gt, dtype=np.float32),
            "Widefield_DC": wf_dc.astype(np.float32),
            "Full9_s42": tiled_infer(models["Full9_s42"], wf_9ch, device),
            "EqFullStem_Native": tiled_infer(models["EqFullStem_s42"], compute_eq_blind_demod_gated_9ch(raw)[0], device),
            "EqFullStem_DualOFF": tiled_infer(models["EqFullStem_s42"], compute_blind_demod_gated_9ch(raw01, gate_low=-10.0, gate_span=1e-6)[0], device),
            "c31_multi_wiener_s42": tiled_infer(models["c31_multi_wiener_s42"], compute_multi_wiener_9ch(raw), device),
            "c32_aniso_diff_wiener_s42": tiled_infer(models["c32_aniso_diff_wiener_s42"], compute_aniso_diff_wiener_9ch(raw), device),
        }

        for mname, pr in preds.items():
            met = scale_invariant_metrics(pr, gt)
            rows_by_method[mname].append({
                "file": p.name,
                "in_c20_44": in_c20_44,
                "in_sorted_44": in_sorted_44,
                **met,
            })

    summary = {}
    for split_name, pred_fn in [
        ("all_54", lambda r: True),
        ("c20_44", lambda r: r["in_c20_44"]),
        ("sorted_44", lambda r: r["in_sorted_44"]),
    ]:
        summary[split_name] = {}
        print(f"\n=== BioTISR {split_name} ===")
        for mname in methods:
            sub = [r for r in rows_by_method[mname] if pred_fn(r)]
            agg = {
                k: round(float(np.mean([r[k] for r in sub])), 4)
                for k in ("raw_psnr", "raw_ssim", "pearson_r", "fg_pearson_r", "pnorm_ssim", "hf_band_corr")
            }
            summary[split_name][mname] = agg
            print(
                f"  {mname:26s}: rawPSNR={agg['raw_psnr']:6.3f} | Pearson_r={agg['pearson_r']:.4f} | "
                f"FG_r={agg['fg_pearson_r']:.4f} | pnormSSIM={agg['pnorm_ssim']:.4f} | HF_corr={agg['hf_band_corr']:.4f}"
            )

    out_p = OUT_DIR / "c34_external_biotisr_scale_inv.json"
    out_p.write_text(json.dumps({"summary": summary, "rows": rows_by_method}, indent=2), encoding="utf-8")
    print(f"\nDONE Blocker 1. Saved {out_p}")


if __name__ == "__main__":
    main()
