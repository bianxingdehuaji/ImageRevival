"""
C28 P0-3 Part 1: Frozen 2x2 External BioTISR 54 (All 54 / Holdout 44 / Dev 10) Diagnostic.

Evaluates {EqFullStem r140, FullStem r139} x {eq_on, eq_off} x {gate_on, gate_off}
with ZERO training, quantifying whether direction equalization amplifies background noise
on low-SNR external BioTISR fields and separating equalization vs gating effects.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.c25_demod_stem import (
    compute_blind_demod_gated_9ch,
    compute_eq_blind_demod_gated_9ch,
)
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import compute_psnr_ssim, norm_gt_01, norm_raw_01, tiled_infer

BIOTISR_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr"
CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
OUT_JSON = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c28_p0_3_ext_2x2.json"


def load_ckpt_by_prefix(prefix: str, device: torch.device) -> PIDLsLSSIM_RCAN:
    cands = sorted(CKPT_DIR.glob(f"{prefix}_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No checkpoint matching {prefix}_*.pth")
    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    sd = torch.load(str(cands[0]), map_location=device, weights_only=False)
    model.load_state_dict(sd["model_state_dict"])
    model.eval()
    return model


def build_feat(raw_u16: np.ndarray, eq_on: bool, gate_on: bool) -> np.ndarray:
    gate_low = 0.05 if gate_on else -1e6
    gate_span = 0.20 if gate_on else 1e-6
    if eq_on:
        feat, _ = compute_eq_blind_demod_gated_9ch(raw_u16.astype(np.float32), gate_low=gate_low, gate_span=gate_span)
    else:
        feat, _ = compute_blind_demod_gated_9ch(norm_raw_01(raw_u16), gate_low=gate_low, gate_span=gate_span)
    return feat


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        "EqFullStem_r140": load_ckpt_by_prefix("c27_eq_fullstem_s42", device),
        "FullStem_r139": load_ckpt_by_prefix("c27_fullstem_s42", device),
    }

    raw_dir = BIOTISR_ROOT / "raw"
    gt_dir = BIOTISR_ROOT / "gt"
    files = sorted([p for p in raw_dir.glob("*.tif") if "Cell_054" not in p.name])

    # Precompute 4 feature sets per file once to avoid redundant FFTs
    results = {}
    for eq_on in (True, False):
        for gate_on in (True, False):
            cond_name = f"eq={'ON' if eq_on else 'OFF'}__gate={'ON' if gate_on else 'OFF'}"
            scores = {mname: {"all": [], "hold44": [], "dev10": []} for mname in models}
            for idx, p in enumerate(files):
                gt_p = gt_dir / p.name
                if not gt_p.exists():
                    continue
                raw = tifffile.imread(str(p))
                gt = norm_gt_01(tifffile.imread(str(gt_p)))
                feat = build_feat(raw, eq_on=eq_on, gate_on=gate_on)
                for mname, model in models.items():
                    pred = tiled_infer(model, feat, device)
                    psnr, _ = compute_psnr_ssim(pred, gt)
                    scores[mname]["all"].append(psnr)
                    if idx < 10:
                        scores[mname]["dev10"].append(psnr)
                    else:
                        scores[mname]["hold44"].append(psnr)
            for mname in models:
                key = f"{mname}__{cond_name}"
                results[key] = {
                    "all_54": round(float(np.mean(scores[mname]["all"])), 5),
                    "holdout_44": round(float(np.mean(scores[mname]["hold44"])), 5),
                    "dev_10": round(float(np.mean(scores[mname]["dev10"])), 5),
                }
                print(f"  {key:46s} | All54={results[key]['all_54']:.4f} | Hold44={results[key]['holdout_44']:.4f} | Dev10={results[key]['dev_10']:.4f}")

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("C28_P0_3_EXT_2X2_COMPLETE")


if __name__ == "__main__":
    main()
