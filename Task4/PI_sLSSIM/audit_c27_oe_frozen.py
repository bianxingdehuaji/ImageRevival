"""C27 OE read-only frozen inference rerun (Examiner, Audit 2 part 2).

Loads an existing checkpoint and re-runs val + external evaluation WITHOUT
touching the database (no log_sim_run / log_sim_metric calls). Compares the
recomputed PSNR/SSIM against the JSON record for the same tag.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Task4.PI_sLSSIM.run_c27_biosr4 import (
    BIOSR4_ROOT,
    BIOTISR_ROOT,
    CKPT_DIR,
    OUT_JSON_DIR,
    build_model,
    compute_arm_hr_feature,
    compute_psnr_ssim,
    norm_gt_01,
    tiled_infer,
)

torch.backends.cudnn.benchmark = True


def run(tag: str, ckpt_name: str, arm: str, do_ext: bool = True) -> None:
    device = torch.device("cuda")
    ckpt = CKPT_DIR / ckpt_name
    print(f"=== frozen inference {tag} ({ckpt.name}) ===")
    ck = torch.load(str(ckpt), map_location=device, weights_only=False)
    model = build_model(arm).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    # --- BioSR-4 val (34 fields) ---
    val_raw = BIOSR4_ROOT / "val" / "raw"
    val_gt = BIOSR4_ROOT / "val" / "gt"
    rows = []
    for p in sorted(val_raw.glob("*.tif")):
        struct = p.name.split("_")[0]
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(val_gt / p.name)))
        feat = compute_arm_hr_feature(arm, raw)
        if feat.shape[0] == 1:
            feat = np.repeat(feat, 9, axis=0)
        pred = tiled_infer(model, feat, device)
        psnr, ssim = compute_psnr_ssim(pred, gt)
        rows.append({"file": p.name, "struct": struct, "psnr": round(psnr, 5), "ssim": round(ssim, 5)})

    # aggregate
    all_psnr = float(np.mean([r["psnr"] for r in rows]))
    all_ssim = float(np.mean([r["ssim"] for r in rows]))
    print(f"  RECOMPUTED all_34 PSNR={all_psnr:.5f}  SSIM={all_ssim:.5f}")
    for s in ["CCPs", "ER", "Factin", "Microtubules"]:
        sub = [r for r in rows if r["struct"] == s]
        if sub:
            print(f"    {s:13s} n={len(sub):2d} PSNR={np.mean([r['psnr'] for r in sub]):.5f} "
                  f"SSIM={np.mean([r['ssim'] for r in sub]):.5f}")

    # compare with JSON
    jd = json.loads((OUT_JSON_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    jrows = {x["file"]: x for x in jd["biosr4_val_rows"]}
    max_dp = 0.0
    max_ds = 0.0
    for r in rows:
        jr = jrows[r["file"]]
        max_dp = max(max_dp, abs(r["psnr"] - jr["psnr"]))
        max_ds = max(max_ds, abs(r["ssim"] - jr["ssim"]))
    print(f"  vs JSON: max|dPSNR|={max_dp:.4f}  max|dSSIM|={max_ds:.4f}  "
          f"json_all_psnr={jd['biosr4_val_summary']['all_34']['psnr']}")

    # --- external BioTISR 54 (dedup Cell_054) ---
    if do_ext:
        raw_dir = BIOTISR_ROOT / "raw"
        gt_dir = BIOTISR_ROOT / "gt"
        files = sorted([p for p in raw_dir.glob("*.tif") if "Cell_054" not in p.name])
        all_psnrs = []
        for idx, p in enumerate(files):
            gt_p = gt_dir / p.name
            if not gt_p.exists():
                continue
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(gt_p)))
            feat = compute_arm_hr_feature(arm, raw)
            if feat.shape[0] == 1:
                feat = np.repeat(feat, 9, axis=0)
            pred = tiled_infer(model, feat, device)
            psnr, _ = compute_psnr_ssim(pred, gt)
            all_psnrs.append(psnr)
        n = len(all_psnrs)
        all54 = float(np.mean(all_psnrs))
        dev10 = float(np.mean(all_psnrs[:10]))
        hold44 = float(np.mean(all_psnrs[10:]))
        print(f"  RECOMPUTED BioTISR: All54={all54:.5f} Dev10={dev10:.5f} Holdout44={hold44:.5f} (n={n})")
        jext = jd["biotisr_54_summary"]
        print(f"  vs JSON: all_54={jext.get('all_54')} dev_10={jext.get('dev_10')} holdout_44={jext.get('holdout_44')}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "eq42"
    if which == "eq42":
        run("c27_eq_fullstem_s42", "c27_eq_fullstem_s42_20261223_121757.pth", "eq_fullstem")
    elif which == "demod42":
        run("c27_sim_demod_rcan_s42", "c27_sim_demod_rcan_s42_20261223_111406.pth", "sim_demod_rcan")
