"""
C28 P1 (G4): C24-4 Zero-Widefield-Leakage Causal Pairs & val_stress 4-Split Evaluation.

Evaluates:
  1. C24-4 Family A (24 out-of-band grating pairs) & Family B1 (sub-diffraction 2.8-4.0 px
     line pairs, 20% dip threshold) on C27 EqFullStem (3-seed: s42, s123, s2026) and
     C27 FullStem (s42) for direct comparison.
  2. datasets/Task4/val_stress/{snr_low, snr_very_low, mie_scattering, zernike_aberration}
     on EqFullStem (3-seed) vs SIM_Demod->RCAN (3-seed).
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    CARRIERS_CYC_PER_HR,
    HR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    linepair_dip_delta,
    make_family_a_oob_pair,
    make_family_b_linepair,
)
from Task4.PI_sLSSIM.c25_demod_stem import (
    compute_blind_demod_gated_9ch,
    compute_eq_blind_demod_gated_9ch,
)
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    compute_psnr_ssim,
    make_psf_channel,
    norm_gt_01,
    norm_raw_01,
    sim_demod_generic,
    tiled_infer,
)

CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
STRESS_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "val_stress"
OUT_JSON = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c28_p1_causal_stress.json"


def load_model(prefix: str, device: torch.device) -> PIDLsLSSIM_RCAN:
    cands = sorted(CKPT_DIR.glob(f"{prefix}_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No checkpoint matching {prefix}_*.pth")
    m = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    sd = torch.load(str(cands[0]), map_location=device, weights_only=False)
    m.load_state_dict(sd["model_state_dict"])
    m.eval()
    return m


@torch.no_grad()
def infer_256(model: PIDLsLSSIM_RCAN, feat_9ch: np.ndarray, device: torch.device) -> np.ndarray:
    psf = make_psf_channel(HR_SIZE, HR_SIZE)
    inp = np.concatenate([feat_9ch, psf], axis=0)[None, ...]
    t_in = torch.from_numpy(inp).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(t_in)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
    return np.clip(pred[0, 0].float().cpu().numpy(), 0.0, 1.0)


def eval_c24_4(model: PIDLsLSSIM_RCAN, arm: str, device: torch.device, photons: float = 900.0) -> dict:
    otf = build_sim_otf(HR_SIZE)

    def run_stack(raw_3x3: np.ndarray) -> np.ndarray:
        raw9 = raw_3x3.reshape(9, raw_3x3.shape[2], raw_3x3.shape[3]).astype(np.float32)
        if arm == "eq_fullstem":
            feat, _ = compute_eq_blind_demod_gated_9ch(raw9, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
        else:
            feat, _ = compute_blind_demod_gated_9ch(norm_raw_01(raw9), known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
        return infer_256(model, feat, device)

    # Family A: 24 out-of-band grating pairs
    fam_a_hits = 0
    fam_a_margins = []
    for idx in range(24):
        seed = zlib.crc32(f"famA_{idx}_{photons}".encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        phases_0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
        obj1, obj2, roi_mask, _ = make_family_a_oob_pair(idx)
        r1, _ = forward_sim_stack(obj1, otf, phases_0, photons=photons, rng=rng)
        r2, _ = forward_sim_stack(obj2, otf, phases_0, photons=photons, rng=rng)
        p1, p2 = run_stack(r1), run_stack(r2)
        sc = cross_pair_score(p1, p2, obj1, obj2, roi_mask)
        margin = float(sc["margin"]) if isinstance(sc, dict) else float(sc[0] if isinstance(sc, (tuple, list)) else sc)
        fam_a_margins.append(margin)
        if margin > 0.0:
            fam_a_hits += 1

    # Family B1: 24 moment-matched sub-diffraction line pairs (2.8..4.0 px)
    b1_hits = 0
    b1_total = 24
    for idx in range(b1_total):
        seed = zlib.crc32(f"famB1_{idx}_{photons}".encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        phases_0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
        obj_s, obj_d, _, meta = make_family_b_linepair(idx)
        r_s, _ = forward_sim_stack(obj_s, otf, phases_0, photons=photons, rng=rng)
        r_d, _ = forward_sim_stack(obj_d, otf, phases_0, photons=photons, rng=rng)
        pred_s, pred_d = run_stack(r_s), run_stack(r_d)
        dip = linepair_dip_delta(pred_s, pred_d, meta)
        dip_val = float(dip["dip_double"]) if isinstance(dip, dict) else float(dip[0] if isinstance(dip, (tuple, list)) else dip)
        if dip_val >= 0.20:
            b1_hits += 1

    return {
        "fam_a_hits": fam_a_hits,
        "fam_a_total": 24,
        "fam_a_mean_margin": round(float(np.mean(fam_a_margins)), 6),
        "fam_b1_hits": b1_hits,
        "fam_b1_total": b1_total,
    }


def eval_val_stress(models_eq: list[PIDLsLSSIM_RCAN], models_sd: list[PIDLsLSSIM_RCAN], device: torch.device) -> dict:
    splits = ["snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"]
    out = {}
    for sp in splits:
        sp_dir = STRESS_ROOT / sp
        if not sp_dir.exists():
            continue
        raws = sorted((sp_dir / "raw").glob("*.tif"))
        eq_psnrs, sd_psnrs = [], []
        for p in raws:
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(sp_dir / "gt" / p.name)))
            feat_eq, _ = compute_eq_blind_demod_gated_9ch(raw.astype(np.float32))
            rec_sd = sim_demod_generic(raw, cutoff_hr=0.19, wiener_w=0.18, z_mod=0.35)
            feat_sd = np.repeat(rec_sd[None, :, :], 9, axis=0)

            p_eq = np.mean([compute_psnr_ssim(tiled_infer(m, feat_eq, device), gt)[0] for m in models_eq])
            p_sd = np.mean([compute_psnr_ssim(tiled_infer(m, feat_sd, device), gt)[0] for m in models_sd])
            eq_psnrs.append(float(p_eq))
            sd_psnrs.append(float(p_sd))
        out[sp] = {
            "n_fields": len(raws),
            "eq_fullstem_3seed_psnr": round(float(np.mean(eq_psnrs)), 4),
            "sim_demod_rcan_3seed_psnr": round(float(np.mean(sd_psnrs)), 4),
            "delta_eq_minus_sd": round(float(np.mean(eq_psnrs) - np.mean(sd_psnrs)), 4),
        }
        print(f"  [val_stress:{sp:18s}] EqFullStem={out[sp]['eq_fullstem_3seed_psnr']:.3f} | "
              f"SIM_Demod->RCAN={out[sp]['sim_demod_rcan_3seed_psnr']:.3f} | delta={out[sp]['delta_eq_minus_sd']:+.3f}")
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eq_models = [load_model(f"c27_eq_fullstem_s{s}", device) for s in (42, 123, 2026)]
    sd_models = [load_model(f"c27_sim_demod_rcan_s{s}", device) for s in (42, 123, 2026)]
    fs_model = load_model("c27_fullstem_s42", device)

    print("=== C28 P1: C24-4 Causal Pairs (900 photons) ===")
    c24_res = {
        "FullStem_s42": eval_c24_4(fs_model, "fullstem", device),
        "EqFullStem_s42": eval_c24_4(eq_models[0], "eq_fullstem", device),
        "EqFullStem_s123": eval_c24_4(eq_models[1], "eq_fullstem", device),
        "EqFullStem_s2026": eval_c24_4(eq_models[2], "eq_fullstem", device),
    }
    for k, v in c24_res.items():
        print(f"  {k:18s}: FamA={v['fam_a_hits']}/{v['fam_a_total']} (margin={v['fam_a_mean_margin']:+.5f}) | "
              f"FamB1={v['fam_b1_hits']}/{v['fam_b1_total']}")

    print("\n=== C28 P1: val_stress 4-Split Evaluation (3-seed mean) ===")
    stress_res = eval_val_stress(eq_models, sd_models, device)

    OUT_JSON.write_text(json.dumps({"c24_4": c24_res, "val_stress": stress_res}, indent=2), encoding="utf-8")
    print("C28_P1_CAUSAL_STRESS_COMPLETE")


if __name__ == "__main__":
    main()
