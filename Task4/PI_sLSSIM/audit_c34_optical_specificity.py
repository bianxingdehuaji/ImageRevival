"""C34 OE Blocker 2: Optical Phase-Specificity Counterfactuals (Fit-Free, Matched-DC, Frozen Weights).

Addresses Reviewer OE_readiness_audit §3.1 & §5.2:
  Distinguishes true sub-diffraction phase recovery from mere orientation detection using
  3 fit-free (zero GT fitting!) counterfactual tests on locked BioSR-4 weights:
    - Test 2A (same_orient_phase_shift): Identical orientation & frequency (0.25 cyc/HR px),
      differing ONLY in spatial object phase (0 vs pi), matched DC.
    - Test 2B (off_axis_angle): Out-of-band gratings rotated +/-15 deg off the 3 illumination axes
      (inside shifted SIM passband |f - k_d| < 0.21), matched DC.
    - Test 2C (phase_order_corrupted): Exact same matched-DC out-of-band pairs, but with the
      3 phase frames permuted [0, 1, 2] -> [0, 2, 1] (preserving exact DC, flipping AC beat).
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path
from typing import Dict, List

import numpy as np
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
    forward_sim_stack,
    make_family_a_oob_pair,
)
from Task4.PI_sLSSIM.c25_demod_stem import compute_blind_demod_gated_9ch, compute_eq_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c27_biosr4 import make_psf_channel, norm_raw_01
from Task4.PI_sLSSIM.run_c31_broadnet import compute_multi_wiener_9ch
from Task4.PI_sLSSIM.run_c32_suite import compute_aniso_diff_wiener_9ch

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c34_oe_blockers"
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


def match_dc_pair(o1: np.ndarray, o2: np.ndarray, otf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project out widefield passband difference so noiseless DC(o1) == DC(o2) to machine precision."""
    diff_wf = np.fft.ifft2(np.fft.fft2(o1 - o2) * (otf > 1e-6)).real
    m1 = o1 - 0.5 * diff_wf
    m2 = o2 + 0.5 * diff_wf
    shift = max(0.0, -float(min(m1.min(), m2.min())) + 0.02)
    m1 = m1 + shift
    m2 = m2 + shift
    mx = max(float(m1.max()), float(m2.max()), 1e-8)
    return (m1 / mx).astype(np.float32), (m2 / mx).astype(np.float32)


def fit_free_score(p1: np.ndarray, p2: np.ndarray, o1: np.ndarray, o2: np.ndarray, mask: np.ndarray) -> dict:
    """Strictly fit-free inner-product margin & difference cosine (zero GT fitting!)."""
    dp = (p1 - p2)[mask].astype(np.float64)
    do = (o1 - o2)[mask].astype(np.float64)
    do_norm2 = float(np.sum(do * do)) + 1e-12
    dp_norm = float(np.sqrt(np.sum(dp * dp))) + 1e-12
    raw_margin = float(np.sum(dp * do) / do_norm2)
    cosine = float(np.sum(dp * do) / (dp_norm * np.sqrt(do_norm2)))
    return {"hit": int(raw_margin > 0), "raw_margin": round(raw_margin, 6), "cosine": round(cosine, 6)}


def make_same_orient_phase_pair(idx: int, otf: np.ndarray):
    """Test 2A: Same orientation & frequency, differing ONLY in spatial phase (0 vs pi)."""
    yy, xx = np.indices((HR_SIZE, HR_SIZE), dtype=np.float64)
    cy, cx = HR_SIZE / 2.0, HR_SIZE / 2.0
    env = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 48.0 ** 2))
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (60.0 ** 2)

    d = idx % 3
    freq = 0.245 + 0.01 * ((idx // 3) % 4)
    ang = float(np.arctan2(CARRIERS_CYC_PER_HR[d, 0], CARRIERS_CYC_PER_HR[d, 1]))
    ky, kx = freq * np.sin(ang), freq * np.cos(ang)
    g1 = 0.5 + 0.45 * env * np.cos(2.0 * np.pi * (ky * yy + kx * xx))
    g2 = 0.5 + 0.45 * env * np.cos(2.0 * np.pi * (ky * yy + kx * xx) + np.pi)
    o1, o2 = match_dc_pair(g1, g2, otf)
    return o1, o2, mask


def make_off_axis_pair(idx: int, otf: np.ndarray):
    """Test 2B: Out-of-band gratings rotated +/-15 deg off the 3 illumination axes."""
    yy, xx = np.indices((HR_SIZE, HR_SIZE), dtype=np.float64)
    cy, cx = HR_SIZE / 2.0, HR_SIZE / 2.0
    env = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 48.0 ** 2))
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (60.0 ** 2)

    d1 = idx % 3
    d2 = (d1 + 1) % 3
    freq = 0.245 + 0.01 * ((idx // 3) % 4)
    off_rad = np.deg2rad(15.0 if (idx % 2 == 0) else -15.0)
    a1 = float(np.arctan2(CARRIERS_CYC_PER_HR[d1, 0], CARRIERS_CYC_PER_HR[d1, 1])) + off_rad
    a2 = float(np.arctan2(CARRIERS_CYC_PER_HR[d2, 0], CARRIERS_CYC_PER_HR[d2, 1])) + off_rad
    g1 = 0.5 + 0.45 * env * np.cos(2.0 * np.pi * (freq * np.sin(a1) * yy + freq * np.cos(a1) * xx))
    g2 = 0.5 + 0.45 * env * np.cos(2.0 * np.pi * (freq * np.sin(a2) * yy + freq * np.cos(a2) * xx))
    o1, o2 = match_dc_pair(g1, g2, otf)
    return o1, o2, mask


def build_input(mode: str, r9: np.ndarray) -> np.ndarray:
    if mode == "full9":
        return align_raw_stack_to_size(norm_raw_01(r9), HR_SIZE, HR_SIZE)
    elif mode == "fullstem":
        return compute_blind_demod_gated_9ch(norm_raw_01(r9), known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)[0]
    elif mode == "eq_fullstem":
        return compute_eq_blind_demod_gated_9ch(r9, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)[0]
    elif mode == "multi_wiener":
        return compute_multi_wiener_9ch(r9, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
    elif mode == "aniso_diff_wiener":
        return compute_aniso_diff_wiener_9ch(r9, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
    raise ValueError(mode)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C34 Blocker 2] Optical phase-specificity counterfactuals on {device}")

    otf = build_sim_otf(HR_SIZE)
    psf256 = make_psf_channel(HR_SIZE, HR_SIZE)

    model_specs = [
        ("Full9_s42", "full9", find_ckpt("c27_full9_s42")),
        ("FullStem_s42", "fullstem", find_ckpt("c27_fullstem_s42")),
        ("EqFullStem_s42", "eq_fullstem", find_ckpt("c27_eq_fullstem_s42")),
        ("c31_multi_wiener_s42", "multi_wiener", find_ckpt("c31_multi_wiener_s42")),
        ("c32_aniso_diff_wiener_s42", "aniso_diff_wiener", find_ckpt("c32_aniso_diff_wiener_s42")),
    ]
    loaded = [(name, mode, load_rcan(p, device)) for name, mode, p in model_specs]

    # Pre-generate 12 pairs for each of the 3 counterfactual suites (fast, deterministic)
    suites = {}
    for test_name in ("same_orient_phase_shift", "off_axis_angle", "phase_order_corrupted"):
        pairs = []
        for idx_p in range(12):
            sd_crc = zlib.crc32(f"c34_{test_name}_{idx_p}_900".encode("utf-8")) & 0xFFFFFFFF
            rg = np.random.default_rng(sd_crc)
            ph0 = rg.uniform(0.0, 2.0 * np.pi, size=3)
            if test_name == "same_orient_phase_shift":
                o1, o2, mask = make_same_orient_phase_pair(idx_p, otf)
            elif test_name == "off_axis_angle":
                o1, o2, mask = make_off_axis_pair(idx_p, otf)
            else:
                o1_raw, o2_raw, mask, _ = make_family_a_oob_pair(idx_p)
                o1, o2 = match_dc_pair(o1_raw, o2_raw, otf)

            r1, _ = forward_sim_stack(o1, otf, ph0, photons=900.0, rng=rg)
            r2, _ = forward_sim_stack(o2, otf, ph0, photons=900.0, rng=rg)
            if test_name == "phase_order_corrupted":
                # Permute 3 phase frames [0, 1, 2] -> [0, 2, 1]: exact same DC, flipped AC beat!
                r1 = r1[:, [0, 2, 1], :, :]
                r2 = r2[:, [0, 2, 1], :, :]
            pairs.append((o1, o2, mask, r1.reshape(9, 128, 128).astype(np.float32), r2.reshape(9, 128, 128).astype(np.float32)))
        suites[test_name] = pairs

    results = {}
    for test_name, pairs in suites.items():
        results[test_name] = {}
        print(f"\n=== Test: {test_name} (n=12, fit-free, matched-DC) ===")
        for name, mode, model in loaded:
            rows = []
            for o1, o2, mask, r1, r2 in pairs:
                def _infer(r9):
                    ft = build_input(mode, r9)
                    t_in = torch.from_numpy(np.concatenate([ft, psf256], axis=0)[None, ...]).to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pr = model(t_in)
                    return np.clip(pr[0, 0].float().cpu().numpy(), 0.0, 1.0)

                sc = fit_free_score(_infer(r1), _infer(r2), o1, o2, mask)
                rows.append(sc)
            hits = sum(r["hit"] for r in rows)
            mean_m = float(np.mean([r["raw_margin"] for r in rows]))
            mean_c = float(np.mean([r["cosine"] for r in rows]))
            results[test_name][name] = {
                "hits": hits, "n": len(rows),
                "mean_raw_margin": round(mean_m, 6),
                "mean_cosine": round(mean_c, 6),
                "rows": rows,
            }
            print(f"  {name:26s}: hits={hits:2d}/12 | raw_margin={mean_m:+.6f} | cosine={mean_c:+.4f}")

    out_p = OUT_DIR / "c34_optical_specificity.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE Blocker 2. Saved {out_p}")


if __name__ == "__main__":
    main()
