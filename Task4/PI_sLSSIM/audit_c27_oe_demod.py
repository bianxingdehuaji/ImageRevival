"""C27 OE read-only Audit 3: sim_demod_generic fairness on ER (why 26.95 dB?).

CPU-only diagnostic. Estimates the true raw carrier via FFT, prints the
blind-refined carrier/coherence/phi0 for one field per structure, and evaluates
the classical Wiener demod output (pre-RCAN) against GT to isolate whether the
low ER PSNR comes from (a) carrier mismatch, (b) low modulation depth vs the
fixed z_mod=0.35 assumption, (c) normalization, or (d) genuine structure hardness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Task4.PI_sLSSIM.c25_demod_stem import (
    DEFAULT_CARRIERS_CYC_PER_HR,
    _blind_estimate_direction,
)
from Task3.sim_physics import build_circular_otf
from Task4.PI_sLSSIM.run_c27_biosr4 import BIOSR4_ROOT, sim_demod_generic, norm_gt_01, compute_psnr_ssim


def fft_carrier_estimate(raw: np.ndarray) -> list:
    """Estimate the dominant raw carrier (cycles/px) per direction from FFT of
    the mean of the 3-phase group (the SIM modulation creates sidebands)."""
    raw_3x3 = raw.astype(np.float64).reshape(3, 3, *raw.shape[1:])
    out = []
    for d in range(3):
        img = raw_3x3[d].mean(axis=0)
        img = img - img.mean()
        F = np.fft.fftshift(np.fft.fft2(img))
        mag = np.abs(F)
        h, w = img.shape
        cy, cx = np.unravel_index(np.argmax(mag), (h, w))
        # exclude DC (center)
        r = np.hypot(cy - h / 2, cx - w / 2)
        ky = (cy - h / 2) / h
        kx = (cx - w / 2) / w
        out.append((round(ky, 4), round(kx, 4), round(float(r), 2)))
    return out


def main():
    val_raw = BIOSR4_ROOT / "val" / "raw"
    val_gt = BIOSR4_ROOT / "val" / "gt"

    print("DEFAULT_CARRIERS_CYC_PER_HR (cycles/HRpx):")
    for k in DEFAULT_CARRIERS_CYC_PER_HR:
        print(f"  {k[0]:.5f}, {k[1]:.5f}   |k|={np.hypot(k[0], k[1]):.5f}")

    for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
        p = sorted(val_raw.glob(f"{struct}_*.tif"))[0]
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(val_gt / p.name)))
        h_lr, w_lr = raw.shape[1], raw.shape[2]
        h2, w2 = h_lr * 2, w_lr * 2

        raw_3x3 = raw.astype(np.float64).reshape(3, 3, h_lr, w_lr)
        dc_lr = raw_3x3.mean(axis=1)
        ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
        ac_lr = (raw_3x3 * ph_vec).mean(axis=1) * 2.0

        otf0 = build_circular_otf(h2, w2, cutoff_ratio=0.19).astype(np.float64)

        print(f"\n=== {struct} ({p.name}) raw={raw.shape} ===")
        print(f"  raw FFT carrier peaks (cyc/px, |k|): {fft_carrier_estimate(raw)}")
        print("  blind-refined per direction (k_cyc_hr |k|, coherence, phi0_deg):")
        for d in range(3):
            k, phi0, coh = _blind_estimate_direction(
                dc_lr[d], ac_lr[d], DEFAULT_CARRIERS_CYC_PER_HR[d], otf0, refine_carrier=True
            )
            print(f"    dir{d}: k=({k[0]:.5f},{k[1]:.5f}) |k|={np.hypot(k[0],k[1]):.5f} "
                  f"coh={coh:.4f} phi0={np.degrees(phi0):.1f}")

        # AC modulation depth estimate: mean|AC|/mean DC (a proxy for physical m)
        m_proxy = float(np.mean(np.abs(ac_lr)) / (np.mean(dc_lr) + 1e-8))
        print(f"  AC/DC modulation proxy (mean|AC|/meanDC) = {m_proxy:.4f}")

        # Classical demod output (pre-RCAN) PSNR vs GT
        rec = sim_demod_generic(raw, cutoff_hr=0.19, wiener_w=0.18)
        # rec is (H2, W2) in [0,1]; GT is (1004,1004) in [0,1]
        if rec.shape != gt.shape:
            print(f"  [shape mismatch] rec={rec.shape} gt={gt.shape}")
        psnr, ssim = compute_psnr_ssim(rec, gt)
        print(f"  sim_demod_generic raw PSNR={psnr:.3f} SSIM={ssim:.4f} (pre-RCAN)")


if __name__ == "__main__":
    main()
