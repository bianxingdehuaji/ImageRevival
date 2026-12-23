"""
C28 P2: 4-Structure Representative Visual + Residual + Radial Spectral Profile Figure.

Plots 4 structures side-by-side (2 winning: CCPs, ER; 2 honest failure/tie: F-actin, Microtubules):
  Columns: GT | SIM_Demod->RCAN (s42) | EqFullStem (s42) | |EqFullStem - GT| Residual | Radial PSD (0.22-0.34 SR band)
Fixed global [0, 1] display range, headless Agg backend, saved under output/Task4/PI_sLSSIM/c28_oe_visual/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.c25_demod_stem import compute_eq_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    compute_psnr_ssim,
    norm_gt_01,
    sim_demod_generic,
    tiled_infer,
)

BIOSR4_VAL = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val"
CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
OUT_FIG = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c28_oe_visual" / "c28_4struct_visual_spectral.png"


def load_model(prefix: str, device: torch.device) -> PIDLsLSSIM_RCAN:
    cands = sorted(CKPT_DIR.glob(f"{prefix}_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    m = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    sd = torch.load(str(cands[0]), map_location=device, weights_only=False)
    m.load_state_dict(sd["model_state_dict"])
    m.eval()
    return m


def radial_psd(img: np.ndarray, n_bins: int = 80):
    f = np.abs(np.fft.fft2(img.astype(np.float64) - img.mean())) ** 2
    fy = np.fft.fftfreq(img.shape[0])
    fx = np.fft.fftfreq(img.shape[1])
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0.0, 0.40, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        m = (rr >= edges[i]) & (rr < edges[i + 1])
        prof[i] = np.mean(f[m]) if m.any() else 1e-12
    return centers, np.log10(np.maximum(prof, 1e-12))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_eq = load_model("c27_eq_fullstem_s42", device)
    m_sd = load_model("c27_sim_demod_rcan_s42", device)

    # 2 winning (CCPs, ER) + 2 honest tie/failure (F-actin, Microtubules)
    picks = [
        ("CCPs (Win)", "CCPs_Cell_047_level_04.tif"),
        ("ER (Win)", "ER_Cell_059_level_04.tif"),
        ("F-actin (Tie)", "Factin_Cell_044_level_04.tif"),
        ("Microtubules (Loss)", "Microtubules_Cell_048_level_04.tif"),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(20, 15.5), dpi=150)
    for r_idx, (label, fname) in enumerate(picks):
        raw = tifffile.imread(str(BIOSR4_VAL / "raw" / fname))
        gt = norm_gt_01(tifffile.imread(str(BIOSR4_VAL / "gt" / fname)))

        feat_eq, _ = compute_eq_blind_demod_gated_9ch(raw.astype(np.float32))
        pred_eq = tiled_infer(m_eq, feat_eq, device)
        rec_sd = sim_demod_generic(raw, cutoff_hr=0.19, wiener_w=0.18, z_mod=0.35)
        pred_sd = tiled_infer(m_sd, np.repeat(rec_sd[None, :, :], 9, axis=0), device)

        p_eq, s_eq = compute_psnr_ssim(pred_eq, gt)
        p_sd, s_sd = compute_psnr_ssim(pred_sd, gt)

        # Center 256x256 crop for crisp visual inspection
        cy, cx = gt.shape[0] // 2, gt.shape[1] // 2
        sl = (slice(cy - 128, cy + 128), slice(cx - 128, cx + 128))
        res_eq = np.abs(pred_eq - gt)

        axes[r_idx, 0].imshow(gt[sl], cmap="magma", vmin=0.0, vmax=1.0)
        axes[r_idx, 0].set_title(f"{label}\nGT ({fname.split('_')[1]}_{fname.split('_')[2]})", fontsize=10)
        axes[r_idx, 1].imshow(pred_sd[sl], cmap="magma", vmin=0.0, vmax=1.0)
        axes[r_idx, 1].set_title(f"SIM_Demod->RCAN\n{p_sd:.2f} dB / {s_sd:.3f}", fontsize=10)
        axes[r_idx, 2].imshow(pred_eq[sl], cmap="magma", vmin=0.0, vmax=1.0)
        axes[r_idx, 2].set_title(f"EqFullStem (C27)\n{p_eq:.2f} dB / {s_eq:.3f}", fontsize=10)
        axes[r_idx, 3].imshow(res_eq[sl], cmap="viridis", vmin=0.0, vmax=0.35)
        axes[r_idx, 3].set_title(f"|EqFullStem - GT|\n(max=0.35 fixed)", fontsize=10)

        for c in range(4):
            axes[r_idx, c].axis("off")

        f_gt, psd_gt = radial_psd(gt)
        _, psd_sd = radial_psd(pred_sd)
        _, psd_eq = radial_psd(pred_eq)
        ax_s = axes[r_idx, 4]
        ax_s.plot(f_gt, psd_gt, "k-", lw=1.5, label="GT")
        ax_s.plot(f_gt, psd_sd, "b--", lw=1.3, label="SIM_Demod->RCAN")
        ax_s.plot(f_gt, psd_eq, "r-", lw=1.3, label="EqFullStem")
        ax_s.axvspan(0.22, 0.34, color="gold", alpha=0.22, label="SR band (0.22-0.34)")
        ax_s.set_xlabel("Spatial Freq (cyc/HR px)", fontsize=8)
        ax_s.set_ylabel("log10 Radial PSD", fontsize=8)
        ax_s.grid(True, alpha=0.3)
        if r_idx == 0:
            ax_s.legend(fontsize=7, loc="upper right")

    fig.suptitle(
        "C28 BioSR-4 Representative Comparison (Global [0,1] Display, Non-Affine Raw PSNR/SSIM, 256x256 Center Crop)",
        fontsize=13,
        y=0.995,
    )
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT_FIG), bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {OUT_FIG}")


if __name__ == "__main__":
    main()
