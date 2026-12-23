"""C26 Representative Visual & Spectral Comparison Figure:
Side-by-side ROI crops + radial FFT power spectra (highlighting 0.22-0.34 SIM band) for:
  - Row 1 (Success case): CCPs_Cell_050_level_04 (+3.24 dB for FullStem vs Full9)
  - Row 2 (Honest failure case): Microtubules_Cell_048_level_04 (-1.91 dB for FullStem vs Full9)
All panels use FIXED global display range [0, vmax] (no per-panel rescaling, NO GT affine alignment).
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio as psnr
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.optical_metrics import compute_radial_power_spectrum
from Task4.PI_sLSSIM.audit_c24_3_demod import classical_sim_suite
from Task4.PI_sLSSIM.audit_external import ev
from Task4.PI_sLSSIM.c25_demod_stem import compute_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import (
    align_raw_stack_to_size,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
)

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c26_oe_visual"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)

    def load_rid(rid: int):
        p = PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
        return ev.load_entry_model(p, device)

    m17, c17 = load_rid(17)    # Full9
    m125, _ = load_rid(125)    # FullStem
    m131, _ = load_rid(131)    # NoGate
    m133, _ = load_rid(133)    # Two-stage SIM_Demod -> RCAN

    samples = [
        ("CCPs_Cell_050_level_04.tif", "CCPs_Cell_050 (Success)"),
        ("Microtubules_Cell_048_level_04.tif", "MT_Cell_048 (Honest Failure)"),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(17.5, 6.2))
    val_root = PROJECT_ROOT / "datasets" / "Task4" / "val"

    for row_i, (fname, row_title) in enumerate(samples):
        rp = val_root / "raw" / fname
        gp = val_root / "gt" / fname
        kind = fname.split("_")[0]

        gt = load_grayscale_2d(gp)
        raw_norm = load_raw_sim_stack(rp, expected_frames=9)
        raw_al = align_raw_stack_to_size(raw_norm, 1004, 1004)

        p_f9 = infer_tiled_raised_cosine(m17, raw_al, device=device, psf_sigma_px=c17["psf_sigma"], input_mode="full9", frame_equalize=False)
        f_gated, _ = compute_blind_demod_gated_9ch(raw_norm)
        p_stem = infer_tiled_raised_cosine(m125, f_gated, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)
        f_ungated, _ = compute_blind_demod_gated_9ch(raw_norm, gate_low=-1.0, gate_span=1e-6)
        p_ng = infer_tiled_raised_cosine(m131, f_ungated, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)

        outs_cls, _ = classical_sim_suite(tifffile.imread(rp), kind, cutoff_hr=0.19, wiener_w=0.18)
        rep9_sim = np.repeat(np.clip(outs_cls["sim_demod"], 0.0, 1.0).astype(np.float32)[None, ...], 9, axis=0)
        p_2s = infer_tiled_raised_cosine(m133, rep9_sim, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)

        # Pick brightest 128x128 ROI
        coarse = ndi.uniform_filter(gt, 96)
        cy, cx = np.unravel_index(coarse[128:-128, 128:-128].argmax(), coarse[128:-128, 128:-128].shape)
        cy += 128; cx += 128
        sl = (slice(cy - 64, cy + 64), slice(cx - 64, cx + 64))
        vmax = max(0.30, min(1.0, float(np.percentile(gt[sl], 99.8)) * 1.1))

        panels = [
            ("Reference GT", gt),
            (f"Full9 r17\n{psnr(gt, p_f9, data_range=1.0):.2f} dB", p_f9),
            (f"FullStem r125\n{psnr(gt, p_stem, data_range=1.0):.2f} dB", p_stem),
            (f"NoGate r131\n{psnr(gt, p_ng, data_range=1.0):.2f} dB", p_ng),
            (f"SIM->RCAN r133\n{psnr(gt, p_2s, data_range=1.0):.2f} dB", p_2s),
        ]
        for col_j, (title, img) in enumerate(panels):
            ax = axes[row_i, col_j]
            ax.imshow(img[sl], cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=9)
            if col_j == 0:
                ax.set_ylabel(f"{row_title}\nvmax={vmax:.2f} (raw)", fontsize=9)

        # Col 5: Radial Power Spectrum (highlighting 0.22-0.34 SIM super-resolution band)
        ax_sp = axes[row_i, 5]
        for lab, img, col in [
            ("GT", gt, "black"),
            ("Full9", p_f9, "#7f7f7f"),
            ("FullStem", p_stem, "#1f77b4"),
            ("NoGate", p_ng, "#2ca02c"),
            ("SIM->RCAN", p_2s, "#d62728"),
        ]:
            freqs, psd = compute_radial_power_spectrum(img)
            ax_sp.plot(freqs, np.log10(np.maximum(psd, 1e-12)), label=lab, color=col, lw=1.4)
        ax_sp.axvspan(0.22, 0.34, color="#ffddaa", alpha=0.35, label="0.22-0.34 SIM band")
        ax_sp.set_xlim(0.05, 0.42)
        ax_sp.set_xlabel("Spatial Freq (cyc/HR px)", fontsize=8)
        ax_sp.set_ylabel("log10 Radial PSD", fontsize=8)
        ax_sp.set_title("Radial Power Spectrum", fontsize=9)
        ax_sp.grid(alpha=0.25)
        if row_i == 0:
            ax_sp.legend(fontsize=6.5, loc="upper right")

    fig.suptitle("C26 Representative Visual & Spectral Comparison (Fixed Global Scale, No GT Affine Alignment)", fontsize=11)
    fig.tight_layout()
    out_p = OUT_DIR / "c26_representative_visual_comparison.png"
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    print("FIGURE", out_p.relative_to(PROJECT_ROOT).as_posix(), flush=True)


if __name__ == "__main__":
    main()
