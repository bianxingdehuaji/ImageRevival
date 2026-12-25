"""
Optical Physical Metrics, Zero-Widefield-Leakage Causal Grating Benchmark,
and Cross-Microscope 2x2 Diagnostic Suite (Task4 / PI-sLSSIM).

ZERO new training; uses frozen C27 checkpoints (Run 136-144) on RTX 4060 GPU:
  Part A: C24-4 zero-widefield-leakage 24 grating pairs for Full9, DFCAN-1x, FullStem, EqFullStem (3-seed)
          + saves causal_grating_recovery.png
  Part B: Microtubules (8 BioSR-4 val) & val_stress (snr_low, snr_very_low) 2x2 root-cause dissection
          on EqFullStem (eq ON/OFF x gate ON/OFF)
  Part C: BioTISR 44 holdout complete absolute PSNR & SSIM for Full9, SIM_Demod->RCAN, and 8-cell 2x2
          + saves biotisr_2x2_visual_fft.png
  Part D: Optical physical metrics on BioSR-4 (34 val fields): SQUIRREL RSE/RSP, FWHM (px), SR-band FRC
"""

from __future__ import annotations

import json
import sys
import zlib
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

from Task4.optical_metrics import (
    compute_fwhm_from_profile,
    compute_squirrel_rse_and_r2,
    find_representative_filament_profiles,
    sample_profile_1d,
)
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    CARRIERS_CYC_PER_HR,
    HR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    make_family_a_oob_pair,
)
from Task4.PI_sLSSIM.c25_demod_stem import (
    compute_blind_demod_gated_9ch,
    compute_eq_blind_demod_gated_9ch,
)
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c26_dfcan_1x import DFCAN1x
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    compute_psnr_ssim,
    make_psf_channel,
    norm_gt_01,
    norm_raw_01,
    sim_demod_generic,
    tiled_infer,
)

CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
BIOSR4_VAL = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val"
STRESS_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "val_stress"
BIOTISR_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "weekly_report_1225"
OUT_JSON = OUT_DIR / "weekly_report_suppl_summary.json"


def load_model(prefix: str, device: torch.device, is_dfcan: bool = False) -> torch.nn.Module:
    cands = sorted(CKPT_DIR.glob(f"{prefix}_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No checkpoint matching {prefix}_*.pth")
    if is_dfcan:
        m = DFCAN1x(in_channels=10, out_channels=1).to(device)
    else:
        m = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    sd = torch.load(str(cands[0]), map_location=device, weights_only=False)
    m.load_state_dict(sd["model_state_dict"])
    m.eval()
    return m


@torch.no_grad()
def infer_256(model: torch.nn.Module, feat_9ch: np.ndarray, device: torch.device) -> np.ndarray:
    psf = make_psf_channel(HR_SIZE, HR_SIZE)
    inp = np.concatenate([feat_9ch, psf], axis=0)[None, ...]
    t_in = torch.from_numpy(inp).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(t_in)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
    return np.clip(pred[0, 0].float().cpu().numpy(), 0.0, 1.0)


def build_stem_feat(raw_u16: np.ndarray, eq_on: bool, gate_on: bool, known_k=None) -> np.ndarray:
    gate_low = 0.05 if gate_on else -1e6
    gate_span = 0.20 if gate_on else 1e-6
    if eq_on:
        feat, _ = compute_eq_blind_demod_gated_9ch(
            raw_u16.astype(np.float32), gate_low=gate_low, gate_span=gate_span, known_carriers_cyc_hr=known_k
        )
    else:
        feat, _ = compute_blind_demod_gated_9ch(
            norm_raw_01(raw_u16), gate_low=gate_low, gate_span=gate_span, known_carriers_cyc_hr=known_k
        )
    return feat


def sr_band_frc(pred: np.ndarray, gt: np.ndarray, f_lo: float = 0.22, f_hi: float = 0.34) -> float:
    """Mean Fourier Ring Correlation in the super-resolution band [f_lo, f_hi] cyc/HR px."""
    h, w = gt.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fp = np.fft.fft2((pred.astype(np.float64) - pred.mean()) * win)
    fg = np.fft.fft2((gt.astype(np.float64) - gt.mean()) * win)
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    mask = (rr >= f_lo) & (rr <= f_hi)
    num = np.real(np.sum(fp[mask] * np.conj(fg[mask])))
    den = np.sqrt(np.sum(np.abs(fp[mask]) ** 2) * np.sum(np.abs(fg[mask]) ** 2)) + 1e-12
    return float(num / den)


def log_fft_2d(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = np.fft.fftshift(np.fft.fft2((img.astype(np.float64) - img.mean()) * win))
    return np.log10(np.abs(f) + 1e-3)


# ==============================================================================
# PART A: C24-4 Causal Grating Pairs + Figure
# ==============================================================================
def run_part_a(device: torch.device) -> dict:
    print("=== PART A: C24-4 Zero-Widefield-Leakage 24 Causal Grating Pairs ===")
    models = {
        "DL_sLSSIM_Full9_s42": (load_model("c27_full9_s42", device), "raw"),
        "DFCAN_1x_s42": (load_model("c27_dfcan_1x_s42", device, is_dfcan=True), "raw"),
        "FullStem_s42": (load_model("c27_fullstem_s42", device), "fullstem"),
        "EqFullStem_s42": (load_model("c27_eq_fullstem_s42", device), "eq_fullstem"),
        "EqFullStem_s123": (load_model("c27_eq_fullstem_s123", device), "eq_fullstem"),
        "EqFullStem_s2026": (load_model("c27_eq_fullstem_s2026", device), "eq_fullstem"),
    }
    otf = build_sim_otf(HR_SIZE)
    photons = 900.0
    out = {}
    vis_cache = {}

    for mname, (model, mode) in models.items():
        hits = 0
        margins = []
        for idx in range(24):
            seed = zlib.crc32(f"famA_{idx}_{photons}".encode("utf-8")) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            phases_0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
            obj1, obj2, roi_mask, _ = make_family_a_oob_pair(idx)
            r1, _ = forward_sim_stack(obj1, otf, phases_0, photons=photons, rng=rng)
            r2, _ = forward_sim_stack(obj2, otf, phases_0, photons=photons, rng=rng)

            def _pred(r_3x3):
                raw9 = r_3x3.reshape(9, r_3x3.shape[2], r_3x3.shape[3]).astype(np.float32)
                if mode == "raw":
                    feat = align_raw_stack_to_size(norm_raw_01(raw9), HR_SIZE, HR_SIZE)
                elif mode == "fullstem":
                    feat = build_stem_feat(raw9, eq_on=False, gate_on=True, known_k=CARRIERS_CYC_PER_HR)
                else:
                    feat = build_stem_feat(raw9, eq_on=True, gate_on=True, known_k=CARRIERS_CYC_PER_HR)
                return infer_256(model, feat, device)

            p1, p2 = _pred(r1), _pred(r2)
            sc = cross_pair_score(p1, p2, obj1, obj2, roi_mask)
            margin = float(sc["margin"]) if isinstance(sc, dict) else float(sc[0] if isinstance(sc, (tuple, list)) else sc)
            margins.append(margin)
            if margin > 0.0:
                hits += 1

            if idx == 0 and mname in ("DL_sLSSIM_Full9_s42", "DFCAN_1x_s42", "EqFullStem_s42"):
                if "gt" not in vis_cache:
                    wf1 = align_raw_stack_to_size(norm_raw_01(r1.reshape(9, 128, 128)), HR_SIZE, HR_SIZE).mean(axis=0)
                    wf2 = align_raw_stack_to_size(norm_raw_01(r2.reshape(9, 128, 128)), HR_SIZE, HR_SIZE).mean(axis=0)
                    vis_cache["gt"] = (obj1, obj2)
                    vis_cache["wf"] = (wf1, wf2)
                vis_cache[mname] = (p1, p2)

        out[mname] = {"hits": hits, "total": 24, "mean_margin": round(float(np.mean(margins)), 5)}
        print(f"  {mname:22s}: {hits:2d}/24 (mean_margin={out[mname]['mean_margin']:+.5f})")

    # Plot Figure 3: Causal Grating Recovery Comparison (Pair #0, center 96x96 crop + 2D FFT)
    fig, axes = plt.subplots(2, 5, figsize=(18.5, 7.6), dpi=150)
    sl = (slice(80, 176), slice(80, 176))
    cols = [
        ("GT (Out-of-Band Grating)", vis_cache["gt"]),
        ("Widefield DC (Identical)", vis_cache["wf"]),
        (f"DL-sLSSIM Full9 ({out['DL_sLSSIM_Full9_s42']['hits']}/24)", vis_cache["DL_sLSSIM_Full9_s42"]),
        (f"DFCAN-1x ({out['DFCAN_1x_s42']['hits']}/24)", vis_cache["DFCAN_1x_s42"]),
        (f"EqFullStem ({out['EqFullStem_s42']['hits']}/24)", vis_cache["EqFullStem_s42"]),
    ]
    for c_idx, (title, (im_a, im_b)) in enumerate(cols):
        axes[0, c_idx].imshow(im_a[sl], cmap="magma", vmin=0.0, vmax=0.95)
        axes[0, c_idx].set_title(title, fontsize=10.5, fontweight="bold")
        axes[0, c_idx].axis("off")
        axes[1, c_idx].imshow(im_b[sl], cmap="magma", vmin=0.0, vmax=0.95)
        axes[1, c_idx].axis("off")
        if c_idx == 0:
            axes[0, 0].text(-12, 48, "Object A\n(Dir 0)", va="center", ha="right", fontsize=10, fontweight="bold")
            axes[1, 0].text(-12, 48, "Object B\n(Dir 1)", va="center", ha="right", fontsize=10, fontweight="bold")
    fig.suptitle(
        "Zero-Widefield-Leakage Causal Grating Test (f0 = 0.235 > OTF cutoff 0.210, 900 photons, 96x96 Center ROI)",
        fontsize=12.5, y=0.98,
    )
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / "causal_grating_recovery.png"
    fig.savefig(str(fig_path), bbox_inches="tight")
    plt.close(fig)
    print(f"  SAVED {fig_path}")
    return out


# ==============================================================================
# PART B: Microtubules & Low-SNR Root-Cause Dissection
# ==============================================================================
def run_part_b(device: torch.device) -> dict:
    print("\n=== PART B: Microtubules & Low-SNR Root-Cause Dissection (EqFullStem r140 frozen 2x2) ===")
    m_eq = load_model("c27_eq_fullstem_s42", device)
    datasets = {
        "BioSR4_Microtubules": (sorted((BIOSR4_VAL / "raw").glob("Microtubules_*.tif")), BIOSR4_VAL / "gt"),
        "val_stress_snr_low": (sorted((STRESS_ROOT / "snr_low" / "raw").glob("*.tif")), STRESS_ROOT / "snr_low" / "gt"),
        "val_stress_snr_very_low": (sorted((STRESS_ROOT / "snr_very_low" / "raw").glob("*.tif")), STRESS_ROOT / "snr_very_low" / "gt"),
    }
    out = {}
    for dname, (files, gt_dir) in datasets.items():
        out[dname] = {}
        print(f"  [{dname}] (n={len(files)}):")
        for eq_on in (True, False):
            for gate_on in (True, False):
                ckey = f"eq={'ON' if eq_on else 'OFF'}_gate={'ON' if gate_on else 'OFF'}"
                ps, ss = [], []
                for p in files:
                    raw = tifffile.imread(str(p))
                    gt = norm_gt_01(tifffile.imread(str(gt_dir / p.name)))
                    feat = build_stem_feat(raw, eq_on=eq_on, gate_on=gate_on)
                    pred = tiled_infer(m_eq, feat, device)
                    pv, sv = compute_psnr_ssim(pred, gt)
                    ps.append(pv)
                    ss.append(sv)
                out[dname][ckey] = {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4)}
                print(f"    {ckey:18s}: PSNR={out[dname][ckey]['psnr']:.3f} dB | SSIM={out[dname][ckey]['ssim']:.4f}")
    return out


# ==============================================================================
# PART C: BioTISR 44 Holdout Complete PSNR & SSIM + 2x2 Visual/FFT Figure
# ==============================================================================
def run_part_c(device: torch.device) -> dict:
    print("\n=== PART C: BioTISR 44 Holdout Complete PSNR & SSIM + 2x2 Visual/FFT Figure ===")
    m_f9 = load_model("c27_full9_s42", device)
    m_sd = load_model("c27_sim_demod_rcan_s42", device)
    m_eq = load_model("c27_eq_fullstem_s42", device)
    m_fs = load_model("c27_fullstem_s42", device)

    raw_dir = BIOTISR_ROOT / "raw"
    gt_dir = BIOTISR_ROOT / "gt"
    files = sorted([p for p in raw_dir.glob("*.tif") if "Cell_054" not in p.name])
    hold44 = files[10:]

    out = {}
    # 1. Full9 and SIM_Demod->RCAN
    for name, model, mode in [("DL_sLSSIM_Full9_s42", m_f9, "raw"), ("SIM_Demod_RCAN_s42", m_sd, "sim_demod")]:
        ps, ss = [], []
        for p in hold44:
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(gt_dir / p.name)))
            if mode == "raw":
                feat = align_raw_stack_to_size(norm_raw_01(raw), raw.shape[1] * 2, raw.shape[2] * 2)
            else:
                rec = sim_demod_generic(raw, cutoff_hr=0.19, wiener_w=0.18, z_mod=0.35)
                feat = np.repeat(rec[None, :, :], 9, axis=0)
            pred = tiled_infer(model, feat, device)
            pv, sv = compute_psnr_ssim(pred, gt)
            ps.append(pv)
            ss.append(sv)
        out[name] = {"holdout_44_psnr": round(float(np.mean(ps)), 4), "holdout_44_ssim": round(float(np.mean(ss)), 4)}
        print(f"  {name:34s}: Hold44 PSNR={out[name]['holdout_44_psnr']:.4f} | SSIM={out[name]['holdout_44_ssim']:.4f}")

    # 2. 8-cell 2x2 probe + capture representative holdout field #0 for visual/FFT plot
    vis_preds = {}
    rep_file = hold44[0]
    rep_gt = norm_gt_01(tifffile.imread(str(gt_dir / rep_file.name)))

    for eq_on in (True, False):
        for gate_on in (True, False):
            ckey = f"eq={'ON' if eq_on else 'OFF'}_gate={'ON' if gate_on else 'OFF'}"
            scores = {"EqFullStem_r140": ([], []), "FullStem_r139": ([], [])}
            for idx, p in enumerate(hold44):
                raw = tifffile.imread(str(p))
                gt = norm_gt_01(tifffile.imread(str(gt_dir / p.name)))
                feat = build_stem_feat(raw, eq_on=eq_on, gate_on=gate_on)
                for mname, model in [("EqFullStem_r140", m_eq), ("FullStem_r139", m_fs)]:
                    pred = tiled_infer(model, feat, device)
                    pv, sv = compute_psnr_ssim(pred, gt)
                    scores[mname][0].append(pv)
                    scores[mname][1].append(sv)
                    if idx == 0 and mname == "EqFullStem_r140":
                        vis_preds[ckey] = (pred, pv, sv)
            for mname in ("EqFullStem_r140", "FullStem_r139"):
                full_key = f"{mname}__{ckey}"
                out[full_key] = {
                    "holdout_44_psnr": round(float(np.mean(scores[mname][0])), 4),
                    "holdout_44_ssim": round(float(np.mean(scores[mname][1])), 4),
                }
                print(f"  {full_key:34s}: Hold44 PSNR={out[full_key]['holdout_44_psnr']:.4f} | SSIM={out[full_key]['holdout_44_ssim']:.4f}")

    # Plot Figure 2: BioTISR 2x2 Visual + 2D Log-FFT Comparison
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.2), dpi=150)
    cy, cx = rep_gt.shape[0] // 2, rep_gt.shape[1] // 2
    sl = (slice(cy - 128, cy + 128), slice(cx - 128, cx + 128))
    panels = [
        (f"GT ({rep_file.stem})", rep_gt, None, None),
        ("eq=ON, gate=ON (Native)", *vis_preds["eq=ON_gate=ON"]),
        ("eq=ON, gate=OFF", *vis_preds["eq=ON_gate=OFF"]),
        ("eq=OFF, gate=ON", *vis_preds["eq=OFF_gate=ON"]),
        ("eq=OFF, gate=OFF", *vis_preds["eq=OFF_gate=OFF"]),
    ]
    for c_idx, (title, img, pv, sv) in enumerate(panels):
        axes[0, c_idx].imshow(img[sl], cmap="magma", vmin=0.0, vmax=1.0)
        sub_t = f"{title}\n{pv:.2f} dB / {sv:.3f}" if pv is not None else title
        axes[0, c_idx].set_title(sub_t, fontsize=10, fontweight="bold")
        axes[0, c_idx].axis("off")

        fft2 = log_fft_2d(img)
        axes[1, c_idx].imshow(fft2, cmap="inferno", vmin=-1.0, vmax=3.5)
        axes[1, c_idx].set_title("2D Log-FFT Spectrum", fontsize=9)
        axes[1, c_idx].axis("off")

    fig.suptitle(
        "External BioTISR Holdout 2x2 Frozen Diagnostic (EqFullStem r140 Weights, 256x256 Center ROI & 2D FFT)",
        fontsize=12.5, y=0.98,
    )
    plt.tight_layout()
    fig_path = OUT_DIR / "biotisr_2x2_visual_fft.png"
    fig.savefig(str(fig_path), bbox_inches="tight")
    plt.close(fig)
    print(f"  SAVED {fig_path}")
    return out


# ==============================================================================
# PART D: Optical Physical Metrics (SQUIRREL RSE/RSP, FWHM, SR-Band FRC) on BioSR-4
# ==============================================================================
def run_part_d(device: torch.device) -> dict:
    print("\n=== PART D: Optical Physical Metrics on BioSR-4 (34 val fields) ===")
    models = {
        "DL_sLSSIM_Full9_s42": (load_model("c27_full9_s42", device), "raw"),
        "SIM_Demod_RCAN_s42": (load_model("c27_sim_demod_rcan_s42", device), "sim_demod"),
        "EqFullStem_s42": (load_model("c27_eq_fullstem_s42", device), "eq_fullstem"),
    }
    files = sorted((BIOSR4_VAL / "raw").glob("*.tif"))
    out = {}

    for mname, (model, mode) in models.items():
        by_st = {"ALL": [], "CCPs": [], "ER": [], "Factin": [], "Microtubules": []}
        for p in files:
            st = p.name.split("_")[0]
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(BIOSR4_VAL / "gt" / p.name)))
            wf_hr = align_raw_stack_to_size(norm_raw_01(raw), gt.shape[0], gt.shape[1]).mean(axis=0)

            if mode == "raw":
                feat = align_raw_stack_to_size(norm_raw_01(raw), gt.shape[0], gt.shape[1])
            elif mode == "sim_demod":
                rec = sim_demod_generic(raw, cutoff_hr=0.19, wiener_w=0.18, z_mod=0.35)
                feat = np.repeat(rec[None, :, :], 9, axis=0)
            else:
                feat = build_stem_feat(raw, eq_on=True, gate_on=True)

            pred = tiled_infer(model, feat, device)
            rse, r2, _ = compute_squirrel_rse_and_r2(pred, wf_hr, psf_sigma_px=2.0)
            rsp = float(np.sqrt(max(r2, 0.0)))
            frc_sr = sr_band_frc(pred, gt, 0.22, 0.34)

            # Compute median FWHM across representative GT filament/ring profiles
            profs = find_representative_filament_profiles(gt, num_profiles=6)
            fwhms_pred, fwhms_gt = [], []
            for pm in profs:
                fp = compute_fwhm_from_profile(sample_profile_1d(pred, pm["ys"], pm["xs"]), step_px=0.25)
                fg = compute_fwhm_from_profile(sample_profile_1d(gt, pm["ys"], pm["xs"]), step_px=0.25)
                if fp is not None and 1.0 < fp < 15.0:
                    fwhms_pred.append(fp)
                if fg is not None and 1.0 < fg < 15.0:
                    fwhms_gt.append(fg)
            rec_m = {
                "rse": rse,
                "rsp": rsp,
                "frc_sr": frc_sr,
                "fwhm_px": float(np.median(fwhms_pred)) if fwhms_pred else np.nan,
                "gt_fwhm_px": float(np.median(fwhms_gt)) if fwhms_gt else np.nan,
            }
            by_st["ALL"].append(rec_m)
            by_st[st].append(rec_m)

        out[mname] = {}
        print(f"  [{mname}]")
        for k, rows in by_st.items():
            fwhm_vals = [r["fwhm_px"] for r in rows if not np.isnan(r["fwhm_px"])]
            gt_fwhm_vals = [r["gt_fwhm_px"] for r in rows if not np.isnan(r["gt_fwhm_px"])]
            out[mname][k] = {
                "rse": round(float(np.mean([r["rse"] for r in rows])), 4),
                "rsp": round(float(np.mean([r["rsp"] for r in rows])), 4),
                "frc_sr_022_034": round(float(np.mean([r["frc_sr"] for r in rows])), 4),
                "fwhm_px": round(float(np.mean(fwhm_vals)), 3) if fwhm_vals else None,
                "gt_fwhm_px": round(float(np.mean(gt_fwhm_vals)), 3) if gt_fwhm_vals else None,
            }
            print(f"    {k:13s}: RSE={out[mname][k]['rse']:.4f} | RSP={out[mname][k]['rsp']:.4f} | "
                  f"FRC_SR={out[mname][k]['frc_sr_022_034']:.4f} | FWHM={out[mname][k]['fwhm_px']} px (GT {out[mname][k]['gt_fwhm_px']} px)")
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "part_a_causal_grating": run_part_a(device),
        "part_b_mt_lowsnr_rootcause": run_part_b(device),
        "part_c_biotisr_44_complete": run_part_c(device),
        "part_d_optical_metrics": run_part_d(device),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nALL_WEEKLY_REPORT_SUPPL_COMPLETE -> {OUT_JSON}")


if __name__ == "__main__":
    main()
