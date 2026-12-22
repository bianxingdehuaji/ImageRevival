"""C24-3: Classical linear SIM demodulation vs matched-pipeline DC Wiener baseline
and energy-matched phase/sign negative controls on BioSR Task4 val (level_04) and
separated train calibration SNR sweep (level_02, level_05, level_08).

Strict rules:
- ZERO validation GT fitting: OTF cutoff, registration offset, and Wiener regularization
  are fixed from the separated train calibration subset (or blind raw frames).
- Carrier vector (ky, kx) and initial stripe phase phi_0 are estimated BLINDLY from the
  raw 9 frames alone (via C0-C1 OTF-overlap cross-correlation without reading GT!).
- Evaluates DC-only Wiener vs DC+AC Wiener vs Wrong-Phase AC vs Wrong-Sign AC under the
  exact same OTF, apodization, and registration pipeline, alongside frozen RCAN full9 & DC3.
"""
from pathlib import Path
import argparse
import json
import sqlite3
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from skimage.metrics import structural_similarity
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.audit_external import ev, sites, profiles, detect, splits

DATA_ROOT = PROJECT_ROOT / "datasets" / "Task4"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c24_3_demod"

# Canonical carrier search centers (cycles per 1004-px FOV, verified on train level_08 only)
CANONICAL_CARRIERS = {
    "CCPs": np.array([[181.0, 16.0], [104.0, -148.0], [-77.0, -165.0]], dtype=np.float64),
    "Microtubules": np.array([[176.0, 16.0], [102.0, -144.0], [-75.0, -160.0]], dtype=np.float64),
}
# Sub-pixel detector-to-GT grid registration calibrated solely on train split (see Task4/phase_audit.py)
TRAIN_XY_SHIFT = {
    "CCPs": (0.70385683536, 0.76088881191),
    "Microtubules": (0.56910283336, 0.57104575598),
}


def affine_align_to_ref(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Linear gain + offset alignment for scale-invariant PSNR/SSIM comparison of classical linear SIM
    against BioSR min-max normalized reference GT. (Note: affine scaling does NOT alter peak positions,
    20% dip-ratio hits, or Fourier phase correlations!).
    """
    pm, rm = float(pred.mean()), float(ref.mean())
    pvar = float(np.mean((pred - pm) ** 2))
    if pvar < 1e-12:
        return np.full_like(ref, rm, dtype=np.float32)
    gain = float(np.mean((pred - pm) * (ref - rm))) / pvar
    bias = rm - gain * pm
    return np.clip(gain * pred + bias, 0.0, 1.0).astype(np.float32)


def blind_calibrate_direction(
    dc_lr: np.ndarray,
    ac_lr: np.ndarray,
    k_init_yx: np.ndarray,
    otf_hr: np.ndarray,
) -> tuple[np.ndarray, complex, float]:
    """Blindly estimate sub-pixel carrier q=(ky, kx) [cycles / 1004 HR px] and complex modulation
    factor (m/2)*exp(i*phi0) by correlating shifted sideband C_+1(k + q) with C_0(k) inside their
    dual-OTF overlap region (Gustafsson / Wicker cross-correlation phase-of-peak). Uses ZERO GT.
    """
    h_lr, w_lr = dc_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    # Refine carrier frequency via spatial product of AC_d with high-pass DC
    obj_hp = dc_lr - ndi.gaussian_filter(dc_lr, 5.0)
    win_lr = np.outer(np.hanning(h_lr), np.hanning(w_lr))
    prod = (ac_lr * obj_hp) * win_lr
    y_idx = np.arange(h_lr, dtype=np.float64)
    x_idx = np.arange(w_lr, dtype=np.float64)

    # Vectorized 2D local DFT grid around k_init_yx (step = 0.05 cycles/FOV, +/- 2.0 cycles)
    deltas = np.linspace(-2.0, 2.0, 81)
    ky_cand = k_init_yx[0] + deltas
    kx_cand = k_init_yx[1] + deltas
    ey_mat = np.exp(-2j * np.pi * ky_cand[:, None] * y_idx[None, :] / float(h_lr))
    ex_mat = np.exp(-2j * np.pi * kx_cand[None, :] * x_idx[:, None] / float(w_lr))
    surf = np.abs(ey_mat @ prod @ ex_mat)
    iy, ix = np.unravel_index(surf.argmax(), surf.shape)
    q_yx = np.array([ky_cand[iy], kx_cand[ix]], dtype=np.float64)

    # Upsample DC and complex sideband c_plus = mean_p(I_p * exp(-i 2pi p/3)) to 1004x1004
    # For I_p = O * [1 + m cos(2pi q·r + phi0 + 2pi p/3)] * PSF:
    # mean_p(I_p * exp(-i 2pi p/3)) = (m/2) exp(+i phi0) [ (O exp(+i 2pi q·r)) * PSF ]
    # In Fourier space: C_plus(k) = (m/2) exp(+i phi0) OTF(k) O(k - q).
    # Shifting C_plus by -q gives: C_plus(k + q) = (m/2) exp(+i phi0) OTF(k + q) O(k).
    # Meanwhile C_0(k) = OTF(k) O(k).
    # Therefore in the overlap region: OTF(k + q) * C_0(k) * conj(OTF(k)) vs OTF(k) * C_plus(k + q)
    # directly identifies z_mod = (m/2) exp(+i phi0) via Wicker weighted inner product!
    dc_hr = fourier_upsample_2x(dc_lr.astype(np.float32))
    ac_re_hr = fourier_upsample_2x(ac_lr.real.astype(np.float32))
    ac_im_hr = fourier_upsample_2x(ac_lr.imag.astype(np.float32))
    c_plus_spatial = (ac_re_hr + 1j * ac_im_hr) * 0.5  # since ac_lr was 2 * mean(...)

    yy, xx = np.indices((h2, w2), dtype=np.float64)
    # Shift spectrum F(k + q) corresponds to multiplying spatial domain by exp(-i 2pi q·r / N)
    ramp_minus = np.exp(-2j * np.pi * (q_yx[0] * yy / h2 + q_yx[1] * xx / w2))
    c0_spec = np.fft.fft2(dc_hr)
    c_plus_shifted = np.fft.fft2(c_plus_spatial * ramp_minus)

    otf_spatial = np.fft.ifft2(otf_hr)
    otf_shifted = np.abs(np.fft.fft2(otf_spatial * ramp_minus))

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rad = np.hypot(fy[:, None], fx[None, :])
    # Exclude extreme low-freq DC background (< 0.03) where out-of-focus haze breaks modulation ratio
    overlap = (otf_hr > 0.08) & (otf_shifted > 0.08) & (rad >= 0.035)

    ref_term = otf_shifted[overlap] * c0_spec[overlap]
    obs_term = otf_hr[overlap] * c_plus_shifted[overlap]
    denom = float(np.vdot(ref_term, ref_term).real)
    cross = complex(np.vdot(ref_term, obs_term))
    z_mod = cross / max(denom, 1e-12)
    overlap_corr = float(np.abs(cross) / max(np.sqrt(denom * float(np.vdot(obs_term, obs_term).real)), 1e-12))

    # Bound modulation depth m = 2*|z_mod| to a physically valid range [0.08, 0.95]
    m_est = float(np.clip(2.0 * np.abs(z_mod), 0.08, 0.95))
    phi0 = float(np.angle(z_mod))
    return q_yx, 0.5 * m_est * np.exp(1j * phi0), overlap_corr


def classical_sim_suite(
    raw_u16: np.ndarray,
    kind: str,
    cutoff_hr: float = 0.21,
    wiener_w: float = 0.12,
) -> tuple[dict[str, np.ndarray], dict]:
    """Reconstruct 4 matched classical linear baselines on 1004x1004 grid:
    - wf_wiener:       DC-only generalized Wiener deconvolution (0th order only)
    - sim_demod:       DC + blind-calibrated 1st-order AC sidebands (+/-1)
    - sim_wrong_phase: DC + AC sidebands rotated by +120 deg (exact same power/noise)
    - sim_wrong_sign:  DC + AC sidebands shifted to opposite side (-q instead of +q)
    """
    raw = raw_u16.astype(np.float64).reshape(3, 3, 502, 502)
    # Subtract dark pedestal (1st percentile) and equalize per-direction mean gain blindly
    pedestal = float(np.percentile(raw, 1.0))
    raw_net = np.maximum(raw - pedestal, 0.0)
    dir_means = raw_net.mean(axis=(1, 2, 3), keepdims=True)
    raw_eq = raw_net * (float(raw_net.mean()) / np.maximum(dir_means, 1e-6))

    h2, w2 = 1004, 1004
    otf0 = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_spatial = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    phases = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    dc_all = raw_eq.mean(axis=1)  # [3, 502, 502]
    ac_all = (raw_eq * phases).mean(axis=1) * 2.0  # [3, 502, 502]

    num_wf = np.zeros((h2, w2), dtype=np.complex128)
    den_wf = np.zeros((h2, w2), dtype=np.float64)

    num_sim = np.zeros((h2, w2), dtype=np.complex128)
    num_wphase = np.zeros((h2, w2), dtype=np.complex128)
    num_wsign = np.zeros((h2, w2), dtype=np.complex128)
    den_sim = np.zeros((h2, w2), dtype=np.float64)

    cal_info = []
    k_inits = CANONICAL_CARRIERS[kind]

    for d in range(3):
        q_yx, z_mod, ov_corr = blind_calibrate_direction(dc_all[d], ac_all[d], k_inits[d], otf0)
        cal_info.append({
            "q_yx": q_yx.round(3).tolist(),
            "m_est": round(float(2.0 * abs(z_mod)), 4),
            "phi_deg": round(float(np.degrees(np.angle(z_mod))), 2),
            "overlap_corr": round(ov_corr, 4),
        })

        dc_hr = fourier_upsample_2x(dc_all[d].astype(np.float32))
        c0 = np.fft.fft2(dc_hr)

        ac_re = fourier_upsample_2x(ac_all[d].real.astype(np.float32))
        ac_im = fourier_upsample_2x(ac_all[d].imag.astype(np.float32))
        c_plus_sp = (ac_re + 1j * ac_im) * 0.5
        c_minus_sp = np.conj(c_plus_sp)

        # Normalize by estimated complex modulation factor z_mod = (m/2)*exp(i phi0)
        # Weight sideband by blind overlap SNR (m_est^2 / 4) so noisy sidebands don't blow up!
        # Let effective sideband transfer H_+1(k) = z_mod * OTF(k + q).
        # Matched Wiener filter: sum_m conj(H_m(k)) * C_m_shifted(k) / (sum_m |H_m(k)|^2 + w^2)
        ramp_p = np.exp(-2j * np.pi * (q_yx[0] * yy / h2 + q_yx[1] * xx / w2))
        ramp_m = np.conj(ramp_p)

        cp_shift = np.fft.fft2(c_plus_sp * ramp_p)
        cm_shift = np.fft.fft2(c_minus_sp * ramp_m)

        otf_p = np.abs(np.fft.fft2(otf_spatial * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_spatial * ramp_m))

        hp_eff = z_mod * otf_p
        hm_eff = np.conj(z_mod) * otf_m

        # Accumulate 0th order
        num_wf += otf0 * c0
        den_wf += otf0 ** 2

        num_sim += otf0 * c0 + np.conj(hp_eff) * cp_shift + np.conj(hm_eff) * cm_shift
        den_sim += otf0 ** 2 + np.abs(hp_eff) ** 2 + np.abs(hm_eff) ** 2

        # Control 1: Wrong phase (+120 deg phase error on sidebands, exact same denominator & power)
        rot = np.exp(1j * 2.0 * np.pi / 3.0)
        num_wphase += otf0 * c0 + np.conj(hp_eff) * (cp_shift * rot) + np.conj(hm_eff) * (cm_shift * np.conj(rot))

        # Control 2: Wrong shift sign (shift C_+1 by +q instead of -q)
        cp_wrong = np.fft.fft2(c_plus_sp * ramp_m)
        cm_wrong = np.fft.fft2(c_minus_sp * ramp_p)
        num_wsign += otf0 * c0 + np.conj(z_mod * otf_m) * cp_wrong + np.conj(np.conj(z_mod) * otf_p) * cm_wrong

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    frad = np.hypot(fy[:, None], fx[None, :])
    apod_wf = np.clip(1.0 - 0.5 * (frad / (cutoff_hr * 1.15)), 0.0, 1.0)
    apod_wf[frad > cutoff_hr * 1.15] = 0.0

    max_sim = cutoff_hr * 1.95
    apod_sim = np.clip(1.0 - 0.55 * (frad / max_sim), 0.0, 1.0)
    apod_sim[frad > max_sim] = 0.0

    # Apply train-calibrated subpixel grid shift (detector center -> HR grid alignment)
    dx, dy = TRAIN_XY_SHIFT[kind]
    shift_mat = np.float32([[1, 0, -dx], [0, 1, -dy]])

    def finish(num: np.ndarray, den: np.ndarray, apod: np.ndarray) -> np.ndarray:
        img = np.fft.ifft2((num / (den + wiener_w ** 2)) * apod).real.astype(np.float32)
        img = np.maximum(img, 0.0)
        img = cv2.warpAffine(img, shift_mat, (w2, h2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        p999 = float(np.percentile(img, 99.95))
        if p999 > 1e-8:
            img = img / p999
        return np.clip(img, 0.0, 1.5).astype(np.float32)

    outs = {
        "wf_wiener": finish(num_wf, den_wf, apod_wf),
        "sim_demod": finish(num_sim, den_sim, apod_sim),
        "sim_wrong_phase": finish(num_wphase, den_sim, apod_sim),
        "sim_wrong_sign": finish(num_wsign, den_sim, apod_sim),
    }
    return outs, {"directions": cal_info}


def select_hyperparams_on_train() -> dict:
    """Select (cutoff_hr, wiener_w) strictly on 6 train calibration cells (level_05)
    by maximizing high-band (0.15-0.32) Fourier correlation of sim_demod with train GT.
    """
    train_samples = []
    for kind in ("CCPs", "Microtubules"):
        files = sorted((DATA_ROOT / "train" / "raw").glob(f"{kind}_*_level_05.tif"))
        for f in files[::20][:2]:
            train_samples.append((kind, tifffile.imread(f), ev.load_grayscale_2d(DATA_ROOT / "train" / "gt" / f.name)))

    win = np.outer(np.hanning(1004), np.hanning(1004))
    freq = np.fft.fftfreq(1004)
    rad = np.hypot(freq[:, None], freq[None, :])
    band = (rad >= 0.15) & (rad < 0.32)

    best_score = -1e9
    best_cfg = (0.21, 0.12)
    for cutoff in (0.19, 0.21, 0.23):
        for w in (0.08, 0.12, 0.18):
            scores = []
            for kind, raw_u16, gt in train_samples:
                outs, _ = classical_sim_suite(raw_u16, kind, cutoff_hr=cutoff, wiener_w=w)
                pred_al = affine_align_to_ref(outs["sim_demod"], gt)
                sp = np.fft.fft2((pred_al - pred_al.mean()) * win)[band]
                tg = np.fft.fft2((gt - gt.mean()) * win)[band]
                corr = float(np.vdot(sp, tg).real / (np.linalg.norm(sp) * np.linalg.norm(tg)))
                psnr_v = float(-10.0 * np.log10(np.mean((pred_al - gt) ** 2)))
                scores.append(corr + 0.02 * psnr_v)
            mean_sc = float(np.mean(scores))
            if mean_sc > best_score:
                best_score = mean_sc
                best_cfg = (cutoff, w)
    return {"cutoff_hr": best_cfg[0], "wiener_w": best_cfg[1], "train_pilot_score": round(best_score, 5)}


def score_prediction(pred_raw: np.ndarray, gt: np.ndarray, is_mt: bool, mt_sites=None) -> dict:
    pred = affine_align_to_ref(pred_raw, gt)
    psnr_v = float(-10.0 * np.log10(np.mean((pred - gt) ** 2)))
    ssim_v = float(structural_similarity(gt, pred, data_range=1.0))

    win = np.outer(np.hanning(len(gt)), np.hanning(len(gt)))
    freq = np.fft.fftfreq(len(gt))
    rad = np.hypot(freq[:, None], freq[None, :])
    sp_full = np.fft.fft2((pred - pred.mean()) * win)
    tg_full = np.fft.fft2((gt - gt.mean()) * win)

    band_corrs = {}
    band_errs = {}
    for bname, (lo, hi) in [("low_05_15", (0.05, 0.15)), ("mid_15_22", (0.15, 0.22)), ("sim_22_34", (0.22, 0.34)), ("c23_15_25", (0.15, 0.25))]:
        m = (rad >= lo) & (rad < hi)
        s_b, t_b = sp_full[m], tg_full[m]
        band_corrs[bname] = round(float(np.vdot(s_b, t_b).real / max(np.linalg.norm(s_b) * np.linalg.norm(t_b), 1e-12)), 5)
        band_errs[bname] = round(float(np.linalg.norm(s_b - t_b) / max(np.linalg.norm(t_b), 1e-12)), 5)

    out = {"psnr_aligned": round(psnr_v, 5), "ssim_aligned": round(ssim_v, 5), "band_corr": band_corrs, "band_err": band_errs}
    if is_mt and mt_sites is not None:
        a_s, b_s = mt_sites
        hit = detect(profiles(pred, a_s), a_s[3] - a_s[2])["hit"]
        fp = splits(profiles(pred, b_s)[:, :17])
        d_gap = a_s[3] - a_s[2]
        out["mt_hits"] = int(hit.sum())
        out["mt_hits_le6"] = int((hit & (d_gap <= 6)).sum())
        out["mt_fp"] = int(fp.sum())
        out["mt_total_pairs"] = int(len(hit))
        out["mt_total_singles"] = int(len(fp))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hp_cfg = select_hyperparams_on_train()
    print("TRAIN_SELECTED_CFG", json.dumps(hp_cfg), flush=True)
    cutoff_hr, wiener_w = hp_cfg["cutoff_hr"], hp_cfg["wiener_w"]

    # Load frozen RCAN seed 42 full9 (run 17) and DC3 (run 122) for direct apples-to-apples reference on val
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    m_full9, c_full9 = ev.load_entry_model(PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=17").fetchone()[0], device)
    m_dc3, c_dc3 = ev.load_entry_model(PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=122").fetchone()[0], device)

    # 1. Evaluate all 16 val fields (level_04)
    val_records = []
    example_vis = {}
    for rp in sorted((DATA_ROOT / "val" / "raw").glob("*.tif")):
        gp = DATA_ROOT / "val" / "gt" / rp.name
        kind = rp.stem.split("_")[0]
        is_mt = kind == "Microtubules"
        raw_u16 = tifffile.imread(rp)
        gt = ev.load_grayscale_2d(gp)
        mt_sites = sites(gt)[:2] if is_mt else None

        outs, cal_info = classical_sim_suite(raw_u16, kind, cutoff_hr=cutoff_hr, wiener_w=wiener_w)

        # Frozen RCAN predictions (run 17 full9 & run 122 dc3)
        raw_norm = ev.load_raw_sim_stack(rp, expected_frames=9)
        raw_al = ev.align_raw_stack_to_size(raw_norm, 1004, 1004)
        outs["rcan_full9_s42"] = ev.infer_tiled_raised_cosine(
            m_full9, raw_al, device=device, psf_sigma_px=c_full9["psf_sigma"], input_mode="full9", frame_equalize=False
        )
        outs["rcan_dc3_s42"] = ev.infer_tiled_raised_cosine(
            m_dc3, raw_al, device=device, psf_sigma_px=c_dc3["psf_sigma"], input_mode="dc3", frame_equalize=False
        )

        scores = {k: score_prediction(im, gt, is_mt, mt_sites) for k, im in outs.items()}
        rec = {"cell": rp.stem, "kind": kind, "cal": cal_info, "scores": scores}
        val_records.append(rec)
        print("VAL_DEMOD", json.dumps(rec), flush=True)

        if rp.stem in ("CCPs_Cell_047_level_04", "Microtubules_Cell_048_level_04"):
            example_vis[kind] = (gt, {k: affine_align_to_ref(im, gt) for k, im in outs.items()})

    # 2. Evaluate SNR sweep across level_02, level_05, level_08 on 8 separated train calibration cells (4 CCP + 4 MT)
    snr_sweep = []
    for kind in ("CCPs", "Microtubules"):
        cells_08 = sorted((DATA_ROOT / "train" / "raw").glob(f"{kind}_*_level_08.tif"))[::12][:4]
        is_mt = kind == "Microtubules"
        for p08 in cells_08:
            gt = ev.load_grayscale_2d(DATA_ROOT / "train" / "gt" / p08.name)
            mt_sites = sites(gt)[:2] if is_mt else None
            for lv in ("level_02", "level_05", "level_08"):
                rp = p08.with_name(p08.name.replace("level_08", lv))
                outs, cal_info = classical_sim_suite(tifffile.imread(rp), kind, cutoff_hr=cutoff_hr, wiener_w=wiener_w)
                sc = {k: score_prediction(outs[k], gt, is_mt, mt_sites) for k in ("wf_wiener", "sim_demod", "sim_wrong_phase")}
                snr_sweep.append({"cell": rp.stem, "kind": kind, "level": lv, "cal": cal_info, "scores": sc})

    # Summarize val
    methods = ["wf_wiener", "sim_demod", "sim_wrong_phase", "sim_wrong_sign", "rcan_full9_s42", "rcan_dc3_s42"]
    val_summary = {}
    for sub_name, filt in [("ALL_16", lambda r: True), ("CCPs_8", lambda r: r["kind"] == "CCPs"), ("MT_8", lambda r: r["kind"] == "Microtubules")]:
        sub = [r for r in val_records if filt(r)]
        tab = {}
        for m in methods:
            psnrs = [r["scores"][m]["psnr_aligned"] for r in sub]
            ssims = [r["scores"][m]["ssim_aligned"] for r in sub]
            c_mid = [r["scores"][m]["band_corr"]["mid_15_22"] for r in sub]
            c_sim = [r["scores"][m]["band_corr"]["sim_22_34"] for r in sub]
            entry = {
                "psnr": round(float(np.mean(psnrs)), 4),
                "ssim": round(float(np.mean(ssims)), 4),
                "corr_15_22": round(float(np.mean(c_mid)), 4),
                "corr_22_34": round(float(np.mean(c_sim)), 4),
            }
            if sub_name == "MT_8":
                entry["mt_hits"] = int(sum(r["scores"][m]["mt_hits"] for r in sub))
                entry["mt_hits_le6"] = int(sum(r["scores"][m]["mt_hits_le6"] for r in sub))
                entry["mt_fp"] = int(sum(r["scores"][m]["mt_fp"] for r in sub))
            tab[m] = entry
        val_summary[sub_name] = tab
        print("VAL_SUMMARY", sub_name, json.dumps(tab), flush=True)

    # Summarize SNR sweep
    sweep_summary = {}
    for kind in ("CCPs", "Microtubules"):
        for lv in ("level_02", "level_05", "level_08"):
            sub = [r for r in snr_sweep if r["kind"] == kind and r["level"] == lv]
            d_psnr = float(np.mean([r["scores"]["sim_demod"]["psnr_aligned"] - r["scores"]["wf_wiener"]["psnr_aligned"] for r in sub]))
            d_c22 = float(np.mean([r["scores"]["sim_demod"]["band_corr"]["sim_22_34"] - r["scores"]["wf_wiener"]["band_corr"]["sim_22_34"] for r in sub]))
            d_wp = float(np.mean([r["scores"]["sim_demod"]["band_corr"]["sim_22_34"] - r["scores"]["sim_wrong_phase"]["band_corr"]["sim_22_34"] for r in sub]))
            ov_med = float(np.median([d["overlap_corr"] for r in sub for d in r["cal"]["directions"]]))
            entry = {
                "delta_psnr_sim_minus_wf": round(d_psnr, 4),
                "delta_corr22_34_sim_minus_wf": round(d_c22, 4),
                "delta_corr22_34_sim_minus_wrongphase": round(d_wp, 4),
                "blind_overlap_corr_med": round(ov_med, 4),
            }
            if kind == "Microtubules":
                entry["wf_hits"] = int(sum(r["scores"]["wf_wiener"]["mt_hits"] for r in sub))
                entry["sim_hits"] = int(sum(r["scores"]["sim_demod"]["mt_hits"] for r in sub))
                entry["wphase_hits"] = int(sum(r["scores"]["sim_wrong_phase"]["mt_hits"] for r in sub))
                entry["wf_fp"] = int(sum(r["scores"]["wf_wiener"]["mt_fp"] for r in sub))
                entry["sim_fp"] = int(sum(r["scores"]["sim_demod"]["mt_fp"] for r in sub))
            sweep_summary[f"{kind}_{lv}"] = entry
            print("SWEEP_SUMMARY", f"{kind}_{lv}", json.dumps(entry), flush=True)

    # Save visual + spectral comparison plot
    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.4))
    for row_i, kind in enumerate(["CCPs", "Microtubules"]):
        gt, ims = example_vis[kind]
        # Pick high-energy 128x128 ROI
        coarse = ndi.uniform_filter(gt, 96)
        cy, cx = np.unravel_index(coarse[128:-128, 128:-128].argmax(), coarse[128:-128, 128:-128].shape)
        cy += 128
        cx += 128
        sl = (slice(cy - 64, cy + 64), slice(cx - 64, cx + 64))
        vmax = max(0.25, float(np.percentile(gt[sl], 99.7)))
        panels = [
            ("WF Wiener (DC)", ims["wf_wiener"][sl]),
            ("SIM Demod (DC+AC)", ims["sim_demod"][sl]),
            ("Wrong-Phase AC", ims["sim_wrong_phase"][sl]),
            ("RCAN Full9 (Run 17)", ims["rcan_full9_s42"][sl]),
            ("BioSR Reference GT", gt[sl]),
        ]
        for col_j, (title, patch) in enumerate(panels):
            ax = axes[row_i, col_j]
            ax.imshow(patch, cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(title, fontsize=10)
            if col_j == 0:
                ax.set_ylabel(f"{kind} (val 04)", fontsize=10)
    fig.suptitle("C24-3: Classical Blind SIM Demodulation vs DC Wiener, Wrong-Phase Control & Frozen RCAN")
    fig.tight_layout()
    fig_path = OUT_DIR / "c24_3_classical_demod_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("FIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"hp_cfg": hp_cfg, "val_summary": val_summary, "sweep_summary": sweep_summary, "val_records": val_records}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
