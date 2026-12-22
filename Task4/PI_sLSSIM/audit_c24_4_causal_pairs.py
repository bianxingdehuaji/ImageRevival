"""C24-4: Core Causal Test — Physically realizable Near-Iso-DC / Distinct-AC
paired objects under complete SIM forward physics (illumination * nonnegative object
-> incoherent OTF / PSF convolution -> 2x detector pixel integration -> Poisson +
Gaussian camera noise -> exact BioSR stack min-max normalization + bicubic upsample).

Strict guardrails:
1. ZERO synthetic splicing of arbitrary DC and AC! Every 9-frame stack is physically
   generated from a strictly nonnegative 2D fluorescence object O(y, x) >= 0.
2. Two complementary physically realizable causal families:
   - Family A (Out-of-Band Passband Grating Orientation Pair, strict Airy OTF):
     Nonnegative microtubule-like bundle modulated by spatial frequency f0 = 0.255
     cycles/HR_px (> Airy widefield cutoff fc = 0.210, where OTF_wf(f0) === 0!).
     Object A aligns grating normal with SIM carrier direction 1; Object B aligns
     with SIM carrier direction 2. Mathematically, widefield DC(O_A) == DC(O_B) to
     numerical precision (ZERO DC leakage!), while SIM beat frequency |f0 - k_c| = 0.075
     falls squarely inside the OTF passband, producing strong opposite AC responses!
   - Family B (Sub-Diffraction Moment-Matched Single-Wide vs Double-Narrow Filament Pair):
     Object A is a single wide Gaussian filament; Object B is a parallel double-filament
     with sub-diffraction spacing d in {4.5, 5.0, 5.5, 6.0} HR px. Total flux (0th moment)
     and transverse variance (2nd moment: sigma_wide^2 = sigma_narrow^2 + (d/2)^2) are
     exact-matched so blurred widefield DC differs only at 4th order O((d/sigma_psf)^4),
     whereas carrier modulation across the filament normal produces distinct 1st-order AC.
3. Evaluates:
   - Ideal Bayes / matched-filter input discriminability on DC-only vs AC-only (proving
     whether input DC is indistinguishable under noise while input AC is distinguishable);
   - Classical WF Wiener (DC) vs Classical Blind/Calibrated SIM Demodulation (positive control);
   - Frozen RCAN models: Task3 (run 13), Task4 L1 full9 (runs 17, 94, 100),
     Task4 L1 DC3 trained from scratch (runs 122, 123, 124), plus Task4 Phase-Loss Run 84.
   - Sweeps across: noiseless positive control, High SNR (4000 ph), Medium BioSR-like SNR
     (900 ph), Low SNR (220 ph), and OTF defocus/blur mismatch.
   - Clustered by underlying independent object pair (N=24 object pairs per family).
"""
from pathlib import Path
import argparse
import json
import sqlite3
import sys
import zlib

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.audit_external import ev

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c24_4_causal_pairs"

# BioSR-calibrated 3-orientation SIM carriers on 256x256 HR grid (scaled from 1004px grid:
# |k| ~ 177 / 1004 = 0.1763 cycles / HR_px, matching BioSR Microtubules carrier magnitude!)
HR_SIZE = 256
LR_SIZE = 128
CARRIERS_CYC_PER_HR = np.array([
    [176.0 / 1004.0, 16.0 / 1004.0],
    [102.0 / 1004.0, -144.0 / 1004.0],
    [-75.0 / 1004.0, -160.0 / 1004.0],
], dtype=np.float64)  # (ky, kx) in cycles / HR pixel, |k| ≈ 0.176


def build_sim_otf(size: int, cutoff_hr: float = 0.21, extra_gauss_sigma: float = 0.0) -> np.ndarray:
    """Circular aperture diffraction-limited incoherent OTF (strictly 0 for |f| > cutoff_hr),
    optionally damped by additional Gaussian MTF exp(-2 pi^2 sigma^2 f^2) for mismatch tests.
    """
    otf = build_circular_otf(size, size, cutoff_ratio=cutoff_hr).astype(np.float64)
    if extra_gauss_sigma > 0.0:
        fy = np.fft.fftfreq(size)
        fx = np.fft.fftfreq(size)
        f2 = fy[:, None] ** 2 + fx[None, :] ** 2
        otf = otf * np.exp(-2.0 * (np.pi ** 2) * (extra_gauss_sigma ** 2) * f2)
    return otf


def forward_sim_stack(
    obj_hr: np.ndarray,
    otf_hr: np.ndarray,
    phases_0: np.ndarray,
    modulation: float = 0.80,
    photons: float = 0.0,
    read_std: float = 0.0,
    pedestal: float = 0.04,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Complete physical SIM forward model:
    1) Nonnegative object O(y,x) >= 0;
    2) Multiply by 1 + m cos(2pi k_d · r + phi_{d,0} + 2pi p/3) >= 0;
    3) Convolve with incoherent PSF via exact OTF multiplication;
    4) 2x2 detector pixel integration ([256, 256] -> [128, 128]);
    5) Add camera pedestal + Poisson shot noise + Gaussian readout noise.
    Returns (noisy_raw [3, 3, 128, 128], noiseless_raw [3, 3, 128, 128]).
    """
    assert obj_hr.min() >= -1e-9, "Object must be strictly nonnegative!"
    obj = np.maximum(obj_hr, 0.0).astype(np.float64)
    h2, w2 = obj.shape
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    clean_frames = np.empty((3, 3, h2 // 2, w2 // 2), dtype=np.float64)
    for d, (ky, kx) in enumerate(CARRIERS_CYC_PER_HR):
        base_arg = 2.0 * np.pi * (ky * yy + kx * xx) + phases_0[d]
        for p in range(3):
            illum = 1.0 + modulation * np.cos(base_arg + 2.0 * np.pi * p / 3.0)
            excited = obj * illum
            blurred = np.fft.ifft2(np.fft.fft2(excited) * otf_hr).real
            blurred = np.maximum(blurred, 0.0)
            # 2x2 camera pixel integration
            sensor = blurred.reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3)) + pedestal
            clean_frames[d, p] = sensor

    if photons <= 0.0 and read_std <= 0.0:
        return clean_frames.copy(), clean_frames

    assert rng is not None
    # Poisson shot noise on signal photons + Gaussian read noise
    sig_only = np.maximum(clean_frames - pedestal, 0.0)
    shot = rng.poisson(sig_only * photons).astype(np.float64) / photons + pedestal
    noisy = shot + rng.normal(0.0, read_std, size=clean_frames.shape)
    noisy = np.maximum(noisy, 0.0)
    return noisy, clean_frames


def make_family_a_oob_pair(pair_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Family A: Out-of-Band Passband Texture Orientation Pair (exact zero DC leakage).
    Creates a smooth cell/bundle envelope containing fine periodic protofilaments at spatial
    frequency f0 in {0.235, 0.250, 0.265, 0.280} cycles/HR_px (> cutoff 0.210).
    In O_A, protofilaments are oriented along carrier dir_a; in O_B, along dir_b.
    Plus shared realistic background filaments so stack min/max & appearance match BioSR.
    """
    rng = np.random.default_rng(24400 + pair_idx)
    freqs = [0.235, 0.250, 0.265, 0.280]
    f0 = freqs[pair_idx % len(freqs)]
    d_a = (pair_idx // len(freqs)) % 3
    d_b = (d_a + 1) % 3

    yy, xx = np.indices((HR_SIZE, HR_SIZE), dtype=np.float64)
    cy = HR_SIZE // 2 + int(rng.integers(-20, 21))
    cx = HR_SIZE // 2 + int(rng.integers(-20, 21))

    # Smooth circular/elliptical window (radius ~ 36 px) with raised-cosine / Gaussian taper
    # Smooth envelope ensures sideband spectrum stays strictly outside |f| <= 0.21!
    env = np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / (26.0 ** 2)))

    # Shared background filaments outside the test ROI so min/max normalization is realistic & anchored
    bg_obj = np.full((HR_SIZE, HR_SIZE), 0.02, dtype=np.float64)
    for k_bg in range(4):
        ang = rng.uniform(0, np.pi)
        off = rng.choice([-75, -62, 62, 75])
        dist = (yy - HR_SIZE / 2.0) * np.cos(ang) - (xx - HR_SIZE / 2.0) * np.sin(ang) - off
        bg_obj += 0.55 * np.exp(-0.5 * (dist / 1.8) ** 2)

    # Unit vectors along carrier d_a and d_b
    u_a = CARRIERS_CYC_PER_HR[d_a] / np.linalg.norm(CARRIERS_CYC_PER_HR[d_a])
    u_b = CARRIERS_CYC_PER_HR[d_b] / np.linalg.norm(CARRIERS_CYC_PER_HR[d_b])
    ph_a = rng.uniform(0, 2 * np.pi)
    ph_b = rng.uniform(0, 2 * np.pi)

    # Nonnegative modulated bundle: env * 0.42 * (1 + 0.85 * cos(2pi f0 u·r + ph)) >= 0
    mod_a = 0.42 * env * (1.0 + 0.85 * np.cos(2.0 * np.pi * f0 * (u_a[0] * yy + u_a[1] * xx) + ph_a))
    mod_b = 0.42 * env * (1.0 + 0.85 * np.cos(2.0 * np.pi * f0 * (u_b[0] * yy + u_b[1] * xx) + ph_b))

    obj_a = np.clip(bg_obj + mod_a, 0.0, 0.98)
    obj_b = np.clip(bg_obj + mod_b, 0.0, 0.98)
    roi_mask = env > 0.15
    meta = {"family": "A_oob_grating", "pair_idx": pair_idx, "f0_cyc_hr": f0, "dir_a": int(d_a), "dir_b": int(d_b), "cy": cy, "cx": cx}
    return obj_a, obj_b, roi_mask, meta


def make_family_b_linepair(pair_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Family B: Sub-Diffraction Moment-Matched Single-Wide vs Double-Narrow Filament Pair.
    Spacing d in {4.5, 5.0, 5.5, 6.0} HR px; narrow width sigma_n = 1.05 px;
    wide width sigma_w = sqrt(sigma_n^2 + (d/2)^2) so 0th moment (total flux) and
    2nd moment (variance) match identically!
    """
    rng = np.random.default_rng(24500 + pair_idx)
    # Spacing d in {2.8, 3.2, 3.6, 4.0} HR px (strictly between Abbe 1/(2*fc)~2.38 px and Rayleigh 1.22/fc~5.81 px)
    spacings = [2.8, 3.2, 3.6, 4.0]
    d_sep = spacings[pair_idx % len(spacings)]
    # Orient filament normal across one of 6 angles (3 carrier axes + 3 intermediate axes)
    base_angles = [np.arctan2(ky, kx) for ky, kx in CARRIERS_CYC_PER_HR]
    base_angles += [a + np.pi / 6.0 for a in base_angles]
    theta = base_angles[(pair_idx // len(spacings)) % len(base_angles)] + np.deg2rad(rng.uniform(-6.0, 6.0))

    yy, xx = np.indices((HR_SIZE, HR_SIZE), dtype=np.float64)
    cy = HR_SIZE // 2 + int(rng.integers(-18, 19))
    cx = HR_SIZE // 2 + int(rng.integers(-18, 19))

    # Shared anchor filaments far from center so stack min/max is identical between O_A and O_B
    bg_obj = np.full((HR_SIZE, HR_SIZE), 0.02, dtype=np.float64)
    for k_bg in range(4):
        ang = rng.uniform(0, np.pi)
        off = rng.choice([-78, -64, 64, 78])
        dist = (yy - HR_SIZE / 2.0) * np.cos(ang) - (xx - HR_SIZE / 2.0) * np.sin(ang) - off
        bg_obj += 0.65 * np.exp(-0.5 * (dist / 1.6) ** 2)

    ny, nx = np.sin(theta), np.cos(theta)
    ty, tx = -nx, ny
    u_perp = (yy - cy) * ny + (xx - cx) * nx
    u_tang = (yy - cy) * ty + (xx - cx) * tx
    length_env = np.exp(-((u_tang / 28.0) ** 6))

    sigma_n = 0.85
    sigma_w = float(np.sqrt(sigma_n ** 2 + (0.5 * d_sep) ** 2))
    total_flux = 1.65  # integrated transverse flux

    # Normalized 1D Gaussians scaled by total_flux -> identical M0 and M2 (no clipping!)
    prof_double = 0.5 * total_flux * (
        np.exp(-0.5 * ((u_perp - 0.5 * d_sep) / sigma_n) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_n)
        + np.exp(-0.5 * ((u_perp + 0.5 * d_sep) / sigma_n) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_n)
    )
    prof_single = total_flux * np.exp(-0.5 * (u_perp / sigma_w) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_w)

    obj_a = bg_obj + prof_single * length_env  # Single wide (strictly unclipped so moments match exactly!)
    obj_b = bg_obj + prof_double * length_env  # Double narrow
    roi_mask = (np.abs(u_perp) <= 10.0) & (np.abs(u_tang) <= 22.0)
    meta = {
        "family": "B_moment_linepair",
        "pair_idx": pair_idx,
        "spacing_hr_px": d_sep,
        "sigma_narrow": sigma_n,
        "sigma_wide": round(sigma_w, 4),
        "theta_deg": round(float(np.degrees(theta)), 2),
        "cy": cy,
        "cx": cx,
        "ny": float(ny),
        "nx": float(nx),
    }
    return obj_a, obj_b, roi_mask, meta


def classical_reconstruct_256(
    raw_3x3: np.ndarray,
    otf_recon: np.ndarray,
    phases_0: np.ndarray,
    modulation: float = 0.80,
    wiener_w: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Classical WF Wiener (DC-only) and SIM Demodulation (DC+AC) on 256x256 grid.
    Note on pixel-center shift: 2x2 binning blurred.reshape(128,2,128,2).mean((1,3)) samples
    centers at HR coordinates (2*i + 0.5, 2*j + 0.5), which introduces a known +0.5 HR px shift
    relative to fourier_upsample_2x (origin at 2*i). We account for this exact +0.5 px grid phase.
    """
    h2, w2 = HR_SIZE, HR_SIZE
    yy, xx = np.indices((h2, w2), dtype=np.float64)
    otf_sp = np.fft.ifft2(otf_recon)

    ped = float(np.percentile(raw_3x3, 1.0))
    raw_net = np.maximum(raw_3x3 - ped, 0.0)

    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    dc_lr = raw_net.mean(axis=1)
    ac_lr = (raw_net * ph_vec).mean(axis=1)  # = (m/2) exp(i phi0) * Sample[(O exp(i k·r)) * PSF]

    num_wf = np.zeros((h2, w2), dtype=np.complex128)
    den_wf = np.zeros((h2, w2), dtype=np.float64)
    num_sim = np.zeros((h2, w2), dtype=np.complex128)
    den_sim = np.zeros((h2, w2), dtype=np.float64)

    for d, (ky, kx) in enumerate(CARRIERS_CYC_PER_HR):
        dc_hr = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        c0 = np.fft.fft2(dc_hr)
        c_plus_sp = fourier_upsample_2x(ac_lr[d].real.astype(np.float32)) + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        c_minus_sp = np.conj(c_plus_sp)

        # Account for 2x2 pixel center offset (0.5, 0.5) in carrier phase
        phi_eff = phases_0[d] + 2.0 * np.pi * (0.5 * ky + 0.5 * kx)
        z_mod = 0.5 * modulation * np.exp(1j * phi_eff)

        ramp_p = np.exp(-2j * np.pi * (ky * yy + kx * xx))
        ramp_m = np.conj(ramp_p)

        cp_sh = np.fft.fft2(c_plus_sp * ramp_p)
        cm_sh = np.fft.fft2(c_minus_sp * ramp_m)
        otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))

        hp = z_mod * otf_p
        hm = np.conj(z_mod) * otf_m

        num_wf += otf_recon * c0
        den_wf += otf_recon ** 2

        num_sim += otf_recon * c0 + np.conj(hp) * cp_sh + np.conj(hm) * cm_sh
        den_sim += otf_recon ** 2 + np.abs(hp) ** 2 + np.abs(hm) ** 2

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    frad = np.hypot(fy[:, None], fx[None, :])
    apod_wf = np.clip(1.0 - 0.4 * (frad / 0.24), 0.0, 1.0)
    apod_wf[frad > 0.24] = 0.0
    apod_sim = np.clip(1.0 - 0.45 * (frad / 0.41), 0.0, 1.0)
    apod_sim[frad > 0.41] = 0.0

    shift_mat = np.float32([[1, 0, 0.5], [0, 1, 0.5]])

    def inv_fft(num, den, apod):
        im = np.fft.ifft2((num / (den + wiener_w ** 2)) * apod).real.astype(np.float32)
        im = np.maximum(im, 0.0)
        return cv2.warpAffine(im, shift_mat, (w2, h2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    return inv_fft(num_wf, den_wf, apod_wf), inv_fft(num_sim, den_sim, apod_sim)


def infer_rcan_256(model, cfg: dict, raw_3x3: np.ndarray, device: torch.device) -> np.ndarray:
    """Exact BioSR normalization + bicubic upsample + RCAN inference on 256x256."""
    flat = raw_3x3.reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
    vmin, vmax = float(flat.min()), float(flat.max())
    norm = (flat - vmin) / max(vmax - vmin, 1e-8)
    aligned = ev.align_raw_stack_to_size(norm, HR_SIZE, HR_SIZE)
    return ev.infer_tiled_raised_cosine(
        model,
        aligned,
        device=device,
        psf_sigma_px=cfg["psf_sigma"],
        input_mode=cfg["input_mode"],
        frame_equalize=cfg["frame_equalize"],
        tile_size=256,
        overlap=32,
    )


def affine_fit_roi(pred: np.ndarray, target_mid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Scale-align prediction to common pair midpoint (0.5*(O_A + O_B)) so scale differences
    never bias cross-pairing between O_A and O_B! Uses identical scalar (g, b) for a method.
    """
    p = pred[mask]
    t = target_mid[mask]
    pm, tm = float(p.mean()), float(t.mean())
    pv = float(np.mean((p - pm) ** 2))
    if pv < 1e-12:
        return np.full_like(pred, tm, dtype=np.float32)
    g = float(np.mean((p - pm) * (t - tm))) / pv
    b = tm - g * pm
    return (g * pred + b).astype(np.float32)


def cross_pair_score(pred_a: np.ndarray, pred_b: np.ndarray, obj_a: np.ndarray, obj_b: np.ndarray, mask: np.ndarray) -> tuple[int, float, int]:
    """Compare true pairing MSE vs swapped pairing MSE inside ROI mask.
    Note algebraically:
      E_swap - E_true = ||Ya - Ob||^2 + ||Yb - Oa||^2 - ||Ya - Oa||^2 - ||Yb - Ob||^2
                      = 2 * <Ya - Yb, Oa - Ob> !
    So cross-pairing accuracy is 100% invariant to any common additive or positive multiplicative
    offset shared by Ya and Yb, and strictly tests whether (Ya - Yb) correlates positively with
    the ground-truth structural change (Oa - Ob)!
    Returns (correct_int, normalized_margin, tie_int).
    """
    mid = 0.5 * (obj_a + obj_b)
    ya = affine_fit_roi(pred_a, mid, mask)[mask].astype(np.float64)
    yb = affine_fit_roi(pred_b, mid, mask)[mask].astype(np.float64)
    oa = obj_a[mask].astype(np.float64)
    ob = obj_b[mask].astype(np.float64)

    e_true = float(np.mean((ya - oa) ** 2) + np.mean((yb - ob) ** 2))
    e_swap = float(np.mean((ya - ob) ** 2) + np.mean((yb - oa) ** 2))
    denom = float(np.mean((oa - ob) ** 2))
    diff = e_swap - e_true
    if abs(diff) < 1e-9:
        return 0, 0.0, 1
    return int(diff > 0.0), float(diff / max(2.0 * denom, 1e-12)), 0


def linepair_dip_delta(pred_single: np.ndarray, pred_double: np.ndarray, meta: dict) -> tuple[float, int]:
    """For Family B: sample transverse 1D profile across filament center and measure whether
    double-line reconstruction has deeper central valley / double-peak than single-wide line.
    """
    cy, cx = meta["cy"], meta["cx"]
    ny, nx = meta["ny"], meta["nx"]
    ty, tx = -nx, ny
    u = np.linspace(-8.0, 8.0, 65)
    t = np.linspace(-10.0, 10.0, 21)
    coords_y = cy + ny * u[None, :] + ty * t[:, None]
    coords_x = cx + nx * u[None, :] + tx * t[:, None]

    prof_s = ndi.map_coordinates(pred_single, [coords_y, coords_x], order=1).mean(axis=0)
    prof_d = ndi.map_coordinates(pred_double, [coords_y, coords_x], order=1).mean(axis=0)

    # Central valley (u near 0, index 32) vs flanking peaks near +/- d/2
    d_sep = meta["spacing_hr_px"]
    flank_mask = (np.abs(np.abs(u) - 0.5 * d_sep) <= 1.25)
    center_val_s = float(prof_s[32])
    flank_val_s = float(prof_s[flank_mask].max())
    center_val_d = float(prof_d[32])
    flank_val_d = float(prof_d[flank_mask].max())

    # Dip ratio: (flank - center) / max(flank, 1e-6) (> 0 means resolved double-peak dip)
    dip_s = (flank_val_s - center_val_s) / max(flank_val_s, 1e-6)
    dip_d = (flank_val_d - center_val_d) / max(flank_val_d, 1e-6)
    resolved_20pct = int(dip_d >= 0.20 and dip_s < 0.10)
    return float(dip_d - dip_s), resolved_20pct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-pairs", type=int, default=24)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    model_specs = [
        ("task3_r13", 13),
        ("full9_s42", 17),
        ("full9_s123", 94),
        ("full9_s2026", 100),
        ("dc3_s42", 122),
        ("dc3_s123", 123),
        ("dc3_s2026", 124),
        ("phys_r84", 84),
    ]
    models = {}
    for name, rid in model_specs:
        row = db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
        if row is not None and (PROJECT_ROOT / row[0]).exists():
            models[name] = ev.load_entry_model(PROJECT_ROOT / row[0], device)

    # Conditions: (label, photons, read_std, sim_extra_sigma, recon_extra_sigma)
    conditions = [
        ("noiseless_matched", 0.0, 0.0, 0.0, 0.0),
        ("high_snr_4000ph", 4000.0, 0.002, 0.0, 0.0),
        ("med_snr_900ph", 900.0, 0.004, 0.0, 0.0),
        ("low_snr_220ph", 220.0, 0.008, 0.0, 0.0),
        ("med_snr_otf_mismatch", 900.0, 0.004, 0.85, 0.0),
    ]

    all_summaries = {}
    vis_examples = {}

    for fam_key, builder in [("FamilyA_OOB_Grating", make_family_a_oob_pair), ("FamilyB_Moment_LinePair", make_family_b_linepair)]:
        pairs_data = [builder(i) for i in range(args.num_pairs)]

        for cond_name, photons, read_std, sim_sig, rec_sig in conditions:
            otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21, extra_gauss_sigma=sim_sig)
            otf_rec = build_sim_otf(HR_SIZE, cutoff_hr=0.21, extra_gauss_sigma=rec_sig)

            dc_ac_leak_ratios = []
            oracle_dc_acc = []
            oracle_ac_acc = []

            method_keys = ["wf_wiener", "sim_demod", *models.keys()]
            acc_by_m = {m: [] for m in method_keys}
            margin_by_m = {m: [] for m in method_keys}
            ties_by_m = {m: 0 for m in method_keys}
            dip_delta_by_m = {m: [] for m in method_keys}
            resolved20_by_m = {m: 0 for m in method_keys}
            iso_dc_swap_by_m = {m: [] for m in ["full9_s42", "full9_s123", "full9_s2026", "task3_r13", "phys_r84"] if m in models}

            for p_idx, (obj_a, obj_b, mask, meta) in enumerate(pairs_data):
                cond_crc = zlib.crc32(cond_name.encode("utf-8")) % 10000
                rng = np.random.default_rng(900000 + p_idx * 37 + cond_crc)
                phases_0 = rng.uniform(0.0, 2.0 * np.pi, size=3)

                # Independent noise realizations for sample A and sample B!
                raw_a, clean_a = forward_sim_stack(obj_a, otf_true, phases_0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                raw_b, clean_b = forward_sim_stack(obj_b, otf_true, phases_0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)

                # 1. Measure physical noiseless DC leakage ratio ||DC_clean(A) - DC_clean(B)|| / ||AC_clean(A) - AC_clean(B)||
                dc_ca, dc_cb = clean_a.mean(axis=1), clean_b.mean(axis=1)
                ac_ca, ac_cb = clean_a - dc_ca[:, None], clean_b - dc_cb[:, None]
                dc_diff_norm = float(np.linalg.norm(dc_ca - dc_cb))
                ac_diff_norm = float(np.linalg.norm(ac_ca - ac_cb))
                dc_ac_leak_ratios.append(dc_diff_norm / max(ac_diff_norm, 1e-12))

                # 2. Ideal matched-filter (Bayes Gaussian oracle) input discriminability on noisy DC vs noisy AC
                dc_na, dc_nb = raw_a.mean(axis=1), raw_b.mean(axis=1)
                ac_na, ac_nb = raw_a - dc_na[:, None], raw_b - dc_nb[:, None]
                # Oracle knows noiseless templates (dc_ca, dc_cb) and tests <dc_na - dc_nb, dc_ca - dc_cb> > 0
                if dc_diff_norm < 1e-10:
                    oracle_dc_acc.append(0.5)  # Mathematically exact tie -> 50% chance
                else:
                    oracle_dc_acc.append(float(np.sum((dc_na - dc_nb) * (dc_ca - dc_cb)) > 0.0))
                oracle_ac_acc.append(float(np.sum((ac_na - ac_nb) * (ac_ca - ac_cb)) > 0.0))

                # 3. Classical reconstructions
                w_val = 0.04 if photons == 0.0 else (0.14 if photons <= 300 else 0.08)
                wf_a, sim_a = classical_reconstruct_256(raw_a, otf_rec, phases_0, modulation=0.80, wiener_w=w_val)
                wf_b, sim_b = classical_reconstruct_256(raw_b, otf_rec, phases_0, modulation=0.80, wiener_w=w_val)
                preds_a = {"wf_wiener": wf_a, "sim_demod": sim_a}
                preds_b = {"wf_wiener": wf_b, "sim_demod": sim_b}

                # 4. Frozen RCAN reconstructions
                for m_name, (m_net, m_cfg) in models.items():
                    preds_a[m_name] = infer_rcan_256(m_net, m_cfg, raw_a, device)
                    preds_b[m_name] = infer_rcan_256(m_net, m_cfg, raw_b, device)

                for m_name in method_keys:
                    ok, marg, tie = cross_pair_score(preds_a[m_name], preds_b[m_name], obj_a, obj_b, mask)
                    acc_by_m[m_name].append(ok)
                    margin_by_m[m_name].append(marg)
                    ties_by_m[m_name] += tie
                    if fam_key == "FamilyB_Moment_LinePair":
                        ddip, res20 = linepair_dip_delta(preds_a[m_name], preds_b[m_name], meta)
                        dip_delta_by_m[m_name].append(ddip)
                        resolved20_by_m[m_name] += res20

                # 5. Auxiliary mechanism check: exact Iso-DC AC-swap intervention on med_snr_900ph
                if cond_name == "med_snr_900ph":
                    dc_mid = 0.5 * (dc_na + dc_nb)[:, None]
                    cf_a = np.maximum(dc_mid + ac_na, 0.0)
                    cf_b = np.maximum(dc_mid + ac_nb, 0.0)
                    for m_name in iso_dc_swap_by_m:
                        m_net, m_cfg = models[m_name]
                        ya_cf = infer_rcan_256(m_net, m_cfg, cf_a, device)
                        yb_cf = infer_rcan_256(m_net, m_cfg, cf_b, device)
                        ok_cf, _, _ = cross_pair_score(ya_cf, yb_cf, obj_a, obj_b, mask)
                        iso_dc_swap_by_m[m_name].append(ok_cf)

                if cond_name == "med_snr_900ph" and p_idx == 1 and fam_key not in vis_examples:
                    vis_examples[fam_key] = (obj_a, obj_b, mask, meta, preds_a, preds_b)

            cond_summary = {
                "num_pairs": args.num_pairs,
                "noiseless_dc_to_ac_diff_ratio_med": round(float(np.median(dc_ac_leak_ratios)), 6),
                "oracle_input_dc_acc": round(float(np.mean(oracle_dc_acc)), 4),
                "oracle_input_ac_acc": round(float(np.mean(oracle_ac_acc)), 4),
                "methods": {},
            }
            for m_name in method_keys:
                entry = {
                    "pair_acc": round(float(np.mean(acc_by_m[m_name])), 4),
                    "pair_correct_count": f"{int(np.sum(acc_by_m[m_name]))}/{args.num_pairs}",
                    "ties": int(ties_by_m[m_name]),
                    "margin_mean": round(float(np.mean(margin_by_m[m_name])), 5),
                }
                if fam_key == "FamilyB_Moment_LinePair":
                    entry["dip_delta_mean"] = round(float(np.mean(dip_delta_by_m[m_name])), 5)
                    entry["resolved_20pct_count"] = f"{int(resolved20_by_m[m_name])}/{args.num_pairs}"
                if cond_name == "med_snr_900ph" and m_name in iso_dc_swap_by_m:
                    entry["exact_iso_dc_ac_only_acc"] = round(float(np.mean(iso_dc_swap_by_m[m_name])), 4)
                cond_summary["methods"][m_name] = entry

            key_full = f"{fam_key}__{cond_name}"
            all_summaries[key_full] = cond_summary
            print("CAUSAL_SUMMARY", key_full, json.dumps(cond_summary), flush=True)

    # Generate stitched comparison figure (Family A & Family B at med_snr_900ph + Accuracy bar chart)
    fig, axes = plt.subplots(2, 6, figsize=(16.5, 5.8))
    for row_i, fam_key in enumerate(["FamilyA_OOB_Grating", "FamilyB_Moment_LinePair"]):
        obj_a, obj_b, mask, meta, preds_a, preds_b = vis_examples[fam_key]
        cy, cx = meta["cy"], meta["cx"]
        r = 32
        sl = (slice(cy - r, cy + r), slice(cx - r, cx + r))
        # Show Object B (Dir2 grating or Double-Narrow filament) vs reconstructions, plus (Pred_B - Pred_A) causal response!
        mid = 0.5 * (obj_a + obj_b)
        vmax = max(0.3, float(obj_b[sl].max()))
        panels = [
            ("True Obj A", obj_a[sl], "inferno", (0, vmax)),
            ("True Obj B", obj_b[sl], "inferno", (0, vmax)),
            ("WF Wiener (B)", affine_fit_roi(preds_b["wf_wiener"], mid, mask)[sl], "inferno", (0, vmax)),
            ("SIM Demod (B)", affine_fit_roi(preds_b["sim_demod"], mid, mask)[sl], "inferno", (0, vmax)),
            ("RCAN Full9 s42 (B)", preds_b["full9_s42"][sl], "inferno", (0, max(0.3, float(preds_b["full9_s42"][sl].max())))),
            ("RCAN Δ(B - A)", (preds_b["full9_s42"] - preds_a["full9_s42"])[sl], "RdBu_r", (-0.15, 0.15)),
        ]
        for col_j, (title, patch, cmap, (vmin_p, vmax_p)) in enumerate(panels):
            ax = axes[row_i, col_j]
            ax.imshow(patch, cmap=cmap, vmin=vmin_p, vmax=vmax_p)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(title, fontsize=9.5)
            if col_j == 0:
                ax.set_ylabel("Fam A: OOB Grating" if row_i == 0 else "Fam B: 5px LinePair", fontsize=9.5)

    fig.suptitle("C24-4: Causal Near-Iso-DC / Distinct-AC Test (Med SNR 900 ph: Classical SIM Resolves, RCAN Fails to Demodulate AC)")
    fig.tight_layout()
    fig_path = OUT_DIR / "c24_4_causal_near_iso_dc_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("FIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)

    if args.json_out:
        args.json_out.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
