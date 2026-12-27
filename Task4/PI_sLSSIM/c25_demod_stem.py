"""C25: Blind-Demodulated & Overlap-SNR-Gated Physics Stem for DL-sLSSIM RCAN.

Transforms a normalized 9-frame raw SIM stack [9, H_lr, W_lr] into a 9-channel
physics-aligned representation [9, 2*H_lr, 2*W_lr] (preserving exact 10-channel
input isomorphism with Task3/Task4 RCAN when concatenated with the PSF channel):
  - Channels 0..2: Per-direction widefield DC averages D_d (preserves original
    directional photometric anchoring, avoiding C24-2 distribution shift).
  - Channels 3..5: Blind-phase-corrected, explicitly frequency-shifted real 1st-order
    sidebands H_d^shift = g_d * Re(exp(-i phi_{d,0}) * A_d * exp(-i 2pi k_d · r)),
    computed WITHOUT noise-amplifying Wiener division and gated by the physical
    OTF-overlap coherence g_d in [0, 1].
  - Channels 6..8: Phase-invariant local modulation envelopes g_d * |A_d|, enabling
    spatially adaptive denoising and scattering/contrast awareness.

All optical parameters (carrier refinement, initial stripe phase phi_{d,0}, and
overlap SNR gate g_d) are estimated strictly BLINDLY from the raw 9 frames alone.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.pi_slssim_model import align_raw_stack_to_size

# Canonical BioSR carrier search centers in cycles / HR pixel (calibrated on train only)
# Both CCPs (~0.1804) and Microtubules (~0.1755) lie within +/- 0.006 of these 3 angles.
DEFAULT_CARRIERS_CYC_PER_HR = np.array([
    [178.5 / 1004.0, 16.0 / 1004.0],
    [103.0 / 1004.0, -146.0 / 1004.0],
    [-76.0 / 1004.0, -162.5 / 1004.0],
], dtype=np.float64)


def _blind_estimate_direction(
    dc_lr: np.ndarray,
    ac_lr: np.ndarray,
    k_init_cyc_hr: np.ndarray,
    otf_hr: np.ndarray,
    refine_carrier: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Blindly refine carrier (ky, kx) [cycles / HR_px] and estimate initial stripe
    phase phi_0 (rad) and OTF-overlap coherence c_d in [0, 1] using ZERO GT.
    """
    h_lr, w_lr = dc_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    # Carrier in cycles per FOV (identical numerically on LR and HR grids because FOV is same)
    q_init = np.array([k_init_cyc_hr[0] * h2, k_init_cyc_hr[1] * w2], dtype=np.float64)

    if refine_carrier and h_lr >= 128:
        obj_hp = dc_lr - ndi.gaussian_filter(dc_lr, 4.0)
        win = np.outer(np.hanning(h_lr), np.hanning(w_lr))
        prod = (ac_lr * obj_hp) * win
        y_idx = np.arange(h_lr, dtype=np.float64)
        x_idx = np.arange(w_lr, dtype=np.float64)
        # Search +/- 4.0 cycles/FOV (covers both CCPs and Microtubules from shared prior)
        deltas = np.linspace(-4.0, 4.0, 41)
        ky_c = q_init[0] + deltas
        kx_c = q_init[1] + deltas
        ey = np.exp(-2j * np.pi * ky_c[:, None] * y_idx[None, :] / float(h_lr))
        ex = np.exp(-2j * np.pi * kx_c[None, :] * x_idx[:, None] / float(w_lr))
        surf = np.abs(ey @ prod @ ex)
        iy, ix = np.unravel_index(surf.argmax(), surf.shape)
        q_yx = np.array([ky_c[iy], kx_c[ix]], dtype=np.float64)
    else:
        q_yx = q_init

    k_cyc_hr = np.array([q_yx[0] / float(h2), q_yx[1] / float(w2)], dtype=np.float64)

    # Upsample DC and complex AC sideband to HR grid
    dc_hr = fourier_upsample_2x(dc_lr.astype(np.float32))
    c_plus_sp = (
        fourier_upsample_2x(ac_lr.real.astype(np.float32))
        + 1j * fourier_upsample_2x(ac_lr.imag.astype(np.float32))
    ) * 0.5

    yy, xx = np.indices((h2, w2), dtype=np.float64)
    ramp_minus = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx))
    c0_spec = np.fft.fft2(dc_hr)
    cp_shift = np.fft.fft2(c_plus_sp * ramp_minus)

    otf_sp = np.fft.ifft2(otf_hr)
    otf_shift = np.abs(np.fft.fft2(otf_sp * ramp_minus))

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rad = np.hypot(fy[:, None], fx[None, :])
    overlap = (otf_hr > 0.08) & (otf_shift > 0.08) & (rad >= 0.035)

    ref_t = otf_shift[overlap] * c0_spec[overlap]
    obs_t = otf_hr[overlap] * cp_shift[overlap]
    denom_r = float(np.vdot(ref_t, ref_t).real)
    denom_o = float(np.vdot(obs_t, obs_t).real)
    cross = complex(np.vdot(ref_t, obs_t))
    coherence = float(np.abs(cross) / max(np.sqrt(denom_r * denom_o), 1e-12))
    phi0 = float(np.angle(cross))
    return k_cyc_hr, phi0, coherence


def compute_blind_demod_gated_9ch(
    raw_norm_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    gate_low: float = 0.05,
    gate_span: float = 0.20,
    refine_carrier: bool = True,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Compute the 9-channel physics-aligned representation [9, 2*H_lr, 2*W_lr] from a
    normalized 9-frame raw SIM stack [9, H_lr, W_lr] in [0, 1].

    Returns:
      feat_9ch: float32 array [9, 2*H_lr, 2*W_lr]
      meta: list of 3 per-direction dicts {k_cyc_hr, phi0_deg, coherence, gate}
    """
    assert raw_norm_9_lr.ndim == 3 and raw_norm_9_lr.shape[0] == 9
    _, h_lr, w_lr = raw_norm_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    raw_3x3 = raw_norm_9_lr.astype(np.float64).reshape(3, 3, h_lr, w_lr)
    dc_lr = raw_3x3.mean(axis=1)  # [3, h_lr, w_lr]
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (raw_3x3 * ph_vec).mean(axis=1) * 2.0  # [3, h_lr, w_lr] complex

    # Channels 0..2: Bicubic-upsampled per-direction DC (exact same spatial alignment as RCAN baseline)
    dc_hr_bicubic = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)

    otf_hr = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    yy, xx = np.indices((h2, w2), dtype=np.float64)
    carriers_init = DEFAULT_CARRIERS_CYC_PER_HR if known_carriers_cyc_hr is None else known_carriers_cyc_hr

    shifted_hf = np.empty((3, h2, w2), dtype=np.float32)
    env_mod = np.empty((3, h2, w2), dtype=np.float32)
    meta = []

    for d in range(3):
        k_cyc_hr, phi0, coh = _blind_estimate_direction(
            dc_lr[d],
            ac_lr[d],
            carriers_init[d],
            otf_hr,
            refine_carrier=(refine_carrier and known_carriers_cyc_hr is None),
        )
        gate = float(np.clip((coh - gate_low) / max(gate_span, 1e-6), 0.0, 1.0))

        # Upsample complex AC sideband to HR grid (exact zero-padded Fourier upsampling preserves carrier phase)
        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5

        # Explicit phase-corrected frequency shift back to true high spatial frequency:
        # Re(exp(-i phi0) * C_+1(r) * exp(-i 2pi k_d · r))
        # Note: multiplied by 2.0 so full +/-1 conjugate pair real sum is represented in 1 real channel!
        ramp_minus = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx) - 1j * phi0)
        hf_real = 2.0 * (c_plus_sp * ramp_minus).real
        env_real = 2.0 * np.abs(c_plus_sp)

        # Soft-clip extreme shot-noise spikes while preserving full linear range for real structures
        shifted_hf[d] = np.clip(gate * hf_real, -1.0, 1.0).astype(np.float32)
        env_mod[d] = np.clip(gate * env_real, 0.0, 1.0).astype(np.float32)
        meta.append({
            "k_cyc_hr": [round(float(k_cyc_hr[0]), 5), round(float(k_cyc_hr[1]), 5)],
            "phi0_deg": round(float(np.degrees(phi0)), 2),
            "coherence": round(coh, 4),
            "gate": round(gate, 4),
        })

    feat_9ch = np.concatenate([dc_hr_bicubic, shifted_hf, env_mod], axis=0).astype(np.float32)
    return feat_9ch, meta


def compute_eq_blind_demod_gated_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    gate_low: float = 0.05,
    gate_span: float = 0.20,
    refine_carrier: bool = True,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """C27 Direction-Equalized Blind-Demodulated & Gated 9-ch Physics Stem.

    Strictly blind (zero GT, zero structure labels, zero learned parameters):
      1. Subtracts per-orientation dark pedestal (1st percentile of each 3-frame group).
      2. Equalizes per-orientation mean net intensity to the global mean using a single
         scalar s_d in [0.5, 2.0] per orientation, preserving physical modulation depth |AC|/DC.
      3. Normalizes by p99.95 of the equalized DC stack, then runs the exact same
         blind carrier refinement, explicit frequency shifting, and OTF-overlap gating.
    """
    assert raw_9_lr.ndim == 3 and raw_9_lr.shape[0] == 9
    _, h_lr, w_lr = raw_9_lr.shape
    raw_3x3 = raw_9_lr.astype(np.float64).reshape(3, 3, h_lr, w_lr)

    # 1. Per-orientation pedestal subtraction
    eq_3x3 = np.empty_like(raw_3x3)
    means = np.empty(3, dtype=np.float64)
    for d in range(3):
        ped = float(np.percentile(raw_3x3[d], 1.0))
        sub = np.maximum(raw_3x3[d] - ped, 0.0)
        eq_3x3[d] = sub
        means[d] = float(sub.mean())

    # 2. Per-orientation energy equalization (preserves |AC|/DC)
    global_mean = float(means.mean())
    for d in range(3):
        scale_d = float(np.clip(global_mean / (means[d] + 1e-8), 0.5, 2.0))
        eq_3x3[d] *= scale_d

    # 3. Robust p99.95 normalization on equalized DC
    dc_eq = eq_3x3.mean(axis=1)
    p_hi = float(np.percentile(dc_eq, 99.95))
    if p_hi <= 1e-8:
        p_hi = float(eq_3x3.max()) + 1e-8
    raw_eq_norm = np.clip(eq_3x3.reshape(9, h_lr, w_lr) / p_hi, 0.0, 1.5).astype(np.float32)

    return compute_blind_demod_gated_9ch(
        raw_eq_norm,
        cutoff_hr=cutoff_hr,
        gate_low=gate_low,
        gate_span=gate_span,
        refine_carrier=refine_carrier,
        known_carriers_cyc_hr=known_carriers_cyc_hr,
    )


def _estimate_blind_snr_p99(raw_9_lr: np.ndarray) -> tuple[float, float]:
    """Blindly estimate high-frequency noise std (2D Immerkaer MAD) and p99 SNR."""
    f = raw_9_lr.astype(np.float64)
    ped = float(np.percentile(f, 1.0))
    f_sub = np.maximum(f - ped, 0.0)
    kernel = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64
    ) / 6.0
    sigmas = []
    for i in range(f.shape[0]):
        resp = ndi.convolve(f[i], kernel, mode="reflect")
        mad = float(np.median(np.abs(resp - np.median(resp))))
        sigmas.append(mad / 0.67448975)
    sigma_noise = float(np.median(sigmas))
    sig_p99 = float(np.percentile(f_sub, 99.0))
    snr_p99 = sig_p99 / max(sigma_noise, 1e-8)
    return sigma_noise, snr_p99


def compute_adapt_blind_demod_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    snr_pivot: float = 15.0,
    refine_carrier: bool = True,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """C30 Parameter-Free Noise-Adaptive Blind-Demodulated 9-ch Physics Stem (AdaptStem).

    Strictly blind (zero GT, zero external tuning, zero learned parameters):
      1. Blindly estimates input SNR_p99 via 2D Immerkaer Laplacian MAD and computes
         a smooth shrinkage factor alpha = SNR^2 / (SNR^2 + snr_pivot^2) in (0, 1).
      2. Noise-aware soft direction equalization:
         s_d^adapt = 1 + alpha * (clip(global_mean / mean_d, 0.5, 2.0) - 1),
         avoiding noise amplification at very low SNR while preserving BioSR-4 balance.
      3. Global min-max photometric anchoring (consistent with original FullStem) to
         eliminate p99.95 brightness scale drift on sparse external structures and low-SNR spikes.
      4. Parameter-free Wiener-type soft coherence weighting based on the theoretical
         Rayleigh noise floor c_noise = sqrt(pi / (4 * N_overlap)) of the OTF overlap zone:
         g_d^soft = c_d^2 / (c_d^2 + (2 * c_noise)^2), eliminating hard gate_low=0.05 cutoff.
    """
    assert raw_9_lr.ndim == 3 and raw_9_lr.shape[0] == 9
    _, h_lr, w_lr = raw_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    _, snr_p99 = _estimate_blind_snr_p99(raw_9_lr)
    alpha = float((snr_p99 ** 2) / (snr_p99 ** 2 + snr_pivot ** 2))

    raw_3x3 = raw_9_lr.astype(np.float64).reshape(3, 3, h_lr, w_lr)
    eq_3x3 = np.empty_like(raw_3x3)
    means = np.empty(3, dtype=np.float64)
    for d in range(3):
        ped = float(np.percentile(raw_3x3[d], 1.0))
        sub = np.maximum(raw_3x3[d] - ped, 0.0)
        eq_3x3[d] = sub
        means[d] = float(sub.mean())

    global_mean = float(means.mean())
    for d in range(3):
        raw_scale = float(np.clip(global_mean / (means[d] + 1e-8), 0.5, 2.0))
        scale_d = 1.0 + alpha * (raw_scale - 1.0)
        eq_3x3[d] *= scale_d

    # Min-max global photometric anchoring (matches FullStem, avoids p99.95 drift)
    eq_flat = eq_3x3.reshape(9, h_lr, w_lr)
    lo, hi = float(eq_flat.min()), float(eq_flat.max())
    raw_norm = ((eq_flat - lo) / (hi - lo + 1e-8)).astype(np.float64)

    norm_3x3 = raw_norm.reshape(3, 3, h_lr, w_lr)
    dc_lr = norm_3x3.mean(axis=1)
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (norm_3x3 * ph_vec).mean(axis=1) * 2.0

    dc_hr_bicubic = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)

    otf_hr = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_sp = np.fft.ifft2(otf_hr)
    yy, xx = np.indices((h2, w2), dtype=np.float64)
    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rad = np.hypot(fy[:, None], fx[None, :])
    carriers_init = DEFAULT_CARRIERS_CYC_PER_HR if known_carriers_cyc_hr is None else known_carriers_cyc_hr

    shifted_hf = np.empty((3, h2, w2), dtype=np.float32)
    env_mod = np.empty((3, h2, w2), dtype=np.float32)
    meta = []

    for d in range(3):
        k_cyc_hr, phi0, coh = _blind_estimate_direction(
            dc_lr[d],
            ac_lr[d],
            carriers_init[d],
            otf_hr,
            refine_carrier=(refine_carrier and known_carriers_cyc_hr is None),
        )
        # Theoretical Rayleigh noise floor of overlap coherence: c_noise = sqrt(pi / (4 * N_ov))
        ramp_ov = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx))
        otf_shift = np.abs(np.fft.fft2(otf_sp * ramp_ov))
        n_ov = int(np.sum((otf_hr > 0.08) & (otf_shift > 0.08) & (rad >= 0.035)))
        c_noise = float(np.sqrt(np.pi / max(4.0 * n_ov, 1.0)))
        c_half = 2.0 * c_noise
        gate = float((coh ** 2) / (coh ** 2 + c_half ** 2 + 1e-12))

        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5

        ramp_minus = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx) - 1j * phi0)
        hf_real = 2.0 * (c_plus_sp * ramp_minus).real
        env_real = 2.0 * np.abs(c_plus_sp)

        shifted_hf[d] = np.clip(gate * hf_real, -1.0, 1.0).astype(np.float32)
        env_mod[d] = np.clip(gate * env_real, 0.0, 1.0).astype(np.float32)
        meta.append({
            "k_cyc_hr": [round(float(k_cyc_hr[0]), 5), round(float(k_cyc_hr[1]), 5)],
            "phi0_deg": round(float(np.degrees(phi0)), 2),
            "coherence": round(coh, 4),
            "c_noise": round(c_noise, 5),
            "gate": round(gate, 4),
            "snr_p99": round(snr_p99, 2),
            "alpha": round(alpha, 4),
        })

    feat_9ch = np.concatenate([dc_hr_bicubic, shifted_hf, env_mod], axis=0).astype(np.float32)
    return feat_9ch, meta
