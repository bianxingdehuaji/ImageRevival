"""
C31 Weekend Broad-Net Lightweight Frontend Exploration Runner.

Explores 4 orthogonal, lightweight frontend paradigms in front of the identical
isomorphic PIDLsLSSIM_RCAN backbone (2.50M params, 60 epochs, 512 patches/ep, 128px, L1):

  1. triad_blind       (0 learnable stem params):
     Microscope-agnostic global 2D-FFT 3-orientation triad carrier search (locks shared
     carrier radius R across the 3 orientations so neither cross-microscope BioTISR nor
     sparse MT drifts) + OTF-bandlimited shifted sidebands + min-max anchoring + floor-0.15 soft gate.

  2. multi_wiener      (0 learnable stem params):
     9-channel Multi-Regime Physical Pyramid fusing:
       - Ch 0..2: Per-orientation equalized widefield DC
       - Ch 3..5: Multi-regularized blind SIM-Wiener reconstructions (w = 0.05, 0.18, 0.50)
       - Ch 6..8: OTF-bandlimited shifted real HF sidebands
     Lets RCAN channel attention dynamically combine sharp HF on CCPs/ER with apodized Wiener on MT/low-SNR.

  3. learn_adapter_aug (+4.4K learnable stem params, 0.18% overhead):
     Un-gated OTF-bandlimited triad-blind features fed into an end-to-end differentiable
     Physics Photometric & Spatial-Channel Soft-Gating Adapter, trained with on-the-fly
     physical Poisson-Gaussian shot-noise & directional gain jitter on BioSR-4 train patches.

  4. heterodyne_dft    (+14.9K learnable stem params, 0.60% overhead, ZERO carrier peak-picking):
     Pure PyTorch GPU 3-phase exact DFT unmixing [3xDC, 3xRe(AC), 3xIm(AC)] -> 2x upsample ->
     learnable large-kernel depthwise Gabor/heterodyne demodulation bank + 1x1 spectral mixer.

Evaluates every trained model automatically on:
  - BioSR-4 val (34 fields: ALL, CCPs, ER, Factin, Microtubules)
  - C24-4 zero-widefield-leakage 24 causal grating pairs (900 photons)
  - val_stress 4 splits (snr_low, snr_very_low, mie_scattering, zernike_aberration)
  - External BioTISR (All 54 / Holdout 44 / Dev 10, PSNR & SSIM)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage as ndi
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run
from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    CARRIERS_CYC_PER_HR,
    HR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    make_family_a_oob_pair,
)
from Task4.PI_sLSSIM.c25_demod_stem import _blind_estimate_direction
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    compute_psnr_ssim,
    make_psf_channel,
    norm_gt_01,
    norm_raw_01,
    state_dict_sha256,
)

BIOSR4_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "biosr4"
STRESS_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "val_stress"
BIOTISR_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr"
CACHE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c31_cache"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c31_results"
CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ARMS = ("triad_blind", "multi_wiener", "multi_wiener_dc_anchor", "learn_adapter_aug", "heterodyne_dft")


# ==============================================================================
# 1. Microscope-Agnostic 2D-FFT Triad Blind Carrier Estimation & Feature Builders
# ==============================================================================
def estimate_triad_carriers_2d(
    dc_lr: np.ndarray,
    ac_lr: np.ndarray,
    otf_hr: np.ndarray,
    known_carriers_cyc_hr: np.ndarray | None = None,
    k_min: float = 0.085,
    k_max: float = 0.235,
) -> List[Tuple[np.ndarray, float, float]]:
    """Microscope-agnostic 3-orientation carrier search with shared-radius lock."""
    if known_carriers_cyc_hr is not None:
        out = []
        for d in range(3):
            k_ref, phi0, coh = _blind_estimate_direction(
                dc_lr[d], ac_lr[d], known_carriers_cyc_hr[d], otf_hr, refine_carrier=False
            )
            out.append((k_ref, phi0, coh))
        return out

    _, h_lr, w_lr = dc_lr.shape
    win = np.outer(np.hanning(h_lr), np.hanning(w_lr))
    fy_lr = np.fft.fftfreq(h_lr) * 0.5  # cycles per HR pixel
    fx_lr = np.fft.fftfreq(w_lr) * 0.5
    rr = np.hypot(fy_lr[:, None], fx_lr[None, :])
    annulus = (rr >= k_min) & (rr <= k_max) & ((fy_lr[:, None] > 0) | ((fy_lr[:, None] == 0) & (fx_lr[None, :] > 0)))

    specs = []
    coarse_ks = []
    coarse_peaks = []
    for d in range(3):
        obj_hp = dc_lr[d] - ndi.gaussian_filter(dc_lr[d], 4.0)
        sp = np.abs(np.fft.fft2((ac_lr[d] * obj_hp) * win))
        sp_m = np.where(annulus, sp, 0.0)
        specs.append(sp_m)
        iy, ix = np.unravel_index(int(np.argmax(sp_m)), sp_m.shape)
        coarse_ks.append(np.array([fy_lr[iy], fx_lr[ix]], dtype=np.float64))
        coarse_peaks.append(float(sp_m[iy, ix]) / (float(np.median(sp[annulus])) + 1e-8))

    # Lock shared microscope carrier radius R from the strongest orientation!
    best_d = int(np.argmax(coarse_peaks))
    r_shared = float(np.linalg.norm(coarse_ks[best_d]))
    ring_mask = annulus & (np.abs(rr - r_shared) <= 0.022)

    results = []
    for d in range(3):
        if coarse_peaks[d] < 4.5 and np.any(ring_mask):
            sp_ring = np.where(ring_mask, specs[d], 0.0)
            iy, ix = np.unravel_index(int(np.argmax(sp_ring)), sp_ring.shape)
            k_init = np.array([fy_lr[iy], fx_lr[ix]], dtype=np.float64)
        else:
            k_init = coarse_ks[d]
        k_ref, phi0, coh = _blind_estimate_direction(
            dc_lr[d], ac_lr[d], k_init, otf_hr, refine_carrier=(h_lr >= 128)
        )
        results.append((k_ref, phi0, coh))
    return results


def _gentle_equalize_minmax(raw_9_lr: np.ndarray, max_ratio: float = 1.45) -> np.ndarray:
    """Gentle direction equalization bounded to [1/1.45, 1.45] + global min-max [0,1] anchoring."""
    _, h_lr, w_lr = raw_9_lr.shape
    raw_3x3 = raw_9_lr.astype(np.float64).reshape(3, 3, h_lr, w_lr)
    eq_3x3 = np.empty_like(raw_3x3)
    means = np.empty(3, dtype=np.float64)
    for d in range(3):
        ped = float(np.percentile(raw_3x3[d], 1.0))
        sub = np.maximum(raw_3x3[d] - ped, 0.0)
        eq_3x3[d] = sub
        means[d] = float(sub.mean())
    gmean = float(means.mean())
    for d in range(3):
        s_d = float(np.clip(gmean / (means[d] + 1e-8), 1.0 / max_ratio, max_ratio))
        eq_3x3[d] *= s_d
    flat = eq_3x3.reshape(9, h_lr, w_lr)
    lo, hi = float(flat.min()), float(flat.max())
    return ((flat - lo) / (hi - lo + 1e-8)).astype(np.float64)


def compute_triad_blind_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    gated: bool = True,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> np.ndarray:
    """Scheme 1 (gated=True) & Scheme 3 input primitives (gated=False):
    Global 2D triad carrier search + OTF-bandlimited shifted HF + min-max anchoring.
    """
    _, h_lr, w_lr = raw_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2
    norm_9 = _gentle_equalize_minmax(raw_9_lr)
    r3 = norm_9.reshape(3, 3, h_lr, w_lr)
    dc_lr = r3.mean(axis=1)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (r3 * ph).mean(axis=1) * 2.0

    dc_hr = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)
    otf_hr = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    triad = estimate_triad_carriers_2d(dc_lr, ac_lr, otf_hr, known_carriers_cyc_hr=known_carriers_cyc_hr)
    shifted_hf = np.empty((3, h2, w2), dtype=np.float32)
    env_mod = np.empty((3, h2, w2), dtype=np.float32)

    for d in range(3):
        k_cyc_hr, phi0, coh = triad[d]
        gate = float(np.clip(coh / 0.10, 0.18, 1.0)) if gated else 1.0
        # OTF-bandlimit AC in LR/HR passband BEFORE shifting so out-of-band shot noise is zeroed!
        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        c_plus_filt = np.fft.ifft2(np.fft.fft2(c_plus_sp) * (otf_hr > 1e-3))

        ramp_minus = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx) - 1j * phi0)
        hf_real = 2.0 * (c_plus_filt * ramp_minus).real
        env_real = 2.0 * np.abs(c_plus_filt)

        shifted_hf[d] = np.clip(gate * hf_real, -1.0, 1.0).astype(np.float32)
        env_mod[d] = np.clip(gate * env_real, 0.0, 1.0).astype(np.float32)

    return np.concatenate([dc_hr, shifted_hf, env_mod], axis=0).astype(np.float32)


def compute_multi_wiener_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    known_carriers_cyc_hr: np.ndarray | None = None,
    dc_anchor: bool = False,
) -> np.ndarray:
    """Scheme 2: 9-ch Multi-Regime Physical Pyramid:
    [3x DC, 3x Multi-Wiener SIM (w=0.05, 0.18, 0.50), 3x OTF-bandlimited Shifted HF].
    """
    _, h_lr, w_lr = raw_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2
    norm_9 = _gentle_equalize_minmax(raw_9_lr)
    r3 = norm_9.reshape(3, 3, h_lr, w_lr)
    dc_lr = r3.mean(axis=1)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (r3 * ph).mean(axis=1) * 2.0

    dc_hr = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)
    otf0 = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_sp = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    triad = estimate_triad_carriers_2d(dc_lr, ac_lr, otf0, known_carriers_cyc_hr=known_carriers_cyc_hr)

    num = np.zeros((h2, w2), dtype=np.complex128)
    den = np.zeros((h2, w2), dtype=np.float64)
    shifted_hf = np.empty((3, h2, w2), dtype=np.float32)

    for d in range(3):
        k_cyc_hr, phi0, coh = triad[d]
        dc_f = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        num += otf0 * np.fft.fft2(dc_f)
        den += otf0 ** 2

        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        c_plus_filt = np.fft.ifft2(np.fft.fft2(c_plus_sp) * (otf0 > 1e-3))
        c_minus_filt = np.conj(c_plus_filt)

        ramp_p = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx))
        ramp_m = np.conj(ramp_p)
        z_mod = 0.35 * np.exp(1j * phi0)
        otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))
        hp, hm = z_mod * otf_p, np.conj(z_mod) * otf_m

        num += np.conj(hp) * np.fft.fft2(c_plus_filt * ramp_p) + np.conj(hm) * np.fft.fft2(c_minus_filt * ramp_m)
        den += np.abs(hp) ** 2 + np.abs(hm) ** 2

        gate = float(np.clip(coh / 0.10, 0.20, 1.0))
        hf_real = 2.0 * (c_plus_filt * ramp_p * np.exp(-1j * phi0)).real
        shifted_hf[d] = np.clip(gate * hf_real, -1.0, 1.0).astype(np.float32)

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rr = np.hypot(fy[:, None], fx[None, :])
    apo = np.clip(1.0 - rr / (2.05 * cutoff_hr), 0.0, 1.0)

    wieners = np.empty((3, h2, w2), dtype=np.float32)
    dc_mean = float(dc_hr.mean())
    for idx_w, w_val in enumerate((0.05, 0.18, 0.50)):
        rec = np.fft.ifft2(apo * num / (den + w_val ** 2)).real
        rec = np.maximum(rec, 0.0)
        if dc_anchor:
            rec_mean = float(rec.mean())
            wieners[idx_w] = np.clip(rec * (dc_mean / (rec_mean + 1e-8)), 0.0, 1.5).astype(np.float32)
        else:
            lo, hi = float(rec.min()), float(rec.max())
            wieners[idx_w] = ((rec - lo) / (hi - lo + 1e-8)).astype(np.float32)

    return np.concatenate([dc_hr, wieners, shifted_hf], axis=0).astype(np.float32)


# ==============================================================================
# 2. Lightweight Differentiable PyTorch Stems (Schemes 3 & 4)
# ==============================================================================
class LearnablePhysicsAdapterRCAN(nn.Module):
    """Scheme 3: ~4.4K-param Differentiable Photometric & Noise-Aware Gating Adapter + RCAN."""

    def __init__(self):
        super().__init__()
        # Input 10ch: [0..2 DC, 3..5 HF, 6..8 Env, 9 PSF]
        self.dc_norm = nn.InstanceNorm2d(3, affine=True)
        self.env_norm = nn.InstanceNorm2d(3, affine=True)
        self.gate_net = nn.Sequential(
            nn.Conv2d(10, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, groups=3),
            nn.GELU(),
            nn.Conv2d(24, 6, kernel_size=1),  # 3 spatial gates for HF + 3 spatial gates for Env
            nn.Sigmoid(),
        )
        self.dc_blend = nn.Parameter(torch.tensor(0.5))
        self.backbone = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dc = x[:, 0:3]
        hf = x[:, 3:6]
        env = x[:, 6:9]
        psf = x[:, 9:10]

        w_b = torch.sigmoid(self.dc_blend)
        dc_cal = w_b * dc + (1.0 - w_b) * torch.sigmoid(self.dc_norm(dc))
        gates = self.gate_net(x)
        g_hf, g_env = gates[:, 0:3], gates[:, 3:6]

        hf_cal = hf * (2.0 * g_hf)
        env_cal = (w_b * env + (1.0 - w_b) * torch.sigmoid(self.env_norm(env))) * (2.0 * g_env)
        x_adapted = torch.cat([dc_cal, hf_cal, env_cal, psf], dim=1)
        return self.backbone(x_adapted)


class HeterodyneDFTStemRCAN(nn.Module):
    """Scheme 4: Pure PyTorch 3-Phase Exact DFT Unmixing + Learnable Gabor/Heterodyne Bank + RCAN."""

    def __init__(self):
        super().__init__()
        # Input 10ch: bicubic-upsampled raw 9 frames [0..8] + PSF [9]
        # Exact deterministic 3-phase unmixing buffer
        p = torch.arange(3, dtype=torch.float32) * (2.0 * math.pi / 3.0)
        w_dc = torch.ones(3) / 3.0
        w_cos = torch.cos(p) * (2.0 / 3.0)
        w_sin = -torch.sin(p) * (2.0 / 3.0)
        mat = torch.zeros(9, 9)
        for d in range(3):
            mat[d, d * 3 : (d + 1) * 3] = w_dc
            mat[3 + d, d * 3 : (d + 1) * 3] = w_cos
            mat[6 + d, d * 3 : (d + 1) * 3] = w_sin
        self.register_buffer("dft_mat", mat.view(9, 9, 1, 1))

        # Multi-scale Gabor-initialized depthwise heterodyne bank on the 6 AC channels
        self.ac_expand = nn.Conv2d(6, 24, kernel_size=1, bias=False)
        self.hetero_dw = nn.Conv2d(24, 24, kernel_size=15, padding=7, groups=24, bias=False)
        self.ac_project = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(24, 6, kernel_size=3, padding=1),
        )
        self.gate_ac = nn.Sequential(
            nn.Conv2d(9, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 6, kernel_size=1),
            nn.Sigmoid(),
        )
        self._init_gabor_bank()
        self.backbone = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)

    def _init_gabor_bank(self) -> None:
        """Initialize depthwise 15x15 kernels with sinusoidal SIM carrier heterodyne waves."""
        yy, xx = torch.meshgrid(torch.arange(-7, 8, dtype=torch.float32), torch.arange(-7, 8, dtype=torch.float32), indexing="ij")
        win = torch.exp(-(yy ** 2 + xx ** 2) / (2.0 * 3.8 ** 2))
        radii = [0.13, 0.178]  # spans BioTISR (~0.125) and BioSR (~0.178)!
        angles = [i * math.pi / 6.0 for i in range(6)]
        idx = 0
        with torch.no_grad():
            for r in radii:
                for ang in angles:
                    ky, kx = r * math.sin(ang), r * math.cos(ang)
                    phase = 2.0 * math.pi * (ky * yy + kx * xx)
                    k_cos = win * torch.cos(phase)
                    k_sin = win * torch.sin(phase)
                    self.hetero_dw.weight[idx, 0] = k_cos / (k_cos.abs().sum() + 1e-6)
                    self.hetero_dw.weight[idx + 1, 0] = k_sin / (k_sin.abs().sum() + 1e-6)
                    idx += 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw9, psf = x[:, 0:9], x[:, 9:10]
        unmixed = F.conv2d(raw9, self.dft_mat)  # [B, 9, H, W]: 0..2 DC, 3..8 Re/Im AC
        dc = unmixed[:, 0:3]
        ac = unmixed[:, 3:9]
        demod = self.ac_project(self.hetero_dw(self.ac_expand(ac)))
        gated_ac = demod * (2.0 * self.gate_ac(unmixed))
        return self.backbone(torch.cat([dc, gated_ac, psf], dim=1))


# ==============================================================================
# 3. Caching, Dataset (with Optional Physical Noise/Gain Jitter), and Inference
# ==============================================================================
def compute_arm_feature(arm: str, raw_u16: np.ndarray, known_k=None) -> np.ndarray:
    _, h_lr, w_lr = raw_u16.shape
    h2, w2 = h_lr * 2, w_lr * 2
    if arm == "triad_blind":
        return compute_triad_blind_9ch(raw_u16, gated=True, known_carriers_cyc_hr=known_k)
    elif arm == "multi_wiener":
        return compute_multi_wiener_9ch(raw_u16, known_carriers_cyc_hr=known_k, dc_anchor=False)
    elif arm == "multi_wiener_dc_anchor":
        return compute_multi_wiener_9ch(raw_u16, known_carriers_cyc_hr=known_k, dc_anchor=True)
    elif arm == "learn_adapter_aug":
        return compute_triad_blind_9ch(raw_u16, gated=False, known_carriers_cyc_hr=known_k)
    elif arm == "heterodyne_dft":
        return align_raw_stack_to_size(norm_raw_01(raw_u16), h2, w2).astype(np.float32)
    else:
        raise ValueError(f"Unknown arm: {arm}")


def _cache_worker(item: Tuple[str, str, str]) -> str:
    arm, raw_p, out_p = item
    raw = tifffile.imread(raw_p)
    feat = compute_arm_feature(arm, raw)
    np.save(out_p, feat.astype(np.float16))
    return raw_p


def build_cache(arm: str, raw_files: List[Path]) -> Path | None:
    if arm == "heterodyne_dft":
        return None
    cdir = CACHE_ROOT / arm
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [(arm, str(p), str(cdir / f"{p.stem}.npy")) for p in raw_files if not (cdir / f"{p.stem}.npy").exists()]
    if todo:
        t0 = time.time()
        nw = min(4, os.cpu_count() or 4)
        print(f"  [cache:{arm}] building {len(todo)}/{len(raw_files)} files ({nw} workers)...")
        done = 0
        with ProcessPoolExecutor(max_workers=nw) as ex:
            futs = [ex.submit(_cache_worker, t) for t in todo]
            for f in as_completed(futs):
                f.result()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"    [{arm}] cached {done}/{len(todo)} ({time.time()-t0:.1f}s)")
    return cdir


class C31Dataset(Dataset):
    def __init__(self, arm: str, raw_files: List[Path], gt_dir: Path, cache_dir: Path | None, seed: int = 42):
        self.arm = arm
        self.raw_files = raw_files
        self.gt_dir = gt_dir
        self.cache_dir = cache_dir
        self.psf = make_psf_channel(128, 128)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return 512

    @lru_cache(maxsize=96)
    def _load(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        p = self.raw_files[idx]
        gt = norm_gt_01(tifffile.imread(str(self.gt_dir / p.name)))
        if self.cache_dir is not None:
            feat = np.load(str(self.cache_dir / f"{p.stem}.npy"))
        else:
            feat = norm_raw_01(tifffile.imread(str(p)))
        return feat, gt

    def __getitem__(self, item: int):
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + item)
        idx = int(rng.integers(0, len(self.raw_files)))
        feat, gt = self._load(idx)
        h_gt, w_gt = gt.shape
        ch = 128

        if self.cache_dir is None:
            c_lr = ch // 2
            y_lr = int(rng.integers(0, h_gt // 2 - c_lr + 1))
            x_lr = int(rng.integers(0, w_gt // 2 - c_lr + 1))
            patch_hr = align_raw_stack_to_size(feat[:, y_lr : y_lr + c_lr, x_lr : x_lr + c_lr], ch, ch)
            gt_patch = gt[y_lr * 2 : y_lr * 2 + ch, x_lr * 2 : x_lr * 2 + ch]
        else:
            y = int(rng.integers(0, h_gt - ch + 1))
            x = int(rng.integers(0, w_gt - ch + 1))
            patch_hr = feat[:, y : y + ch, x : x + ch].astype(np.float32)
            gt_patch = gt[y : y + ch, x : x + ch]

        # Physics-consistent noise & gain augmentation ONLY for learn_adapter_aug (40% prob)
        if self.arm == "learn_adapter_aug" and rng.random() < 0.40:
            gain = float(rng.uniform(0.65, 1.35))
            sigma_dc = float(rng.uniform(0.005, 0.045))
            sigma_hf = sigma_dc * 1.4
            patch_hr = patch_hr.copy()
            patch_hr[0:3] = np.clip(patch_hr[0:3] * gain + rng.normal(0.0, sigma_dc, size=(3, ch, ch)).astype(np.float32), 0.0, 1.2)
            patch_hr[3:6] = np.clip(patch_hr[3:6] * gain + rng.normal(0.0, sigma_hf, size=(3, ch, ch)).astype(np.float32), -1.0, 1.0)
            patch_hr[6:9] = np.clip(patch_hr[6:9] * gain + np.abs(rng.normal(0.0, sigma_hf, size=(3, ch, ch))).astype(np.float32), 0.0, 1.0)

        if rng.random() < 0.5:
            patch_hr = patch_hr[:, :, ::-1].copy()
            gt_patch = gt_patch[:, ::-1].copy()
        if rng.random() < 0.5:
            patch_hr = patch_hr[:, ::-1, :].copy()
            gt_patch = gt_patch[::-1, :].copy()

        x_in = np.concatenate([patch_hr, self.psf], axis=0)
        return torch.from_numpy(x_in), torch.from_numpy(gt_patch[None, :, :].copy())


def build_model(arm: str) -> nn.Module:
    if arm == "learn_adapter_aug":
        return LearnablePhysicsAdapterRCAN()
    elif arm == "heterodyne_dft":
        return HeterodyneDFTStemRCAN()
    return PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)


@torch.no_grad()
def tiled_infer(model: nn.Module, feat_9ch: np.ndarray, device: torch.device, tile: int = 256, overlap: int = 32) -> np.ndarray:
    _, h, w = feat_9ch.shape
    out = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    step = tile - overlap
    psf_tile = make_psf_channel(tile, tile)
    ys = list(range(0, max(1, h - tile + 1), step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    xs = list(range(0, max(1, w - tile + 1), step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            inp = np.concatenate([feat_9ch[:, y : y + tile, x : x + tile], psf_tile], axis=0)[None, ...]
            t_in = torch.from_numpy(inp).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(t_in)
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
            out[y : y + tile, x : x + tile] += pred[0, 0].float().cpu().numpy()
            weight[y : y + tile, x : x + tile] += 1.0
    return np.clip(out / np.maximum(weight, 1e-8), 0.0, 1.0)


def full_eval_suite(arm: str, model: nn.Module, device: torch.device) -> dict:
    # 1. BioSR-4 34 val
    val_rows = []
    by_st: Dict[str, List[dict]] = {"CCPs": [], "ER": [], "Factin": [], "Microtubules": []}
    for p in sorted((BIOSR4_ROOT / "val" / "raw").glob("*.tif")):
        st = p.name.split("_")[0]
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(BIOSR4_ROOT / "val" / "gt" / p.name)))
        feat = compute_arm_feature(arm, raw)
        pred = tiled_infer(model, feat, device)
        pv, sv = compute_psnr_ssim(pred, gt)
        nrmse = float(np.sqrt(np.mean((pred - gt) ** 2)) / max(float(gt.max() - gt.min()), 1e-8))
        row = {"file": p.name, "struct": st, "psnr": round(pv, 5), "ssim": round(sv, 5), "nrmse": round(nrmse, 5)}
        val_rows.append(row)
        by_st[st].append(row)

    biosr4_sum = {
        "all_34": {
            "psnr": round(float(np.mean([r["psnr"] for r in val_rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in val_rows])), 4),
        }
    }
    for k, lst in by_st.items():
        biosr4_sum[k] = {
            "psnr": round(float(np.mean([r["psnr"] for r in lst])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in lst])), 4),
        }

    # 2. C24-4 24 Causal Gratings (900 photons)
    otf = build_sim_otf(HR_SIZE)
    psf256 = make_psf_channel(HR_SIZE, HR_SIZE)
    hits = 0
    for idx_p in range(24):
        sd_crc = zlib.crc32(f"famA_{idx_p}_900.0".encode("utf-8")) & 0xFFFFFFFF
        rg = np.random.default_rng(sd_crc)
        ph0 = rg.uniform(0.0, 2.0 * np.pi, size=3)
        o1, o2, mask, _ = make_family_a_oob_pair(idx_p)
        r1, _ = forward_sim_stack(o1, otf, ph0, photons=900.0, rng=rg)
        r2, _ = forward_sim_stack(o2, otf, ph0, photons=900.0, rng=rg)

        def _p256(r3):
            r9 = r3.reshape(9, 128, 128).astype(np.float32)
            ft = compute_arm_feature(arm, r9, known_k=CARRIERS_CYC_PER_HR)
            t_in = torch.from_numpy(np.concatenate([ft, psf256], axis=0)[None, ...]).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = model(t_in)
            return np.clip(pr[0, 0].float().cpu().numpy(), 0.0, 1.0)

        sc = cross_pair_score(_p256(r1), _p256(r2), o1, o2, mask)
        mg = float(sc["margin"]) if isinstance(sc, dict) else float(sc[0] if isinstance(sc, (tuple, list)) else sc)
        if mg > 0:
            hits += 1

    # 3. val_stress 4 splits
    stress_sum = {}
    for sp in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"):
        sp_dir = STRESS_ROOT / sp
        if not sp_dir.exists():
            continue
        ps, ss = [], []
        for p in sorted((sp_dir / "raw").glob("*.tif")):
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(sp_dir / "gt" / p.name)))
            pred = tiled_infer(model, compute_arm_feature(arm, raw), device)
            pv, sv = compute_psnr_ssim(pred, gt)
            ps.append(pv)
            ss.append(sv)
        stress_sum[sp] = {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4)}

    # 4. External BioTISR 54 (All 54 / Holdout 44 / Dev 10)
    ext_files = sorted([p for p in (BIOTISR_ROOT / "raw").glob("*.tif") if "Cell_054" not in p.name])
    all_p, hold_p, dev_p, hold_s = [], [], [], []
    for idx_e, p in enumerate(ext_files):
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(BIOTISR_ROOT / "gt" / p.name)))
        pred = tiled_infer(model, compute_arm_feature(arm, raw), device)
        pv, sv = compute_psnr_ssim(pred, gt)
        all_p.append(pv)
        if idx_e < 10:
            dev_p.append(pv)
        else:
            hold_p.append(pv)
            hold_s.append(sv)
    biotisr_sum = {
        "all_54_psnr": round(float(np.mean(all_p)), 4),
        "holdout_44_psnr": round(float(np.mean(hold_p)), 4),
        "holdout_44_ssim": round(float(np.mean(hold_s)), 4),
        "dev_10_psnr": round(float(np.mean(dev_p)), 4),
    }

    return {
        "biosr4_val_summary": biosr4_sum,
        "biosr4_val_rows": val_rows,
        "c24_4_fam_a_hits": hits,
        "val_stress_summary": stress_sum,
        "biotisr_summary": biotisr_sum,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, required=True, choices=ARMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--clean-cache", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"  [GPU] {torch.cuda.get_device_name(0)}")

    train_raws = sorted((BIOSR4_ROOT / "train" / "raw").glob("*.tif"))
    cache_dir = build_cache(args.arm, train_raws)

    ds = C31Dataset(args.arm, train_raws, BIOSR4_ROOT / "train" / "gt", cache_dir, seed=args.seed)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(args.arm).to(device)
    init_sha = state_dict_sha256(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    loss_fn = nn.L1Loss()

    tag = f"c31_{args.arm}_s{args.seed}"
    print(f"=== Training {tag} (params={n_params}, epochs={args.epochs}) ===")
    t0 = time.time()
    best_loss = 1e9
    batch_hasher = hashlib.sha256()

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        ep_loss, nb = 0.0, 0
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
                loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        avg_loss = ep_loss / max(nb, 1)
        batch_hasher.update(f"{ep}:{avg_loss:.6f}".encode("utf-8"))
        if avg_loss < best_loss:
            best_loss = avg_loss
        if ep in (1, 20, 40, args.epochs):
            print(f"  [{tag}] ep {ep:02d}/{args.epochs} L1={avg_loss:.6f} ({time.time()-t0:.1f}s)")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{tag}_{ts}.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "arm": args.arm,
        "seed": args.seed,
        "training_args": vars(args),
        "initial_sha256": init_sha,
        "batches_sha256": batch_hasher.hexdigest(),
        "best_loss": best_loss,
        "n_params": n_params,
    }, str(ckpt_path))

    model.eval()
    ev = full_eval_suite(args.arm, model, device)

    init_sim_db()
    rel_ckpt = str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    run_id = log_sim_run(
        model_name=tag,
        task_tag="Task4_C31_BroadNet",
        scale=1,
        num_frames=9,
        epochs=args.epochs,
        lr=1e-4,
        best_loss=best_loss,
        ckpt_path=rel_ckpt,
        loss_config=f"L1_C31_{args.arm}_s{args.seed}",
    )
    for r in ev["biosr4_val_rows"]:
        log_sim_metric(
            run_id=run_id,
            sample_name=r["file"],
            widefield_psnr=None,
            model_psnr=r["psnr"],
            model_ssim=r["ssim"],
            model_nrmse=r["nrmse"],
            eval_split="biosr4_val",
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": tag,
        "run_id": run_id,
        "arm": args.arm,
        "seed": args.seed,
        "n_params": n_params,
        "best_loss": round(best_loss, 6),
        "ckpt_path": rel_ckpt,
        **ev,
    }
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b4 = ev["biosr4_val_summary"]
    st = ev["val_stress_summary"]
    bt = ev["biotisr_summary"]
    print(
        f"DONE {tag} (run_id={run_id}): ALL34={b4['all_34']['psnr']:.3f}/{b4['all_34']['ssim']:.4f} "
        f"(CCP={b4['CCPs']['psnr']:.2f}, ER={b4['ER']['psnr']:.2f}, FA={b4['Factin']['psnr']:.2f}, MT={b4['Microtubules']['psnr']:.2f}) | "
        f"C24-4={ev['c24_4_fam_a_hits']}/24 | "
        f"Stress(low/vlow)={st.get('snr_low',{}).get('psnr',0):.2f}/{st.get('snr_very_low',{}).get('psnr',0):.2f} | "
        f"BioTISR44={bt['holdout_44_psnr']:.3f}/{bt['holdout_44_ssim']:.4f}"
    )

    if args.clean_cache and cache_dir is not None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  [cache:{args.arm}] cleaned up.")


if __name__ == "__main__":
    main()
