"""C32 Suite: Stage 1B Counterfactuals & Track 2 Next-Gen Lightweight Frontends.

Supports --cache-only (build feature cache cleanly) and parallel GPU training across
multiple arms simultaneously on RTX 4060 (8 GB VRAM, ~1.8 GB per process).

Arms:
  Stage 1B (reuses multi_wiener cache):
    - mw_static_ca          : replaces all 30 dynamic CALayers with static learned gamma[64]
    - mw_no_hf_retrain      : channels 6..8 zeroed during training & inference
    - single_w050_retrain   : channels 3..5 = w0.50 repeated 3x, 6..8 zeroed
  Track 2:
    - aniso_diff_wiener     : +0 params, coh^2-weighted DoW + 3x per-orientation Wiener
    - pedestal_decoupled_mw : +0 params, eq=OFF raw DC + eq=ON high-pass Wiener residuals
    - explicit_phys_router  : +131 params, pixel-wise Softmax router over 3 Wiener regimes
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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
from Task4.PI_sLSSIM.pi_slssim_model import CALayer, PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    compute_psnr_ssim,
    make_psf_channel,
    norm_gt_01,
    norm_raw_01,
    state_dict_sha256,
)
from Task4.PI_sLSSIM.run_c31_broadnet import (
    BIOSR4_ROOT,
    BIOTISR_ROOT,
    CKPT_DIR,
    STRESS_ROOT,
    _gentle_equalize_minmax,
    compute_multi_wiener_9ch,
    estimate_triad_carriers_2d,
)

CACHE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c32_cache"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c32_results"

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ARMS = (
    "mw_static_ca",
    "mw_no_hf_retrain",
    "single_w050_retrain",
    "aniso_diff_wiener",
    "pedestal_decoupled_mw",
    "explicit_phys_router",
)


# ==============================================================================
# 1. Next-Gen Physical Feature Builders (Track 2)
# ==============================================================================
def compute_aniso_diff_wiener_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> np.ndarray:
    """Direction 2A (+0 learnable params):
    [0..2: 3x DC, 3: W(0.50), 4: W(0.16)-W(0.50), 5: W(0.04)-W(0.16), 6..8: 3x per-orientation W_d(0.18)].
    Uses coherence-squared orientation weighting in the joint Wiener numerator.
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
    cohs = np.array([max(float(t[2]), 1e-3) for t in triad], dtype=np.float64)
    w_orient = (cohs ** 2) / (float(np.mean(cohs ** 2)) + 1e-8)
    w_orient = np.clip(w_orient, 0.15, 2.5)

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rr = np.hypot(fy[:, None], fx[None, :])
    apo = np.clip(1.0 - rr / (2.05 * cutoff_hr), 0.0, 1.0)

    num_joint = np.zeros((h2, w2), dtype=np.complex128)
    den_joint = np.zeros((h2, w2), dtype=np.float64)
    orient_w = np.empty((3, h2, w2), dtype=np.float32)

    for d in range(3):
        k_cyc_hr, phi0, _ = triad[d]
        dc_f = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        num_d = otf0 * np.fft.fft2(dc_f)
        den_d = otf0 ** 2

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

        ac_num = np.conj(hp) * np.fft.fft2(c_plus_filt * ramp_p) + np.conj(hm) * np.fft.fft2(c_minus_filt * ramp_m)
        ac_den = np.abs(hp) ** 2 + np.abs(hm) ** 2

        # Per-orientation Wiener reconstruction (w=0.18)
        rec_d = np.maximum(np.fft.ifft2(apo * (num_d + ac_num) / (den_d + ac_den + 0.18 ** 2)).real, 0.0)
        lo_d, hi_d = float(rec_d.min()), float(rec_d.max())
        orient_w[d] = ((rec_d - lo_d) / (hi_d - lo_d + 1e-8)).astype(np.float32)

        # Coherence-squared weighted joint accumulation
        num_joint += num_d + w_orient[d] * ac_num
        den_joint += den_d + w_orient[d] * ac_den

    ws = []
    for w_val in (0.50, 0.16, 0.04):
        rec = np.maximum(np.fft.ifft2(apo * num_joint / (den_joint + w_val ** 2)).real, 0.0)
        lo, hi = float(rec.min()), float(rec.max())
        ws.append(((rec - lo) / (hi - lo + 1e-8)).astype(np.float32))

    # Orthogonalized Difference-of-Wiener bands: [W(0.50), W(0.16)-W(0.50), W(0.04)-W(0.16)]
    dow = np.stack([ws[0], ws[1] - ws[0], ws[2] - ws[1]], axis=0).astype(np.float32)
    return np.concatenate([dc_hr, dow, orient_w], axis=0).astype(np.float32)


def compute_pedestal_decoupled_mw_9ch(
    raw_9_lr: np.ndarray,
    cutoff_hr: float = 0.21,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> np.ndarray:
    """Direction 2B (+0 learnable params):
    [0..2: eq=OFF raw norm_raw_01 DC (exact photometric anchor for BioTISR),
     3..5: eq=ON zero-mean high-pass Wiener residuals scaled by raw DC (p99-p10),
     6..8: eq=ON coherence-gated shifted HF].
    """
    _, h_lr, w_lr = raw_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    # Photometric anchor path (eq=OFF, untouched pedestal!)
    raw_01 = norm_raw_01(raw_9_lr)
    dc_raw_lr = raw_01.reshape(3, 3, h_lr, w_lr).mean(axis=1)
    dc_raw_hr = align_raw_stack_to_size(dc_raw_lr.astype(np.float32), h2, w2)
    raw_span = float(np.percentile(dc_raw_hr, 99.0) - np.percentile(dc_raw_hr, 10.0))
    raw_span = max(raw_span, 0.05)

    # Demodulation path (eq=ON, clean frequency separation)
    mw_eq = compute_multi_wiener_9ch(raw_9_lr, cutoff_hr=cutoff_hr, known_carriers_cyc_hr=known_carriers_cyc_hr, dc_anchor=False)
    w_hp = np.empty((3, h2, w2), dtype=np.float32)
    for idx in range(3):
        ch = mw_eq[3 + idx]
        hp = ch - ndi.gaussian_filter(ch, sigma=2.5)
        w_hp[idx] = np.clip(hp * raw_span, -1.0, 1.0).astype(np.float32)

    return np.concatenate([dc_raw_hr, w_hp, mw_eq[6:9]], axis=0).astype(np.float32)


def get_cache_key(arm: str) -> str:
    if arm in ("mw_static_ca", "mw_no_hf_retrain", "single_w050_retrain", "explicit_phys_router"):
        return "multi_wiener"
    return arm


def compute_arm_raw_feature(cache_key: str, raw_u16: np.ndarray, known_k: np.ndarray | None = None) -> np.ndarray:
    if cache_key == "multi_wiener":
        return compute_multi_wiener_9ch(raw_u16, known_carriers_cyc_hr=known_k, dc_anchor=False)
    elif cache_key == "aniso_diff_wiener":
        return compute_aniso_diff_wiener_9ch(raw_u16, known_carriers_cyc_hr=known_k)
    elif cache_key == "pedestal_decoupled_mw":
        return compute_pedestal_decoupled_mw_9ch(raw_u16, known_carriers_cyc_hr=known_k)
    raise ValueError(f"Unknown cache_key: {cache_key}")


def adapt_feature_for_arm(arm: str, feat_9ch: np.ndarray) -> np.ndarray:
    if arm == "mw_no_hf_retrain":
        out = feat_9ch.copy()
        out[6:9] = 0.0
        return out
    elif arm == "single_w050_retrain":
        out = feat_9ch.copy()
        out[3:6] = np.repeat(feat_9ch[5:6], 3, axis=0)
        out[6:9] = 0.0
        return out
    return feat_9ch


# ==============================================================================
# 2. Models: Static-CA Control & Explicit Physical Softmax Router
# ==============================================================================
class StaticCALayer(nn.Module):
    """Input-independent static channel scaling replacing dynamic CALayer."""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.gamma)


def make_static_ca_rcan() -> PIDLsLSSIM_RCAN:
    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)
    for m in model.modules():
        if hasattr(m, "body") and isinstance(m.body, nn.Sequential):
            for idx, sub in enumerate(m.body):
                if isinstance(sub, CALayer):
                    m.body[idx] = StaticCALayer(64)
    return model


class ExplicitPhysRouterRCAN(nn.Module):
    """Direction 2C (+131 learnable params):
    Explicit pixel-wise Softmax router alpha(x,y) over [W(0.05), W(0.18), W(0.50)]
    conditioned on 4 local physical observables (mean, hf_std, grad_mag, local_contrast).
    """

    def __init__(self):
        super().__init__()
        self.router = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=1, bias=True),
        )
        self.backbone = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)

    def compute_alpha(self, x: torch.Tensor) -> torch.Tensor:
        dc = x[:, 0:3].mean(dim=1, keepdim=True)
        w005 = x[:, 3:4]
        w050 = x[:, 5:6]
        # 4 zero-parameter local physical observables
        loc_mean = F.avg_pool2d(dc, kernel_size=9, stride=1, padding=4)
        hf_diff = (w005 - w050).abs()
        loc_hf_std = F.avg_pool2d(hf_diff, kernel_size=9, stride=1, padding=4)
        gx = dc[:, :, :, 1:] - dc[:, :, :, :-1]
        gy = dc[:, :, 1:, :] - dc[:, :, :-1, :]
        grad_mag = F.pad(gx.abs(), (0, 1, 0, 0)) + F.pad(gy.abs(), (0, 0, 0, 1))
        loc_grad = F.avg_pool2d(grad_mag, kernel_size=9, stride=1, padding=4)
        loc_contrast = (dc - loc_mean).abs()
        obs = torch.cat([loc_mean, loc_hf_std, loc_grad, loc_contrast], dim=1)
        return F.softmax(self.router(obs), dim=1)  # [B, 3, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.compute_alpha(x)
        w_stack = x[:, 3:6]
        w_routed = (alpha * w_stack).sum(dim=1, keepdim=True)
        # Feed [3xDC, W_routed, W_0.05 - W_routed, W_0.50 - W_routed, 3xHF, PSF]
        x_in = torch.cat(
            [x[:, 0:3], w_routed, x[:, 3:4] - w_routed, x[:, 5:6] - w_routed, x[:, 6:10]],
            dim=1,
        )
        return self.backbone(x_in)


def build_model(arm: str) -> nn.Module:
    if arm == "mw_static_ca":
        return make_static_ca_rcan()
    elif arm == "explicit_phys_router":
        return ExplicitPhysRouterRCAN()
    return PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)


# ==============================================================================
# 3. Caching, Dataset & Optical Metrics
# ==============================================================================
def _cache_worker(item: Tuple[str, str, str]) -> str:
    ckey, raw_p, out_p = item
    raw = tifffile.imread(raw_p)
    feat = compute_arm_raw_feature(ckey, raw)
    np.save(out_p, feat.astype(np.float16))
    return raw_p


def build_cache(cache_key: str, raw_files: List[Path]) -> Path:
    cdir = CACHE_ROOT / cache_key
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [(cache_key, str(p), str(cdir / f"{p.stem}.npy")) for p in raw_files if not (cdir / f"{p.stem}.npy").exists()]
    if todo:
        t0 = time.time()
        nw = min(2, os.cpu_count() or 2)
        print(f"  [cache:{cache_key}] building {len(todo)}/{len(raw_files)} files ({nw} workers)...")
        done = 0
        with ProcessPoolExecutor(max_workers=nw) as ex:
            futs = [ex.submit(_cache_worker, t) for t in todo]
            for f in as_completed(futs):
                f.result()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"    [{cache_key}] cached {done}/{len(todo)} ({time.time()-t0:.1f}s)")
    return cdir


class C32Dataset(Dataset):
    def __init__(self, arm: str, raw_files: List[Path], gt_dir: Path, cache_dir: Path, seed: int = 42):
        self.arm = arm
        self.raw_files = raw_files
        self.gt_dir = gt_dir
        self.cache_dir = cache_dir
        self.psf = make_psf_channel(128, 128)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return 512

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx)
        fi = int(rng.integers(0, len(self.raw_files)))
        raw_p = self.raw_files[fi]
        feat = np.load(str(self.cache_dir / f"{raw_p.stem}.npy")).astype(np.float32)
        feat = adapt_feature_for_arm(self.arm, feat)
        gt = norm_gt_01(tifffile.imread(str(self.gt_dir / raw_p.name)))
        _, h, w = feat.shape
        y = int(rng.integers(0, h - 128 + 1))
        x = int(rng.integers(0, w - 128 + 1))
        fp = feat[:, y : y + 128, x : x + 128]
        gp = gt[y : y + 128, x : x + 128]
        if rng.random() < 0.5:
            fp = fp[:, :, ::-1].copy()
            gp = gp[:, ::-1].copy()
        if rng.random() < 0.5:
            fp = fp[:, ::-1, :].copy()
            gp = gp[::-1, :].copy()
        inp = np.concatenate([fp, self.psf], axis=0).astype(np.float32)
        return torch.from_numpy(inp), torch.from_numpy(gp[None, ...].astype(np.float32))


def compute_squirrel_rse(pred: np.ndarray, gt: np.ndarray, sigma: float = 2.0) -> float:
    p_b = ndi.gaussian_filter(pred.astype(np.float64), sigma=sigma)
    g_b = ndi.gaussian_filter(gt.astype(np.float64), sigma=sigma)
    pf, gf = p_b.ravel(), g_b.ravel()
    var = float(np.var(pf)) + 1e-12
    a = float(np.cov(pf, gf)[0, 1]) / var
    b = float(gf.mean() - a * pf.mean())
    return float(np.sqrt(np.mean((a * p_b + b - g_b) ** 2)))


def compute_sr_frc_band(pred: np.ndarray, gt: np.ndarray, f_lo: float = 0.22, f_hi: float = 0.34) -> float:
    h, w = pred.shape
    f1 = np.fft.fft2(pred.astype(np.float64))
    f2 = np.fft.fft2(gt.astype(np.float64))
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    rr = np.hypot(fy[:, None], fx[None, :])
    mask = (rr >= f_lo) & (rr <= f_hi)
    num = float(np.sum(np.real(f1[mask] * np.conj(f2[mask]))))
    den = float(np.sqrt(np.sum(np.abs(f1[mask]) ** 2) * np.sum(np.abs(f2[mask]) ** 2)) + 1e-12)
    return num / den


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
            out[y : y + tile, x : x + tile] += pred[0, 0].float().cpu().numpy()
            weight[y : y + tile, x : x + tile] += 1.0
    return np.clip(out / np.maximum(weight, 1e-8), 0.0, 1.0)


def full_eval_suite(arm: str, model: nn.Module, device: torch.device) -> dict:
    ckey = get_cache_key(arm)
    # 1. BioSR-4 34 val (+ optical metrics & timing)
    val_rows = []
    by_st: Dict[str, List[dict]] = {"CCPs": [], "ER": [], "Factin": [], "Microtubules": []}
    gpu_ms_list = []
    for p in sorted((BIOSR4_ROOT / "val" / "raw").glob("*.tif")):
        st = p.name.split("_")[0]
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(BIOSR4_ROOT / "val" / "gt" / p.name)))
        feat = adapt_feature_for_arm(arm, compute_arm_raw_feature(ckey, raw))
        t0 = time.perf_counter()
        pred = tiled_infer(model, feat, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms_list.append((time.perf_counter() - t0) * 1000.0)
        pv, sv = compute_psnr_ssim(pred, gt)
        nrmse = float(np.sqrt(np.mean((pred - gt) ** 2)) / max(float(gt.max() - gt.min()), 1e-8))
        rse = float(compute_squirrel_rse(pred, gt))
        sr_frc = float(compute_sr_frc_band(pred, gt))
        row = {
            "file": p.name, "struct": st,
            "psnr": round(pv, 5), "ssim": round(sv, 5), "nrmse": round(nrmse, 5),
            "rse": round(rse, 5), "sr_frc": round(sr_frc, 5),
        }
        val_rows.append(row)
        by_st[st].append(row)

    biosr4_sum = {
        "all_34": {
            "psnr": round(float(np.mean([r["psnr"] for r in val_rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in val_rows])), 4),
            "rse": round(float(np.mean([r["rse"] for r in val_rows])), 5),
            "sr_frc": round(float(np.mean([r["sr_frc"] for r in val_rows])), 4),
            "gpu_infer_ms": round(float(np.mean(gpu_ms_list)), 2),
        }
    }
    for k, lst in by_st.items():
        biosr4_sum[k] = {
            "psnr": round(float(np.mean([r["psnr"] for r in lst])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in lst])), 4),
        }

    # 2. C24-4 24 Causal Gratings (hits + true normalized margin)
    otf = build_sim_otf(HR_SIZE)
    psf256 = make_psf_channel(HR_SIZE, HR_SIZE)
    hits = 0
    margins = []
    for idx_p in range(24):
        sd_crc = zlib.crc32(f"famA_{idx_p}_900.0".encode("utf-8")) & 0xFFFFFFFF
        rg = np.random.default_rng(sd_crc)
        ph0 = rg.uniform(0.0, 2.0 * np.pi, size=3)
        o1, o2, mask, _ = make_family_a_oob_pair(idx_p)
        r1, _ = forward_sim_stack(o1, otf, ph0, photons=900.0, rng=rg)
        r2, _ = forward_sim_stack(o2, otf, ph0, photons=900.0, rng=rg)

        def _p256(r3):
            r9 = r3.reshape(9, 128, 128).astype(np.float32)
            ft = adapt_feature_for_arm(arm, compute_arm_raw_feature(ckey, r9, known_k=CARRIERS_CYC_PER_HR))
            t_in = torch.from_numpy(np.concatenate([ft, psf256], axis=0)[None, ...]).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = model(t_in)
            return np.clip(pr[0, 0].float().cpu().numpy(), 0.0, 1.0)

        sc = cross_pair_score(_p256(r1), _p256(r2), o1, o2, mask)
        hit = int(sc[0]) if isinstance(sc, (tuple, list)) else int(sc["hit"])
        mg = float(sc[1]) if isinstance(sc, (tuple, list)) else float(sc["margin"])
        hits += hit
        margins.append(round(mg, 5))

    # 3. val_stress 4 splits (with per-field rows!)
    stress_sum = {}
    stress_rows = {}
    for sp in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"):
        sp_dir = STRESS_ROOT / sp
        if not sp_dir.exists():
            continue
        rows_sp = []
        for p in sorted((sp_dir / "raw").glob("*.tif")):
            raw = tifffile.imread(str(p))
            gt = norm_gt_01(tifffile.imread(str(sp_dir / "gt" / p.name)))
            feat = adapt_feature_for_arm(arm, compute_arm_raw_feature(ckey, raw))
            pred = tiled_infer(model, feat, device)
            pv, sv = compute_psnr_ssim(pred, gt)
            rows_sp.append({"file": p.name, "psnr": round(pv, 5), "ssim": round(sv, 5)})
        stress_rows[sp] = rows_sp
        stress_sum[sp] = {
            "psnr": round(float(np.mean([r["psnr"] for r in rows_sp])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in rows_sp])), 4),
        }

    # 4. External BioTISR 54 (with per-field rows!)
    ext_files = sorted([p for p in (BIOTISR_ROOT / "raw").glob("*.tif") if "Cell_054" not in p.name])
    ext_rows = []
    for idx_e, p in enumerate(ext_files):
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(BIOTISR_ROOT / "gt" / p.name)))
        feat = adapt_feature_for_arm(arm, compute_arm_raw_feature(ckey, raw))
        pred = tiled_infer(model, feat, device)
        pv, sv = compute_psnr_ssim(pred, gt)
        ext_rows.append({"file": p.name, "split": "dev10" if idx_e < 10 else "holdout44", "psnr": round(pv, 5), "ssim": round(sv, 5)})

    hold_rows = [r for r in ext_rows if r["split"] == "holdout44"]
    dev_rows = [r for r in ext_rows if r["split"] == "dev10"]
    biotisr_sum = {
        "all_54_psnr": round(float(np.mean([r["psnr"] for r in ext_rows])), 4),
        "holdout_44_psnr": round(float(np.mean([r["psnr"] for r in hold_rows])), 4),
        "holdout_44_ssim": round(float(np.mean([r["ssim"] for r in hold_rows])), 4),
        "dev_10_psnr": round(float(np.mean([r["psnr"] for r in dev_rows])), 4),
    }

    return {
        "biosr4_val_summary": biosr4_sum,
        "biosr4_val_rows": val_rows,
        "c24_4": {"hits": hits, "n": 24, "mean_true_margin": round(float(np.mean(margins)), 5), "margins": margins},
        "val_stress_summary": stress_sum,
        "val_stress_rows": stress_rows,
        "biotisr_summary": biotisr_sum,
        "biotisr_rows": ext_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, required=True, choices=ARMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--clean-cache", action="store_true")
    args = parser.parse_args()

    train_raws = sorted((BIOSR4_ROOT / "train" / "raw").glob("*.tif"))
    ckey = get_cache_key(args.arm)
    cache_dir = build_cache(ckey, train_raws)
    if args.cache_only:
        print(f"[cache-only] {ckey} ready at {cache_dir}")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = C32Dataset(args.arm, train_raws, BIOSR4_ROOT / "train" / "gt", cache_dir, seed=args.seed)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(args.arm).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    init_sha = state_dict_sha256(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    l1 = nn.L1Loss()

    tag = f"c32_{args.arm}_s{args.seed}"
    print(f"=== Training {tag} (params={n_params}, epochs={args.epochs}) ===")
    best_loss = float("inf")
    best_sd = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ds.epoch = ep - 1
        model.train()
        ep_loss = 0.0
        nb = 0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = l1(pred, yb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        ep_loss /= max(nb, 1)
        if ep_loss < best_loss:
            best_loss = ep_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 20, 40, args.epochs):
            print(f"  [{tag}] ep {ep:02d}/{args.epochs} L1={ep_loss:.6f} ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_sd)
    model.eval()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    ckpt_p = CKPT_DIR / f"{tag}_{ts}.pth"
    torch.save(
        {
            "model_state_dict": best_sd,
            "arm": args.arm,
            "seed": args.seed,
            "n_params": n_params,
            "best_loss": best_loss,
            "initial_sha256": init_sha,
            "training_args": vars(args),
        },
        str(ckpt_p),
    )

    ev = full_eval_suite(args.arm, model, device)

    init_sim_db()
    rel_ckpt = str(ckpt_p.relative_to(PROJECT_ROOT)).replace("\\", "/")
    run_id = log_sim_run(
        model_name=tag,
        task_tag="Task4_C32",
        scale=1,
        num_frames=9,
        epochs=args.epochs,
        lr=1e-4,
        best_loss=best_loss,
        loss_config=f"L1_C32_{args.arm}_s{args.seed}",
        ckpt_path=rel_ckpt,
    )
    for r in ev["biosr4_val_rows"]:
        log_sim_metric(
            run_id=run_id,
            sample_name=r["file"],
            widefield_psnr=None,
            model_psnr=r["psnr"],
            model_ssim=r["ssim"],
            model_nrmse=r["nrmse"],
            squirrel_rse=r["rse"],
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
        f"RSE={b4['all_34']['rse']:.4f} FRC={b4['all_34']['sr_frc']:.3f} | "
        f"C24={ev['c24_4']['hits']}/24 (m={ev['c24_4']['mean_true_margin']:.4f}) | "
        f"Stress(low/vlow)={st.get('snr_low',{}).get('psnr',0):.2f}/{st.get('snr_very_low',{}).get('psnr',0):.2f} | "
        f"BioTISR44={bt['holdout_44_psnr']:.3f}/{bt['holdout_44_ssim']:.4f}"
    )

    if args.clean_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  [cache:{ckey}] cleaned up.")


if __name__ == "__main__":
    main()
