"""
C27 BioSR-4 Controlled Training & Evaluation Runner (Optics Express).

Supports 5 controlled arms under identical 60-epoch, 512 patches/epoch, 128px HR crop,
batch 8, L1 loss, Adam lr=1e-4, cosine annealing, bfloat16 AMP protocol:
  1. full9          : Raw 9-frame bicubic -> PIDLsLSSIM_RCAN
  2. dfcan_1x       : Raw 9-frame bicubic -> DFCAN-1x (2.49M params)
  3. sim_demod_rcan : Classical SIM_Demod (train-only params, raw output) -> PIDLsLSSIM_RCAN
  4. fullstem       : C25 BlindDemodGatedStem -> PIDLsLSSIM_RCAN
  5. eq_fullstem    : C27 Direction-Equalized EqFullStem -> PIDLsLSSIM_RCAN

Evaluates:
  - BioSR-4 val (34 fields: 8 CCPs, 10 ER, 8 F-actin, 8 Microtubules)
  - External BioTISR 54 (All 54 / Holdout 44 / Dev 10)
Logs full metadata & per-sample metrics to db/sim_experiments.db and saves per-arm JSON.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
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
from Task4.PI_sLSSIM.c25_demod_stem import (
    DEFAULT_CARRIERS_CYC_PER_HR,
    _blind_estimate_direction,
    compute_adapt_blind_demod_9ch,
    compute_blind_demod_gated_9ch,
    compute_eq_blind_demod_gated_9ch,
)
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN, align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c26_dfcan_1x import DFCAN1x

BIOSR4_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "biosr4"
BIOTISR_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr"
CACHE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c27_cache"
OUT_JSON_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c27_results"
CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def state_dict_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


def make_psf_channel(h: int, w: int, sigma: float = 1.5) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma))
    g /= max(float(g.max()), 1e-8)
    return g[None, :, :].astype(np.float32)


def norm_raw_01(raw: np.ndarray) -> np.ndarray:
    f = raw.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    return (f - lo) / (hi - lo + 1e-8)


def norm_gt_01(gt: np.ndarray) -> np.ndarray:
    f = gt.astype(np.float32)
    if f.max() > 1.5:
        f = f / 65535.0
    return np.clip(f, 0.0, 1.0)


def compute_psnr_ssim(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    p = np.clip(pred.astype(np.float64), 0.0, 1.0)
    g = np.clip(gt.astype(np.float64), 0.0, 1.0)
    mse = float(np.mean((p - g) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    # Fast global-window SSIM (matching Task4 evaluation)
    from skimage.metrics import structural_similarity as ssim
    s = float(ssim(g, p, data_range=1.0))
    return psnr, s


def sim_demod_generic(raw_u16: np.ndarray, cutoff_hr: float = 0.19, wiener_w: float = 0.18, z_mod: float = 0.35) -> np.ndarray:
    """Shape-agnostic blind classical SIM_Demod (same physics as classical_sim_suite, works for 502x502, 758x758, etc.)."""
    _, h_lr, w_lr = raw_u16.shape
    h2, w2 = h_lr * 2, w_lr * 2
    raw_3x3 = raw_u16.astype(np.float64).reshape(3, 3, h_lr, w_lr)

    # Pedestal subtraction + per-orientation energy equalization (same as classical_sim_suite)
    eq_3x3 = np.empty_like(raw_3x3)
    means = np.empty(3, dtype=np.float64)
    for d in range(3):
        ped = float(np.percentile(raw_3x3[d], 1.0))
        sub = np.maximum(raw_3x3[d] - ped, 0.0)
        eq_3x3[d] = sub
        means[d] = float(sub.mean())
    gmean = float(means.mean())
    for d in range(3):
        eq_3x3[d] *= float(np.clip(gmean / (means[d] + 1e-8), 0.5, 2.0))

    dc_lr = eq_3x3.mean(axis=1)
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (eq_3x3 * ph_vec).mean(axis=1) * 2.0

    otf0 = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_sp = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    num = np.zeros((h2, w2), dtype=np.complex128)
    den = np.zeros((h2, w2), dtype=np.float64)
    for d in range(3):
        dc_hr = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        c0 = np.fft.fft2(dc_hr)
        num += otf0 * c0
        den += otf0 ** 2
        k_cyc_hr, phi0, _ = _blind_estimate_direction(
            dc_lr[d], ac_lr[d], DEFAULT_CARRIERS_CYC_PER_HR[d], otf0, refine_carrier=True
        )
        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        c_minus_sp = np.conj(c_plus_sp)
        z_mod_c = z_mod * np.exp(1j * phi0)
        ramp_p = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx))
        ramp_m = np.conj(ramp_p)
        cp_sh = np.fft.fft2(c_plus_sp * ramp_p)
        cm_sh = np.fft.fft2(c_minus_sp * ramp_m)
        otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))
        hp, hm = z_mod_c * otf_p, np.conj(z_mod_c) * otf_m
        num += np.conj(hp) * cp_sh + np.conj(hm) * cm_sh
        den += np.abs(hp) ** 2 + np.abs(hm) ** 2

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    apo = np.clip(1.0 - rr / (2.0 * cutoff_hr), 0.0, 1.0)
    rec = np.fft.ifft2(apo * num / (den + wiener_w ** 2)).real
    rec = np.maximum(rec, 0.0)
    p_hi = float(np.percentile(rec, 99.95))
    if p_hi > 1e-8:
        rec = rec / p_hi
    return np.clip(rec, 0.0, 1.0).astype(np.float32)


def compute_arm_hr_feature(
    arm: str,
    raw_u16: np.ndarray,
    cutoff_hr: float = 0.19,
    wiener_w: float = 0.18,
    z_mod: float = 0.35,
) -> np.ndarray:
    """Compute HR feature array for a single raw stack (9, H_lr, W_lr)."""
    _, h_lr, w_lr = raw_u16.shape
    h2, w2 = h_lr * 2, w_lr * 2
    if arm in ("full9", "dfcan_1x"):
        rn = norm_raw_01(raw_u16)
        return align_raw_stack_to_size(rn, h2, w2).astype(np.float32)
    elif arm == "fullstem":
        rn = norm_raw_01(raw_u16)
        feat, _ = compute_blind_demod_gated_9ch(rn)
        return feat.astype(np.float32)
    elif arm == "eq_fullstem":
        feat, _ = compute_eq_blind_demod_gated_9ch(raw_u16.astype(np.float32))
        return feat.astype(np.float32)
    elif arm == "adapt_stem":
        feat, _ = compute_adapt_blind_demod_9ch(raw_u16.astype(np.float32))
        return feat.astype(np.float32)
    elif arm == "sim_demod_rcan":
        rec = sim_demod_generic(raw_u16, cutoff_hr=cutoff_hr, wiener_w=wiener_w, z_mod=z_mod)
        return rec[None, :, :]  # (1, H2, W2), broadcast to 9ch at load time
    else:
        raise ValueError(f"Unknown arm: {arm}")


def _cache_one_file(args_tuple: Tuple[str, str, str, float, float, float]) -> str:
    arm, raw_path_str, out_path_str, cutoff_hr, wiener_w, z_mod = args_tuple
    raw = tifffile.imread(raw_path_str)
    feat = compute_arm_hr_feature(arm, raw, cutoff_hr=cutoff_hr, wiener_w=wiener_w, z_mod=z_mod)
    dtype = np.float16 if feat.shape[0] == 9 else np.float32
    np.save(out_path_str, feat.astype(dtype))
    return raw_path_str


def build_arm_cache(
    arm: str,
    raw_files: List[Path],
    cache_key: str | None = None,
    cutoff_hr: float = 0.19,
    wiener_w: float = 0.18,
    z_mod: float = 0.35,
) -> Path | None:
    if arm in ("full9", "dfcan_1x"):
        return None
    cdir = CACHE_ROOT / (cache_key or arm)
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [
        (arm, str(p), str(cdir / f"{p.stem}.npy"), cutoff_hr, wiener_w, z_mod)
        for p in raw_files
        if not (cdir / f"{p.stem}.npy").exists()
    ]
    if todo:
        t0 = time.time()
        n_workers = min(4, os.cpu_count() or 4)
        print(f"  [cache:{arm}] building {len(todo)}/{len(raw_files)} files in parallel ({n_workers} CPU workers)...")
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_cache_one_file, item) for item in todo]
            for f in as_completed(futs):
                f.result()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"    [{arm}] cached {done}/{len(todo)} ({time.time()-t0:.1f}s)")
    return cdir


class BioSR4TrainDataset(Dataset):
    def __init__(
        self,
        arm: str,
        raw_files: List[Path],
        gt_dir: Path,
        cache_dir: Path | None,
        patches_per_epoch: int = 512,
        crop_hr: int = 128,
        seed: int = 42,
    ):
        self.arm = arm
        self.raw_files = raw_files
        self.gt_dir = gt_dir
        self.cache_dir = cache_dir
        self.patches_per_epoch = patches_per_epoch
        self.crop_hr = crop_hr
        self.psf = make_psf_channel(crop_hr, crop_hr)
        self.epoch = 0
        self.seed = seed

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.patches_per_epoch

    @lru_cache(maxsize=64)
    def _load_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        p = self.raw_files[idx]
        gt = norm_gt_01(tifffile.imread(str(self.gt_dir / p.name)))
        if self.cache_dir is not None:
            feat = np.load(str(self.cache_dir / f"{p.stem}.npy"))
        else:
            raw = tifffile.imread(str(p))
            feat = norm_raw_01(raw)  # (9, 502, 502)
        return feat, gt

    def __getitem__(self, item: int):
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + item)
        idx = int(rng.integers(0, len(self.raw_files)))
        feat, gt = self._load_pair(idx)
        h_gt, w_gt = gt.shape
        ch = self.crop_hr

        if self.cache_dir is None:
            # LR crop 64x64 -> bicubic 128x128
            c_lr = ch // 2
            y_lr = int(rng.integers(0, h_gt // 2 - c_lr + 1))
            x_lr = int(rng.integers(0, w_gt // 2 - c_lr + 1))
            patch_lr = feat[:, y_lr : y_lr + c_lr, x_lr : x_lr + c_lr]
            patch_hr = align_raw_stack_to_size(patch_lr, ch, ch)
            gt_patch = gt[y_lr * 2 : y_lr * 2 + ch, x_lr * 2 : x_lr * 2 + ch]
        else:
            y = int(rng.integers(0, h_gt - ch + 1))
            x = int(rng.integers(0, w_gt - ch + 1))
            patch_hr = feat[:, y : y + ch, x : x + ch].astype(np.float32)
            if patch_hr.shape[0] == 1:
                patch_hr = np.repeat(patch_hr, 9, axis=0)
            gt_patch = gt[y : y + ch, x : x + ch]

        # Random HR flips
        if rng.random() < 0.5:
            patch_hr = patch_hr[:, :, ::-1].copy()
            gt_patch = gt_patch[:, ::-1].copy()
        if rng.random() < 0.5:
            patch_hr = patch_hr[:, ::-1, :].copy()
            gt_patch = gt_patch[::-1, :].copy()

        x_in = np.concatenate([patch_hr, self.psf], axis=0)  # (10, ch, ch)
        return torch.from_numpy(x_in), torch.from_numpy(gt_patch[None, :, :].copy())


@torch.no_grad()
def tiled_infer(model: nn.Module, feat_9ch: np.ndarray, device: torch.device, tile: int = 256, overlap: int = 32) -> np.ndarray:
    """Overlap-tile inference for 1004x1004 HR images (fits comfortably in 8GB VRAM)."""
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
            patch = feat_9ch[:, y : y + tile, x : x + tile]
            inp = np.concatenate([patch, psf_tile], axis=0)[None, ...]
            t_in = torch.from_numpy(inp).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(t_in)
                if isinstance(pred, (tuple, list)):
                    pred = pred[0]
            p_np = pred[0, 0].float().cpu().numpy()
            out[y : y + tile, x : x + tile] += p_np
            weight[y : y + tile, x : x + tile] += 1.0
    return np.clip(out / np.maximum(weight, 1e-8), 0.0, 1.0)


def build_model(arm: str) -> nn.Module:
    if arm == "dfcan_1x":
        return DFCAN1x(in_channels=10, out_channels=1)
    return PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)


def eval_biosr4_val(
    arm: str,
    model: nn.Module,
    device: torch.device,
    cutoff_hr: float = 0.19,
    wiener_w: float = 0.18,
    z_mod: float = 0.35,
) -> Tuple[dict, List[dict]]:
    val_raw_dir = BIOSR4_ROOT / "val" / "raw"
    val_gt_dir = BIOSR4_ROOT / "val" / "gt"
    rows = []
    by_struct: Dict[str, List[dict]] = {"CCPs": [], "ER": [], "Factin": [], "Microtubules": []}

    for p in sorted(val_raw_dir.glob("*.tif")):
        struct_name = p.name.split("_")[0]
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(val_gt_dir / p.name)))
        feat = compute_arm_hr_feature(arm, raw, cutoff_hr=cutoff_hr, wiener_w=wiener_w, z_mod=z_mod)
        if feat.shape[0] == 1:
            feat = np.repeat(feat, 9, axis=0)
        pred = tiled_infer(model, feat, device)
        psnr, ssim_v = compute_psnr_ssim(pred, gt)
        nrmse = float(np.sqrt(np.mean((pred - gt) ** 2)) / max(float(gt.max() - gt.min()), 1e-8))
        row = {"file": p.name, "struct": struct_name, "psnr": round(psnr, 5), "ssim": round(ssim_v, 5), "nrmse": round(nrmse, 5)}
        rows.append(row)
        by_struct[struct_name].append(row)

    summary = {
        "all_34": {
            "psnr": round(float(np.mean([r["psnr"] for r in rows])), 5),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        }
    }
    for k, lst in by_struct.items():
        if lst:
            summary[k] = {
                "n": len(lst),
                "psnr": round(float(np.mean([r["psnr"] for r in lst])), 5),
                "ssim": round(float(np.mean([r["ssim"] for r in lst])), 5),
            }
    return summary, rows


def eval_biotisr_54(
    arm: str,
    model: nn.Module,
    device: torch.device,
    cutoff_hr: float = 0.19,
    wiener_w: float = 0.18,
    z_mod: float = 0.35,
) -> dict:
    """Evaluate external BioTISR 54 unique fields (All 54 / Holdout 44 / Dev 10)."""
    raw_dir = BIOTISR_ROOT / "raw"
    gt_dir = BIOTISR_ROOT / "gt"
    if not raw_dir.exists():
        return {}
    # Deduplicate Cell_054 (exact duplicate of Cell_049 in BioTISR source archive)
    files = sorted([p for p in raw_dir.glob("*.tif") if "Cell_054" not in p.name])
    dev_psnrs, hold_psnrs, all_psnrs = [], [], []
    for idx, p in enumerate(files):
        gt_p = gt_dir / p.name
        if not gt_p.exists():
            continue
        raw = tifffile.imread(str(p))
        gt = norm_gt_01(tifffile.imread(str(gt_p)))
        feat = compute_arm_hr_feature(arm, raw, cutoff_hr=cutoff_hr, wiener_w=wiener_w, z_mod=z_mod)
        if feat.shape[0] == 1:
            feat = np.repeat(feat, 9, axis=0)
        pred = tiled_infer(model, feat, device)
        psnr, _ = compute_psnr_ssim(pred, gt)
        all_psnrs.append(psnr)
        if idx < 10:
            dev_psnrs.append(psnr)
        else:
            hold_psnrs.append(psnr)
    return {
        "all_54": round(float(np.mean(all_psnrs)), 5) if all_psnrs else 0.0,
        "holdout_44": round(float(np.mean(hold_psnrs)), 5) if hold_psnrs else 0.0,
        "dev_10": round(float(np.mean(dev_psnrs)), 5) if dev_psnrs else 0.0,
        "n_eval": len(all_psnrs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, required=True, choices=["full9", "dfcan_1x", "sim_demod_rcan", "fullstem", "eq_fullstem", "adapt_stem"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--cutoff-hr", type=float, default=0.19)
    parser.add_argument("--wiener-w", type=float, default=0.18)
    parser.add_argument("--z-mod", type=float, default=0.35)
    parser.add_argument("--tag-prefix", type=str, default="c27")
    parser.add_argument("--task-tag", type=str, default="Task4_C27_BioSR4")
    parser.add_argument("--out-subdir", type=str, default="c27_results")
    parser.add_argument("--clean-cache", action="store_true", help="Delete this arm's cache dir after finishing")
    parser.add_argument("--eval-only-ckpt", type=str, default="", help="Skip training and evaluate/log existing checkpoint")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"  [GPU] Using {torch.cuda.get_device_name(0)} (VRAM {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    train_raws = sorted((BIOSR4_ROOT / "train" / "raw").glob("*.tif"))
    hp_suffix = ""
    if args.arm == "sim_demod_rcan" and (
        abs(args.z_mod - 0.35) > 1e-6 or abs(args.wiener_w - 0.18) > 1e-6 or abs(args.cutoff_hr - 0.19) > 1e-6
    ):
        hp_suffix = f"_z{args.z_mod:.2f}_w{args.wiener_w:.2f}_c{args.cutoff_hr:.2f}".replace(".", "p")
    cache_key = f"{args.arm}{hp_suffix}"
    cache_dir = build_arm_cache(
        args.arm, train_raws, cache_key=cache_key, cutoff_hr=args.cutoff_hr, wiener_w=args.wiener_w, z_mod=args.z_mod
    )

    ds = BioSR4TrainDataset(args.arm, train_raws, BIOSR4_ROOT / "train" / "gt", cache_dir, patches_per_epoch=512, crop_hr=128, seed=args.seed)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(args.arm).to(device)
    init_sha = state_dict_sha256(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    loss_fn = nn.L1Loss()

    tag = f"{args.tag_prefix}_{args.arm}{hp_suffix}_s{args.seed}"
    if args.eval_only_ckpt:
        ckpt_path = Path(args.eval_only_ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = PROJECT_ROOT / ckpt_path
        ckpt_data = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt_data["model_state_dict"])
        init_sha = ckpt_data.get("initial_sha256", init_sha)
        batches_sha = ckpt_data.get("batches_sha256", "")
        best_loss = float(ckpt_data.get("best_loss", 0.0))
        print(f"=== Loaded existing checkpoint for {tag}: {ckpt_path.name} (best_loss={best_loss:.6f}) ===")
    else:
        print(f"=== Training {tag} (params={n_params}, train_files={len(train_raws)}, epochs={args.epochs}) ===")
        t0 = time.time()
        best_loss = 1e9
        batch_hasher = hashlib.sha256()

        for ep in range(1, args.epochs + 1):
            ds.set_epoch(ep)
            model.train()
            ep_loss = 0.0
            n_b = 0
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
                n_b += 1
            sched.step()
            avg_loss = ep_loss / max(n_b, 1)
            batch_hasher.update(f"{ep}:{avg_loss:.6f}".encode("utf-8"))
            if avg_loss < best_loss:
                best_loss = avg_loss
            if ep in (1, 20, 40, args.epochs):
                print(f"  [{tag}] ep {ep:02d}/{args.epochs} L1={avg_loss:.6f} ({time.time()-t0:.1f}s)")

        batches_sha = batch_hasher.hexdigest()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = CKPT_DIR / f"{tag}_{ts}.pth"
        torch.save({
            "model_state_dict": model.state_dict(),
            "arm": args.arm,
            "seed": args.seed,
            "training_args": vars(args),
            "initial_sha256": init_sha,
            "batches_sha256": batches_sha,
            "best_loss": best_loss,
            "scale": 1,
            "lr": 1e-4,
            "num_frames": 9,
            "epochs": args.epochs,
            "n_params": n_params,
        }, str(ckpt_path))

    model.eval()
    val_summary, val_rows = eval_biosr4_val(
        args.arm, model, device, cutoff_hr=args.cutoff_hr, wiener_w=args.wiener_w, z_mod=args.z_mod
    )
    ext_summary = eval_biotisr_54(
        args.arm, model, device, cutoff_hr=args.cutoff_hr, wiener_w=args.wiener_w, z_mod=args.z_mod
    )

    init_sim_db()
    rel_ckpt = str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    run_id = log_sim_run(
        model_name=tag,
        task_tag=args.task_tag,
        scale=1,
        num_frames=9,
        epochs=args.epochs,
        lr=1e-4,
        best_loss=best_loss,
        ckpt_path=rel_ckpt,
        loss_config=f"L1_BioSR4_{args.arm}{hp_suffix}_s{args.seed}",
    )
    for r in val_rows:
        log_sim_metric(
            run_id=run_id,
            sample_name=r["file"],
            widefield_psnr=None,
            model_psnr=r["psnr"],
            model_ssim=r["ssim"],
            model_nrmse=r["nrmse"],
            eval_split="biosr4_val",
        )

    out_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_payload = {
        "tag": tag,
        "run_id": run_id,
        "arm": args.arm,
        "seed": args.seed,
        "cutoff_hr": args.cutoff_hr,
        "wiener_w": args.wiener_w,
        "z_mod": args.z_mod,
        "n_params": n_params,
        "best_loss": round(best_loss, 6),
        "ckpt_path": rel_ckpt,
        "initial_sha256": init_sha,
        "batches_sha256": batches_sha,
        "biosr4_val_summary": val_summary,
        "biosr4_val_rows": val_rows,
        "biotisr_54_summary": ext_summary,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"DONE {tag} (run_id={run_id}): ALL34={val_summary['all_34']['psnr']:.4f} dB / SSIM {val_summary['all_34']['ssim']:.4f} | "
          f"CCP={val_summary['CCPs']['psnr']:.3f}, ER={val_summary['ER']['psnr']:.3f}, "
          f"Factin={val_summary['Factin']['psnr']:.3f}, MT={val_summary['Microtubules']['psnr']:.3f} | "
          f"Ext(54/44/10)={ext_summary.get('all_54',0):.3f}/{ext_summary.get('holdout_44',0):.3f}/{ext_summary.get('dev_10',0):.3f}")

    if args.clean_cache and cache_dir is not None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  [cache:{args.arm}] cleaned up.")


if __name__ == "__main__":
    main()
