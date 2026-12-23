"""C26 P1 (G2): Same-Task, Same-Data, Same-Budget 1x DFCAN Learning Baseline.

Implements a 1x same-resolution Deep Fourier Channel Attention Network (DFCAN-1x,
following Qiao et al., Nature Methods 2021 FCALayer: 2D FFT magnitude global pooling
channel attention + residual groups) taking the exact same 10-channel raw input
(9 bicubic-upsampled raw SIM frames + 1ch PSF) and trained with the exact same
60-epoch, 512 patches/ep, 128px, batch 8, L1, Adam 1e-4, cosine->1e-6, seed=42 protocol.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import time
import zlib

import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    HR_SIZE,
    LR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    linepair_dip_delta,
    make_family_a_oob_pair,
    make_family_b_linepair,
)
from Task4.PI_sLSSIM.audit_external import detect, profiles, sites, splits
from Task4.PI_sLSSIM.pi_slssim_model import (
    align_raw_stack_to_size,
    discover_task4_samples,
    generate_confocal_psf,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)
from Task4.prepare_biotisr import CELLS as BIOTISR_DEV_CELLS, ROOT as BIOTISR_ROOT

MODEL_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
RESULTS_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c26_p0_tmp" / "results"


class FCALayer(nn.Module):
    """Fourier Channel Attention Layer (Qiao et al., Nature Methods 2021)."""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        mid = max(4, channels // reduction)
        self.conv_fft = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            fft_mag = torch.abs(torch.fft.rfft2(x.float(), norm="ortho"))
            fft_mag = torch.log1p(fft_mag)
        feat = self.conv_fft(fft_mag.to(x.dtype))
        w = self.fc(feat.mean(dim=(-2, -1), keepdim=True))
        return x * w


class FCAB(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            FCALayer(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DFCAN1x(nn.Module):
    """1x Same-Resolution DFCAN (10ch -> 1ch, 5 groups x 4 FCABs, ~2.5M params matching RCAN)."""

    def __init__(self, in_channels: int = 10, out_channels: int = 1, features: int = 64, num_groups: int = 5, num_fcab: int = 4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        groups = []
        for _ in range(num_groups):
            blk = [FCAB(features) for _ in range(num_fcab)]
            blk.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True))
            groups.append(nn.Sequential(*blk))
        self.groups = nn.ModuleList(groups)
        self.body_conv = nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True)
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        h = feat
        for g in self.groups:
            h = h + g(h)
        res = self.body_conv(h) + feat
        return self.tail(res)


class RawHRPatchDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], patch_size: int = 128, samples_per_epoch: int = 512):
        self.pairs = pairs
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=2.0)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if idx not in self._cache:
            rp, gp = self.pairs[idx]
            raw = load_raw_sim_stack(rp, expected_frames=9)
            gt = load_grayscale_2d(gp)
            self._cache[idx] = (raw, gt)
        return self._cache[idx]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx = random.randrange(len(self.pairs))
        raw_lr, gt = self._get(s_idx)
        h_lr, w_lr = raw_lr.shape[1], raw_lr.shape[2]
        p = self.patch_size
        rp_sz = p // 2

        use_fg = random.random() < 0.85
        max_tries = 4 if use_fg else 1
        best_rt, best_rl, best_mean = 0, 0, -1.0
        for _ in range(max_tries):
            rt = random.randint(0, h_lr - rp_sz)
            rl = random.randint(0, w_lr - rp_sz)
            cm = float(gt[rt * 2 : rt * 2 + p, rl * 2 : rl * 2 + p].mean())
            if cm > best_mean:
                best_mean = cm
                best_rt, best_rl = rt, rl
            if cm >= 0.002:
                break

        gt_p = gt[best_rt * 2 : best_rt * 2 + p, best_rl * 2 : best_rl * 2 + p].copy()
        pad_t = min(2, best_rt)
        pad_b = min(2, h_lr - (best_rt + rp_sz))
        pad_l = min(2, best_rl)
        pad_r = min(2, w_lr - (best_rl + rp_sz))
        halo = raw_lr[:, best_rt - pad_t : best_rt + rp_sz + pad_b, best_rl - pad_l : best_rl + rp_sz + pad_r]
        up = align_raw_stack_to_size(halo, (rp_sz + pad_t + pad_b) * 2, (rp_sz + pad_l + pad_r) * 2)
        raw_p = up[:, pad_t * 2 : pad_t * 2 + p, pad_l * 2 : pad_l * 2 + p].copy()

        if random.random() < 0.5:
            raw_p = raw_p[:, :, ::-1].copy()
            gt_p = gt_p[:, ::-1].copy()
        if random.random() < 0.5:
            raw_p = raw_p[:, ::-1, :].copy()
            gt_p = gt_p[::-1, :].copy()

        inp10 = np.concatenate([raw_p, self.psf_patch[None, ...]], axis=0).astype(np.float32, copy=False)
        return torch.from_numpy(inp10), torch.from_numpy(gt_p[None, ...].astype(np.float32, copy=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "train"))
    dataset = RawHRPatchDataset(train_pairs, patch_size=128, samples_per_epoch=512)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    model = DFCAN1x(in_channels=10, out_channels=1, features=64, num_groups=5, num_fcab=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    init_h = hashlib.sha256()
    for _k, _v in sorted(model.state_dict().items()):
        init_h.update(_k.encode("utf-8"))
        init_h.update(_v.detach().cpu().numpy().tobytes())
    initial_sha256 = init_h.hexdigest()
    batch_h = hashlib.sha256()

    epochs, lr = 60, 1e-4
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.L1Loss()

    best_loss = float("inf")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in loader:
            batch_h.update(x.numpy().tobytes())
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(x)
                loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
        scheduler.step()
        avg_loss = ep_loss / len(loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
        if ep in (1, 20, 40, epochs):
            print(f"  [c26_dfcan_1x_s{args.seed}] ep {ep:02d}/{epochs} L1={avg_loss:.6f} ({time.time()-t0:.1f}s)", flush=True)

    batches_sha256 = batch_h.hexdigest()
    vtag = f"c26_dfcan_1x_s{args.seed}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = MODEL_DIR / f"pi_slssim_{vtag}_{ts}.pth"
    training_args = {
        "seed": args.seed,
        "epochs": epochs,
        "samples_per_epoch": 512,
        "batch_size": 8,
        "patch_size": 128,
        "lr": lr,
        "scale": 1,
        "num_frames": 9,
        "arch": "DFCAN1x",
        "params": n_params,
        "variant_tag": vtag,
    }
    torch.save({
        "model_state_dict": model.state_dict(),
        "scale": 1,
        "lr": lr,
        "num_frames": 9,
        "psf_sigma": 2.0,
        "input_mode": "full9",
        "variant_tag": vtag,
        "best_loss": best_loss,
        "seed": args.seed,
        "epochs": epochs,
        "training_args": training_args,
        "loss_weights": {"l1": 1.0},
        "initial_sha256": initial_sha256,
        "batches_sha256": batches_sha256,
    }, ckpt_path)

    # Evaluate on BioSR val 16 fields
    val_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "val"))
    rows = []
    mt_hits, mt_le6, mt_fp = 0, 0, 0
    for rp, gp in val_pairs:
        raw_al = align_raw_stack_to_size(load_raw_sim_stack(rp, expected_frames=9), 1004, 1004)
        gt = load_grayscale_2d(gp)
        pred = infer_tiled_raised_cosine(model, raw_al, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)
        entry = {
            "sample": rp.name,
            "kind": rp.stem.split("_")[0],
            "psnr": round(float(psnr(gt, pred, data_range=1.0)), 5),
            "ssim": round(float(ssim(gt, pred, data_range=1.0)), 5),
            "nrmse": round(float(nrmse(gt, pred)), 5),
        }
        if entry["kind"] == "Microtubules":
            a_s, b_s, _ = sites(gt)
            d_gap = a_s[3] - a_s[2]
            hit = detect(profiles(pred, a_s), d_gap)["hit"]
            fp = splits(profiles(pred, b_s)[:, :17])
            mt_hits += int(hit.sum())
            mt_le6 += int((hit & (d_gap <= 6)).sum())
            mt_fp += int(fp.sum())
        rows.append(entry)

    init_sim_db()
    run_id = log_sim_run(
        model_name=f"DFCAN-1x ({vtag})",
        task_tag="Task4",
        scale=1,
        lr=lr,
        num_frames=9,
        epochs=epochs,
        best_loss=best_loss,
        ckpt_path=ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        loss_config=json.dumps({
            "training_args": training_args,
            "loss_weights": {"l1": 1.0},
            "initial_sha256": initial_sha256,
            "batches_sha256": batches_sha256,
        }),
    )
    for r in rows:
        log_sim_metric(run_id=run_id, sample_name=r["sample"], eval_split="val", model_psnr=r["psnr"], model_ssim=r["ssim"], model_nrmse=r["nrmse"])

    ccp = [r["psnr"] for r in rows if r["kind"] == "CCPs"]
    mt = [r["psnr"] for r in rows if r["kind"] == "Microtubules"]

    # External BioTISR 54 / 44 / 10
    ext_files = [f for f in sorted((BIOTISR_ROOT / "raw").glob("Microtubules_Cell_*_level_02.tif")) if "_Cell_054_" not in f.name]
    dev_set = set(BIOTISR_DEV_CELLS)
    ap, hp, dp = [], [], []
    for rp in ext_files:
        cnum = int(rp.stem.split("_")[2])
        raw_al = align_raw_stack_to_size(load_raw_sim_stack(rp, expected_frames=9), 1004, 1004)
        gt = load_grayscale_2d(BIOTISR_ROOT / "gt" / rp.name)
        pred = infer_tiled_raised_cosine(model, raw_al, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)
        pv = float(psnr(gt, pred, data_range=1.0))
        ap.append(pv)
        (dp if cnum in dev_set else hp).append(pv)

    out = {
        "variant_tag": vtag,
        "run_id": run_id,
        "params": n_params,
        "ckpt": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "val": {
            "all_psnr": round(float(np.mean([r["psnr"] for r in rows])), 5),
            "all_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
            "ccp_psnr": round(float(np.mean(ccp)), 5),
            "mt_psnr": round(float(np.mean(mt)), 5),
            "mt_hits": mt_hits,
            "mt_hits_le6": mt_le6,
            "mt_fp": mt_fp,
            "per_sample": rows,
        },
        "external": {
            "all_54": round(float(np.mean(ap)), 5),
            "holdout_44": round(float(np.mean(hp)), 5),
            "dev_10": round(float(np.mean(dp)), 5),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{vtag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE {vtag} (run_id={run_id}, params={n_params}): val={out['val']['all_psnr']:.4f} (CCP={out['val']['ccp_psnr']:.4f}, MT={out['val']['mt_psnr']:.4f}) SSIM={out['val']['all_ssim']:.4f} MT_hits={mt_hits}(<=6px:{mt_le6},FP:{mt_fp}) Ext(54/44/10)={out['external']['all_54']:.3f}/{out['external']['holdout_44']:.3f}/{out['external']['dev_10']:.3f}", flush=True)


if __name__ == "__main__":
    main()
