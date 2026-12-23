"""C26 P0 (G1): Two-Stage Classical Reconstruction -> Isomorphic RCAN Denoising Baselines.

Two strictly fair, class-conditioned calibrated arms (ZERO val/external GT fitting):
  1) c26_two_stage_wf_wiener_s42 : classical WF_Wiener (DC-only) -> 9ch repeat + PSF -> RCAN
  2) c26_two_stage_sim_demod_s42 : classical SIM_Demod (DC+blind AC) -> 9ch repeat + PSF -> RCAN

Uses exact same training budget as C25-2:
  279 BioSR train pairs, 60 epochs, 512 patches/ep, 128px HR crop + H/V flip,
  batch 8, L1 loss, Adam lr=1e-4, cosine->1e-6, CUDA bfloat16, seed=42, scale=1.
Evaluates raw (non-GT-affine) PSNR/SSIM on:
  - BioSR val 16 fields (with 16-field cluster bootstrap 95% CI vs Run 125 FullStem)
  - BioSR val_stress 4 splits
  - C24-4 Family A & B1 (blind_default, med_900ph & low_220ph, deterministic CRC32 seeds)
  - External BioTISR 54 unique fields (explicitly split into All 54 / 44 Holdout / 10 Dev)
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import time
import zlib

import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import tifffile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run
from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.audit_c24_3_demod import classical_sim_suite
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    CARRIERS_CYC_PER_HR,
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
from Task4.PI_sLSSIM.c25_demod_stem import DEFAULT_CARRIERS_CYC_PER_HR, _blind_estimate_direction
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    discover_task4_samples,
    generate_confocal_psf,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    resolve_task4_split_dir,
)
from Task4.prepare_biotisr import CELLS as BIOTISR_DEV_CELLS, ROOT as BIOTISR_ROOT

MODEL_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
SCRATCH_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c26_p0_tmp"
CACHE_DIR = SCRATCH_DIR / "cache"
RESULTS_DIR = SCRATCH_DIR / "results"

# Fixed train-only hyperparameters from C24-3 (cutoff_hr=0.19, wiener_w=0.18)
TRAIN_CUTOFF_HR = 0.19
TRAIN_WIENER_W = 0.18


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classical_recon_256_blind(raw_3x3: np.ndarray, arm: str) -> np.ndarray:
    """Blind classical WF_Wiener or SIM_Demod on 256x256 C24-4 synthetic stacks (ZERO oracle phase/k!)."""
    h2, w2 = HR_SIZE, HR_SIZE
    ped = float(np.percentile(raw_3x3, 1.0))
    raw_net = np.maximum(raw_3x3 - ped, 0.0)
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    dc_lr = raw_net.mean(axis=1)
    ac_lr = (raw_net * ph_vec).mean(axis=1) * 2.0

    otf0 = build_circular_otf(h2, w2, cutoff_ratio=0.21).astype(np.float64)
    otf_sp = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    num = np.zeros((h2, w2), dtype=np.complex128)
    den = np.zeros((h2, w2), dtype=np.float64)

    for d in range(3):
        dc_hr = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        c0 = np.fft.fft2(dc_hr)
        num += otf0 * c0
        den += otf0 ** 2
        if arm == "sim_demod":
            k_cyc_hr, phi0, _ = _blind_estimate_direction(
                dc_lr[d], ac_lr[d], DEFAULT_CARRIERS_CYC_PER_HR[d], otf0, refine_carrier=True
            )
            c_plus_sp = (
                fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
                + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
            ) * 0.5
            c_minus_sp = np.conj(c_plus_sp)
            z_mod = 0.35 * np.exp(1j * phi0)
            ramp_p = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx))
            ramp_m = np.conj(ramp_p)
            cp_sh = np.fft.fft2(c_plus_sp * ramp_p)
            cm_sh = np.fft.fft2(c_minus_sp * ramp_m)
            otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
            otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))
            hp, hm = z_mod * otf_p, np.conj(z_mod) * otf_m
            num += np.conj(hp) * cp_sh + np.conj(hm) * cm_sh
            den += np.abs(hp) ** 2 + np.abs(hm) ** 2

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    frad = np.hypot(fy[:, None], fx[None, :])
    max_f = 0.24 if arm == "wf_wiener" else 0.41
    apod = np.clip(1.0 - 0.5 * (frad / max_f), 0.0, 1.0)
    apod[frad > max_f] = 0.0
    img = np.fft.ifft2((num / (den + TRAIN_WIENER_W ** 2)) * apod).real.astype(np.float32)
    img = np.maximum(img, 0.0)
    p999 = float(np.percentile(img, 99.95))
    if p999 > 1e-8:
        img = img / p999
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def ensure_classical_train_cache(train_pairs: list[tuple[Path, Path]]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Precompute and disk-cache classical wf_wiener and sim_demod raw reconstructions for 279 train stacks."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wf_list, sim_list, gt_list = [], [], []
    t0 = time.time()
    for i, (rp, gp) in enumerate(train_pairs):
        kind = rp.stem.split("_")[0]
        p_wf = CACHE_DIR / f"{rp.stem}_wf.npy"
        p_sim = CACHE_DIR / f"{rp.stem}_sim.npy"
        p_gt = CACHE_DIR / f"{gp.stem}_gt.npy"

        if not p_gt.exists():
            np.save(p_gt, load_grayscale_2d(gp))
        if not (p_wf.exists() and p_sim.exists()):
            raw_u16 = tifffile.imread(rp)
            outs, _ = classical_sim_suite(raw_u16, kind, cutoff_hr=TRAIN_CUTOFF_HR, wiener_w=TRAIN_WIENER_W)
            np.save(p_wf, np.clip(outs["wf_wiener"], 0.0, 1.0).astype(np.float32))
            np.save(p_sim, np.clip(outs["sim_demod"], 0.0, 1.0).astype(np.float32))

        wf_list.append(np.load(p_wf, mmap_mode="r"))
        sim_list.append(np.load(p_sim, mmap_mode="r"))
        gt_list.append(np.load(p_gt, mmap_mode="r"))
        if (i + 1) % 70 == 0 or (i + 1) == len(train_pairs):
            print(f"  [classical_cache] ready {i+1}/{len(train_pairs)} ({time.time()-t0:.1f}s)", flush=True)
    return wf_list, sim_list, gt_list


class TwoStageDataset(Dataset):
    """Same HR crop & flip stream as C25-2; repeats single classical reconstruction to 9ch + 1ch PSF."""

    def __init__(self, recons: list[np.ndarray], gts: list[np.ndarray], patch_size: int = 128, samples_per_epoch: int = 512):
        self.recons = recons
        self.gts = gts
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=2.0)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx = random.randrange(len(self.recons))
        gt = self.gts[s_idx]
        rec = self.recons[s_idx]

        h, w = gt.shape
        p = self.patch_size
        use_fg = random.random() < 0.85
        max_tries = 4 if use_fg else 1
        best_top, best_left, best_mean = 0, 0, -1.0
        for _ in range(max_tries):
            ct = random.randint(0, h - p)
            cl = random.randint(0, w - p)
            cm = float(gt[ct : ct + p, cl : cl + p].mean())
            if cm > best_mean:
                best_mean = cm
                best_top, best_left = ct, cl
            if cm >= 0.002:
                break

        gt_p = np.array(gt[best_top : best_top + p, best_left : best_left + p], dtype=np.float32, copy=True)
        rec_p = np.array(rec[best_top : best_top + p, best_left : best_left + p], dtype=np.float32, copy=True)

        if random.random() < 0.5:
            rec_p = rec_p[:, ::-1].copy()
            gt_p = gt_p[:, ::-1].copy()
        if random.random() < 0.5:
            rec_p = rec_p[::-1, :].copy()
            gt_p = gt_p[::-1, :].copy()

        rep9 = np.repeat(rec_p[None, ...], 9, axis=0)
        inp10 = np.concatenate([rep9, self.psf_patch[None, ...]], axis=0).astype(np.float32, copy=False)
        return torch.from_numpy(inp10), torch.from_numpy(gt_p[None, ...])


def infer_two_stage(model: nn.Module, recon_2d: np.ndarray, device: torch.device) -> np.ndarray:
    rep9 = np.repeat(np.clip(recon_2d, 0.0, 1.0).astype(np.float32)[None, ...], 9, axis=0)
    return infer_tiled_raised_cosine(
        model, rep9, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False, tile_size=256, overlap=32
    )


def eval_biosr_split(model: nn.Module, device: torch.device, split: str, arm: str) -> dict:
    pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, split))
    win = np.outer(np.hanning(1004), np.hanning(1004))
    freq = np.fft.fftfreq(1004)
    rad = np.hypot(freq[:, None], freq[None, :])
    m_mid = (rad >= 0.15) & (rad < 0.22)
    m_sim = (rad >= 0.22) & (rad < 0.34)

    rows = []
    mt_hits, mt_le6, mt_fp = 0, 0, 0
    for rp, gp in pairs:
        kind = rp.stem.split("_")[0]
        raw_u16 = tifffile.imread(rp)
        outs, _ = classical_sim_suite(raw_u16, kind, cutoff_hr=TRAIN_CUTOFF_HR, wiener_w=TRAIN_WIENER_W)
        pred = infer_two_stage(model, outs[arm], device)
        gt = load_grayscale_2d(gp)

        p_val = float(psnr(gt, pred, data_range=1.0))
        s_val = float(ssim(gt, pred, data_range=1.0))
        n_val = float(nrmse(gt, pred))
        sp = np.fft.fft2((pred - pred.mean()) * win)
        tg = np.fft.fft2((gt - gt.mean()) * win)
        c_mid = float(np.vdot(sp[m_mid], tg[m_mid]).real / max(np.linalg.norm(sp[m_mid]) * np.linalg.norm(tg[m_mid]), 1e-12))
        c_sim = float(np.vdot(sp[m_sim], tg[m_sim]).real / max(np.linalg.norm(sp[m_sim]) * np.linalg.norm(tg[m_sim]), 1e-12))

        entry = {
            "sample": rp.name,
            "kind": kind,
            "psnr": round(p_val, 5),
            "ssim": round(s_val, 5),
            "nrmse": round(n_val, 5),
            "corr_15_22": round(c_mid, 5),
            "corr_22_34": round(c_sim, 5),
        }
        if kind == "Microtubules" and split == "val":
            a_s, b_s, _ = sites(gt)
            d_gap = a_s[3] - a_s[2]
            hit = detect(profiles(pred, a_s), d_gap)["hit"]
            fp = splits(profiles(pred, b_s)[:, :17])
            mt_hits += int(hit.sum())
            mt_le6 += int((hit & (d_gap <= 6)).sum())
            mt_fp += int(fp.sum())
            entry["mt_hits"] = int(hit.sum())
            entry["mt_hits_le6"] = int((hit & (d_gap <= 6)).sum())
            entry["mt_fp"] = int(fp.sum())
        rows.append(entry)

    ccp = [r for r in rows if r["kind"] == "CCPs"]
    mt = [r for r in rows if r["kind"] == "Microtubules"]
    out = {
        "split": split,
        "all_psnr": round(float(np.mean([r["psnr"] for r in rows])), 5),
        "all_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "ccp_psnr": round(float(np.mean([r["psnr"] for r in ccp])), 5),
        "ccp_ssim": round(float(np.mean([r["ssim"] for r in ccp])), 5),
        "mt_psnr": round(float(np.mean([r["psnr"] for r in mt])), 5),
        "mt_ssim": round(float(np.mean([r["ssim"] for r in mt])), 5),
        "mt_corr_22_34": round(float(np.mean([r["corr_22_34"] for r in mt])), 5),
        "per_sample": rows,
    }
    if split == "val":
        out["mt_hits"] = mt_hits
        out["mt_hits_le6"] = mt_le6
        out["mt_fp"] = mt_fp
    return out


def eval_causal_c24_4(model: nn.Module, device: torch.device, arm: str, num_pairs: int = 24) -> dict:
    otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21)
    results = {}
    for fam_key, builder in [("FamilyA_OOB", make_family_a_oob_pair), ("FamilyB1_SubDiff", make_family_b_linepair)]:
        pairs_data = [builder(i) for i in range(num_pairs)]
        for cond_name, photons, read_std in [("med_900ph", 900.0, 0.004), ("low_220ph", 220.0, 0.008)]:
            cond_crc = zlib.crc32(cond_name.encode("utf-8")) % 10000
            accs, margins, dips, res20 = [], [], [], 0
            for p_idx, (oa, ob, mask, meta) in enumerate(pairs_data):
                rng = np.random.default_rng(900000 + p_idx * 37 + cond_crc)
                ph0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
                ra, _ = forward_sim_stack(oa, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                rb, _ = forward_sim_stack(ob, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                rec_a = classical_recon_256_blind(ra, arm)
                rec_b = classical_recon_256_blind(rb, arm)
                pa = infer_two_stage(model, rec_a, device)
                pb = infer_two_stage(model, rec_b, device)
                ok, marg, _ = cross_pair_score(pa, pb, oa, ob, mask)
                accs.append(ok)
                margins.append(marg)
                if fam_key == "FamilyB1_SubDiff":
                    dd, r20 = linepair_dip_delta(pa, pb, meta)
                    dips.append(dd)
                    res20 += r20
            row = {"pair_acc": round(float(np.mean(accs)), 4), "pair_count": f"{int(sum(accs))}/{num_pairs}", "margin_mean": round(float(np.mean(margins)), 5)}
            if fam_key == "FamilyB1_SubDiff":
                row["dip_delta_mean"] = round(float(np.mean(dips)), 5)
                row["resolved_20pct"] = f"{res20}/{num_pairs}"
            results[f"{fam_key}__blind_default__{cond_name}"] = row
    return results


def eval_external_biotisr_split(model: nn.Module, device: torch.device, arm: str) -> dict:
    """Evaluate all 54 unique BioTISR fields and report All 54, Holdout 44, and Dev 10 separately."""
    raw_dir = BIOTISR_ROOT / "raw"
    gt_dir = BIOTISR_ROOT / "gt"
    files = [f for f in sorted(raw_dir.glob("Microtubules_Cell_*_level_02.tif")) if "_Cell_054_" not in f.name]
    assert len(files) == 54
    dev_set = set(BIOTISR_DEV_CELLS)

    all_p, all_s, hold_p, hold_s, dev_p, dev_s = [], [], [], [], [], []
    for rp in files:
        cell_num = int(rp.stem.split("_")[2])
        raw_u16 = tifffile.imread(rp)
        outs, _ = classical_sim_suite(raw_u16, "Microtubules", cutoff_hr=TRAIN_CUTOFF_HR, wiener_w=TRAIN_WIENER_W)
        pred = infer_two_stage(model, outs[arm], device)
        gt = load_grayscale_2d(gt_dir / rp.name)
        pv, sv = float(psnr(gt, pred, data_range=1.0)), float(ssim(gt, pred, data_range=1.0))
        all_p.append(pv); all_s.append(sv)
        if cell_num in dev_set:
            dev_p.append(pv); dev_s.append(sv)
        else:
            hold_p.append(pv); hold_s.append(sv)
    return {
        "all_54": {"n": len(all_p), "psnr": round(float(np.mean(all_p)), 5), "ssim": round(float(np.mean(all_s)), 5)},
        "holdout_44": {"n": len(hold_p), "psnr": round(float(np.mean(hold_p)), 5), "ssim": round(float(np.mean(hold_s)), 5)},
        "dev_10": {"n": len(dev_p), "psnr": round(float(np.mean(dev_p)), 5), "ssim": round(float(np.mean(dev_s)), 5)},
    }


def bootstrap_ci(diffs: np.ndarray, seed: int = 2601, n_boot: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diffs), size=(n_boot, len(diffs)))
    lo, hi = np.quantile(diffs[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def train_and_eval_arm(arm: str, recons: list[np.ndarray], gts: list[np.ndarray], seed: int, device: torch.device) -> dict:
    vtag = f"c26_two_stage_{arm}_s{seed}"
    res_file = RESULTS_DIR / f"{vtag}.json"
    if res_file.exists():
        print(f"SKIP {vtag} (already completed)", flush=True)
        return json.loads(res_file.read_text(encoding="utf-8"))

    set_seed(seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    dataset = TwoStageDataset(recons, gts, patch_size=128, samples_per_epoch=512)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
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
            print(f"  [{vtag}] ep {ep:02d}/{epochs} L1={avg_loss:.6f} ({time.time()-t0:.1f}s)", flush=True)

    batches_sha256 = batch_h.hexdigest()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = MODEL_DIR / f"pi_slssim_{vtag}_{ts}.pth"
    training_args = {
        "seed": seed,
        "epochs": epochs,
        "samples_per_epoch": 512,
        "batch_size": 8,
        "patch_size": 128,
        "lr": lr,
        "scheduler": "CosineAnnealingLR(eta_min=1e-6)",
        "amp": str(amp_dtype) if use_amp else "fp32",
        "scale": 1,
        "num_frames": 9,
        "input_mode": f"two_stage_{arm}",
        "classical_cutoff_hr": TRAIN_CUTOFF_HR,
        "classical_wiener_w": TRAIN_WIENER_W,
        "variant_tag": vtag,
    }
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_channels": 10,
        "out_channels": 1,
        "features": 64,
        "num_groups": 5,
        "num_rcab": 6,
        "proximal_steps": 0,
        "scale": 1,
        "lr": lr,
        "num_frames": 9,
        "psf_sigma": 2.0,
        "input_mode": f"two_stage_{arm}",
        "frame_equalize": False,
        "variant_tag": vtag,
        "best_loss": best_loss,
        "seed": seed,
        "epochs": epochs,
        "training_args": training_args,
        "loss_weights": {"l1": 1.0},
        "initial_sha256": initial_sha256,
        "batches_sha256": batches_sha256,
    }, ckpt_path)

    val_res = eval_biosr_split(model, device, "val", arm)
    init_sim_db()
    run_id = log_sim_run(
        model_name=f"PI-sLSSIM-RCAN ({vtag})",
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
    for row in val_res["per_sample"]:
        log_sim_metric(
            run_id=run_id,
            sample_name=row["sample"],
            eval_split="val",
            model_psnr=row["psnr"],
            model_ssim=row["ssim"],
            model_nrmse=row["nrmse"],
        )

    stress_res = {
        sp: {k: v for k, v in eval_biosr_split(model, device, sp, arm).items() if k != "per_sample"}
        for sp in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration")
    }
    causal_res = eval_causal_c24_4(model, device, arm, num_pairs=24)
    ext_res = eval_external_biotisr_split(model, device, arm)

    out = {
        "variant_tag": vtag,
        "run_id": run_id,
        "ckpt": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "initial_sha256": initial_sha256,
        "batches_sha256": batches_sha256,
        "val": val_res,
        "stress": stress_res,
        "causal": causal_res,
        "external_54": ext_res,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"DONE {vtag} (run_id={run_id}): val PSNR={val_res['all_psnr']:.4f} SSIM={val_res['all_ssim']:.4f} "
        f"(CCP={val_res['ccp_psnr']:.4f}, MT={val_res['mt_psnr']:.4f}) "
        f"MT_hits={val_res['mt_hits']}(<=6px:{val_res['mt_hits_le6']},FP:{val_res['mt_fp']}) "
        f"Ext(54/44/10)={ext_res['all_54']['psnr']:.3f}/{ext_res['holdout_44']['psnr']:.3f}/{ext_res['dev_10']['psnr']:.3f}",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "train"))
    wf_list, sim_list, gt_list = ensure_classical_train_cache(train_pairs)

    res_wf = train_and_eval_arm("wf_wiener", wf_list, gt_list, args.seed, device)
    res_sim = train_and_eval_arm("sim_demod", sim_list, gt_list, args.seed, device)

    # G1 Paired Comparison vs Run 125 FullStem (seed=42)
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
    r125 = dict(db.execute("SELECT sample_name, model_psnr FROM sim_metrics WHERE run_id=125 AND eval_split='val'").fetchall())
    r125_s = dict(db.execute("SELECT sample_name, model_ssim FROM sim_metrics WHERE run_id=125 AND eval_split='val'").fetchall())

    print("\n=== G1 GATE CHECK: FullStem (Run 125) minus Two-Stage Baselines (seed=42) ===", flush=True)
    for name, res in [("WF_Wiener->RCAN", res_wf), ("SIM_Demod->RCAN", res_sim)]:
        rows = sorted(res["val"]["per_sample"], key=lambda x: x["sample"])
        d_psnr = np.array([r125[r["sample"]] - r["psnr"] for r in rows], dtype=np.float64)
        d_ssim = np.array([r125_s[r["sample"]] - r["ssim"] for r in rows], dtype=np.float64)
        ccp_m = np.array([r["kind"] == "CCPs" for r in rows])
        mt_m = np.array([r["kind"] == "Microtubules" for r in rows])
        ci_all = bootstrap_ci(d_psnr)
        ci_ccp = bootstrap_ci(d_psnr[ccp_m])
        ci_mt = bootstrap_ci(d_psnr[mt_m])
        print(
            f"FullStem - {name:16s} | ALL ΔPSNR={d_psnr.mean():+.4f} CI=[{ci_all[0]:+.4f}, {ci_all[1]:+.4f}] (wins={int((d_psnr>0).sum())}/16) "
            f"| CCP={d_psnr[ccp_m].mean():+.4f} [{ci_ccp[0]:+.4f}, {ci_ccp[1]:+.4f}] "
            f"| MT={d_psnr[mt_m].mean():+.4f} [{ci_mt[0]:+.4f}, {ci_mt[1]:+.4f}] "
            f"| ΔSSIM={d_ssim.mean():+.5f}",
            flush=True,
        )
    print("C26_P0_G1_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
