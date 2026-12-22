"""C25-1: Controlled paired training & evaluation of BlindDemodGatedStem + isomorphic RCAN
(seed=42, 60 epochs, 512 patches/ep, 128px, batch 8, L1 loss — exact same training recipe
as Run 17 Full9 and Run 122 DC3).

Complies strictly with AGENTS.md:
- Reads only datasets/Task4/{train,val}
- Saves timestamped self-describing checkpoint to model/Task4/PI_sLSSIM/
- Logs run and per-sample val metrics to db/sim_experiments.db
- Saves only training_loss_curve.png and *_comparison.png to output/Task4/PI_sLSSIM/train_eval_c25/
"""
from __future__ import annotations

import argparse
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import time
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from Task4.PI_sLSSIM.c25_demod_stem import compute_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    discover_task4_samples,
    generate_confocal_psf,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)
from Task4.PI_sLSSIM.audit_external import ev, sites, profiles, detect, splits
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

MODEL_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "train_eval_c25"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=320)
def cached_gt(path_str: str) -> np.ndarray:
    return load_grayscale_2d(Path(path_str))


@lru_cache(maxsize=320)
def cached_demod_9ch(path_str: str) -> np.ndarray:
    raw_norm = load_raw_sim_stack(Path(path_str), expected_frames=9)
    feat_9ch, _ = compute_blind_demod_gated_9ch(raw_norm)
    return feat_9ch


class C25DemodPatchDataset(Dataset):
    """Pre-demodulated full-FOV 9ch physics features -> fast foreground-biased 128px patch sampling.
    Because BlindDemodGatedStem has already removed unknown initial phase phi_0 and shifted
    sidebands back to real spatial coordinates (H_d^shift is aligned with GT!), standard
    horizontal/vertical flips are 100% physically valid and exact!
    """

    def __init__(
        self,
        samples: list[tuple[Path, Path]],
        patch_size: int = 128,
        samples_per_epoch: int = 512,
        psf_sigma_px: float = 2.0,
    ):
        super().__init__()
        self.samples = samples
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=psf_sigma_px)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_path, gt_path = random.choice(self.samples)
        gt = cached_gt(str(gt_path))
        feat9 = cached_demod_9ch(str(raw_path))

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

        gt_p = gt[best_top : best_top + p, best_left : best_left + p]
        f9_p = feat9[:, best_top : best_top + p, best_left : best_left + p]

        if random.random() < 0.5:
            f9_p = f9_p[:, :, ::-1].copy()
            gt_p = gt_p[:, ::-1].copy()
        if random.random() < 0.5:
            f9_p = f9_p[:, ::-1, :].copy()
            gt_p = gt_p[::-1, :].copy()

        inp10 = np.concatenate([f9_p, self.psf_patch[None, ...]], axis=0).astype(np.float32, copy=False)
        return torch.from_numpy(inp10), torch.from_numpy(gt_p[None, ...].astype(np.float32, copy=False))


def infer_c25_on_raw(
    model: nn.Module,
    raw_norm_9_lr: np.ndarray,
    device: torch.device,
    psf_sigma: float = 2.0,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> np.ndarray:
    feat9, _ = compute_blind_demod_gated_9ch(raw_norm_9_lr, known_carriers_cyc_hr=known_carriers_cyc_hr)
    return infer_tiled_raised_cosine(
        model,
        feat9,
        device=device,
        psf_sigma_px=psf_sigma,
        input_mode="full9",
        frame_equalize=False,
        tile_size=256,
        overlap=32,
    )


def eval_c25_on_biosr_val(model: nn.Module, device: torch.device, psf_sigma: float = 2.0) -> dict:
    val_dir = resolve_task4_split_dir(PROJECT_ROOT, "val")
    pairs = discover_task4_samples(val_dir)
    win = np.outer(np.hanning(1004), np.hanning(1004))
    freq = np.fft.fftfreq(1004)
    rad = np.hypot(freq[:, None], freq[None, :])
    m_mid = (rad >= 0.15) & (rad < 0.22)
    m_sim = (rad >= 0.22) & (rad < 0.34)

    rows = []
    mt_hits, mt_le6, mt_fp = 0, 0, 0
    for rp, gp in pairs:
        raw_norm = load_raw_sim_stack(rp, expected_frames=9)
        gt = load_grayscale_2d(gp)
        pred = infer_c25_on_raw(model, raw_norm, device, psf_sigma=psf_sigma)

        p_val = float(psnr(gt, pred, data_range=1.0))
        s_val = float(ssim(gt, pred, data_range=1.0))
        n_val = float(nrmse(gt, pred))

        sp = np.fft.fft2((pred - pred.mean()) * win)
        tg = np.fft.fft2((gt - gt.mean()) * win)
        c_mid = float(np.vdot(sp[m_mid], tg[m_mid]).real / max(np.linalg.norm(sp[m_mid]) * np.linalg.norm(tg[m_mid]), 1e-12))
        c_sim = float(np.vdot(sp[m_sim], tg[m_sim]).real / max(np.linalg.norm(sp[m_sim]) * np.linalg.norm(tg[m_sim]), 1e-12))

        entry = {
            "sample": rp.name,
            "kind": rp.stem.split("_")[0],
            "psnr": round(p_val, 5),
            "ssim": round(s_val, 5),
            "nrmse": round(n_val, 5),
            "corr_15_22": round(c_mid, 5),
            "corr_22_34": round(c_sim, 5),
        }
        if entry["kind"] == "Microtubules":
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
    return {
        "all_psnr": round(float(np.mean([r["psnr"] for r in rows])), 5),
        "all_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "ccp_psnr": round(float(np.mean([r["psnr"] for r in ccp])), 5),
        "ccp_corr_22_34": round(float(np.mean([r["corr_22_34"] for r in ccp])), 5),
        "mt_psnr": round(float(np.mean([r["psnr"] for r in mt])), 5),
        "mt_corr_15_22": round(float(np.mean([r["corr_15_22"] for r in mt])), 5),
        "mt_corr_22_34": round(float(np.mean([r["corr_22_34"] for r in mt])), 5),
        "mt_hits": mt_hits,
        "mt_hits_le6": mt_le6,
        "mt_fp": mt_fp,
        "per_sample": rows,
    }


def eval_c25_on_causal_c24_4(model: nn.Module, device: torch.device, psf_sigma: float = 2.0, num_pairs: int = 24) -> dict:
    otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21)
    results = {}
    for fam_key, builder in [("FamilyA_OOB_Grating", make_family_a_oob_pair), ("FamilyB1_SubDiff_2.8_4.0px", make_family_b_linepair)]:
        pairs_data = [builder(i) for i in range(num_pairs)]
        for cond_name, photons, read_std in [("noiseless", 0.0, 0.0), ("high_4000ph", 4000.0, 0.002), ("med_900ph", 900.0, 0.004), ("low_220ph", 220.0, 0.008)]:
            accs, margins, dips, res20 = [], [], [], 0
            for p_idx, (oa, ob, mask, meta) in enumerate(pairs_data):
                cond_crc = zlib.crc32(cond_name.encode("utf-8")) % 10000
                rng = np.random.default_rng(900000 + p_idx * 37 + cond_crc)
                ph0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
                ra, _ = forward_sim_stack(oa, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                rb, _ = forward_sim_stack(ob, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                na = ((ra - ra.min()) / max(ra.max() - ra.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                nb = ((rb - rb.min()) / max(rb.max() - rb.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                pa = infer_c25_on_raw(model, na, device, psf_sigma=psf_sigma, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
                pb = infer_c25_on_raw(model, nb, device, psf_sigma=psf_sigma, known_carriers_cyc_hr=CARRIERS_CYC_PER_HR)
                ok, marg, _ = cross_pair_score(pa, pb, oa, ob, mask)
                accs.append(ok)
                margins.append(marg)
                if fam_key.startswith("FamilyB"):
                    dd, r20 = linepair_dip_delta(pa, pb, meta)
                    dips.append(dd)
                    res20 += r20
            entry = {
                "pair_acc": round(float(np.mean(accs)), 4),
                "pair_count": f"{int(sum(accs))}/{num_pairs}",
                "margin_mean": round(float(np.mean(margins)), 5),
            }
            if fam_key.startswith("FamilyB"):
                entry["dip_delta_mean"] = round(float(np.mean(dips)), 5)
                entry["resolved_20pct"] = f"{res20}/{num_pairs}"
            results[f"{fam_key}__{cond_name}"] = entry
            print("C25_CAUSAL", f"{fam_key}__{cond_name}", json.dumps(entry), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--variant-tag", type=str, default="c25_demod_gated_s42")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "train"))
    print(f"Precomputing BlindDemodGatedStem features for {len(train_pairs)} train stacks...", flush=True)
    t0 = time.time()
    for i, (rp, gp) in enumerate(train_pairs):
        _ = cached_gt(str(gp))
        _ = cached_demod_9ch(str(rp))
        if (i + 1) % 70 == 0 or (i + 1) == len(train_pairs):
            print(f"  cached {i+1}/{len(train_pairs)} in {time.time()-t0:.1f}s", flush=True)

    dataset = C25DemodPatchDataset(train_pairs, patch_size=128, samples_per_epoch=args.samples_per_epoch, psf_sigma_px=2.0)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    init_hasher = hashlib.sha256()
    for _k, _v in sorted(model.state_dict().items()):
        init_hasher.update(_k.encode("utf-8"))
        init_hasher.update(_v.detach().cpu().numpy().tobytes())
    initial_sha256 = init_hasher.hexdigest()
    batch_hasher = hashlib.sha256()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.L1Loss()

    losses = []
    best_loss = float("inf")
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in loader:
            batch_hasher.update(x.numpy().tobytes())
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
        losses.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
        if ep in (1, 10, 20, 30, 40, 50, args.epochs):
            print(f"Epoch {ep:02d}/{args.epochs} | L1={avg_loss:.6f} | elapsed={time.time()-t_train:.1f}s", flush=True)

    batches_sha256 = batch_hasher.hexdigest()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = MODEL_DIR / f"pi_slssim_{args.variant_tag}_{ts}.pth"
    training_args = {
        "seed": args.seed,
        "epochs": args.epochs,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": args.batch_size,
        "patch_size": 128,
        "lr": args.lr,
        "scheduler": "CosineAnnealingLR(eta_min=1e-6)",
        "amp": str(amp_dtype) if use_amp else "fp32",
        "scale": 1,
        "num_frames": 9,
        "input_mode": "c25_demod_gated",
        "variant_tag": args.variant_tag,
    }
    loss_weights = {"l1": 1.0}
    torch.save({
        "model_state_dict": model.state_dict(),
        "in_channels": 10,
        "out_channels": 1,
        "features": 64,
        "num_groups": 5,
        "num_rcab": 6,
        "proximal_steps": 0,
        "scale": 1,
        "lr": args.lr,
        "num_frames": 9,
        "psf_sigma": 2.0,
        "input_mode": "c25_demod_gated",
        "frame_equalize": False,
        "variant_tag": args.variant_tag,
        "best_loss": best_loss,
        "seed": args.seed,
        "epochs": args.epochs,
        "training_args": training_args,
        "loss_weights": loss_weights,
        "initial_sha256": initial_sha256,
        "batches_sha256": batches_sha256,
    }, ckpt_path)
    print("SAVED_CKPT", ckpt_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)

    # Save training loss curve
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(range(1, len(losses) + 1), losses, lw=2.0, color="#1f77b4")
    ax.set(xlabel="Epoch", ylabel="Train L1 Loss", title=f"C25-1 Training Curve ({args.variant_tag})")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_loss_curve.png", dpi=140)
    plt.close(fig)

    # Evaluate on BioSR val 16 fields and log to SQLite DB
    val_res = eval_c25_on_biosr_val(model, device, psf_sigma=2.0)
    print("C25_VAL_SUMMARY", json.dumps({k: v for k, v in val_res.items() if k != "per_sample"}), flush=True)

    init_sim_db()
    run_id = log_sim_run(
        model_name=f"PI-sLSSIM-RCAN ({args.variant_tag})",
        task_tag="Task4",
        scale=1,
        lr=args.lr,
        num_frames=9,
        epochs=args.epochs,
        best_loss=best_loss,
        ckpt_path=ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        loss_config=json.dumps({
            "training_args": training_args,
            "loss_weights": loss_weights,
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
    print("LOGGED_RUN_ID", run_id, flush=True)

    # Evaluate on C24-4 Causal Near-Iso-DC Benchmark
    causal_res = eval_c25_on_causal_c24_4(model, device, psf_sigma=2.0, num_pairs=24)

    summary_path = Path(r"C:\Windows\Temp") if not Path.home().exists() else Path(__file__).resolve()
    out_json = Path(sys.argv[0]).parent  # unused; write to TEMP via env if needed
    import tempfile
    (Path(tempfile.gettempdir()) / f"C25_1_{args.variant_tag}_results.json").write_text(
        json.dumps({"run_id": run_id, "ckpt": ckpt_path.relative_to(PROJECT_ROOT).as_posix(), "val": val_res, "causal": causal_res}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
