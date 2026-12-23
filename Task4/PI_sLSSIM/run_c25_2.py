"""C25-2 Confirmatory Runner:
  Stage 0: Zero-training full evaluation of Run 125 (val, val_stress, C24-4 blind+known, BioTISR 54 dedup)
  Stage 1: Paired 60-epoch training of main model for seed=123 and seed=2026
  Stage 2: Same-pipeline retrained component ablations at seed=42:
           - c25_2_ablate_no_hf_s42   (channels 3..5 zeroed in train & eval)
           - c25_2_ablate_no_env_s42  (channels 6..8 zeroed in train & eval)
           - c25_2_ablate_no_gate_s42 (gate_low=-1.0, gate_span=1e-6 -> g_d === 1.0)
           - c25_2_ctrl_dc3_hr_s42    (DC3 repeated 3x on exact same HR crop & batch stream)

Complies strictly with AGENTS.md and pre-registration log/2026-12-22_Task4_C25_2_protocol.md:
- Never modifies historical runs or weights; new models saved with timestamps under model/Task4/PI_sLSSIM/
- Explicitly logs scale=1, lr=1e-4, num_frames=9, epochs=60 + full training_args & hashes
- Uses deterministic zlib.crc32 seeds for C24-4
- Evaluates all 54 deduplicated BioTISR fields (excluding Cell_054 duplicate of Cell_049)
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
from Task4.prepare_biotisr import ROOT as BIOTISR_ROOT

MODEL_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c25_2_confirmatory"
CACHE_DIR = Path(tempfile.gettempdir()) / "c25_2_feature_cache"
RESULTS_DIR = Path(tempfile.gettempdir()) / "c25_2_results"

# C21 median BioTISR carrier vectors from 10 development fields (cycles / 1004 HR px)
BIOTISR_DEV_Q = np.array(
    [[32.08, -167.165], [160.36, -56.02], [129.575, 111.075]], dtype=np.float64
) / 1004.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_ablation_transform(feat9: np.ndarray, mode: str) -> np.ndarray:
    """Transform 9ch physics feature [dc0,dc1,dc2, hf0,hf1,hf2, env0,env1,env2] for ablation."""
    if mode == "full":
        return feat9
    out = feat9.copy()
    if mode == "no_hf":
        out[3:6] = 0.0
        return out
    if mode == "no_env":
        out[6:9] = 0.0
        return out
    if mode == "dc3_hr":
        # Repeat each direction's DC 3 times on exact same HR grid (matching DC3 layout)
        return np.repeat(feat9[0:3], 3, axis=0)
    raise ValueError(f"Unknown ablation transform mode: {mode}")


def ensure_train_cache(train_pairs: list[tuple[Path, Path]], ungated: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Precompute and disk-cache 279 train 9ch features & GTs in TEMP for fast paired ablations."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "ungated" if ungated else "gated"
    feats, gts = [], []
    t0 = time.time()
    for i, (rp, gp) in enumerate(train_pairs):
        f_cache = CACHE_DIR / f"{rp.stem}_{tag}.npy"
        g_cache = CACHE_DIR / f"{gp.stem}_gt.npy"
        if g_cache.exists():
            gt = np.load(g_cache, mmap_mode="r")
        else:
            gt = load_grayscale_2d(gp)
            np.save(g_cache, gt)
            gt = np.load(g_cache, mmap_mode="r")
        if f_cache.exists():
            feat9 = np.load(f_cache, mmap_mode="r")
        else:
            raw_norm = load_raw_sim_stack(rp, expected_frames=9)
            if ungated:
                feat9, _ = compute_blind_demod_gated_9ch(raw_norm, gate_low=-1.0, gate_span=1e-6)
            else:
                feat9, _ = compute_blind_demod_gated_9ch(raw_norm)
            np.save(f_cache, feat9)
            feat9 = np.load(f_cache, mmap_mode="r")
        feats.append(feat9)
        gts.append(gt)
        if (i + 1) % 70 == 0 or (i + 1) == len(train_pairs):
            print(f"  [{tag}] ready {i+1}/{len(train_pairs)} ({time.time()-t0:.1f}s)", flush=True)
    return feats, gts


class CachedC25Dataset(Dataset):
    """Exact same HR crop & flip stream across full / no_hf / no_env / no_gate / dc3_hr."""

    def __init__(
        self,
        feats: list[np.ndarray],
        gts: list[np.ndarray],
        ablation_mode: str = "full",
        patch_size: int = 128,
        samples_per_epoch: int = 512,
        psf_sigma_px: float = 2.0,
    ):
        self.feats = feats
        self.gts = gts
        self.ablation_mode = ablation_mode
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=psf_sigma_px)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx = random.randrange(len(self.feats))
        gt = self.gts[s_idx]
        feat9 = self.feats[s_idx]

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
        f9_p = apply_ablation_transform(feat9[:, best_top : best_top + p, best_left : best_left + p], self.ablation_mode)

        if random.random() < 0.5:
            f9_p = f9_p[:, :, ::-1].copy()
            gt_p = gt_p[:, ::-1].copy()
        if random.random() < 0.5:
            f9_p = f9_p[:, ::-1, :].copy()
            gt_p = gt_p[::-1, :].copy()

        inp10 = np.concatenate([f9_p, self.psf_patch[None, ...]], axis=0).astype(np.float32, copy=False)
        return torch.from_numpy(inp10), torch.from_numpy(gt_p[None, ...].astype(np.float32, copy=False))


def infer_c25(
    model: nn.Module,
    raw_norm_9_lr: np.ndarray,
    device: torch.device,
    ablation_mode: str = "full",
    ungated: bool = False,
    known_carriers_cyc_hr: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    if ungated:
        feat9, meta = compute_blind_demod_gated_9ch(
            raw_norm_9_lr, gate_low=-1.0, gate_span=1e-6, known_carriers_cyc_hr=known_carriers_cyc_hr
        )
    else:
        feat9, meta = compute_blind_demod_gated_9ch(
            raw_norm_9_lr, known_carriers_cyc_hr=known_carriers_cyc_hr
        )
    feat9 = apply_ablation_transform(feat9, ablation_mode)
    pred = infer_tiled_raised_cosine(
        model, feat9, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False, tile_size=256, overlap=32
    )
    return pred, meta


def eval_biosr_split(
    model: nn.Module,
    device: torch.device,
    split: str,
    ablation_mode: str = "full",
    ungated: bool = False,
) -> dict:
    pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, split))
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
        pred, meta = infer_c25(model, raw_norm, device, ablation_mode=ablation_mode, ungated=ungated)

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
            "mean_gate": round(float(np.mean([d["gate"] for d in meta])), 4),
        }
        if entry["kind"] == "Microtubules" and split == "val":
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
        "ccp_corr_22_34": round(float(np.mean([r["corr_22_34"] for r in ccp])), 5),
        "mt_psnr": round(float(np.mean([r["psnr"] for r in mt])), 5),
        "mt_ssim": round(float(np.mean([r["ssim"] for r in mt])), 5),
        "mt_corr_15_22": round(float(np.mean([r["corr_15_22"] for r in mt])), 5),
        "mt_corr_22_34": round(float(np.mean([r["corr_22_34"] for r in mt])), 5),
        "per_sample": rows,
    }
    if split == "val":
        out["mt_hits"] = mt_hits
        out["mt_hits_le6"] = mt_le6
        out["mt_fp"] = mt_fp
    return out


def eval_causal_c24_4(
    model: nn.Module,
    device: torch.device,
    ablation_mode: str = "full",
    ungated: bool = False,
    num_pairs: int = 24,
) -> dict:
    otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21)
    results = {}
    for fam_key, builder in [("FamilyA_OOB", make_family_a_oob_pair), ("FamilyB1_SubDiff", make_family_b_linepair)]:
        pairs_data = [builder(i) for i in range(num_pairs)]
        for entry_name, k_arg in [("blind_default", None), ("known_k", CARRIERS_CYC_PER_HR)]:
            for cond_name, photons, read_std in [("med_900ph", 900.0, 0.004), ("low_220ph", 220.0, 0.008)]:
                cond_crc = zlib.crc32(cond_name.encode("utf-8")) % 10000
                accs, margins, dips, res20 = [], [], [], 0
                for p_idx, (oa, ob, mask, meta) in enumerate(pairs_data):
                    rng = np.random.default_rng(900000 + p_idx * 37 + cond_crc)
                    ph0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
                    ra, _ = forward_sim_stack(oa, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                    rb, _ = forward_sim_stack(ob, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                    na = ((ra - ra.min()) / max(ra.max() - ra.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                    nb = ((rb - rb.min()) / max(rb.max() - rb.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                    pa, _ = infer_c25(model, na, device, ablation_mode=ablation_mode, ungated=ungated, known_carriers_cyc_hr=k_arg)
                    pb, _ = infer_c25(model, nb, device, ablation_mode=ablation_mode, ungated=ungated, known_carriers_cyc_hr=k_arg)
                    ok, marg, _ = cross_pair_score(pa, pb, oa, ob, mask)
                    accs.append(ok)
                    margins.append(marg)
                    if fam_key == "FamilyB1_SubDiff":
                        dd, r20 = linepair_dip_delta(pa, pb, meta)
                        dips.append(dd)
                        res20 += r20
                row = {
                    "pair_acc": round(float(np.mean(accs)), 4),
                    "pair_count": f"{int(sum(accs))}/{num_pairs}",
                    "margin_mean": round(float(np.mean(margins)), 5),
                }
                if fam_key == "FamilyB1_SubDiff":
                    row["dip_delta_mean"] = round(float(np.mean(dips)), 5)
                    row["resolved_20pct"] = f"{res20}/{num_pairs}"
                results[f"{fam_key}__{entry_name}__{cond_name}"] = row
    return results


def eval_external_biotisr_54(
    model: nn.Module,
    device: torch.device,
    ablation_mode: str = "full",
    ungated: bool = False,
) -> dict:
    """Evaluate all 54 unique BioTISR Microtubules fields (excluding Cell_054 duplicate of Cell_049)."""
    raw_dir = BIOTISR_ROOT / "raw"
    gt_dir = BIOTISR_ROOT / "gt"
    files = sorted(raw_dir.glob("Microtubules_Cell_*_level_02.tif"))
    files = [f for f in files if "_Cell_054_" not in f.name]
    assert len(files) == 54, f"Expected 54 unique BioTISR fields, found {len(files)}"

    summary = {}
    for entry_name, k_arg in [("default_biosr_prior", None), ("external_Q_dev", BIOTISR_DEV_Q)]:
        psnrs, ssims, gates = [], [], []
        gate_zero_dirs = 0
        total_dirs = 0
        for rp in files:
            gp = gt_dir / rp.name
            raw_norm = load_raw_sim_stack(rp, expected_frames=9)
            gt = load_grayscale_2d(gp)
            pred, meta = infer_c25(model, raw_norm, device, ablation_mode=ablation_mode, ungated=ungated, known_carriers_cyc_hr=k_arg)
            psnrs.append(float(psnr(gt, pred, data_range=1.0)))
            ssims.append(float(ssim(gt, pred, data_range=1.0)))
            g_list = [d["gate"] for d in meta]
            gates.extend(g_list)
            gate_zero_dirs += sum(1 for g in g_list if g <= 1e-6)
            total_dirs += len(g_list)
        summary[entry_name] = {
            "num_fields": len(files),
            "psnr_mean": round(float(np.mean(psnrs)), 5),
            "ssim_mean": round(float(np.mean(ssims)), 5),
            "mean_gate": round(float(np.mean(gates)), 4),
            "gate_zero_dirs": f"{gate_zero_dirs}/{total_dirs}",
            "gate_open_pct": round(100.0 * (1.0 - gate_zero_dirs / max(total_dirs, 1)), 2),
        }
    return summary


def train_and_eval_variant(
    variant_tag: str,
    seed: int,
    ablation_mode: str,
    ungated: bool,
    feats: list[np.ndarray],
    gts: list[np.ndarray],
    device: torch.device,
    epochs: int = 60,
    lr: float = 1e-4,
) -> dict:
    set_seed(seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    dataset = CachedC25Dataset(feats, gts, ablation_mode=ablation_mode, patch_size=128, samples_per_epoch=512, psf_sigma_px=2.0)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0).to(device)
    init_h = hashlib.sha256()
    for _k, _v in sorted(model.state_dict().items()):
        init_h.update(_k.encode("utf-8"))
        init_h.update(_v.detach().cpu().numpy().tobytes())
    initial_sha256 = init_h.hexdigest()
    batch_h = hashlib.sha256()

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
            print(f"  [{variant_tag}] ep {ep:02d}/{epochs} L1={avg_loss:.6f} ({time.time()-t0:.1f}s)", flush=True)

    batches_sha256 = batch_h.hexdigest()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = MODEL_DIR / f"pi_slssim_{variant_tag}_{ts}.pth"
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
        "ablation_mode": ablation_mode,
        "ungated": ungated,
        "variant_tag": variant_tag,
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
        "lr": lr,
        "num_frames": 9,
        "psf_sigma": 2.0,
        "input_mode": "c25_demod_gated",
        "ablation_mode": ablation_mode,
        "ungated": ungated,
        "frame_equalize": False,
        "variant_tag": variant_tag,
        "best_loss": best_loss,
        "seed": seed,
        "epochs": epochs,
        "training_args": training_args,
        "loss_weights": loss_weights,
        "initial_sha256": initial_sha256,
        "batches_sha256": batches_sha256,
    }, ckpt_path)

    val_res = eval_biosr_split(model, device, "val", ablation_mode=ablation_mode, ungated=ungated)
    init_sim_db()
    run_id = log_sim_run(
        model_name=f"PI-sLSSIM-RCAN ({variant_tag})",
        task_tag="Task4",
        scale=1,
        lr=lr,
        num_frames=9,
        epochs=epochs,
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

    causal_res = eval_causal_c24_4(model, device, ablation_mode=ablation_mode, ungated=ungated, num_pairs=24)
    ext_res = eval_external_biotisr_54(model, device, ablation_mode=ablation_mode, ungated=ungated)
    stress_res = {}
    for sp_name in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"):
        sr = eval_biosr_split(model, device, sp_name, ablation_mode=ablation_mode, ungated=ungated)
        stress_res[sp_name] = {k: v for k, v in sr.items() if k != "per_sample"}

    out = {
        "variant_tag": variant_tag,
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
    (RESULTS_DIR / f"{variant_tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"DONE {variant_tag} (run_id={run_id}): val PSNR={val_res['all_psnr']:.4f} "
        f"(CCP={val_res['ccp_psnr']:.4f}, MT={val_res['mt_psnr']:.4f}) "
        f"MT_hits={val_res['mt_hits']} (<=6px={val_res['mt_hits_le6']}, FP={val_res['mt_fp']}) "
        f"Ext54(def/Q)={ext_res['default_biosr_prior']['psnr_mean']:.3f}/{ext_res['external_Q_dev']['psnr_mean']:.3f}",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "stage0", "stage1", "stage2"], default="all")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 0: Full zero-training evaluation of Run 125 + Run 17 on BioTISR 54 dedup
    if args.stage in ("all", "stage0") and not (RESULTS_DIR / "stage0_run125.json").exists():
        print("=== STAGE 0: Zero-Training Full Eval of Run 125 ===", flush=True)
        db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
        p125 = PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=125").fetchone()[0]
        m125, _ = ev.load_entry_model(p125, device)
        val125 = eval_biosr_split(m125, device, "val", "full", False)
        stress125 = {
            sp: {k: v for k, v in eval_biosr_split(m125, device, sp, "full", False).items() if k != "per_sample"}
            for sp in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration")
        }
        causal125 = eval_causal_c24_4(m125, device, "full", False, num_pairs=24)
        ext125 = eval_external_biotisr_54(m125, device, "full", False)

        # Also evaluate Run 17 (Full9 s42) on exact same 54 dedup BioTISR fields for direct comparison
        p17 = PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=17").fetchone()[0]
        m17, c17 = ev.load_entry_model(p17, device)
        ext_files = [f for f in sorted((BIOTISR_ROOT / "raw").glob("Microtubules_Cell_*_level_02.tif")) if "_Cell_054_" not in f.name]
        r17_psnr, r17_ssim = [], []
        for rp in ext_files:
            raw_al = ev.align_raw_stack_to_size(load_raw_sim_stack(rp, expected_frames=9), 1004, 1004)
            gt = load_grayscale_2d(BIOTISR_ROOT / "gt" / rp.name)
            pred = infer_tiled_raised_cosine(m17, raw_al, device=device, psf_sigma_px=c17["psf_sigma"], input_mode="full9", frame_equalize=False)
            r17_psnr.append(float(psnr(gt, pred, data_range=1.0)))
            r17_ssim.append(float(ssim(gt, pred, data_range=1.0)))
        ext17 = {"num_fields": len(ext_files), "psnr_mean": round(float(np.mean(r17_psnr)), 5), "ssim_mean": round(float(np.mean(r17_ssim)), 5)}

        s0 = {"run_id": 125, "val": val125, "stress": stress125, "causal": causal125, "external_54": ext125, "run17_external_54": ext17}
        (RESULTS_DIR / "stage0_run125.json").write_text(json.dumps(s0, indent=2), encoding="utf-8")
        print("STAGE0_SUMMARY", json.dumps({"ext125": ext125, "ext17": ext17, "stress125": stress125}), flush=True)

    train_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "train"))

    # Stage 1: Main model seed=123 and seed=2026
    if args.stage in ("all", "stage1"):
        print("=== STAGE 1: Main Model Seeds 123 & 2026 ===", flush=True)
        feats_gated, gts = ensure_train_cache(train_pairs, ungated=False)
        for sd in (123, 2026):
            vtag = f"c25_2_demod_gated_s{sd}"
            if (RESULTS_DIR / f"{vtag}.json").exists():
                print(f"SKIP {vtag} (already completed)", flush=True)
                continue
            train_and_eval_variant(vtag, sd, "full", False, feats_gated, gts, device)

    # Stage 2: Same-pipeline retrained ablations at seed=42
    if args.stage in ("all", "stage2"):
        print("=== STAGE 2: Retrained Component Ablations (seed=42) ===", flush=True)
        feats_gated, gts = ensure_train_cache(train_pairs, ungated=False)
        for vtag, amode in [
            ("c25_2_ablate_no_hf_s42", "no_hf"),
            ("c25_2_ablate_no_env_s42", "no_env"),
            ("c25_2_ctrl_dc3_hr_s42", "dc3_hr"),
        ]:
            if (RESULTS_DIR / f"{vtag}.json").exists():
                print(f"SKIP {vtag} (already completed)", flush=True)
                continue
            train_and_eval_variant(vtag, 42, amode, False, feats_gated, gts, device)

        if not (RESULTS_DIR / "c25_2_ablate_no_gate_s42.json").exists():
            feats_ungated, gts = ensure_train_cache(train_pairs, ungated=True)
            train_and_eval_variant("c25_2_ablate_no_gate_s42", 42, "full", True, feats_ungated, gts, device)

    print("ALL_REQUESTED_STAGES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
