"""Independent, read-only cross-examination of C24-4 / C25-1.

This script NEVER trains and opens the experiment DB in SQLite read-only mode.
It supports four auditable steps:

  meta      checkpoint SHA256 / metadata / DB completeness (no inference)
  biosr     Run 125 frozen-input channel ablations on the 16 BioSR val fields
  causal    C24-4 Family A/B1 ablations, deterministic noise seeds, blind vs known k
  external  BioTISR Run 125 with default (BioSR) carriers vs supplied external carriers

All numeric results go to the system temporary directory as JSON.  The only
workspace write is an optional stitched comparison figure under output/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.sim_physics import fourier_upsample_2x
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
from Task4.PI_sLSSIM.audit_external import detect, ev, profiles, sites, splits
from Task4.PI_sLSSIM.c25_demod_stem import (
    DEFAULT_CARRIERS_CYC_PER_HR,
    _blind_estimate_direction,
    compute_blind_demod_gated_9ch,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    align_raw_stack_to_size,
    discover_task4_samples,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)

RUN_IDS = (13, 17, 84, 94, 100, 122, 123, 124, 125)
EXPECTED_SHA256 = {
    13: "3b1d9f35c23dc5d0a2563e0874568673cfb978e6724338e132ce46cebdb13dc7",
    17: "1d5a5733a7950490d8b5d94767891f2e307fdb8090409a56ab64e19340a01b03",
    84: "c5be85908646131dc45f9cca5dfce8efda46c01ec2ca3ee2e6e2f250686fc226",
    94: "3e21500e8e2c7169447e845b71a72c53e0a19f98c2a383739fe6a728ecfb626d",
    100: "392f10152a597434683921b2b2f58ff75ab67fdcaaa38b658a980b5084b81411",
    122: "8be0b8a5aa3df5bdfbb247fb1757ea1eb0290799a6758527b3eadee16d3d2ca0",
    123: "f20b87594b381cf5d6552b187f45a990e55eedc38056749c111e152c720c2849",
    124: "1bdc6951e3901ac11630bdb28d45924013850417887e52254fb3967aceca39ca",
    125: "0cd1dfc6ec8da83c978d35d55e9c9ce887ac85b59e74db5d64651f2332b17099",
}

# C21 median BioTISR carrier vectors (cycles / 1004 HR px), measured on development fields.
BIOTISR_CARRIERS = np.array(
    [[32.08, -167.165], [160.36, -56.02], [129.575, 111.075]], dtype=np.float64
) / 1004.0

VARIANTS = (
    "normal",
    "hf_zero",
    "env_zero",
    "dc_only",
    "hf_neg",
    "hf_rot120",
    "hf_shuffle",
)


def _json_dump(obj: dict, name: str) -> Path:
    path = Path(tempfile.gettempdir()) / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print("JSON_OUT", path, flush=True)
    return path


def _read_db() -> sqlite3.Connection:
    return sqlite3.connect((PROJECT_ROOT / "db" / "sim_experiments.db").as_uri() + "?mode=ro", uri=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_run_ckpt(run_id: int):
    db = _read_db()
    row = db.execute(
        "SELECT ckpt_path, scale, lr, epochs, num_frames FROM sim_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    db.close()
    if row is None:
        raise KeyError(run_id)
    path = PROJECT_ROOT / row[0]
    state = torch.load(path, map_location="cpu", weights_only=True)
    return path, state, {"scale": row[1], "lr": row[2], "epochs": row[3], "num_frames": row[4]}


def cmd_meta(args: argparse.Namespace) -> dict:
    db = _read_db()
    out = {"runs": {}, "training_args_diff": {}, "metadata_anomalies": []}
    for rid in RUN_IDS:
        row = db.execute("SELECT * FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
        cols = [d[0] for d in db.execute("SELECT * FROM sim_runs WHERE run_id=?", (rid,)).description]
        run = dict(zip(cols, row))
        path = PROJECT_ROOT / run["ckpt_path"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        sample_rows = db.execute(
            "SELECT sample_name, model_psnr, model_ssim, model_nrmse FROM sim_metrics "
            "WHERE run_id=? AND eval_split='val' ORDER BY sample_name",
            (rid,),
        ).fetchall()
        sha = _sha256(path)
        rec = {
            "db": run,
            "sha256": sha,
            "sha256_matches_handover": sha == EXPECTED_SHA256[rid],
            "ckpt_keys": sorted(state.keys()),
            "has_training_args": "training_args" in state,
            "n_val_rows": len(sample_rows),
            "n_unique_sample_names": len({r[0] for r in sample_rows}),
            "val_sample_names": [r[0] for r in sample_rows],
            "mean_psnr": round(float(np.mean([r[1] for r in sample_rows])), 6),
            "mean_ssim": round(float(np.mean([r[2] for r in sample_rows])), 6),
        }
        if "training_args" in state:
            rec["training_args"] = state["training_args"]
        for k in (
            "best_loss",
            "best_val_psnr",
            "epochs",
            "input_mode",
            "frame_equalize",
            "features",
            "num_groups",
            "num_rcab",
            "proximal_steps",
            "psf_sigma",
            "scale",
            "zernike_aug_prob",
            "zernike_max_rms",
            "initial_sha256",
            "batches_sha256",
            "loss_weights",
        ):
            if k in state:
                rec[k] = state[k]
        out["runs"][str(rid)] = rec
        if len(sample_rows) != 16 or len({r[0] for r in sample_rows}) != 16:
            out["metadata_anomalies"].append(f"Run {rid}: val rows != 16 unique")
        if run["task_tag"] == "Task4" and run["scale"] != 1:
            out["metadata_anomalies"].append(
                f"Run {rid}: DB scale={run['scale']} (expected 1 for scale=1 RCAN)"
            )
        if run["task_tag"] == "Task4" and float(run["lr"]) <= 0.0:
            out["metadata_anomalies"].append(f"Run {rid}: DB lr={run['lr']} (actual Adam lr=1e-4)")
    db.close()

    a17 = out["runs"]["17"].get("training_args", {})
    a122 = out["runs"]["122"].get("training_args", {})
    keys = sorted(set(a17) | set(a122))
    out["training_args_diff"] = {
        k: {"run17": a17.get(k), "run122": a122.get(k)} for k in keys if a17.get(k) != a122.get(k)
    }
    out["run125_missing_fields"] = [
        k
        for k in (
            "training_args",
            "initial_sha256",
            "batches_sha256",
            "loss_weights",
            "lr",
            "scale",
            "zernike_aug_prob",
        )
        if k not in out["runs"]["125"]
    ]
    _json_dump(out, "C25X_meta.json")
    return out


def cmd_head_drift(args: argparse.Namespace) -> dict:
    """Directly measure how far the first-layer DC/AC subspaces moved from the
    recreated seed-42 initialization.  Read-only; no training."""
    from Task4.PI_sLSSIM.audit_c24_5_network_trace import U_BASIS
    from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
    from Task4.PI_sLSSIM.train_eval_c25 import set_seed

    def decompose(model):
        w = model.head.weight.detach().float().cpu().numpy()[:, :9].reshape(64, 3, 3, 3, 3)
        proj = np.einsum("bp,odpij->odbij", U_BASIS, w)
        return proj[:, :, 0], proj[:, :, 1:]

    set_seed(42)
    init = PIDLsLSSIM_RCAN(
        in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0
    )
    h = hashlib.sha256()
    for p in init.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    dc0, ac0 = decompose(init)
    out = {
        "fresh_seed42_initial_sha256": h.hexdigest(),
        "init_dim_corrected_ms_ac_to_dc": float(0.5 * np.sum(ac0 ** 2) / np.sum(dc0 ** 2)),
        "runs": {},
    }
    for rid in (17, 122, 125):
        path, state, _ = _load_run_ckpt(rid)
        m = PIDLsLSSIM_RCAN(
            in_channels=10,
            out_channels=1,
            features=64,
            num_groups=5,
            num_rcab=6,
            proximal_steps=0,
        )
        m.load_state_dict(state["model_state_dict"])
        dc, ac = decompose(m)
        out["runs"][str(rid)] = {
            "ckpt": str(path.relative_to(PROJECT_ROOT)),
            "dc_rel_l2_drift_from_init": float(np.linalg.norm(dc - dc0) / np.linalg.norm(dc0)),
            "ac_rel_l2_drift_from_init": float(np.linalg.norm(ac - ac0) / np.linalg.norm(ac0)),
            "dim_corrected_ms_ac_to_dc": float(0.5 * np.sum(ac ** 2) / np.sum(dc ** 2)),
        }
    _json_dump(out, "C25X_head_drift.json")
    return out


def _feature_variants(
    raw_norm_9_lr: np.ndarray,
    known_carriers_cyc_hr: np.ndarray | None,
    refine_carrier: bool,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Reproduce BlindDemodGatedStem, retaining the complex shifted sideband for
    phase ablations.  normal is asserted equal to the production function."""
    _, h_lr, w_lr = raw_norm_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2
    raw_3x3 = raw_norm_9_lr.astype(np.float64).reshape(3, 3, h_lr, w_lr)
    dc_lr = raw_3x3.mean(axis=1)
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (raw_3x3 * ph_vec).mean(axis=1) * 2.0

    dc_hr = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)
    otf_hr = build_sim_otf(h2, cutoff_hr=0.21).astype(np.float64)
    yy, xx = np.indices((h2, w2), dtype=np.float64)
    carriers_init = DEFAULT_CARRIERS_CYC_PER_HR if known_carriers_cyc_hr is None else known_carriers_cyc_hr
    z_complex = np.empty((3, h2, w2), dtype=np.complex128)
    env = np.empty((3, h2, w2), dtype=np.float32)
    meta = []
    for d in range(3):
        k_cyc_hr, phi0, coh = _blind_estimate_direction(
            dc_lr[d],
            ac_lr[d],
            carriers_init[d],
            otf_hr,
            refine_carrier=(refine_carrier and known_carriers_cyc_hr is None),
        )
        gate = float(np.clip((coh - 0.05) / 0.20, 0.0, 1.0))
        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        ramp_minus = np.exp(-2j * np.pi * (k_cyc_hr[0] * yy + k_cyc_hr[1] * xx) - 1j * phi0)
        z_complex[d] = gate * 2.0 * c_plus_sp * ramp_minus
        env[d] = np.clip(gate * 2.0 * np.abs(c_plus_sp), 0.0, 1.0).astype(np.float32)
        meta.append(
            {
                "k_cyc_hr": [float(k_cyc_hr[0]), float(k_cyc_hr[1])],
                "phi0_deg": float(np.degrees(phi0)),
                "coherence": float(coh),
                "gate": gate,
            }
        )
    normal = np.empty((9, h2, w2), dtype=np.float32)
    normal[:3] = dc_hr
    normal[3:6] = np.clip(z_complex.real, -1.0, 1.0).astype(np.float32)
    normal[6:9] = env

    out = {"normal": normal}
    for name in VARIANTS[1:]:
        f = normal.copy()
        if name == "hf_zero":
            f[3:6] = 0.0
        elif name == "env_zero":
            f[6:9] = 0.0
        elif name == "dc_only":
            f[3:9] = 0.0
        elif name == "hf_neg":
            f[3:6] *= -1.0
        elif name == "hf_rot120":
            theta = 2.0 * np.pi / 3.0
            f[3:6] = np.clip(
                np.cos(theta) * z_complex.real - np.sin(theta) * z_complex.imag, -1.0, 1.0
            ).astype(np.float32)
        elif name == "hf_shuffle":
            for d in range(3):
                f[3 + d] = np.roll(normal[3 + d], shift=(317 + d * 101, 509 + d * 73), axis=(0, 1))
        else:
            raise KeyError(name)
        out[name] = f
    return out, meta


def _infer_feat(model, feat9: np.ndarray, device, psf_sigma: float = 2.0) -> np.ndarray:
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


def _spectrum_corr(pred: np.ndarray, gt: np.ndarray, win: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    sp = np.fft.fft2((pred - pred.mean()) * win)
    tg = np.fft.fft2((gt - gt.mean()) * win)
    out = {}
    for name, mask in masks.items():
        out[name] = float(
            np.vdot(sp[mask], tg[mask]).real
            / max(np.linalg.norm(sp[mask]) * np.linalg.norm(tg[mask]), 1e-12)
        )
    return out


def cmd_biosr(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path, state, dbmeta = _load_run_ckpt(125)
    model, cfg = ev.load_entry_model(path, device)
    pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "val"))
    win = np.outer(np.hanning(1004), np.hanning(1004))
    freq = np.fft.fftfreq(1004)
    rad = np.hypot(freq[:, None], freq[None, :])
    masks = {"mid_15_22": (rad >= 0.15) & (rad < 0.22), "sim_22_34": (rad >= 0.22) & (rad < 0.34)}

    rows = []
    stem_checked = False
    selected_preds = None
    selected_meta = None
    t0 = time.time()
    for idx, (rp, gp) in enumerate(pairs, 1):
        raw = load_raw_sim_stack(rp, expected_frames=9)
        gt = load_grayscale_2d(gp)
        feats, meta = _feature_variants(raw, None, True)
        if not stem_checked:
            ref, ref_meta = compute_blind_demod_gated_9ch(raw)
            diff = float(np.max(np.abs(feats["normal"] - ref)))
            assert diff < 1e-6, f"stem reproduction mismatch: {diff}"
            print("STEM_REPRO_MAX_ABS_DIFF", diff, flush=True)
            stem_checked = True
        is_mt = rp.name.startswith("Microtubules")
        if is_mt:
            a_s, b_s, _ = sites(gt)
            d_gap = a_s[3] - a_s[2]
        for variant in VARIANTS:
            pred = _infer_feat(model, feats[variant], device, psf_sigma=2.0)
            rec = {
                "sample": rp.name,
                "kind": "CCPs" if not is_mt else "Microtubules",
                "variant": variant,
                "psnr": float(psnr(gt, pred, data_range=1.0)),
                "ssim": float(ssim(gt, pred, data_range=1.0)),
                "nrmse": float(nrmse(gt, pred)),
                **{
                    k: v
                    for k, v in _spectrum_corr(pred, gt, win, masks).items()
                },
            }
            if is_mt:
                hit = detect(profiles(pred, a_s), d_gap)["hit"]
                fp = splits(profiles(pred, b_s)[:, :17])
                rec["mt_hits"] = int(hit.sum())
                rec["mt_hits_le6"] = int((hit & (d_gap <= 6)).sum())
                rec["mt_fp"] = int(fp.sum())
            rows.append(rec)
            if rp.name == "Microtubules_Cell_054_level_04.tif":
                if selected_preds is None:
                    selected_preds = {}
                selected_preds[variant] = pred
                selected_meta = {"a_sites": a_s, "d_gap": d_gap}
        print(
            f"BIOSR_FIELD {idx}/{len(pairs)} {rp.name} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
    summary = defaultdict(lambda: {"psnr": [], "ssim": [], "mid": [], "sim": [], "mt_hits": 0, "mt_le6": 0, "mt_fp": 0})
    for rec in rows:
        s = summary[rec["variant"]]
        s["psnr"].append(rec["psnr"])
        s["ssim"].append(rec["ssim"])
        s["mid"].append(rec["mid_15_22"])
        s["sim"].append(rec["sim_22_34"])
        if rec["kind"] == "Microtubules":
            s["mt_hits"] += rec["mt_hits"]
            s["mt_le6"] += rec["mt_hits_le6"]
            s["mt_fp"] += rec["mt_fp"]
    aggregate = {}
    for variant, s in summary.items():
        aggregate[variant] = {
            "psnr_all": float(np.mean(s["psnr"])),
            "ssim_all": float(np.mean(s["ssim"])),
            "mt_hits": s["mt_hits"],
            "mt_hits_le6": s["mt_le6"],
            "mt_fp": s["mt_fp"],
        }
        for kind in ("CCPs", "Microtubules"):
            sub = [r for r in rows if r["variant"] == variant and r["kind"] == kind]
            aggregate[variant][f"{kind}_psnr"] = float(np.mean([r["psnr"] for r in sub]))
            aggregate[variant][f"{kind}_ssim"] = float(np.mean([r["ssim"] for r in sub]))
            aggregate[variant][f"{kind}_mid"] = float(np.mean([r["mid_15_22"] for r in sub]))
            aggregate[variant][f"{kind}_sim"] = float(np.mean([r["sim_22_34"] for r in sub]))
    out = {
        "note": "Deterministic BioSR val inference; normal must reproduce DB Run125. "
        "Variants after normal are post-hoc input-space interventions on the SAME weights.",
        "run_id": 125,
        "ckpt": str(path.relative_to(PROJECT_ROOT)),
        "dbmeta": dbmeta,
        "aggregate": aggregate,
        "rows": rows,
        "stem_meta_first_field": meta,
    }
    if selected_preds is not None:
        gt = load_grayscale_2d(
            next(gp for rp, gp in pairs if rp.name == "Microtubules_Cell_054_level_04.tif")
        )
        out["selected_field"] = "Microtubules_Cell_054_level_04.tif"
    _json_dump(out, "C25X_biosr.json")
    if selected_preds is not None:
        _save_biosr_figure(selected_preds, gt, aggregate)
    return out


def _save_biosr_figure(preds: dict, gt: np.ndarray, aggregate: dict) -> None:
    outdir = PROJECT_ROOT / "output/Task4/PI_sLSSIM/cross_exam_c25"
    outdir.mkdir(parents=True, exist_ok=True)
    # Foreground-centred fixed crop of the same field for every variant.
    sm = ndi.gaussian_filter(gt, 12.0)
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    cy = int(np.clip(cy, 180, gt.shape[0] - 181))
    cx = int(np.clip(cx, 180, gt.shape[1] - 181))
    y0, y1, x0, x1 = cy - 180, cy + 180, cx - 180, cx + 180
    names = ["normal", "hf_zero", "env_zero", "dc_only", "hf_neg", "hf_rot120", "hf_shuffle"]
    fig, axes = plt.subplots(3, 4, figsize=(15.8, 11.5))
    panels = [("GT", gt)] + [(n, preds[n]) for n in names]
    vmax = max(0.35, float(np.percentile(gt[y0:y1, x0:x1], 99.8)) * 1.1)
    for ax, (title, im) in zip(axes.ravel()[: len(panels)], panels):
        ax.imshow(im[y0:y1, x0:x1], cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    axb = axes.ravel()[len(panels)]
    axb.set_position([0.08, 0.07, 0.84, 0.20])
    xs = np.arange(len(names))
    axb.bar(xs - 0.18, [aggregate[n]["psnr_all"] for n in names], 0.36, label="PSNR all")
    axb.set_xticks(xs)
    axb.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    axb.set_ylabel("PSNR (dB)")
    axb2 = axb.twinx()
    axb2.plot(xs, [aggregate[n]["mt_hits_le6"] for n in names], "o-", color="crimson", label="MT <=6 px hits")
    axb2.set_ylabel("MT <=6 px hits")
    axb.set_title("Frozen Run125 input ablations (BioSR val 16)")
    for ax in axes.ravel()[len(panels) + 1 :]:
        ax.axis("off")
    fig.suptitle("C25 cross-exam: does Run125 rely on shifted HF (3..5) / envelope (6..8)?", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "c25_cross_exam_ablation_comparison.png", dpi=145)
    plt.close(fig)
    print("FIGURE_OUT", outdir / "c25_cross_exam_ablation_comparison.png", flush=True)


def cmd_causal(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path, state, _ = _load_run_ckpt(125)
    model, cfg = ev.load_entry_model(path, device)
    conditions = [
        ("noiseless", 0.0, 0.0, 0),
        ("high_4000ph", 4000.0, 0.002, 100),
        ("med_900ph", 900.0, 0.004, 200),
        ("low_220ph", 220.0, 0.008, 300),
    ]
    out = {
        "note": "Deterministic noise seed: 910000 + p_idx*37 + cond_offset. "
        "Original C24-4/C25 used abs(hash(cond_name)) so its exact realization is process-dependent.",
        "run_id": 125,
        "families": {},
    }
    for fam_key, builder in [
        ("FamilyA", make_family_a_oob_pair),
        ("FamilyB1", make_family_b_linepair),
    ]:
        pairs_data = [builder(i) for i in range(args.num_pairs)]
        for cond_name, photons, read_std, cond_offset in conditions:
            if args.causal_conditions and cond_name not in args.causal_conditions:
                continue
            otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21)
            method_map = defaultdict(lambda: {"acc": [], "margin": [], "dip": [], "res20": 0})
            metas_known, metas_blind = [], []
            t0 = time.time()
            for p_idx, (oa, ob, mask, meta) in enumerate(pairs_data):
                rng = np.random.default_rng(910000 + p_idx * 37 + cond_offset)
                ph0 = rng.uniform(0.0, 2.0 * np.pi, size=3)
                ra, _ = forward_sim_stack(oa, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                rb, _ = forward_sim_stack(ob, otf_true, ph0, modulation=0.80, photons=photons, read_std=read_std, rng=rng)
                na = ((ra - ra.min()) / max(ra.max() - ra.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                nb = ((rb - rb.min()) / max(rb.max() - rb.min(), 1e-8)).reshape(9, LR_SIZE, LR_SIZE).astype(np.float32)
                f_known_a, mka = _feature_variants(na, CARRIERS_CYC_PER_HR, False)
                f_known_b, mkb = _feature_variants(nb, CARRIERS_CYC_PER_HR, False)
                f_blind_a, mba = _feature_variants(na, None, True)
                f_blind_b, mbb = _feature_variants(nb, None, True)
                metas_known += mka + mkb
                metas_blind += mba + mbb
                variants = ["normal", "hf_zero", "env_zero", "dc_only", "hf_neg", "hf_rot120"]
                for variant in variants:
                    pa = _infer_feat(model, f_known_a[variant], device)
                    pb = _infer_feat(model, f_known_b[variant], device)
                    ok, marg, _ = cross_pair_score(pa, pb, oa, ob, mask)
                    method_map[variant]["acc"].append(ok)
                    method_map[variant]["margin"].append(marg)
                    if fam_key == "FamilyB1":
                        dd, r20 = linepair_dip_delta(pa, pb, meta)
                        method_map[variant]["dip"].append(dd)
                        method_map[variant]["res20"] += r20
                # Default BioSR carrier bank, no known Carriers passed (pure blind stem).
                pa = _infer_feat(model, f_blind_a["normal"], device)
                pb = _infer_feat(model, f_blind_b["normal"], device)
                ok, marg, _ = cross_pair_score(pa, pb, oa, ob, mask)
                method_map["normal_blind_default"]['acc'].append(ok)
                method_map["normal_blind_default"]['margin'].append(marg)
                if fam_key == "FamilyB1":
                    dd, r20 = linepair_dip_delta(pa, pb, meta)
                    method_map["normal_blind_default"]["dip"].append(dd)
                    method_map["normal_blind_default"]["res20"] += r20
            rec = {}
            for method, v in method_map.items():
                rec[method] = {
                    "pair_count": f"{int(np.sum(v['acc']))}/{len(v['acc'])}",
                    "pair_acc": float(np.mean(v["acc"])),
                    "margin_mean": float(np.mean(v["margin"])),
                    "gate_known_mean": float(np.mean([m["gate"] for m in metas_known])),
                    "gate_blind_mean": float(np.mean([m["gate"] for m in metas_blind])),
                    "coherence_known_mean": float(np.mean([m["coherence"] for m in metas_known])),
                    "coherence_blind_mean": float(np.mean([m["coherence"] for m in metas_blind])),
                }
                if fam_key == "FamilyB1":
                    rec[method]["resolved_20pct"] = f"{v['res20']}/{len(v['dip'])}"
                    rec[method]["dip_delta_mean"] = float(np.mean(v["dip"]))
            out["families"][f"{fam_key}__{cond_name}"] = rec
            print(
                "CAUSAL",
                f"{fam_key}__{cond_name}",
                json.dumps({k: {"pair_count": r["pair_count"], "margin": round(r["margin_mean"], 4),
                                "gate_blind": round(r["gate_blind_mean"], 3),
                                **({"resolved": r["resolved_20pct"]} if "resolved_20pct" in r else {})}
                            for k, r in rec.items()}),
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    _json_dump(out, "C25X_causal.json")
    return out


def _ext_eval_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    return {
        "psnr": float(psnr(gt, pred, data_range=1.0)),
        "ssim": float(ssim(gt, pred, data_range=1.0)),
        "nrmse": float(nrmse(gt, pred)),
    }


def cmd_external(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path, state, _ = _load_run_ckpt(125)
    model, cfg = ev.load_entry_model(path, device)
    raw_files = sorted((PROJECT_ROOT / "datasets/Task4/external_biotisr/raw").glob("*.tif"))
    if args.external_dedup:
        raw_files = [p for p in raw_files if "Cell_054_" not in p.name]
    if args.external_limit:
        raw_files = raw_files[: args.external_limit]
    model17 = None
    if args.with_run17:
        path17, _, _ = _load_run_ckpt(17)
        model17, cfg17 = ev.load_entry_model(path17, device)
    rows = []
    t0 = time.time()
    for idx, rp in enumerate(raw_files, 1):
        gp = PROJECT_ROOT / "datasets/Task4/external_biotisr/gt" / rp.name
        raw = load_raw_sim_stack(rp, expected_frames=9)
        gt = load_grayscale_2d(gp)
        # Default bank = BioSR prior; no BioTISR-specific carrier supplied.
        feats_blind, meta_blind = _feature_variants(raw, None, True)
        pred_blind = _infer_feat(model, feats_blind["normal"], device)
        # Oracle external carrier bank from C21 fixed development calibrations.
        feats_ext, meta_ext = _feature_variants(raw, BIOTISR_CARRIERS, False)
        pred_ext = _infer_feat(model, feats_ext["normal"], device)
        rec = {
            "sample": rp.name,
            "default_bmos": {"metrics": _ext_eval_metrics(pred_blind, gt), "meta": meta_blind},
            "external_carriers": {"metrics": _ext_eval_metrics(pred_ext, gt), "meta": meta_ext},
        }
        if model17 is not None:
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            pred17 = _infer_feat(model17, raw_aligned, device)
            rec["run17_full9"] = {"metrics": _ext_eval_metrics(pred17, gt)}
        rows.append(rec)
        print(
            f"EXTERNAL_FIELD {idx}/{len(raw_files)} {rp.name} "
            f"psnr default={rec['default_bmos']['metrics']['psnr']:.3f} "
            f"ext_k={rec['external_carriers']['metrics']['psnr']:.3f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
    def agg(key, path_keys):
        vals = []
        for r in rows:
            v = r
            for k in path_keys:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))
    agg_out = {
        "n_fields": len(rows),
        "raw_file_count": len(list((PROJECT_ROOT / "datasets/Task4/external_biotisr/raw").glob("*.tif"))),
        "run125_default_psnr": agg("", ["default_bmos", "metrics", "psnr"]),
        "run125_default_ssim": agg("", ["default_bmos", "metrics", "ssim"]),
        "run125_external_k_psnr": agg("", ["external_carriers", "metrics", "psnr"]),
        "run125_external_k_ssim": agg("", ["external_carriers", "metrics", "ssim"]),
        "default_gate_mean": float(np.mean([m["gate"] for r in rows for m in r["default_bmos"]["meta"]])),
        "external_gate_mean": float(np.mean([m["gate"] for r in rows for m in r["external_carriers"]["meta"]])),
    }
    if model17 is not None:
        agg_out["run17_psnr"] = agg("", ["run17_full9", "metrics", "psnr"])
        agg_out["run17_ssim"] = agg("", ["run17_full9", "metrics", "ssim"])
    out = {
        "note": "BioTISR level_02, distinct cells only if --external-dedup. external_carriers is oracle "
        "carrier supplied (C21 median), not a deployable setting. Default is pure blind BioSR prior.",
        "carrier_source": "C21 Q median cycles/1004 HR px",
        "aggregate": agg_out,
        "rows": rows,
    }
    _json_dump(out, "C25X_external.json")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["meta", "head-drift", "biosr", "causal", "external"])
    p.add_argument("--num-pairs", type=int, default=24)
    p.add_argument("--causal-conditions", nargs="*", default=None)
    p.add_argument("--external-limit", type=int, default=0)
    p.add_argument("--external-dedup", action="store_true")
    p.add_argument("--with-run17", action="store_true")
    args = p.parse_args()
    if args.mode == "meta":
        cmd_meta(args)
    elif args.mode == "head-drift":
        cmd_head_drift(args)
    elif args.mode == "biosr":
        cmd_biosr(args)
    elif args.mode == "causal":
        cmd_causal(args)
    elif args.mode == "external":
        cmd_external(args)


if __name__ == "__main__":
    main()
