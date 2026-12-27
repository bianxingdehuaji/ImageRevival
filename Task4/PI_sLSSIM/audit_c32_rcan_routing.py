"""C32 Stage 1A: Read-only GPU probe of RCAN head weights, 30-layer CALayer routing, and Integrated Gradients.

Strictly read-only on frozen c31_multi_wiener_s{42,123,2026} (Run 162, 163, 164).
No training, no DB/checkpoint writes.
Outputs:
  output/Task4/PI_sLSSIM/c32_routing_audit/c32_routing_audit.json
  output/Task4/PI_sLSSIM/c32_routing_audit/c32_routing_diagnostics.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.pi_slssim_model import CALayer, PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import make_psf_channel
from Task4.PI_sLSSIM.run_c31_broadnet import BIOSR4_ROOT, STRESS_ROOT, compute_multi_wiener_9ch

CKPTS = {
    42: PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM" / "c31_multi_wiener_s42_20261225_181214.pth",
    123: PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM" / "c31_multi_wiener_s123_20261225_193816.pth",
    2026: PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM" / "c31_multi_wiener_s2026_20261225_201356.pth",
}
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c32_routing_audit"
CH_NAMES = ["DC0", "DC1", "DC2", "w0.05", "w0.18", "w0.50", "HF0", "HF1", "HF2", "PSF"]
GROUP_SLICES = {
    "DC": [0, 1, 2],
    "w0.05": [3],
    "w0.18": [4],
    "w0.50": [5],
    "HF": [6, 7, 8],
}


def load_model(ckpt_path: Path, device: torch.device) -> PIDLsLSSIM_RCAN:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def analyze_head_weights(model: PIDLsLSSIM_RCAN) -> dict:
    """Analyze [64, 10, 3, 3] head conv weights: per-channel energy share & signed cross-w cosine."""
    w = model.head.weight.detach().float().cpu().numpy()  # [64, 10, 3, 3]
    e_mc = np.sum(w ** 2, axis=(2, 3))  # [64, 10]
    e_ch = e_mc.sum(axis=0)
    e_share = e_ch / (e_ch.sum() + 1e-12)

    # Signed cosine similarity between w0.05 (ch3), w0.18 (ch4), w0.50 (ch5) across the 64 filters
    def _pair_cos(c1: int, c2: int) -> dict:
        v1 = w[:, c1].reshape(64, -1)
        v2 = w[:, c2].reshape(64, -1)
        n1 = np.linalg.norm(v1, axis=1) + 1e-12
        n2 = np.linalg.norm(v2, axis=1) + 1e-12
        cos = np.sum(v1 * v2, axis=1) / (n1 * n2)
        return {
            "mean": round(float(cos.mean()), 4),
            "median": round(float(np.median(cos)), 4),
            "frac_neg_lt_m03": round(float((cos < -0.3).mean()), 4),
            "frac_pos_gt_p03": round(float((cos > 0.3).mean()), 4),
        }

    return {
        "channel_energy_share": {CH_NAMES[i]: round(float(e_share[i]), 4) for i in range(10)},
        "cos_w005_w050": _pair_cos(3, 5),
        "cos_w005_w018": _pair_cos(3, 4),
        "cos_w018_w050": _pair_cos(4, 5),
        "filter_affinity_matrix": (e_mc / (e_mc.sum(axis=1, keepdims=True) + 1e-12)).tolist(),
    }


def extract_center_crop_10ch(raw_u16: np.ndarray, crop: int = 256) -> np.ndarray:
    feat = compute_multi_wiener_9ch(raw_u16)
    _, h, w = feat.shape
    y0 = max(0, (h - crop) // 2)
    x0 = max(0, (w - crop) // 2)
    f_c = feat[:, y0 : y0 + crop, x0 : x0 + crop]
    psf = make_psf_channel(f_c.shape[1], f_c.shape[2])
    return np.concatenate([f_c, psf], axis=0).astype(np.float32)


@torch.no_grad()
def measure_calayer_routing(model: PIDLsLSSIM_RCAN, x_10ch: torch.Tensor, affinity_64x10: np.ndarray) -> dict:
    """Hook all 30 CALayers and compute first-RG affinity-weighted channel routing scores."""
    gates: List[np.ndarray] = []
    handles = []

    def _hook(mod, inp, out):
        g = mod.fc(mod.avg_pool(inp[0]))  # [B, 64, 1, 1]
        gates.append(g[0, :, 0, 0].detach().float().cpu().numpy())

    for m in model.modules():
        if isinstance(m, CALayer):
            handles.append(m.register_forward_hook(_hook))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(x_10ch)

    for h in handles:
        h.remove()

    # First ResidualGroup has 6 CALayers (closest to input head)
    g_rg0 = np.mean(gates[:6], axis=0)  # [64]
    g_all = np.mean(gates, axis=0)      # [64]
    r_rg0 = g_rg0 @ affinity_64x10      # [10]
    r_rg0 = r_rg0 / (r_rg0.sum() + 1e-12)
    return {
        "rg0_routing_share": {CH_NAMES[i]: float(r_rg0[i]) for i in range(10)},
        "ratio_w005_to_w050": float(r_rg0[3] / (r_rg0[5] + 1e-12)),
        "mean_gate_rg0": float(g_rg0.mean()),
        "mean_gate_all30": float(g_all.mean()),
    }


def compute_integrated_gradients(model: PIDLsLSSIM_RCAN, x_10ch: torch.Tensor, steps: int = 16) -> Dict[str, float]:
    """20-step path-integrated gradient attribution from only_dc baseline (ch 3..8 = 0) to full 9ch."""
    base = x_10ch.clone()
    base[:, 3:9] = 0.0
    diff = x_10ch - base
    grad_acc = torch.zeros_like(x_10ch)

    for s in range(1, steps + 1):
        alpha = float(s) / float(steps)
        x_s = (base + alpha * diff).detach().requires_grad_(True)
        out = model(x_s)
        loss = out.mean()
        g = torch.autograd.grad(loss, x_s)[0]
        grad_acc += g.detach()

    ig = (diff * (grad_acc / float(steps))).abs().mean(dim=(0, 2, 3)).cpu().numpy()  # [10]
    # Group shares over active non-PSF channels (3..8 for MW+HF, plus total)
    tot_mw_hf = float(ig[3:9].sum()) + 1e-12
    return {
        "w0.05": float(ig[3] / tot_mw_hf),
        "w0.18": float(ig[4] / tot_mw_hf),
        "w0.50": float(ig[5] / tot_mw_hf),
        "HF": float(ig[6:9].sum() / tot_mw_hf),
        "raw_abs_ig": [float(v) for v in ig[:9]],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C32 Stage 1A] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1. Head weight audit across all 3 seeds
    head_audits = {}
    models = {}
    for sd, p in CKPTS.items():
        m = load_model(p, device)
        models[sd] = m
        head_audits[str(sd)] = analyze_head_weights(m)
        ha = head_audits[str(sd)]
        print(
            f"  [head s{sd}] energy: DC={sum(ha['channel_energy_share'][f'DC{i}'] for i in range(3)):.3f}, "
            f"w0.05={ha['channel_energy_share']['w0.05']:.3f}, w0.18={ha['channel_energy_share']['w0.18']:.3f}, "
            f"w0.50={ha['channel_energy_share']['w0.50']:.3f}, HF={sum(ha['channel_energy_share'][f'HF{i}'] for i in range(3)):.3f} | "
            f"cos(w0.05,w0.50)={ha['cos_w005_w050']['mean']:+.3f} (neg<-0.3: {ha['cos_w005_w050']['frac_neg_lt_m03']*100:.1f}%)"
        )

    # 2. Collect representative inputs across BioSR-4 (all 34 fields) + val_stress (snr_low, snr_very_low)
    regimes: Dict[str, List[np.ndarray]] = {"CCPs": [], "ER": [], "Factin": [], "Microtubules": [], "snr_low": [], "snr_very_low": []}
    for p in sorted((BIOSR4_ROOT / "val" / "raw").glob("*.tif")):
        st = p.name.split("_")[0]
        regimes[st].append(extract_center_crop_10ch(tifffile.imread(str(p)), crop=256))
    for sp in ("snr_low", "snr_very_low"):
        for p in sorted((STRESS_ROOT / sp / "raw").glob("*.tif")):
            regimes[sp].append(extract_center_crop_10ch(tifffile.imread(str(p)), crop=256))

    # 3. Run CALayer routing & Integrated Gradients on s42 (and CALayer on all 3 seeds)
    m42 = models[42]
    aff42 = np.array(head_audits["42"]["filter_affinity_matrix"], dtype=np.float64)
    routing_summary = {}
    ig_summary = {}
    for reg, arrs in regimes.items():
        ratios = []
        ig_list = []
        for arr in arrs:
            t_in = torch.from_numpy(arr[None, ...]).to(device)
            rt = measure_calayer_routing(m42, t_in, aff42)
            ratios.append(rt["ratio_w005_to_w050"])
            ig = compute_integrated_gradients(m42, t_in, steps=16)
            ig_list.append(ig)
        routing_summary[reg] = {
            "n": len(arrs),
            "ratio_w005_to_w050_mean": round(float(np.mean(ratios)), 5),
            "ratio_w005_to_w050_std": round(float(np.std(ratios, ddof=1)), 5) if len(ratios) > 1 else 0.0,
            "ratios": [round(float(v), 5) for v in ratios],
        }
        ig_summary[reg] = {
            k: round(float(np.mean([d[k] for d in ig_list])), 4) for k in ("w0.05", "w0.18", "w0.50", "HF")
        }
        print(
            f"  [regime={reg:12s} n={len(arrs):2d}] CALayer R(w0.05/w0.50)={routing_summary[reg]['ratio_w005_to_w050_mean']:.4f} "
            f"+/-{routing_summary[reg]['ratio_w005_to_w050_std']:.4f} | "
            f"IG share: w0.05={ig_summary[reg]['w0.05']:.3f}, w0.18={ig_summary[reg]['w0.18']:.3f}, "
            f"w0.50={ig_summary[reg]['w0.50']:.3f}, HF={ig_summary[reg]['HF']:.3f}"
        )

    # Permutation test: ER vs snr_very_low on CALayer ratio
    er_r = np.array(routing_summary["ER"]["ratios"])
    sv_r = np.array(routing_summary["snr_very_low"]["ratios"])
    obs_diff = float(er_r.mean() - sv_r.mean())
    rel_pct = 100.0 * obs_diff / (float(er_r.mean()) + 1e-12)
    comb = np.concatenate([er_r, sv_r])
    rng = np.random.default_rng(42)
    cnt = 0
    for _ in range(5000):
        perm = rng.permutation(comb)
        if abs(float(perm[: len(er_r)].mean() - perm[len(er_r) :].mean())) >= abs(obs_diff):
            cnt += 1
    p_val = (cnt + 1) / 5001.0

    # Strip large affinity matrix before saving JSON
    for sd in head_audits:
        head_audits[sd].pop("filter_affinity_matrix", None)

    payload = {
        "head_weight_audit_3seed": head_audits,
        "calayer_routing_s42": routing_summary,
        "integrated_gradients_s42": ig_summary,
        "perm_test_ER_vs_snr_very_low": {
            "obs_diff": round(obs_diff, 5),
            "rel_shift_pct": round(rel_pct, 2),
            "p_value": round(p_val, 5),
        },
    }
    (OUT_DIR / "c32_routing_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Generate 3-panel diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=200)

    # Panel A: head weight energy share (3-seed mean)
    e_means = [np.mean([head_audits[str(sd)]["channel_energy_share"][c] for sd in (42, 123, 2026)]) for c in CH_NAMES]
    cols_a = ["#4C72B0"] * 3 + ["#E67E22", "#F1C40F", "#2CA02C"] + ["#95A5A6"] * 3 + ["#BDC3C7"]
    axes[0].bar(range(10), e_means, color=cols_a)
    axes[0].set_xticks(range(10))
    axes[0].set_xticklabels(CH_NAMES, rotation=45, fontsize=8)
    axes[0].set_ylabel("L2 Weight Energy Share")
    axes[0].set_title("A. Static head[64,10,3,3] Weight Share\n(3-Seed Mean, Frozen)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: CALayer R(w0.05/w0.50) across regimes
    reg_order = ["CCPs", "ER", "Factin", "Microtubules", "snr_low", "snr_very_low"]
    r_means = [routing_summary[r]["ratio_w005_to_w050_mean"] for r in reg_order]
    r_stds = [routing_summary[r]["ratio_w005_to_w050_std"] for r in reg_order]
    axes[1].bar(range(len(reg_order)), r_means, yerr=r_stds, capsize=4, color="#5B84B1", alpha=0.9)
    axes[1].set_xticks(range(len(reg_order)))
    axes[1].set_xticklabels(["CCP", "ER", "FA", "MT", "snr_low", "snr_vlow"], fontsize=8.5)
    axes[1].set_ylabel("CALayer Effective Ratio R(w0.05 / w0.50)")
    axes[1].set_title(f"B. First-RG CALayer Routing Ratio\n(ER vs snr_vlow: {rel_pct:+.2f}%, p={p_val:.4f})")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Integrated Gradients attribution share across regimes
    x = np.arange(len(reg_order))
    bottom = np.zeros(len(reg_order))
    for k, col in [("w0.05", "#E67E22"), ("w0.18", "#F1C40F"), ("w0.50", "#2CA02C"), ("HF", "#95A5A6")]:
        vals = np.array([ig_summary[r][k] for r in reg_order])
        axes[2].bar(x, vals, bottom=bottom, label=k, color=col, alpha=0.9)
        bottom += vals
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["CCP", "ER", "FA", "MT", "snr_low", "snr_vlow"], fontsize=8.5)
    axes[2].set_ylabel("Integrated Gradients Share (over MW+HF)")
    axes[2].set_title("C. Input-Channel IG Attribution\n(Baseline = DC-only, 16 Steps)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "c32_routing_diagnostics.png", dpi=200)
    plt.close(fig)
    print(f"DONE Stage 1A. Saved JSON & figure under {OUT_DIR}")


if __name__ == "__main__":
    main()
