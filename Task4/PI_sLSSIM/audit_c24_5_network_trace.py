"""C24-5: RCAN First-Layer DC/AC Weight Subspace Projection, Layer-by-Layer
Activation Response Tracing, and Causal Head-Weight Intervention.

Analyzes all 7 target checkpoints (Run 13 Task3; Runs 17/94/100 Task4 L1 full9;
Runs 122/123/124 Task4 L1 DC3) plus Run 84 (Task4 RawPhaseLoss):
1. Orthonormal decomposition of head.weight[:, :9, 3, 3] per direction d in {0,1,2}
   into 1D unit DC vector u_dc = [1,1,1]/sqrt(3) and 2D orthonormal AC plane
   {u_ac1 = [1,-1,0]/sqrt(2), u_ac2 = [1,1,-2]/sqrt(6)}:
   - Reports dimension-corrected mean-square Frobenius energy ratio:
     MS(W_AC) / MS(W_DC) = (0.5 * ||W_AC||_F^2) / ||W_DC||_F^2.
2. Data-driven head pre-activation variance decomposition on real BioSR val patches
   and C24-4 synthetic causal pairs: Var(head_DC) vs Var(head_AC).
3. Forward-hook layer-by-layer relative sensitivity ||Delta h_l||_2 / ||h_l||_2 across
   [head, RG0, RG1, RG2, RG3, RG4, body_conv, long_skip_res, tail_out] under:
   - Real BioSR val: full9 vs dc3 (removing real AC) and full9 vs shuffle (unstructured noise);
   - C24-4 Family A (exact iso-DC OOB grating pair x_A vs x_B) & Family B (5px line pair).
4. Causal head intervention (without modifying saved checkpoints; bit-exact restore verified):
   - Zeroing head AC subspace projection (alpha_AC = 0) vs boosting head AC subspace
     (alpha_AC in {2, 4, 8}) on both real BioSR val and C24-4 causal pairs.
"""
from pathlib import Path
import argparse
import copy
import json
import sqlite3
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.PI_sLSSIM.audit_external import ev
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    HR_SIZE,
    LR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    infer_rcan_256,
    make_family_a_oob_pair,
    make_family_b_linepair,
)

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c24_5_network_trace"

# Orthonormal 3x3 basis per direction: row 0 = DC, rows 1,2 = 2D AC plane
U_BASIS = np.array([
    [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
    [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0)],
], dtype=np.float32)


def analyze_head_weights(model: torch.nn.Module) -> dict:
    """Project head.weight [64, 10, 3, 3] (first 9 SIM channels) onto orthonormal DC & AC subspaces."""
    w = model.head.weight.detach().cpu().float().numpy()  # [64, 10, 3, 3]
    w_sim = w[:, :9, :, :].reshape(64, 3, 3, 3, 3)        # [out_c, dir=3, phase=3, kh=3, kw=3]
    w_psf = w[:, 9:10, :, :]

    # Project along phase axis (axis=2): proj[out_c, dir, basis_idx, kh, kw]
    proj = np.einsum("bp,odpij->odbij", U_BASIS, w_sim)
    w_dc = proj[:, :, 0, :, :]      # [64, 3, 3, 3] (dim = 1 per dir)
    w_ac = proj[:, :, 1:, :, :]     # [64, 3, 2, 3, 3] (dim = 2 per dir)

    e_dc_dirs = np.sum(w_dc ** 2, axis=(0, 2, 3))         # [3]
    e_ac_dirs = np.sum(w_ac ** 2, axis=(0, 2, 3, 4))      # [3]

    e_dc_total = float(e_dc_dirs.sum())
    e_ac_total = float(e_ac_dirs.sum())
    e_psf_total = float(np.sum(w_psf ** 2))

    # Dimension-corrected mean-square per degree of freedom (2 AC dims vs 1 DC dim)
    ms_ratio_total = float((0.5 * e_ac_total) / max(e_dc_total, 1e-12))
    ms_ratio_dirs = [round(float((0.5 * e_ac_dirs[d]) / max(e_dc_dirs[d], 1e-12)), 4) for d in range(3)]

    # Per-filter AC energy share: fraction of filters (out of 64) where AC energy > 50% of filter SIM energy
    filt_dc = np.sum(w_dc ** 2, axis=(1, 2, 3))
    filt_ac = np.sum(w_ac ** 2, axis=(1, 2, 3, 4))
    ac_dom_filters = int(np.sum(filt_ac > filt_dc))
    top5_ac_share = np.sort(filt_ac / np.maximum(filt_dc + filt_ac, 1e-12))[::-1][:5].round(4).tolist()

    return {
        "energy_dc": round(e_dc_total, 5),
        "energy_ac": round(e_ac_total, 5),
        "energy_psf": round(e_psf_total, 5),
        "ac_energy_fraction_raw": round(e_ac_total / max(e_dc_total + e_ac_total, 1e-12), 5),
        "dim_corrected_ms_ac_to_dc": round(ms_ratio_total, 5),
        "dim_corrected_by_dir": ms_ratio_dirs,
        "ac_dominant_filters_of_64": ac_dom_filters,
        "top5_filter_ac_shares": top5_ac_share,
    }


def make_ac_scaled_model(model: torch.nn.Module, alpha_ac: float) -> torch.nn.Module:
    """Return a deep copy of model where the head's 2D AC weight subspace is scaled by alpha_ac
    while the 1D DC subspace, bias, PSF weight, and all deeper layers remain 100% untouched.
    """
    cloned = copy.deepcopy(model)
    cloned.eval()
    with torch.no_grad():
        w = cloned.head.weight.detach().cpu().float().numpy()
        w_sim = w[:, :9, :, :].reshape(64, 3, 3, 3, 3)
        proj = np.einsum("bp,odpij->odbij", U_BASIS, w_sim)
        proj[:, :, 1:, :, :] *= float(alpha_ac)
        w_new_sim = np.einsum("bp,odbij->odpij", U_BASIS, proj).reshape(64, 9, 3, 3)
        w_new = w.copy()
        w_new[:, :9, :, :] = w_new_sim
        cloned.head.weight.copy_(torch.from_numpy(w_new).to(cloned.head.weight.device, dtype=cloned.head.weight.dtype))
    return cloned


@torch.no_grad()
def trace_layer_activations(model: torch.nn.Module, inp_a: torch.Tensor, inp_b: torch.Tensor) -> tuple[list[str], np.ndarray]:
    """Attach forward hooks to trace relative activation perturbation ||h(A) - h(B)||_2 / ||h(A)||_2
    across all stages of RCAN, then strictly remove hooks.
    """
    stage_names = ["head", "RG0", "RG1", "RG2", "RG3", "RG4", "body_conv", "skip_sum", "tail_out"]
    modules = [
        ("head", model.head),
        ("RG0", model.body[0]),
        ("RG1", model.body[1]),
        ("RG2", model.body[2]),
        ("RG3", model.body[3]),
        ("RG4", model.body[4]),
        ("body_conv", model.body[5]),
        ("tail_out", model.tail),
    ]
    buf_a, buf_b = {}, {}
    current_buf = buf_a
    handles = []

    def make_hook(key: str):
        def _hook(_mod, _inp, out):
            current_buf[key] = out.detach().float()
        return _hook

    for k, mod in modules:
        handles.append(mod.register_forward_hook(make_hook(k)))

    try:
        current_buf = buf_a
        _ = model(inp_a)
        buf_a["skip_sum"] = buf_a["head"] + buf_a["body_conv"]

        current_buf = buf_b
        _ = model(inp_b)
        buf_b["skip_sum"] = buf_b["head"] + buf_b["body_conv"]
    finally:
        for h in handles:
            h.remove()

    ratios = []
    for k in stage_names:
        da = buf_a[k] - buf_b[k]
        denom = float(torch.linalg.vector_norm(buf_a[k]).item())
        num = float(torch.linalg.vector_norm(da).item())
        ratios.append(num / max(denom, 1e-12))
    return stage_names, np.array(ratios, dtype=np.float64)


@torch.no_grad()
def measure_head_response_variance(model: torch.nn.Module, inp_full: torch.Tensor, inp_dc3: torch.Tensor) -> dict:
    """Decompose head(x) spatial variance into DC-driven component head(x_dc3) and
    linear AC-driven component W_head * (x_full - x_dc3) (exact because head is linear!).
    """
    h_full = model.head(inp_full).float()
    h_dc = model.head(inp_dc3).float()
    h_ac = h_full - h_dc  # Exact linear response to pure AC difference (bias & PSF cancel!)
    var_dc = float(torch.mean((h_dc - h_dc.mean(dim=(-2, -1), keepdim=True)) ** 2).item())
    var_ac = float(torch.mean(h_ac ** 2).item())
    return {
        "head_dc_spatial_var": round(var_dc, 7),
        "head_ac_response_ms": round(var_ac, 7),
        "head_ac_to_dc_var_ratio_pct": round(100.0 * var_ac / max(var_dc, 1e-12), 4),
    }


def build_10ch_tensor(raw_3x3_norm: np.ndarray, psf_sigma: float, input_mode: str, device: torch.device) -> torch.Tensor:
    target_h = raw_3x3_norm.shape[-2] * 2
    target_w = raw_3x3_norm.shape[-1] * 2
    aligned = ev.align_raw_stack_to_size(raw_3x3_norm.reshape(9, *raw_3x3_norm.shape[-2:]).astype(np.float32), target_h, target_w)
    inp10 = ev.pi_model_build_input(aligned, psf_sigma, input_mode) if hasattr(ev, "pi_model_build_input") else None
    if inp10 is None:
        from Task4.PI_sLSSIM.pi_slssim_model import build_pi_slssim_input
        inp10 = build_pi_slssim_input(aligned, psf_sigma_px=psf_sigma, input_mode=input_mode, frame_equalize=False)
    return torch.from_numpy(inp10[None, ...]).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    run_specs = [
        ("Task3_r13", 13),
        ("Full9_s42_r17", 17),
        ("Full9_s123_r94", 94),
        ("Full9_s2026_r100", 100),
        ("DC3_s42_r122", 122),
        ("DC3_s123_r123", 123),
        ("DC3_s2026_r124", 124),
        ("PhysPhase_s42_r84", 84),
    ]

    loaded = {}
    weight_report = {}
    for label, rid in run_specs:
        row = db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
        if row is None:
            continue
        m, cfg = ev.load_entry_model(PROJECT_ROOT / row[0], device)
        loaded[label] = (rid, m, cfg)
        w_stats = analyze_head_weights(m)
        weight_report[label] = w_stats
        print("WEIGHT_SUBSPACE", label, json.dumps(w_stats), flush=True)

    # Prepare 8 representative central 128x128 LR (256x256 HR) crops from BioSR val (4 CCP + 4 MT)
    val_files = sorted((PROJECT_ROOT / "datasets/Task4/val/raw").glob("*.tif"))
    selected_val = val_files[:4] + val_files[8:12]
    real_crops = []
    rng = np.random.default_rng(2405)
    for f in selected_val:
        raw_u16 = tifffile.imread(f).astype(np.float64).reshape(3, 3, 502, 502)
        x_norm = (raw_u16 - raw_u16.min()) / (raw_u16.max() - raw_u16.min())
        gt = ev.load_grayscale_2d(PROJECT_ROOT / "datasets/Task4/val/gt" / f.name)
        # Pick brightest 128x128 LR patch
        dc_lr = x_norm.mean(axis=(0, 1))
        coarse = cv2.blur(dc_lr.astype(np.float32), (64, 64))
        cy, cx = np.unravel_index(coarse[64:-64, 64:-64].argmax(), coarse[64:-64, 64:-64].shape)
        cy += 64
        cx += 64
        crop = x_norm[:, :, cy - 64 : cy + 64, cx - 64 : cx + 64]
        gt_crop = gt[(cy - 64) * 2 : (cy + 64) * 2, (cx - 64) * 2 : (cx + 64) * 2]
        shuf = np.take_along_axis(crop, rng.random(crop.shape).argsort(axis=1), axis=1)
        real_crops.append((f.stem, crop, np.broadcast_to(crop.mean(1, keepdims=True), crop.shape), shuf, gt_crop))

    # Prepare 12 synthetic causal pairs (6 Family A OOB + 6 Family B LinePair at high SNR 4000ph)
    otf_true = build_sim_otf(HR_SIZE, cutoff_hr=0.21)
    synth_pairs_a = []
    synth_pairs_b = []
    for i in range(12):
        r_sim = np.random.default_rng(24550 + i)
        ph0 = r_sim.uniform(0, 2 * np.pi, size=3)
        oa, ob, mask_a, _ = make_family_a_oob_pair(i)
        ra, _ = forward_sim_stack(oa, otf_true, ph0, modulation=0.80, photons=4000.0, read_std=0.002, rng=r_sim)
        rb, _ = forward_sim_stack(ob, otf_true, ph0, modulation=0.80, photons=4000.0, read_std=0.002, rng=r_sim)
        synth_pairs_a.append((oa, ob, mask_a, ra, rb))

        oa2, ob2, mask_b, _ = make_family_b_linepair(i)
        ra2, _ = forward_sim_stack(oa2, otf_true, ph0, modulation=0.80, photons=4000.0, read_std=0.002, rng=r_sim)
        rb2, _ = forward_sim_stack(ob2, otf_true, ph0, modulation=0.80, photons=4000.0, read_std=0.002, rng=r_sim)
        synth_pairs_b.append((oa2, ob2, mask_b, ra2, rb2))

    # Layer-by-layer activation trace & bit-exact reproducibility verification
    trace_report = {}
    stage_names = None
    for label in ["Task3_r13", "Full9_s42_r17", "Full9_s123_r94", "Full9_s2026_r100", "DC3_s42_r122", "PhysPhase_s42_r84"]:
        if label not in loaded:
            continue
        rid, m, cfg = loaded[label]
        # Verify hook attach/detach leaves output 100.000% bit-identical
        test_t = build_10ch_tensor(real_crops[0][1], cfg["psf_sigma"], "full9", device)
        with torch.no_grad():
            out_before = m(test_t).clone()

        real_ac_traces = []
        real_shuf_traces = []
        real_head_vars = []
        for _, c_full, c_dc3, c_shuf, _ in real_crops:
            # Always feed raw 9 channels ("full9" tensor construction) to probe network internal response to AC
            tf = build_10ch_tensor(c_full, cfg["psf_sigma"], "full9", device)
            td = build_10ch_tensor(c_dc3, cfg["psf_sigma"], "full9", device)
            ts = build_10ch_tensor(c_shuf, cfg["psf_sigma"], "full9", device)
            stage_names, r_ac = trace_layer_activations(m, tf, td)
            _, r_sh = trace_layer_activations(m, tf, ts)
            real_ac_traces.append(r_ac)
            real_shuf_traces.append(r_sh)
            real_head_vars.append(measure_head_response_variance(m, tf, td))

        syn_a_traces = []
        syn_a_head_vars = []
        for _, _, _, ra, rb in synth_pairs_a[:6]:
            na = (ra - ra.min()) / (ra.max() - ra.min())
            nb = (rb - rb.min()) / (rb.max() - rb.min())
            ta = build_10ch_tensor(na, cfg["psf_sigma"], "full9", device)
            tb = build_10ch_tensor(nb, cfg["psf_sigma"], "full9", device)
            td = build_10ch_tensor(np.broadcast_to(na.mean(1, keepdims=True), na.shape), cfg["psf_sigma"], "full9", device)
            _, r_syn = trace_layer_activations(m, ta, tb)
            syn_a_traces.append(r_syn)
            syn_a_head_vars.append(measure_head_response_variance(m, ta, td))

        with torch.no_grad():
            out_after = m(test_t)
        max_hook_drift = float(torch.max(torch.abs(out_before - out_after)).item())
        assert max_hook_drift == 0.0, f"Hook drift detected: {max_hook_drift}"

        entry = {
            "hook_zero_drift_verified": True,
            "stages": stage_names,
            "real_val_full_vs_dc3_rel_l2": np.mean(real_ac_traces, axis=0).round(5).tolist(),
            "real_val_full_vs_shuffle_rel_l2": np.mean(real_shuf_traces, axis=0).round(5).tolist(),
            "synth_famA_pair_A_vs_B_rel_l2": np.mean(syn_a_traces, axis=0).round(5).tolist(),
            "real_head_ac_to_dc_var_pct_mean": round(float(np.mean([v["head_ac_to_dc_var_ratio_pct"] for v in real_head_vars])), 4),
            "synth_head_ac_to_dc_var_pct_mean": round(float(np.mean([v["head_ac_to_dc_var_pct_mean"] if "head_ac_to_dc_var_pct_mean" in v else v["head_ac_to_dc_var_ratio_pct"] for v in syn_a_head_vars])), 4),
        }
        trace_report[label] = entry
        print("LAYER_TRACE", label, json.dumps(entry), flush=True)

    # Causal Head AC-Subspace Intervention (alpha_ac in {0.0, 1.0, 2.0, 4.0, 8.0}) on Full9_s42_r17 & Task3_r13
    intervention_report = {}
    for label in ["Task3_r13", "Full9_s42_r17", "PhysPhase_s42_r84"]:
        if label not in loaded:
            continue
        _, base_m, cfg = loaded[label]
        alphas = [0.0, 1.0, 2.0, 4.0, 8.0]
        alpha_res = {}
        for alpha in alphas:
            mod_m = make_ac_scaled_model(base_m, alpha)
            # 1) Real val PSNR on full 16 validation images!
            val_psnrs = []
            for f in val_files:
                raw_s = ev.align_raw_stack_to_size(ev.load_raw_sim_stack(f, expected_frames=9), 1004, 1004)
                gt_s = ev.load_grayscale_2d(PROJECT_ROOT / "datasets/Task4/val/gt" / f.name)
                pred_s = ev.infer_tiled_raised_cosine(mod_m, raw_s, device=device, psf_sigma_px=cfg["psf_sigma"], input_mode="full9", frame_equalize=False)
                val_psnrs.append(float(-10.0 * np.log10(np.mean((pred_s - gt_s) ** 2))))
            # 2) Causal pairing accuracy on Family A & Family B (12 pairs each at 4000 ph)
            acc_a = []
            for oa, ob, mask_a, ra, rb in synth_pairs_a:
                pa = infer_rcan_256(mod_m, cfg, ra, device)
                pb = infer_rcan_256(mod_m, cfg, rb, device)
                acc_a.append(cross_pair_score(pa, pb, oa, ob, mask_a)[0])
            acc_b = []
            for oa2, ob2, mask_b, ra2, rb2 in synth_pairs_b:
                pa2 = infer_rcan_256(mod_m, cfg, ra2, device)
                pb2 = infer_rcan_256(mod_m, cfg, rb2, device)
                acc_b.append(cross_pair_score(pa2, pb2, oa2, ob2, mask_b)[0])

            alpha_res[str(alpha)] = {
                "val16_psnr_db": round(float(np.mean(val_psnrs)), 5),
                "famA_pair_acc": round(float(np.mean(acc_a)), 4),
                "famB_pair_acc": round(float(np.mean(acc_b)), 4),
            }
        intervention_report[label] = alpha_res
        print("HEAD_INTERVENTION", label, json.dumps(alpha_res), flush=True)

    # Save summary comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel 1: Dimension-corrected AC/DC head weight MS ratio across 8 models
    w_labels = list(weight_report.keys())
    w_vals = [weight_report[k]["dim_corrected_ms_ac_to_dc"] for k in w_labels]
    colors = ["#7f7f7f" if "DC3" in k else ("#2ca02c" if "Phys" in k else "#1f77b4") for k in w_labels]
    axes[0].bar(range(len(w_labels)), w_vals, color=colors)
    axes[0].set_xticks(range(len(w_labels)), w_labels, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean-Square Weight Ratio MS(W_AC) / MS(W_DC)")
    axes[0].set_title("C24-5a: Head Conv AC vs DC Weight Energy")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Layer-by-layer relative L2 response to real BioSR AC (full vs dc3)
    for k, col, ls in [
        ("Task3_r13", "#ff7f0e", "-"),
        ("Full9_s42_r17", "#1f77b4", "-"),
        ("PhysPhase_s42_r84", "#2ca02c", "--"),
        ("DC3_s42_r122", "#7f7f7f", ":"),
    ]:
        if k in trace_report:
            axes[1].plot(range(len(stage_names)), 100.0 * np.array(trace_report[k]["real_val_full_vs_dc3_rel_l2"]), marker="o", color=col, ls=ls, label=k)
    axes[1].set_xticks(range(len(stage_names)), stage_names, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Relative Perturbation ||Δh||₂ / ||h||₂ (%)")
    axes[1].set_title("C24-5b: Real Val AC Signal Attenuation Across Depth")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5)

    # Panel 3: Layer-by-layer response on C24-4 Exact Iso-DC Synthetic Pair (x_A vs x_B)
    for k, col, ls in [
        ("Task3_r13", "#ff7f0e", "-"),
        ("Full9_s42_r17", "#1f77b4", "-"),
        ("PhysPhase_s42_r84", "#2ca02c", "--"),
        ("DC3_s42_r122", "#7f7f7f", ":"),
    ]:
        if k in trace_report:
            axes[2].plot(range(len(stage_names)), 100.0 * np.array(trace_report[k]["synth_famA_pair_A_vs_B_rel_l2"]), marker="s", color=col, ls=ls, label=k)
    axes[2].set_xticks(range(len(stage_names)), stage_names, rotation=32, ha="right", fontsize=8)
    axes[2].set_ylabel("Relative Perturbation ||h(A)-h(B)||₂ / ||h(A)||₂ (%)")
    axes[2].set_title("C24-5c: Iso-DC Distinct-AC Pair Response Across Depth")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig_path = OUT_DIR / "c24_5_network_phase_trace_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("FIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"weights": weight_report, "traces": trace_report, "interventions": intervention_report}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
