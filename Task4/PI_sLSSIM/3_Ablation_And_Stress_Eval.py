# Task4 - PI-sLSSIM - 3: 多模型消融矩阵与多物理退化压力基准横向汇总评测脚本
# 功能：
# 1. 自动按 variant_tag 分组发现 model/Task4/PI_sLSSIM/ 下每个消融变体的最新权重
#    (同时默认兼容加载 model/Task3/DL_sLSSIM/ 下的纯 L1 历史基线权重作为同源对照，或由 --ckpts 指定)；
# 2. 在 datasets/Task4/{val, snr_low, snr_very_low, mie_scattering, zernike_aberration} 多切片上统一测算：
#    PSNR / SSIM / NRMSE / 单丝中位 FWHM (px) / 双峰分离度 Dip / 无真值 SQUIRREL-RSE / 辐射度线性度 R²；
# 3. 终端打印可直接粘贴入论文的 Markdown 消融汇总表，并在 output/Task4/PI_sLSSIM/3_Ablation_And_Stress_Eval/
#    保存多模型并排 ROI + 1D 截线剖面 + 2D 径向功率谱对比图 (*_ablation_comparison.png)。

import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.sim_experiment_db import get_sim_connection, log_sim_metric
from Task4.optical_metrics import (
    compute_double_peak_dip_ratio,
    compute_radial_power_spectrum,
    compute_squirrel_rse_and_r2,
    evaluate_profiles_fwhm,
    find_representative_filament_profiles,
    sample_profile_1d,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    VALID_EVAL_SPLITS,
    align_raw_stack_to_size,
    compute_confocal_equiv,
    discover_task4_samples,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)


def discover_model_entries(project_root: Path, ckpt_specs: list[str], include_task3: bool = True) -> list[tuple[str, Path]]:
    """解析待对比的 [(label, ckpt_path), ...] 列表。"""
    entries: list[tuple[str, Path]] = []
    if ckpt_specs:
        for spec in ckpt_specs:
            if "=" in spec:
                label, p_str = spec.split("=", 1)
                p = Path(p_str)
            else:
                p = Path(spec)
                label = p.stem
            if not p.exists():
                raise FileNotFoundError(f"指定的对比权重不存在: {p}")
            entries.append((label, p))
        return entries

    # 可选纳入 Task3 纯 L1 基线最新权重 (同构 RCAN 零架构偏差对照)
    if include_task3:
        t3_dir = project_root / "model" / "Task3" / "DL_sLSSIM"
        if t3_dir.exists():
            t3_ckpts = sorted(t3_dir.glob("slssim_rcan_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
            if t3_ckpts:
                entries.append(("Task3_Vanilla_L1", t3_ckpts[0]))

    # 按 variant_tag 聚合 model/Task4/PI_sLSSIM/ 下各变体最新权重
    t4_dir = project_root / "model" / "Task4" / "PI_sLSSIM"
    if t4_dir.exists():
        by_variant: dict[str, Path] = {}
        for p in sorted(t4_dir.glob("pi_slssim_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                meta = torch.load(p, map_location="cpu", weights_only=True)
                vtag = str(meta.get("variant_tag", p.stem))
            except Exception:
                vtag = p.stem
            if vtag not in by_variant:
                by_variant[vtag] = p
        for vtag, p in sorted(by_variant.items()):
            entries.append((vtag, p))

    return entries


def load_entry_model(ckpt_path: Path, device: torch.device) -> tuple[PIDLsLSSIM_RCAN, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    psf_sigma = float(ckpt.get("psf_sigma", 2.0))
    model = PIDLsLSSIM_RCAN(
        in_channels=int(ckpt.get("in_channels", 10)),
        out_channels=int(ckpt.get("out_channels", 1)),
        features=int(ckpt.get("features", 64)),
        num_groups=int(ckpt.get("num_groups", 5)),
        num_rcab=int(ckpt.get("num_rcab", 6)),
        proximal_steps=int(ckpt.get("proximal_steps", 0)),
        psf_sigma_px=psf_sigma,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    cfg = {
        "psf_sigma": psf_sigma,
        "input_mode": str(ckpt.get("input_mode", "full9")),
        # Task3 原始权重未启用帧间均衡，按其原始设定保持公平复现
        "frame_equalize": bool(ckpt.get("frame_equalize", False)),
    }
    return model, cfg


def save_multi_model_ablation_figure(
    save_path: Path,
    split_name: str,
    sample_stem: str,
    confocal_equiv: np.ndarray,
    preds_by_label: dict[str, np.ndarray],
    gt: np.ndarray,
    profiles_meta: list[dict],
    stats_by_label: dict[str, dict],
) -> None:
    """绘制多模型 ROI 并排 + 1D 归一化截线剖面 + 2D 径向功率谱汇总对比图 (*_ablation_comparison.png)。"""
    anchor = profiles_meta[0]
    h, w = gt.shape
    cy, cx = int(round(anchor["cy"])), int(round(anchor["cx"]))
    r = min(48, h // 4, w // 4)
    y0 = int(np.clip(cy - r, 0, max(0, h - 2 * r)))
    x0 = int(np.clip(cx - r, 0, max(0, w - 2 * r)))
    y1, x1 = min(h, y0 + 2 * r), min(w, x0 + 2 * r)

    panel_items = [("Confocal", confocal_equiv)] + list(preds_by_label.items()) + [("GT (High-NA)", gt)]
    n_cols = max(3, len(panel_items))
    fig = plt.figure(figsize=(3.8 * n_cols, 7.6))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.05, 0.95])

    line_xs_roi = anchor["xs"] - x0
    line_ys_roi = anchor["ys"] - y0

    gt_roi = gt[y0:y1, x0:x1]
    vmax_roi = max(0.25, min(1.0, float(np.percentile(gt_roi, 99.8)) * 1.08))

    for idx, (label, img) in enumerate(panel_items):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(img[y0:y1, x0:x1], cmap="inferno", vmin=0.0, vmax=vmax_roi)
        ax.plot(line_xs_roi, line_ys_roi, color="cyan", linestyle="--", linewidth=1.3)
        st = stats_by_label.get(label)
        if st is not None:
            f_str = f"{st['fwhm']:.2f}px" if st["fwhm"] is not None else "N/A"
            if np.isinf(st["psnr"]):
                title = f"{label}\nReference Target\nFWHM: {f_str}"
            else:
                title = f"{label}\n{st['psnr']:.2f} dB / {st['ssim']:.4f}\nFWHM: {f_str}"
        else:
            title = label
        ax.set_title(title, fontsize=9.0)
        ax.axis("off")

    half_cols = n_cols // 2
    ax_prof = fig.add_subplot(gs[1, :half_cols])
    ax_fft = fig.add_subplot(gs[1, half_cols:])

    palette = ["#ff9f1c", "#457b9d", "#2a9d8f", "#6a4c93", "#e76f51", "#264653"]
    offsets = anchor["offsets"]

    def _norm1d(v: np.ndarray) -> np.ndarray:
        lo, hi = float(v.min()), float(v.max())
        return (v - lo) / (hi - lo) if hi > lo + 1e-6 else np.zeros_like(v)

    for c_idx, (label, img) in enumerate([("Confocal", confocal_equiv)] + list(preds_by_label.items())):
        col = palette[c_idx % len(palette)]
        ls = "--" if label == "Confocal" else "-"
        p1d = _norm1d(sample_profile_1d(img, anchor["ys"], anchor["xs"]))
        ax_prof.plot(offsets, p1d, label=label, color=col, linestyle=ls, linewidth=1.8)
        freqs, sp = compute_radial_power_spectrum(img)
        ax_fft.plot(freqs, sp, label=label, color=col, linestyle=ls, linewidth=1.7)

    p_gt = _norm1d(sample_profile_1d(gt, anchor["ys"], anchor["xs"]))
    ax_prof.plot(offsets, p_gt, label="GT", color="#e63946", linestyle=":", linewidth=2.0)
    freqs, sp_gt = compute_radial_power_spectrum(gt)
    ax_fft.plot(freqs, sp_gt, label="GT", color="#e63946", linestyle=":", linewidth=2.0)

    ax_prof.axhline(0.5, color="gray", linestyle="-.", linewidth=0.8, alpha=0.6)
    ax_prof.set_title(f"[{split_name}] {sample_stem} — 1D Sub-Diffraction Profile", fontsize=9.5)
    ax_prof.set_xlabel("Normal Offset (px)")
    ax_prof.set_ylabel("Normalized Intensity")
    ax_prof.grid(True, linestyle="--", alpha=0.35)
    ax_prof.legend(fontsize=8.0)

    ax_fft.set_title(f"[{split_name}] 2D Radial Fourier Power Spectrum", fontsize=9.5)
    ax_fft.set_xlabel("Spatial Frequency (cycles/px)")
    ax_fft.set_ylabel("Log10 Normalized Power")
    ax_fft.grid(True, linestyle="--", alpha=0.35)
    ax_fft.legend(fontsize=8.0)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task4 多模型消融与多退化压力基准评测脚本")
    parser.add_argument("--ckpts", nargs="*", default=[], help="可选显式指定对比权重列表，格式 label=path")
    parser.add_argument("--no-task3-baseline", action="store_true", help="不自动加载 Task3 纯 L1 历史权重做对照")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"],
        choices=VALID_EVAL_SPLITS,
        help="待评测的 datasets/Task4 切片列表",
    )
    parser.add_argument("--max-samples", type=int, default=16, help="每个切片最多评测的样本数 (默认 16 全量)")
    parser.add_argument("--max-plots-per-split", type=int, default=2, help="每个切片最多导出的并排对比图数 (默认 2)")
    parser.add_argument("--matched-seed", type=int, help="Verify matched runs and log missing stress metrics")
    parser.add_argument("--biosr", action="store_true", help="Compare BioSR P1-P8 to matched L1, Grad and Fwd")
    parser.add_argument("--c12", action="store_true")
    parser.add_argument("--c11", action="store_true")
    parser.add_argument("--c10", action="store_true")
    parser.add_argument("--c89", action="store_true")
    parser.add_argument("--c7", action="store_true", help="Compare native phase losses with L1 and P8")
    return parser.parse_args()


def matched_entries(seed: int, biosr: bool = False, c7: bool = False, c89=False, c10=False, c11=False, c12=False):
    entries, ids, recorded = [], {}, set()
    reference = None
    with get_sim_connection() as conn:
        terms = ("l1", "grad", "fft", "hess", "sparse", "nonneg", "fwd", "all")
        if biosr:
            terms = ("l1", "grad", "fwd", *(f"p{i}" for i in range(1, 9)))
        if c7:
            terms = ("l1", "p8", "c7raw", "c7noise")
        if c89:
            from Task4.PI_sLSSIM.phase_controls import TERMS
            terms = ("l1", "c7noise", *TERMS)
        if c10:
            from Task4.PI_sLSSIM.phase_controls import C10
            terms = ("l1", "c7noise", *C10)
        if c11:
            from Task4.PI_sLSSIM.run_c11 import TERMS
            terms = TERMS
        if c12:
            from Task4.PI_sLSSIM.run_c12 import TERMS
            terms = TERMS
        for term in terms:
            tag = f"matched_{term}_s{seed}"
            row = conn.execute(
                "SELECT run_id, ckpt_path FROM sim_runs WHERE model_name=? ORDER BY run_id DESC LIMIT 1",
                (f"PI-sLSSIM-RCAN ({tag})",),
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing run {tag}")
            path = PROJECT_ROOT / row["ckpt_path"]
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            config = {k: v for k, v in ckpt["training_args"].items()
                      if not k.startswith("lambda_") and k not in ("variant_tag", "matched_loss", "no_charbonnier")}
            signature = (ckpt["initial_sha256"], ckpt["batches_sha256"], config)
            if reference is None:
                reference = signature
            if not all(signature) or signature != reference:
                raise ValueError(f"Unmatched training inputs or settings for {tag}")
            entries.append((term, path))
            ids[term] = row["run_id"]
            recorded.update(tuple(r) for r in conn.execute(
                "SELECT run_id, eval_split, sample_name FROM sim_metrics WHERE run_id=?", (ids[term],)))
    print("Matched run IDs", ids)
    return entries, ids, recorded


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.c7 and (args.biosr or args.matched_seed is None):
        raise ValueError("--c7 requires --matched-seed without --biosr")
    if args.biosr and args.matched_seed is None:
        raise ValueError("--biosr requires --matched-seed")
    if args.matched_seed is not None:
        if args.ckpts:
            raise ValueError("Choose --matched-seed or --ckpts")
        entries, ids, recorded = matched_entries(args.matched_seed, args.biosr, args.c7, args.c89, args.c10, args.c11, args.c12)
        output_dir /= f"matched_s{args.matched_seed}" + ("_c12" if args.c12 else "_c11" if args.c11 else "_c10" if args.c10 else "_c89" if args.c89 else "_biosr" if args.biosr else "_c7" if args.c7 else "")
        output_dir.mkdir(exist_ok=True)
    else:
        entries = discover_model_entries(PROJECT_ROOT, args.ckpts, include_task3=not args.no_task3_baseline)
    if not entries:
        raise FileNotFoundError("未发现任何可评测的 Task4/Task3 权重，请先运行训练脚本。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models: list[tuple[str, PIDLsLSSIM_RCAN, dict]] = []
    print(f"[Ablation & Stress Benchmark] Device: {device} | Models ({len(entries)}):")
    for label, ckpt_path in entries:
        mdl, cfg = load_entry_model(ckpt_path, device)
        loaded_models.append((label, mdl, cfg))
        print(f"  - {label:<20}: {ckpt_path.relative_to(PROJECT_ROOT)} (mode={cfg['input_mode']}, eq={cfg['frame_equalize']})")

    markdown_rows: list[str] = [
        "| Split | Method / Variant | PSNR (dB) ↑ | SSIM ↑ | NRMSE ↓ | FWHM (px) ↓ | Dip Ratio ↑ | SQUIRREL-RSE ↓ | Linearity R² ↑ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for split_name in args.splits:
        split_dir = resolve_task4_split_dir(PROJECT_ROOT, split_name)
        samples = discover_task4_samples(split_dir)
        if not samples:
            print(f"跳过空切片: {split_dir}")
            continue
        if args.max_samples > 0:
            samples = samples[: args.max_samples]

        # 收集 Confocal 基线与各模型逐样本统计
        methods_order = ["Confocal"] + [m[0] for m in loaded_models]
        agg: dict[str, dict[str, list[float]]] = {
            m_name: {k: [] for k in ("psnr", "ssim", "nrmse", "fwhm", "dip", "rse", "r2")}
            for m_name in methods_order
        }

        for s_idx, (raw_path, gt_path) in enumerate(samples):
            gt = load_grayscale_2d(gt_path)
            raw = load_raw_sim_stack(raw_path, expected_frames=9)
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            confocal_equiv = compute_confocal_equiv(raw_aligned)
            profiles_meta = find_representative_filament_profiles(gt, num_profiles=8)

            # Confocal 基线指标
            wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
            wf_ssim = float(ssim(gt, confocal_equiv, data_range=1.0))
            wf_nrmse = float(nrmse(gt, confocal_equiv))
            wf_fwhm = evaluate_profiles_fwhm(confocal_equiv, profiles_meta)
            wf_dip = compute_double_peak_dip_ratio(confocal_equiv, gt)
            agg["Confocal"]["psnr"].append(wf_psnr)
            agg["Confocal"]["ssim"].append(wf_ssim)
            agg["Confocal"]["nrmse"].append(wf_nrmse)
            if wf_fwhm is not None:
                agg["Confocal"]["fwhm"].append(wf_fwhm)
            if wf_dip is not None:
                agg["Confocal"]["dip"].append(wf_dip)
            agg["Confocal"]["rse"].append(0.0)
            agg["Confocal"]["r2"].append(1.0)

            preds_for_plot: dict[str, np.ndarray] = {}
            stats_for_plot: dict[str, dict] = {
                "Confocal": {"psnr": wf_psnr, "ssim": wf_ssim, "fwhm": wf_fwhm},
                "GT (High-NA)": {"psnr": float("inf"), "ssim": 1.0, "fwhm": evaluate_profiles_fwhm(gt, profiles_meta)},
            }

            for label, mdl, cfg in loaded_models:
                pred = infer_tiled_raised_cosine(
                    mdl,
                    raw_aligned,
                    device=device,
                    psf_sigma_px=cfg["psf_sigma"],
                    input_mode=cfg["input_mode"],
                    frame_equalize=cfg["frame_equalize"],
                )
                m_psnr = float(psnr(gt, pred, data_range=1.0))
                m_ssim = float(ssim(gt, pred, data_range=1.0))
                m_nrmse = float(nrmse(gt, pred))
                m_fwhm = evaluate_profiles_fwhm(pred, profiles_meta)
                m_dip = compute_double_peak_dip_ratio(pred, gt)
                m_rse, m_r2, _ = compute_squirrel_rse_and_r2(pred, confocal_equiv, psf_sigma_px=cfg["psf_sigma"])

                agg[label]["psnr"].append(m_psnr)
                agg[label]["ssim"].append(m_ssim)
                agg[label]["nrmse"].append(m_nrmse)
                if m_fwhm is not None:
                    agg[label]["fwhm"].append(m_fwhm)
                if m_dip is not None:
                    agg[label]["dip"].append(m_dip)
                agg[label]["rse"].append(m_rse)
                agg[label]["r2"].append(m_r2)
                if args.matched_seed is not None:
                    key = (ids[label], split_name, gt_path.name)
                    if key not in recorded:
                        log_sim_metric(
                            run_id=ids[label], sample_name=gt_path.name, eval_split=split_name,
                            model_psnr=m_psnr, model_ssim=m_ssim, model_nrmse=m_nrmse,
                            widefield_psnr=wf_psnr, model_fwhm_px=m_fwhm,
                            gt_fwhm_px=stats_for_plot["GT (High-NA)"]["fwhm"], squirrel_rse=m_rse,
                        )
                        recorded.add(key)

                preds_for_plot[label] = pred
                stats_for_plot[label] = {"psnr": m_psnr, "ssim": m_ssim, "fwhm": m_fwhm}

            if s_idx < args.max_plots_per_split:
                save_multi_model_ablation_figure(
                    save_path=output_dir / f"{split_name}_{gt_path.stem}_ablation_comparison.png",
                    split_name=split_name,
                    sample_stem=gt_path.stem,
                    confocal_equiv=confocal_equiv,
                    preds_by_label=preds_for_plot,
                    gt=gt,
                    profiles_meta=profiles_meta,
                    stats_by_label=stats_for_plot,
                )

        for m_name in methods_order:
            d = agg[m_name]
            fwhm_s = f"{np.mean(d['fwhm']):.2f}" if d["fwhm"] else "N/A"
            dip_s = f"{np.mean(d['dip']):.3f}" if d["dip"] else "N/A"
            markdown_rows.append(
                f"| `{split_name}` | `{m_name}` | {np.mean(d['psnr']):.2f} | {np.mean(d['ssim']):.4f} | "
                f"{np.mean(d['nrmse']):.4f} | {fwhm_s} | {dip_s} | "
                f"{np.mean(d['rse']):.4f} | {np.mean(d['r2']):.4f} |"
            )

    print("\n" + "=" * 96)
    print("Task4 Physics-Informed SIM Ablation & Stress-Test Summary Table:")
    print("=" * 96)
    for row in markdown_rows:
        print(row)
    print("=" * 96)
    print(f"多模型并排对比图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
