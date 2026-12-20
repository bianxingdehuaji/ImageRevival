# Task4 - PI-sLSSIM - 5: Phase 2.5 物理引导贝叶斯多退化压力基准与知识不一致 (KIC) 预警评测脚本
# 功能:
# 1. 自动加载最新 pg_bayes_slssim_*.pth (支持多变体对比，并可自动同台对比 Task3 60-epoch 确定性基线)；
# 2. 在 5 个物理退化切片 (val, snr_low, snr_very_low, mie_scattering, zernike_aberration) + 无条纹幻觉场景 (val_confocal_kic) 上统一测算：
#    - 重建保真度: PSNR / SSIM / NRMSE / 亚像素单丝 FWHM / Hessian-SIM 微丝方差 V_perp & V_par / 保护带泄漏 Leak_GB
#    - 概率可靠性: FG-AleaU / FG-EpisU (KIC 报警倍率) / Cred.(0.20) / 校准误差 Calib-MAE / 稀疏化误差面积 AUSE (vs SQUIRREL)
# 3. 终端输出论文级 Markdown 对比表，并在 output/Task4/PI_sLSSIM/5_PG_Bayes_Stress_Eval/ 导出 *_pg_bayes_comparison.png。

import argparse
from pathlib import Path
import sys
import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.optical_metrics import (
    compute_calibration_curve_and_mae,
    compute_credibility_map,
    compute_filament_orthogonal_parallel_variance,
    compute_foreground_uncertainty,
    compute_guard_band_leakage,
    compute_sparsification_curves_and_ause,
    compute_squirrel_rse_and_r2,
    evaluate_profiles_fwhm,
    find_representative_filament_profiles,
    save_pg_bayesian_comparison,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    VALID_EVAL_SPLITS,
    align_raw_stack_to_size,
    compute_confocal_equiv,
    discover_task4_samples,
    find_latest_bayes_checkpoint,
    infer_mc_tiled_raised_cosine,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)


def load_pg_bayes_bundle(ckpt_path: Path, device: torch.device) -> tuple[PIDLsLSSIM_RCAN, list[dict], dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    psf_sigma = float(ckpt.get("psf_sigma", 2.0))
    phys_guide_uncer = bool(ckpt.get("phys_guide_uncer", True))
    model = PIDLsLSSIM_RCAN(
        in_channels=int(ckpt.get("in_channels", 10)),
        out_channels=int(ckpt.get("out_channels", 1)),
        features=int(ckpt.get("features", 64)),
        num_groups=int(ckpt.get("num_groups", 5)),
        num_rcab=int(ckpt.get("num_rcab", 6)),
        proximal_steps=int(ckpt.get("proximal_steps", 0)),
        psf_sigma_px=psf_sigma,
        enable_uncertainty_head=True,
        phys_guide_uncer=phys_guide_uncer,
        enable_bg_branch=bool(ckpt.get("enable_bg_branch", False)),
    ).to(device)
    snapshots = ckpt.get("posterior_snapshots") or [ckpt["model_state_dict"]]
    model.load_state_dict(snapshots[0], strict=False)
    model.eval()
    cfg = {
        "variant_tag": str(ckpt.get("variant_tag", ckpt_path.stem)),
        "psf_sigma": psf_sigma,
        "input_mode": str(ckpt.get("input_mode", "full9")),
        "frame_equalize": bool(ckpt.get("frame_equalize", False)),
        "num_snapshots": len(snapshots),
        "lambda_cv_sparse": float(ckpt.get("lambda_cv_sparse", 0.0)),
    }
    return model, snapshots, cfg


def find_best_task3_baseline(project_root: Path) -> Path | None:
    t3_dir = project_root / "model" / "Task3" / "DL_sLSSIM"
    if not t3_dir.exists():
        return None
    best_p, best_ep = None, -1
    for p in sorted(t3_dir.glob("slssim_rcan_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            meta = torch.load(p, map_location="cpu", weights_only=True)
            ep = int(meta.get("epochs", 0))
            if ep > best_ep:
                best_ep = ep
                best_p = p
        except Exception:
            continue
    return best_p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task4 Phase 2.5 PG-Bayes 多压力切片与 KIC 可靠性基准评测")
    parser.add_argument("--ckpt", type=str, default="", help="手动指定 pg_bayes_slssim_*.pth 路径 (默认自动加载最新权重)")
    parser.add_argument("--variant-tag", type=str, default="", help="按变体标签过滤最新权重")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"],
        choices=VALID_EVAL_SPLITS,
    )
    parser.add_argument("--include-confocal-kic", action="store_true", default=True, help="额外交付无条纹 confocal_avg 输入以检验幻觉 KIC 预警")
    parser.add_argument("--no-task3-compare", action="store_true", help="不同台评测 Task3 60-epoch 基线模型")
    parser.add_argument("--max-samples", type=int, default=16, help="每个切片评测样本数 (默认 16 全量)")
    parser.add_argument("--max-plots-per-split", type=int, default=1, help="每个切片保存的复合诊断图数量 (默认 1)")
    parser.add_argument("--enable-bg-branch", action="store_true", help="Require a trained background branch")
    parser.add_argument("--lambda-cv-sparse", type=float, help="Verify training coefficient in checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
    output_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.ckpt) if args.ckpt else find_latest_bayes_checkpoint(model_dir, variant_tag=args.variant_tag)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(f"未在 {model_dir} 找到 pg_bayes_slssim_*.pth 权重，请先运行 4_PG_Bayes_Training.py。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bayes_model, snapshots, b_cfg = load_pg_bayes_bundle(ckpt_path, device)
    if args.enable_bg_branch and bayes_model.bg_branch is None:
        raise ValueError("Checkpoint lacks a trained background branch")
    if args.lambda_cv_sparse is not None and not np.isclose(args.lambda_cv_sparse, b_cfg["lambda_cv_sparse"]):
        raise ValueError("CV sparsity coefficient differs from checkpoint")
    print(
        f"[PG-Bayes Stress & KIC Benchmark] Loaded: {ckpt_path.name} (K={b_cfg['num_snapshots']}) | Device: {device}"
    )

    t3_model = None
    t3_sigma = 2.0
    if not args.no_task3_compare:
        t3_p = find_best_task3_baseline(PROJECT_ROOT)
        if t3_p is not None:
            t3_ckpt = torch.load(t3_p, map_location=device, weights_only=True)
            t3_sigma = float(t3_ckpt.get("psf_sigma", 2.0))
            t3_model = PIDLsLSSIM_RCAN(
                in_channels=10,
                out_channels=1,
                features=int(t3_ckpt.get("features", 64)),
                num_groups=int(t3_ckpt.get("num_groups", 5)),
                num_rcab=int(t3_ckpt.get("num_rcab", 6)),
                psf_sigma_px=t3_sigma,
                enable_uncertainty_head=False,
            ).to(device)
            t3_model.load_state_dict(t3_ckpt["model_state_dict"])
            t3_model.eval()
            print(f"  [Baseline Reference] Task3 DL-sLSSIM: {t3_p.relative_to(PROJECT_ROOT)} (epochs={t3_ckpt.get('epochs')})")

    eval_plan: list[tuple[str, str, str]] = [(sp, sp, b_cfg["input_mode"]) for sp in args.splits]
    if args.include_confocal_kic:
        eval_plan.append(("val_confocal_KIC", "val", "confocal_avg"))

    md_rows = [
        "| Scenario / Split | Task3 PSNR / SSIM | PG-Bayes PSNR / SSIM | ΔPSNR (dB) | FWHM (px) ↓ | V_perp / V_par ↓ | FG-AleaU | FG-EpisU (KIC×) | Cred(0.2) ↑ | Calib-MAE ↓ | AUSE (Alea / SQ) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base_kc_episu: float | None = None

    for scenario_label, folder_split, mode_override in eval_plan:
        split_dir = resolve_task4_split_dir(PROJECT_ROOT, folder_split)
        samples = discover_task4_samples(split_dir)
        if not samples:
            continue
        if args.max_samples > 0:
            samples = samples[: args.max_samples]

        t3_psnrs, t3_ssims = [], []
        b_psnrs, b_ssims, fwhms, v_perps, v_pars = [], [], [], [], []
        dark_errors = []
        aleas, episs, creds, calibs, ause_as, ause_sqs = [], [], [], [], [], []

        for s_idx, (raw_path, gt_path) in enumerate(samples):
            gt = load_grayscale_2d(gt_path)
            raw = load_raw_sim_stack(raw_path, expected_frames=9)
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            confocal_equiv = compute_confocal_equiv(raw_aligned)
            profiles_meta = find_representative_filament_profiles(gt, num_profiles=8)

            if t3_model is not None:
                pred_t3 = infer_tiled_raised_cosine(
                    t3_model,
                    raw_aligned,
                    device=device,
                    psf_sigma_px=t3_sigma,
                    input_mode=mode_override,
                    frame_equalize=False,
                )
                t3_psnrs.append(float(psnr(gt, pred_t3, data_range=1.0)))
                t3_ssims.append(float(ssim(gt, pred_t3, data_range=1.0)))

            pred_mean, alea_std, epis_std = infer_mc_tiled_raised_cosine(
                bayes_model,
                raw_aligned,
                device=device,
                posterior_snapshots=snapshots,
                psf_sigma_px=b_cfg["psf_sigma"],
                input_mode=mode_override,
                frame_equalize=b_cfg["frame_equalize"],
            )

            wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
            m_psnr = float(psnr(gt, pred_mean, data_range=1.0))
            m_ssim = float(ssim(gt, pred_mean, data_range=1.0))
            m_fwhm = evaluate_profiles_fwhm(pred_mean, profiles_meta)
            gt_fwhm = evaluate_profiles_fwhm(gt, profiles_meta)
            _, _, sq_err_map = compute_squirrel_rse_and_r2(pred_mean, confocal_equiv, psf_sigma_px=b_cfg["psf_sigma"])

            total_std = np.sqrt(alea_std ** 2 + epis_std ** 2)
            cred_map = compute_credibility_map(pred_mean, alea_std, delta=0.20)
            c_probs, c_freqs, calib_mae = compute_calibration_curve_and_mae(pred_mean, total_std, gt)
            fg_alea = compute_foreground_uncertainty(pred_mean, alea_std)
            fg_epis = compute_foreground_uncertainty(pred_mean, epis_std)
            spars = compute_sparsification_curves_and_ause(pred_mean, gt, alea_std, epis_std, sq_err_map)
            vp, vl = compute_filament_orthogonal_parallel_variance(pred_mean, profiles_meta)

            b_psnrs.append(m_psnr)
            b_ssims.append(m_ssim)
            if m_fwhm is not None:
                fwhms.append(m_fwhm)
            v_perps.append(vp)
            v_pars.append(vl)
            dark = gt < 0.005
            if dark.any():
                dark_errors.append(float(np.abs(pred_mean[dark] - gt[dark]).mean()))
            aleas.append(fg_alea)
            episs.append(fg_epis)
            creds.append(float(cred_map.mean()))
            calibs.append(calib_mae)
            ause_as.append(float(spars["ause_aleau"]))
            ause_sqs.append(float(spars["ause_squirrel"]))

            if s_idx < args.max_plots_per_split:
                save_pg_bayesian_comparison(
                    save_path=output_dir / f"{scenario_label}_{gt_path.stem}_{b_cfg['variant_tag']}_pg_bayes_comparison.png",
                    confocal_equiv=confocal_equiv,
                    pred_mean=pred_mean,
                    alea_std=alea_std,
                    epis_std=epis_std,
                    cred_map=cred_map,
                    gt=gt,
                    profiles_meta=profiles_meta,
                    calib_probs=c_probs,
                    calib_freqs=c_freqs,
                    spars_dict=spars,
                    metrics_summary={
                        "wf_psnr": wf_psnr,
                        "model_psnr": m_psnr,
                        "model_ssim": m_ssim,
                        "model_fwhm_px": m_fwhm,
                        "gt_fwhm_px": gt_fwhm,
                        "fg_aleau": fg_alea,
                        "fg_episu": fg_epis,
                        "calib_mae": calib_mae,
                    },
                    model_title=f"PG-Bayes ({scenario_label})",
                )

        mean_bp = float(np.mean(b_psnrs))
        if dark_errors:
            print(f"{scenario_label} dark MAE (GT < 0.005): {np.mean(dark_errors):.6f}")
        mean_bs = float(np.mean(b_ssims))
        mean_epis = float(np.mean(episs))
        if base_kc_episu is None and scenario_label == "val":
            base_kc_episu = max(mean_epis, 1e-8)

        kic_ratio = (mean_epis / base_kc_episu) if (base_kc_episu is not None) else 1.0
        if t3_psnrs:
            mean_tp = float(np.mean(t3_psnrs))
            mean_ts = float(np.mean(t3_ssims))
            t3_col = f"{mean_tp:.2f} / {mean_ts:.4f}"
            delta_col = f"{mean_bp - mean_tp:+.2f}"
        else:
            t3_col = "N/A"
            delta_col = "N/A"

        fwhm_col = f"{np.mean(fwhms):.2f}" if fwhms else "N/A"
        md_rows.append(
            f"| `{scenario_label}` | {t3_col} | **{mean_bp:.2f} / {mean_bs:.4f}** | **{delta_col}** | "
            f"{fwhm_col} | {np.mean(v_perps):.2f} / {np.mean(v_pars):.2f} | {np.mean(aleas):.4f} | "
            f"{mean_epis:.5f} ({kic_ratio:.2f}×) | {np.mean(creds):.3f} | {np.mean(calibs):.3f} | "
            f"{np.mean(ause_as):.3f} / {np.mean(ause_sqs):.3f} |"
        )

    print("\n" + "=" * 118)
    print(f"Task4 Phase 2.5 PG-Bayes-sLSSIM ({b_cfg['variant_tag']}) vs Task3 Stress & KIC Reliability Benchmark:")
    print("=" * 118)
    for row in md_rows:
        print(row)
    print("=" * 118)
    print(f"诊断对比图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
