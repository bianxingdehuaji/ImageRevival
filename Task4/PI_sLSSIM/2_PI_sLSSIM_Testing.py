# Task4 - PI-sLSSIM - 2: 独立推理、多物理退化压力集评测与六维光学诊断脚本
# 自动加载 model/Task4/PI_sLSSIM/ 下按修改时间排序的最新 pi_slssim_*.pth 权重 (支持 --ckpt 与 --variant-tag 覆盖)，
# 在 datasets/Task4/{val, val_stress/snr_low, val_stress/snr_very_low, val_stress/mie_scattering, val_stress/zernike_aberration} 上
# 执行二维余弦平滑滑窗推理，输出含 ROI 放大 + 1D 亚像素 FWHM 截线 + 2D 径向功率谱 + 无真值 RSE/R² 的复合对比图。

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
    compute_double_peak_dip_ratio,
    compute_squirrel_rse_and_r2,
    evaluate_profiles_fwhm,
    find_representative_filament_profiles,
    save_physics_informed_comparison,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    VALID_EVAL_SPLITS,
    VALID_INPUT_MODES,
    align_raw_stack_to_size,
    compute_confocal_equiv,
    discover_task4_samples,
    find_latest_pi_checkpoint,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task4 PI-sLSSIM 独立推理与压力测试脚本")
    parser.add_argument("--ckpt", type=str, default="", help="手动指定 .pth 权重路径 (默认自动检索 model/Task4/PI_sLSSIM/ 最新权重)")
    parser.add_argument("--variant-tag", type=str, default="", help="按变体标签过滤自动检索的最新权重 (如 pi_full, l1_only)")
    parser.add_argument("--split", type=str, default="val", choices=VALID_EVAL_SPLITS, help="评测数据切片 (val / snr_low / snr_very_low / mie_scattering / zernike_aberration)")
    parser.add_argument("--input-mode", type=str, default="", help=f"可选覆盖权重记录的输入模式 {VALID_INPUT_MODES}")
    parser.add_argument("--max-samples", type=int, default=8, help="最多推理并生成对比图的样本数 (默认 8)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
    split_dir = resolve_task4_split_dir(PROJECT_ROOT, args.split)
    output_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.ckpt) if args.ckpt else find_latest_pi_checkpoint(model_dir, variant_tag=args.variant_tag)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"未在 {model_dir} 找到匹配的 pi_slssim_*.pth 权重，请先运行 1_PI_sLSSIM_Training.py 或通过 --ckpt 指定。"
        )

    samples = discover_task4_samples(split_dir)
    if not samples:
        raise FileNotFoundError(
            f"未在 {split_dir} 找到评测样本，请先运行 `.venv\\Scripts\\python.exe Task4\\prepare_task4_dataset.py`。"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    psf_sigma = float(ckpt.get("psf_sigma", 2.0))
    variant_tag = str(ckpt.get("variant_tag", "pi_slssim"))
    input_mode = args.input_mode if args.input_mode else str(ckpt.get("input_mode", "full9"))
    frame_equalize = bool(ckpt.get("frame_equalize", False))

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

    print(
        f"[Task4 Infer] Loaded: {ckpt_path.name} | Split: {args.split} | Mode: {input_mode} | "
        f"Equalize: {frame_equalize} | Device: {device}"
    )

    psnr_list, ssim_list, nrmse_list, fwhm_list, rse_list, r2_list = [], [], [], [], [], []
    selected_samples = samples[: args.max_samples] if args.max_samples > 0 else samples

    for raw_path, gt_path in selected_samples:
        gt = load_grayscale_2d(gt_path)
        raw = load_raw_sim_stack(raw_path, expected_frames=9)
        raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
        confocal_equiv = compute_confocal_equiv(raw_aligned)

        pred = infer_tiled_raised_cosine(
            model,
            raw_aligned,
            device=device,
            psf_sigma_px=psf_sigma,
            input_mode=input_mode,
            frame_equalize=frame_equalize,
        )

        wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
        wf_ssim = float(ssim(gt, confocal_equiv, data_range=1.0))
        m_psnr = float(psnr(gt, pred, data_range=1.0))
        m_ssim = float(ssim(gt, pred, data_range=1.0))
        m_nrmse = float(nrmse(gt, pred))

        profiles_meta = find_representative_filament_profiles(gt, num_profiles=8)
        wf_fwhm = evaluate_profiles_fwhm(confocal_equiv, profiles_meta)
        m_fwhm = evaluate_profiles_fwhm(pred, profiles_meta)
        gt_fwhm = evaluate_profiles_fwhm(gt, profiles_meta)
        dip_ratio = compute_double_peak_dip_ratio(pred, gt)
        rse, r2, _ = compute_squirrel_rse_and_r2(pred, confocal_equiv, psf_sigma_px=psf_sigma)

        psnr_list.append(m_psnr)
        ssim_list.append(m_ssim)
        nrmse_list.append(m_nrmse)
        rse_list.append(rse)
        r2_list.append(r2)
        if m_fwhm is not None:
            fwhm_list.append(m_fwhm)

        fwhm_str = f"{m_fwhm:.2f}px" if m_fwhm is not None else "N/A"
        print(
            f"[{args.split} | {gt_path.name}] Confocal: {wf_psnr:.2f} dB -> "
            f"{variant_tag}: {m_psnr:.2f} dB / {m_ssim:.4f} (NRMSE {m_nrmse:.4f}) | "
            f"FWHM: {fwhm_str} | RSE: {rse:.4f} | R²: {r2:.4f}"
        )

        save_physics_informed_comparison(
            save_path=output_dir / f"{gt_path.stem}_{args.split}_{variant_tag}_comparison.png",
            raw_frame0=raw_aligned[0],
            confocal_equiv=confocal_equiv,
            pred=pred,
            gt=gt,
            profiles_meta=profiles_meta,
            metrics_summary={
                "wf_psnr": wf_psnr,
                "wf_ssim": wf_ssim,
                "model_psnr": m_psnr,
                "model_ssim": m_ssim,
                "wf_fwhm_px": wf_fwhm,
                "model_fwhm_px": m_fwhm,
                "gt_fwhm_px": gt_fwhm,
                "dip_ratio": dip_ratio,
                "squirrel_rse": rse,
                "radiometric_r2": r2,
            },
            model_title=f"PI-sLSSIM ({variant_tag} @ {args.split})",
        )

    fwhm_avg = f"{np.mean(fwhm_list):.2f} px" if fwhm_list else "N/A"
    print(
        f"推理完成 [{args.split}, {len(psnr_list)} 张] -> "
        f"PSNR: {np.mean(psnr_list):.2f} dB | SSIM: {np.mean(ssim_list):.4f} | "
        f"NRMSE: {np.mean(nrmse_list):.4f} | FWHM: {fwhm_avg} | "
        f"RSE: {np.mean(rse_list):.4f} | R²: {np.mean(r2_list):.4f}"
    )
    print(f"复合对比图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
