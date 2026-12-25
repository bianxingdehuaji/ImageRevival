# Task3 - DL-sLSSIM - 2: DL-sLSSIM (RCAN, scale=1) 独立推理与验证脚本
# 自动加载 model/Task3/DL_sLSSIM/ 下最新的 slssim_rcan_*.pth 权重，
# 对共用数据集 datasets/Task3/val/ 进行 scale=1 超分辨率重建。
# 输出目录严格遵守 output/README.md 规范：仅保存对比图，不保存单张散装重建图。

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

from Task3.DL_sLSSIM.slssim_model import (
    DLsLSSIM_RCAN,
    checkpoint_input_mode,
    checkpoint_psf_source,
    find_latest_slssim_checkpoint,
)
from Task3.DL_sLSSIM.slssim_infer import predict_full_image_tiled as infer_tiled
from Task3.DL_sLSSIM.slssim_physics import (
    VALID_INPUT_MODES,
    VALID_PSF_SOURCES,
    align_raw_stack_to_size,
    compute_confocal_equiv,
    load_psf_prior,
    simulate_slssim_raw_stack,
)
from Task3.sim_physics import (
    discover_sim_samples,
    load_grayscale_2d,
    load_raw_sim_stack,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task3 DL-sLSSIM (RCAN, scale=1) 独立推理脚本")
    parser.add_argument("--ckpt", type=str, default="", help="指定权重路径；默认按 --input-mode/--psf-source 自动选择最新匹配主检查点")
    parser.add_argument(
        "--input-mode",
        type=str,
        default="full9",
        choices=VALID_INPUT_MODES,
        help="自动选权重时的输入模式筛选；显式 --ckpt 时以检查点记录为准",
    )
    parser.add_argument(
        "--psf-source",
        type=str,
        default="gaussian",
        choices=VALID_PSF_SOURCES,
        help="自动选权重时的 PSF 来源筛选；显式 --ckpt 时以检查点记录为准",
    )
    parser.add_argument("--max-samples", type=int, default=8, help="最多推理并输出对比图的样本数 (默认 8)")
    return parser.parse_args()


def resolve_task3_psf_file(path_str: str) -> Path:
    path = Path(path_str)
    path = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    allowed_root = (PROJECT_ROOT / "datasets" / "Task3").resolve()
    if not path.is_relative_to(allowed_root):
        raise ValueError(f"PSF 文件必须位于 {allowed_root} 内，实际为 {path}")
    if not path.is_file():
        raise FileNotFoundError(f"PSF 文件不存在: {path}")
    return path


def main() -> None:
    args = parse_args()
    model_dir = PROJECT_ROOT / "model" / "Task3" / "DL_sLSSIM"
    val_dir = PROJECT_ROOT / "datasets" / "Task3" / "val"
    # 遵循 output/README.md：仅保存对比图
    output_dir = PROJECT_ROOT / "output" / "Task3" / "DL_sLSSIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = (
        Path(args.ckpt)
        if args.ckpt
        else find_latest_slssim_checkpoint(model_dir, args.input_mode, args.psf_source)
    )
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"未在 {model_dir} 找到 slssim_rcan_*.pth 权重文件，请先运行 1_DL_sLSSIM_Training.py。"
        )

    samples = discover_sim_samples(val_dir)
    if not samples:
        raise FileNotFoundError(f"未在 {val_dir} 中找到验证样本。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    psf_sigma = float(ckpt.get("psf_sigma", 2.0))
    input_mode = checkpoint_input_mode(ckpt)
    psf_source = checkpoint_psf_source(ckpt)
    psf_file: Path | None = None
    if psf_source == "file":
        psf_file_str = str(ckpt.get("psf_file", ""))
        if not psf_file_str:
            raise ValueError(f"检查点 {ckpt_path.name} 标记 psf_source=file 但没有 psf_file 路径。")
        psf_file = resolve_task3_psf_file(psf_file_str)

    model = DLsLSSIM_RCAN(
        in_channels=int(ckpt.get("in_channels", 10)),
        out_channels=int(ckpt.get("out_channels", 1)),
        features=int(ckpt.get("features", 64)),
        reduction=int(ckpt.get("reduction", 16)),
        num_groups=int(ckpt.get("num_groups", 5)),
        num_rcab=int(ckpt.get("num_rcab", 6)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    short_label = (
        "DL-sLSSIM (RCAN)"
        if input_mode == "full9" and psf_source == "gaussian"
        else f"Task3 RCAN ({input_mode}, PSF={psf_source})"
    )
    print(
        f"已加载权重: {ckpt_path.name} | Device: {device} | scale=1 | psf_sigma={psf_sigma} | "
        f"input={input_mode} | psf={psf_source}"
    )

    psnr_list: list[float] = []
    ssim_list: list[float] = []

    for idx, (raw_path, gt_path) in enumerate(samples[: args.max_samples]):
        gt = load_grayscale_2d(gt_path)
        if raw_path is not None and raw_path.exists():
            raw = load_raw_sim_stack(raw_path, expected_frames=9)
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
        else:
            raw_aligned = simulate_slssim_raw_stack(gt, psf_sigma_px=psf_sigma, seed=100 + idx)

        confocal_equiv = compute_confocal_equiv(raw_aligned)
        psf_map = (
            load_psf_prior(psf_file, gt.shape[0], gt.shape[1])
            if psf_file is not None
            else None
        )
        pred = infer_tiled(
            model,
            raw_aligned,
            device=device,
            psf_sigma_px=psf_sigma,
            input_mode=input_mode,
            psf_source=psf_source,
            psf_map=psf_map,
        )

        wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
        wf_ssim = float(ssim(gt, confocal_equiv, data_range=1.0))
        m_psnr = float(psnr(gt, pred, data_range=1.0))
        m_ssim = float(ssim(gt, pred, data_range=1.0))
        m_nrmse = float(nrmse(gt, pred))

        psnr_list.append(m_psnr)
        ssim_list.append(m_ssim)
        print(
            f"[{gt_path.name}] Confocal Equiv: {wf_psnr:.2f} dB / {wf_ssim:.4f} -> "
            f"{short_label}: {m_psnr:.2f} dB / {m_ssim:.4f} (NRMSE: {m_nrmse:.4f})"
        )

        vmax_full = max(0.30, min(1.0, float(np.percentile(gt, 99.9)) * 1.15))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        panels = [
            ("Raw SIM Frame #1", raw_aligned[0]),
            (f"Low-NA Confocal Equiv\nPSNR: {wf_psnr:.2f} dB | SSIM: {wf_ssim:.4f}", confocal_equiv),
            (f"{short_label}, 1x\nPSNR: {m_psnr:.2f} dB | SSIM: {m_ssim:.4f}", pred),
            ("Ground Truth (High-NA)", gt),
        ]
        for p_idx, (ax_i, (title, img)) in enumerate(zip(axes, panels)):
            ax_i.imshow(img, cmap="inferno", vmin=0.0, vmax=(1.0 if p_idx == 0 else vmax_full))
            ax_i.set_title(title, fontsize=10)
            ax_i.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"{gt_path.stem}_slssim_infer_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(
        f"推理完成 ({len(psnr_list)} 张) -> 平均 PSNR: {np.mean(psnr_list):.2f} dB | "
        f"平均 SSIM: {np.mean(ssim_list):.4f}"
    )
    print(f"所有对比图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
