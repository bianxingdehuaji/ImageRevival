# Task3 - DL-sLSSIM: 冻结检查点的输入与 PSF 消融评测
#
# 这是推理时干预，不是重新训练的 DL-Confocal。要得到论文式的同训练协议对照，
# 应使用 1_DL_sLSSIM_Training.py 的 --input-mode confocal_avg 另行训练。
# 本脚本只打印结果，不写数据库、不保存图像。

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

from Task3.DL_sLSSIM.slssim_infer import predict_full_image_tiled
from Task3.DL_sLSSIM.slssim_model import (
    DLsLSSIM_RCAN,
    checkpoint_input_mode,
    checkpoint_psf_source,
    find_latest_slssim_checkpoint,
)
from Task3.DL_sLSSIM.slssim_physics import (
    align_raw_stack_to_size,
    load_psf_prior,
)
from Task3.sim_physics import discover_sim_samples, load_grayscale_2d, load_raw_sim_stack


MODES = ("full9", "dc3", "confocal_avg", "psf_zero")


def resolve_task3_psf_file(path_str: str) -> Path:
    path = Path(path_str)
    path = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    allowed_root = (PROJECT_ROOT / "datasets" / "Task3").resolve()
    if not path.is_relative_to(allowed_root):
        raise ValueError(f"PSF 文件必须位于 {allowed_root} 内，实际为 {path}")
    if not path.is_file():
        raise FileNotFoundError(f"PSF 文件不存在: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task3 RCAN 的输入/PSF 推理消融")
    parser.add_argument("--ckpt", type=str, default="", help="full9 主检查点；默认自动选最新的 full9/gaussian 权重")
    parser.add_argument("--max-samples", type=int, default=0, help="最多使用的验证视野数；0 表示全部")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--per-sample", action="store_true", help="逐视野打印每种模式的指标")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = PROJECT_ROOT / "model" / "Task3" / "DL_sLSSIM"
    ckpt_path = Path(args.ckpt) if args.ckpt else find_latest_slssim_checkpoint(model_dir, "full9", "gaussian")
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(f"未找到可用的 full9 检查点: {ckpt_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    trained_mode = checkpoint_input_mode(checkpoint)
    trained_psf_source = checkpoint_psf_source(checkpoint)
    if trained_mode != "full9":
        raise ValueError(
            f"本消融脚本要求 full9 检查点，实际为 {trained_mode}。"
            "重新训练的对照应直接用 2_DL_sLSSIM_Testing.py 按检查点元数据评测。"
        )
    psf_sigma = float(checkpoint.get("psf_sigma", 2.0))
    model = DLsLSSIM_RCAN(
        in_channels=int(checkpoint.get("in_channels", 10)),
        out_channels=int(checkpoint.get("out_channels", 1)),
        features=int(checkpoint.get("features", 64)),
        reduction=int(checkpoint.get("reduction", 16)),
        num_groups=int(checkpoint.get("num_groups", 5)),
        num_rcab=int(checkpoint.get("num_rcab", 6)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    psf_file: Path | None = None
    if trained_psf_source == "file":
        psf_path = str(checkpoint.get("psf_file", ""))
        if not psf_path:
            raise ValueError("检查点标记 psf_source=file 但没有 psf_file。")
        psf_file = resolve_task3_psf_file(psf_path)

    samples = discover_sim_samples(PROJECT_ROOT / "datasets" / "Task3" / "val")
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise FileNotFoundError("Task3 验证集为空。")

    # 每个样本保留已归一化的 GT 与对齐后原始栈；冻结网络只变输入。
    cases = []
    for raw_path, gt_path in samples:
        if raw_path is None or not raw_path.exists():
            raise FileNotFoundError(f"{gt_path.name} 缺少配对 raw，不能进行对照消融。")
        gt = load_grayscale_2d(gt_path)
        raw = align_raw_stack_to_size(load_raw_sim_stack(raw_path, expected_frames=9), *gt.shape)
        psf_map = load_psf_prior(psf_file, *gt.shape) if psf_file is not None else None
        cases.append((gt_path.name, gt, raw, psf_map))

    results: dict[str, list[tuple[float, float, float]]] = {mode: [] for mode in args.modes}
    print(
        f"checkpoint={ckpt_path.name} input={trained_mode} psf={trained_psf_source} "
        f"samples={len(cases)} device={device}"
    )
    for mode in args.modes:
        for name, gt, raw, psf_map in cases:
            if mode == "psf_zero":
                input_mode_for_run, psf_source_for_run = "full9", "zeros"
            else:
                input_mode_for_run, psf_source_for_run = mode, trained_psf_source
            pred = predict_full_image_tiled(
                model,
                raw,
                device=device,
                psf_sigma_px=psf_sigma,
                tile_size=args.tile_size,
                overlap=args.overlap,
                input_mode=input_mode_for_run,
                psf_source=psf_source_for_run,
                psf_map=psf_map,
            )
            row = (
                float(psnr(gt, pred, data_range=1.0)),
                float(ssim(gt, pred, data_range=1.0)),
                float(nrmse(gt, pred)),
            )
            results[mode].append(row)
            if args.per_sample:
                print(f"{mode:12s} {name} PSNR={row[0]:.4f} SSIM={row[1]:.4f} NRMSE={row[2]:.5f}")

    base = np.asarray(results["full9"], dtype=np.float64) if "full9" in results else None
    print("\n模式均值（冻结推理；未重训）")
    print("mode         PSNR(dB)  SSIM      NRMSE     dPSNR     dSSIM")
    for mode in args.modes:
        arr = np.asarray(results[mode], dtype=np.float64)
        mean = arr.mean(axis=0)
        if base is not None:
            delta = arr - base
            d_psnr, d_ssim = float(delta[:, 0].mean()), float(delta[:, 1].mean())
        else:
            d_psnr = d_ssim = float("nan")
        print(
            f"{mode:12s} {mean[0]:9.4f} {mean[1]:9.5f} {mean[2]:9.5f} "
            f"{d_psnr:+9.4f} {d_ssim:+9.5f}"
        )
    if base is not None:
        for mode in args.modes:
            if mode == "full9":
                continue
            arr = np.asarray(results[mode], dtype=np.float64)
            d = arr[:, 0] - base[:, 0]
            print(f"{mode:12s} 逐视野 dPSNR 范围 [{d.min():+.4f}, {d.max():+.4f}] dB")


if __name__ == "__main__":
    main()
