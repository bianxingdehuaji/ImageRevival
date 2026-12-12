# Task3 - 1: 传统物理频域解调结构光超分辨率重建 (Gustafsson Generalized Wiener-SIM Baseline)
# 功能：
# 1. 从 datasets/sim/val/ 读取 9 帧结构光原始数据（或由 gt/ 高清图通过光学正演合成 9 帧条纹图）
# 2. 执行频域相位分离、亚像素频移突破 2 倍衍射极限，以及广义维纳滤波切趾重建
# 3. 支持 --demo 参数：在未导入外部数据集前，用内置亚衍射微管仿真标本一键验证光学正演与维纳解调闭环

import argparse
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.sim_physics import (
    compute_widefield_2x,
    discover_sim_samples,
    generate_synthetic_phantom,
    load_grayscale_2d,
    load_raw_sim_stack,
    simulate_sim_raw_stack,
    wiener_sim_reconstruct,
)
from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run


def log_power_spectrum(img_2d: np.ndarray) -> np.ndarray:
    spec = np.fft.fftshift(np.fft.fft2(img_2d))
    return np.log1p(np.abs(spec)).astype(np.float32)


def evaluate_and_save(
    sample_name: str,
    raw_stack: np.ndarray,
    gt_2x: np.ndarray,
    output_dir: Path,
    run_id: int | None = None,
) -> None:
    wf_2x = compute_widefield_2x(raw_stack)
    wiener_2x = wiener_sim_reconstruct(raw_stack)

    wf_psnr = float(psnr(gt_2x, wf_2x, data_range=1.0))
    wf_ssim = float(ssim(gt_2x, wf_2x, data_range=1.0))
    sim_psnr = float(psnr(gt_2x, wiener_2x, data_range=1.0))
    sim_ssim = float(ssim(gt_2x, wiener_2x, data_range=1.0))
    sim_nrmse = float(nrmse(gt_2x, wiener_2x))

    print(
        f"[{sample_name}] Widefield 2x: {wf_psnr:.2f} dB / {wf_ssim:.4f} -> "
        f"Wiener-SIM 2x: {sim_psnr:.2f} dB / {sim_ssim:.4f} (NRMSE: {sim_nrmse:.4f})"
    )

    if run_id is not None:
        log_sim_metric(
            run_id,
            sample_name,
            model_psnr=sim_psnr,
            model_ssim=sim_ssim,
            widefield_psnr=wf_psnr,
            wiener_psnr=sim_psnr,
            model_nrmse=sim_nrmse,
        )

    # 保存空域 + 频谱 2x4 综合对比图（直观展示衍射极限频谱半径扩展 2 倍）
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    spatial_panels = [
        ("Raw SIM Frame #1 (Striped)", raw_stack[0]),
        (f"Widefield 2x\nPSNR: {wf_psnr:.2f} dB | SSIM: {wf_ssim:.4f}", wf_2x),
        (f"Wiener-SIM 2x\nPSNR: {sim_psnr:.2f} dB | SSIM: {sim_ssim:.4f}", wiener_2x),
        ("Ground Truth (2x HR)", gt_2x),
    ]
    for idx, (title, img) in enumerate(spatial_panels):
        axes[0, idx].imshow(img, cmap="inferno")
        axes[0, idx].set_title(title)
        axes[0, idx].axis("off")

        axes[1, idx].imshow(log_power_spectrum(img), cmap="magma")
        axes[1, idx].set_title("2D FFT Log-Spectrum")
        axes[1, idx].axis("off")

    fig.tight_layout()
    stem = Path(sample_name).stem
    fig.savefig(output_dir / f"{stem}_wiener_sim_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Traditional Frequency-Domain Wiener-SIM Reconstruction")
    parser.add_argument("--demo", action="store_true", help="使用内置亚衍射微管仿真标本运行算法闭环验证")
    args = parser.parse_args()

    val_dir = PROJECT_ROOT / "datasets" / "Task3" / "val"
    output_dir = PROJECT_ROOT / "output" / "Task3" / "DFCAN_SIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        print("运行内置亚衍射荧光标本仿真自检 (--demo)...")
        gt_2x = generate_synthetic_phantom(size=256, seed=42)
        raw_stack = simulate_sim_raw_stack(gt_2x, rng=np.random.default_rng(42))
        evaluate_and_save("synthetic_microtubule.tif", raw_stack, gt_2x, output_dir, run_id=None)
        print(f"自检结果已保存至: {output_dir}")
        return

    samples = discover_sim_samples(val_dir)
    if not samples:
        raise FileNotFoundError(
            f"在 {val_dir} 中未找到 SIM 测试数据。请将图像放入 datasets/Task3/val/gt/（及可选 raw/），"
            "或添加 --demo 参数运行内置物理仿真验证。"
        )

    init_sim_db()
    run_id = log_sim_run(model_name="Wiener_SIM", num_frames=9, scale=2, epochs=0, lr=0.0)

    rng = np.random.default_rng(42)
    for raw_path, gt_path in samples:
        gt_2x = load_grayscale_2d(gt_path)
        h2, w2 = gt_2x.shape
        gt_2x = gt_2x[: (h2 // 2) * 2, : (w2 // 2) * 2]
        if raw_path is not None:
            raw_stack = load_raw_sim_stack(raw_path, expected_frames=9)
        else:
            raw_stack = simulate_sim_raw_stack(gt_2x, rng=rng)
        evaluate_and_save(gt_path.name, raw_stack, gt_2x, output_dir, run_id=run_id)

    print(f"全部 Wiener-SIM 重建结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
