# Task3 - DL-sLSSIM - 1: 基于 RCAN 的散射结构光共聚焦超分辨率训练脚本 (MVP, scale=1)
# 参考论文: Peng Du & Yonghong Shao et al., Optics Express, Vol. 34, No. 11, 2026.
#
# 核心特性:
# 1. 与 Task3/DFCAN_SIM 共用 datasets/Task3/{train,val}/{raw,gt} 数据集；
#    当 raw 与 gt 空间尺寸不一致时，按视场比例裁剪并将 9 帧双三次插值对齐至 patch 尺寸，保持网络 scale=1 输出。
# 2. 网络输入 [B, 10, H, W] (9 帧结构光 + 1 通道高斯共聚焦 PSF)，骨干为 RCAN，损失函数为 L1 Loss。
# 3. 权重统一保存至 model/Task3/DL_sLSSIM/slssim_rcan_YYYYMMDD_HHMMSS.pth，实验指标写入 db/sim_experiments.db。
# 4. 输出目录严格遵守 output/README.md 规范：仅保存训练曲线与对比图，不保存散装预测图或原始图像栈。

import argparse
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import random
import sys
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
from tqdm import tqdm

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.DL_sLSSIM.slssim_model import DLsLSSIM_RCAN
from Task3.DL_sLSSIM.slssim_physics import (
    align_raw_stack_to_size,
    build_slssim_input,
    compute_confocal_equiv,
    generate_confocal_psf,
    simulate_slssim_raw_stack,
)
from Task3.sim_physics import (
    discover_sim_samples,
    load_grayscale_2d,
    load_raw_sim_stack,
)
from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=32)
def cached_load_gt(path_str: str) -> np.ndarray:
    return load_grayscale_2d(Path(path_str))


@lru_cache(maxsize=16)
def cached_load_raw(path_str: str) -> np.ndarray:
    return load_raw_sim_stack(Path(path_str), expected_frames=9)


class DLsLSSIMPatchDataset(Dataset):
    """DL-sLSSIM (scale=1) 训练 Patch 数据集，共用 datasets/Task3/。"""

    def __init__(
        self,
        samples: list[tuple[Path | None, Path]],
        patch_size: int = 128,
        samples_per_epoch: int = 512,
        psf_sigma_px: float = 2.0,
    ):
        super().__init__()
        if not samples:
            raise ValueError("SIM 训练样本列表不能为空。")
        self.samples = samples
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_sigma_px = psf_sigma_px
        # 预生成固定尺寸的系统共聚焦 PSF 通道 [1, P, P]
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=psf_sigma_px)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_path, gt_path = self.samples[idx % len(self.samples)]
        gt = cached_load_gt(str(gt_path))
        h_gt, w_gt = gt.shape
        p = min(self.patch_size, h_gt, w_gt)

        top = random.randint(0, max(0, h_gt - p))
        left = random.randint(0, max(0, w_gt - p))
        gt_patch = gt[top : top + p, left : left + p]

        if raw_path is not None and raw_path.exists():
            raw = cached_load_raw(str(raw_path))
            _, h_raw, w_raw = raw.shape
            if h_raw == h_gt and w_raw == w_gt:
                raw_patch = raw[:, top : top + p, left : left + p]
            else:
                # 将 gt 视场裁剪框按比例映射到 raw 网格，再双三次对齐到 (p, p)
                scale_y = h_raw / float(h_gt)
                scale_x = w_raw / float(w_gt)
                r_top = int(round(top * scale_y))
                r_left = int(round(left * scale_x))
                r_h = max(2, int(round(p * scale_y)))
                r_w = max(2, int(round(p * scale_x)))
                r_top = min(r_top, max(0, h_raw - r_h))
                r_left = min(r_left, max(0, w_raw - r_w))
                raw_crop = raw[:, r_top : r_top + r_h, r_left : r_left + r_w]
                raw_patch = align_raw_stack_to_size(raw_crop, p, p)
        else:
            raw_patch = simulate_slssim_raw_stack(gt_patch, psf_sigma_px=self.psf_sigma_px)

        if p != self.patch_size:
            raw_patch = align_raw_stack_to_size(raw_patch, self.patch_size, self.patch_size)
            gt_patch = align_raw_stack_to_size(gt_patch[None, ...], self.patch_size, self.patch_size)[0]

        # 几何数据增强（同步作用于 9 帧结构光与 GT；中心对称 PSF 保持不变）
        if random.random() < 0.5:
            raw_patch = raw_patch[:, :, ::-1].copy()
            gt_patch = gt_patch[:, ::-1].copy()
        if random.random() < 0.5:
            raw_patch = raw_patch[:, ::-1, :].copy()
            gt_patch = gt_patch[::-1, :].copy()
        k = random.randint(0, 3)
        if k > 0:
            raw_patch = np.rot90(raw_patch, k=k, axes=(1, 2)).copy()
            gt_patch = np.rot90(gt_patch, k=k, axes=(0, 1)).copy()

        inp = build_slssim_input(raw_patch, psf_map=self.psf_patch)
        return (
            torch.from_numpy(inp).float(),
            torch.from_numpy(gt_patch[None, ...].astype(np.float32, copy=False)),
        )


@torch.no_grad()
def predict_full_image_tiled(
    model: nn.Module,
    raw_stack_aligned: np.ndarray,
    device: torch.device,
    psf_sigma_px: float = 2.0,
    tile_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """对任意尺寸对齐后的 9 帧堆栈执行滑窗分块推理，防止大图显存溢出。"""
    model.eval()
    _, h, w = raw_stack_aligned.shape
    if h <= tile_size and w <= tile_size:
        inp = build_slssim_input(raw_stack_aligned, psf_sigma_px=psf_sigma_px)
        tensor_in = torch.from_numpy(inp[None, ...]).to(device)
        pred = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    psf_tile = generate_confocal_psf(tile_size, tile_size, sigma_px=psf_sigma_px)
    out_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    step = max(1, tile_size - overlap)

    ys = list(range(0, max(1, h - tile_size + 1), step))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y in ys:
        y2 = min(y + tile_size, h)
        for x in xs:
            x2 = min(x + tile_size, w)
            tile_raw = raw_stack_aligned[:, y:y2, x:x2]
            th, tw = y2 - y, x2 - x
            psf_cur = psf_tile if (th == tile_size and tw == tile_size) else generate_confocal_psf(th, tw, psf_sigma_px)
            inp = build_slssim_input(tile_raw, psf_map=psf_cur)
            tensor_in = torch.from_numpy(inp[None, ...]).to(device)
            pred_tile = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()
            out_sum[y:y2, x:x2] += pred_tile
            weight_sum[y:y2, x:x2] += 1.0

    pred = out_sum / np.maximum(weight_sum, 1.0)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task3 DL-sLSSIM (RCAN, scale=1) 训练脚本")
    parser.add_argument("--epochs", type=int, default=40, help="训练轮数 (默认 40)")
    parser.add_argument("--batch-size", type=int, default=8, help="批大小 (默认 8)")
    parser.add_argument("--patch-size", type=int, default=128, help="训练 Patch 尺寸 (默认 128)")
    parser.add_argument("--samples-per-epoch", type=int, default=512, help="每轮随机采样 Patch 数 (默认 512)")
    parser.add_argument("--lr", type=float, default=1e-4, help="初始学习率 (默认 1e-4)")
    parser.add_argument("--features", type=int, default=64, help="RCAN 特征通道数 (默认 64)")
    parser.add_argument("--num-groups", type=int, default=5, help="RCAN ResidualGroup 数量 (默认 5)")
    parser.add_argument("--num-rcab", type=int, default=6, help="每个 ResidualGroup 内 RCAB 数量 (默认 6)")
    parser.add_argument("--psf-sigma", type=float, default=2.0, help="系统共聚焦 PSF 高斯标准差 (像素, 默认 2.0)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 进程数 (Windows 默认 0)")
    parser.add_argument("--max-val-plots", type=int, default=6, help="验证阶段最多保存的对比图数量 (默认 6)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_dir = PROJECT_ROOT / "datasets" / "Task3" / "train"
    val_dir = PROJECT_ROOT / "datasets" / "Task3" / "val"
    model_dir = PROJECT_ROOT / "model" / "Task3" / "DL_sLSSIM"
    # 遵循 output/README.md：仅保存 loss 曲线与验证对比图
    output_dir = PROJECT_ROOT / "output" / "Task3" / "DL_sLSSIM" / SCRIPT_PATH.stem
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = discover_sim_samples(train_dir)
    val_samples = discover_sim_samples(val_dir)
    if not train_samples:
        raise FileNotFoundError(
            f"未在 {train_dir} 中找到训练数据！请先准备 datasets/Task3/train/(raw, gt) 数据集。"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(
        f"[DL-sLSSIM MVP] Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'}) | "
        f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)} | scale=1"
    )

    dataset = DLsLSSIMPatchDataset(
        samples=train_samples,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        psf_sigma_px=args.psf_sigma,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )

    model = DLsLSSIM_RCAN(
        in_channels=10,
        out_channels=1,
        features=args.features,
        num_groups=args.num_groups,
        num_rcab=args.num_rcab,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"RCAN 参数量: {total_params / 1e6:.2f} M")

    # 论文 Section 2.3 使用 L1 Loss
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"slssim_rcan_{run_timestamp}.pth"

    loss_history: list[float] = []
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)
        for inp, target in pbar:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(inp)
                loss = criterion(pred, target)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            pbar.set_postfix(l1=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        scheduler.step()
        avg_loss = running_loss / max(1, len(loader))
        loss_history.append(avg_loss)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} - L1 Loss: {avg_loss:.5f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": "DL-sLSSIM-RCAN",
                    "in_channels": 10,
                    "out_channels": 1,
                    "features": args.features,
                    "num_groups": args.num_groups,
                    "num_rcab": args.num_rcab,
                    "psf_sigma": args.psf_sigma,
                    "scale": 1,
                    "best_loss": best_loss,
                    "epochs": args.epochs,
                },
                ckpt_path,
            )

    # 绘制并保存训练 L1 Loss 曲线
    fig_loss, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(loss_history) + 1), loss_history, marker="o", linewidth=1.8, markersize=3)
    ax.set_title("DL-sLSSIM (RCAN, scale=1) Training L1 Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L1 Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig_loss.tight_layout()
    fig_loss.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close(fig_loss)

    # 记录实验至 db/sim_experiments.db
    init_sim_db()
    run_id = log_sim_run(
        model_name="DL-sLSSIM-RCAN",
        num_frames=9,
        scale=1,
        epochs=args.epochs,
        lr=args.lr,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(PROJECT_ROOT)),
    )

    # 加载最优权重并在验证集评测与生成对比图
    if val_samples and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        psnr_list: list[float] = []
        ssim_list: list[float] = []

        for idx, (raw_path, gt_path) in enumerate(val_samples):
            gt = load_grayscale_2d(gt_path)
            if raw_path is not None and raw_path.exists():
                raw = load_raw_sim_stack(raw_path, expected_frames=9)
                raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            else:
                raw_aligned = simulate_slssim_raw_stack(gt, psf_sigma_px=args.psf_sigma, seed=42 + idx)

            confocal_equiv = compute_confocal_equiv(raw_aligned)
            pred = predict_full_image_tiled(model, raw_aligned, device=device, psf_sigma_px=args.psf_sigma)

            wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
            wf_ssim = float(ssim(gt, confocal_equiv, data_range=1.0))
            m_psnr = float(psnr(gt, pred, data_range=1.0))
            m_ssim = float(ssim(gt, pred, data_range=1.0))
            m_nrmse = float(nrmse(gt, pred))

            psnr_list.append(m_psnr)
            ssim_list.append(m_ssim)

            log_sim_metric(
                run_id=run_id,
                sample_name=gt_path.name,
                model_psnr=m_psnr,
                model_ssim=m_ssim,
                widefield_psnr=wf_psnr,
                model_nrmse=m_nrmse,
            )
            print(
                f"[Val {gt_path.name}] Confocal Equiv: {wf_psnr:.2f} dB / {wf_ssim:.4f} -> "
                f"DL-sLSSIM (RCAN): {m_psnr:.2f} dB / {m_ssim:.4f} (NRMSE: {m_nrmse:.4f})"
            )

            if idx < args.max_val_plots:
                vmax_full = max(0.30, min(1.0, float(np.percentile(gt, 99.9)) * 1.15))
                fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
                panels = [
                    ("Raw SIM Frame #1", raw_aligned[0]),
                    (f"Low-NA Confocal Equiv\nPSNR: {wf_psnr:.2f} dB | SSIM: {wf_ssim:.4f}", confocal_equiv),
                    (f"DL-sLSSIM (RCAN, 1x)\nPSNR: {m_psnr:.2f} dB | SSIM: {m_ssim:.4f}", pred),
                    ("Ground Truth (High-NA)", gt),
                ]
                for p_idx, (ax_i, (title, img)) in enumerate(zip(axes, panels)):
                    ax_i.imshow(img, cmap="inferno", vmin=0.0, vmax=(1.0 if p_idx == 0 else vmax_full))
                    ax_i.set_title(title, fontsize=10)
                    ax_i.axis("off")
                fig.tight_layout()
                fig.savefig(output_dir / f"{gt_path.stem}_slssim_comparison.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

        print(
            f"验证集均值 ({len(psnr_list)} 张) -> "
            f"DL-sLSSIM PSNR: {np.mean(psnr_list):.2f} dB | SSIM: {np.mean(ssim_list):.4f}"
        )

    print(f"最优权重已保存至: {ckpt_path}")
    print(f"对比图与训练曲线已保存至: {output_dir}")


if __name__ == "__main__":
    main()
