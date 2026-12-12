# Task3 - 2: 深度学习扫描结构光显微超分辨率训练 (DFCAN-SIM: Deep Fourier Channel Attention Network)
# 参考经典文献: Qiao et al., "Evaluation and development of deep neural networks for image super-resolution in optical microscopy", Nature Methods 2021.
# 核心设计：
# 1. 多帧结构光输入融合: 接收 [B, 9, H, W] (3方向 x 3相位) 原始条纹图像栈，自动解调莫尔超衍射高频信息
# 2. 傅里叶通道注意力 (FCALayer): 在特征通道的 2D FFT 功率谱上提取频域权重（将 Task2 RCAN 的空域通道注意力升级至光学频域）
# 3. 空域 + 频域联合损失: L1 Loss + 0.1 * FFT 幅度谱 L1 Loss，抑制低信噪比下的维纳伪影并精确重建亚衍射细丝
# 4. 独立数据集与独立数据库: 读取 datasets/sim/{train,val}，评测结果自动写入 db/sim_experiments.db

from datetime import datetime
from functools import lru_cache
from pathlib import Path
import random
import sys
import cv2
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

from Task3.sim_physics import (
    compute_widefield_2x,
    discover_sim_samples,
    load_grayscale_2d,
    load_raw_sim_stack,
    simulate_sim_raw_stack,
    wiener_sim_reconstruct,
)
from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=16)
def cached_load_gt(path_str: str) -> np.ndarray:
    return load_grayscale_2d(Path(path_str))


@lru_cache(maxsize=8)
def cached_load_raw(path_str: str) -> np.ndarray:
    return load_raw_sim_stack(Path(path_str), expected_frames=9)


class SIMPatchDataset(Dataset):
    """SIM 9 帧结构光超分数据集：支持真实配对 (raw, gt) 或由 gt 在线物理正演生成 9 帧条纹图。"""

    def __init__(
        self,
        samples: list[tuple[Path | None, Path]],
        hr_patch_size: int = 128,
        samples_per_epoch: int = 512,
    ):
        super().__init__()
        if not samples:
            raise ValueError("SIM 训练样本列表不能为空。")
        if hr_patch_size % 2 != 0:
            raise ValueError("hr_patch_size 必须为偶数（对应 2x SIM 超分）。")
        self.samples = samples
        self.hr_patch_size = hr_patch_size
        self.lr_patch_size = hr_patch_size // 2
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        raw_path, gt_path = random.choice(self.samples)
        gt_full = cached_load_gt(str(gt_path))
        h2, w2 = gt_full.shape

        if raw_path is not None:
            raw_full = cached_load_raw(str(raw_path))
            _, h_lr, w_lr = raw_full.shape
            if h_lr < self.lr_patch_size or w_lr < self.lr_patch_size:
                pad_lr_h = max(0, self.lr_patch_size - h_lr)
                pad_lr_w = max(0, self.lr_patch_size - w_lr)
                raw_full = np.pad(raw_full, ((0, 0), (0, pad_lr_h), (0, pad_lr_w)), mode="reflect")
                gt_full = cv2.copyMakeBorder(gt_full, 0, pad_lr_h * 2, 0, pad_lr_w * 2, cv2.BORDER_REFLECT_101)
                _, h_lr, w_lr = raw_full.shape

            top_lr = random.randint(0, h_lr - self.lr_patch_size)
            left_lr = random.randint(0, w_lr - self.lr_patch_size)
            raw_patch = raw_full[:, top_lr : top_lr + self.lr_patch_size, left_lr : left_lr + self.lr_patch_size].copy()
            gt_patch = gt_full[
                top_lr * 2 : (top_lr + self.lr_patch_size) * 2,
                left_lr * 2 : (left_lr + self.lr_patch_size) * 2,
            ].copy()

            if random.random() < 0.5:
                raw_patch = raw_patch[:, :, ::-1].copy()
                gt_patch = np.fliplr(gt_patch).copy()
            if random.random() < 0.5:
                raw_patch = raw_patch[:, ::-1, :].copy()
                gt_patch = np.flipud(gt_patch).copy()
        else:
            # 仅提供高清荧光图时：先裁剪增强 HR 图块，再按 SIM 光学方程在线正演合成 9 帧条纹输入
            if h2 < self.hr_patch_size or w2 < self.hr_patch_size:
                pad_h = max(0, self.hr_patch_size - h2)
                pad_w = max(0, self.hr_patch_size - w2)
                gt_full = cv2.copyMakeBorder(gt_full, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                h2, w2 = gt_full.shape

            top = random.randint(0, h2 - self.hr_patch_size)
            left = random.randint(0, w2 - self.hr_patch_size)
            gt_patch = gt_full[top : top + self.hr_patch_size, left : left + self.hr_patch_size]

            if random.random() < 0.5:
                gt_patch = np.fliplr(gt_patch)
            if random.random() < 0.5:
                gt_patch = np.flipud(gt_patch)
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                gt_patch = np.rot90(gt_patch, k=k_rot)

            gt_patch = gt_patch.copy()
            raw_patch = simulate_sim_raw_stack(gt_patch)

        # raw_patch: [9, H, W], gt_tensor: [1, 2H, 2W]
        raw_tensor = torch.from_numpy(raw_patch).float()
        gt_tensor = torch.from_numpy(gt_patch).unsqueeze(0).float()
        return raw_tensor, gt_tensor


class FCALayer(nn.Module):
    """Fourier Channel Attention (FCA) 傅里叶通道注意力：根据各通道频谱能量分布自适应分配权重。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.conv_freq = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 FP32 下执行 2D FFT 保证复数频谱精度与任意尺寸兼容，随后回到当前混合精度类型走 Tensor Core
        fft_amp = torch.abs(torch.fft.fft2(x.float())) + 1e-8
        fft_feat = torch.pow(fft_amp, 0.1).to(x.dtype)
        freq_map = self.conv_freq(fft_feat)
        weight = self.fc(self.avg_pool(freq_map))
        return x * weight


class FCAB(nn.Module):
    """Fourier Channel Attention Block：双层卷积 + GELU + 傅里叶通道注意力 + 残差跳连。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            FCALayer(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualFCAGroup(nn.Module):
    """由多个 FCAB 组成的残差组。"""

    def __init__(self, channels: int = 64, num_blocks: int = 4, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(*[FCAB(channels, reduction) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DFCANSIM(nn.Module):
    """面向 9 帧 2D-SIM 的 DFCAN 超分辨率网络 ([B, 9, H, W] -> [B, 1, 2H, 2W])。"""

    def __init__(
        self,
        num_frames: int = 9,
        features: int = 64,
        num_groups: int = 4,
        num_blocks: int = 4,
        scale: int = 2,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(num_frames, features, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.groups = nn.Sequential(
            *[ResidualFCAGroup(features, num_blocks=num_blocks) for _ in range(num_groups)]
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(features, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, raw_stack: torch.Tensor) -> torch.Tensor:
        shallow = self.head(raw_stack)
        deep = shallow + self.groups(shallow)
        return self.tail(self.upsample(deep))


class SpatialFourierLoss(nn.Module):
    """空域 L1 + 频域幅度谱 L1 复合损失函数，兼顾空间保真度与超衍射高频恢复。"""

    def __init__(self, fft_weight: float = 0.1):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.fft_weight = fft_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        spatial_loss = self.l1(pred_f, target_f)
        pred_fft = torch.abs(torch.fft.rfft2(pred_f, norm="ortho"))
        target_fft = torch.abs(torch.fft.rfft2(target_f, norm="ortho"))
        freq_loss = self.l1(pred_fft, target_fft)
        return spatial_loss + self.fft_weight * freq_loss


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"使用计算设备: {device} | 混合精度 (BF16 AMP): {use_bf16_amp}")

    train_dir = PROJECT_ROOT / "datasets" / "Task3" / "train"
    val_dir = PROJECT_ROOT / "datasets" / "Task3" / "val"
    output_dir = PROJECT_ROOT / "output" / "Task3" / "DFCAN_SIM" / SCRIPT_PATH.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = discover_sim_samples(train_dir)
    val_samples = discover_sim_samples(val_dir)
    if not train_samples:
        raise FileNotFoundError(
            f"在 SIM 训练集目录 {train_dir} 中未找到数据。请将高清荧光图放入 datasets/Task3/train/gt/（及可选配对 raw/）。"
        )
    if not val_samples:
        raise FileNotFoundError(
            f"在 SIM 测试集目录 {val_dir} 中未找到数据。请将图像放入 datasets/Task3/val/gt/（及可选配对 raw/）。"
        )

    paired_count = sum(1 for raw_p, _ in train_samples if raw_p is not None)
    print(
        f"SIM 训练集: {len(train_samples)} 组 (真实配对栈: {paired_count}, 物理正演合成: {len(train_samples) - paired_count}) | "
        f"验证集: {len(val_samples)} 组"
    )

    dataset = SIMPatchDataset(
        train_samples,
        hr_patch_size=128,
        samples_per_epoch=max(512, min(2048, 64 * len(train_samples))),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available(),
    )

    model = DFCANSIM(num_frames=9, features=64, num_groups=4, num_blocks=4, scale=2).to(device)
    criterion = SpatialFourierLoss(fft_weight=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    num_epochs = 60
    loss_history = []
    best_loss = float("inf")
    model_dir = PROJECT_ROOT / "model" / "Task3" / "DFCAN_SIM"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"sim_dfcan_best_{run_tag}.pth"

    pbar = tqdm(range(num_epochs), desc="Training DFCAN-SIM", unit="epoch")
    for _ in pbar:
        model.train()
        running_loss = 0.0
        for raw_batch, gt_batch in dataloader:
            raw_batch = raw_batch.to(device, non_blocking=True)
            gt_batch = gt_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                preds = model(raw_batch)
                loss = criterion(preds, gt_batch)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        loss_history.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), ckpt_path)

        pbar.set_postfix(loss=f"{avg_loss:.6f}", best=f"{best_loss:.6f}")

    # 验证与三方对比 (Widefield vs Wiener-SIM vs DFCAN-SIM) + 写入独立 SIM 数据库
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    init_sim_db()
    run_id = log_sim_run(
        model_name="DFCAN_SIM",
        num_frames=9,
        scale=2,
        epochs=num_epochs,
        lr=1e-4,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(PROJECT_ROOT)),
    )

    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, num_epochs + 1), loss_history, linewidth=1.8)
    ax_loss.set_title("DFCAN-SIM Training Loss (Spatial + FFT L1)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    fig_loss.tight_layout()
    fig_loss.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close(fig_loss)

    rng = np.random.default_rng(42)
    with torch.no_grad():
        for raw_path, gt_path in val_samples:
            gt_2x = load_grayscale_2d(gt_path)
            h2, w2 = gt_2x.shape
            gt_2x = gt_2x[: (h2 // 2) * 2, : (w2 // 2) * 2]

            if raw_path is not None:
                raw_stack = load_raw_sim_stack(raw_path, expected_frames=9)
            else:
                raw_stack = simulate_sim_raw_stack(gt_2x, rng=rng)

            wf_2x = compute_widefield_2x(raw_stack)
            # 真实配对显微镜栈 (如 BioSR) 的光栅波矢与仿真固定参数不同，仅在仿真模式下运行合成 Wiener-SIM 基线
            wiener_2x = wiener_sim_reconstruct(raw_stack) if raw_path is None else None

            raw_tensor = torch.from_numpy(raw_stack).unsqueeze(0).float().to(device)
            pred_2x = model(raw_tensor).squeeze(0).squeeze(0).cpu().clamp(0.0, 1.0).numpy()

            wf_psnr = float(psnr(gt_2x, wf_2x, data_range=1.0))
            wiener_psnr = float(psnr(gt_2x, wiener_2x, data_range=1.0)) if wiener_2x is not None else None
            dl_psnr = float(psnr(gt_2x, pred_2x, data_range=1.0))
            dl_ssim = float(ssim(gt_2x, pred_2x, data_range=1.0))
            dl_nrmse = float(nrmse(gt_2x, pred_2x))

            log_sim_metric(
                run_id,
                gt_path.name,
                model_psnr=dl_psnr,
                model_ssim=dl_ssim,
                widefield_psnr=wf_psnr,
                wiener_psnr=wiener_psnr,
                model_nrmse=dl_nrmse,
            )

            wiener_msg = f" | Wiener-SIM: {wiener_psnr:.2f} dB" if wiener_psnr is not None else ""
            print(
                f"[{gt_path.name}] WF: {wf_psnr:.2f} dB{wiener_msg} -> "
                f"DFCAN-SIM: {dl_psnr:.2f} dB / SSIM {dl_ssim:.4f} (NRMSE {dl_nrmse:.4f})"
            )

            # [输出策略声明] output/ 目录仅保留对比图 (*_comparison.png) 与训练 Loss 曲线，不保存单张输出图以控制磁盘占用
            panels = [(f"Widefield 2x\nPSNR: {wf_psnr:.2f} dB", wf_2x)]
            if wiener_2x is not None and wiener_psnr is not None:
                panels.append((f"Wiener-SIM 2x\nPSNR: {wiener_psnr:.2f} dB", wiener_2x))
            panels.append((f"DFCAN-SIM 2x\nPSNR: {dl_psnr:.2f} dB | SSIM: {dl_ssim:.4f}", pred_2x))
            panels.append(("Ground Truth (2x)", gt_2x))

            fig_cmp, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
            for ax, (title, img) in zip(axes, panels):
                ax.imshow(img, cmap="inferno")
                ax.set_title(title)
                ax.axis("off")

            fig_cmp.tight_layout()
            fig_cmp.savefig(output_dir / f"{gt_path.stem}_sim_comparison.png", dpi=150, bbox_inches="tight")
            plt.close(fig_cmp)

    print(f"DFCAN-SIM 权重与结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
