# 4.1.1 RCAN (Residual Channel Attention Networks) 超分辨率训练实战
# 对应手册 4.1 节进阶注意力机制 (Zhang et al., ECCV 2018)：
# 1. 通道注意力 (CALayer): 全局平均池化提取通道统计量 -> 两层 1x1 卷积 + Sigmoid 自适应给高频特征通道赋权
# 2. 残差通道注意力块 (RCAB): 移除 BatchNorm 层以保留绝对亮度/对比度，Conv -> ReLU -> Conv -> CALayer + Skip
# 3. 残差中残差结构 (RIR): 多个 ResidualGroup (短跳连) + 全局长跳跃连接 (Long Skip)，让低频信息直通末端
# 4. 后置上采样 + L1 Loss: 末端使用 PixelShuffle(2) 实现 2 倍超分，使用 L1 Loss 获得比 MSE 更锐利的边缘

from datetime import datetime
from functools import lru_cache
from pathlib import Path
import random
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from db.experiment_db import init_db, log_metric, log_run


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hwc_to_chw_tensor(img_rgb_float: np.ndarray) -> torch.Tensor:
    """将 [H, W, C] NumPy 数组转换为 [C, H, W] PyTorch 张量。"""
    return torch.from_numpy(img_rgb_float).permute(2, 0, 1).contiguous()


def chw_tensor_to_hwc_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    """将 [C, H, W] 张量 ([0, 1]) 转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


@lru_cache(maxsize=16)
def load_rgb_uint8(img_path_str: str) -> np.ndarray:
    """每个 worker 最多缓存 16 张 uint8 图像，兼顾读取速度与内存上限。"""
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        raise ValueError(f"无法解码训练图像: {img_path_str}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class RCANPatchDataset(Dataset):
    """2 倍后置超分数据集：裁剪 128x128 HR 图块，下采样生成 64x64 LR 输入。"""

    def __init__(
        self,
        image_paths: list[Path],
        hr_patch_size: int = 128,
        scale: int = 2,
        samples_per_epoch: int = 1024,
    ):
        super().__init__()
        if not image_paths:
            raise ValueError("image_paths 不能为空，至少需要一张训练图像。")
        if hr_patch_size % scale != 0:
            raise ValueError("hr_patch_size 必须能被 scale 整除。")
        self.image_paths = image_paths
        self.hr_patch_size = hr_patch_size
        self.scale = scale
        self.lr_patch_size = hr_patch_size // scale
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        img_path = random.choice(self.image_paths)
        hr_rgb = load_rgb_uint8(str(img_path))
        h, w, _ = hr_rgb.shape
        if h < self.hr_patch_size or w < self.hr_patch_size:
            pad_h = max(0, self.hr_patch_size - h)
            pad_w = max(0, self.hr_patch_size - w)
            hr_rgb = cv2.copyMakeBorder(hr_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            h, w, _ = hr_rgb.shape

        top = random.randint(0, h - self.hr_patch_size)
        left = random.randint(0, w - self.hr_patch_size)
        hr_patch = hr_rgb[top : top + self.hr_patch_size, left : left + self.hr_patch_size]

        if random.random() < 0.5:
            hr_patch = np.fliplr(hr_patch)
        if random.random() < 0.5:
            hr_patch = np.flipud(hr_patch)
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            hr_patch = np.rot90(hr_patch, k=k_rot)

        hr_patch = hr_patch.copy()
        lr_patch = cv2.resize(
            hr_patch,
            (self.lr_patch_size, self.lr_patch_size),
            interpolation=cv2.INTER_CUBIC,
        )

        lr_tensor = hwc_to_chw_tensor(lr_patch.astype(np.float32) / 255.0)
        hr_tensor = hwc_to_chw_tensor(hr_patch.astype(np.float32) / 255.0)
        return lr_tensor, hr_tensor


class CALayer(nn.Module):
    """Channel Attention (CA) 通道注意力层：学习每个通道的重要性权重。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.fc(self.avg_pool(x))
        return x * weight


class RCAB(nn.Module):
    """Residual Channel Attention Block：无 BN 残差块 + 通道注意力。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            CALayer(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualGroup(nn.Module):
    """Residual Group (RG)：由多个 RCAB 串联 + 短跳跃连接组成。"""

    def __init__(self, channels: int = 64, num_rcab: int = 6, reduction: int = 16):
        super().__init__()
        blocks: list[nn.Module] = [RCAB(channels, reduction) for _ in range(num_rcab)]
        blocks.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class RCAN(nn.Module):
    """轻量版 RCAN 超分网络 (RIR 残差中残差架构 + PixelShuffle 上采样)。"""

    def __init__(
        self,
        in_channels: int = 3,
        features: int = 64,
        num_groups: int = 4,
        num_rcab: int = 6,
        reduction: int = 16,
        scale: int = 2,
    ):
        super().__init__()
        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)

        groups: list[nn.Module] = [
            ResidualGroup(features, num_rcab=num_rcab, reduction=reduction)
            for _ in range(num_groups)
        ]
        groups.append(nn.Conv2d(features, features, kernel_size=3, padding=1))
        self.rir_body = nn.Sequential(*groups)

        # PixelShuffle 上采样模块 (支持 2x 或 4x)
        upsample_layers: list[nn.Module] = []
        if scale in (2, 3):
            upsample_layers.append(nn.Conv2d(features, features * (scale ** 2), kernel_size=3, padding=1))
            upsample_layers.append(nn.PixelShuffle(scale))
        elif scale == 4:
            for _ in range(2):
                upsample_layers.append(nn.Conv2d(features, features * 4, kernel_size=3, padding=1))
                upsample_layers.append(nn.PixelShuffle(2))
        else:
            raise ValueError(f"不支持的上采样倍数: {scale}")

        self.upsample = nn.Sequential(*upsample_layers)
        self.tail = nn.Conv2d(features, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.head(x)
        # Long Skip Connection: 让低频特征直接绕过深层注意力组
        deep = shallow + self.rir_body(shallow)
        up = self.upsample(deep)
        return self.tail(up)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(f"使用计算设备: {device}")

    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent.parent
    train_dir = project_root / "datasets" / "train"
    val_dir = project_root / "datasets" / "val"
    output_dir = project_root / "output" / "Task2" / script_path.stem
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    train_files = sorted(
        p for p in train_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported_exts
    )
    val_files = sorted(
        p for p in val_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported_exts
    )
    if not train_files:
        raise FileNotFoundError(
            f"在训练集目录 {train_dir} 中未找到任何图片（支持格式: {', '.join(sorted(supported_exts))}）。"
        )
    if not val_files:
        raise FileNotFoundError(
            f"在验证集目录 {val_dir} 中未找到任何图片（支持格式: {', '.join(sorted(supported_exts))}）。"
        )

    scale = 2
    print(f"训练集: {len(train_files)} 张 | 验证集: {len(val_files)} 张 ({scale}x RCAN)")

    # Step 1: 构建数据集与 DataLoader
    dataset = RCANPatchDataset(
        train_files,
        hr_patch_size=128,
        scale=scale,
        samples_per_epoch=max(512, min(4096, 64 * len(train_files))),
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

    # Step 2 & Step 3: 搭建 RCAN 模型，使用 L1 Loss (比 MSE 更少平滑模糊) 与 Adam 优化器
    model = RCAN(in_channels=3, features=64, num_groups=4, num_rcab=6, reduction=16, scale=scale).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Step 4: 核心训练循环
    num_epochs = 80
    loss_history = []
    best_loss = float("inf")
    model_dir = project_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"rcan_best_{run_tag}.pth"

    pbar = tqdm(range(num_epochs), desc="Training RCAN", unit="epoch")
    for _ in pbar:
        model.train()
        running_loss = 0.0
        for lr_batch, hr_batch in dataloader:
            lr_batch = lr_batch.to(device, non_blocking=True)
            hr_batch = hr_batch.to(device, non_blocking=True)

            preds = model(lr_batch)
            loss = criterion(preds, hr_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        loss_history.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), ckpt_path)

        pbar.set_postfix(l1_loss=f"{avg_loss:.6f}", best=f"{best_loss:.6f}")

    # Step 5: 验证与评估 (2 倍超分整图推理 + PSNR/SSIM + 可视化保存 + 写入数据库)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    init_db()
    run_id = log_run(
        model_name="RCAN",
        task_type=f"SR_{scale}x",
        epochs=num_epochs,
        lr=1e-4,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(project_root)),
    )

    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, num_epochs + 1), loss_history, linewidth=1.8)
    ax_loss.set_title("RCAN Training Loss (L1)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("L1 Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    fig_loss.tight_layout()
    fig_loss.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close(fig_loss)

    with torch.no_grad():
        for img_path in val_files:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                print(f"跳过无法解码的验证图像: {img_path.name}")
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            h_crop = (h // scale) * scale
            w_crop = (w // scale) * scale
            hr_uint8 = rgb[:h_crop, :w_crop]
            h, w, _ = hr_uint8.shape

            lr_small = cv2.resize(hr_uint8, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
            bicubic_sr = cv2.resize(lr_small, (w, h), interpolation=cv2.INTER_CUBIC)

            lr_tensor = hwc_to_chw_tensor(lr_small.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            sr_tensor = model(lr_tensor)
            rcan_uint8 = chw_tensor_to_hwc_uint8(sr_tensor.squeeze(0))

            bic_psnr = psnr(hr_uint8, bicubic_sr, data_range=255)
            bic_ssim = ssim(hr_uint8, bicubic_sr, data_range=255, channel_axis=2)
            rcan_psnr = psnr(hr_uint8, rcan_uint8, data_range=255)
            rcan_ssim = ssim(hr_uint8, rcan_uint8, data_range=255, channel_axis=2)

            log_metric(
                run_id,
                img_path.name,
                model_psnr=float(rcan_psnr),
                model_ssim=float(rcan_ssim),
                baseline_psnr=float(bic_psnr),
                baseline_ssim=float(bic_ssim),
            )

            print(
                f"[{img_path.name}] {scale}x 超分完成 {tuple(sr_tensor.shape)} | "
                f"Bicubic: {bic_psnr:.2f} dB / {bic_ssim:.4f} -> "
                f"RCAN: {rcan_psnr:.2f} dB / {rcan_ssim:.4f}"
            )

            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_bicubic{scale}x.png"),
                cv2.cvtColor(bicubic_sr, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_rcan{scale}x.png"),
                cv2.cvtColor(rcan_uint8, cv2.COLOR_RGB2BGR),
            )

            fig_cmp, axes = plt.subplots(1, 3, figsize=(15, 5))
            panels = [
                ("Original (HR)", hr_uint8),
                (f"Bicubic {scale}x\nPSNR: {bic_psnr:.2f} dB | SSIM: {bic_ssim:.4f}", bicubic_sr),
                (f"RCAN {scale}x\nPSNR: {rcan_psnr:.2f} dB | SSIM: {rcan_ssim:.4f}", rcan_uint8),
            ]
            for ax, (title, img) in zip(axes, panels):
                ax.imshow(img)
                ax.set_title(title)
                ax.axis("off")

            fig_cmp.tight_layout()
            fig_cmp.savefig(output_dir / f"{img_path.stem}_comparison.png", dpi=150, bbox_inches="tight")
            plt.close(fig_cmp)

    print(f"权重与结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
