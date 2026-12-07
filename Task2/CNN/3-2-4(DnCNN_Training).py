# 3.2.4 经典降噪网络实战：DnCNN (Deep Convolutional Neural Network for Image Denoising)
# 对应手册 4.1 节 DnCNN 经典架构：
# 1. 核心思想（残差学习）：含噪图 y = x + v，网络学习预测纯噪声残差 R(y) ≈ v，输出 x_pred = y - R(y)
# 2. 三段式无池化架构（17层）：输入层(Conv+ReLU) -> 15层(Conv+BN+ReLU) -> 输出层(Conv)
# 3. 训练与评估：自动读取 input/ 全部图片，动态裁剪 64x64 图块并添加 sigma=25 高斯白噪声，用 PSNR/SSIM 评估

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
    """将 [H, W, C] NumPy 数组通过 permute 转换为 [C, H, W] PyTorch 张量。"""
    return torch.from_numpy(img_rgb_float).permute(2, 0, 1).contiguous()


def chw_tensor_to_hwc_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    """将 [C, H, W] 张量通过 permute 转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


@lru_cache(maxsize=16)
def load_rgb_uint8(img_path_str: str) -> np.ndarray:
    """带上限 (每个 worker 最多缓存 16 张 uint8 图) 的读图函数，避免重复磁盘解码并锁死内存上限。"""
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        raise ValueError(f"无法解码训练图像: {img_path_str}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class DenoisePatchDataset(Dataset):
    """降噪图块数据集：有界 LRU 缓存 -> 先在 uint8 上裁剪再转 float32 -> 在线叠加高斯白噪声 (sigma=25)。"""

    def __init__(
        self,
        image_paths: list[Path],
        patch_size: int = 64,
        sigma: float = 25.0,
        samples_per_epoch: int = 512,
    ):
        super().__init__()
        if not image_paths:
            raise ValueError("image_paths 不能为空，至少需要一张训练图像。")
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.sigma_norm = sigma / 255.0
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        # 1. 从 datasets/train/ 随机抽图（命中缓存免解码），先在 uint8 上裁剪 64x64 再转 float32
        img_path = random.choice(self.image_paths)
        clean_rgb = load_rgb_uint8(str(img_path))
        h, w, _ = clean_rgb.shape
        if h < self.patch_size or w < self.patch_size:
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            clean_rgb = cv2.copyMakeBorder(clean_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            h, w, _ = clean_rgb.shape

        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)
        clean_patch = clean_rgb[top : top + self.patch_size, left : left + self.patch_size]

        # 2. 随机水平翻转 / 垂直翻转 / 90 度旋转数据增强
        if random.random() < 0.5:
            clean_patch = np.fliplr(clean_patch)
        if random.random() < 0.5:
            clean_patch = np.flipud(clean_patch)
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            clean_patch = np.rot90(clean_patch, k=k_rot)

        clean_tensor = hwc_to_chw_tensor(clean_patch.copy().astype(np.float32) / 255.0)
        # 3. 在线生成均值为 0、标准差为 sigma/255 的加性高斯白噪声 (y = x + v)
        noise = torch.randn_like(clean_tensor) * self.sigma_norm
        noisy_tensor = clean_tensor + noise
        return noisy_tensor, clean_tensor


class DnCNN(nn.Module):
    """经典 17 层 DnCNN 三段式无池化残差降噪网络。"""

    def __init__(self, channels: int = 3, num_layers: int = 17, features: int = 64):
        super().__init__()
        layers: list[nn.Module] = []

        # 1. 输入层: Conv + ReLU (不加 BN)
        layers.append(nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=True))
        layers.append(nn.ReLU(inplace=True))

        # 2. 中间特征提取层: (num_layers - 2) 层 Conv + BN + ReLU
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))

        # 3. 输出层: 纯 Conv 映射回噪声残差 R(y)
        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=True))

        self.dncnn = nn.Sequential(*layers)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # 残差学习: 预测纯噪声 R(y)，再用含噪输入 y 减去预测噪声得到干净图像
        noise_pred = self.dncnn(y)
        return y - noise_pred


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(f"使用计算设备: {device}")

    # 0. 定位根目录下的 datasets/train、datasets/val 与 output/Task2/<当前脚本名>/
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

    sigma = 25.0
    sigma_norm = sigma / 255.0
    print(f"训练集: {len(train_files)} 张 | 验证集: {len(val_files)} 张 (sigma={int(sigma)})")

    # Step 1: 构建数据集与 DataLoader
    dataset = DenoisePatchDataset(
        train_files,
        patch_size=128,
        sigma=sigma,
        samples_per_epoch=max(512, min(4096, 64 * len(train_files))),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available(),
    )

    # Step 2 & Step 3: 搭建 17 层 DnCNN、MSELoss 与 Adam 优化器
    model = DnCNN(channels=3, num_layers=17, features=64).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Step 4: 核心训练循环
    num_epochs = 100
    loss_history = []
    best_loss = float("inf")
    model_dir = project_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"dncnn_best_{run_tag}.pth"

    pbar = tqdm(range(num_epochs), desc="Training DnCNN", unit="epoch")
    for epoch in pbar:
        model.train()
        running_loss = 0.0
        for noisy_batch, clean_batch in dataloader:
            noisy_batch = noisy_batch.to(device, non_blocking=True)
            clean_batch = clean_batch.to(device, non_blocking=True)

            preds = model(noisy_batch)
            loss = criterion(preds, clean_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        loss_history.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), ckpt_path)

        pbar.set_postfix(loss=f"{avg_loss:.6f}", best=f"{best_loss:.6f}")

    # Step 5: 验证与评估 (torch.no_grad 逐张整图去噪 + PSNR/SSIM + 可视化保存 + 写入数据库)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    init_db()
    run_id = log_run(
        model_name="DnCNN",
        task_type=f"Denoise_sigma{int(sigma)}",
        epochs=num_epochs,
        lr=1e-3,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(project_root)),
    )

    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, num_epochs + 1), loss_history, linewidth=1.8)
    ax_loss.set_title("DnCNN Training Loss (MSE)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    fig_loss.tight_layout()
    fig_loss.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close(fig_loss)

    with torch.no_grad():
        for img_path in val_files:
            clean_bgr = cv2.imread(str(img_path))
            if clean_bgr is None:
                print(f"跳过无法解码的验证图像: {img_path.name}")
                continue
            clean_rgb_uint8 = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
            clean_float = clean_rgb_uint8.astype(np.float32) / 255.0
            noise = np.random.normal(0.0, sigma_norm, clean_float.shape).astype(np.float32)
            noisy_float = np.clip(clean_float + noise, 0.0, 1.0)
            noisy_uint8 = (noisy_float * 255.0).round().astype(np.uint8)

            input_tensor = hwc_to_chw_tensor(noisy_float).unsqueeze(0).to(device)
            denoised_tensor = model(input_tensor)
            denoised_uint8 = chw_tensor_to_hwc_uint8(denoised_tensor.squeeze(0))

            noisy_psnr = psnr(clean_rgb_uint8, noisy_uint8, data_range=255)
            noisy_ssim = ssim(clean_rgb_uint8, noisy_uint8, data_range=255, channel_axis=2)
            dncnn_psnr = psnr(clean_rgb_uint8, denoised_uint8, data_range=255)
            dncnn_ssim = ssim(clean_rgb_uint8, denoised_uint8, data_range=255, channel_axis=2)
            log_metric(
                run_id,
                img_path.name,
                model_psnr=float(dncnn_psnr),
                model_ssim=float(dncnn_ssim),
                baseline_psnr=float(noisy_psnr),
                baseline_ssim=float(noisy_ssim),
            )

            print(
                f"[{img_path.name}] 去噪完成 {tuple(denoised_tensor.shape)} | "
                f"Noisy: {noisy_psnr:.2f} dB / {noisy_ssim:.4f} -> "
                f"DnCNN: {dncnn_psnr:.2f} dB / {dncnn_ssim:.4f}"
            )

            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_noisy.png"),
                cv2.cvtColor(noisy_uint8, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_dncnn.png"),
                cv2.cvtColor(denoised_uint8, cv2.COLOR_RGB2BGR),
            )

            fig_cmp, axes = plt.subplots(1, 3, figsize=(15, 5))
            panels = [
                ("Original (Clean)", clean_rgb_uint8),
                (f"Noisy (sigma={int(sigma)})\nPSNR: {noisy_psnr:.2f} dB | SSIM: {noisy_ssim:.4f}", noisy_uint8),
                (f"DnCNN (17-layer)\nPSNR: {dncnn_psnr:.2f} dB | SSIM: {dncnn_ssim:.4f}", denoised_uint8),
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
