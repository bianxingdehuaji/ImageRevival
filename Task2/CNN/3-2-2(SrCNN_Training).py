# 3.2 PyTorch 最小训练闭环（真实图像实战版）
# 完整覆盖 3.2 节三项核心能力要求：
# 1. 掌握四维张量 [Batch, Channel, Height, Width] 的维度变换 (permute, unsqueeze, cat)
# 2. 编写自定义 Dataset (动态裁剪 64x64 训练图块、随机旋转与翻转数据增强) 与 DataLoader
# 3. 基于 input/input.png 跑通 SimpleSRCNN 的完整训练与评估闭环，并保存模型与可视化结果至 output/Task2/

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

#第一个函数 set_seed 给定的随机值，帮助程序从不同的角度学习图像
    #这里的随机值从42开始，确保每次运行程序时，随机数生成器都会产生相同的随机数序列，从而保证实验的可重复性。
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

#第二个函数hwc_to_chw_tensor 。把OpenCV读取的NumPy数组转化为Pytorch的tensor
def hwc_to_chw_tensor(img_rgb_float: np.ndarray) -> torch.Tensor:
    """将 [H, W, C] NumPy 数组通过 permute 转换为 [C, H, W] PyTorch 张量。"""
    return torch.from_numpy(img_rgb_float).permute(2, 0, 1).contiguous()

#第三个函数是chw_tensor_to_hwc_uint8 。是第二个函数的逆过程。把Pytorch的tensor转化为OpenCV读取的NumPy数组
def chw_tensor_to_hwc_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    """将 [C, H, W] 张量通过 permute 转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


@lru_cache(maxsize=16)
def load_rgb_uint8(img_path_str: str) -> np.ndarray:
    """带上限 (每个 worker 最多缓存 16 张 uint8 图) 的读图函数，既避免重复磁盘解码，又严格锁死内存上限。"""
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        raise ValueError(f"无法解码训练图像: {img_path_str}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SRPatchDataset(Dataset):
    """自定义超分辨率图块数据集：有界 LRU 缓存 + 先在 uint8 上裁剪再转 float32，省内存且喂得更快。"""

    def __init__(
        self,
        image_paths: list[Path],
        patch_size: int = 64,
        samples_per_epoch: int = 512,
    ):
        super().__init__()
        if not image_paths:
            raise ValueError("image_paths 不能为空，至少需要一张训练图像。")
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        # 1. 从 datasets/train/ 中随机抽取一张图（命中缓存免解码），在 uint8 上直接裁出 64x64
        img_path = random.choice(self.image_paths)
        hr_rgb = load_rgb_uint8(str(img_path))
        height, width, _ = hr_rgb.shape
        if height < self.patch_size or width < self.patch_size:
            pad_h = max(0, self.patch_size - height)
            pad_w = max(0, self.patch_size - width)
            hr_rgb = cv2.copyMakeBorder(hr_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            height, width, _ = hr_rgb.shape

        top = random.randint(0, height - self.patch_size)
        left = random.randint(0, width - self.patch_size)
        hr_patch = hr_rgb[top : top + self.patch_size, left : left + self.patch_size]

        # 2. 随机水平翻转 / 垂直翻转 / 90 度旋转数据增强
        if random.random() < 0.5:
            hr_patch = np.fliplr(hr_patch)
        if random.random() < 0.5:
            hr_patch = np.flipud(hr_patch)
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            hr_patch = np.rot90(hr_patch, k=k_rot)

        hr_patch = hr_patch.copy()
        lr_small = cv2.resize(
            hr_patch,
            (self.patch_size // 2, self.patch_size // 2),
            interpolation=cv2.INTER_CUBIC,
        )
        lr_patch = cv2.resize(
            lr_small,
            (self.patch_size, self.patch_size),
            interpolation=cv2.INTER_CUBIC,
        )

        # 归一化到 [0, 1] 并通过 permute 转为 [C, H, W]
        lr_tensor = hwc_to_chw_tensor(lr_patch.astype(np.float32) / 255.0)
        hr_tensor = hwc_to_chw_tensor(hr_patch.astype(np.float32) / 255.0)
        return lr_tensor, hr_tensor


class SimpleSRCNN(nn.Module):
    """3.2 节极简 3 层卷积超分网络 (保持特征图高宽不变: Padding=1, Stride=1)。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)   # 特征提取层
        self.relu = nn.ReLU()                                    # 非线性激活层
        self.conv2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)  # 非线性映射层
        self.conv3 = nn.Conv2d(32, 3, kernel_size=3, padding=1)   # 高清重建输出层

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(f"使用计算设备: {device}")

    # 0. 定位项目根目录下的 datasets/train、datasets/val 与 output/Task2/<当前脚本名> 文件夹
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

    print(f"训练集 ({train_dir.name}): {len(train_files)} 张 | 验证集 ({val_dir.name}): {len(val_files)} 张")

    # =====================================================================
    # Step 1: 数据张量准备与维度变换演示 (permute, unsqueeze, cat)
    # =====================================================================
    dataset = SRPatchDataset(
        train_files,
        patch_size=128,
        samples_per_epoch=max(512, min(4096, 64 * len(train_files))),
    )
    sample_lr, sample_hr = dataset[0]
    lr_bchw = sample_lr.unsqueeze(0)
    hr_bchw = sample_hr.unsqueeze(0)
    paired_batch = torch.cat([lr_bchw, hr_bchw], dim=0)
    print(
        f"张量维度变换验证 -> CHW: {tuple(sample_lr.shape)} | "
        f"unsqueeze->BCHW: {tuple(lr_bchw.shape)} | "
        f"cat->Batch: {tuple(paired_batch.shape)}"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available(),
    )

    # =====================================================================
    # Step 2 & Step 3: 搭建模型骨架、损失函数与优化器
    # =====================================================================
    model = SimpleSRCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # =====================================================================
    # Step 4: 核心训练循环 (前向传播 -> 计算 Loss -> 清空梯度 -> 反向传播 -> 更新参数)
    # =====================================================================
    num_epochs = 80
    loss_history = []
    best_loss = float("inf")
    model_dir = project_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"simple_srcnn_best_{run_tag}.pth"

    pbar = tqdm(range(num_epochs), desc="Training", unit="epoch")
    for epoch in pbar:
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

        pbar.set_postfix(loss=f"{avg_loss:.6f}", best=f"{best_loss:.6f}")

    # =====================================================================
    # Step 5: 验证与评估 (torch.no_grad 逐张整图推理 + PSNR/SSIM + 可视化保存 + 写入数据库)
    # =====================================================================
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    init_db()
    run_id = log_run(
        model_name="SimpleSRCNN",
        task_type="SR_2x",
        epochs=num_epochs,
        lr=1e-3,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(project_root)),
    )

    # 绘制训练 Loss 曲线
    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, num_epochs + 1), loss_history, marker="o", linewidth=1.8)
    ax_loss.set_title("SimpleSRCNN Training Loss (MSE)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    fig_loss.tight_layout()
    fig_loss.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close(fig_loss)

    with torch.no_grad():
        for img_path in val_files:
            hr_bgr = cv2.imread(str(img_path))
            if hr_bgr is None:
                print(f"跳过无法解码的验证图像: {img_path.name}")
                continue
            hr_rgb_uint8 = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = hr_rgb_uint8.shape
            lr_down = cv2.resize(hr_rgb_uint8, (w // 2, h // 2), interpolation=cv2.INTER_CUBIC)
            lr_bicubic_uint8 = cv2.resize(lr_down, (w, h), interpolation=cv2.INTER_CUBIC)
            lr_float = lr_bicubic_uint8.astype(np.float32) / 255.0

            input_tensor = hwc_to_chw_tensor(lr_float).unsqueeze(0).to(device)  # [1, 3, H, W]
            sr_tensor = model(input_tensor)
            sr_rgb_uint8 = chw_tensor_to_hwc_uint8(sr_tensor.squeeze(0))

            bicubic_psnr = psnr(hr_rgb_uint8, lr_bicubic_uint8, data_range=255)
            bicubic_ssim = ssim(hr_rgb_uint8, lr_bicubic_uint8, data_range=255, channel_axis=2)
            srcnn_psnr = psnr(hr_rgb_uint8, sr_rgb_uint8, data_range=255)
            srcnn_ssim = ssim(hr_rgb_uint8, sr_rgb_uint8, data_range=255, channel_axis=2)
            log_metric(
                run_id,
                img_path.name,
                model_psnr=float(srcnn_psnr),
                model_ssim=float(srcnn_ssim),
                baseline_psnr=float(bicubic_psnr),
                baseline_ssim=float(bicubic_ssim),
            )

            print(
                f"[{img_path.name}] 推理完成 {tuple(sr_tensor.shape)} | "
                f"Bicubic: {bicubic_psnr:.2f} dB / {bicubic_ssim:.4f} -> "
                f"SimpleSRCNN: {srcnn_psnr:.2f} dB / {srcnn_ssim:.4f}"
            )

            # 保存单张复原图像 (OpenCV 需转为 BGR)
            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_bicubic.png"),
                cv2.cvtColor(lr_bicubic_uint8, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_srcnn.png"),
                cv2.cvtColor(sr_rgb_uint8, cv2.COLOR_RGB2BGR),
            )

            # 绘制并排对比图 (Original HR vs Bicubic 2x vs SimpleSRCNN)
            fig_cmp, axes = plt.subplots(1, 3, figsize=(15, 5))
            panels = [
                ("Original (HR)", hr_rgb_uint8),
                (f"Bicubic 2x\nPSNR: {bicubic_psnr:.2f} dB | SSIM: {bicubic_ssim:.4f}", lr_bicubic_uint8),
                (f"SimpleSRCNN\nPSNR: {srcnn_psnr:.2f} dB | SSIM: {srcnn_ssim:.4f}", sr_rgb_uint8),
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
