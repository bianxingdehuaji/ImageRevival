# 3.2.4 经典降噪网络实战：DnCNN (Deep Convolutional Neural Network for Image Denoising)
# 对应手册 4.1 节 DnCNN 经典架构：
# 1. 核心思想（残差学习）：含噪图 y = x + v，网络学习预测纯噪声残差 R(y) ≈ v，输出 x_pred = y - R(y)
# 2. 三段式无池化架构（17层）：输入层(Conv+ReLU) -> 15层(Conv+BN+ReLU) -> 输出层(Conv)
# 3. 训练与评估：自动读取 input/ 全部图片，动态裁剪 64x64 图块并添加 sigma=25 高斯白噪声，用 PSNR/SSIM 评估

from pathlib import Path
import random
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


class DenoisePatchDataset(Dataset):
    """降噪图块数据集：动态裁剪干净图块 -> 随机翻转旋转增强 -> 在线叠加高斯白噪声 (sigma=25)。"""

    def __init__(
        self,
        clean_images: list[np.ndarray],
        patch_size: int = 64,
        sigma: float = 25.0,
        samples_per_epoch: int = 512,
    ):
        super().__init__()
        if not clean_images:
            raise ValueError("clean_images 不能为空，至少需要一张训练图像。")
        self.clean_images = clean_images
        self.patch_size = patch_size
        self.sigma_norm = sigma / 255.0
        self.samples_per_epoch = samples_per_epoch

        for idx, img in enumerate(clean_images):
            h, w, _ = img.shape
            if h < patch_size or w < patch_size:
                raise ValueError(
                    f"第 {idx + 1} 张图像尺寸 ({h}x{w}) 小于裁剪块大小 ({patch_size}x{patch_size})。"
                )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        # 1. 随机抽取一张干净图像并动态裁剪 patch_size x patch_size 图块
        clean_rgb = random.choice(self.clean_images)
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

        clean_tensor = hwc_to_chw_tensor(clean_patch.copy())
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
    print(f"使用计算设备: {device}")

    # 0. 定位根目录下的 input/ 与 output/Task2/<当前脚本名>/
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent.parent
    input_dir = project_root / "input"
    output_dir = project_root / "output" / "Task2" / script_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_files = (
        sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in supported_exts
        )
        if input_dir.exists()
        else []
    )
    if not image_files:
        raise FileNotFoundError(
            f"在 {input_dir} 中未找到任何图片（支持格式: {', '.join(sorted(supported_exts))}）。"
        )

    sigma = 25.0
    sigma_norm = sigma / 255.0

    # 读取 input/ 下全部图像并固定生成一套用于最终评估的含噪图
    records = []
    for img_path in image_files:
        clean_bgr = cv2.imread(str(img_path))
        if clean_bgr is None:
            print(f"跳过无法解码的图像文件: {img_path.name}")
            continue
        clean_rgb_uint8 = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        clean_float = clean_rgb_uint8.astype(np.float32) / 255.0

        noise = np.random.normal(0.0, sigma_norm, clean_float.shape).astype(np.float32)
        noisy_float = np.clip(clean_float + noise, 0.0, 1.0)
        noisy_uint8 = (noisy_float * 255.0).round().astype(np.uint8)
        records.append((img_path, clean_rgb_uint8, clean_float, noisy_uint8, noisy_float))

    if not records:
        raise ValueError(f"在 {input_dir} 中没有可成功解码的图像。")

    print(f"共读取 {len(records)} 张图像 (sigma={int(sigma)}): {', '.join(r[0].name for r in records)}")

    # Step 1: 构建数据集与 DataLoader
    clean_images = [r[2] for r in records]
    dataset = DenoisePatchDataset(
        clean_images,
        patch_size=64,
        sigma=sigma,
        samples_per_epoch=512 * len(clean_images),
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Step 2 & Step 3: 搭建 17 层 DnCNN、MSELoss 与 Adam 优化器
    model = DnCNN(channels=3, num_layers=17, features=64).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Step 4: 核心训练循环
    num_epochs = 100
    loss_history = []
    best_loss = float("inf")
    ckpt_path = output_dir / "dncnn_best.pth"

    pbar = tqdm(range(num_epochs), desc="Training DnCNN", unit="epoch")
    for epoch in pbar:
        model.train()
        running_loss = 0.0
        for noisy_batch, clean_batch in dataloader:
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)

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

    # Step 5: 验证与评估 (torch.no_grad 逐张整图去噪 + PSNR/SSIM + 可视化保存)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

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
        for img_path, clean_rgb_uint8, _, noisy_uint8, noisy_float in records:
            input_tensor = hwc_to_chw_tensor(noisy_float).unsqueeze(0).to(device)
            denoised_tensor = model(input_tensor)
            denoised_uint8 = chw_tensor_to_hwc_uint8(denoised_tensor.squeeze(0))

            noisy_psnr = psnr(clean_rgb_uint8, noisy_uint8, data_range=255)
            noisy_ssim = ssim(clean_rgb_uint8, noisy_uint8, data_range=255, channel_axis=2)
            dncnn_psnr = psnr(clean_rgb_uint8, denoised_uint8, data_range=255)
            dncnn_ssim = ssim(clean_rgb_uint8, denoised_uint8, data_range=255, channel_axis=2)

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
