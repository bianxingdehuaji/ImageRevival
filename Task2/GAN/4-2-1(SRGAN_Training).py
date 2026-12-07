# 4.2.1 SRGAN 超分辨率对抗生成网络训练实战
# 对应手册 4.2 节 SRResNet -> SRGAN 路线：
# 1. 生成器 (SRGenerator): Conv + PReLU -> 多层残差块 (ResidualBlock) -> 两次 PixelShuffle(2) 实现 4 倍高清放大
# 2. 判别器 (SRDiscriminator): Conv + BN + LeakyReLU 逐层降采样 -> 全局池化 + 全连接层二分类
# 3. 复合损失函数: 像素 MSE 内容损失 + 冻结 VGG19 感知损失 (Perceptual Loss) + 对抗损失 (Adversarial Loss)
# 4. 两阶段训练: 先用 MSE 预热生成器 (SRResNet)，再引入判别器与 VGG 感知损失进行对抗微调 (SRGAN)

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
import torchvision.models as models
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
    """将 [C, H, W] 张量 ([0, 1]) 转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


@lru_cache(maxsize=16)
def load_rgb_uint8(img_path_str: str) -> np.ndarray:
    """带上限 (每个 worker 最多缓存 16 张 uint8 图) 的读图函数，避免重复磁盘解码并锁死内存上限。"""
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        raise ValueError(f"无法解码训练图像: {img_path_str}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SRGANPatchDataset(Dataset):
    """4 倍超分图块数据集：有界 LRU 缓存 + 先在 uint8 上裁剪再转 float32，生成 24x24 LR -> 96x96 HR。"""

    def __init__(
        self,
        image_paths: list[Path],
        hr_patch_size: int = 96,
        scale: int = 4,
        samples_per_epoch: int = 512,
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

        # 随机翻转与旋转增强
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

        # LR 归一化到 [0, 1]，HR 归一化到 [-1, 1] 匹配生成器 Tanh 输出
        lr_tensor = hwc_to_chw_tensor(lr_patch.astype(np.float32) / 255.0)
        hr_tensor = hwc_to_chw_tensor(hr_patch.astype(np.float32) / 127.5 - 1.0)
        return lr_tensor, hr_tensor


class ResidualBlock(nn.Module):
    """SRResNet/SRGAN 标准残差块: Conv -> BN -> PReLU -> Conv -> BN + Skip。"""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UpsampleBlock(nn.Module):
    """亚像素卷积上采样模块 (PixelShuffle): 每次将高宽放大 2 倍。"""

    def __init__(self, in_channels: int = 64, scale: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SRGenerator(nn.Module):
    """SRGAN 生成器: 残差主干 + 两次 PixelShuffle(2) 实现 4 倍超分。"""

    def __init__(self, num_res_blocks: int = 8):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.PReLU(),
        )
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])
        self.mid_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
        )
        self.upsample = nn.Sequential(
            UpsampleBlock(64, scale=2),
            UpsampleBlock(64, scale=2),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=9, padding=4),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        res = self.mid_conv(self.res_blocks(feat))
        out = self.upsample(feat + res)
        return self.tail(out)


class SRDiscriminator(nn.Module):
    """SRGAN 判别器: Conv + BN + LeakyReLU 降采样 + 全局池化 + 全连接二分类。"""

    def __init__(self):
        super().__init__()

        def conv_block(in_c: int, out_c: int, stride: int, use_bn: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.features = nn.Sequential(
            *conv_block(3, 64, stride=1, use_bn=False),
            *conv_block(64, 64, stride=2),
            *conv_block(64, 128, stride=1),
            *conv_block(128, 128, stride=2),
            *conv_block(128, 256, stride=1),
            *conv_block(256, 256, stride=2),
            *conv_block(256, 512, stride=1),
            *conv_block(512, 512, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class VGGPerceptualLoss(nn.Module):
    """冻结预训练 VGG19 特征层的感知损失 (Perceptual Loss)。"""

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:36].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.mse = nn.MSELoss()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, sr_neg1_1: torch.Tensor, hr_neg1_1: torch.Tensor) -> torch.Tensor:
        sr_01 = (sr_neg1_1 + 1.0) * 0.5
        hr_01 = (hr_neg1_1 + 1.0) * 0.5
        sr_norm = (sr_01 - self.mean) / self.std
        hr_norm = (hr_01 - self.mean) / self.std
        return self.mse(self.vgg(sr_norm), self.vgg(hr_norm))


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

    scale = 4
    print(f"训练集: {len(train_files)} 张 | 验证集: {len(val_files)} 张 (4x SRGAN)")

    # Step 1: 构建数据集与 DataLoader
    dataset = SRGANPatchDataset(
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

    # Step 2 & Step 3: 搭建生成器、判别器与复合损失函数
    netG = SRGenerator(num_res_blocks=8).to(device)
    netD = SRDiscriminator().to(device)
    vgg_loss_fn = VGGPerceptualLoss().to(device)
    pixel_criterion = nn.MSELoss()
    adv_criterion = nn.BCEWithLogitsLoss()

    optG = optim.Adam(netG.parameters(), lr=1e-4)
    optD = optim.Adam(netD.parameters(), lr=1e-4)

    # 阶段 A: 预热生成器 (SRResNet 风格，先用像素 MSE 稳定结构)
    warmup_epochs = 20
    pbar_warmup = tqdm(range(warmup_epochs), desc="Phase 1 (SRResNet Warmup)", unit="epoch")
    for _ in pbar_warmup:
        netG.train()
        running_loss = 0.0
        for lr_batch, hr_batch in dataloader:
            lr_batch = lr_batch.to(device, non_blocking=True)
            hr_batch = hr_batch.to(device, non_blocking=True)
            sr_batch = netG(lr_batch)
            loss = pixel_criterion(sr_batch, hr_batch)

            optG.zero_grad()
            loss.backward()
            optG.step()
            running_loss += loss.item()
        pbar_warmup.set_postfix(mse=f"{running_loss / len(dataloader):.6f}")

    # 阶段 B: SRGAN 对抗博弈 + VGG 感知损失微调
    gan_epochs = 40
    g_loss_history = []
    d_loss_history = []
    best_g_loss = float("inf")
    model_dir = project_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"srgan_generator_best_{run_tag}.pth"

    pbar_gan = tqdm(range(gan_epochs), desc="Phase 2 (SRGAN Adversarial)", unit="epoch")
    for _ in pbar_gan:
        netG.train()
        netD.train()
        running_g, running_d = 0.0, 0.0

        for lr_batch, hr_batch in dataloader:
            lr_batch = lr_batch.to(device, non_blocking=True)
            hr_batch = hr_batch.to(device, non_blocking=True)
            real_labels = torch.ones((hr_batch.size(0), 1), device=device)
            fake_labels = torch.zeros((hr_batch.size(0), 1), device=device)

            # 1) 更新判别器 D: 区分真实高清图 (1) 与生成器合成图 (0)
            with torch.no_grad():
                fake_hr_detached = netG(lr_batch)
            d_real = netD(hr_batch)
            d_fake = netD(fake_hr_detached)
            loss_d = 0.5 * (adv_criterion(d_real, real_labels) + adv_criterion(d_fake, fake_labels))

            optD.zero_grad()
            loss_d.backward()
            optD.step()

            # 2) 更新生成器 G: 像素内容损失 + VGG 感知损失 + 对抗欺骗损失
            sr_batch = netG(lr_batch)
            content_loss = pixel_criterion(sr_batch, hr_batch)
            perceptual_loss = vgg_loss_fn(sr_batch, hr_batch)
            adversarial_loss = adv_criterion(netD(sr_batch), real_labels)
            loss_g = content_loss + 0.006 * perceptual_loss + 1e-3 * adversarial_loss

            optG.zero_grad()
            loss_g.backward()
            optG.step()

            running_g += loss_g.item()
            running_d += loss_d.item()

        avg_g = running_g / len(dataloader)
        avg_d = running_d / len(dataloader)
        g_loss_history.append(avg_g)
        d_loss_history.append(avg_d)
        if avg_g < best_g_loss:
            best_g_loss = avg_g
            torch.save(netG.state_dict(), ckpt_path)

        pbar_gan.set_postfix(g_loss=f"{avg_g:.5f}", d_loss=f"{avg_d:.5f}")

    # Step 5: 验证与评估 (4 倍超分整图推理 + PSNR/SSIM + 可视化保存 + 写入数据库)
    netG.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    netG.eval()

    init_db()
    run_id = log_run(
        model_name="SRGAN",
        task_type=f"SR_{scale}x",
        epochs=gan_epochs,
        lr=1e-4,
        best_loss=best_g_loss,
        ckpt_path=str(ckpt_path.relative_to(project_root)),
    )

    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, gan_epochs + 1), g_loss_history, label="Generator Loss", linewidth=1.8)
    ax_loss.plot(range(1, gan_epochs + 1), d_loss_history, label="Discriminator Loss", linewidth=1.8)
    ax_loss.set_title("SRGAN Adversarial Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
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
            bicubic_4x = cv2.resize(lr_small, (w, h), interpolation=cv2.INTER_CUBIC)

            lr_tensor = hwc_to_chw_tensor(lr_small.astype(np.float32) / 255.0).unsqueeze(0).to(device)
            sr_neg1_1 = netG(lr_tensor)
            sr_01 = (sr_neg1_1.squeeze(0) + 1.0) * 0.5
            srgan_uint8 = chw_tensor_to_hwc_uint8(sr_01)

            bic_psnr = psnr(hr_uint8, bicubic_4x, data_range=255)
            bic_ssim = ssim(hr_uint8, bicubic_4x, data_range=255, channel_axis=2)
            gan_psnr = psnr(hr_uint8, srgan_uint8, data_range=255)
            gan_ssim = ssim(hr_uint8, srgan_uint8, data_range=255, channel_axis=2)
            log_metric(
                run_id,
                img_path.name,
                model_psnr=float(gan_psnr),
                model_ssim=float(gan_ssim),
                baseline_psnr=float(bic_psnr),
                baseline_ssim=float(bic_ssim),
            )

            print(
                f"[{img_path.name}] 4x 超分完成 {tuple(sr_neg1_1.shape)} | "
                f"Bicubic 4x: {bic_psnr:.2f} dB / {bic_ssim:.4f} -> "
                f"SRGAN 4x: {gan_psnr:.2f} dB / {gan_ssim:.4f}"
            )

            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_bicubic4x.png"),
                cv2.cvtColor(bicubic_4x, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(output_dir / f"{img_path.stem}_srgan4x.png"),
                cv2.cvtColor(srgan_uint8, cv2.COLOR_RGB2BGR),
            )

            fig_cmp, axes = plt.subplots(1, 3, figsize=(15, 5))
            panels = [
                ("Original (HR)", hr_uint8),
                (f"Bicubic 4x\nPSNR: {bic_psnr:.2f} dB | SSIM: {bic_ssim:.4f}", bicubic_4x),
                (f"SRGAN 4x\nPSNR: {gan_psnr:.2f} dB | SSIM: {gan_ssim:.4f}", srgan_uint8),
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
