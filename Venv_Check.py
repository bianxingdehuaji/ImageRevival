import sys
import numpy as np
import cv2
import PIL
import matplotlib
import skimage
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import torchvision

def check_environment():
    print("=" * 50)
    print(f"[OK] Python 版本 : {sys.version.split()[0]}")
    print(f"[OK] NumPy 版本  : {np.__version__}")
    print(f"[OK] OpenCV 版本 : {cv2.__version__}")
    print(f"[OK] Pillow 版本 : {PIL.__version__}")
    print(f"[OK] Skimage 版本: {skimage.__version__}")
    print(f"[OK] PyTorch 版本: {torch.__version__} (TorchVision {torchvision.__version__})")
    print("-" * 50)

    # 1. 检查硬件加速设备 (CUDA / MPS / CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[OK] 硬件加速    : NVIDIA CUDA 可用 ({gpu_name})")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[OK] 硬件加速    : Apple MPS 可用")
    else:
        device = torch.device("cpu")
        print("[WARN] 硬件加速  : 未检测到 GPU，当前使用 CPU（阶段一/二可正常学习，训练大模型建议后续挂载远程 GPU）")

    # 2. 验证图像退化与指标计算闭环 (模拟 64x64 彩色图块)
    clean_img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    noisy_img = np.clip(clean_img.astype(np.float32) + np.random.normal(0, 25, clean_img.shape), 0, 255).astype(np.uint8)
    val_psnr = psnr(clean_img, noisy_img, data_range=255)
    val_ssim = ssim(clean_img, noisy_img, data_range=255, channel_axis=2)
    print(f"[OK] 图像指标测试: PSNR = {val_psnr:.2f} dB, SSIM = {val_ssim:.4f}")

    # 3. 验证 PyTorch 4D 张量 [B, C, H, W] 前向卷积计算
    x = torch.randn(1, 3, 64, 64, device=device)
    conv = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1).to(device)
    y = conv(x)
    assert y.shape == (1, 64, 64, 64), "输出张量维度异常！"
    print(f"[OK] 张量卷积测试: 输入 {tuple(x.shape)} -> 输出 {tuple(y.shape)} (设备: {device})")
    print("=" * 50)
    print("环境检查全部通过，可以开始阶段一实验！")

if __name__ == "__main__":
    check_environment()