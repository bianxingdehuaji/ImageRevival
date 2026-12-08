from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 0. 定位项目根目录下的 datasets/Task1 与 output/Task1 文件夹
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "datasets" / "Task1"
OUTPUT_DIR = PROJECT_ROOT / "output" / "Task1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 自动扫描 datasets/Task1 文件夹下第一张支持的图片
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
image_files = sorted(
    p for p in INPUT_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
) if INPUT_DIR.exists() else []

if not image_files:
    raise FileNotFoundError(
        f"在 {INPUT_DIR} 中未找到任何图片（支持格式: {', '.join(sorted(SUPPORTED_EXTS))}）。"
    )

img_path = image_files[0]
print(f"正在读取输入图像: {img_path.name}")

# 1. 读取图像并转换为 YCbCr 空间
img_bgr = cv2.imread(str(img_path))
if img_bgr is None:
    raise ValueError(f"无法解码图像文件: {img_path}")
img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
y_channel, cr, cb = cv2.split(img_ycrcb)

# 2. 2倍 Bicubic 下采样与放大
h, w = y_channel.shape
y_lr = cv2.resize(y_channel, (w // 2, h // 2), interpolation=cv2.INTER_CUBIC)
y_bicubic = cv2.resize(y_lr, (w, h), interpolation=cv2.INTER_CUBIC)

# 3. 构建高斯/拉普拉斯锐化核增强高频细节
sharpen_kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]], dtype=np.float32)
y_sr = cv2.filter2D(y_bicubic, -1, sharpen_kernel)
y_sr = np.clip(y_sr, 0, 255).astype(np.uint8)

# 4. 合并通道并转换回 BGR/RGB
img_sr_ycrcb = cv2.merge([y_sr, cr, cb])
img_sr_bgr = cv2.cvtColor(img_sr_ycrcb, cv2.COLOR_YCrCb2BGR)

# 5. 计算指标与保存
p_val = psnr(y_channel, y_sr)
s_val = ssim(y_channel, y_sr)
print(f'Y-Channel SR -> PSNR: {p_val:.2f} dB, SSIM: {s_val:.4f}')
out_path = OUTPUT_DIR / f"{img_path.stem}_sr.png"
cv2.imwrite(str(out_path), img_sr_bgr)
print(f"结果已保存至: {out_path}")
