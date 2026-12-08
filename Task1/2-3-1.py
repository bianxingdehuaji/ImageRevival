# 经典图像退化与滤波复原：加载一张高清图像，手动加入标准差 σ = 25 的高斯白噪声，
# 分别使用高斯滤波、中值滤波和双边滤波进行去噪，评估并记录各自的 PSNR 与 SSIM 差异。

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 1. 定位项目根目录下的 datasets/Task1 与 output/Task1 文件夹
# __file__ 为当前脚本路径；.parent 是 Task1/，.parent.parent 是项目根目录 ImageRevival/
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

raw_img = cv2.imread(str(img_path))
if raw_img is None:
    raise ValueError(f"无法解码图像文件: {img_path}")

# 将图像从 uint8 [0, 255] 转换为 float32 [0.0, 1.0]，便于后续浮点噪声计算
img = raw_img.astype(np.float32) / 255.0

# 2. 用 NumPy 添加加性高斯白噪声 (标准差 sigma = 25，对应 [0, 1] 尺度需除以 255.0)
sigma = 25.0 / 255.0
noise = np.random.normal(0.0, sigma, img.shape)
# 线性叠加后使用 np.clip 将像素值截断回合法区间 [0, 1]
noisy_img = np.clip(img + noise, 0.0, 1.0).astype(np.float32)

# 转换回 uint8 [0, 255]，供 OpenCV 滤波函数与指标计算使用
noisy_uint8 = (noisy_img * 255.0).astype(np.uint8)
img_uint8 = (img * 255.0).astype(np.uint8)

# 3. 三种经典空间域滤波去噪
# - 高斯滤波：线性低通滤波，核大小 5x5，sigmaX=0 表示由核大小自动计算标准差；能平滑噪声但会模糊边缘
gaussian_blur = cv2.GaussianBlur(noisy_uint8, (5, 5), 0)
# - 中值滤波：非线性滤波，取 5x5 邻域中位数；对椒盐噪声效果极好，对高斯噪声也能一定程度抑制
median_blur = cv2.medianBlur(noisy_uint8, 5)
# - 双边滤波：非线性保边滤波，同时考虑空间距离 (sigmaSpace=75) 与像素灰度差异 (sigmaColor=75)
bilateral_blur = cv2.bilateralFilter(noisy_uint8, 9, 75, 75)

# 4. 计算客观指标并保存单张输出图像
results = [
    ("Noisy", noisy_uint8),
    ("Gaussian", gaussian_blur),
    ("Median", median_blur),
    ("Bilateral", bilateral_blur),
]

cv2.imwrite(str(OUTPUT_DIR / f"{img_path.stem}_noisy.png"), noisy_uint8)
metrics = {}
for name, res_img in results[1:]:
    p_val = psnr(img_uint8, res_img, data_range=255)
    # channel_axis=2 表示第 3 维 (H, W, C) 为颜色通道
    s_val = ssim(img_uint8, res_img, data_range=255, channel_axis=2)
    metrics[name] = (p_val, s_val)
    print(f"{name} Filter -> PSNR: {p_val:.2f} dB, SSIM: {s_val:.4f}")
    cv2.imwrite(str(OUTPUT_DIR / f"{img_path.stem}_{name.lower()}.png"), res_img)

# 5. 生成并排对比图并保存到 output/Task1/
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
display_items = [("Original", img_uint8)] + results
for ax, (title, bgr_img) in zip(axes, display_items):
    # OpenCV 默认 BGR，matplotlib 显示需转为 RGB
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb_img)
    if title in metrics:
        p_val, s_val = metrics[title]
        ax.set_title(f"{title}\nPSNR: {p_val:.2f} dB | SSIM: {s_val:.4f}")
    else:
        ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
comparison_path = OUTPUT_DIR / f"{img_path.stem}_comparison.png"
plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"结果已保存至: {OUTPUT_DIR}")
