# Task3 - DL-sLSSIM: 共聚焦 PSF 构造、尺寸对齐与散射结构光前向仿真工具
# 复用 Task3/sim_physics.py 中的通用 TIFF 读取与样本发现接口，
# 为 DL-sLSSIM (scale=1) 提供:
# 1. 系统共聚焦 PSF 通道生成 (与 9 帧结构光拼接为 10 通道输入)
# 2. 共用 datasets/Task3/ 数据集时的 scale=1 视场网格对齐 (当 raw 与 gt 尺寸不同，将 9 帧双三次插值对齐至 gt 网格)
# 3. 缺省 raw 时基于论文 Section 2.1 (Eq. 1-5) 的散射结构光前向仿真

import cv2
import numpy as np


def generate_confocal_psf(
    height: int,
    width: int,
    sigma_px: float = 2.0,
) -> np.ndarray:
    """生成归一化的二维高斯共聚焦系统 PSF 图像，形状 [H, W]，范围 [0, 1]。

    对应论文 Fig. 3 中与 9 帧原始结构光图像拼接送入 RCAN 的第 10 通道 PSF 先验。
    """
    yy = np.arange(height, dtype=np.float32) - (height - 1) / 2.0
    xx = np.arange(width, dtype=np.float32) - (width - 1) / 2.0
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    sigma = max(float(sigma_px), 1e-3)
    psf = np.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    psf_max = float(psf.max())
    if psf_max > 0:
        psf /= psf_max
    return psf


def align_raw_stack_to_size(
    raw_stack: np.ndarray,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """将 9 帧原始结构光图像 [9, H_in, W_in] 对齐至目标尺寸 [9, target_h, target_w]。

    当共用 datasets/Task3/ (例如 BioSR 的 raw=H/2, gt=H) 时，
    通过双三次插值将低分辨原始帧对齐至目标视场网格，以匹配论文 DL-sLSSIM 的 scale=1 重建设定。
    """
    if raw_stack.shape[1] == target_h and raw_stack.shape[2] == target_w:
        return raw_stack.astype(np.float32, copy=False)

    aligned = np.empty((raw_stack.shape[0], target_h, target_w), dtype=np.float32)
    for i in range(raw_stack.shape[0]):
        resized = cv2.resize(
            raw_stack[i].astype(np.float32, copy=False),
            (target_w, target_h),
            interpolation=cv2.INTER_CUBIC,
        )
        aligned[i] = np.clip(resized, 0.0, 1.0)
    return aligned


def build_slssim_input(
    raw_stack_aligned: np.ndarray,
    psf_map: np.ndarray | None = None,
    psf_sigma_px: float = 2.0,
) -> np.ndarray:
    """将对齐后的 9 帧结构光图像与 1 通道 PSF 拼接为 [10, H, W] 网络输入。"""
    _, h, w = raw_stack_aligned.shape
    if psf_map is None:
        psf = generate_confocal_psf(h, w, sigma_px=psf_sigma_px)
    else:
        psf = psf_map.astype(np.float32, copy=False)
        if psf.shape != (h, w):
            psf = cv2.resize(psf, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([raw_stack_aligned.astype(np.float32, copy=False), psf[None, ...]], axis=0)


def compute_confocal_equiv(raw_stack_aligned: np.ndarray) -> np.ndarray:
    """计算 9 帧结构光平均后的等效传统共聚焦 / 宽场基准图像，形状 [H, W]。"""
    return np.clip(raw_stack_aligned.mean(axis=0), 0.0, 1.0).astype(np.float32)


def simulate_slssim_raw_stack(
    gt: np.ndarray,
    psf_sigma_px: float = 2.0,
    illumination_freq: float = 0.16,
    modulation_depth: float = 0.75,
    distortion_strength: float = 0.2,
    noise_std: float = 0.015,
    seed: int | None = None,
) -> np.ndarray:
    """基于论文 Section 2.1 (Eq. 1-5) 的同尺寸散射结构光共聚焦前向仿真。

    仅在 datasets/Task3/ 中缺少对应 raw/ 帧栈时作为后备仿真输入使用：
    - 3 方向 (15°, 75°, 135°) x 3 相移 (0, 2pi/3, 4pi/3)
    - 空间缓慢变化的散射调制畸变场 S(x)
    - 共聚焦低 NA 等效高斯 PSF 卷积 + 传感器噪声
    """
    rng = np.random.default_rng(seed)
    h, w = gt.shape
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    # 模拟亚波长表面散射导致的非均匀调制强度畸变 S(x)
    sx = (
        1.0
        + distortion_strength
        * np.sin(2.0 * np.pi * xx / max(w, 1) * 1.5 + 0.4)
        * np.cos(2.0 * np.pi * yy / max(h, 1) * 1.5 - 0.3)
    ).astype(np.float32)
    sx = np.clip(sx, 0.5, 1.5)

    angles_deg = (15.0, 75.0, 135.0)
    phases = (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)
    ksize = max(3, int(round(psf_sigma_px * 6)) | 1)

    frames = np.empty((9, h, w), dtype=np.float32)
    idx = 0
    for deg in angles_deg:
        theta = np.deg2rad(deg)
        kx = illumination_freq * np.cos(theta)
        ky = illumination_freq * np.sin(theta)
        for phi in phases:
            pattern = 0.5 * (1.0 + modulation_depth * sx * np.cos(2.0 * np.pi * (kx * xx + ky * yy) + phi))
            modulated = gt.astype(np.float32, copy=False) * np.clip(pattern, 0.0, 1.5)
            blurred = cv2.GaussianBlur(modulated, (ksize, ksize), sigmaX=psf_sigma_px, sigmaY=psf_sigma_px)
            if noise_std > 0:
                blurred = blurred + rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
            frames[idx] = np.clip(blurred, 0.0, 1.0)
            idx += 1

    return frames
