# Task3 - DL-sLSSIM: 共聚焦 PSF 构造、尺寸对齐与散射结构光前向仿真工具
# 复用 Task3/sim_physics.py 中的通用 TIFF 读取与样本发现接口，
# 为 DL-sLSSIM (scale=1) 提供:
# 1. 系统共聚焦 PSF 通道生成 (与 9 帧结构光拼接为 10 通道输入)
# 2. 共用 datasets/Task3/ 数据集时的 scale=1 视场网格对齐 (当 raw 与 gt 尺寸不同，将 9 帧双三次插值对齐至 gt 网格)
# 3. 缺省 raw 时的说明性占位仿真；不是对论文 Section 2.1 (Eq. 1-5) 的物理复现

from pathlib import Path

import cv2
import numpy as np
from skimage.io import imread


VALID_INPUT_MODES = ("full9", "dc3", "confocal_avg")
VALID_PSF_SOURCES = ("gaussian", "file", "zeros")


def generate_confocal_psf(
    height: int,
    width: int,
    sigma_px: float = 2.0,
) -> np.ndarray:
    """生成供消融使用的归一化二维高斯 PSF 先验，形状 [H, W]，范围 [0, 1]。

    注意：这不是本项目实测的系统 PSF。旧名称保留以兼容已有检查点与实验脚本；
    新代码应通过 ``psf_source='gaussian'`` 明确标记其合成来源。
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


def apply_input_mode(raw_stack: np.ndarray, input_mode: str = "full9") -> np.ndarray:
    """构造 9 通道输入消融栈，不改变第 10 通道 PSF 的网络接口。

    - full9: 原始 3 方向 x 3 相位帧；
    - dc3: 每个方向的三帧均值复制到该方向三个槽位，删除组内相位差；
    - confocal_avg: 九帧总均值复制到九个槽位，复现论文的 DL-Confocal 输入消融。
    """
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(f"未知的 input_mode={input_mode!r}，可选: {VALID_INPUT_MODES}")
    raw_stack = np.asarray(raw_stack, dtype=np.float32)
    if raw_stack.ndim != 3 or raw_stack.shape[0] != 9:
        raise ValueError(f"输入帧栈应为 [9, H, W]，实际为 {raw_stack.shape}")
    if input_mode == "full9":
        return raw_stack
    if input_mode == "dc3":
        groups = raw_stack.reshape(3, 3, *raw_stack.shape[1:])
        return np.repeat(groups.mean(axis=1, dtype=np.float32), 3, axis=0)
    avg = raw_stack.mean(axis=0, keepdims=True, dtype=np.float32)
    return np.repeat(avg, 9, axis=0)


def load_psf_prior(
    path: Path,
    target_h: int | None = None,
    target_w: int | None = None,
) -> np.ndarray:
    """读取一张 PSF 先验图并归一到 [0, 1]；分辨率不同时线性缩放到目标尺寸。

    调用方负责确认该文件来自受控的 datasets/Task3 目录，并最好在日志/检查点中
    记录其来源。该函数不会把读入的图伪装成原始测量数据。
    """
    arr = np.asarray(imread(str(path)))
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=-1) if arr.shape[-1] >= 3 else arr.mean(axis=0)
    arr = arr.astype(np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin + 1e-8:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    if target_h is not None and target_w is not None and arr.shape != (target_h, target_w):
        arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def build_slssim_input(
    raw_stack_aligned: np.ndarray,
    psf_map: np.ndarray | None = None,
    psf_sigma_px: float = 2.0,
    input_mode: str = "full9",
    psf_source: str = "gaussian",
) -> np.ndarray:
    """构造 [10, H, W] 输入：含输入消融模式的 9 通道栈 + 1 通道 PSF 先验。"""
    if psf_source not in VALID_PSF_SOURCES:
        raise ValueError(f"未知的 psf_source={psf_source!r}，可选: {VALID_PSF_SOURCES}")
    proc = apply_input_mode(raw_stack_aligned, input_mode=input_mode)
    _, h, w = proc.shape
    if psf_source == "zeros":
        psf = np.zeros((h, w), dtype=np.float32)
    elif psf_map is not None:
        psf = psf_map.astype(np.float32, copy=False)
        if psf.shape != (h, w):
            psf = cv2.resize(psf, (w, h), interpolation=cv2.INTER_LINEAR)
    elif psf_source == "gaussian":
        psf = generate_confocal_psf(h, w, sigma_px=psf_sigma_px)
    else:  # psf_source == "file" but caller forgot to pass the map
        raise ValueError("psf_source='file' 时必须提供 psf_map（由 load_psf_prior 读取）。")
    return np.concatenate([proc, psf.astype(np.float32, copy=False)[None, ...]], axis=0)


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
    """缺省 raw 时的教学性占位仿真，不是对论文 Eq. (1)-(5) 或工业散射过程的复现。

    仅用于 datasets/Task3/ 中缺少对应 raw/ 帧栈时让流程可运行：
    - 3 方向 (15°, 75°, 135°) x 3 相移 (0, 2pi/3, 4pi/3)
    - 人为的空间缓慢调制畸变与高斯模糊
    它不含论文的反射/散射收集效率、偏振选择或点扫描结构，不能作为论文物理的验证数据。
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
