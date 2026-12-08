# Task3 结构光显微超分辨率 (SIM) 光学物理成像模型、传统频域维纳重建与多格式数据加载工具
# 涵盖：
# 1. 圆孔衍射极限非相干光学传递函数 OTF(k) 与 3方向 x 3相位 正弦条纹照明正演模型
# 2. Gustafsson 经典频域解调 + 亚像素频移 + 广义维纳滤波 (Generalized Wiener-SIM) 2x 超分重建
# 3. 兼容 BioSR 等真实多页 16-bit TIFF 原始栈 (raw/ + gt/) 与单张高清荧光图自动物理合成两种数据集模式

from pathlib import Path
import cv2
import numpy as np
from skimage import io as skio

SUPPORTED_SIM_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def build_circular_otf(height: int, width: int, cutoff_ratio: float = 0.23) -> np.ndarray:
    """构建非相干圆孔衍射极限光学传递函数 OTF(k)，cutoff_ratio 为相对于采样率 [0, 0.5] 的截止频率 kc。

    在 2x 超分网格 (2H, 2W) 上，宽场截止频率通常约为 0.22~0.24，结构光频移后合成带宽可达 ~2*kc (<0.5)。
    """
    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)
    kx, ky = np.meshgrid(fx, fy)
    rho = np.sqrt(kx ** 2 + ky ** 2) / max(cutoff_ratio, 1e-6)

    otf = np.zeros_like(rho, dtype=np.float32)
    mask = rho <= 1.0
    r = rho[mask]
    otf[mask] = (2.0 / np.pi) * (np.arccos(r) - r * np.sqrt(np.maximum(0.0, 1.0 - r ** 2)))
    return otf


def get_sim_wavevectors(cutoff_ratio: float = 0.23, carrier_fraction: float = 0.82) -> list[tuple[float, float]]:
    """返回标准 2D-SIM 三个方向 (0°, 60°, 120°) 的空间载波频率向量 (kx, ky)，单位为 cycles/pixel (在 2x HR 网格上)。"""
    k_mag = cutoff_ratio * carrier_fraction
    angles = [0.0, np.pi / 3.0, 2.0 * np.pi / 3.0]
    return [(float(k_mag * np.cos(a)), float(k_mag * np.sin(a))) for a in angles]


def fourier_upsample_2x(img_lr: np.ndarray) -> np.ndarray:
    """频域精确零填充 2 倍上采样 ([H, W] -> [2H, 2W])，保持结构光载波相位零偏移。"""
    h, w = img_lr.shape
    h2, w2 = h * 2, w * 2
    spec_lr = np.fft.fftshift(np.fft.fft2(img_lr))
    spec_hr = np.zeros((h2, w2), dtype=np.complex128)
    y0 = h2 // 2 - h // 2
    x0 = w2 // 2 - w // 2
    spec_hr[y0 : y0 + h, x0 : x0 + w] = spec_lr
    return (np.fft.ifft2(np.fft.ifftshift(spec_hr)).real * 4.0).astype(np.float32)


def simulate_sim_raw_stack(
    hr_obj: np.ndarray,
    cutoff_ratio: float = 0.22,
    modulation: float = 0.85,
    photon_budget: float = 1500.0,
    read_noise_std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """物理正演生成 9 帧原始结构光图像栈 [9, H, W]（hr_obj 尺寸为 [2H, 2W]，取值 [0, 1]）。

    成像方程: I_{θ,φ}(r) = Sample_2x( IFFT( FFT( O(r) * (1 + m*cos(2π k_θ·r + φ)) ) * OTF(k) ) ) + Noise
    """
    if rng is None:
        rng = np.random.default_rng()

    h2, w2 = hr_obj.shape
    if h2 % 2 != 0 or w2 % 2 != 0:
        hr_obj = hr_obj[: (h2 // 2) * 2, : (w2 // 2) * 2]
        h2, w2 = hr_obj.shape

    y_grid, x_grid = np.meshgrid(np.arange(h2, dtype=np.float32), np.arange(w2, dtype=np.float32), indexing="ij")
    otf = build_circular_otf(h2, w2, cutoff_ratio=cutoff_ratio)
    wavevectors = get_sim_wavevectors(cutoff_ratio=cutoff_ratio)
    phases = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]

    raw_frames: list[np.ndarray] = []
    for kx, ky in wavevectors:
        base_phase = 2.0 * np.pi * (kx * x_grid + ky * y_grid)
        for phi in phases:
            # 均值归一化为 1.0 的正弦条纹照明 (1 + m*cos)，保持 9 帧均值与真值能量一致
            pattern = 1.0 + modulation * np.cos(base_phase + phi)
            excited = hr_obj * pattern
            blurred = np.fft.ifft2(np.fft.fft2(excited) * otf).real
            blurred = np.clip(blurred, 0.0, None)

            # 满足奈奎斯特采样 (kc=0.22 < 0.25) 的探测器网格采样 [H, W]，严格对齐零相位原点 (0, 0)
            sensor_img = blurred[::2, ::2]

            if photon_budget > 0:
                noisy = rng.poisson(np.clip(sensor_img, 0.0, None) * photon_budget).astype(np.float32) / photon_budget
            else:
                noisy = sensor_img.astype(np.float32)
            if read_noise_std > 0:
                noisy = noisy + rng.normal(0.0, read_noise_std, size=noisy.shape).astype(np.float32)

            raw_frames.append(np.clip(noisy, 0.0, 2.0).astype(np.float32))

    return np.stack(raw_frames, axis=0)


def compute_widefield_2x(raw_stack: np.ndarray) -> np.ndarray:
    """将 9 帧原始结构光图像取平均得到等效宽场荧光图像（条纹相消），再频域零填充上采样到 [2H, 2W]。"""
    wf_lr = raw_stack.mean(axis=0).astype(np.float32)
    wf_2x = fourier_upsample_2x(wf_lr)
    return np.clip(wf_2x, 0.0, 1.0)


def wiener_sim_reconstruct(
    raw_stack: np.ndarray,
    cutoff_ratio: float = 0.22,
    modulation: float = 0.85,
    wiener_param: float = 0.08,
) -> np.ndarray:
    """经典 Gustafsson 频域相位解调 + 广义维纳滤波 SIM 超分辨率重建 ([9, H, W] -> [2H, 2W])。"""
    if raw_stack.shape[0] != 9:
        raise ValueError(f"标准 2D-SIM 需要 9 帧输入 (3方向x3相位)，当前帧数为: {raw_stack.shape[0]}")

    _, h, w = raw_stack.shape
    h2, w2 = h * 2, w * 2
    y_grid, x_grid = np.meshgrid(np.arange(h2, dtype=np.float32), np.arange(w2, dtype=np.float32), indexing="ij")

    otf = build_circular_otf(h2, w2, cutoff_ratio=cutoff_ratio)
    wavevectors = get_sim_wavevectors(cutoff_ratio=cutoff_ratio)
    phases = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float64)

    # 3x3 谐波混叠矩阵 M 及其逆矩阵 (对应 pattern = 1 + m*cos(2π k·r + φ))
    mix_matrix = np.column_stack(
        [
            np.ones(3, dtype=np.complex128),
            0.5 * modulation * np.exp(1j * phases),
            0.5 * modulation * np.exp(-1j * phases),
        ]
    )
    inv_mix = np.linalg.inv(mix_matrix)

    numerator = np.zeros((h2, w2), dtype=np.complex128)
    denominator = np.zeros((h2, w2), dtype=np.float64)

    upsampled_spectra = [np.fft.fft2(fourier_upsample_2x(raw_stack[i])) for i in range(9)]

    def shift_spectrum_subpixel(spec: np.ndarray, dkx: float, dky: float) -> np.ndarray:
        """利用空域复指数线性相移实现精确亚像素频域平移 F(k - dk)。"""
        spatial = np.fft.ifft2(spec)
        ramp = np.exp(1j * 2.0 * np.pi * (dkx * x_grid + dky * y_grid))
        return np.fft.fft2(spatial * ramp)

    for dir_idx, (kx, ky) in enumerate(wavevectors):
        d0 = upsampled_spectra[dir_idx * 3 + 0]
        d1 = upsampled_spectra[dir_idx * 3 + 1]
        d2 = upsampled_spectra[dir_idx * 3 + 2]
        stacked = np.stack([d0, d1, d2], axis=0)

        # 解调出 C_0(k)=OTF(k)O(k), C_+1(k)=OTF(k)O(k - k_θ), C_-1(k)=OTF(k)O(k + k_θ)
        unmixed = np.tensordot(inv_mix, stacked, axes=([1], [0]))
        c0, c_plus, c_minus = unmixed[0], unmixed[1], unmixed[2]

        numerator += np.conj(otf) * c0
        denominator += np.abs(otf) ** 2

        # C_+1(k + k_θ) = OTF(k + k_θ) * O(k)，对应 dk = (-kx, -ky)
        c_plus_shifted = shift_spectrum_subpixel(c_plus, -kx, -ky)
        otf_plus = np.abs(shift_spectrum_subpixel(otf, -kx, -ky))
        numerator += otf_plus * c_plus_shifted
        denominator += otf_plus ** 2

        # C_-1(k - k_θ) = OTF(k - k_θ) * O(k)，对应 dk = (+kx, +ky)
        c_minus_shifted = shift_spectrum_subpixel(c_minus, kx, ky)
        otf_minus = np.abs(shift_spectrum_subpixel(otf, kx, ky))
        numerator += otf_minus * c_minus_shifted
        denominator += otf_minus ** 2

    # 三角切趾函数 (Apodization) 保持物理直流增益 A(0) = 1.0，平滑扩展至 ~2 * cutoff_ratio
    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    fkx, fky = np.meshgrid(fx, fy)
    freq_radius = np.sqrt(fkx ** 2 + fky ** 2)
    max_sim_cutoff = cutoff_ratio * 1.9
    apod = np.clip(1.0 - 0.5 * (freq_radius / max(max_sim_cutoff, 1e-6)), 0.0, 1.0)
    apod[freq_radius > max_sim_cutoff] = 0.0

    recon_spec = (numerator / (denominator + wiener_param ** 2)) * apod
    recon_img = np.fft.ifft2(recon_spec).real.astype(np.float32)
    return np.clip(recon_img, 0.0, 1.0)


def generate_synthetic_phantom(size: int = 256, seed: int = 42) -> np.ndarray:
    """生成用于算法自检的亚衍射荧光微管/双线环状仿真标本 ([size, size], [0, 1])。"""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size), dtype=np.float32)

    # 密集平行亚衍射细丝对（宽场无法分辨、SIM 可清晰分开）
    center = size // 2
    for offset in (-50, 0, 50):
        y0 = center + offset
        cv2.line(canvas, (24, y0 - 2), (size - 24, y0 - 2), 0.95, 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (24, y0 + 2), (size - 24, y0 + 2), 0.95, 1, lineType=cv2.LINE_AA)

    # 随机弯曲微管丝与囊泡环
    for _ in range(14):
        pts = []
        x, y = rng.uniform(16, size - 16), rng.uniform(16, size - 16)
        angle = rng.uniform(0, 2 * np.pi)
        for _ in range(12):
            pts.append([int(round(x)), int(round(y))])
            angle += rng.normal(0.0, 0.35)
            x = np.clip(x + 14 * np.cos(angle), 8, size - 8)
            y = np.clip(y + 14 * np.sin(angle), 8, size - 8)
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_arr], isClosed=False, color=float(rng.uniform(0.6, 1.0)), thickness=1, lineType=cv2.LINE_AA)

    for _ in range(8):
        cx, cy = int(rng.integers(28, size - 28)), int(rng.integers(28, size - 28))
        rad = int(rng.integers(4, 10))
        cv2.circle(canvas, (cx, cy), rad, float(rng.uniform(0.7, 1.0)), 1, lineType=cv2.LINE_AA)

    return np.clip(canvas, 0.0, 1.0)


def load_grayscale_2d(path: Path) -> np.ndarray:
    """读取 8-bit/16-bit 显微或普通图像并归一化为单通道 float32 [H, W] ([0, 1])。"""
    arr = skio.imread(str(path))
    if arr.ndim == 3:
        # 若为 RGB/RGBA 图像，转为单通道灰度；若为 [C, H, W] 且 C<=4 同样处理
        if arr.shape[-1] in (3, 4):
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
        else:
            arr = arr.mean(axis=0)
    arr = arr.astype(np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin + 1e-8:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr


def load_raw_sim_stack(path: Path, expected_frames: int = 9) -> np.ndarray:
    """读取多帧原始结构光 TIFF 栈 [9, H, W]，并归一化到 [0, 1]。"""
    arr = skio.imread(str(path))
    if arr.ndim == 3 and arr.shape[0] != expected_frames and arr.shape[-1] == expected_frames:
        arr = np.transpose(arr, (2, 0, 1))
    if arr.ndim != 3 or arr.shape[0] != expected_frames:
        raise ValueError(
            f"原始 SIM 栈 {path.name} 维度应为 [{expected_frames}, H, W]，实际为 {arr.shape}。"
        )
    arr = arr.astype(np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin + 1e-8:
        arr = (arr - vmin) / (vmax - vmin)
    return np.clip(arr, 0.0, 1.0)


def discover_sim_samples(split_dir: Path) -> list[tuple[Path | None, Path]]:
    """扫描 datasets/Task3/{train,val} 数据集，返回 [(raw_path_or_None, gt_path), ...]。

    支持两种放置方式：
    1) 配对真实 SIM 数据：split_dir/raw/<name>.tif 与 split_dir/gt/<name>.tif 同名配对；
    2) 单端真值仿真模式：仅在 split_dir/gt/ (或直接放在 split_dir/) 放入高清图，raw_path 为 None，训练/测试时按光学物理方程自动生成 9 帧条纹图。
    """
    raw_dir = split_dir / "raw"
    gt_dir = split_dir / "gt"

    gt_files = (
        sorted(p for p in gt_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS)
        if gt_dir.exists()
        else []
    )
    if not gt_files and split_dir.exists():
        gt_files = sorted(
            p for p in split_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS
        )

    raw_map: dict[str, Path] = {}
    if raw_dir.exists():
        for p in raw_dir.iterdir():
            if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS:
                raw_map[p.stem] = p

    samples: list[tuple[Path | None, Path]] = []
    for gt_path in gt_files:
        samples.append((raw_map.get(gt_path.stem), gt_path))
    return samples
