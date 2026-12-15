# Task4 数据集零拷贝构建与物理退化压力测试集生成脚本
# 遵循 AGENTS.md 第 3.1 条严格分区规范：Task4 训练/测试脚本在运行期只读取 datasets/Task4/。
# 本一次性准备脚本负责：
# 1. 将 datasets/Task3/{train,val}/{raw,gt} 通过 NTFS 硬链接 (os.link) 同步至 datasets/Task4/{train,val}（零额外磁盘占用）；
# 2. 基于独立验证细胞 (val, 16 组) 构建四组对标 Articles/ 文献的受控压力测试集 datasets/Task4/val_stress/：
#    - snr_low:            混合泊松散粒噪声 (120 photons) + 高斯读出噪声 (0.025) + 离焦背景雾霾 (0.04)  [对标 Sparse-SIM]
#    - snr_very_low:       极低光子预算 (45 photons)    + 高斯读出噪声 (0.050) + 离焦背景雾霾 (0.08)  [对标 Hessian-SIM]
#    - mie_scattering:     空间非均匀米氏散射条纹畸变 S(x,y) + 帧间 ±6% 扫描激光功率漂移 + 读出噪声   [对标 DL-sLSSIM & mP-SIM]
#    - zernike_aberration: Noll P={4,5,6} 复合离焦/正交像散波前畸变 (RMS 0.15~0.22λ) + 条纹相位抖动 + 泊松高斯噪声 [对标 PG-SIM 2026]

import argparse
import math
import os
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
import tifffile

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.physics_priors import (
    NOLL_ZERNIKE_LOW_ORDER,
    apply_zernike_aberration_to_sim_stack,
    sample_zernike_coeffs_waves,
)
TASK3_DATA_DIR = PROJECT_ROOT / "datasets" / "Task3"
TASK4_DATA_DIR = PROJECT_ROOT / "datasets" / "Task4"
SUPPORTED_TIF_EXTS = {".tif", ".tiff"}


def link_or_copy_file(src: Path, dst: Path, overwrite: bool = False) -> str:
    """优先使用 NTFS 硬链接同步文件（零额外空间）；跨卷或失败时自动回退至 copy2。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not overwrite:
            return "skipped"
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlinked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def sync_split(src_split: Path, dst_split: Path, overwrite: bool = False) -> tuple[int, int]:
    """同步单个 split/{raw,gt} 目录，返回 (raw_count, gt_count)。"""
    counts = []
    for sub in ("raw", "gt"):
        s_dir = src_split / sub
        d_dir = dst_split / sub
        d_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        if s_dir.exists():
            for p in sorted(s_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in SUPPORTED_TIF_EXTS:
                    link_or_copy_file(p, d_dir / p.name, overwrite=overwrite)
                    n += 1
        counts.append(n)
    return counts[0], counts[1]


def _normalize_stack_01(arr: np.ndarray) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    vmin, vmax = float(arr_f.min()), float(arr_f.max())
    if vmax > vmin + 1e-8:
        return np.clip((arr_f - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.zeros_like(arr_f, dtype=np.float32)


def _to_uint16(stack_01: np.ndarray) -> np.ndarray:
    return np.round(np.clip(stack_01, 0.0, 1.0) * 65535.0).astype(np.uint16)


def synthesize_low_snr_stack(
    raw_01: np.ndarray,
    photon_budget: float,
    read_noise_std: float,
    haze_amp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """模拟低光子预算泊松散粒噪声 + sCMOS/PMT 高斯读出噪声 + 大核离焦荧光雾霾底座 b(x)。"""
    wf_mean = raw_01.mean(axis=0)
    haze_base = cv2.GaussianBlur(wf_mean, (49, 49), sigmaX=18.0, sigmaY=18.0)
    if float(haze_base.max()) > 1e-6:
        haze_base = haze_base / float(haze_base.max())

    signal_with_haze = np.clip(raw_01 * (1.0 - 0.5 * haze_amp) + haze_amp * haze_base[None, ...], 0.0, 1.0)
    poisson_noisy = rng.poisson(signal_with_haze * photon_budget).astype(np.float32) / max(photon_budget, 1.0)
    gauss_noise = rng.normal(0.0, read_noise_std, size=raw_01.shape).astype(np.float32)
    out = np.clip(poisson_noisy + gauss_noise, 0.0, 1.0)
    return _normalize_stack_01(out)


def synthesize_mie_scattering_stack(
    raw_01: np.ndarray,
    rng: np.random.Generator,
    modulation_distortion: float = 0.42,
    frame_drift_amp: float = 0.06,
    read_noise_std: float = 0.020,
) -> np.ndarray:
    """对标 DL-sLSSIM (Optics Express 2026 Eq. 4-5) 与 mP-SIM (Engineering 2022 §2.3)：
    模拟亚波长/近波长形貌引发的空间非均匀米氏散射条纹调制场 S(x,y) 以及逐帧扫描功率漂移。
    """
    n_frames, h, w = raw_01.shape
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    # 构造平滑空间变化的米氏散射与孔径收集效率耦合场 S(x,y)
    s_field = (
        1.0
        + modulation_distortion
        * (
            0.65 * np.sin(2.0 * np.pi * (1.7 * xx + 0.8 * yy) + float(p1))
            + 0.35 * np.cos(2.0 * np.pi * (0.9 * xx - 2.1 * yy) + float(p2))
        )
    ).astype(np.float32)
    s_field = np.clip(s_field, 0.52, 1.48)

    # 局部镜面反射泄漏低频光斑干扰 (DL-sLSSIM Section 2.2 偏振退化残余泄漏)
    leak_bg = 0.035 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.2 * xx - 1.1 * yy) + float(p3))).astype(np.float32)

    dc = raw_01.mean(axis=0, keepdims=True)
    ac_fringes = raw_01 - dc
    # 非均匀散射场对交流结构光条纹调制度产生强烈空间畸变
    distorted = dc * (0.85 + 0.15 * s_field[None, ...]) + ac_fringes * s_field[None, ...] + leak_bg[None, ...]

    # 模拟慢速振镜点扫描过程中的帧间激光能量波动与光漂白衰减 (mP-SIM Step ①)
    frame_gains = (1.0 + rng.uniform(-frame_drift_amp, frame_drift_amp, size=(n_frames, 1, 1))).astype(np.float32)
    bleach_trend = np.linspace(1.0, 0.94, n_frames, dtype=np.float32).reshape((n_frames, 1, 1))
    distorted = distorted * frame_gains * bleach_trend

    noisy = distorted + rng.normal(0.0, read_noise_std, size=raw_01.shape).astype(np.float32)
    return _normalize_stack_01(np.clip(noisy, 0.0, 1.2))


def synthesize_zernike_aberration_stack(
    raw_01: np.ndarray,
    rng: np.random.Generator,
    rms_min_waves: float = 0.15,
    rms_max_waves: float = 0.22,
    otf_cutoff_lr: float = 0.46,
    phase_jitter_deg: float = 8.0,
    photon_budget: float = 600.0,
    read_noise_std: float = 0.010,
) -> np.ndarray:
    """对标 PG-SIM (Optics and Lasers in Engineering 204, 109850, 2026 §2.1 & §3.4-3.6)：
    在 1x 探测器网格 (f_{c,LR} = 0.46 cycles/px, 对应 2x HR 网格 0.23 cycles/px) 上注入：
    1) Noll P={4,5,6} (离焦 + 45°/0° 正交像散) 复合波前误差 RMS ∈ [0.15λ, 0.22λ] (超出训练期 <=0.10λ 分布以检验 OOD 泛化)；
    2) 样品倾斜/折射率失配导致的载波相位抖动 (σ_φ = 8°)；
    3) 匹配文献 §3.5 基准的泊松散粒噪声 (600 photons) + 高斯读出噪声 (σ = 0.010)。
    """
    rms_lo = max(0.0, float(min(rms_min_waves, rms_max_waves)))
    rms_hi = max(rms_lo, float(max(rms_min_waves, rms_max_waves)))
    rms_waves = float(rng.uniform(rms_lo, rms_hi))
    coeffs = sample_zernike_coeffs_waves(rms_waves, modes=NOLL_ZERNIKE_LOW_ORDER, rng=rng)

    aberrated = apply_zernike_aberration_to_sim_stack(
        raw_01,
        coeffs_waves=coeffs,
        otf_cutoff=otf_cutoff_lr,
        pad_px=24,
        phase_jitter_std_rad=math.radians(float(phase_jitter_deg)),
        rng=rng,
    )

    if photon_budget > 0:
        aberrated = rng.poisson(np.clip(aberrated, 0.0, 1.0) * photon_budget).astype(np.float32) / photon_budget
    if read_noise_std > 0:
        aberrated = aberrated + rng.normal(0.0, read_noise_std, size=raw_01.shape).astype(np.float32)
    return _normalize_stack_01(np.clip(aberrated, 0.0, 1.0))


def build_stress_subsets(
    val_dir: Path,
    stress_root: Path,
    seed: int = 2026,
    overwrite: bool = False,
    zernike_rms_min: float = 0.15,
    zernike_rms_max: float = 0.22,
) -> dict[str, int]:
    """从 datasets/Task4/val 构建四组独立细胞压力测试子集。"""
    val_raw_dir = val_dir / "raw"
    val_gt_dir = val_dir / "gt"
    gt_files = sorted(p for p in val_gt_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_TIF_EXTS)

    configs = {
        "snr_low": lambda raw, rng: synthesize_low_snr_stack(
            raw, photon_budget=120.0, read_noise_std=0.025, haze_amp=0.04, rng=rng
        ),
        "snr_very_low": lambda raw, rng: synthesize_low_snr_stack(
            raw, photon_budget=45.0, read_noise_std=0.050, haze_amp=0.08, rng=rng
        ),
        "mie_scattering": lambda raw, rng: synthesize_mie_scattering_stack(raw, rng=rng),
        "zernike_aberration": lambda raw, rng: synthesize_zernike_aberration_stack(
            raw,
            rng=rng,
            rms_min_waves=zernike_rms_min,
            rms_max_waves=zernike_rms_max,
        ),
    }

    summary: dict[str, int] = {k: 0 for k in configs}
    for split_idx, (subset_name, transform_fn) in enumerate(configs.items()):
        sub_raw_dir = stress_root / subset_name / "raw"
        sub_gt_dir = stress_root / subset_name / "gt"
        sub_raw_dir.mkdir(parents=True, exist_ok=True)
        sub_gt_dir.mkdir(parents=True, exist_ok=True)

        for sample_idx, gt_path in enumerate(gt_files):
            raw_path = val_raw_dir / gt_path.name
            if not raw_path.exists():
                continue
            link_or_copy_file(gt_path, sub_gt_dir / gt_path.name, overwrite=overwrite)
            dst_raw = sub_raw_dir / raw_path.name
            if dst_raw.exists() and not overwrite:
                summary[subset_name] += 1
                continue

            raw_arr = tifffile.imread(str(raw_path))
            if raw_arr.ndim == 3 and raw_arr.shape[0] != 9 and raw_arr.shape[-1] == 9:
                raw_arr = np.transpose(raw_arr, (2, 0, 1))
            raw_01 = _normalize_stack_01(raw_arr)

            local_rng = np.random.default_rng(seed + split_idx * 1000 + sample_idx)
            degraded_01 = transform_fn(raw_01, local_rng)
            tifffile.imwrite(str(dst_raw), _to_uint16(degraded_01))
            summary[subset_name] += 1

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare datasets/Task4 via NTFS hardlinks + physical stress subsets")
    parser.add_argument("--overwrite", action="store_true", help="重新覆盖已存在的硬链接与压力测试集文件")
    parser.add_argument("--seed", type=int, default=2026, help="压力测试集噪声与散射场随机种子 (默认 2026)")
    parser.add_argument("--zernike-rms-min", type=float, default=0.15, help="Zernike 压力集最小波前误差 RMS (单位 λ, 默认 0.15)")
    parser.add_argument("--zernike-rms-max", type=float, default=0.22, help="Zernike 压力集最大波前误差 RMS (单位 λ, 默认 0.22)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (TASK3_DATA_DIR / "train" / "gt").exists():
        raise FileNotFoundError(
            f"未找到上游基础数据集 {TASK3_DATA_DIR}，请确认 datasets/Task3/train 与 val 已就绪。"
        )

    tr_raw, tr_gt = sync_split(TASK3_DATA_DIR / "train", TASK4_DATA_DIR / "train", overwrite=args.overwrite)
    va_raw, va_gt = sync_split(TASK3_DATA_DIR / "val", TASK4_DATA_DIR / "val", overwrite=args.overwrite)

    stress_counts = build_stress_subsets(
        val_dir=TASK4_DATA_DIR / "val",
        stress_root=TASK4_DATA_DIR / "val_stress",
        seed=args.seed,
        overwrite=args.overwrite,
        zernike_rms_min=args.zernike_rms_min,
        zernike_rms_max=args.zernike_rms_max,
    )

    print("=" * 68)
    print(f"[Task4 Dataset Ready] Root: {TASK4_DATA_DIR}")
    print(f"  1) train (NTFS hardlink) : raw={tr_raw} | gt={tr_gt}")
    print(f"  2) val   (NTFS hardlink) : raw={va_raw} | gt={va_gt}")
    for k, v in stress_counts.items():
        print(f"  3) val_stress/{k:<18}: {v} pairs (16-bit raw TIFF + hardlinked GT)")
    print("=" * 68)


if __name__ == "__main__":
    main()
