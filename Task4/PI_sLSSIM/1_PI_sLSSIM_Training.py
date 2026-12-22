# Task4 - PI-sLSSIM - 1: 物理约束散射/扫描结构光共聚焦超分辨率训练脚本 (scale=1)
# 融合文献:
# - Du & Shao et al., Optics Express 34(11), 2026 (DL-sLSSIM)
# - Wang & Shao et al., Engineering 16, 2022 (mP-SIM 帧间能量均衡)
# - Huang et al., Nature Biotechnology 36, 2018 (Hessian-SIM 二阶连续性先验)
# - Zhao et al., Nature Biotechnology 40, 2022 (Sparse-SIM 低频雾霾分离 + 重加权稀疏 + 非负约束 + SQUIRREL 回卷校验)
#
# 严格工程规范 (AGENTS.md):
# 1. 仅读取 datasets/Task4/{train,val}；
# 2. 权重带时间戳保存至 model/Task4/PI_sLSSIM/pi_slssim_<variant>_YYYYMMDD_HHMMSS.pth；
# 3. 输出目录 output/Task4/PI_sLSSIM/1_PI_sLSSIM_Training/ 仅保存 training_loss_curve.png 与 *_comparison.png；
# 4. 实验超参数、物理损失权重与六维光学指标自动写入 db/sim_experiments.db。

import argparse
import hashlib
from datetime import datetime
from functools import lru_cache
import math
from pathlib import Path
import random
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.PI_sLSSIM import phase_controls as controls
from Task4.optical_metrics import (
    compute_double_peak_dip_ratio,
    compute_squirrel_rse_and_r2,
    evaluate_profiles_fwhm,
    find_representative_filament_profiles,
    save_physics_informed_comparison,
)
from Task4.physics_priors import (
    NOLL_ZERNIKE_LOW_ORDER,
    PhysicsInformedSIMLoss,
    apply_zernike_aberration_to_sim_stack,
    sample_zernike_coeffs_waves,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    VALID_INPUT_MODES,
    align_raw_stack_to_size,
    build_pi_slssim_input,
    compute_confocal_equiv,
    discover_task4_samples,
    generate_confocal_psf,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)
from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=32)
def cached_load_gt(path_str: str) -> np.ndarray:
    return load_grayscale_2d(Path(path_str))


@lru_cache(maxsize=16)
def cached_load_raw(path_str: str) -> np.ndarray:
    return load_raw_sim_stack(Path(path_str), expected_frames=9)


class PIsLSSIMPatchDataset(Dataset):
    """Task4 物理约束 DL-sLSSIM Patch 数据集 (仅读取 datasets/Task4/train)。"""

    def __init__(
        self,
        samples: list[tuple[Path, Path]],
        patch_size: int = 128,
        samples_per_epoch: int = 512,
        psf_sigma_px: float = 2.0,
        input_mode: str = "full9",
        frame_equalize: bool = False,
        online_stress_prob: float = 0.10,
        zernike_aug_prob: float = 0.15,
        zernike_max_rms: float = 0.10,
    ):
        super().__init__()
        if not samples:
            raise ValueError("Task4 训练样本列表不能为空，请先运行 Task4/prepare_task4_dataset.py。")
        self.samples = samples
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.psf_sigma_px = psf_sigma_px
        self.input_mode = input_mode
        self.frame_equalize = frame_equalize
        self.online_stress_prob = float(online_stress_prob)
        self.zernike_aug_prob = float(zernike_aug_prob)
        self.zernike_max_rms = max(0.0, float(zernike_max_rms))
        self.stress_difficulty = 1.0
        self.psf_patch = generate_confocal_psf(patch_size, patch_size, sigma_px=psf_sigma_px)

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _augment_zernike_aberration(
        raw_patch: np.ndarray,
        max_rms_waves: float = 0.10,
        difficulty: float = 1.0,
    ) -> np.ndarray:
        """训练期在线 Zernike 瞳面波前像差增强 (对标 PG-SIM Opt. Lasers Eng. 2026 §2.1 & §3.6 Table 5-6)：
        在 2x HR Patch 网格 (f_{c,HR} = 0.23 cycles/px) 上按课程难度注入 Noll P={4,5,6} (离焦 + 45°/0° 正交像散)
        及轻微载波相位抖动；严格直流辐射能量守恒，不做局部 min-max 重拉伸。
        """
        diff = float(np.clip(difficulty, 0.1, 1.0))
        rms_hi = max(0.015, float(max_rms_waves) * diff)
        rms_lo = min(0.015, 0.5 * rms_hi)
        rms_waves = random.uniform(rms_lo, rms_hi)
        coeffs = sample_zernike_coeffs_waves(rms_waves, modes=NOLL_ZERNIKE_LOW_ORDER)

        phase_jitter_rad = math.radians(random.uniform(0.0, 5.0 * diff))
        out = apply_zernike_aberration_to_sim_stack(
            raw_patch,
            coeffs_waves=coeffs,
            otf_cutoff=0.23,
            pad_px=16,
            phase_jitter_std_rad=phase_jitter_rad,
        )
        patch_peak = max(float(raw_patch.max()), 0.15)
        sigma_read = random.uniform(0.001, 0.004 * diff) * patch_peak
        out = out + np.random.normal(0.0, sigma_read, size=out.shape).astype(np.float32)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _augment_physical_stress(raw_patch: np.ndarray, difficulty: float = 1.0) -> np.ndarray:
        """训练期有界物理采集成像退化增强 (融合 Pg-SIM Fig. 2 / Tables 1-2 与 DL-sLSSIM)：
        随三阶段课程难度系数 s^(diff) ∈ (0, 1] 渐进注入：
        1) 泊松-高斯低剂量散粒/读出噪声；
        2) 单调光漂白帧间衰减 (均值归一化为 1.0 锚定辐射度) + 外部正弦条纹干扰；
        3) 空间缓慢变化的米氏散射调制度衰减/畸变。
        严禁对局部 Patch 做 min-max 重拉伸，严格保持全局亮度比例。
        """
        diff = float(np.clip(difficulty, 0.1, 1.0))
        out = raw_patch.copy()
        n_frames, h, w = out.shape
        patch_peak = max(float(out.max()), 0.15)
        mode_roll = random.random()

        if mode_roll < 0.40:
            # 1) 泊松-高斯低剂量传感器噪声 + 平滑离焦荧光雾霾底座 (对标 Sparse-SIM / Hessian-SIM)
            wf_mean = out.mean(axis=0)
            haze_base = cv2.GaussianBlur(wf_mean, (31, 31), sigmaX=10.0, sigmaY=10.0)
            h_max = float(haze_base.max())
            if h_max > 1e-6:
                haze_base = haze_base / h_max
            haze_amp = random.uniform(0.008, 0.055 * diff) * patch_peak
            out = np.clip(out * (1.0 - 0.35 * haze_amp) + haze_amp * haze_base[None, ...], 0.0, 1.0)

            photons = random.uniform(260.0 - 170.0 * diff, 340.0 - 120.0 * diff)
            sigma = random.uniform(0.004, 0.008 + 0.026 * diff) * patch_peak
            out = np.random.poisson(np.clip(out, 0.0, 1.0) * photons).astype(np.float32) / photons
            out = out + np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        elif mode_roll < 0.72:
            # 2) 单调光漂白衰减 + 残余条纹干扰 (Pg-SIM Table 2 & Fig. 2g)
            bleach_ratio = random.uniform(0.05, 0.35 * diff)
            decay = np.linspace(1.0, 1.0 - bleach_ratio, n_frames, dtype=np.float32)
            decay = (decay / max(float(decay.mean()), 1e-6)).reshape(n_frames, 1, 1)
            out = out * decay

            xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, None, :]
            a_stripe = random.uniform(0.005, 0.030 * diff) * patch_peak
            freq_s = random.uniform(3.0, 9.0)
            ph_s = random.uniform(0.0, 6.28)
            out = out + a_stripe * np.sin(2.0 * np.pi * freq_s * xx + ph_s).astype(np.float32)
        else:
            # 3) 空间非均匀调制度衰减 / 米氏散射畸变 (Pg-SIM Δm & DL-sLSSIM S(x,y))
            yy, xx = np.meshgrid(
                np.linspace(0.0, 1.0, h, dtype=np.float32),
                np.linspace(0.0, 1.0, w, dtype=np.float32),
                indexing="ij",
            )
            amp = random.uniform(0.08, 0.28 * diff)
            mod_drop = 1.0 - random.uniform(0.0, 0.22 * diff)
            ph = random.uniform(0.0, 6.28)
            s_xy = mod_drop * (1.0 + amp * np.sin(2.0 * np.pi * (xx + yy) + ph))
            dc = out.mean(axis=0, keepdims=True)
            out = dc + (out - dc) * s_xy[None, ...]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    return_carriers = False
    phase_config = None

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        # 使用随机均匀采样，避免 samples_per_epoch < len(samples) 时因按字母排序只采到前段 CCPs 样本
        raw_path, gt_path = random.choice(self.samples)
        gt = cached_load_gt(str(gt_path))
        raw = cached_load_raw(str(raw_path))

        h_gt, w_gt = gt.shape
        _, h_raw, w_raw = raw.shape
        p = min(self.patch_size, h_gt, w_gt)

        # P0-2 & 前景重采样优化：
        # 1) 85% 概率对稀疏图执行最多 4 次前景过滤采样（避免 CCPs 频繁切到全黑背景空块），保留 15% 自然暗块维持抑噪；
        # 2) 2x 网格先在 LR 网格采整数坐标再精确 x2 映射至 HR 真值，配合 2px Halo 插值实现 0.000 px 零偏移对齐。
        use_fg_filter = random.random() < 0.85
        max_tries = 4 if use_fg_filter else 1

        if h_raw == h_gt and w_raw == w_gt:
            best_coords = (0, 0)
            best_mean = -1.0
            for _ in range(max_tries):
                cand_top = random.randint(0, max(0, h_gt - p))
                cand_left = random.randint(0, max(0, w_gt - p))
                cand_mean = float(gt[cand_top : cand_top + p, cand_left : cand_left + p].mean())
                if cand_mean > best_mean:
                    best_mean = cand_mean
                    best_coords = (cand_top, cand_left)
                if cand_mean >= 0.002:
                    break
            top, left = best_coords
            gt_patch = gt[top : top + p, left : left + p]
            raw_patch = raw[:, top : top + p, left : left + p]
        elif h_gt == 2 * h_raw and w_gt == 2 * w_raw:
            p = max(4, (p // 2) * 2)
            r_h, r_w = p // 2, p // 2
            best_lr = (0, 0)
            best_mean = -1.0
            for _ in range(max_tries):
                cand_rt = random.randint(0, max(0, h_raw - r_h))
                cand_rl = random.randint(0, max(0, w_raw - r_w))
                cand_mean = float(gt[cand_rt * 2 : cand_rt * 2 + p, cand_rl * 2 : cand_rl * 2 + p].mean())
                if cand_mean > best_mean:
                    best_mean = cand_mean
                    best_lr = (cand_rt, cand_rl)
                if cand_mean >= 0.002:
                    break
            r_top, r_left = best_lr
            top, left = r_top * 2, r_left * 2
            gt_patch = gt[top : top + p, left : left + p]

            pad_t = min(2, r_top)
            pad_b = min(2, h_raw - (r_top + r_h))
            pad_l = min(2, r_left)
            pad_r = min(2, w_raw - (r_left + r_w))
            raw_halo = raw[:, r_top - pad_t : r_top + r_h + pad_b, r_left - pad_l : r_left + r_w + pad_r]
            up_h = (r_h + pad_t + pad_b) * 2
            up_w = (r_w + pad_l + pad_r) * 2
            raw_halo_up = align_raw_stack_to_size(raw_halo, up_h, up_w)
            raw_patch = raw_halo_up[:, pad_t * 2 : pad_t * 2 + p, pad_l * 2 : pad_l * 2 + p]
        else:
            sy, sx = h_raw / float(h_gt), w_raw / float(w_gt)
            r_h = max(2, int(round(p * sy)))
            r_w = max(2, int(round(p * sx)))
            best_pair = (0, 0, 0, 0)
            best_mean = -1.0
            for _ in range(max_tries):
                cand_rt = random.randint(0, max(0, h_raw - r_h))
                cand_rl = random.randint(0, max(0, w_raw - r_w))
                cand_t = min(int(round(cand_rt / max(sy, 1e-6))), max(0, h_gt - p))
                cand_l = min(int(round(cand_rl / max(sx, 1e-6))), max(0, w_gt - p))
                cand_mean = float(gt[cand_t : cand_t + p, cand_l : cand_l + p].mean())
                if cand_mean > best_mean:
                    best_mean = cand_mean
                    best_pair = (cand_rt, cand_rl, cand_t, cand_l)
                if cand_mean >= 0.002:
                    break
            r_top, r_left, top, left = best_pair
            gt_patch = gt[top : top + p, left : left + p]
            raw_crop = raw[:, r_top : r_top + r_h, r_left : r_left + r_w]
            raw_patch = align_raw_stack_to_size(raw_crop, p, p)

        if p != self.patch_size:
            raw_patch = align_raw_stack_to_size(raw_patch, self.patch_size, self.patch_size)
            gt_patch = align_raw_stack_to_size(gt_patch[None, ...], self.patch_size, self.patch_size)[0]

        # 按物理成像链路先后顺序注入：(1) 光瞳 Zernike 波前像差 -> (2) 探测器散粒/读出噪声与漂白散射扰动
        eff_za_prob = self.zernike_aug_prob * self.stress_difficulty
        if eff_za_prob > 0 and self.zernike_max_rms > 0 and random.random() < eff_za_prob:
            raw_patch = self._augment_zernike_aberration(
                raw_patch,
                max_rms_waves=self.zernike_max_rms,
                difficulty=self.stress_difficulty,
            )

        eff_stress_prob = self.online_stress_prob * self.stress_difficulty
        if eff_stress_prob > 0 and random.random() < eff_stress_prob:
            raw_patch = self._augment_physical_stress(raw_patch, difficulty=self.stress_difficulty)

        # 物理对称几何增强：仅做水平/垂直翻转（组合即包含 180° 旋转），移除会打乱 SIM 载波方向槽位的 90°/270° 旋转
        flip_x = random.random() < 0.5
        if flip_x:
            raw_patch = raw_patch[:, :, ::-1].copy()
            gt_patch = gt_patch[:, ::-1].copy()
        flip_y = random.random() < 0.5
        if flip_y:
            raw_patch = raw_patch[:, ::-1, :].copy()
            gt_patch = gt_patch[::-1, :].copy()

        # 同方向组内三相循环移位增强 (0, 2pi/3, 4pi/3 循环置换为 3 相 SIM 的严格物理对称性)
        if self.input_mode == "full9" and raw_patch.shape[0] == 9:
            raw_patch = raw_patch.copy()
            for g in range(3):
                shift = random.randint(0, 2)
                if shift > 0:
                    raw_patch[g * 3 : (g + 1) * 3] = np.roll(raw_patch[g * 3 : (g + 1) * 3], shift=shift, axis=0)

        inp = build_pi_slssim_input(
            raw_patch,
            psf_map=self.psf_patch,
            psf_sigma_px=self.psf_sigma_px,
            input_mode=self.input_mode,
            frame_equalize=self.frame_equalize,
        )
        pair = (
            torch.from_numpy(inp).float(),
            torch.from_numpy(gt_patch[None, ...].astype(np.float32, copy=False)),
        )
        if self.phase_config is not None:
            from Task4.pupil_fit import measurement
            return (*pair, *measurement(raw_path,self.phase_config,top,left,p,flip_x,flip_y))
        if not self.return_carriers:
            return pair
        # Median DC/sideband correlations on BioSR train level_08 only.
        axes = {"CCPs": [(16, 181), (148, -104), (165, 77)],
                "Microtubules": [(16, 176), (144, -102), (160, 75)]}
        k = torch.tensor(axes[gt_path.name.split("_")[0]], dtype=torch.float32)
        k[:, 0] *= (-1 if flip_x else 1) / w_gt
        k[:, 1] *= (-1 if flip_y else 1) / h_gt
        return (*pair, k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task4 Physics-Informed DL-sLSSIM (RCAN, scale=1) 训练脚本")
    parser.add_argument("--variant-tag", type=str, default="pi_full", help="消融实验标签 (如 l1_only, dl_confocal, l1_fft, l1_fft_hess, pi_full)")
    parser.add_argument("--input-mode", type=str, default="full9", choices=VALID_INPUT_MODES, help="输入帧消融模式 (默认 full9)")
    parser.add_argument("--frame-equalize", action="store_true", help="开启帧间比例能量均衡 (针对激光漂移扫描数据时启用，默认关闭)")
    parser.add_argument("--online-stress-prob", type=float, default=0.15, help="Stage 3 满难度下的在线光度/散射退化增强概率上限 (默认 0.15)")
    parser.add_argument("--zernike-aug-prob", type=float, default=0.15, help="Stage 3 满难度下的在线 Zernike 瞳面像差增强概率上限 (默认 0.15，设 0 做 No-ZA 消融)")
    parser.add_argument("--zernike-max-rms", type=float, default=0.10, help="训练期 Zernike 像差 P={4,5,6} 最大波前误差 RMS (单位 λ，默认 0.10)")
    parser.add_argument("--no-curriculum", action="store_true", help="关闭 Pg-SIM 三阶段物理课程热身调度 (从第 1 轮即开启满权重)")

    # 物理引导约束权重参数（融合 Pg-SIM + Hessian-SIM + Sparse-SIM，支持独立开关做严格控制变量消融）
    parser.add_argument("--lambda-l1", type=float, default=1.0, help="图像域主重建权重 (默认 1.0)")
    parser.add_argument("--fg-weight", type=float, default=2.0, help="前景感知强度权重 (1 + fg_weight * Y_gt，默认 2.0，纯 L1 基线设 0)")
    parser.add_argument("--no-charbonnier", action="store_true", help="关闭平滑 Charbonnier 惩罚并退回传统折线 L1")
    parser.add_argument("--lambda-grad", type=float, default=0.15, help="一阶边缘梯度对齐权重 L_grad (Pg-SIM Eq. 8，默认 0.15)")
    parser.add_argument("--lambda-fft", type=float, default=0.05, help="SIM 通带感知傅里叶幅度谱权重 (Pg-SIM Eq. 11，默认 0.05)")
    parser.add_argument("--lambda-hess", type=float, default=0.0005, help="二阶中心对称 Hessian 连续性先验权重 (默认 0.0005)")
    parser.add_argument("--lambda-sparse", type=float, default=0.001, help="平方衰减纯背景门控稀疏权重 (默认 0.001)")
    parser.add_argument("--lambda-nonneg", type=float, default=0.02, help="荧光/散射非负物理约束权重 (默认 0.02)")
    parser.add_argument("--lambda-fwd", type=float, default=0.08, help="干净 9 帧 SIM 测量域正演投影一致性权重 L_phys (Pg-SIM Eq. 9，默认 0.08)")

    # 网络与优化器超参数（默认与 Task3 DL-sLSSIM 严格一致）
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数 (默认 60)")
    parser.add_argument("--batch-size", type=int, default=8, help="批大小 (默认 8)")
    parser.add_argument("--patch-size", type=int, default=128, help="训练 Patch 尺寸 (默认 128)")
    parser.add_argument("--samples-per-epoch", type=int, default=512, help="每轮随机采样 Patch 数 (默认 512)")
    parser.add_argument("--lr", type=float, default=1e-4, help="初始学习率 (默认 1e-4)")
    parser.add_argument("--features", type=int, default=64, help="RCAN 特征通道数 (默认 64)")
    parser.add_argument("--num-groups", type=int, default=5, help="RCAN ResidualGroup 数量 (默认 5)")
    parser.add_argument("--num-rcab", type=int, default=6, help="每组内 RCAB 数量 (默认 6)")
    parser.add_argument("--proximal-steps", type=int, default=0, help="Phase 3A 预留近端展开步数 (默认 0 零推理开销)")
    parser.add_argument("--psf-sigma", type=float, default=2.0, help="系统共聚焦 PSF 高斯标准差 (像素, 默认 2.0)")
    parser.add_argument("--init-ckpt", type=str, default="", help="可选热启动初始权重路径")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 进程数 (Windows 默认 0)")
    parser.add_argument("--val-interval", type=int, default=5, help="每隔多少轮在独立验证集上按 PSNR 评估并选优保存权重 (默认 5)")
    parser.add_argument("--max-val-plots", type=int, default=6, help="验证集最多保存的复合光学对比图数量 (默认 6)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    terms = ("grad", "fft", "hess", "sparse", "nonneg", "fwd")
    biosr = {
        **dict.fromkeys(controls.TERMS + controls.C10, ()), "c7raw": (), "c7noise": (),
        "p1": (), "p2": ("grad",), "p3": ("grad", "hess"),
        "p4": ("grad", "hess", "nonneg"), "p5": ("grad", "hess"),
        "p6": ("grad", "hess", "nonneg"), "p7": ("grad", "hess"), "p8": ("fwd",),
    }
    parser.add_argument("--matched-loss", choices=("l1", *terms, "all", *biosr),
                        help="Controlled loss comparison with fixed last epoch")
    parser.add_argument("--data-seed", type=int, default=argparse.SUPPRESS,
                        help="Cross L1 initialization (--seed) with a separate sampling seed")
    parser.add_argument("--c23-dc3", action="store_true", default=argparse.SUPPRESS,
                        help="C23 matched L1 only: replace each phase triplet by its mean")
    args = parser.parse_args()
    if hasattr(args, "c23_dc3") and (args.matched_loss != "l1" or hasattr(args, "data_seed")):
        parser.error("--c23-dc3 requires matched L1 without crossed seeds")
    if hasattr(args, "data_seed") and (args.matched_loss != "l1" or args.num_workers != 0):
        parser.error("--data-seed requires --matched-loss l1 and --num-workers 0")
    if args.matched_loss:
        if args.init_ckpt or args.proximal_steps or args.frame_equalize or args.input_mode != "full9":
            parser.error("Matched runs require fresh full9 RCAN without proximal steps or equalization")
        args.variant_tag = f"matched_{args.matched_loss}_s{args.seed}"
        if hasattr(args, "c23_dc3"):
            args.variant_tag = f"c23_dc3_s{args.seed}"
            args.input_mode = "dc3"
        if hasattr(args, "data_seed"):
            args.variant_tag += f"_d{args.data_seed}"
        args.no_curriculum = args.no_charbonnier = True
        args.lambda_l1 = 1.0
        args.fg_weight = args.online_stress_prob = args.zernike_aug_prob = 0.0
        args.val_interval = args.epochs
        if args.matched_loss in ("p1", "p2", "p5", "p6", "p7"):
            args.no_charbonnier = False
            if args.matched_loss != "p1":
                args.lambda_l1, args.lambda_grad = 0.8, 0.2
        active = biosr.get(args.matched_loss, terms if args.matched_loss == "all" else (args.matched_loss,))
        for name in terms:
            if name not in active:
                setattr(args, f"lambda_{name}", 0.0)
    return args


def compute_pg_curriculum(epoch: int, total_epochs: int, enable_curriculum: bool = True) -> tuple[float, float]:
    """Pg-SIM 三阶段物理引导课程调度 (Commun. Phys. 2026 p.14):
    - Stage 1 (前 15% 轮次): prior_scale=0.0, stress_diff=0.0 -> 纯图像域热身，稳定定标空间定位与峰值亮度；
    - Stage 2 (15% ~ 40%):  prior_scale 从 0.25 线性升至 1.0 -> 平滑引入边缘梯度、SIM 测量域投影与频域通带约束；
    - Stage 3 (40% ~ 100%): prior_scale=1.0, stress_diff 渐进升至 1.0 -> 渐进注入光漂白、条纹干扰与散射噪声包络。
    """
    if (not enable_curriculum) or total_epochs < 10:
        return 1.0, 1.0
    s1_end = max(1, int(round(0.15 * total_epochs)))
    s2_end = max(s1_end + 1, int(round(0.40 * total_epochs)))
    if epoch <= s1_end:
        return 0.0, 0.0
    if epoch <= s2_end:
        prog = (epoch - s1_end) / float(max(1, s2_end - s1_end))
        return 0.25 + 0.75 * prog, 0.30 * prog
    prog3 = (epoch - s2_end) / float(max(1, total_epochs - s2_end))
    return 1.0, 0.30 + 0.70 * prog3


def evaluate_val_psnr_fast(
    model: PIDLsLSSIM_RCAN,
    val_samples: list[tuple[Path, Path]],
    device: torch.device,
    psf_sigma_px: float,
    input_mode: str,
    frame_equalize: bool,
) -> tuple[float, float]:
    """在独立验证集上快速评测平均 PSNR 与 SSIM，用于训练期按真实泛化指标挑选最优权重。"""
    model.eval()
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    for raw_path, gt_path in val_samples:
        gt = cached_load_gt(str(gt_path))
        raw = cached_load_raw(str(raw_path))
        raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
        pred = infer_tiled_raised_cosine(
            model,
            raw_aligned,
            device=device,
            psf_sigma_px=psf_sigma_px,
            input_mode=input_mode,
            frame_equalize=frame_equalize,
        )
        psnr_vals.append(float(psnr(gt, pred, data_range=1.0)))
        ssim_vals.append(float(ssim(gt, pred, data_range=1.0)))
    return float(np.mean(psnr_vals)), float(np.mean(ssim_vals))


def save_loss_curves(
    history: dict[str, list[float]],
    weights: dict[str, float],
    save_path: Path,
    title_tag: str,
    val_epochs: list[int] | None = None,
    val_psnr_history: list[float] | None = None,
) -> None:
    """绘制总损失/验证集 PSNR 与各物理先验加权贡献对数曲线 (training_loss_curve.png)。"""
    epochs_axis = list(range(1, len(history["total"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    l1_line = ax1.plot(epochs_axis, history["total"], marker="o", markersize=3, linewidth=1.9, color="#1d3557", label="Total Physics Loss")
    l2_line = ax1.plot(epochs_axis, history["l1"], linestyle="--", linewidth=1.5, color="#e63946", label="Spatial Fg-L1")
    ax1.set_title(f"PI-sLSSIM ({title_tag}) Loss & Val PSNR")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)

    lines = l1_line + l2_line
    if val_epochs and val_psnr_history:
        ax1_r = ax1.twinx()
        l3_line = ax1_r.plot(val_epochs, val_psnr_history, marker="s", markersize=4, linewidth=1.7, color="#2a9d8f", label="Val PSNR (dB)")
        ax1_r.set_ylabel("Val PSNR (dB)", color="#2a9d8f")
        ax1_r.tick_params(axis="y", labelcolor="#2a9d8f")
        lines = lines + l3_line
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8.2)

    has_curve = False
    for key, w_key, label, color in [
        ("grad", "lambda_grad", "λ_grad · Edge-Grad", "#e76f51"),
        ("fft", "lambda_fft", "λ_fft · Passband-FFT", "#2a9d8f"),
        ("fwd", "lambda_fwd", "λ_fwd · CleanSIM-Phys", "#457b9d"),
        ("hessian", "lambda_hess", "λ_hess · Hessian", "#f4a261"),
        ("sparse", "lambda_sparse", "λ_sparse · Bg-Sparse", "#6a4c93"),
    ]:
        w_val = float(weights.get(w_key, 0.0))
        if w_val > 0 and any(v > 0 for v in history[key]):
            weighted_vals = [max(v * w_val, 1e-8) for v in history[key]]
            ax2.plot(epochs_axis, weighted_vals, marker=".", markersize=4, linewidth=1.6, label=label, color=color)
            has_curve = True

    ax2.set_title("Weighted Optical Prior Contributions (Log Scale)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted Loss (λ · L)")
    if has_curve:
        ax2.set_yscale("log")
        ax2.legend(fontsize=8.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if hasattr(args, "data_seed"):
        # __getitem__ ignores indices and draws patches and augmentations via random.
        random.seed(args.data_seed)
        np.random.seed(args.data_seed)
    frame_equalize = bool(args.frame_equalize)

    train_dir = resolve_task4_split_dir(PROJECT_ROOT, "train")
    val_dir = resolve_task4_split_dir(PROJECT_ROOT, "val")
    model_dir = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
    output_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / SCRIPT_PATH.stem
    if args.matched_loss:
        output_dir /= args.variant_tag
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = discover_task4_samples(train_dir)
    val_samples = discover_task4_samples(val_dir)
    if not train_samples:
        raise FileNotFoundError(
            f"未在 {train_dir} 中找到配对训练数据！请先运行 `.venv\\Scripts\\python.exe Task4\\prepare_task4_dataset.py`。"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True

    use_charbonnier = not args.no_charbonnier
    enable_curriculum = (not args.no_curriculum) and (not bool(args.init_ckpt))

    criterion = PhysicsInformedSIMLoss(
        lambda_l1=args.lambda_l1,
        fg_weight=args.fg_weight,
        use_charbonnier=use_charbonnier,
        lambda_grad=args.lambda_grad,
        lambda_fft=args.lambda_fft,
        lambda_hess=args.lambda_hess,
        lambda_sparse=args.lambda_sparse,
        lambda_nonneg=args.lambda_nonneg,
        lambda_fwd=args.lambda_fwd,
        psf_sigma_px=args.psf_sigma,
    ).to(device)
    criterion.hess_fn.directional = args.matched_loss in ("p6", "p7")
    loss_summary_str = (
        f"{criterion.describe()} | mode={args.input_mode} | eq={int(frame_equalize)} | "
        f"curr={int(enable_curriculum)} | za={args.zernike_aug_prob:g}@{args.zernike_max_rms:g}w"
    )

    if args.matched_loss:
        loss_summary_str += f" | directional={criterion.hess_fn.directional} Adam seed={args.seed} batch={args.batch_size} patch={args.patch_size} samples={args.samples_per_epoch} final"
    print(
        f"[Task4 PI-sLSSIM] Variant: {args.variant_tag} | Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'}\n"
        f"  Train: {len(train_samples)} | Val: {len(val_samples)} | Config: {loss_summary_str}"
    )

    if hasattr(args, "data_seed"):
        loss_summary_str += f" data_seed={args.data_seed}"
    dataset = PIsLSSIMPatchDataset(
        samples=train_samples,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        psf_sigma_px=args.psf_sigma,
        # Keep the L1 sampler, cyclic augmentations and pre-ablation hash identical.
        input_mode="full9" if args.input_mode == "dc3" else args.input_mode,
        frame_equalize=frame_equalize,
        online_stress_prob=args.online_stress_prob,
        zernike_aug_prob=args.zernike_aug_prob,
        zernike_max_rms=args.zernike_max_rms,
    )
    dataset.return_carriers = args.matched_loss == "p8"
    phase_loss = None
    phase_ids = []
    phase_weight = 0.001
    controlled = args.matched_loss in controls.TERMS
    diagnostics = None
    if controlled or args.matched_loss in controls.C10 + ("c7raw", "c7noise"):
        from Task4.pupil_fit import RawPhaseLoss, training_calibration
        phase_ids, dataset.phase_config = training_calibration()
        phase_loss = RawPhaseLoss(dataset.phase_config, args.matched_loss != "c7raw", args.patch_size).to(device)
        loss_summary_str += f" | raw AC {phase_weight} hetero={phase_loss.hetero} C56={phase_ids}"
        print(loss_summary_str)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )

    model = PIDLsLSSIM_RCAN(
        in_channels=10,
        out_channels=1,
        features=args.features,
        num_groups=args.num_groups,
        num_rcab=args.num_rcab,
        proximal_steps=args.proximal_steps,
        psf_sigma_px=args.psf_sigma,
    ).to(device)

    if args.init_ckpt:
        init_p = Path(args.init_ckpt)
        if not init_p.exists():
            raise FileNotFoundError(f"指定的 --init-ckpt 不存在: {init_p}")
        init_data = torch.load(init_p, map_location=device, weights_only=True)
        model.load_state_dict(init_data["model_state_dict"], strict=False)
        print(f"  已从初始权重热启动: {init_p}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  RCAN 参数量: {total_params / 1e6:.2f} M (Proximal steps: {args.proximal_steps})")

    if args.matched_loss:
        if args.matched_loss == "l1":
            from Task3.DL_sLSSIM.slssim_model import DLsLSSIM_RCAN
            with torch.random.fork_rng(devices=[]):
                reference = DLsLSSIM_RCAN(features=args.features, num_groups=args.num_groups, num_rcab=args.num_rcab)
                reference.load_state_dict(model.state_dict(), strict=True)
            model = reference.to(device)
        model.to(memory_format=torch.channels_last)
        initial = hashlib.sha256()
        batches = hashlib.sha256()
        for param in model.parameters():
            initial.update(param.detach().cpu().numpy().tobytes())
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"pi_slssim_{args.variant_tag}_{run_timestamp}.pth"

    history: dict[str, list[float]] = {
        k: [] for k in ("total", "l1", "grad", "fft", "hessian", "sparse", "nonneg", "fwd")
    }
    val_epochs: list[int] = []
    val_psnr_history: list[float] = []
    best_loss = float("inf")
    best_val_psnr = -1.0
    val_interval = max(1, int(args.val_interval))

    def _save_checkpoint(cur_best_loss: float, cur_best_psnr: float | None = None) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "training_args": vars(args),
                "phase_diagnostics": diagnostics,
                "phase_calibration_runs": phase_ids,
                "phase_weight": phase_weight if phase_loss is not None else 0.,
                "initial_sha256": initial.hexdigest() if args.matched_loss else None,
                "batches_sha256": batches.hexdigest() if args.matched_loss else None,
                "model_name": f"PI-sLSSIM-RCAN ({args.variant_tag})",
                "variant_tag": args.variant_tag,
                "input_mode": args.input_mode,
                "frame_equalize": frame_equalize,
                "in_channels": 10,
                "out_channels": 1,
                "features": args.features,
                "num_groups": args.num_groups,
                "num_rcab": args.num_rcab,
                "proximal_steps": args.proximal_steps,
                "psf_sigma": args.psf_sigma,
                "scale": 1,
                "loss_weights": {
                    "lambda_l1": args.lambda_l1,
                    "fg_weight": args.fg_weight,
                    "use_charbonnier": use_charbonnier,
                    "lambda_grad": args.lambda_grad,
                    "lambda_fft": args.lambda_fft,
                    "lambda_hess": args.lambda_hess,
                    "lambda_sparse": args.lambda_sparse,
                    "lambda_nonneg": args.lambda_nonneg,
                    "lambda_fwd": args.lambda_fwd,
                },
                "loss_config": loss_summary_str,
                "zernike_aug_prob": args.zernike_aug_prob,
                "zernike_max_rms": args.zernike_max_rms,
                "best_loss": cur_best_loss,
                "best_val_psnr": cur_best_psnr,
                "epochs": args.epochs,
            },
            ckpt_path,
        )

    completed = 0
    if args.matched_loss:
        resume_path = model_dir / f"resume_{args.variant_tag}_{run_timestamp}.pth"
        previous = max(model_dir.glob(f"resume_{args.variant_tag}_*.pth"),
                       key=lambda p: p.stat().st_mtime, default=None)
        if previous:
            state = torch.load(previous, map_location="cpu", weights_only=True)
            if state["args"] == vars(args) and state.get("phase_ids",[]) == phase_ids:
                resume_path = previous
                completed = state["epoch"]
                history = state["history"]
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                scaler.load_state_dict(state["scaler"])
                print(f"Replaying input stream to resume after epoch {completed}")
    if controlled:
        if completed:
            diagnostics = state["diagnostics"]
            phase_weight = diagnostics["lambda"]
        else:
            diagnostics = controls.audit(model, loader, phase_loss, device, phase_ids)
        print("Run84 training residual audit", diagnostics, flush=True)
    for epoch in range(1, args.epochs + 1):
        prior_scale, stress_diff = compute_pg_curriculum(epoch, args.epochs, enable_curriculum=enable_curriculum)
        dataset.stress_difficulty = stress_diff
        model.train()
        epoch_sums = {k: 0.0 for k in history}
        pbar = tqdm(loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)

        for batch_idx, (inp, target, *metadata) in enumerate(pbar):
            if args.matched_loss:
                batches.update(inp.numpy().tobytes())
                batches.update(target.numpy().tobytes())
                if epoch <= completed:
                    continue
            inp = inp.to(device, non_blocking=True)
            if args.input_mode == "dc3":
                groups = inp[:, :9].unflatten(1, (3, 3))
                dc = groups.mean(2).repeat_interleave(3, dim=1)
                inp = torch.cat((dc, inp[:, 9:]), dim=1)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(inp)
                carriers = metadata[0].to(device) if dataset.return_carriers else None
                loss, comp = criterion(pred, target=target, inp_10ch=inp, prior_scale=prior_scale,
                                       carriers=carriers)
                if phase_loss is not None:
                    tensors = [t.to(device, non_blocking=True) for t in metadata]
                    if args.matched_loss in controls.C10:
                        with torch.autocast(device.type, enabled=False):
                            r, v = phase_loss(pred, *tensors, components=True)
                            step = (epoch - 1) * len(loader) + batch_idx
                            ac = controls.objective(args.matched_loss, r, v, None, step)
                    elif controlled:
                        with torch.autocast(device.type, enabled=False):
                            r, v = phase_loss(pred, *tensors, components=True)
                            step = (epoch - 1) * len(loader) + batch_idx
                            ac = controls.objective(args.matched_loss, r, v, diagnostics["delta"], step)
                            if batch_idx == 0 and (epoch == 1 or epoch % 5 == 0):
                                gp = controls.grad_norm(ac, model)
                                gs = controls.grad_norm(loss, model)
                                if not step:
                                    ref = controls.grad_norm((r.square() / v).mean(), model)
                                    scale = {"c8half": .5, "c8double": 2.}.get(args.matched_loss, 1.)
                                    phase_weight = .001 * scale * ref / gp
                                    if not math.isfinite(phase_weight) or phase_weight <= 0:
                                        raise ValueError("Invalid gradient calibration")
                                    diagnostics.update({"lambda": phase_weight, "ref_norm": ref})
                                diagnostics["grad"].append([epoch, gp, gs, phase_weight * gp / gs])
                                print("Gradient calibration", phase_weight, diagnostics["grad"][-1], flush=True)
                    else:
                        ac = phase_loss(pred, *tensors)
                    loss = loss + phase_weight * ac
                    comp["total"], comp["fwd"] = loss.item(), ac.item()

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if not args.matched_loss:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if not args.matched_loss:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            for k, v in comp.items():
                epoch_sums[k] += v
            pbar.set_postfix(tot=f"{comp['total']:.4f}", l1=f"{comp['l1']:.4f}", hess=f"{comp['hessian']:.3f}")

        if epoch <= completed:
            if epoch == completed:
                if batches.hexdigest() != state["digest"]:
                    raise RuntimeError("Training samples changed since checkpoint")
                torch.set_rng_state(state["rng"])
                random.setstate(state["python_rng"])
                if use_amp:
                    torch.cuda.set_rng_state(state["cuda_rng"])
            continue
        scheduler.step()
        n_batches = max(1, len(loader))
        for k in history:
            history[k].append(epoch_sums[k] / n_batches)

        cur_tot = history["total"][-1]
        if args.matched_loss and epoch % 5 == 0 and epoch < args.epochs:
            tmp = resume_path.with_suffix(".tmp")
            torch.save(dict(args=vars(args), diagnostics=diagnostics, phase_ids=phase_ids, epoch=epoch, history=history, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(), digest=batches.hexdigest(),
                            rng=torch.get_rng_state(), python_rng=random.getstate(),
                            cuda_rng=torch.cuda.get_rng_state() if use_amp else None), tmp)
            tmp.replace(resume_path)
        cur_l1 = history["l1"][-1]
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} [prior={prior_scale:.2f}, diff={stress_diff:.2f}] - Total: {cur_tot:.5f} "
            f"(Rec: {cur_l1:.5f} | Grad: {history['grad'][-1]:.4f} | FFT: {history['fft'][-1]:.4f} | "
            f"Phys: {history['fwd'][-1]:.4f} | Hess: {history['hessian'][-1]:.4f} | Sparse: {history['sparse'][-1]:.4f}) "
            f"| LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        if val_samples:
            if (epoch % val_interval == 0) or (epoch == args.epochs):
                val_psnr, val_ssim = evaluate_val_psnr_fast(
                    model=model,
                    val_samples=val_samples,
                    device=device,
                    psf_sigma_px=args.psf_sigma,
                    input_mode=args.input_mode,
                    frame_equalize=frame_equalize,
                )
                val_epochs.append(epoch)
                val_psnr_history.append(val_psnr)
                print(
                    f"  [Periodic Val @ Epoch {epoch:03d}] Mean PSNR: {val_psnr:.2f} dB | "
                    f"Mean SSIM: {val_ssim:.4f} (Best PSNR: {max(best_val_psnr, val_psnr):.2f} dB)"
                )
                if val_psnr > best_val_psnr:
                    best_val_psnr = val_psnr
                    best_loss = cur_tot
                    _save_checkpoint(cur_best_loss=best_loss, cur_best_psnr=best_val_psnr)
        elif cur_tot < best_loss:
            best_loss = cur_tot
            _save_checkpoint(cur_best_loss=best_loss, cur_best_psnr=None)

    save_loss_curves(
        history,
        weights={
            "lambda_grad": args.lambda_grad,
            "lambda_fft": args.lambda_fft,
            "lambda_hess": args.lambda_hess,
            "lambda_sparse": args.lambda_sparse,
            "lambda_fwd": phase_weight if phase_loss is not None else args.lambda_fwd,
        },
        save_path=output_dir / "training_loss_curve.png",
        title_tag=args.variant_tag,
        val_epochs=val_epochs,
        val_psnr_history=val_psnr_history,
    )

    # dc3 still acquires all nine exposures; it stores three distinct means.
    num_effective_frames = {"full9": 9, "dc3": 9, "confocal_avg": 1, "frames6": 6, "frames3": 3}[args.input_mode]
    init_sim_db()
    if controlled:
        loss_summary_str = loss_summary_str.split(" | raw AC")[0] + f" | {args.matched_loss} C56={phase_ids} {diagnostics}"
    run_id = log_sim_run(
        model_name=f"PI-sLSSIM-RCAN ({args.variant_tag})",
        num_frames=num_effective_frames,
        scale=1,
        epochs=args.epochs,
        lr=args.lr,
        best_loss=best_loss,
        ckpt_path=str(ckpt_path.relative_to(PROJECT_ROOT)),
        task_tag="Task4",
        loss_config=loss_summary_str,
    )

    # 加载最优权重执行独立验证集六维光学评测
    if val_samples and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        psnr_list, ssim_list, fwhm_list, rse_list = [], [], [], []
        for idx, (raw_path, gt_path) in enumerate(val_samples):
            gt = load_grayscale_2d(gt_path)
            raw = load_raw_sim_stack(raw_path, expected_frames=9)
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            confocal_equiv = compute_confocal_equiv(raw_aligned)

            pred = infer_tiled_raised_cosine(
                model,
                raw_aligned,
                device=device,
                psf_sigma_px=args.psf_sigma,
                input_mode=args.input_mode,
                frame_equalize=frame_equalize,
            )

            wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
            wf_ssim = float(ssim(gt, confocal_equiv, data_range=1.0))
            m_psnr = float(psnr(gt, pred, data_range=1.0))
            m_ssim = float(ssim(gt, pred, data_range=1.0))
            m_nrmse = float(nrmse(gt, pred))

            profiles_meta = find_representative_filament_profiles(gt, num_profiles=8)
            wf_fwhm = evaluate_profiles_fwhm(confocal_equiv, profiles_meta)
            m_fwhm = evaluate_profiles_fwhm(pred, profiles_meta)
            gt_fwhm = evaluate_profiles_fwhm(gt, profiles_meta)
            dip_ratio = compute_double_peak_dip_ratio(pred, gt)
            rse, r2, _ = compute_squirrel_rse_and_r2(pred, confocal_equiv, psf_sigma_px=args.psf_sigma)

            psnr_list.append(m_psnr)
            ssim_list.append(m_ssim)
            rse_list.append(rse)
            if m_fwhm is not None:
                fwhm_list.append(m_fwhm)

            log_sim_metric(
                run_id=run_id,
                sample_name=gt_path.name,
                model_psnr=m_psnr,
                model_ssim=m_ssim,
                widefield_psnr=wf_psnr,
                model_nrmse=m_nrmse,
                eval_split="val",
                model_fwhm_px=m_fwhm,
                gt_fwhm_px=gt_fwhm,
                squirrel_rse=rse,
            )

            fwhm_msg = f"{m_fwhm:.2f}px (GT {gt_fwhm:.2f}px)" if (m_fwhm and gt_fwhm) else "N/A"
            print(
                f"[Val {gt_path.name}] Confocal: {wf_psnr:.2f} dB -> "
                f"PI-sLSSIM ({args.variant_tag}): {m_psnr:.2f} dB / {m_ssim:.4f} | "
                f"FWHM: {fwhm_msg} | RSE: {rse:.4f} | R²: {r2:.4f}"
            )

            if idx < args.max_val_plots:
                save_physics_informed_comparison(
                    save_path=output_dir / f"{gt_path.stem}_{args.variant_tag}_comparison.png",
                    raw_frame0=raw_aligned[0],
                    confocal_equiv=confocal_equiv,
                    pred=pred,
                    gt=gt,
                    profiles_meta=profiles_meta,
                    metrics_summary={
                        "wf_psnr": wf_psnr,
                        "wf_ssim": wf_ssim,
                        "model_psnr": m_psnr,
                        "model_ssim": m_ssim,
                        "wf_fwhm_px": wf_fwhm,
                        "model_fwhm_px": m_fwhm,
                        "gt_fwhm_px": gt_fwhm,
                        "dip_ratio": dip_ratio,
                        "squirrel_rse": rse,
                        "radiometric_r2": r2,
                    },
                    model_title=f"PI-sLSSIM ({args.variant_tag})",
                )

        mean_fwhm_str = f"{np.mean(fwhm_list):.2f} px" if fwhm_list else "N/A"
        print(
            f"验证集汇总 ({len(psnr_list)} 张) -> "
            f"PSNR: {np.mean(psnr_list):.2f} dB | SSIM: {np.mean(ssim_list):.4f} | "
            f"Mean FWHM: {mean_fwhm_str} | Mean SQUIRREL-RSE: {np.mean(rse_list):.4f}"
        )

    print(f"最优权重已保存至: {ckpt_path}")
    if args.matched_loss:
        resume_path.unlink(missing_ok=True)
    print(f"训练曲线与复合光学对比图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
