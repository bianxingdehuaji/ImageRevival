# Task4 共享物理先验算子、Zernike 波前像差光学算子与扫描帧预处理模块 (physics_priors.py)
# 融合 Articles/ 核心文献的光学机理与物理引导思想：
# 1. Pg-SIM / RL-SIM (Commun. Phys. 2026 Eq. 8-11):
#    - 图像域前景加权 Charbonnier + 一阶有限差分边缘梯度对齐损失 L_grad (锐化空心环壁与微管交叉且不压低峰值)
#    - 测量域干净 9 帧正弦条纹调制 + PSF 正演投影一致性 L_phys (对比 A(pred) 与 A(gt)，零宽场底雾拉回、零亮度失配)
#    - SIM 有效光学通带 Ω (k <= k_SIM) 径向高频增强 + 通带外 Ω^c 频谱泄漏抑制
# 2. PG-SIM Self-Supervised (Opt. Lasers Eng. 204, 109850, 2026 §2.1 Eq. 3-6 & §3.4-3.6):
#    - Noll 实值正交归一化 Zernike 瞳面波前像差模型 W(ρ, θ) = Σ a_p Z_p (P={4,5,6}: 离焦 + 正交像散，扩展支持彗差/球差)
#    - 无混叠傅里叶光学瞳面 -> PSF -> OTF 链路与差分传递算子 T_W(f) = H_W(f)/H_0(f) (零重复模糊、严格直流能量守恒)
# 3. mP-SIM (Engineering 2022 §2.3 Step ①): 帧间纯比例能量均衡
# 4. Hessian-SIM (Nat. Biotechnol. 2018): 复制边界中心对称二阶 Frobenius Hessian 连续性惩罚
# 5. Sparse-SIM (Nat. Biotechnol. 2022 Eq. 1): 平方衰减纯背景门控稀疏 + 严格非负约束 (Y >= 0)
# 6. DL-sLSSIM (Opt. Express 2026 Eq. 5): 无 GT 模式后备共聚焦 PSF 回卷自一致性算子 (供 Phase 3B 自监督使用)

from functools import lru_cache
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Noll (1976) 单位圆盘正交归一化低阶像差模态集 (PG-SIM Opt. Lasers Eng. 2026 §2.1 Eq. 3):
# Z4: Defocus (离焦), Z5: Oblique Astigmatism (45° 像散), Z6: Vertical Astigmatism (0°/90° 像散)
NOLL_ZERNIKE_LOW_ORDER: tuple[int, ...] = (4, 5, 6)


def equalize_raw_frame_energy(raw_stack: np.ndarray) -> np.ndarray:
    """对 9 帧原始结构光序列 [C, H, W] 执行纯比例帧间总能量均衡 (源自 mP-SIM §2.3 Step ①)。

    不扣除局部块百分位背景，避免训练 Patch 与推理整图之间的亮度分布偏移。
    """
    arr = raw_stack.astype(np.float32, copy=False)
    energies = arr.mean(axis=(1, 2), keepdims=True)
    mean_energy = float(energies.mean())
    if mean_energy < 1e-6:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    gains = np.clip(mean_energy / np.maximum(energies, 1e-6), 0.80, 1.25)
    return np.clip(arr * gains, 0.0, 1.0).astype(np.float32)


def _eval_noll_zernike_mode(noll_idx: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """在单位瞳面圆盘 ρ <= 1 上计算 Noll (1976) 实值正交归一化 Zernike 多项式 Z_p(ρ, θ)。

    满足正交归一性 (1/π) ∫∫_{ρ<=1} Z_p Z_q ρ dρ dθ = δ_{pq}，故波前误差均方根精确等于
    RMS(W) = sqrt(Σ_{p} a_p^2)（单位：波长 λ，对应 PG-SIM Eq. 5-6）。
    """
    r2 = rho * rho
    if noll_idx == 4:
        # Defocus (n=2, m=0)
        return math.sqrt(3.0) * (2.0 * r2 - 1.0)
    if noll_idx == 5:
        # Oblique Astigmatism (n=2, m=-2)
        return math.sqrt(6.0) * r2 * np.sin(2.0 * theta)
    if noll_idx == 6:
        # Vertical/Horizontal Astigmatism (n=2, m=+2)
        return math.sqrt(6.0) * r2 * np.cos(2.0 * theta)
    if noll_idx == 7:
        # Vertical Coma (n=3, m=-1)
        return math.sqrt(8.0) * (3.0 * r2 * rho - 2.0 * rho) * np.sin(theta)
    if noll_idx == 8:
        # Horizontal Coma (n=3, m=+1)
        return math.sqrt(8.0) * (3.0 * r2 * rho - 2.0 * rho) * np.cos(theta)
    if noll_idx == 11:
        # Primary Spherical Aberration (n=4, m=0)
        return math.sqrt(5.0) * (6.0 * r2 * r2 - 6.0 * r2 + 1.0)
    raise ValueError(f"不支持的 Noll Zernike 模态索引: {noll_idx} (支持 4, 5, 6, 7, 8, 11)")


def sample_zernike_coeffs_waves(
    rms_waves: float,
    modes: tuple[int, ...] = NOLL_ZERNIKE_LOW_ORDER,
    rng: np.random.Generator | None = None,
) -> dict[int, float]:
    """在指定 Noll 模态子集上均匀采样总波前误差精确为 rms_waves (单位: λ) 的系数向量 {p: a_p}。"""
    target_rms = max(float(rms_waves), 0.0)
    if not modes:
        raise ValueError("Zernike 模态集合不能为空。")
    if target_rms == 0.0:
        return {int(p): 0.0 for p in modes}

    vec = (
        rng.normal(0.0, 1.0, size=len(modes))
        if rng is not None
        else np.random.normal(0.0, 1.0, size=len(modes))
    )
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec = np.zeros(len(modes), dtype=np.float64)
        vec[0] = 1.0
        norm = 1.0
    scaled = (vec / norm) * target_rms
    return {int(p): float(c) for p, c in zip(modes, scaled)}


@lru_cache(maxsize=24)
def _cached_pupil_basis_and_ideal_otf(
    height: int,
    width: int,
    otf_cutoff_q: float,
    modes: tuple[int, ...] = NOLL_ZERNIKE_LOW_ORDER,
) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """缓存给定频域网格上的单位瞳面掩码、各阶正交 Zernike 基底与理想无像差非相干 OTF H_0(f)。

    物理尺度对应关系：
    非相干荧光/共聚焦宽场截止频率为 f_c = otf_cutoff_q (cycles/px, < 0.50)，
    对应相干光瞳截止半径 f_pupil = f_c / 2 (< 0.25)，使 |IFFT(P)|^2 自相关带宽严格 <= f_c < 0.50，完全无离散混叠。
    """
    f_pupil = max(float(otf_cutoff_q) * 0.5, 1e-4)
    fy = np.fft.fftfreq(height).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(width).astype(np.float32)[None, :]
    rho = np.sqrt(fx * fx + fy * fy) / f_pupil
    pupil_mask = (rho <= 1.0).astype(np.float32)
    theta = np.arctan2(fy, fx).astype(np.float32)

    rho_clipped = np.minimum(rho, 1.0)
    basis: dict[int, np.ndarray] = {}
    for p in modes:
        zp = _eval_noll_zernike_mode(p, rho_clipped, theta).astype(np.float32) * pupil_mask
        basis[int(p)] = zp

    coh_0 = np.fft.ifft2(pupil_mask.astype(np.complex64))
    psf_0 = (coh_0.real ** 2 + coh_0.imag ** 2).astype(np.float64)
    psf_0 /= max(float(psf_0.sum()), 1e-12)
    otf_0 = np.fft.fft2(psf_0).astype(np.complex64)
    return pupil_mask, basis, otf_0


def compute_zernike_psf_and_otf(
    height: int,
    width: int,
    coeffs_waves: dict[int, float],
    otf_cutoff: float = 0.23,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由 Zernike 波前系数 {p: a_p (λ)} 计算峰值居中的非相干像差 PSF h_W、像差 OTF H_W 及理想 OTF H_0。"""
    otf_cutoff_q = round(float(np.clip(otf_cutoff, 0.04, 0.49)), 4)
    modes = tuple(sorted(int(k) for k in coeffs_waves.keys())) or NOLL_ZERNIKE_LOW_ORDER
    pupil_mask, basis, otf_0 = _cached_pupil_basis_and_ideal_otf(height, width, otf_cutoff_q, modes)

    wavefront = np.zeros((height, width), dtype=np.float32)
    for p, a_val in coeffs_waves.items():
        if abs(float(a_val)) > 0.0:
            wavefront = wavefront + float(a_val) * basis[int(p)]

    phase_rad = (2.0 * math.pi) * wavefront
    pupil_complex = pupil_mask * (np.cos(phase_rad) + 1j * np.sin(phase_rad)).astype(np.complex64)
    coh_w = np.fft.ifft2(pupil_complex)
    psf_unshifted = (coh_w.real ** 2 + coh_w.imag ** 2).astype(np.float64)
    psf_unshifted /= max(float(psf_unshifted.sum()), 1e-12)

    otf_w = np.fft.fft2(psf_unshifted).astype(np.complex64)
    psf_centered = np.fft.fftshift(psf_unshifted).astype(np.float32)
    return psf_centered, otf_w, otf_0


def _perturb_three_phase_group(
    group_3ch: np.ndarray,
    phase_offsets_rad: np.ndarray,
    ac_scale: float = 1.0,
) -> np.ndarray:
    """对同方向 3 相位帧 [3, H, W] (0, 2π/3, 4π/3) 施加精确直流守恒的载波相位抖动与条纹对比度缩放。

    利用三角正交解调-重混频线性变换：直流分量 D = (Y0+Y1+Y2)/3 权重恒为 1.0，仅旋转/缩放交流条纹项，
    严格杜绝任何整体亮度偏移。
    """
    phi0 = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
    phi_new = phi0 + np.asarray(phase_offsets_rad, dtype=np.float64).reshape(3)

    dc = group_3ch.mean(axis=0, keepdims=True)
    cos_w = (2.0 / 3.0) * np.cos(phi0).reshape(3, 1, 1).astype(np.float32)
    sin_w = (-2.0 / 3.0) * np.sin(phi0).reshape(3, 1, 1).astype(np.float32)
    c_comp = np.sum(group_3ch * cos_w, axis=0, keepdims=True)
    s_comp = np.sum(group_3ch * sin_w, axis=0, keepdims=True)

    c_new = float(ac_scale) * np.cos(phi_new).reshape(3, 1, 1).astype(np.float32)
    s_new = float(ac_scale) * (-np.sin(phi_new)).reshape(3, 1, 1).astype(np.float32)
    return (dc + c_new * c_comp + s_new * s_comp).astype(np.float32)


def apply_zernike_aberration_to_sim_stack(
    raw_stack: np.ndarray,
    coeffs_waves: dict[int, float],
    otf_cutoff: float = 0.23,
    pad_px: int = 16,
    phase_jitter_std_rad: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """将 Noll Zernike 瞳面波前像差施加于已采集的 9 帧 SIM 图像栈 [C, H, W] (对标 PG-SIM §2.1 & §3.4-3.6)。

    关键物理机制：
    1. 差分 OTF 传递算子 T_W(f) = (H_W(f) * conj(H_0(f))) / (|H_0(f)|^2 + ε)：
       由于实拍 BioSR 原始帧已包含一次理想衍射极限模糊 H_0(f)，直接用 T_W(f) 将系统有效传递函数从 H_0(f)
       精确替换为像差 OTF H_W(f) —— 当 RMS=0 时退化为恒等映射（零双重模糊）；当 RMS>0 时由瞳面自相关
       Cauchy-Schwarz 不等式保证 |H_W(f)| <= |H_0(f)|，故 |T_W(f)| <= 1 处处成立（绝不放大高频噪声），
       且 T_W(0,0) = 1.0 严格守恒直流辐射能量（零画面压暗）。
    2. 反射边界填充 (reflect padding) 消除有限视场/训练 Patch 的 FFT 周期卷绕伪影。
    3. 可选叠加样品折射率/倾斜引发的照明条纹相位抖动 (phase_jitter_std_rad > 0)。
    """
    arr = raw_stack.astype(np.float32, copy=True)
    n_ch, h, w = arr.shape

    if phase_jitter_std_rad > 0.0 and n_ch == 9:
        for g in range(3):
            d_phi = (
                rng.normal(0.0, phase_jitter_std_rad, size=3)
                if rng is not None
                else np.random.normal(0.0, phase_jitter_std_rad, size=3)
            )
            arr[g * 3 : (g + 1) * 3] = _perturb_three_phase_group(arr[g * 3 : (g + 1) * 3], d_phi, ac_scale=1.0)

    rms_sq = sum(float(v) ** 2 for v in coeffs_waves.values())
    if rms_sq < 1e-12:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    pad_y = min(max(int(pad_px), 0), max(h - 1, 0))
    pad_x = min(max(int(pad_px), 0), max(w - 1, 0))
    if pad_y > 0 or pad_x > 0:
        padded = np.pad(arr, ((0, 0), (pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    else:
        padded = arr

    _, hp, wp = padded.shape
    _, otf_w, otf_0 = compute_zernike_psf_and_otf(hp, wp, coeffs_waves=coeffs_waves, otf_cutoff=otf_cutoff)

    # 构造带外自然保底的差分光学传递函数：
    # 通带内 H_0 >> 1e-3 时 T_W ≈ H_W / H_0；通带边缘平滑过渡，不放大高频底噪，DC 项精确锚定为 1.0
    otf0_mag2 = (otf_0.real ** 2 + otf_0.imag ** 2).astype(np.float32)
    reg_eps = 1e-5
    weight_inband = otf0_mag2 / (otf0_mag2 + reg_eps)
    transfer = (otf_w * np.conj(otf_0)) / (otf0_mag2 + reg_eps)
    # 带外保持原始探测器微弱底噪基底 (约 0.35 衰减系数避免硬截断振铃)，直流严格置 1
    transfer_full = transfer + (1.0 - weight_inband) * 0.35
    transfer_full[0, 0] = 1.0 + 0.0j

    spec = np.fft.fft2(padded, axes=(-2, -1))
    filtered = np.fft.ifft2(spec * transfer_full[None, :, :], axes=(-2, -1)).real.astype(np.float32)

    if pad_y > 0 or pad_x > 0:
        filtered = filtered[:, pad_y : pad_y + h, pad_x : pad_x + w]
    return np.clip(filtered, 0.0, 1.0).astype(np.float32)


def build_gaussian_kernel_2d(sigma_px: float, kernel_size: int | None = None) -> torch.Tensor:
    """生成归一化总和为 1.0 的二维高斯卷积核张量 [1, 1, K, K] (float32)。"""
    sigma = max(float(sigma_px), 0.3)
    if kernel_size is None:
        kernel_size = max(3, int(round(sigma * 6.0)) | 1)
    half = (kernel_size - 1) / 2.0
    coords = torch.arange(kernel_size, dtype=torch.float32) - half
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / torch.clamp(kernel.sum(), min=1e-8)
    return kernel.unsqueeze(0).unsqueeze(0)


class EdgeGradientLoss(nn.Module):
    """一阶水平/垂直有限差分边缘梯度对齐损失 (源自 Pg-SIM Eq. 8 L_grad)。

    通过约束 ∇Y ≈ ∇Y_gt 主动恢复微管交叉边缘与 CCPs 空心微环内壁锐度，拮抗二阶平滑项的边缘展宽。
    """

    def __init__(self, fg_weight: float = 1.0):
        super().__init__()
        self.fg_weight = max(float(fg_weight), 0.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()

        dx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
        dx_t = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        dy_t = t[:, :, 1:, :] - t[:, :, :-1, :]

        if self.fg_weight > 0:
            wx = 1.0 + self.fg_weight * torch.clamp(0.5 * (t[:, :, :, 1:] + t[:, :, :, :-1]), 0.0, 1.0)
            wy = 1.0 + self.fg_weight * torch.clamp(0.5 * (t[:, :, 1:, :] + t[:, :, :-1, :]), 0.0, 1.0)
            loss_x = torch.mean(wx * torch.abs(dx_p - dx_t))
            loss_y = torch.mean(wy * torch.abs(dy_p - dy_t))
        else:
            loss_x = torch.mean(torch.abs(dx_p - dx_t))
            loss_y = torch.mean(torch.abs(dy_p - dy_t))
        return 0.5 * (loss_x + loss_y)


class FourierMagnitudeLoss(nn.Module):
    """SIM 通带感知二维傅里叶幅度谱约束 (融合 Pg-SIM Eq. 10-11 通带 Ω / 带外 Ω^c 划分思想)。

    - 通带 Ω (r <= k_sim_cutoff): 施加径向递增权重 w = 1 + hf_boost * (r / k_sim)，促进莫尔高频旁瓣填充；
    - 通带外 Ω^c (r > k_sim_cutoff): 降低对 GT 高频散粒噪声尾部的拟合权重，并轻量惩罚带外虚假高频泄漏；
    - 仅约束幅度谱而不施加直接傅里叶相位损失 (Pg-SIM p.13)，避免对微小空间错位与低幅区相位不稳定敏感。
    """

    def __init__(self, hf_boost: float = 1.0, k_sim_cutoff: float = 0.46, oob_leak_weight: float = 0.08):
        super().__init__()
        self.hf_boost = float(hf_boost)
        self.k_sim_cutoff = max(float(k_sim_cutoff), 1e-3)
        self.oob_leak_weight = max(float(oob_leak_weight), 0.0)
        self._mask_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_passband_weights(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).unsqueeze(1)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).unsqueeze(0)
        radius = torch.sqrt(fy ** 2 + fx ** 2)

        in_band = (radius <= self.k_sim_cutoff).float()
        out_band = 1.0 - in_band
        passband_w = in_band * (1.0 + self.hf_boost * torch.clamp(radius / self.k_sim_cutoff, 0.0, 1.0)) + out_band * 0.25
        pair = (passband_w.unsqueeze(0).unsqueeze(0), out_band.unsqueeze(0).unsqueeze(0))
        self._mask_cache[key] = pair
        return pair

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        _, _, h, w = pred_f.shape
        spec_p = torch.fft.rfft2(pred_f, norm="ortho")
        spec_t = torch.fft.rfft2(target_f, norm="ortho")
        # 平滑复模长 sqrt(re^2 + im^2 + eps) 避免零振幅处次梯度 NaN
        mag_p = torch.sqrt(spec_p.real ** 2 + spec_p.imag ** 2 + 1e-12)
        mag_t = torch.sqrt(spec_t.real ** 2 + spec_t.imag ** 2 + 1e-12)

        passband_w, out_band_mask = self._get_passband_weights(h, w, pred_f.device)
        align_loss = torch.mean(passband_w * torch.abs(mag_p - mag_t))
        if self.oob_leak_weight > 0:
            # 仅惩罚预测谱超出 GT 带外基底的超额虚假高频能量
            excess_oob = F.relu(mag_p - mag_t) * out_band_mask
            align_loss = align_loss + self.oob_leak_weight * torch.mean(excess_oob)
        return align_loss


class HessianContinuityLoss(nn.Module):
    """二阶各向同性 Frobenius Hessian 连续性先验 (Hessian-SIM, Nat. Biotechnol. 2018)。

    L_Hessian(Y) = mean( w(r) * sqrt(Y_xx^2 + 2 * Y_xy^2 + Y_yy^2 + eps) )
    支持传入 AleaU 引导的空间自适应平滑权重 spatial_weight (默认 None 退化为均匀权重)；
    通过 replicate 边界填充消除图像边缘伪二阶导数，并采用中心对称 D_xy 核保持各向同性。
    """

    def __init__(self, eps: float = 1e-6, temporal_sigma: float = 0.0):
        super().__init__()
        self.eps = float(eps)
        self.temporal_sigma = float(temporal_sigma)

        k_xx = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        k_yy = torch.tensor([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        k_xy = 0.25 * torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        kernels = torch.stack([k_xx, k_yy, k_xy], dim=0).unsqueeze(1)  # [3, 1, 3, 3]
        self.register_buffer("hess_kernels", kernels)
        self.directional = False

    def forward(self, pred: torch.Tensor, spatial_weight: torch.Tensor | None = None) -> torch.Tensor:
        pred_f = pred.float()
        padded = F.pad(pred_f, (1, 1, 1, 1), mode="replicate")
        derivs = F.conv2d(padded, self.hess_kernels)
        y_xx = derivs[:, 0:1]
        y_yy = derivs[:, 1:2]
        y_xy = derivs[:, 2:3]
        frob = torch.sqrt(y_xx ** 2 + 2.0 * (y_xy ** 2) + y_yy ** 2 + self.eps)
        if self.directional:
            # Structure tensor estimates the normal. Penalize curvature along
            # the tangent, falling back to Frobenius at crossings and flat sites.
            with torch.no_grad():
                gx = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) / 2
                gy = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) / 2
                tensor = torch.cat((gx.square(), gy.square(), gx * gy), dim=1)
                a, b, c = F.avg_pool2d(tensor, 7, 1, 3, count_include_pad=False).chunk(3, 1)
                gap = torch.hypot(a - b, 2 * c)
                coherence = (gap / (a + b + 1e-6)).clamp(0, 1)
                cos2 = (a - b) / gap.clamp_min(1e-12)
                sin2 = 2 * c / gap.clamp_min(1e-12)
            tangent = 0.5 * ((1 - cos2) * y_xx + (1 + cos2) * y_yy) - sin2 * y_xy
            frob = torch.lerp(frob.float(), torch.sqrt(tangent.square() + self.eps), coherence)
        if spatial_weight is not None:
            w = spatial_weight.float().detach()
            return torch.mean(w * frob)
        return torch.mean(frob)


class BackgroundSparsePositivityLoss(nn.Module):
    """纯背景门控重加权稀疏 + 荧光非负先验 (Sparse-SIM, Nat. Biotechnol. 2022)。

    - 非负约束: L_nonneg = mean(ReLU(-Y))
    - 平方衰减背景门控: w(Y_+) = (tau / (detach(Y_+) + tau))^2，仅清理低亮度背景残余底雾，不压低亮微管/微环峰值。
    """

    def __init__(self, tau: float = 0.02):
        super().__init__()
        self.tau = max(float(tau), 1e-4)

    def forward(self, pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred_f = pred.float()
        nonneg_loss = torch.mean(F.relu(-pred_f))

        y_pos = F.relu(pred_f)
        bg_gate = (self.tau / (y_pos.detach() + self.tau)) ** 2
        sparse_loss = torch.mean(bg_gate * y_pos)
        return sparse_loss, nonneg_loss


def estimate_sim_carriers(raw: np.ndarray, interleaved: bool = False) -> np.ndarray:
    """Estimate three unsigned carrier axes (kx, ky) in full-frame FFT bins.

    Phase-only correlation between DC and first diffraction orders. Keep the
    positive-x half plane and reject near-DC responses. Assumes three phases.
    """
    from scipy.fft import fft2, ifft2

    if raw.ndim != 3 or raw.shape[0] != 9:
        raise ValueError("Expected a nine-frame SIM stack")
    _, h, w = raw.shape
    groups = raw.astype(np.float32).reshape(3, 3, h, w)
    if interleaved:
        groups = groups.swapaxes(0, 1)
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    z = fft2(groups * window)
    side = z[:, 0] - 0.5 * (z[:, 1] + z[:, 2]) + 0.8660254j * (z[:, 1] - z[:, 2])

    def whiten(t):
        mag = np.abs(t)
        return ifft2(t / (mag + np.median(mag, axis=(-2, -1), keepdims=True) + 1e-8))

    score = np.abs(fft2(whiten(z.mean(1)).conj() * whiten(side)))
    fy, fx = np.fft.fftfreq(h), np.fft.fftfreq(w)
    score[:, np.hypot(fy[:, None], fx) < 0.03] = 0
    y, x = np.unravel_index(score.reshape(3, -1).argmax(1), (h, w))
    vectors = np.rint(np.stack((fx[x] * w, fy[y] * h), axis=1)).astype(int)
    vectors[vectors[:, 0] < 0] *= -1
    return vectors


class CleanSIMForwardConsistencyLoss(nn.Module):
    """测量域干净多帧 SIM 正演调制-卷积投影一致性约束 (源自 Pg-SIM Eq. 1-2 & Eq. 9)。

    核心物理改进：
    不再将预测图回卷去拟合带离焦底雾与散粒噪声的宽场输入，而是令 pred 与 gt 同步通过相同的
    标准 9 帧结构光调制-PSF 卷积级联算子 A_{l,j}(u) = (u ⊙ I_{l,j}) * h_P，利用线性算子性质直接计算
    A_{l,j}(pred - gt) 的鲁棒 Charbonnier 残差：
    1) 显式约束莫尔混频与光学 PSF 测量域一致性；
    2) pred == gt 时严格取全局零极小值，彻底杜绝宽场雾霾拉回与画面压暗！
    """

    def __init__(
        self,
        psf_sigma_px: float = 2.0,
        carrier_freq: float = 0.19,
        modulation: float = 0.85,
        eps: float = 1e-3,
    ):
        super().__init__()
        self.carrier_freq = float(carrier_freq)
        self.modulation = float(modulation)
        self.eps = float(eps)
        base_kernel = build_gaussian_kernel_2d(sigma_px=psf_sigma_px)  # [1, 1, K, K]
        self.pad_r = base_kernel.shape[-1] // 2
        self.register_buffer("psf_kernel_9ch", base_kernel.repeat(9, 1, 1, 1))  # [9, 1, K, K]
        self._pattern_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_canonical_patterns(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device)
        cached = self._pattern_cache.get(key)
        if cached is not None:
            return cached

        yy = torch.arange(h, device=device, dtype=torch.float32)
        xx = torch.arange(w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")

        angles = (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0)
        phases = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
        frames: list[torch.Tensor] = []
        for theta in angles:
            kx = self.carrier_freq * math.cos(theta)
            ky = self.carrier_freq * math.sin(theta)
            base_phase = 2.0 * math.pi * (kx * grid_x + ky * grid_y)
            for phi in phases:
                pat = 1.0 + self.modulation * torch.cos(base_phase + phi)
                frames.append(pat)
        patterns = torch.stack(frames, dim=0).unsqueeze(0)  # [1, 9, H, W]
        self._pattern_cache[key] = patterns
        return patterns

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                carriers: torch.Tensor | None = None) -> torch.Tensor:
        diff = pred.float() - target.float()  # [B, 1, H, W]
        _, _, h, w = diff.shape
        if carriers is None:
            patterns = self._get_canonical_patterns(h, w, diff.device)
        else:
            # Paired synthetic projection, not a fit to measured raw phases.
            x = torch.arange(w, device=diff.device)
            y = torch.arange(h, device=diff.device)[:, None]
            cycles = carriers[:, :, 0, None, None] * x + carriers[:, :, 1, None, None] * y
            phases = torch.arange(3, device=diff.device)[:, None, None] / 3
            patterns = 1 + self.modulation * torch.cos(2 * math.pi * (cycles[:, :, None] + phases))
            patterns = patterns.flatten(1, 2)
        modulated_diff = diff * patterns  # [B, 9, H, W]
        padded = F.pad(modulated_diff, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
        proj_diff = F.conv2d(padded, self.psf_kernel_9ch, groups=9)
        return torch.mean(torch.sqrt(proj_diff ** 2 + self.eps ** 2))


class ForwardConfocalConsistencyLoss(nn.Module):
    """无真值 (GT-Free) 模式后备算子：前向共聚焦 PSF 回卷观测自一致性 (供 Phase 3B 无配对实测微调使用)。"""

    def __init__(self, psf_sigma_px: float = 2.0):
        super().__init__()
        psf_kernel = build_gaussian_kernel_2d(sigma_px=psf_sigma_px)
        self.pad_r = psf_kernel.shape[-1] // 2
        self.register_buffer("psf_kernel", psf_kernel)

    @staticmethod
    def _znorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = torch.sqrt(torch.var(x, dim=(-2, -1), keepdim=True, unbiased=False) + eps * eps)
        return (x - mean) / std

    def forward(self, pred: torch.Tensor, raw_9ch: torch.Tensor, bg_hat: torch.Tensor | None = None) -> torch.Tensor:
        pred_pos = F.relu(pred.float())
        confocal_obs = raw_9ch[:, :9].float().mean(dim=1, keepdim=True)
        padded = F.pad(pred_pos, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
        reblurred = F.conv2d(padded, self.psf_kernel)
        if bg_hat is not None:
            # Absolute intensity preserves the DC background, lost under z-normalization.
            return F.l1_loss(reblurred.float() + bg_hat.float(), confocal_obs)
        return F.l1_loss(self._znorm(reblurred), self._znorm(confocal_obs))


class PhysicsInformedSIMLoss(nn.Module):
    """Task4 模块化物理引导总损失封装器（融合 Pg-SIM + Hessian-SIM + Sparse-SIM，零推理开销）。

    L_total = λ_l1 * L_Charb/L1 + prior_scale * (
                  λ_grad * L_Grad + λ_fft * L_PassbandFFT + λ_fwd * L_CleanSIMPhys
                  + λ_hess * L_Hessian + λ_sparse * L_BgSparse
              ) + λ_nonneg * L_NonNeg
    支持通过 prior_scale ∈ [0, 1] 实现 Pg-SIM 三阶段物理先验课程热身调度。
    """

    def __init__(
        self,
        lambda_l1: float = 1.0,
        fg_weight: float = 2.0,
        use_charbonnier: bool = True,
        charb_eps: float = 1e-3,
        lambda_grad: float = 0.15,
        lambda_fft: float = 0.05,
        lambda_hess: float = 0.0005,
        lambda_sparse: float = 0.001,
        lambda_nonneg: float = 0.02,
        lambda_fwd: float = 0.08,
        psf_sigma_px: float = 2.0,
        hf_boost: float = 1.0,
        sparse_tau: float = 0.02,
    ):
        super().__init__()
        self.lambda_l1 = float(lambda_l1)
        self.fg_weight = max(float(fg_weight), 0.0)
        self.use_charbonnier = bool(use_charbonnier)
        self.charb_eps = float(charb_eps)
        self.lambda_grad = float(lambda_grad)
        self.lambda_fft = float(lambda_fft)
        self.lambda_hess = float(lambda_hess)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_nonneg = float(lambda_nonneg)
        self.lambda_fwd = float(lambda_fwd)

        self.grad_fn = EdgeGradientLoss(fg_weight=0.5 * self.fg_weight)
        self.fft_fn = FourierMagnitudeLoss(hf_boost=hf_boost)
        self.hess_fn = HessianContinuityLoss()
        self.sparse_pos_fn = BackgroundSparsePositivityLoss(tau=sparse_tau)
        self.clean_sim_fwd_fn = CleanSIMForwardConsistencyLoss(psf_sigma_px=psf_sigma_px)
        self.raw_confocal_fwd_fn = ForwardConfocalConsistencyLoss(psf_sigma_px=psf_sigma_px)

    def describe(self) -> str:
        """生成写入 sim_experiments.db 的紧凑损失配置摘要。"""
        base_name = "Charb" if self.use_charbonnier else "L1"
        l1_tag = f"{self.lambda_l1:g}*Fg{base_name}({self.fg_weight:g})" if self.fg_weight > 0 else f"{self.lambda_l1:g}*{base_name}"
        parts = [l1_tag]
        if self.lambda_grad > 0:
            parts.append(f"{self.lambda_grad:g}*Grad")
        if self.lambda_fft > 0:
            parts.append(f"{self.lambda_fft:g}*PbFFT")
        if self.lambda_fwd > 0:
            parts.append(f"{self.lambda_fwd:g}*SIMPhys")
        if self.lambda_hess > 0:
            parts.append(f"{self.lambda_hess:g}*Hess")
        if self.lambda_sparse > 0:
            parts.append(f"{self.lambda_sparse:g}*Sparse")
        if self.lambda_nonneg > 0:
            parts.append(f"{self.lambda_nonneg:g}*Pos")
        return "+".join(parts)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
        inp_10ch: torch.Tensor | None = None,
        prior_scale: float = 1.0,
        spatial_hess_weight: torch.Tensor | None = None,
        bg_hat: torch.Tensor | None = None,
        carriers: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_f = pred.float()
        zero = pred_f.new_zeros(())
        p_scale = float(max(0.0, prior_scale))

        if target is not None and self.lambda_l1 > 0:
            target_f = target.float()
            if self.use_charbonnier:
                err = torch.sqrt((pred_f - target_f) ** 2 + self.charb_eps ** 2)
            else:
                err = torch.abs(pred_f - target_f)

            if self.fg_weight > 0:
                # 采用 5x5 平滑结构包络加权，消除单像素散粒噪声正涨落与权重的统计相关性偏差，兼顾亮峰保护与最优 PSNR
                target_env = F.avg_pool2d(F.pad(target_f, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                pixel_w = 1.0 + self.fg_weight * torch.clamp(target_env, 0.0, 1.0)
                loss_l1 = torch.mean(pixel_w * err)
            else:
                loss_l1 = torch.mean(err)
        else:
            loss_l1 = zero

        if target is not None and self.lambda_grad > 0 and p_scale > 0:
            loss_grad = self.grad_fn(pred_f, target.float())
        else:
            loss_grad = zero

        if target is not None and self.lambda_fft > 0 and p_scale > 0:
            loss_fft = self.fft_fn(pred_f, target.float())
        else:
            loss_fft = zero

        loss_hess = (
            self.hess_fn(pred_f, spatial_weight=spatial_hess_weight)
            if (self.lambda_hess > 0 and p_scale > 0)
            else zero
        )

        if (self.lambda_sparse > 0 and p_scale > 0) or self.lambda_nonneg > 0:
            loss_sparse, loss_nonneg = self.sparse_pos_fn(pred_f)
        else:
            loss_sparse, loss_nonneg = zero, zero

        if self.lambda_fwd > 0 and p_scale > 0:
            if target is not None:
                # 监督模式: 采用 Pg-SIM Eq. 9 干净多帧 SIM 正演投影一致性 (零底雾污染、零幅度压暗)
                loss_fwd = self.clean_sim_fwd_fn(pred_f, target.float(), carriers)
            elif inp_10ch is not None:
                # 无 GT 自监督后备模式 (Phase 3B)
                loss_fwd = self.raw_confocal_fwd_fn(pred_f, inp_10ch, bg_hat)
            else:
                loss_fwd = zero
        else:
            loss_fwd = zero

        total = (
            self.lambda_l1 * loss_l1
            + self.lambda_nonneg * loss_nonneg
            + p_scale
            * (
                self.lambda_grad * loss_grad
                + self.lambda_fft * loss_fft
                + self.lambda_hess * loss_hess
                + self.lambda_sparse * loss_sparse
                + self.lambda_fwd * loss_fwd
            )
        )

        metrics = {
            "total": float(total.detach().item()),
            "l1": float(loss_l1.detach().item()),
            "grad": float(loss_grad.detach().item()),
            "fft": float(loss_fft.detach().item()),
            "hessian": float(loss_hess.detach().item()),
            "sparse": float(loss_sparse.detach().item()),
            "nonneg": float(loss_nonneg.detach().item()),
            "fwd": float(loss_fwd.detach().item()),
        }
        return total, metrics


def compute_cv_sparsity_loss(mu_pred: torch.Tensor, log_var: torch.Tensor,
                             eps: float = 1e-2, max_w: float = 10.0) -> torch.Tensor:
    """Freeze the confidence weights to penalize intensity only."""
    signal = F.relu(mu_pred.float())
    with torch.no_grad():
        cv = torch.exp(0.5 * log_var.float()) / (signal + eps)
    return (cv.clamp(0, max_w) * signal).mean()


@torch.no_grad()
def compute_optical_uncertainty_observables(
    inp_10ch: torch.Tensor,
    mu_pred: torch.Tensor,
    psf_kernel: torch.Tensor,
    bg_hat: torch.Tensor | None = None,
) -> torch.Tensor:
    """零参数解析提取 5 通道严格平移不变的局部光学物理可观测量 [B, 5, H, W] (全程 detach 喂入 Uncer. tail)：
    1) mu_clamped   : clamp(mu_pred, 0, 1)，局部预测荧光强度 (精确区分纯黑零背景与高亮度结构)；
    2) shot_proxy   : sqrt(clamp(I_mean, 0, 1) + 1e-4)，泊松散粒噪声标准差尺度 (∝ √I)；
    3) fringe_vis   : 3 方向三相正交解调的平均条纹可见度 V_mod(r) ∈ [0, 1.5] (无条纹/强离焦/散射失配时坍缩至 0)；
    4) fwd_res      : |clamp(mu_pred,0,1) * h_PSF - I_mean|，局部共聚焦 PSF 正演回卷测量残差；
    5) oob_hf_noise : 5x5 局部带外高频噪声包络 |I_mean - AvgPool3x3(I_mean)| (直接量化输入帧局部信噪比退化)。
    """
    raw9 = inp_10ch[:, :9].float().detach()
    mu_pos = torch.clamp(mu_pred.float().detach(), 0.0, 1.0)

    raw_mean = raw9.mean(dim=1, keepdim=True)
    shot_proxy = torch.sqrt(torch.clamp(raw_mean, 0.0, 1.0) + 1e-4)

    vis_sum = torch.zeros_like(raw_mean)
    for g in range(3):
        i0 = raw9[:, g * 3 + 0 : g * 3 + 1]
        i1 = raw9[:, g * 3 + 1 : g * 3 + 2]
        i2 = raw9[:, g * 3 + 2 : g * 3 + 3]
        dc_g = (i0 + i1 + i2) / 3.0
        re_g = i0 - 0.5 * (i1 + i2)
        im_g = 0.8660254 * (i1 - i2)
        amp_g = (2.0 / 3.0) * torch.sqrt(re_g * re_g + im_g * im_g + 1e-12)
        vis_g = torch.clamp(amp_g / (dc_g + 0.025), 0.0, 1.5)
        vis_sum = vis_sum + vis_g
    fringe_vis = vis_sum / 3.0

    pad_r = psf_kernel.shape[-1] // 2
    padded_mu = F.pad(mu_pos, (pad_r, pad_r, pad_r, pad_r), mode="replicate")
    reblurred = F.conv2d(padded_mu, psf_kernel.to(dtype=mu_pos.dtype, device=mu_pos.device))
    if bg_hat is not None:
        reblurred = reblurred + bg_hat.float()
    fwd_res = torch.abs(reblurred - raw_mean)

    smooth_raw = F.avg_pool2d(F.pad(raw_mean, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
    oob_hf_noise = F.avg_pool2d(
        F.pad(torch.abs(raw_mean - smooth_raw), (2, 2, 2, 2), mode="replicate"),
        kernel_size=5,
        stride=1,
    )

    return torch.cat([mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise], dim=1)


def build_aleau_adaptive_hessian_weight(
    log_var: torch.Tensor,
    min_w: float = 0.35,
    max_w: float = 2.80,
) -> torch.Tensor:
    """由冻结的偶然不确定度 σ_AleaU = exp(0.5 * s) 构造均值归一化的空间自适应 Hessian 权重 w(r)：
    - 高置信度锐利环壁/细丝 (低 σ_AleaU) -> w < 1，减弱二阶平滑以保护亚衍射 FWHM；
    - 高不确定度噪声/混叠区 (高 σ_AleaU) -> w > 1，增强二阶连续性抑制雪花伪影。
    """
    sigma = torch.exp(0.5 * torch.clamp(log_var.float().detach(), -12.0, 2.0))
    mean_sigma = torch.clamp(sigma.mean(dim=(-2, -1), keepdim=True), min=1e-5)
    rel = sigma / mean_sigma
    w = torch.clamp(rel, float(min_w), float(max_w))
    return w / torch.clamp(w.mean(dim=(-2, -1), keepdim=True), min=1e-5)


class PhysicsGuidedHeteroscedasticLoss(nn.Module):
    """Phase 2.5 (DeT Step 2) 物理引导异方差高斯负对数似然损失：
    1) 修正原论文 Eq. (2) 方差/标准差笔误，以 s_θ = log(σ_θ^2) 严格优化：
       L_spatial = mean( 0.5 * exp(-s_θ) * (I_GT - μ_θ)^2 + 0.5 * s_θ )，极值点精确满足 σ_θ^* = STD(I_GT - μ_θ)；
    2) 可选耦合 9 帧 SIM 正演测量域方差传播自洽约束 (lambda_fwd_var > 0)：
       利用线性光学算子将像素方差 σ_θ^2 投射至 9 帧条纹测量域 (I_{l,j}^2 ⊙ σ_θ^2) * h_PSF^2，
       通过尺度无偏校准锚定空间与方向分布形状，使 AleaU 严格遵守光学 PSF 传播定律且不破坏概率校准。
    """

    def __init__(
        self,
        psf_sigma_px: float = 2.0,
        carrier_freq: float = 0.19,
        modulation: float = 0.85,
        lambda_fwd_var: float = 0.15,
        min_log_var: float = -12.0,
        max_log_var: float = 2.0,
    ):
        super().__init__()
        self.lambda_fwd_var = max(0.0, float(lambda_fwd_var))
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.carrier_freq = float(carrier_freq)
        self.modulation = float(modulation)

        base_kernel = build_gaussian_kernel_2d(sigma_px=psf_sigma_px)
        self.pad_r = base_kernel.shape[-1] // 2
        sq_kernel = base_kernel ** 2
        sq_kernel = sq_kernel / torch.clamp(sq_kernel.sum(), min=1e-12)
        self.register_buffer("psf_kernel_9ch", base_kernel.repeat(9, 1, 1, 1))
        self.register_buffer("psf_sq_kernel_9ch", sq_kernel.repeat(9, 1, 1, 1))
        self._pattern_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_patterns(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device)
        cached = self._pattern_cache.get(key)
        if cached is not None:
            return cached
        yy = torch.arange(h, device=device, dtype=torch.float32)
        xx = torch.arange(w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        angles = (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0)
        phases = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
        frames = []
        for theta in angles:
            kx = self.carrier_freq * math.cos(theta)
            ky = self.carrier_freq * math.sin(theta)
            base_phase = 2.0 * math.pi * (kx * grid_x + ky * grid_y)
            for phi in phases:
                frames.append(1.0 + self.modulation * torch.cos(base_phase + phi))
        pats = torch.stack(frames, dim=0).unsqueeze(0)  # [1, 9, H, W]
        self._pattern_cache[key] = pats
        return pats

    def forward(
        self,
        mu_detached: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 与推理期 [0, 1] 物理范围严格对齐，消除负零振荡导致的背景方差高估
        mu_f = torch.clamp(mu_detached.float().detach(), 0.0, 1.0)
        tgt_f = target.float()
        s = torch.clamp(log_var.float(), self.min_log_var, self.max_log_var)

        sq_err = (tgt_f - mu_f) ** 2
        loss_spatial = torch.mean(0.5 * torch.exp(-s) * sq_err + 0.5 * s)

        if self.lambda_fwd_var > 0.0:
            _, _, h, w = s.shape
            pats = self._get_patterns(h, w, s.device)
            diff_mod = (mu_f - tgt_f) * pats
            diff_pad = F.pad(diff_mod, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
            proj_err_sq = F.conv2d(diff_pad, self.psf_kernel_9ch, groups=9) ** 2

            var_spatial = torch.exp(s)
            var_mod = (pats ** 2) * var_spatial
            var_pad = F.pad(var_mod, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
            proj_var_raw = torch.clamp(F.conv2d(var_pad, self.psf_sq_kernel_9ch, groups=9), min=1e-12)

            # 无偏空间相关因子锚定全局能量比，仅传递测量域空间几何分布约束，确保空域概率校准零偏移
            corr_scale = (proj_err_sq.mean().detach() / torch.clamp(proj_var_raw.mean().detach(), min=1e-12)).clamp(0.02, 2.0)
            proj_var = torch.clamp(corr_scale * proj_var_raw, min=1e-12)
            s_proj = torch.log(proj_var)
            loss_fwd_var = torch.mean(0.5 * (proj_err_sq / proj_var) + 0.5 * s_proj)
        else:
            loss_fwd_var = loss_spatial.new_zeros(())

        total = loss_spatial + self.lambda_fwd_var * loss_fwd_var
        return total, {
            "total": float(total.detach().item()),
            "spatial_nll": float(loss_spatial.detach().item()),
            "fwd_var_nll": float(loss_fwd_var.detach().item()),
        }
