# Task4 - PI-sLSSIM: 网络定义、多退化输入构造、余弦平滑滑窗推理与权重管理工具
# 严格独立于 Task3 数据路径：仅服务于 datasets/Task4/ 与 model/Task4/PI_sLSSIM/。
#
# 核心特性:
# 1. 骨干 PIDLsLSSIM_RCAN 与 Task3 DLsLSSIM_RCAN 参数字典 100% 兼容，保证消融实验零参数量干扰；
#    同时预留 proximal_steps (Phase 3A 可微近端软阈值展开头) 钩子，默认 0 保持零额外推理开销。
# 2. 支持四种输入消融模式 (--input-mode):
#    - full9:        标准 9 帧结构光 (3 方向 x 3 相位) + 1ch PSF
#    - confocal_avg: 9 帧均值复制到 9 通道 + 1ch PSF (复现 DL-sLSSIM 论文 Fig. 8 的 DL-Confocal 防幻觉消融)
#    - frames6:      少帧模式 (仅前 2 方向 x 3 相位，第 3 方向由均值填充)
#    - frames3:      极少帧模式 (每方向仅取第 1 相位帧并复制到该方向 3 通道，模拟 3x 扫描提速)
# 3. 二维余弦平滑加权滑窗推理 (Raised-Cosine Tiled Blending, 256x256, overlap=32)，适配 8 GB 显存且无分块接缝。

from pathlib import Path
import cv2
import numpy as np
from skimage import io as skio
import torch
import torch.nn as nn
import torch.nn.functional as F

from Task4.physics_priors import (
    build_gaussian_kernel_2d,
    compute_optical_uncertainty_observables,
    equalize_raw_frame_energy,
)

SUPPORTED_SIM_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
VALID_INPUT_MODES = ("full9", "confocal_avg", "frames6", "frames3")
VALID_EVAL_SPLITS = ("val", "snr_low", "snr_very_low", "mie_scattering", "zernike_aberration")


def load_grayscale_2d(path: Path) -> np.ndarray:
    """读取 8-bit/16-bit 显微图像并线性归一化为单通道 float32 [H, W] ∈ [0, 1]。"""
    arr = skio.imread(str(path))
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
        else:
            arr = arr.mean(axis=0)
    arr = arr.astype(np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin + 1e-8:
        return ((arr - vmin) / (vmax - vmin)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def load_raw_sim_stack(path: Path, expected_frames: int = 9) -> np.ndarray:
    """读取多帧原始结构光 TIFF 栈 [9, H, W] 并线性归一化至 [0, 1]。"""
    arr = skio.imread(str(path))
    if arr.ndim == 3 and arr.shape[0] != expected_frames and arr.shape[-1] == expected_frames:
        arr = np.transpose(arr, (2, 0, 1))
    if arr.ndim != 3 or arr.shape[0] != expected_frames:
        raise ValueError(f"原始 SIM 栈 {path.name} 维度应为 [{expected_frames}, H, W]，实际为 {arr.shape}。")
    arr = arr.astype(np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin + 1e-8:
        arr = (arr - vmin) / (vmax - vmin)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def resolve_task4_split_dir(project_root: Path, split: str = "val") -> Path:
    """将验证切片名映射至 datasets/Task4/ 下对应的独立目录。"""
    task4_root = project_root / "datasets" / "Task4"
    if split == "train":
        return task4_root / "train"
    if split == "val":
        return task4_root / "val"
    if split in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"):
        return task4_root / "val_stress" / split
    raise ValueError(f"不支持的 datasets/Task4 切片: {split}，可选: {VALID_EVAL_SPLITS}")


def discover_task4_samples(split_dir: Path) -> list[tuple[Path, Path]]:
    """扫描 datasets/Task4/<split>/{raw,gt}，返回严格配对的 [(raw_path, gt_path), ...]。"""
    raw_dir = split_dir / "raw"
    gt_dir = split_dir / "gt"
    if not gt_dir.exists() or not raw_dir.exists():
        return []

    raw_map = {
        p.stem: p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS
    }
    pairs: list[tuple[Path, Path]] = []
    for gt_path in sorted(p for p in gt_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS):
        raw_path = raw_map.get(gt_path.stem)
        if raw_path is not None:
            pairs.append((raw_path, gt_path))
    return pairs


def generate_confocal_psf(height: int, width: int, sigma_px: float = 2.0) -> np.ndarray:
    """生成峰值归一化的二维高斯共聚焦系统 PSF 通道 [H, W] ∈ [0, 1]。"""
    yy = np.arange(height, dtype=np.float32) - (height - 1) / 2.0
    xx = np.arange(width, dtype=np.float32) - (width - 1) / 2.0
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    sigma = max(float(sigma_px), 1e-3)
    psf = np.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    pmax = float(psf.max())
    if pmax > 0:
        psf /= pmax
    return psf


def align_raw_stack_to_size(raw_stack: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """将 9 帧原始结构光图像 [9, H_in, W_in] 双三次插值对齐至目标视场尺寸 [9, target_h, target_w]。"""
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


def compute_confocal_equiv(raw_stack_aligned: np.ndarray) -> np.ndarray:
    """计算 9 帧结构光平均后的等效共聚焦 / 宽场基准图像 [H, W]。"""
    return np.clip(raw_stack_aligned.mean(axis=0), 0.0, 1.0).astype(np.float32)


def apply_input_mode(raw_stack: np.ndarray, input_mode: str = "full9") -> np.ndarray:
    """构造不同输入消融模式下的 9 通道帧栈 [9, H, W]，保持网络第一层卷积 10 通道输入同构。"""
    if input_mode == "full9":
        return raw_stack.astype(np.float32, copy=False)
    if input_mode == "dc3":
        groups = raw_stack.reshape(3, 3, *raw_stack.shape[1:])
        return np.repeat(groups.mean(axis=1, dtype=np.float32), 3, axis=0)
    if input_mode == "confocal_avg":
        avg = raw_stack.mean(axis=0, keepdims=True).astype(np.float32)
        return np.repeat(avg, 9, axis=0)
    if input_mode == "frames6":
        out = raw_stack.astype(np.float32, copy=True)
        avg6 = out[:6].mean(axis=0, keepdims=True)
        out[6:9] = avg6
        return out
    if input_mode == "frames3":
        # 每个照明方向仅采集 1 个相位帧 (索引 0, 3, 6)，复制到对应方向的三通道槽位
        f0 = np.repeat(raw_stack[0:1], 3, axis=0)
        f1 = np.repeat(raw_stack[3:4], 3, axis=0)
        f2 = np.repeat(raw_stack[6:7], 3, axis=0)
        return np.concatenate([f0, f1, f2], axis=0).astype(np.float32)
    raise ValueError(f"未知的 input_mode={input_mode}，可选: {VALID_INPUT_MODES}")


def build_pi_slssim_input(
    raw_stack_aligned: np.ndarray,
    psf_map: np.ndarray | None = None,
    psf_sigma_px: float = 2.0,
    input_mode: str = "full9",
    frame_equalize: bool = False,
) -> np.ndarray:
    """可选执行帧间去背景能量均衡 + 输入模式变换 + 拼接第 10 通道 PSF -> [10, H, W]。"""
    proc = equalize_raw_frame_energy(raw_stack_aligned) if frame_equalize else raw_stack_aligned
    proc = apply_input_mode(proc, input_mode=input_mode)
    _, h, w = proc.shape
    if psf_map is None:
        psf = generate_confocal_psf(h, w, sigma_px=psf_sigma_px)
    else:
        psf = psf_map.astype(np.float32, copy=False)
        if psf.shape != (h, w):
            psf = cv2.resize(psf, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([proc.astype(np.float32, copy=False), psf[None, ...]], axis=0)


class CALayer(nn.Module):
    """通道注意力层 (Channel Attention Layer)。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        mid = max(4, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.avg_pool(x))


class RCAB(nn.Module):
    """残差通道注意力块 (Residual Channel Attention Block)。"""

    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            CALayer(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualGroup(nn.Module):
    """残差组 (Residual Group)：堆叠多个 RCAB 并带短跳连。"""

    def __init__(self, channels: int = 64, num_rcab: int = 6, reduction: int = 16):
        super().__init__()
        blocks: list[nn.Module] = [RCAB(channels, reduction) for _ in range(num_rcab)]
        blocks.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class UnrolledProximalRefinement(nn.Module):
    """Phase 3A 预留扩展模块：展开式可微近端稀疏-前向一致性精炼步 (默认 proximal_steps=0 不启用)。"""

    def __init__(self, psf_sigma_px: float = 2.0):
        super().__init__()
        kernel = build_gaussian_kernel_2d(sigma_px=psf_sigma_px)
        self.pad_r = kernel.shape[-1] // 2
        self.register_buffer("psf_kernel", kernel)
        self.step_eta = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.soft_thresh = nn.Parameter(torch.tensor(0.002, dtype=torch.float32))

    def forward(self, y: torch.Tensor, raw_mean: torch.Tensor) -> torch.Tensor:
        y_f = F.relu(y)
        padded = F.pad(y_f, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
        ay = F.conv2d(padded, self.psf_kernel)
        res = ay - raw_mean
        res_pad = F.pad(res, (self.pad_r, self.pad_r, self.pad_r, self.pad_r), mode="replicate")
        grad_data = F.conv2d(res_pad, self.psf_kernel)
        eta = torch.clamp(self.step_eta, 0.0, 0.25)
        tau = torch.clamp(self.soft_thresh, 0.0, 0.05)
        return F.relu(y_f - eta * grad_data - tau)


class PhysicsGuidedUncertaintyHead(nn.Module):
    """Phase 2.5 物理可观测量引导的轻量级偶然不确定度预测头 (Uncer. tail)。

    输入由主干深层特征与 5 通道光学观测量拼接而成；
    当 use_physics_guidance=False 时将物理通道置零退化为原论文纯黑盒 BayesDL 头，保持同参数量公平消融。
    输出有界对数方差 log_var = log(σ_AleaU^2) ∈ [-12.0, 2.0]。
    """

    def __init__(
        self,
        features: int = 64,
        hidden_dim: int = 32,
        use_physics_guidance: bool = True,
        psf_sigma_px: float = 2.0,
        min_log_var: float = -12.0,
        max_log_var: float = 2.0,
    ):
        super().__init__()
        self.use_physics_guidance = bool(use_physics_guidance)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.register_buffer("psf_kernel", build_gaussian_kernel_2d(sigma_px=psf_sigma_px))

        self.net = nn.Sequential(
            nn.Conv2d(features + 5, hidden_dim, kernel_size=1, bias=True),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=True),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1, bias=True),
        )
        # 初始化末端对数方差偏置为 -7.0 (对应初始 σ ≈ exp(-3.5) ≈ 0.03)，保证 DeT Step 2 初期梯度平稳
        last_conv = self.net[-1]
        if isinstance(last_conv, nn.Conv2d):
            nn.init.normal_(last_conv.weight, mean=0.0, std=1e-3)
            if last_conv.bias is not None:
                nn.init.constant_(last_conv.bias, -7.0)

    def forward(
        self,
        backbone_feat: torch.Tensor,
        inp_10ch: torch.Tensor,
        mu_pred: torch.Tensor,
        bg_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 采用严格局部 17x17 邻域高通去直流，既滤除 CALayer 分块全局池化偏移 (100% 消除滑窗方块伪影)，又保持逐像素平移不变性
        local_dc = F.avg_pool2d(F.pad(backbone_feat, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        feat_local = backbone_feat - local_dc
        if self.use_physics_guidance:
            phys_obs = compute_optical_uncertainty_observables(inp_10ch, mu_pred, self.psf_kernel, bg_hat)
            phys_obs = phys_obs.to(dtype=feat_local.dtype, device=feat_local.device)
        else:
            b, _, h, w = feat_local.shape
            phys_obs = torch.zeros((b, 5, h, w), dtype=feat_local.dtype, device=feat_local.device)
        fused = torch.cat([feat_local, phys_obs], dim=1)
        log_var = self.net(fused)
        return torch.clamp(log_var, self.min_log_var, self.max_log_var)


class PIDLsLSSIM_RCAN(nn.Module):
    """Task4 物理约束 DL-sLSSIM RCAN 网络 (scale=1)，兼容 Phase 2.5 PG-Bayes 双头扩展。

    当 proximal_steps=0 且 enable_uncertainty_head=False (默认) 时，state_dict 与 Task3 DLsLSSIM_RCAN
    完全同构，既支持直接热启动也确保消融对比无任何额外网络容量或推理耗时开销。
    """

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 1,
        features: int = 64,
        num_groups: int = 5,
        num_rcab: int = 6,
        reduction: int = 16,
        proximal_steps: int = 0,
        psf_sigma_px: float = 2.0,
        enable_uncertainty_head: bool = False,
        phys_guide_uncer: bool = True,
        enable_bg_branch: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.num_groups = num_groups
        self.num_rcab = num_rcab
        self.reduction = reduction
        self.proximal_steps = proximal_steps
        self.enable_uncertainty_head = bool(enable_uncertainty_head)
        self.phys_guide_uncer = bool(phys_guide_uncer)

        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=True)
        groups: list[nn.Module] = [
            ResidualGroup(features, num_rcab=num_rcab, reduction=reduction)
            for _ in range(num_groups)
        ]
        groups.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*groups)
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=True),
        )

        if proximal_steps > 0:
            self.proximal_blocks = nn.ModuleList(
                [UnrolledProximalRefinement(psf_sigma_px=psf_sigma_px) for _ in range(proximal_steps)]
            )
        else:
            self.proximal_blocks = None

        if self.enable_uncertainty_head:
            self.uncer_tail: PhysicsGuidedUncertaintyHead | None = PhysicsGuidedUncertaintyHead(
                features=features,
                use_physics_guidance=self.phys_guide_uncer,
                psf_sigma_px=psf_sigma_px,
            )
        else:
            self.uncer_tail = None

        self.bg_branch = None
        if enable_bg_branch:
            self.bg_branch = nn.Sequential(
                nn.AvgPool2d(16, ceil_mode=True),
                nn.Conv2d(features, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 1, 3, padding=1), nn.ReLU(),
            )
            nn.init.normal_(self.bg_branch[-2].weight, std=0.001)
            nn.init.constant_(self.bg_branch[-2].bias, 0.02)

    def _forward_backbone_and_mean(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.head(x)
        res = self.body(feat) + feat
        out = self.tail(res)
        if self.proximal_blocks is not None:
            raw_mean = x[:, :9].mean(dim=1, keepdim=True)
            for blk in self.proximal_blocks:
                out = blk(out, raw_mean)
        return res, out, feat

    def _background(self, feat: torch.Tensor) -> torch.Tensor | None:
        if self.bg_branch is None:
            return None
        return F.interpolate(self.bg_branch(feat.detach()), size=feat.shape[-2:],
                             mode="bilinear", align_corners=False)

    def forward_with_background(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, out, feat = self._forward_backbone_and_mean(x)
        return out, self._background(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, out, _ = self._forward_backbone_and_mean(x)
        return out

    def forward_with_uncertainty(
        self,
        x: torch.Tensor,
        detach_backbone_for_uncer: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """同时返回超分预测均值 mu [B, 1, H, W] 与对数方差 log_var [B, 1, H, W]。"""
        if self.uncer_tail is None:
            raise RuntimeError("当前 PIDLsLSSIM_RCAN 未启用 enable_uncertainty_head=True。")
        res, out, feat = self._forward_backbone_and_mean(x)
        feat_for_u = res.detach() if detach_backbone_for_uncer else res
        log_var = self.uncer_tail(feat_for_u, x, out, self._background(feat))
        return out, log_var


def _build_raised_cosine_window(h: int, w: int) -> np.ndarray:
    """构建带安全底值 [0.15, 1.0] 的二维余弦平滑融合窗，消除滑窗分块拼接边界伪影。"""
    wy = 0.15 + 0.85 * np.hanning(max(h, 2)).astype(np.float32)
    wx = 0.15 + 0.85 * np.hanning(max(w, 2)).astype(np.float32)
    if h == 1:
        wy = np.ones(1, dtype=np.float32)
    if w == 1:
        wx = np.ones(1, dtype=np.float32)
    return np.outer(wy, wx).astype(np.float32)


@torch.no_grad()
def infer_tiled_raised_cosine(
    model: nn.Module,
    raw_stack_aligned: np.ndarray,
    device: torch.device,
    psf_sigma_px: float = 2.0,
    input_mode: str = "full9",
    frame_equalize: bool = False,
    tile_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """对任意大图 (如 1004x1004) 执行二维余弦平滑滑窗推理，严格适配 8 GB 显存。"""
    model.eval()
    # 先在整图尺度完成帧间去背景总能量均衡与输入模式变换，保证各分块间全局亮度一致
    proc_full = equalize_raw_frame_energy(raw_stack_aligned) if frame_equalize else raw_stack_aligned
    proc_full = apply_input_mode(proc_full, input_mode=input_mode)

    _, h, w = proc_full.shape
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if h <= tile_size and w <= tile_size:
        psf = generate_confocal_psf(h, w, sigma_px=psf_sigma_px)
        inp = np.concatenate([proc_full, psf[None, ...]], axis=0)
        tensor_in = torch.from_numpy(inp[None, ...]).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            pred = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    psf_tile = generate_confocal_psf(tile_size, tile_size, sigma_px=psf_sigma_px)
    win_tile = _build_raised_cosine_window(tile_size, tile_size)

    out_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    step = max(1, tile_size - overlap)

    ys = list(range(0, max(1, h - tile_size + 1), step))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y in ys:
        y2 = min(y + tile_size, h)
        for x in xs:
            x2 = min(x + tile_size, w)
            th, tw = y2 - y, x2 - x
            tile_raw = proc_full[:, y:y2, x:x2]
            if th == tile_size and tw == tile_size:
                psf_cur = psf_tile
                win_cur = win_tile
            else:
                psf_cur = generate_confocal_psf(th, tw, sigma_px=psf_sigma_px)
                win_cur = _build_raised_cosine_window(th, tw)

            inp = np.concatenate([tile_raw, psf_cur[None, ...]], axis=0)
            tensor_in = torch.from_numpy(inp[None, ...]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred_tile = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()

            out_sum[y:y2, x:x2] += pred_tile * win_cur
            weight_sum[y:y2, x:x2] += win_cur

    pred = out_sum / np.maximum(weight_sum, 1e-6)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def _infer_single_snapshot_mean_and_std_tiled(
    model: PIDLsLSSIM_RCAN,
    proc_full: np.ndarray,
    device: torch.device,
    psf_sigma_px: float = 2.0,
    tile_size: int = 256,
    overlap: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """对当前单个后验快照在整图上执行余弦平滑滑窗推理，同时输出 (mu_k, sigma_alea_k)。"""
    model.eval()
    _, h, w = proc_full.shape
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if h <= tile_size and w <= tile_size:
        psf = generate_confocal_psf(h, w, sigma_px=psf_sigma_px)
        inp = np.concatenate([proc_full, psf[None, ...]], axis=0)
        tensor_in = torch.from_numpy(inp[None, ...]).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            mu_t, lv_t = model.forward_with_uncertainty(tensor_in, detach_backbone_for_uncer=True)
        mu_np = np.clip(mu_t.squeeze(0).squeeze(0).float().cpu().numpy(), 0.0, 1.0).astype(np.float32)
        sig_np = np.exp(0.5 * lv_t.squeeze(0).squeeze(0).float().cpu().numpy()).astype(np.float32)
        return mu_np, sig_np

    psf_tile = generate_confocal_psf(tile_size, tile_size, sigma_px=psf_sigma_px)
    win_tile = _build_raised_cosine_window(tile_size, tile_size)

    mu_sum = np.zeros((h, w), dtype=np.float32)
    sig_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    step = max(1, tile_size - overlap)

    ys = list(range(0, max(1, h - tile_size + 1), step))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y in ys:
        y2 = min(y + tile_size, h)
        for x in xs:
            x2 = min(x + tile_size, w)
            th, tw = y2 - y, x2 - x
            tile_raw = proc_full[:, y:y2, x:x2]
            if th == tile_size and tw == tile_size:
                psf_cur = psf_tile
                win_cur = win_tile
            else:
                psf_cur = generate_confocal_psf(th, tw, sigma_px=psf_sigma_px)
                win_cur = _build_raised_cosine_window(th, tw)

            inp = np.concatenate([tile_raw, psf_cur[None, ...]], axis=0)
            tensor_in = torch.from_numpy(inp[None, ...]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                mu_tile_t, lv_tile_t = model.forward_with_uncertainty(tensor_in, detach_backbone_for_uncer=True)

            mu_tile = mu_tile_t.squeeze(0).squeeze(0).float().cpu().numpy()
            sig_tile = np.exp(0.5 * lv_tile_t.squeeze(0).squeeze(0).float().cpu().numpy())

            mu_sum[y:y2, x:x2] += mu_tile * win_cur
            sig_sum[y:y2, x:x2] += sig_tile * win_cur
            weight_sum[y:y2, x:x2] += win_cur

    denom = np.maximum(weight_sum, 1e-6)
    mu_full = np.clip(mu_sum / denom, 0.0, 1.0).astype(np.float32)
    sig_full = np.maximum(sig_sum / denom, 1e-6).astype(np.float32)
    return mu_full, sig_full


@torch.no_grad()
def infer_mc_tiled_raised_cosine(
    model: PIDLsLSSIM_RCAN,
    raw_stack_aligned: np.ndarray,
    device: torch.device,
    posterior_snapshots: list[dict[str, torch.Tensor]] | None = None,
    psf_sigma_px: float = 2.0,
    input_mode: str = "full9",
    frame_equalize: bool = False,
    tile_size: int = 256,
    overlap: int = 32,
    bg_gate_tau: float = 0.016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对 K 组 SGLD 物理后验快照执行蒙特卡洛余弦滑窗推理 (适配 8 GB 显存)：
    返回:
    - pred_mean : (1/K) Σ_k μ_{θ^(k)}            [H, W] ∈ [0, 1]
    - alea_std  : (1/K) Σ_k σ_{θ^(k)}            [H, W] (偶然不确定度 AleaU)
    - epis_std  : sqrt((1/K) Σ_k (μ_{θ^(k)}-μ)^2) [H, W] (认知不确定度 EpisU)
    """
    proc_full = equalize_raw_frame_energy(raw_stack_aligned) if frame_equalize else raw_stack_aligned
    proc_full = apply_input_mode(proc_full, input_mode=input_mode)

    if not posterior_snapshots:
        mu_single, sig_single = _infer_single_snapshot_mean_and_std_tiled(
            model,
            proc_full,
            device=device,
            psf_sigma_px=psf_sigma_px,
            tile_size=tile_size,
            overlap=overlap,
        )
        return mu_single, sig_single, np.zeros_like(mu_single, dtype=np.float32)

    mu_list: list[np.ndarray] = []
    sig_list: list[np.ndarray] = []
    for snap_state in posterior_snapshots:
        model.load_state_dict(snap_state, strict=False)
        mu_k, sig_k = _infer_single_snapshot_mean_and_std_tiled(
            model,
            proc_full,
            device=device,
            psf_sigma_px=psf_sigma_px,
            tile_size=tile_size,
            overlap=overlap,
        )
        mu_list.append(mu_k)
        sig_list.append(sig_k)

    mu_arr = np.stack(mu_list, axis=0)
    sig_arr = np.stack(sig_list, axis=0)
    pred_mean = np.clip(np.mean(mu_arr, axis=0), 0.0, 1.0).astype(np.float32)
    if bg_gate_tau > 0.0:
        # 轻量背景软门控：仅平滑衰减 < bg_gate_tau 的 cSGLD 零点整流底噪，对 >= bg_gate_tau 的真实结构零衰减
        pred_mean = (pred_mean * np.clip(pred_mean / float(bg_gate_tau), 0.0, 1.0)).astype(np.float32)
    alea_std = np.mean(sig_arr, axis=0).astype(np.float32)
    epis_std = np.std(mu_arr, axis=0).astype(np.float32)
    return pred_mean, alea_std, epis_std


def find_latest_bayes_checkpoint(model_dir: Path, variant_tag: str = "") -> Path | None:
    """在 model/Task4/PI_sLSSIM/ 下按修改时间降序查找最新匹配的 pg_bayes_slssim_*.pth 权重包。"""
    if not model_dir.exists():
        return None
    pattern = f"pg_bayes_slssim_{variant_tag}_*.pth" if variant_tag else "pg_bayes_slssim_*.pth"
    candidates = sorted(
        model_dir.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def find_latest_pi_checkpoint(model_dir: Path, variant_tag: str = "") -> Path | None:
    """在 model/Task4/PI_sLSSIM/ 下按修改时间降序查找最新匹配权重。"""
    if not model_dir.exists():
        return None
    pattern = f"pi_slssim_{variant_tag}_*.pth" if variant_tag else "pi_slssim_*.pth"
    candidates = sorted(
        model_dir.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None
