# Task3 - DL-sLSSIM: RCAN 网络定义与权重管理工具
# 参考论文: Peng Du & Yonghong Shao et al.,
# "Deep-learning-assisted scattering structured-illumination confocal microscopy
#  for industrial super-resolution imaging", Optics Express, Vol. 34, No. 11, 2026.
#
# 核心结构 (MVP, scale=1):
# - 输入: [B, 10, H, W] = 9 帧扫描结构光原始图 (3 方向 x 3 相移) + 1 通道系统 PSF
# - 骨干: RCAN (Residual Channel Attention Network) — 浅层特征提取 + 多组 RIR (RG -> RCAB -> CA) + 长跳连
# - 输出: [B, 1, H, W] 同尺寸超分辨率重建图像 (scale=1)

from pathlib import Path
import torch
import torch.nn as nn


class CALayer(nn.Module):
    """通道注意力模块 (Channel Attention Layer)。"""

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
    """残差组 (Residual Group, RG)：堆叠多个 RCAB 并带组内短跳连。"""

    def __init__(self, channels: int = 64, num_rcab: int = 6, reduction: int = 16):
        super().__init__()
        blocks: list[nn.Module] = [RCAB(channels, reduction) for _ in range(num_rcab)]
        blocks.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DLsLSSIM_RCAN(nn.Module):
    """DL-sLSSIM 超分辨率 RCAN 网络（scale=1 同尺寸非线性解调重建）。

    输入张量: [B, 10, H, W] (9 帧结构光图像 + 1 通道系统 PSF)
    输出张量: [B, 1, H, W]
    """

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 1,
        features: int = 64,
        num_groups: int = 5,
        num_rcab: int = 6,
        reduction: int = 16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.num_groups = num_groups
        self.num_rcab = num_rcab
        self.reduction = reduction

        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=True)
        groups: list[nn.Module] = [
            ResidualGroup(features, num_rcab=num_rcab, reduction=reduction)
            for _ in range(num_groups)
        ]
        groups.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*groups)

        # scale=1 直接空域重建输出（不进行 PixelShuffle 上采样）
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        res = self.body(feat) + feat
        return self.tail(res)


def checkpoint_input_mode(checkpoint: dict) -> str:
    """读取检查点的输入模式；旧检查点按 full9 处理。"""
    return str(checkpoint.get("input_mode") or "full9")


def checkpoint_psf_source(checkpoint: dict) -> str:
    """读取检查点的 PSF 来源；旧检查点使用未标来源的合成高斯。"""
    return str(checkpoint.get("psf_source") or "gaussian")


def find_latest_slssim_checkpoint(
    model_dir: Path,
    input_mode: str | None = None,
    psf_source: str | None = None,
) -> Path | None:
    """查找最新的 DL-sLSSIM 权重；可按检查点内记录的输入模式和 PSF 来源筛选。

    旧检查点缺少 ``input_mode``/``psf_source`` 字段时分别视作
    ``full9``/``gaussian``。按 mtime 降序返回首个匹配文件；读取元数据失败的文件
    会被跳过，而不是被误当作可加载权重。
    """
    if not model_dir.exists():
        return None
    candidates = sorted(
        model_dir.glob("slssim_rcan_*.pth"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (RuntimeError, ValueError, OSError):
            continue
        if input_mode is not None and checkpoint_input_mode(checkpoint) != input_mode:
            continue
        if psf_source is not None and checkpoint_psf_source(checkpoint) != psf_source:
            continue
        return path
    return None
