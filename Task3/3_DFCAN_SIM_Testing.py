# Task3 - 3: DFCAN-SIM 结构光超分辨率独立推理脚本
# 自动从 model/ 加载含 sim 的权重文件，对 datasets/sim/val/raw/ 中的 9 帧结构光 TIFF 栈（或 gt/ 仿真输入）进行 2 倍超分重建。

from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.sim_physics import (
    SUPPORTED_SIM_EXTS,
    compute_widefield_2x,
    discover_sim_samples,
    load_grayscale_2d,
    load_raw_sim_stack,
    simulate_sim_raw_stack,
)


class FCALayer(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.conv_freq = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_amp = torch.abs(torch.fft.fft2(x)) + 1e-8
        freq_map = self.conv_freq(torch.pow(fft_amp, 0.1))
        return x * self.fc(self.avg_pool(freq_map))


class FCAB(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            FCALayer(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualFCAGroup(nn.Module):
    def __init__(self, channels: int = 64, num_blocks: int = 4, reduction: int = 16):
        super().__init__()
        self.body = nn.Sequential(*[FCAB(channels, reduction) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DFCANSIM(nn.Module):
    def __init__(
        self,
        num_frames: int = 9,
        features: int = 64,
        num_groups: int = 4,
        num_blocks: int = 4,
        scale: int = 2,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(num_frames, features, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.groups = nn.Sequential(
            *[ResidualFCAGroup(features, num_blocks=num_blocks) for _ in range(num_groups)]
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.GELU(),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(features, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, raw_stack: torch.Tensor) -> torch.Tensor:
        shallow = self.head(raw_stack)
        deep = shallow + self.groups(shallow)
        return self.tail(self.upsample(deep))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备: {device}")

    model_dir = PROJECT_ROOT / "model"
    val_dir = PROJECT_ROOT / "datasets" / "sim" / "val"
    raw_dir = val_dir / "raw"
    output_dir = PROJECT_ROOT / "output" / "Task3" / SCRIPT_PATH.stem
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 按修改时间倒序扫描 model/ 下含 sim 的权重文件，自动加载最新训练的版本
    sim_models = sorted(
        (p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"} and "sim" in p.stem.lower()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not sim_models:
        raise FileNotFoundError(
            f"在 {model_dir} 中未找到 SIM 模型权重（请先训练并将 sim_dfcan_best.pth 放入 model/）。"
        )
    model_path = sim_models[0]
    print(f"正在加载 DFCAN-SIM 模型权重: {model_path.name}")

    model = DFCANSIM(num_frames=9, features=64, num_groups=4, num_blocks=4, scale=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # 优先直接读取 datasets/sim/val/raw/ 下的真实 9 帧 TIFF 栈；若无则尝试从 gt/ 物理合成测试
    raw_only_files = (
        sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SIM_EXTS)
        if raw_dir.exists()
        else []
    )
    paired_samples = discover_sim_samples(val_dir) if not raw_only_files else []
    if not raw_only_files and not paired_samples:
        raise FileNotFoundError(
            f"在 {raw_dir} 或 {val_dir / 'gt'} 中未找到任何待推理 SIM 数据。"
        )

    rng = np.random.default_rng(42)
    with torch.no_grad():
        if raw_only_files:
            items = [(p.stem, load_raw_sim_stack(p, expected_frames=9)) for p in raw_only_files]
        else:
            items = []
            for raw_p, gt_p in paired_samples:
                if raw_p is not None:
                    stack = load_raw_sim_stack(raw_p, expected_frames=9)
                else:
                    gt = load_grayscale_2d(gt_p)
                    h2, w2 = gt.shape
                    stack = simulate_sim_raw_stack(gt[: (h2 // 2) * 2, : (w2 // 2) * 2], rng=rng)
                items.append((gt_p.stem, stack))

        for stem, raw_stack in items:
            wf_2x = compute_widefield_2x(raw_stack)
            raw_tensor = torch.from_numpy(raw_stack).unsqueeze(0).float().to(device)
            sr_2x = model(raw_tensor).squeeze(0).squeeze(0).cpu().clamp(0.0, 1.0).numpy()

            out_path = output_dir / f"{stem}_dfcan_sim_2x.png"
            cv2.imwrite(str(out_path), (sr_2x * 255.0).round().astype(np.uint8))

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(raw_stack[0], cmap="inferno")
            axes[0].set_title("Raw SIM Frame #1")
            axes[0].axis("off")

            axes[1].imshow(wf_2x, cmap="inferno")
            axes[1].set_title("Widefield 2x")
            axes[1].axis("off")

            axes[2].imshow(sr_2x, cmap="inferno")
            axes[2].set_title("DFCAN-SIM 2x")
            axes[2].axis("off")

            fig.tight_layout()
            fig.savefig(output_dir / f"{stem}_sim_infer_comparison.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

            print(f"SIM 推理完成: {stem} -> {out_path.name} {sr_2x.shape}")

    print(f"所有 SIM 推理结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
