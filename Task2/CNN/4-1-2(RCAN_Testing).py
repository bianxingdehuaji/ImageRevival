# 4.1.2 RCAN 模型独立推理脚本：加载 model/ 下的 RCAN 权重对 datasets/val/ 图像执行 2 倍超分辨率放大

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


def hwc_to_chw_tensor(img_rgb_float: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_rgb_float).permute(2, 0, 1).contiguous()


def chw_tensor_to_hwc_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


class CALayer(nn.Module):
    def __init__(self, channels: int = 64, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.avg_pool(x))


class RCAB(nn.Module):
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
    def __init__(self, channels: int = 64, num_rcab: int = 6, reduction: int = 16):
        super().__init__()
        blocks: list[nn.Module] = [RCAB(channels, reduction) for _ in range(num_rcab)]
        blocks.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class RCAN(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        features: int = 64,
        num_groups: int = 4,
        num_rcab: int = 6,
        reduction: int = 16,
        scale: int = 2,
    ):
        super().__init__()
        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
        groups: list[nn.Module] = [
            ResidualGroup(features, num_rcab=num_rcab, reduction=reduction)
            for _ in range(num_groups)
        ]
        groups.append(nn.Conv2d(features, features, kernel_size=3, padding=1))
        self.rir_body = nn.Sequential(*groups)

        upsample_layers: list[nn.Module] = []
        if scale in (2, 3):
            upsample_layers.append(nn.Conv2d(features, features * (scale ** 2), kernel_size=3, padding=1))
            upsample_layers.append(nn.PixelShuffle(scale))
        elif scale == 4:
            for _ in range(2):
                upsample_layers.append(nn.Conv2d(features, features * 4, kernel_size=3, padding=1))
                upsample_layers.append(nn.PixelShuffle(2))
        else:
            raise ValueError(f"不支持的上采样倍数: {scale}")

        self.upsample = nn.Sequential(*upsample_layers)
        self.tail = nn.Conv2d(features, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.head(x)
        deep = shallow + self.rir_body(shallow)
        return self.tail(self.upsample(deep))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备: {device}")

    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent.parent
    model_dir = project_root / "model"
    input_dir = project_root / "datasets" / "val"
    output_dir = project_root / "output" / "Task2" / script_path.stem
    model_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_models = sorted(
        (p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"}),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    rcan_models = [p for p in all_models if "rcan" in p.stem.lower()]
    model_files = rcan_models or all_models
    if not model_files:
        raise FileNotFoundError(
            f"在 {model_dir} 中未找到任何 RCAN 模型文件（请放入 rcan_best.pth）。"
        )
    model_path = model_files[0]
    print(f"正在加载 RCAN 模型权重: {model_path.name}")

    scale = 2
    model = RCAN(in_channels=3, features=64, num_groups=4, num_rcab=6, reduction=16, scale=scale).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in supported_exts
    )
    if not image_files:
        raise FileNotFoundError(
            f"在 {input_dir} 中未找到任何图片（支持格式: {', '.join(sorted(supported_exts))}）。"
        )

    with torch.no_grad():
        for img_path in image_files:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                print(f"跳过无法解码的文件: {img_path.name}")
                continue
            rgb_uint8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb_uint8.shape
            rgb_float = rgb_uint8.astype(np.float32) / 255.0

            input_tensor = hwc_to_chw_tensor(rgb_float).unsqueeze(0).to(device)
            sr_tensor = model(input_tensor)
            sr_rgb = chw_tensor_to_hwc_uint8(sr_tensor.squeeze(0))

            out_img_path = output_dir / f"{img_path.stem}_rcan_{scale}x.png"
            cv2.imwrite(str(out_img_path), cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR))

            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(rgb_uint8)
            axes[0].set_title(f"Input ({w}x{h})")
            axes[0].axis("off")

            axes[1].imshow(sr_rgb)
            axes[1].set_title(f"RCAN {scale}x ({w * scale}x{h * scale})")
            axes[1].axis("off")

            fig.tight_layout()
            fig.savefig(output_dir / f"{img_path.stem}_rcan_comparison.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

            print(f"{scale}x 放大完成: {img_path.name} ({w}x{h}) -> {out_img_path.name} ({w * scale}x{h * scale})")

    print(f"所有 RCAN 推理结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
