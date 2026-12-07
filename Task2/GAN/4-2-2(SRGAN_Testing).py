# 4.2.2 SRGAN 模型推理实战：加载 model/ 下的 SRGAN 生成器权重进行 4 倍超分辨率放大
# 演示训练完成后，如何直接加载 SRGenerator 权重将 input/ 图像放大 4 倍并输出对比图。

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


def hwc_to_chw_tensor(img_rgb_float: np.ndarray) -> torch.Tensor:
    """将 [H, W, C] NumPy 图像转换为 [C, H, W] PyTorch 张量。"""
    return torch.from_numpy(img_rgb_float).permute(2, 0, 1).contiguous()


def chw_tensor_to_hwc_uint8(tensor_chw: torch.Tensor) -> np.ndarray:
    """将 [C, H, W] 张量 ([0, 1]) 转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int = 64, scale: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# 注意：推理时只需搭建生成器 (SRGenerator) 空壳，不需要判别器
class SRGenerator(nn.Module):
    def __init__(self, num_res_blocks: int = 8):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.PReLU(),
        )
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])
        self.mid_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
        )
        self.upsample = nn.Sequential(
            UpsampleBlock(64, scale=2),
            UpsampleBlock(64, scale=2),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=9, padding=4),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        res = self.mid_conv(self.res_blocks(feat))
        out = self.upsample(feat + res)
        return self.tail(out)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备: {device}")

    # 1. 定位根目录下的 model/、datasets/val/ 与 output/Task2/<当前脚本名>/
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent.parent
    model_dir = project_root / "model"
    input_dir = project_root / "datasets" / "val"
    output_dir = project_root / "output" / "Task2" / script_path.stem
    model_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. 自动扫描 model/ 下的 SRGAN 权重文件（优先匹配含 srgan，按修改时间选最新版）
    all_models = sorted(
        (p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"}),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    srgan_models = [p for p in all_models if "srgan" in p.stem.lower()]
    model_files = srgan_models or all_models
    if not model_files:
        raise FileNotFoundError(
            f"在 {model_dir} 中未找到任何 SRGAN 模型文件（请放入 srgan_generator_best.pth）。"
        )
    model_path = model_files[0]
    print(f"正在加载生成器权重: {model_path.name}")

    # 3. 创建生成器空壳 -> 加载权重 -> 切换为评估模式 (eval)
    netG = SRGenerator(num_res_blocks=8).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    netG.load_state_dict(state_dict)
    netG.eval()

    # 4. 自动扫描 input/ 下的所有图片，执行 4 倍超分辨率放大
    supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_files = (
        sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in supported_exts
        )
        if input_dir.exists()
        else []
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

            # 输入 [1, 3, H, W] -> SRGAN 输出 [1, 3, 4H, 4W] ([-1, 1])
            input_tensor = hwc_to_chw_tensor(rgb_float).unsqueeze(0).to(device)
            sr_neg1_1 = netG(input_tensor)
            sr_01 = (sr_neg1_1.squeeze(0) + 1.0) * 0.5
            sr_rgb = chw_tensor_to_hwc_uint8(sr_01)

            out_img_path = output_dir / f"{img_path.stem}_srgan_4x.png"
            cv2.imwrite(str(out_img_path), cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR))

            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(rgb_uint8)
            axes[0].set_title(f"Input ({w}x{h})")
            axes[0].axis("off")

            axes[1].imshow(sr_rgb)
            axes[1].set_title(f"SRGAN 4x ({w * 4}x{h * 4})")
            axes[1].axis("off")

            fig.tight_layout()
            cmp_path = output_dir / f"{img_path.stem}_srgan_comparison.png"
            fig.savefig(cmp_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            print(f"4x 放大完成: {img_path.name} ({w}x{h}) -> {out_img_path.name} ({w * 4}x{h * 4})")

    print(f"所有 SRGAN 推理结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
