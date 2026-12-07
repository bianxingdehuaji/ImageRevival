# 3.2.5 DnCNN 模型推理实战：加载 model/ 下的 DnCNN .pth 权重并直接用于图像去噪
# 演示训练完成后，如何在不重新训练的情况下，加载 DnCNN 权重对 input/ 图像直接去噪。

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
    """将 [C, H, W] PyTorch 张量转回 [H, W, C] uint8 RGB 图像。"""
    img = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)


# 注意：.pth 文件里只保存了权重参数，推理前仍需先定义同款 17 层 DnCNN 结构
class DnCNN(nn.Module):
    def __init__(self, channels: int = 3, num_layers: int = 17, features: int = 64):
        super().__init__()
        layers: list[nn.Module] = []
        layers.append(nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=True))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=True))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        noise_pred = self.dncnn(y)
        return y - noise_pred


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

    # 2. 自动扫描 model/ 文件夹下的 DnCNN 权重文件（优先匹配含 dncnn，按修改时间选最新版）
    all_models = sorted(
        (p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"}),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    dncnn_models = [p for p in all_models if "dncnn" in p.stem.lower()]
    model_files = dncnn_models or all_models
    if not model_files:
        raise FileNotFoundError(
            f"在 {model_dir} 中未找到任何 DnCNN 模型文件（请放入 dncnn_best.pth）。"
        )
    model_path = model_files[0]
    print(f"正在加载模型权重: {model_path.name}")

    # 3. 创建模型空壳 -> 加载权重 -> 切换为评估模式 (eval)
    model = DnCNN(channels=3, num_layers=17, features=64).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 4. 自动扫描 input/ 文件夹下的所有图片并逐张去噪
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
            rgb_float = rgb_uint8.astype(np.float32) / 255.0

            # [H, W, C] -> [C, H, W] -> [1, C, H, W]
            input_tensor = hwc_to_chw_tensor(rgb_float).unsqueeze(0).to(device)
            denoised_tensor = model(input_tensor)
            denoised_rgb = chw_tensor_to_hwc_uint8(denoised_tensor.squeeze(0))

            # 保存去噪后的单图
            out_img_path = output_dir / f"{img_path.stem}_denoised.png"
            cv2.imwrite(str(out_img_path), cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2BGR))

            # 保存输入 vs DnCNN 去噪并排对比图
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(rgb_uint8)
            axes[0].set_title("Input")
            axes[0].axis("off")

            axes[1].imshow(denoised_rgb)
            axes[1].set_title(f"Denoised ({model_path.stem})")
            axes[1].axis("off")

            fig.tight_layout()
            cmp_path = output_dir / f"{img_path.stem}_denoised_comparison.png"
            fig.savefig(cmp_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            print(f"去噪完成: {img_path.name} -> {out_img_path.name}")

    print(f"所有去噪结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
