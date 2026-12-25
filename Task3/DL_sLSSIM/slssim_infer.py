# Task3 - DL-sLSSIM: 共享的分块推理实现
# 训练内验证、独立测试和 Task3 消融脚本共用这一入口，避免三套分块逻辑漂移。

import numpy as np
import torch
import torch.nn as nn

from Task3.DL_sLSSIM.slssim_physics import build_slssim_input, generate_confocal_psf


@torch.no_grad()
def predict_full_image_tiled(
    model: nn.Module,
    raw_stack_aligned: np.ndarray,
    device: torch.device,
    psf_sigma_px: float = 2.0,
    tile_size: int = 256,
    overlap: int = 32,
    input_mode: str = "full9",
    psf_source: str = "gaussian",
    psf_map: np.ndarray | None = None,
) -> np.ndarray:
    """对任意尺寸对齐后的输入栈执行滑窗分块推理，返回 [H, W] 的 [0, 1] 预测。

    PSF 与输入消融参数必须来自检查点/训练配置，不能由评测调用方临时猜测。
    分块时同一 PSF 先验按块大小建立；这与旧 Task3 的滑窗口径一致。
    """
    model.eval()
    _, h, w = raw_stack_aligned.shape
    if h <= tile_size and w <= tile_size:
        inp = build_slssim_input(
            raw_stack_aligned,
            psf_map=psf_map,
            psf_sigma_px=psf_sigma_px,
            input_mode=input_mode,
            psf_source=psf_source,
        )
        tensor_in = torch.from_numpy(inp[None, ...]).to(device)
        pred = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    psf_tile = (
        generate_confocal_psf(tile_size, tile_size, sigma_px=psf_sigma_px)
        if psf_source == "gaussian"
        else psf_map
    )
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
            tile_raw = raw_stack_aligned[:, y:y2, x:x2]
            th, tw = y2 - y, x2 - x
            if th == tile_size and tw == tile_size:
                psf_cur = psf_tile
            elif psf_source == "gaussian":
                psf_cur = generate_confocal_psf(th, tw, psf_sigma_px)
            else:
                psf_cur = psf_map
            inp = build_slssim_input(
                tile_raw,
                psf_map=psf_cur,
                psf_sigma_px=psf_sigma_px,
                input_mode=input_mode,
                psf_source=psf_source,
            )
            tensor_in = torch.from_numpy(inp[None, ...]).to(device)
            pred_tile = model(tensor_in).squeeze(0).squeeze(0).float().cpu().numpy()
            out_sum[y:y2, x:x2] += pred_tile
            weight_sum[y:y2, x:x2] += 1.0

    pred = out_sum / np.maximum(weight_sum, 1.0)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)
