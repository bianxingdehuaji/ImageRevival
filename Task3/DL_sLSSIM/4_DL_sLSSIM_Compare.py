# Task3 - DL-sLSSIM: 两个检查点的逐视野配对验证
#
# 目的：固定 Task3 验证集，用同一份 GT/raw 重新推理两个检查点，报告平均指标、
# 配对差及按视野 bootstrap 区间。只打印，不写数据库、图像或检查点。
# 注意：忠实复现仍受作者 RCAN 配置/工业数据/实测 PSF 不可得的限制；本脚本只比较
# 实际可加载的检查点，不把任意一个模型自动称为论文的忠实复现。

import argparse
from pathlib import Path
import sys

import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task3.DL_sLSSIM.slssim_infer import predict_full_image_tiled
from Task3.DL_sLSSIM.slssim_model import (
    DLsLSSIM_RCAN,
    checkpoint_input_mode,
    checkpoint_psf_source,
)
from Task3.DL_sLSSIM.slssim_physics import align_raw_stack_to_size, load_psf_prior
from Task3.sim_physics import discover_sim_samples, load_grayscale_2d, load_raw_sim_stack


def resolve_task3_psf_file(path_str: str) -> Path:
    path = Path(path_str)
    path = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    allowed_root = (PROJECT_ROOT / "datasets" / "Task3").resolve()
    if not path.is_relative_to(allowed_root):
        raise ValueError(f"PSF 文件必须位于 {allowed_root} 内，实际为 {path}")
    if not path.is_file():
        raise FileNotFoundError(f"PSF 文件不存在: {path}")
    return path


def load_checkpoint(path: Path, device: torch.device) -> tuple[DLsLSSIM_RCAN, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = DLsLSSIM_RCAN(
        in_channels=int(checkpoint.get("in_channels", 10)),
        out_channels=int(checkpoint.get("out_channels", 1)),
        features=int(checkpoint.get("features", 64)),
        reduction=int(checkpoint.get("reduction", 16)),
        num_groups=int(checkpoint.get("num_groups", 5)),
        num_rcab=int(checkpoint.get("num_rcab", 6)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task3 两个检查点的逐视野配对验证")
    parser.add_argument("--baseline-ckpt", type=str, required=True, help="作为减数的检查点，例如原始 Run 3")
    parser.add_argument("--candidate-ckpt", type=str, required=True, help="被比较的检查点，例如重训 Run 151")
    parser.add_argument("--baseline-name", type=str, default="", help="输出标签；默认用检查点文件名")
    parser.add_argument("--candidate-name", type=str, default="", help="输出标签；默认用检查点文件名")
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示全部验证视野")
    parser.add_argument("--bootstrap", type=int, default=10000, help="配对视野 bootstrap 重采样次数")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--per-sample", action="store_true")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    return parser.parse_args()


def _summarize(values: np.ndarray) -> str:
    return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline_ckpt)
    candidate_path = Path(args.candidate_ckpt)
    if not baseline_path.is_absolute():
        baseline_path = (PROJECT_ROOT / baseline_path).resolve()
    if not candidate_path.is_absolute():
        candidate_path = (PROJECT_ROOT / candidate_path).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, base_ckpt = load_checkpoint(baseline_path, device)
    cand_model, cand_ckpt = load_checkpoint(candidate_path, device)
    models = {
        "baseline": (base_model, base_ckpt),
        "candidate": (cand_model, cand_ckpt),
    }
    names = {
        "baseline": args.baseline_name or baseline_path.name,
        "candidate": args.candidate_name or candidate_path.name,
    }

    samples = discover_sim_samples(PROJECT_ROOT / "datasets" / "Task3" / "val")
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise FileNotFoundError("Task3 验证集为空。")
    print(
        f"baseline={names['baseline']}\ncandidate={names['candidate']}\n"
        f"samples={len(samples)} device={device} bootstrap={args.bootstrap}"
    )
    for key in ("baseline", "candidate"):
        _, ck = models[key]
        print(
            f"{key}: input={checkpoint_input_mode(ck)} psf={checkpoint_psf_source(ck)} "
            f"scale={ck.get('scale', 1)} epochs={ck.get('epochs', '?')} "
            f"variant={ck.get('variant_tag', '')}"
        )

    per_model = {key: [] for key in models}
    sample_names = []
    for raw_path, gt_path in samples:
        if raw_path is None or not raw_path.exists():
            raise FileNotFoundError(f"{gt_path.name} 缺少配对 raw。")
        gt = load_grayscale_2d(gt_path)
        raw = align_raw_stack_to_size(load_raw_sim_stack(raw_path, expected_frames=9), *gt.shape)
        sample_names.append(gt_path.name)
        row_parts = []
        for key, (model, ckpt) in models.items():
            psf_source = checkpoint_psf_source(ckpt)
            psf_map = None
            if psf_source == "file":
                psf_path = str(ckpt.get("psf_file", ""))
                if not psf_path:
                    raise ValueError(f"{names[key]} 标记 psf_source=file 但没有 psf_file。")
                psf_map = load_psf_prior(resolve_task3_psf_file(psf_path), *gt.shape)
            pred = predict_full_image_tiled(
                model,
                raw,
                device=device,
                psf_sigma_px=float(ckpt.get("psf_sigma", 2.0)),
                tile_size=args.tile_size,
                overlap=args.overlap,
                input_mode=checkpoint_input_mode(ckpt),
                psf_source=psf_source,
                psf_map=psf_map,
            )
            metrics = {
                "psnr": float(psnr(gt, pred, data_range=1.0)),
                "ssim": float(ssim(gt, pred, data_range=1.0)),
                "nrmse": float(nrmse(gt, pred)),
            }
            per_model[key].append(metrics)
            row_parts.append(f"{key} {metrics['psnr']:.4f}/{metrics['ssim']:.5f}")
        if args.per_sample:
            print(f"{gt_path.name}: " + " | ".join(row_parts))

    arrays = {
        key: {
            metric: np.array([row[metric] for row in values], dtype=np.float64)
            for metric in ("psnr", "ssim", "nrmse")
        }
        for key, values in per_model.items()
    }
    print("\n逐视野均值 ± 样本标准差")
    print(f"{'metric':6s} {'baseline':>20s} {'candidate':>20s} {'candidate−baseline':>20s}")
    deltas = {}
    for metric in ("psnr", "ssim", "nrmse"):
        b = arrays["baseline"][metric]
        c = arrays["candidate"][metric]
        d = c - b
        deltas[metric] = d
        print(f"{metric:6s} {_summarize(b):>20s} {_summarize(c):>20s} {d.mean():+20.4f}")

    print("\n配对差（candidate − baseline）")
    for metric in ("psnr", "ssim", "nrmse"):
        d = deltas[metric]
        if args.bootstrap > 0:
            rng = np.random.default_rng(args.seed)
            idx = rng.integers(0, len(d), size=(args.bootstrap, len(d)))
            means = d[idx].mean(axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            ci = f"95% 视野 bootstrap CI [{lo:+.4f}, {hi:+.4f}]"
        else:
            ci = "bootstrap skipped"
        print(
            f"{metric:6s} mean={d.mean():+.4f} median={np.median(d):+.4f} "
            f"min={d.min():+.4f} max={d.max():+.4f} "
            f"wins={int((d > 0).sum())}/{len(d)} ties={int((d == 0).sum())} {ci}"
        )

    # 结构分组：仅报告描述统计，不再做多重比较。
    prefixes = sorted({name.split("_Cell_")[0] for name in sample_names})
    if len(prefixes) > 1:
        print("\n按结构分层（均值，不校正多重比较）")
        for prefix in prefixes:
            mask = np.array([name.startswith(prefix + "_Cell_") for name in sample_names])
            print(f"{prefix} n={int(mask.sum())}")
            for metric in ("psnr", "ssim", "nrmse"):
                d = deltas[metric][mask]
                print(f"  {metric:6s} baseline={arrays['baseline'][metric][mask].mean():.4f} "
                      f"candidate={arrays['candidate'][metric][mask].mean():.4f} "
                      f"delta={d.mean():+.4f}")


if __name__ == "__main__":
    main()
