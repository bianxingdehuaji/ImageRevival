# Task4 - PI-sLSSIM - 4: Phase 2.5 物理引导贝叶斯超分辨网络训练脚本 (PG-Bayes-sLSSIM)
# 深度耦合文献:
# - Liu, Li & Tan et al., Nature Communications 16:5027, 2025 (BayesDL-SIM: DeT 两阶段解耦 + SGLD 后验采样)
# - Wu & Yan et al., Optics and Lasers in Engineering 204, 109850, 2026 (PG-SIM: Zernike 瞳面像差 + 频谱通带约束)
# - Wu & Yan et al., Communications Physics 9:261, 2026 (RL-SIM: 干净 SIM 正演投影 + 边缘梯度)
# - Huang, Tan & Chen et al., Nature Biotechnology 36, 2018 (Hessian-SIM: 二阶连续性先验与微丝方差)
#
# 三步物理引导贝叶斯流水线:
# - Step 1 (确定性物理重建精炼): 自动热启动最优底座权重 (Task4/Task3)，利用零偏移对齐 + 物理先验 + Zernike 增强优化主干；
# - Step 2 (解耦训练 DeT - 冻结主干): 利用 3 通道光学物理可观测量 [Φ_shot, V_mod, R_fwd] + 9 帧 SIM 前向方差传播高斯 NLL 训练 Uncer. tail；
# - Step 3 (物理流形预条件 SGLD + AleaU 自适应空间 Hessian): 在后段层注入校准 Langevin 噪声并由冻结 AleaU 动态调制二阶平滑，
#   单文件打包采集 K=5 组物理后验快照至 model/Task4/PI_sLSSIM/pg_bayes_slssim_<variant>_YYYYMMDD_HHMMSS.pth。

import argparse
import copy
from datetime import datetime
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 复用 1_PI_sLSSIM_Training 中的零偏移 Halo 采样数据集与种子工具
import importlib
_train1_mod = importlib.import_module("Task4.PI_sLSSIM.1_PI_sLSSIM_Training")
PIsLSSIMPatchDataset = _train1_mod.PIsLSSIMPatchDataset
cached_load_gt = _train1_mod.cached_load_gt
cached_load_raw = _train1_mod.cached_load_raw
set_seed = _train1_mod.set_seed

from Task4.optical_metrics import (
    compute_calibration_curve_and_mae,
    compute_credibility_map,
    compute_filament_orthogonal_parallel_variance,
    compute_foreground_uncertainty,
    compute_guard_band_leakage,
    compute_sparsification_curves_and_ause,
    compute_squirrel_rse_and_r2,
    evaluate_profiles_fwhm,
    find_representative_filament_profiles,
    save_pg_bayesian_comparison,
)
from Task4.physics_priors import (
    PhysicsGuidedHeteroscedasticLoss,
    PhysicsInformedSIMLoss,
    build_aleau_adaptive_hessian_weight,
    compute_cv_sparsity_loss,
)
from Task4.PI_sLSSIM.pi_slssim_model import (
    PIDLsLSSIM_RCAN,
    VALID_INPUT_MODES,
    align_raw_stack_to_size,
    compute_confocal_equiv,
    discover_task4_samples,
    infer_mc_tiled_raised_cosine,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)
from db.sim_experiment_db import init_sim_db, log_sim_metric, log_sim_run


def discover_best_warmstart_ckpt(project_root: Path, explicit_path: str = "") -> Path | None:
    """自动检索最优热启动底座权重（优先挑选验证集 PSNR 最高的 Task4 确定性/贝叶斯快照或 Task3 60-epoch 底座）。"""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"指定的 --base-ckpt 不存在: {p}")
        return p

    candidates: list[tuple[float, float, Path]] = []
    for folder, pattern in [
        (project_root / "model" / "Task4" / "PI_sLSSIM", "pg_bayes_slssim_*.pth"),
        (project_root / "model" / "Task4" / "PI_sLSSIM", "pi_slssim_*.pth"),
        (project_root / "model" / "Task3" / "DL_sLSSIM", "slssim_rcan_*.pth"),
    ]:
        if not folder.exists():
            continue
        for ckpt_p in folder.glob(pattern):
            try:
                meta = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                ep = float(meta.get("epochs", 0))
                vp = float(meta.get("best_val_psnr") or (30.51 if ep >= 50 else 29.0))
                candidates.append((vp, ep, ckpt_p))
            except Exception:
                continue

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2].stat().st_mtime), reverse=True)
    return candidates[0][2]


@torch.no_grad()
def evaluate_deterministic_val(
    model: PIDLsLSSIM_RCAN,
    val_samples: list[tuple[Path, Path]],
    device: torch.device,
    psf_sigma_px: float,
    input_mode: str,
    frame_equalize: bool,
) -> tuple[float, float]:
    model.eval()
    psnrs, ssims = [], []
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
        psnrs.append(float(psnr(gt, pred, data_range=1.0)))
        ssims.append(float(ssim(gt, pred, data_range=1.0)))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def configure_step3_sgld_trainable_params(model: PIDLsLSSIM_RCAN, unfreeze_last_groups: int = 2) -> list[torch.nn.Parameter]:
    """冻结 Uncer. tail 与浅层特征提取层，仅解冻末端若干个 ResidualGroup + 尾部重建头执行物理流形 SGLD。"""
    for p in model.parameters():
        p.requires_grad = False

    total_body = len(model.body)
    # model.body 前 num_groups 项为 ResidualGroup，最后 1 项为 3x3 Conv
    start_idx = max(0, (total_body - 1) - max(1, int(unfreeze_last_groups)))
    for idx in range(start_idx, total_body):
        for p in model.body[idx].parameters():
            p.requires_grad = True
    for p in model.tail.parameters():
        p.requires_grad = True
    if model.proximal_blocks is not None:
        for p in model.proximal_blocks.parameters():
            p.requires_grad = True

    return [p for p in model.parameters() if p.requires_grad]


def extract_cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_pg_bayes_training_curves(
    step1_psnr_hist: list[tuple[int, float]],
    step2_nll_hist: list[float],
    step2_fwd_hist: list[float],
    step3_snap_psnrs: list[tuple[int, float]],
    ensemble_psnr: float,
    save_path: Path,
    variant_tag: str,
) -> None:
    """保存三阶段物理引导贝叶斯训练收敛与后验快照 PSNR 诊断曲线 (training_loss_curve.png)。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    if step2_nll_hist:
        ep2 = list(range(1, len(step2_nll_hist) + 1))
        ax1.plot(ep2, step2_nll_hist, marker="o", markersize=3.5, linewidth=1.9, color="#1d3557", label="Spatial Gauss LogVar-NLL")
        if any(abs(v) > 0 for v in step2_fwd_hist):
            ax1.plot(ep2, step2_fwd_hist, marker="s", markersize=3.0, linestyle="--", linewidth=1.6, color="#2a9d8f", label="SIM Forward-Var NLL")
    ax1.set_title(f"DeT Step 2: Physics-Guided AleaU Convergence ({variant_tag})")
    ax1.set_xlabel("Step-2 Epoch")
    ax1.set_ylabel("Heteroscedastic NLL")
    ax1.grid(True, linestyle="--", alpha=0.4)
    if step2_nll_hist:
        ax1.legend(fontsize=8.5)

    if step1_psnr_hist:
        xs1, ys1 = zip(*step1_psnr_hist)
        ax2.plot(xs1, ys1, marker="o", markersize=4, linewidth=1.8, color="#457b9d", label="Step 1 Val PSNR")
    offset_ep = step1_psnr_hist[-1][0] if step1_psnr_hist else 0
    if step3_snap_psnrs:
        xs3 = [offset_ep + e for e, _ in step3_snap_psnrs]
        ys3 = [v for _, v in step3_snap_psnrs]
        ax2.plot(xs3, ys3, marker="^", markersize=5, linewidth=1.8, color="#e76f51", label="Step 3 SGLD Snapshots")
    ax2.axhline(30.51, color="gray", linestyle=":", linewidth=1.4, label="Task3 Baseline (30.51 dB)")
    if ensemble_psnr > 0:
        ax2.axhline(ensemble_psnr, color="#2a9d8f", linestyle="-.", linewidth=1.8, label=f"PG-Bayes MC Mean ({ensemble_psnr:.2f} dB)")
    ax2.set_title("Validation PSNR Trajectory & Posterior Ensemble")
    ax2.set_xlabel("Cumulative Epoch")
    ax2.set_ylabel("Validation PSNR (dB)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.3, loc="lower right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task4 Phase 2.5 Physics-Guided Bayesian SIM (PG-Bayes-sLSSIM) 训练脚本")
    parser.add_argument("--variant-tag", type=str, default="pg_bayes_full", help="实验变体标签 (如 pg_bayes_full, pg_bayes_uncer, bayes_blackbox)")
    parser.add_argument("--base-ckpt", type=str, default="", help="可选指定确定性底座权重路径 (默认自动检索最优 Task4/Task3 权重)")
    parser.add_argument("--no-warmstart", action="store_true", help="不加载任何已有权重，从随机初始化执行完整训练")
    parser.add_argument("--input-mode", type=str, default="full9", choices=VALID_INPUT_MODES)
    parser.add_argument("--frame-equalize", action="store_true", help="开启帧间比例能量均衡")

    # 物理引导贝叶斯核心消融开关
    parser.add_argument("--no-phys-uncer-guide", action="store_true", help="消融开关：关闭 Uncer. tail 的 3 通道光学物理引导与前向方差传播 (退回纯黑盒 BayesDL)")
    parser.add_argument("--no-adaptive-hess", action="store_true", help="消融开关：Step 3 关闭 AleaU 空间自适应 Hessian 权重调制")

    # 三步训练轮次与学习率
    parser.add_argument("--step1-epochs", type=int, default=20, help="Step 1 物理引导主干精炼轮数 (默认 20；若 --no-warmstart 建议设 60)")
    parser.add_argument("--step1-lr", type=float, default=5e-5, help="Step 1 初始学习率 (热启动默认 5e-5)")
    parser.add_argument("--step2-epochs", type=int, default=15, help="Step 2 (DeT) 冻结主干训练 Uncer. tail 轮数 (默认 15)")
    parser.add_argument("--step2-lr", type=float, default=2e-4, help="Step 2 Uncer. tail 学习率 (默认 2e-4)")
    parser.add_argument("--lambda-fwd-var", type=float, default=0.15, help="Step 2 SIM 9帧正演方差传播权重 (默认 0.15)")
    parser.add_argument("--step3-epochs", type=int, default=15, help="Step 3 周期预条件物理流形 cSGLD 轮数 (默认 15: 5 周期 x 3 轮)")
    parser.add_argument("--step3-lr", type=float, default=3.5e-5, help="Step 3 cSGLD 周期峰值步长 (默认 3.5e-5)")
    parser.add_argument("--num-snapshots", type=int, default=5, help="cSGLD 采集的后验模型快照数 K (默认 5)")
    parser.add_argument("--sgld-noise-scale", type=float, default=1.4e-3, help="周期预条件 cSGLD 探索相校准 Langevin 噪声强度 (默认 1.4e-3)")

    # 物理重建先验与在线退化增强超参数 (针对全切片抗退化与 PSNR 最优无偏校准)
    parser.add_argument("--fg-weight", type=float, default=0.30, help="5x5 平滑结构包络前景权重 (默认 0.30)")
    parser.add_argument("--lambda-grad", type=float, default=0.05, help="边缘梯度对齐权重 (默认 0.05)")
    parser.add_argument("--lambda-fft", type=float, default=0.03, help="SIM 通带傅里叶幅度权重 (默认 0.03)")
    parser.add_argument("--lambda-fwd", type=float, default=0.04, help="干净 9 帧 SIM 正演投影权重 (默认 0.04)")
    parser.add_argument("--lambda-hess", type=float, default=0.00025, help="二阶 Hessian 连续性权重 (默认 0.00025)")
    parser.add_argument("--lambda-sparse", type=float, default=0.0004, help="纯背景门控稀疏权重 (默认 0.0004)")
    parser.add_argument("--lambda-nonneg", type=float, default=0.02, help="非负物理约束权重 (默认 0.02)")
    parser.add_argument("--online-stress-prob", type=float, default=0.20, help="在线离焦雾霾/散粒噪声/散射退化增强概率 (默认 0.20)")
    parser.add_argument("--zernike-aug-prob", type=float, default=0.22, help="在线 Zernike 波前像差增强概率 (默认 0.22)")
    parser.add_argument("--zernike-max-rms", type=float, default=0.16, help="训练期最大 Zernike 波前误差 RMS (λ, 默认 0.16)")

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--enable-bg-branch", action="store_true")
    parser.add_argument("--lambda-cv-sparse", type=float, default=0.0)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--num-groups", type=int, default=5)
    parser.add_argument("--num-rcab", type=int, default=6)
    parser.add_argument("--psf-sigma", type=float, default=2.0)
    parser.add_argument("--val-interval", type=int, default=4)
    parser.add_argument("--max-val-plots", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.lambda_cv_sparse < 0:
        raise ValueError("--lambda-cv-sparse must be nonnegative")
    set_seed(args.seed)
    frame_equalize = bool(args.frame_equalize)
    phys_guide_uncer = not bool(args.no_phys_uncer_guide)
    use_adaptive_hess = not bool(args.no_adaptive_hess)

    train_dir = resolve_task4_split_dir(PROJECT_ROOT, "train")
    val_dir = resolve_task4_split_dir(PROJECT_ROOT, "val")
    model_dir = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
    output_dir = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / SCRIPT_PATH.stem
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_samples = discover_task4_samples(train_dir)
    val_samples = discover_task4_samples(val_dir)
    if not train_samples:
        raise FileNotFoundError(f"未在 {train_dir} 找到训练样本，请先运行 Task4/prepare_task4_dataset.py。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True

    model = PIDLsLSSIM_RCAN(
        in_channels=10,
        out_channels=1,
        features=args.features,
        num_groups=args.num_groups,
        num_rcab=args.num_rcab,
        psf_sigma_px=args.psf_sigma,
        enable_uncertainty_head=True,
        phys_guide_uncer=phys_guide_uncer,
        enable_bg_branch=args.enable_bg_branch,
    ).to(device)

    warm_ckpt = None if args.no_warmstart else discover_best_warmstart_ckpt(PROJECT_ROOT, args.base_ckpt)
    inherited_snapshots: list[dict[str, torch.Tensor]] | None = None
    if warm_ckpt is not None:
        ckpt_data = torch.load(warm_ckpt, map_location="cpu", weights_only=True)
        snaps_prev = ckpt_data.get("posterior_snapshots")
        if isinstance(snaps_prev, list) and len(snaps_prev) > 1:
            inherited_snapshots = snaps_prev
        base_sd = snaps_prev[-1] if (isinstance(snaps_prev, list) and snaps_prev) else ckpt_data["model_state_dict"]
        # 仅加载主干与重建头权重（若 uncer_tail 通道升级则自动保持新初始化）
        filtered_sd = {
            k: v for k, v in base_sd.items()
            if (not k.startswith("uncer_tail.")) or (k in model.state_dict() and model.state_dict()[k].shape == v.shape)
        }
        missing, _ = model.load_state_dict(filtered_sd, strict=False)
    new_background = args.enable_bg_branch and (
        warm_ckpt is None or any(k.startswith("bg_branch.") for k in missing)
    )
    if new_background and not args.step1_epochs:
        raise ValueError("A new background branch requires Step 1 training")
        print(f"[PG-Bayes] 已热启动加载底座: {warm_ckpt.relative_to(PROJECT_ROOT)}")

    recon_criterion = PhysicsInformedSIMLoss(
        lambda_l1=1.0,
        fg_weight=args.fg_weight,
        use_charbonnier=True,
        lambda_grad=args.lambda_grad,
        lambda_fft=args.lambda_fft,
        lambda_hess=args.lambda_hess,
        lambda_sparse=args.lambda_sparse,
        lambda_nonneg=args.lambda_nonneg,
        lambda_fwd=args.lambda_fwd,
        psf_sigma_px=args.psf_sigma,
    ).to(device)

    eff_lambda_fwd_var = args.lambda_fwd_var if phys_guide_uncer else 0.0
    uncer_criterion = PhysicsGuidedHeteroscedasticLoss(
        psf_sigma_px=args.psf_sigma,
        lambda_fwd_var=eff_lambda_fwd_var,
    ).to(device)

    dataset = PIsLSSIMPatchDataset(
        samples=train_samples,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        psf_sigma_px=args.psf_sigma,
        input_mode=args.input_mode,
        frame_equalize=frame_equalize,
        online_stress_prob=args.online_stress_prob,
        zernike_aug_prob=args.zernike_aug_prob,
        zernike_max_rms=args.zernike_max_rms,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_amp,
        drop_last=True,
    )

    config_summary = (
        f"bg={int(args.enable_bg_branch)} cv={args.lambda_cv_sparse:g} | "
        f"{recon_criterion.describe()} | pgUncer={int(phys_guide_uncer)}(fwdVar={eff_lambda_fwd_var:g}) | "
        f"adaHess={int(use_adaptive_hess)} | K={args.num_snapshots} | za={args.zernike_aug_prob:g}@{args.zernike_max_rms:g}w"
    )
    print(
        f"[Task4 PG-Bayes-sLSSIM] Variant: {args.variant_tag} | Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'}\n"
        f"  Config: {config_summary}"
    )

    step1_psnr_hist: list[tuple[int, float]] = []
    best_backbone_state = extract_cpu_state_dict(model)
    best_step1_psnr = -1.0
    best_step1_loss = 0.0

    if val_samples and warm_ckpt is not None:
        init_psnr, init_ssim = evaluate_deterministic_val(
            model, val_samples, device, args.psf_sigma, args.input_mode, frame_equalize
        )
        # An untrained background is not eligible for checkpoint selection.
        if not new_background:
            best_step1_psnr = init_psnr
        step1_psnr_hist.append((0, init_psnr))
        print(f"  [Warmstart Baseline Val] Mean PSNR: {init_psnr:.2f} dB | Mean SSIM: {init_ssim:.4f}")

    # =========================================================================
    # Step 1: 确定性物理重建精炼 (零偏移对齐 + 物理先验 + Zernike 增强)
    # =========================================================================
    if args.step1_epochs > 0:
        for name, p in model.named_parameters():
            p.requires_grad = not name.startswith("uncer_tail.")
        opt1 = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.step1_lr, weight_decay=1e-5)
        sch1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.step1_epochs, eta_min=2e-6)
        scaler1 = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        for ep in range(1, args.step1_epochs + 1):
            # 热启动时从 0.5 平滑爬坡至 1.0；从零训练时按三阶段预热
            if warm_ckpt is not None:
                prog = ep / float(max(1, args.step1_epochs))
                p_scale = min(1.0, 0.5 + 0.8 * prog)
                dataset.stress_difficulty = 0.4 + 0.6 * prog
            else:
                p_scale = 0.0 if ep <= max(1, args.step1_epochs // 6) else 1.0
                dataset.stress_difficulty = min(1.0, ep / float(max(1, args.step1_epochs)))

            model.train()
            ep_loss = 0.0
            for inp, target in tqdm(loader, desc=f"[Step1 Recon] Ep {ep:02d}/{args.step1_epochs:02d}", leave=False):
                inp = inp.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    pred, bg_hat = model.forward_with_background(inp)
                    loss, _ = recon_criterion(pred, target=target, inp_10ch=inp, prior_scale=p_scale)
                    if bg_hat is not None:
                        # Fit only the background to the observed excess over blurred GT.
                        loss = loss + recon_criterion.raw_confocal_fwd_fn(target, inp, bg_hat)
                if scaler1.is_enabled():
                    scaler1.scale(loss).backward()
                    scaler1.unscale_(opt1)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler1.step(opt1)
                    scaler1.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    opt1.step()
                ep_loss += float(loss.detach().item())

            sch1.step()
            avg_l1 = ep_loss / max(1, len(loader))
            best_step1_loss = avg_l1

            if val_samples and ((ep % max(1, args.val_interval) == 0) or (ep == args.step1_epochs)):
                vp, vs = evaluate_deterministic_val(
                    model, val_samples, device, args.psf_sigma, args.input_mode, frame_equalize
                )
                step1_psnr_hist.append((ep, vp))
                improved = vp > best_step1_psnr
                if improved:
                    best_step1_psnr = vp
                    best_backbone_state = extract_cpu_state_dict(model)
                tag = " *BEST*" if improved else ""
                print(f"  [Step1 Ep {ep:02d}/{args.step1_epochs:02d}] Loss: {avg_l1:.5f} | Val PSNR: {vp:.2f} dB / SSIM: {vs:.4f}{tag}")
            else:
                print(f"  [Step1 Ep {ep:02d}/{args.step1_epochs:02d}] Loss: {avg_l1:.5f} | LR: {sch1.get_last_lr()[0]:.2e}")

        if val_samples:
            model.load_state_dict(best_backbone_state, strict=True)

    # =========================================================================
    # Step 2 (DeT): 冻结主干，训练物理引导偶然不确定度头 (Uncer. tail)
    # =========================================================================
    step2_nll_hist: list[float] = []
    step2_fwd_hist: list[float] = []
    if args.step2_epochs > 0 and model.uncer_tail is not None:
        # Step 2 采用适中在线退化强度 (0.45)，使 AleaU 在洁净 val 与重度退化切片之间均保持精准概率校准
        dataset.stress_difficulty = 0.45
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("uncer_tail.")
        opt2 = optim.AdamW([p for p in model.uncer_tail.parameters() if p.requires_grad], lr=args.step2_lr, weight_decay=1e-5)
        sch2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.step2_epochs, eta_min=5e-6)

        best_u_loss = float("inf")
        best_uncer_state = copy.deepcopy(model.uncer_tail.state_dict())

        for ep in range(1, args.step2_epochs + 1):
            model.eval()
            model.uncer_tail.train()
            sum_sp, sum_fw, sum_tot = 0.0, 0.0, 0.0

            for inp, target in tqdm(loader, desc=f"[Step2 DeT-AleaU] Ep {ep:02d}/{args.step2_epochs:02d}", leave=False):
                inp = inp.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mu_pred, log_var = model.forward_with_uncertainty(inp, detach_backbone_for_uncer=True)
                    u_loss, u_comp = uncer_criterion(mu_pred, log_var, target)
                u_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.uncer_tail.parameters(), max_norm=2.0)
                opt2.step()

                sum_tot += u_comp["total"]
                sum_sp += u_comp["spatial_nll"]
                sum_fw += u_comp["fwd_var_nll"]

            sch2.step()
            nb = max(1, len(loader))
            avg_tot, avg_sp, avg_fw = sum_tot / nb, sum_sp / nb, sum_fw / nb
            step2_nll_hist.append(avg_sp)
            step2_fwd_hist.append(avg_fw)
            if avg_tot < best_u_loss:
                best_u_loss = avg_tot
                best_uncer_state = copy.deepcopy(model.uncer_tail.state_dict())
            print(
                f"  [Step2 DeT Ep {ep:02d}/{args.step2_epochs:02d}] Spatial-NLL: {avg_sp:.4f} | "
                f"FwdVar-NLL: {avg_fw:.4f} | LR: {sch2.get_last_lr()[0]:.2e}"
            )

        model.uncer_tail.load_state_dict(best_uncer_state)

    # =========================================================================
    # Step 3: 周期预条件物理流形 cSGLD (Zhang et al., ICLR 2020) + AleaU 自适应空间 Hessian
    # 每个子周期先以高步长 + Langevin 噪声跨越局部鞍点探索物理零空间多模态，再退火冷却至高 PSNR 后验极小点采快照
    # =========================================================================
    posterior_snapshots: list[dict[str, torch.Tensor]] = []
    step3_snap_psnrs: list[tuple[int, float]] = []

    if args.step3_epochs > 0 and args.num_snapshots > 1:
        dataset.stress_difficulty = 0.80
        sgld_params = configure_step3_sgld_trainable_params(model, unfreeze_last_groups=2)
        opt3 = optim.AdamW(sgld_params, lr=args.step3_lr, weight_decay=1e-5)

        n_snaps = min(int(args.num_snapshots), int(args.step3_epochs))
        cycle_len = max(1, args.step3_epochs // n_snaps)
        snap_epochs = {(c + 1) * cycle_len for c in range(n_snaps - 1)} | {args.step3_epochs}

        for ep in range(1, args.step3_epochs + 1):
            model.train()
            if model.uncer_tail is not None:
                model.uncer_tail.eval()

            pos_in_cycle = (ep - 1) % cycle_len
            if cycle_len > 1:
                cos_factor = 0.5 * (1.0 + float(np.cos(np.pi * pos_in_cycle / float(cycle_len - 1))))
            else:
                cos_factor = 0.3
            cur_lr = args.step3_lr * (0.15 + 0.85 * cos_factor)
            for pg in opt3.param_groups:
                pg["lr"] = cur_lr

            # 周期首轮大噪声探索物理零空间不同盆地 (提升 OOD/KIC 下 EpisU 区分度)，周期末轮退火冷却保高 PSNR
            noise_gate = max(0.18, cos_factor)
            eff_noise = args.sgld_noise_scale * noise_gate

            for inp, target in tqdm(loader, desc=f"[Step3 cSGLD] Ep {ep:02d}/{args.step3_epochs:02d}", leave=False):
                inp = inp.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                opt3.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mu_pred, log_var = model.forward_with_uncertainty(inp, detach_backbone_for_uncer=True)
                    hess_w = build_aleau_adaptive_hessian_weight(log_var) if use_adaptive_hess else None
                    loss3, _ = recon_criterion(
                        mu_pred,
                        target=target,
                        inp_10ch=inp,
                        prior_scale=1.0,
                        spatial_hess_weight=hess_w,
                    )
                    if args.lambda_cv_sparse:
                        loss3 = loss3 + args.lambda_cv_sparse * compute_cv_sparsity_loss(mu_pred, log_var)
                loss3.backward()
                torch.nn.utils.clip_grad_norm_(sgld_params, max_norm=1.5)
                opt3.step()

                if eff_noise > 0:
                    with torch.no_grad():
                        for p in sgld_params:
                            if p.numel() > 1:
                                p_std = float(p.detach().std(unbiased=False).item())
                                if p_std > 1e-8:
                                    p.add_(torch.randn_like(p) * (eff_noise * p_std))

            if ep in snap_epochs:
                snap_dict = extract_cpu_state_dict(model)
                posterior_snapshots.append(snap_dict)
                if val_samples:
                    svp, svs = evaluate_deterministic_val(
                        model, val_samples, device, args.psf_sigma, args.input_mode, frame_equalize
                    )
                    step3_snap_psnrs.append((ep, svp))
                    print(
                        f"  [Step3 cSGLD Snapshot #{len(posterior_snapshots)}/{n_snaps} @ Ep {ep:02d}] "
                        f"Single-Model Val PSNR: {svp:.2f} dB | SSIM: {svs:.4f}"
                    )
    elif args.step1_epochs == 0 and inherited_snapshots is not None:
        # 仅重训 Uncer. tail 时，完整继承底座已收敛的 K 组 cSGLD 物理后验快照并同步注入新 Uncer. tail 参数
        cur_full = extract_cpu_state_dict(model)
        uncer_keys = {k: v for k, v in cur_full.items() if k.startswith("uncer_tail.")}
        for prev_s in inherited_snapshots:
            merged_s = {k: v.clone() for k, v in prev_s.items() if not k.startswith("uncer_tail.")}
            merged_s.update({k: v.clone() for k, v in uncer_keys.items()})
            posterior_snapshots.append(merged_s)
    else:
        posterior_snapshots.append(extract_cpu_state_dict(model))

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = model_dir / f"pg_bayes_slssim_{args.variant_tag}_{run_timestamp}.pth"
    model.load_state_dict(posterior_snapshots[0], strict=False)

    # =========================================================================
    # 独立验证集 K 快照蒙特卡洛滑窗推理 + 双重不确定度与光学指标评测
    # =========================================================================
    ensemble_val_psnr = 0.0
    total_epochs_logged = args.step1_epochs + args.step2_epochs + args.step3_epochs
    init_sim_db()

    if val_samples:
        psnr_list, ssim_list, fwhm_list, rse_list = [], [], [], []
        alea_list, epis_list, calib_list, ause_a_list, ause_sq_list, leak_list = [], [], [], [], [], []
        v_perp_list, v_par_list = [], []
        per_sample_records = []

        for idx, (raw_path, gt_path) in enumerate(val_samples):
            gt = load_grayscale_2d(gt_path)
            raw = load_raw_sim_stack(raw_path, expected_frames=9)
            raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
            confocal_equiv = compute_confocal_equiv(raw_aligned)

            pred_mean, alea_std, epis_std = infer_mc_tiled_raised_cosine(
                model,
                raw_aligned,
                device=device,
                posterior_snapshots=posterior_snapshots,
                psf_sigma_px=args.psf_sigma,
                input_mode=args.input_mode,
                frame_equalize=frame_equalize,
            )

            wf_psnr = float(psnr(gt, confocal_equiv, data_range=1.0))
            m_psnr = float(psnr(gt, pred_mean, data_range=1.0))
            m_ssim = float(ssim(gt, pred_mean, data_range=1.0))
            m_nrmse = float(nrmse(gt, pred_mean))

            profiles_meta = find_representative_filament_profiles(gt, num_profiles=8)
            m_fwhm = evaluate_profiles_fwhm(pred_mean, profiles_meta)
            gt_fwhm = evaluate_profiles_fwhm(gt, profiles_meta)
            rse, r2, sq_err_map = compute_squirrel_rse_and_r2(pred_mean, confocal_equiv, psf_sigma_px=args.psf_sigma)

            total_std = np.sqrt(alea_std ** 2 + epis_std ** 2)
            cred_map = compute_credibility_map(pred_mean, alea_std, delta=0.20)
            c_probs, c_freqs, calib_mae = compute_calibration_curve_and_mae(pred_mean, total_std, gt)
            fg_alea = compute_foreground_uncertainty(pred_mean, alea_std)
            fg_epis = compute_foreground_uncertainty(pred_mean, epis_std)
            spars = compute_sparsification_curves_and_ause(pred_mean, gt, alea_std, epis_std, sq_err_map)
            leak_gb = compute_guard_band_leakage(pred_mean, otf_cutoff=0.23)
            vp, vl = compute_filament_orthogonal_parallel_variance(pred_mean, profiles_meta)

            psnr_list.append(m_psnr)
            ssim_list.append(m_ssim)
            rse_list.append(rse)
            alea_list.append(fg_alea)
            epis_list.append(fg_epis)
            calib_list.append(calib_mae)
            ause_a_list.append(float(spars["ause_aleau"]))
            ause_sq_list.append(float(spars["ause_squirrel"]))
            leak_list.append(leak_gb)
            v_perp_list.append(vp)
            v_par_list.append(vl)
            if m_fwhm is not None:
                fwhm_list.append(m_fwhm)

            per_sample_records.append(
                {
                    "sample_name": gt_path.name,
                    "wf_psnr": wf_psnr,
                    "m_psnr": m_psnr,
                    "m_ssim": m_ssim,
                    "m_nrmse": m_nrmse,
                    "m_fwhm": m_fwhm,
                    "gt_fwhm": gt_fwhm,
                    "rse": rse,
                    "fg_alea": fg_alea,
                    "fg_epis": fg_epis,
                    "calib_mae": calib_mae,
                }
            )

            print(
                f"[Val {gt_path.name}] {m_psnr:.2f} dB / {m_ssim:.4f} | "
                f"FG-AleaU: {fg_alea:.4f} | FG-EpisU: {fg_epis:.5f} | CalibMAE: {calib_mae:.3f} | "
                f"AUSE(Alea/SQ): {spars['ause_aleau']:.3f}/{spars['ause_squirrel']:.3f}"
            )

            if idx < args.max_val_plots:
                save_pg_bayesian_comparison(
                    save_path=output_dir / f"{gt_path.stem}_{args.variant_tag}_pg_bayes_comparison.png",
                    confocal_equiv=confocal_equiv,
                    pred_mean=pred_mean,
                    alea_std=alea_std,
                    epis_std=epis_std,
                    cred_map=cred_map,
                    gt=gt,
                    profiles_meta=profiles_meta,
                    calib_probs=c_probs,
                    calib_freqs=c_freqs,
                    spars_dict=spars,
                    metrics_summary={
                        "wf_psnr": wf_psnr,
                        "model_psnr": m_psnr,
                        "model_ssim": m_ssim,
                        "model_fwhm_px": m_fwhm,
                        "gt_fwhm_px": gt_fwhm,
                        "fg_aleau": fg_alea,
                        "fg_episu": fg_epis,
                        "calib_mae": calib_mae,
                    },
                    model_title=f"PG-Bayes ({args.variant_tag})",
                )

        ensemble_val_psnr = float(np.mean(psnr_list))
        ensemble_val_ssim = float(np.mean(ssim_list))
        fwhm_msg = f"{np.mean(fwhm_list):.2f} px" if fwhm_list else "N/A"
        print("=" * 92)
        print(
            f"[PG-Bayes Val Summary ({len(psnr_list)} imgs, K={len(posterior_snapshots)})]\n"
            f"  PSNR: {ensemble_val_psnr:.2f} dB (vs Task3 30.51 dB) | SSIM: {ensemble_val_ssim:.4f} (vs Task3 0.8423) | FWHM: {fwhm_msg}\n"
            f"  Calib-MAE: {np.mean(calib_list):.4f} | AUSE (PG-AleaU vs SQUIRREL): {np.mean(ause_a_list):.4f} vs {np.mean(ause_sq_list):.4f}\n"
            f"  FG-AleaU: {np.mean(alea_list):.4f} | FG-EpisU: {np.mean(epis_list):.5f} | "
            f"V_perp/V_par: {np.mean(v_perp_list):.3f}/{np.mean(v_par_list):.3f} | Leak_GB: {np.mean(leak_list):.4f}"
        )
        print("=" * 92)

    torch.save(
        {
            "model_state_dict": posterior_snapshots[0],
            "posterior_snapshots": posterior_snapshots,
            "num_snapshots": len(posterior_snapshots),
            "model_name": f"PG-Bayes-sLSSIM ({args.variant_tag})",
            "variant_tag": args.variant_tag,
            "enable_uncertainty_head": True,
            "phys_guide_uncer": phys_guide_uncer,
            "enable_bg_branch": args.enable_bg_branch,
            "lambda_cv_sparse": args.lambda_cv_sparse,
            "use_adaptive_hess": use_adaptive_hess,
            "input_mode": args.input_mode,
            "frame_equalize": frame_equalize,
            "in_channels": 10,
            "out_channels": 1,
            "features": args.features,
            "num_groups": args.num_groups,
            "num_rcab": args.num_rcab,
            "proximal_steps": 0,
            "psf_sigma": args.psf_sigma,
            "scale": 1,
            "loss_config": config_summary,
            "best_loss": best_step1_loss,
            "best_val_psnr": ensemble_val_psnr,
            "epochs": total_epochs_logged,
        },
        ckpt_path,
    )

    save_pg_bayes_training_curves(
        step1_psnr_hist=step1_psnr_hist,
        step2_nll_hist=step2_nll_hist,
        step2_fwd_hist=step2_fwd_hist,
        step3_snap_psnrs=step3_snap_psnrs,
        ensemble_psnr=ensemble_val_psnr,
        save_path=output_dir / "training_loss_curve.png",
        variant_tag=args.variant_tag,
    )

    num_effective_frames = {"full9": 9, "confocal_avg": 1, "frames6": 6, "frames3": 3}[args.input_mode]
    run_id = log_sim_run(
        model_name=f"PG-Bayes-sLSSIM ({args.variant_tag})",
        num_frames=num_effective_frames,
        scale=1,
        epochs=total_epochs_logged,
        lr=args.step1_lr,
        best_loss=best_step1_loss,
        ckpt_path=str(ckpt_path.relative_to(PROJECT_ROOT)),
        task_tag="Task4",
        loss_config=config_summary,
    )
    if val_samples:
        for rec in per_sample_records:
            log_sim_metric(
                run_id=run_id,
                sample_name=rec["sample_name"],
                model_psnr=rec["m_psnr"],
                model_ssim=rec["m_ssim"],
                widefield_psnr=rec["wf_psnr"],
                model_nrmse=rec["m_nrmse"],
                eval_split="val",
                model_fwhm_px=rec["m_fwhm"],
                gt_fwhm_px=rec["gt_fwhm"],
                squirrel_rse=rec["rse"],
                fg_aleau=rec["fg_alea"],
                fg_episu=rec["fg_epis"],
                calib_mae=rec["calib_mae"],
            )

    print(f"单文件多快照贝叶斯权重包已保存至: {ckpt_path}")
    print(f"训练曲线与不确定度诊断拼图已保存至: {output_dir}")


if __name__ == "__main__":
    main()
