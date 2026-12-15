# Task4 六维光学分辨率与物理保真度评测绘图库 (optical_metrics.py)
# 对标 Sparse-SIM (Nat. Biotechnol. 2022)、Hessian-SIM (2018) 与 DL-sLSSIM (Opt. Express 2026)：
# 1. 亚像素法向截线自动提取与单丝半高全宽 FWHM (pixels) 定量测算
# 2. 密集双丝 / 微环中心峰谷分离对比度 (Peak-to-Valley Dip Ratio)
# 3. 二维汉宁加窗径向平均对数功率谱 (Radial Log-FFT Power Spectrum)
# 4. 无真值 SQUIRREL 风格 PSF 回卷残差误差 (SQUIRREL-RSE) 与辐射度线性度 (R^2)
# 5. 符合 output/README.md 规范的论文级复合对比拼图保存 (*_comparison.png, Agg headless)

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import erf, erfinv


def find_representative_filament_profiles(
    gt_img: np.ndarray,
    num_profiles: int = 8,
    half_len_px: float = 10.0,
    step_px: float = 0.25,
    min_dist_px: int = 28,
) -> list[dict]:
    """在 GT 图像中确定性地自动定位孤立亚衍射细丝/微环壁的法向截线坐标。

    返回列表，每项含 {"cy", "cx", "ny", "nx", "ys", "xs", "offsets"}，
    以便在 Confocal / 各对比模型 / GT 的完全相同物理位置提取 1D 强度剖面。
    """
    h, w = gt_img.shape
    margin = int(max(18, round(half_len_px) + 6))
    if h <= 2 * margin or w <= 2 * margin:
        cy, cx = h // 2, w // 2
        offsets = np.arange(-half_len_px, half_len_px + 1e-6, step_px, dtype=np.float32)
        return [
            {
                "cy": float(cy),
                "cx": float(cx),
                "ny": 0.0,
                "nx": 1.0,
                "ys": np.full_like(offsets, float(cy)),
                "xs": float(cx) + offsets,
                "offsets": offsets,
            }
        ]

    smooth = cv2.GaussianBlur(gt_img.astype(np.float32), (5, 5), sigmaX=1.0, sigmaY=1.0)
    # 利用二阶拉普拉斯响应与强度联合定位细丝脊线中心（脊线处二阶导呈现明显负曲率峰值）
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3)
    gyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)
    gxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)

    # 计算主曲率方向（最大负特征值对应的单位特征向量即为横跨细丝的法向方向!）
    trace = gxx + gyy
    diff = gxx - gyy
    disc = np.sqrt(diff ** 2 + 4.0 * (gxy ** 2) + 1e-12)
    lambda_min = 0.5 * (trace - disc)  # 脊线处 lambda_min << 0

    ridge_score = (-lambda_min) * np.clip(smooth, 0.0, 1.0)
    interior_mask = np.zeros((h, w), dtype=bool)
    interior_mask[margin : h - margin, margin : w - margin] = True
    valid_mask = interior_mask & (gt_img > 0.30) & (gt_img < 0.99) & (lambda_min < -1e-3)

    if not np.any(valid_mask):
        valid_mask = interior_mask & (gt_img > float(np.percentile(gt_img, 85)))

    ys_cand, xs_cand = np.where(valid_mask)
    if ys_cand.size == 0:
        cy, cx = h // 2, w // 2
        offsets = np.arange(-half_len_px, half_len_px + 1e-6, step_px, dtype=np.float32)
        return [
            {
                "cy": float(cy),
                "cx": float(cx),
                "ny": 0.0,
                "nx": 1.0,
                "ys": np.full_like(offsets, float(cy)),
                "xs": float(cx) + offsets,
                "offsets": offsets,
            }
        ]

    scores = ridge_score[ys_cand, xs_cand]
    order = np.argsort(scores)[::-1]
    offsets = np.arange(-half_len_px, half_len_px + 1e-6, step_px, dtype=np.float32)

    selected: list[dict] = []
    for idx in order[:4000]:
        cy_i = int(ys_cand[idx])
        cx_i = int(xs_cand[idx])
        if any((cy_i - s["cy"]) ** 2 + (cx_i - s["cx"]) ** 2 < min_dist_px ** 2 for s in selected):
            continue

        # 求对应 lambda_min 的单位法向量 (nx, ny)
        a = float(gxx[cy_i, cx_i] - lambda_min[cy_i, cx_i])
        b = float(gxy[cy_i, cx_i])
        if abs(a) + abs(b) < 1e-8:
            nx, ny = 1.0, 0.0
        else:
            nx, ny = -b, a
            norm = float(np.hypot(nx, ny))
            nx, ny = nx / norm, ny / norm

        ys_line = float(cy_i) + offsets * ny
        xs_line = float(cx_i) + offsets * nx
        prof_gt = sample_profile_1d(gt_img, ys_line, xs_line)

        # 筛选单峰干净截线：中心显著高于两侧尾部，避免多根交叉混叠干扰单丝 FWHM 测量
        mid = prof_gt.size // 2
        center_peak = float(prof_gt[max(0, mid - 3) : min(prof_gt.size, mid + 4)].max())
        left_tail = float(prof_gt[: max(3, prof_gt.size // 5)].mean())
        right_tail = float(prof_gt[-max(3, prof_gt.size // 5) :].mean())
        if center_peak - max(left_tail, right_tail) < 0.22:
            continue

        fwhm_gt = compute_fwhm_from_profile(prof_gt, step_px=step_px)
        if fwhm_gt is None or fwhm_gt > 10.0:
            continue

        selected.append(
            {
                "cy": float(cy_i),
                "cx": float(cx_i),
                "ny": float(ny),
                "nx": float(nx),
                "ys": ys_line,
                "xs": xs_line,
                "offsets": offsets,
            }
        )
        if len(selected) >= num_profiles:
            break

    if not selected:
        best = int(order[0])
        cy_i, cx_i = int(ys_cand[best]), int(xs_cand[best])
        selected.append(
            {
                "cy": float(cy_i),
                "cx": float(cx_i),
                "ny": 0.0,
                "nx": 1.0,
                "ys": np.full_like(offsets, float(cy_i)),
                "xs": float(cx_i) + offsets,
                "offsets": offsets,
            }
        )
    return selected


def sample_profile_1d(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """在图像指定亚像素坐标序列 (ys, xs) 处执行双线性插值采样。"""
    coords = np.vstack([ys, xs]).astype(np.float32)
    return map_coordinates(img.astype(np.float32, copy=False), coords, order=1, mode="nearest").astype(np.float32)


def compute_fwhm_from_profile(profile_1d: np.ndarray, step_px: float = 0.25) -> float | None:
    """从 1D 截线剖面扣除局部基线并线性插值计算中心主峰半高全宽 FWHM (单位: 像素)。"""
    n = profile_1d.size
    if n < 7:
        return None
    baseline = float(np.percentile(profile_1d, 15))
    mid = n // 2
    win = max(3, int(round(3.5 / max(step_px, 1e-3))))
    lo = max(0, mid - win)
    hi = min(n, mid + win + 1)
    peak_idx = lo + int(np.argmax(profile_1d[lo:hi]))
    peak_val = float(profile_1d[peak_idx])
    prominence = peak_val - baseline
    if prominence < 0.06:
        return None

    half_val = baseline + 0.5 * prominence

    # 向左搜索半高交点
    left_pos = None
    for i in range(peak_idx, 0, -1):
        if profile_1d[i - 1] <= half_val <= profile_1d[i]:
            denom = float(profile_1d[i] - profile_1d[i - 1])
            frac = (half_val - float(profile_1d[i - 1])) / denom if abs(denom) > 1e-8 else 0.5
            left_pos = (i - 1) + frac
            break

    # 向右搜索半高交点
    right_pos = None
    for i in range(peak_idx, n - 1):
        if profile_1d[i + 1] <= half_val <= profile_1d[i]:
            denom = float(profile_1d[i] - profile_1d[i + 1])
            frac = (float(profile_1d[i]) - half_val) / denom if abs(denom) > 1e-8 else 0.5
            right_pos = i + frac
            break

    if left_pos is None or right_pos is None or right_pos <= left_pos:
        return None
    return float((right_pos - left_pos) * step_px)


def evaluate_profiles_fwhm(img: np.ndarray, profiles_meta: list[dict], step_px: float = 0.25) -> float | None:
    """在预先锁定的多条截线上计算图像的中位 FWHM (像素)。"""
    vals: list[float] = []
    for meta in profiles_meta:
        prof = sample_profile_1d(img, meta["ys"], meta["xs"])
        val = compute_fwhm_from_profile(prof, step_px=step_px)
        if val is not None:
            vals.append(val)
    return float(np.median(vals)) if vals else None


def compute_double_peak_dip_ratio(img: np.ndarray, gt_img: np.ndarray) -> float | None:
    """评估密集双丝 / CCPs 微环截面上的瑞利双峰谷深分离度 C_dip = (min(P1,P2) - V) / min(P1,P2) ∈ [0, 1]。"""
    h, w = gt_img.shape
    margin = 24
    if h <= 2 * margin or w <= 2 * margin:
        return None

    # 沿水平与垂直扫描线在 GT 中寻找标准双峰结构 (峰距 4~14 px)
    dip_scores: list[float] = []
    step_y = max(8, (h - 2 * margin) // 24)
    for y in range(margin, h - margin, step_y):
        row_gt = gt_img[y]
        row_im = img[y]
        for x in range(margin, w - margin - 16, 6):
            seg = row_gt[x : x + 17]
            if float(seg.max()) < 0.35:
                continue
            # 局部极大值检测
            peaks = [
                k for k in range(2, 15)
                if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] > 0.35
            ]
            if len(peaks) >= 2:
                p1, p2 = peaks[0], peaks[1]
                if 4 <= (p2 - p1) <= 13:
                    v_gt = float(seg[p1 : p2 + 1].min())
                    m_gt = float(min(seg[p1], seg[p2]))
                    if v_gt < 0.68 * m_gt:
                        seg_im = row_im[x : x + 17]
                        base = float(min(seg_im[0], seg_im[-1]))
                        pk1 = max(0.0, float(seg_im[max(0, p1 - 1) : p1 + 2].max()) - base)
                        pk2 = max(0.0, float(seg_im[p2 - 1 : min(17, p2 + 2)].max()) - base)
                        val_min = max(0.0, float(seg_im[p1 : p2 + 1].min()) - base)
                        min_pk = min(pk1, pk2)
                        if min_pk > 1e-4:
                            dip_scores.append(float(np.clip((min_pk - val_min) / min_pk, 0.0, 1.0)))
                        else:
                            dip_scores.append(0.0)
                        if len(dip_scores) >= 24:
                            return float(np.median(dip_scores))
    return float(np.median(dip_scores)) if dip_scores else None


def compute_radial_power_spectrum(img: np.ndarray, num_bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """计算二维汉宁加窗后的径向平均对数功率谱 log10(|FFT|^2)，返回 (freqs_0_to_0.5, log_power)。"""
    arr = img.astype(np.float32, copy=False)
    h, w = arr.shape
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    windowed = (arr - float(arr.mean())) * np.outer(wy, wx)

    spec = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(spec) ** 2

    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    kx, ky = np.meshgrid(fx, fy)
    kr = np.sqrt(kx ** 2 + ky ** 2)

    edges = np.linspace(0.0, 0.5, num_bins + 1, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(kr.ravel(), edges) - 1, 0, num_bins - 1)
    sums = np.bincount(bin_idx, weights=power.ravel(), minlength=num_bins)
    counts = np.maximum(np.bincount(bin_idx, minlength=num_bins), 1)
    radial_mean = sums / counts
    # 归一化直流/低频起点以便多模型同图比较高频衰减斜率
    radial_norm = radial_mean / max(float(radial_mean[1]), 1e-10)
    return centers, np.log10(np.maximum(radial_norm, 1e-10)).astype(np.float32)


def compute_squirrel_rse_and_r2(
    pred: np.ndarray,
    confocal_equiv: np.ndarray,
    psf_sigma_px: float = 2.0,
) -> tuple[float, float, np.ndarray]:
    """无真值物理保真度校验 (Sparse-SIM Extended Data Fig. 3 & Fig. 10)：
    将重建结果经系统共聚焦 PSF 回卷模糊后与 9 帧平均共聚焦观测执行线性最小二乘拟合，
    返回 (squirrel_rse, radiometric_r2, error_map)。
    """
    pred_pos = np.clip(pred.astype(np.float32, copy=False), 0.0, 1.0)
    obs = confocal_equiv.astype(np.float32, copy=False)
    ksize = max(3, int(round(psf_sigma_px * 6.0)) | 1)
    reblurred = cv2.GaussianBlur(pred_pos, (ksize, ksize), sigmaX=psf_sigma_px, sigmaY=psf_sigma_px)

    x = reblurred.ravel().astype(np.float64)
    y = obs.ravel().astype(np.float64)
    x_mean, y_mean = x.mean(), y.mean()
    dx = x - x_mean
    dy = y - y_mean
    var_x = float(np.dot(dx, dx))
    var_y = float(np.dot(dy, dy))
    cov_xy = float(np.dot(dx, dy))

    alpha = cov_xy / max(var_x, 1e-12)
    beta = y_mean - alpha * x_mean
    fitted = (alpha * reblurred + beta).astype(np.float32)

    err_map = np.abs(fitted - obs)
    dyn_range = max(float(obs.max() - obs.min()), 1e-6)
    rse = float(np.sqrt(np.mean((fitted - obs) ** 2)) / dyn_range)

    if var_x > 1e-12 and var_y > 1e-12:
        r_corr = cov_xy / np.sqrt(var_x * var_y)
        r2 = float(np.clip(r_corr ** 2, 0.0, 1.0))
    else:
        r2 = 0.0
    return rse, r2, err_map


def _normalize_profile_display(prof: np.ndarray) -> np.ndarray:
    pmin, pmax = float(prof.min()), float(prof.max())
    if pmax > pmin + 1e-6:
        return (prof - pmin) / (pmax - pmin)
    return np.zeros_like(prof)


def save_physics_informed_comparison(
    save_path: Path,
    raw_frame0: np.ndarray,
    confocal_equiv: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    profiles_meta: list[dict],
    metrics_summary: dict,
    model_title: str = "PI-sLSSIM (Task4)",
    roi_half_size: int = 48,
) -> None:
    """绘制并保存 2x4 论文级光学复合对比图 (*_comparison.png)，包含：
    全局重建对比 + 高倍 ROI 放大 + 1D 亚像素 FWHM 截线剖面 + 2D 径向功率谱与无真值 RSE/R² 诊断。
    """
    h, w = gt.shape
    anchor = profiles_meta[0]
    cy, cx = int(round(anchor["cy"])), int(round(anchor["cx"]))
    r = min(roi_half_size, h // 4, w // 4)
    y0 = int(np.clip(cy - r, 0, max(0, h - 2 * r)))
    x0 = int(np.clip(cx - r, 0, max(0, w - 2 * r)))
    y1, x1 = min(h, y0 + 2 * r), min(w, x0 + 2 * r)

    fig, axes = plt.subplots(2, 4, figsize=(18.0, 8.6))

    wf_psnr = metrics_summary["wf_psnr"]
    wf_ssim = metrics_summary["wf_ssim"]
    m_psnr = metrics_summary["model_psnr"]
    m_ssim = metrics_summary["model_ssim"]
    wf_fwhm = metrics_summary.get("wf_fwhm_px")
    m_fwhm = metrics_summary.get("model_fwhm_px")
    gt_fwhm = metrics_summary.get("gt_fwhm_px")
    rse = metrics_summary.get("squirrel_rse", 0.0)
    r2 = metrics_summary.get("radiometric_r2", 0.0)
    dip = metrics_summary.get("dip_ratio")

    wf_fwhm_str = f"{wf_fwhm:.2f} px" if wf_fwhm is not None else "N/A"
    m_fwhm_str = f"{m_fwhm:.2f} px" if m_fwhm is not None else "N/A"
    gt_fwhm_str = f"{gt_fwhm:.2f} px" if gt_fwhm is not None else "N/A"

    # 全图子图共享基于 GT 99.9 分位的显示上限，避免稀疏 CCPs 样本被个别热像素压得整图漆黑
    vmax_full = max(0.30, min(1.0, float(np.percentile(gt, 99.9)) * 1.15))

    top_panels = [
        ("Raw SIM Stripe #1", raw_frame0),
        (f"Confocal Equiv (9-Frame Avg)\nPSNR: {wf_psnr:.2f} dB | SSIM: {wf_ssim:.4f}\nMedian FWHM: {wf_fwhm_str}", confocal_equiv),
        (f"{model_title}\nPSNR: {m_psnr:.2f} dB | SSIM: {m_ssim:.4f}\nMedian FWHM: {m_fwhm_str}", pred),
        (f"Ground Truth (High-NA)\nMedian FWHM: {gt_fwhm_str}", gt),
    ]
    for idx, (title, img) in enumerate(top_panels):
        ax = axes[0, idx]
        ax.imshow(img, cmap="inferno", vmin=0.0, vmax=(1.0 if idx == 0 else vmax_full))
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
        if idx >= 1:
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.3, edgecolor="cyan", facecolor="none")
            ax.add_patch(rect)

    # ROI 放大子图共享同一局部对比度上限 vmax_roi，使亚衍射微环与弱细丝细节清晰可辨
    gt_roi = gt[y0:y1, x0:x1]
    vmax_roi = max(0.25, min(1.0, float(np.percentile(gt_roi, 99.8)) * 1.08))

    # Bottom-left 2 panels: ROI Zooms (Confocal vs Model) with cross-section line
    roi_panels = [
        ("ROI Zoom: Confocal Equiv", confocal_equiv[y0:y1, x0:x1]),
        (f"ROI Zoom: {model_title}", pred[y0:y1, x0:x1]),
    ]
    line_xs_roi = anchor["xs"] - x0
    line_ys_roi = anchor["ys"] - y0
    for idx, (title, roi_img) in enumerate(roi_panels):
        ax = axes[1, idx]
        ax.imshow(roi_img, cmap="inferno", vmin=0.0, vmax=vmax_roi)
        ax.plot(line_xs_roi, line_ys_roi, color="cyan", linewidth=1.6, linestyle="--")
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    # Bottom panel 3: 1D Normalized Cross-Section Intensity Profile
    ax_prof = axes[1, 2]
    offsets = anchor["offsets"]
    p_wf = _normalize_profile_display(sample_profile_1d(confocal_equiv, anchor["ys"], anchor["xs"]))
    p_md = _normalize_profile_display(sample_profile_1d(pred, anchor["ys"], anchor["xs"]))
    p_gt = _normalize_profile_display(sample_profile_1d(gt, anchor["ys"], anchor["xs"]))

    ax_prof.plot(offsets, p_wf, label=f"Confocal (FWHM={wf_fwhm_str})", color="#ff9f1c", linestyle="--", linewidth=1.6)
    ax_prof.plot(offsets, p_md, label=f"{model_title} (FWHM={m_fwhm_str})", color="#2ec4b6", linewidth=2.1)
    ax_prof.plot(offsets, p_gt, label=f"GT (FWHM={gt_fwhm_str})", color="#e71d36", linestyle=":", linewidth=1.8)
    ax_prof.axhline(0.5, color="gray", linestyle="-.", linewidth=0.9, alpha=0.6)
    dip_note = f" | Dip={dip:.2f}" if dip is not None else ""
    ax_prof.set_title(f"1D Sub-Diffraction Line Profile{dip_note}", fontsize=9.5)
    ax_prof.set_xlabel("Normal Offset (pixels)", fontsize=8.5)
    ax_prof.set_ylabel("Normalized Intensity", fontsize=8.5)
    ax_prof.grid(True, linestyle="--", alpha=0.35)
    ax_prof.legend(fontsize=7.8, loc="upper right")

    # Bottom panel 4: 2D Radial Log-FFT Power Spectrum + SQUIRREL-RSE / R^2 annotation
    ax_fft = axes[1, 3]
    freqs, sp_wf = compute_radial_power_spectrum(confocal_equiv)
    _, sp_md = compute_radial_power_spectrum(pred)
    _, sp_gt = compute_radial_power_spectrum(gt)
    ax_fft.plot(freqs, sp_wf, label="Confocal", color="#ff9f1c", linestyle="--", linewidth=1.5)
    ax_fft.plot(freqs, sp_md, label=model_title, color="#2ec4b6", linewidth=2.0)
    ax_fft.plot(freqs, sp_gt, label="GT", color="#e71d36", linestyle=":", linewidth=1.7)
    ax_fft.set_title(f"2D Radial Power Spectrum\nGT-Free RSE={rse:.4f} | Linearity R²={r2:.4f}", fontsize=9.5)
    ax_fft.set_xlabel("Spatial Frequency (cycles/px)", fontsize=8.5)
    ax_fft.set_ylabel("Log10 Normalized Power", fontsize=8.5)
    ax_fft.grid(True, linestyle="--", alpha=0.35)
    ax_fft.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_credibility_map(
    mu: np.ndarray,
    sigma_alea: np.ndarray,
    delta: float = 0.20,
    bg_floor: float = 0.015,
) -> np.ndarray:
    """计算像素级分布可信度图 Cred.(δ) ∈ [0, 1] (对标 BayesDL-SIM Nat. Commun. 2025 Eq. 7)。

    采用混合容差半宽 Δ(μ) = max(δ * |μ|, bg_floor)，消除稀疏显微图像近零背景区 (μ -> 0) 的 0/0 退化。
    """
    mu_f = mu.astype(np.float32, copy=False)
    sig_f = np.maximum(sigma_alea.astype(np.float32, copy=False), 1e-6)
    tol = np.maximum(float(delta) * np.abs(mu_f), float(bg_floor))
    cred = erf(tol / (np.sqrt(2.0) * sig_f))
    return np.clip(cred, 0.0, 1.0).astype(np.float32)


def compute_calibration_curve_and_mae(
    mu: np.ndarray,
    sigma_total: np.ndarray,
    gt: np.ndarray,
    num_bins: int = 21,
) -> tuple[np.ndarray, np.ndarray, float]:
    """计算预测高斯分布置信区间 CI(κ) 的经验覆盖频率曲线 κ' 与模型校准误差 Calib_MAE (Nat. Commun. 2025 Eq. 6)。

    仅在非零截断有效信号支撑域 ((gt > 0.005) | (mu > 0.005)) 上统计连续高斯覆盖频率，
    避免稀疏点状标本 (如 CCPs 95% 纯黑零截断背景 |0 - 0| == 0) 产生退化阶跃失真。
    """
    probs = np.linspace(0.0, 1.0, max(3, int(num_bins)), dtype=np.float64)
    gt_f = gt.astype(np.float64)
    mu_f = mu.astype(np.float64)
    active_mask = (gt_f > 0.005) | (mu_f > 0.005)
    if int(np.count_nonzero(active_mask)) >= 64:
        abs_err = np.abs(gt_f[active_mask] - mu_f[active_mask])
        sig = np.maximum(sigma_total.astype(np.float64)[active_mask], 1e-6)
    else:
        abs_err = np.abs(gt_f - mu_f)
        sig = np.maximum(sigma_total.astype(np.float64), 1e-6)

    freqs = np.zeros_like(probs)
    freqs[-1] = 1.0
    for i in range(1, len(probs) - 1):
        p = float(probs[i])
        z_k = float(np.sqrt(2.0) * erfinv(np.clip(p, 0.0, 1.0 - 1e-12)))
        freqs[i] = float(np.mean(abs_err <= z_k * sig))

    calib_mae = float(np.mean(np.abs(probs - freqs)))
    return probs.astype(np.float32), freqs.astype(np.float32), calib_mae


def compute_foreground_uncertainty(sr_mean: np.ndarray, uncer_map: np.ndarray) -> float:
    """按 BayesDL-SIM Eq. (5) 执行 0.01%~99.9% 分位归一化 + Otsu/高分位联合前景掩码提取 FG-AleaU / FG-EpisU。

    附加强度分位下界保护 (88th percentile)，防止极低信噪比下大面积弥散底雾绑架 Otsu 阈值而稀释真实结构不确定度。
    """
    arr = sr_mean.astype(np.float32, copy=False)
    u = uncer_map.astype(np.float32, copy=False)
    p_low = float(np.percentile(arr, 0.01))
    p_high = float(np.percentile(arr, 99.9))
    norm_sr = np.clip((arr - p_low) / max(p_high - p_low, 1e-6), 0.0, 1.0)
    sr_u8 = np.round(norm_sr * 255.0).astype(np.uint8)
    otsu_thr_u8, _ = cv2.threshold(sr_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    eff_thr = max(float(otsu_thr_u8) / 255.0, float(np.percentile(norm_sr, 88.0)))
    fg_mask = norm_sr >= eff_thr
    if int(np.count_nonzero(fg_mask)) < 16:
        fg_mask = norm_sr >= float(np.percentile(norm_sr, 95.0))
    return float(np.mean(u[fg_mask])) if np.any(fg_mask) else float(np.mean(u))


def compute_sparsification_curves_and_ause(
    sr_mean: np.ndarray,
    gt: np.ndarray,
    alea_map: np.ndarray,
    epis_map: np.ndarray,
    squirrel_err_map: np.ndarray,
    num_steps: int = 25,
) -> dict[str, np.ndarray | float]:
    """计算不确定度误差排序稀疏化曲线 (Sparsification Plot) 及相对 Oracle 的稀疏化误差面积 AUSE (Nat. Commun. 2025 Fig. 3d-f)。"""
    true_err = np.abs(sr_mean.astype(np.float32) - gt.astype(np.float32)).ravel()
    n_total = true_err.size
    fractions = np.linspace(0.0, 0.96, max(5, int(num_steps)), dtype=np.float32)

    criteria = {
        "oracle": true_err,
        "aleau": alea_map.astype(np.float32).ravel(),
        "episu": epis_map.astype(np.float32).ravel(),
        "squirrel": squirrel_err_map.astype(np.float32).ravel(),
    }
    curves: dict[str, np.ndarray] = {}
    base_mae = max(float(np.mean(true_err)), 1e-8)

    for key, score in criteria.items():
        order = np.argsort(score)[::-1]  # 降序剔除高风险像素
        sorted_err = true_err[order]
        # 利用后缀累积和 O(N) 精确计算任意剔除比例下的剩余像素 MAE
        suffix_sum = np.cumsum(sorted_err[::-1], dtype=np.float64)[::-1]
        vals = []
        for frac in fractions:
            rem_start = min(int(round(float(frac) * n_total)), n_total - 1)
            rem_cnt = max(1, n_total - rem_start)
            vals.append(float(suffix_sum[rem_start] / rem_cnt))
        curves[key] = np.asarray(vals, dtype=np.float32)

    oracle_norm = curves["oracle"] / base_mae
    ause_alea = float(np.trapezoid(np.maximum(curves["aleau"] / base_mae - oracle_norm, 0.0), fractions))
    ause_epis = float(np.trapezoid(np.maximum(curves["episu"] / base_mae - oracle_norm, 0.0), fractions))
    ause_sq = float(np.trapezoid(np.maximum(curves["squirrel"] / base_mae - oracle_norm, 0.0), fractions))

    return {
        "fractions": fractions,
        "oracle": curves["oracle"],
        "aleau": curves["aleau"],
        "episu": curves["episu"],
        "squirrel": curves["squirrel"],
        "ause_aleau": ause_alea,
        "ause_episu": ause_epis,
        "ause_squirrel": ause_sq,
    }


def compute_guard_band_leakage(
    img: np.ndarray,
    otf_cutoff: float = 0.23,
    delta_gb: float = 0.06,
) -> float:
    """计算 OTF 截止边界保护带能量比 Leak_GB (对标 PG-SIM Opt. Lasers Eng. 2026 Table 4)。"""
    arr = img.astype(np.float32, copy=False)
    h, w = arr.shape
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    spec = np.fft.fft2((arr - float(arr.mean())) * np.outer(wy, wx))
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)

    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    kr = np.sqrt(fx * fx + fy * fy)

    sim_cutoff = min(0.49, 2.0 * float(otf_cutoff))
    in_mask = (kr > 1e-4) & (kr <= sim_cutoff)
    gb_mask = (kr >= max(0.01, float(otf_cutoff - delta_gb))) & (kr <= float(otf_cutoff + delta_gb))
    e_in = float(np.sum(power[in_mask]))
    e_gb = float(np.sum(power[gb_mask]))
    return float(e_gb / max(e_in, 1e-12))


def compute_filament_orthogonal_parallel_variance(
    img: np.ndarray,
    profiles_meta: list[dict],
) -> tuple[float, float]:
    """无真值微丝伪影与连续性方差指标 (对标 Hessian-SIM Nat. Biotechnol. 2018 Fig. 2d-e)：
    - V_perp : 垂直细丝背景侧翼 (|offset| >= 5.0 px) 的归一化方差 (×1e3)，刻画散粒/反卷积雪花伪影；
    - V_par  : 沿细丝切向脊线 (s ∈ [-4, +4] px) 的归一化强度起伏方差 (×1e2)，刻画弱细丝断裂不连续度。
    """
    v_perp_list: list[float] = []
    v_par_list: list[float] = []
    s_offsets = np.arange(-4.0, 4.01, 0.5, dtype=np.float32)
    h, w = img.shape

    for meta in profiles_meta:
        prof = sample_profile_1d(img, meta["ys"], meta["xs"])
        peak = max(float(prof.max()), 1e-4)
        prof_n = prof / peak
        flank_mask = np.abs(meta["offsets"]) >= 5.0
        if np.any(flank_mask):
            v_perp_list.append(float(np.var(prof_n[flank_mask]) * 1e3))

        tx, ty = -float(meta["ny"]), float(meta["nx"])
        ys_t = np.clip(float(meta["cy"]) + s_offsets * ty, 0.0, float(h - 1))
        xs_t = np.clip(float(meta["cx"]) + s_offsets * tx, 0.0, float(w - 1))
        ridge = sample_profile_1d(img, ys_t, xs_t)
        r_max = max(float(ridge.max()), 1e-4)
        v_par_list.append(float(np.var(ridge / r_max) * 1e2))

    vp = float(np.median(v_perp_list)) if v_perp_list else 0.0
    vl = float(np.median(v_par_list)) if v_par_list else 0.0
    return vp, vl


def save_pg_bayesian_comparison(
    save_path: Path,
    confocal_equiv: np.ndarray,
    pred_mean: np.ndarray,
    alea_std: np.ndarray,
    epis_std: np.ndarray,
    cred_map: np.ndarray,
    gt: np.ndarray,
    profiles_meta: list[dict],
    calib_probs: np.ndarray,
    calib_freqs: np.ndarray,
    spars_dict: dict,
    metrics_summary: dict,
    model_title: str = "PG-Bayes-sLSSIM",
    roi_half_size: int = 48,
) -> None:
    """绘制并保存 2x4 论文级物理引导贝叶斯不确定度复合诊断图 (*_pg_bayes_comparison.png)。"""
    h, w = gt.shape
    anchor = profiles_meta[0]
    cy, cx = int(round(anchor["cy"])), int(round(anchor["cx"]))
    r = min(roi_half_size, h // 4, w // 4)
    y0 = int(np.clip(cy - r, 0, max(0, h - 2 * r)))
    x0 = int(np.clip(cx - r, 0, max(0, w - 2 * r)))
    y1, x1 = min(h, y0 + 2 * r), min(w, x0 + 2 * r)

    fig, axes = plt.subplots(2, 4, figsize=(18.4, 8.8))

    m_psnr = metrics_summary["model_psnr"]
    m_ssim = metrics_summary["model_ssim"]
    wf_psnr = metrics_summary["wf_psnr"]
    m_fwhm = metrics_summary.get("model_fwhm_px")
    gt_fwhm = metrics_summary.get("gt_fwhm_px")
    fg_alea = metrics_summary.get("fg_aleau", 0.0)
    fg_epis = metrics_summary.get("fg_episu", 0.0)
    calib_mae = metrics_summary.get("calib_mae", 0.0)

    fwhm_s = f"{m_fwhm:.2f}px" if m_fwhm is not None else "N/A"
    gt_fwhm_s = f"{gt_fwhm:.2f}px" if gt_fwhm is not None else "N/A"
    vmax_full = max(0.30, min(1.0, float(np.percentile(gt, 99.9)) * 1.15))

    top_items = [
        (f"Confocal Equiv\nPSNR: {wf_psnr:.2f} dB", confocal_equiv, "inferno", vmax_full),
        (f"{model_title} (Mean)\n{m_psnr:.2f} dB / {m_ssim:.4f} | FWHM: {fwhm_s}", pred_mean, "inferno", vmax_full),
        (f"Ground Truth (High-NA)\nMedian FWHM: {gt_fwhm_s}", gt, "inferno", vmax_full),
        (f"Credibility Map Cred.(δ=0.20)\nMean Cred: {float(cred_map.mean()):.3f}", cred_map, "viridis", 1.0),
    ]
    for idx, (title, img, cmap_name, vm) in enumerate(top_items):
        ax = axes[0, idx]
        im = ax.imshow(img, cmap=cmap_name, vmin=0.0, vmax=vm)
        ax.set_title(title, fontsize=9.3)
        ax.axis("off")
        rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.2, edgecolor="cyan", facecolor="none")
        ax.add_patch(rect)
        if idx == 3:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    line_xs_roi = anchor["xs"] - x0
    line_ys_roi = anchor["ys"] - y0

    # Bottom 0: ROI AleaU
    ax_a = axes[1, 0]
    alea_roi = alea_std[y0:y1, x0:x1]
    vmax_a = max(0.01, float(np.percentile(alea_std, 99.5)))
    im_a = ax_a.imshow(alea_roi, cmap="turbo", vmin=0.0, vmax=vmax_a)
    ax_a.plot(line_xs_roi, line_ys_roi, color="white", linestyle="--", linewidth=1.3)
    ax_a.set_title(f"ROI AleaU (σ_AleaU)\nFG-AleaU = {fg_alea:.4f}", fontsize=9.3)
    ax_a.axis("off")
    fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.03)

    # Bottom 1: ROI EpisU
    ax_e = axes[1, 1]
    epis_roi = epis_std[y0:y1, x0:x1]
    vmax_e = max(0.003, float(np.percentile(epis_std, 99.5)))
    im_e = ax_e.imshow(epis_roi, cmap="magma", vmin=0.0, vmax=vmax_e)
    ax_e.plot(line_xs_roi, line_ys_roi, color="cyan", linestyle="--", linewidth=1.3)
    ax_e.set_title(f"ROI EpisU (σ_EpisU, K=5 SGLD)\nFG-EpisU = {fg_epis:.5f}", fontsize=9.3)
    ax_e.axis("off")
    fig.colorbar(im_e, ax=ax_e, fraction=0.046, pad=0.03)

    # Bottom 2: 1D Absolute Intensity Profile with ±3σ Credible Interval Band (Fig. 1g of Nat. Commun. 2025)
    ax_p = axes[1, 2]
    offsets = anchor["offsets"]
    p_mu = sample_profile_1d(pred_mean, anchor["ys"], anchor["xs"])
    p_sig = sample_profile_1d(np.sqrt(alea_std ** 2 + epis_std ** 2), anchor["ys"], anchor["xs"])
    p_gt = sample_profile_1d(gt, anchor["ys"], anchor["xs"])
    p_wf = sample_profile_1d(confocal_equiv, anchor["ys"], anchor["xs"])

    ax_p.fill_between(
        offsets,
        np.clip(p_mu - 3.0 * p_sig, 0.0, 1.1),
        np.clip(p_mu + 3.0 * p_sig, 0.0, 1.1),
        color="#72efdd",
        alpha=0.35,
        label="±3σ Credible Interval",
    )
    ax_p.plot(offsets, p_wf, color="#ff9f1c", linestyle="--", linewidth=1.4, label="Confocal")
    ax_p.plot(offsets, p_mu, color="#0077b6", linewidth=2.0, label="PG-Bayes Mean")
    ax_p.plot(offsets, p_gt, color="#e63946", linestyle=":", linewidth=1.9, label="GT")
    ax_p.set_title("1D Profile & ±3σ Credible Interval", fontsize=9.3)
    ax_p.set_xlabel("Normal Offset (px)", fontsize=8.5)
    ax_p.set_ylabel("Fluorescence Intensity", fontsize=8.5)
    ax_p.grid(True, linestyle="--", alpha=0.35)
    ax_p.legend(fontsize=7.6, loc="upper right")

    # Bottom 3: Calibration Diagram & Sparsification Error Comparison
    ax_c = axes[1, 3]
    fracs = spars_dict["fractions"]
    b_mae = max(float(spars_dict["oracle"][0]), 1e-8)
    ax_c.plot(fracs, spars_dict["oracle"] / b_mae, color="#2b2d42", linestyle=":", linewidth=1.7, label="Oracle Error")
    ax_c.plot(
        fracs,
        spars_dict["aleau"] / b_mae,
        color="#2a9d8f",
        linewidth=2.0,
        label=f"PG-AleaU (AUSE={spars_dict['ause_aleau']:.3f})",
    )
    ax_c.plot(
        fracs,
        spars_dict["squirrel"] / b_mae,
        color="#e76f51",
        linestyle="--",
        linewidth=1.6,
        label=f"SQUIRREL (AUSE={spars_dict['ause_squirrel']:.3f})",
    )
    ax_c.plot(calib_probs, calib_freqs, color="#6a4c93", marker=".", markersize=3.5, linewidth=1.2, alpha=0.8, label=f"Calib (MAE={calib_mae:.3f})")
    ax_c.set_title("Sparsification & Calibration Curve", fontsize=9.3)
    ax_c.set_xlabel("Removed Fraction / Prob κ", fontsize=8.5)
    ax_c.set_ylabel("Norm. Remaining MAE / Freq κ'", fontsize=8.5)
    ax_c.grid(True, linestyle="--", alpha=0.35)
    ax_c.legend(fontsize=7.4, loc="best")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
