# ImageRevival — Engineering Handover (`HANDOVER.md`)

## 最新状态 · 2026-12-20 18:57

[C11 已完成](log/2026-12-20_Task4_C11.md)，Run 94–105。小时汇报已停。保留 L1 与块级权重作对照，尚未启动 C12。下文为历史信息。

## C11 更新 · 2026-12-20 14:45 启动

[查新与实验矩阵](log/2026-12-20_Task4_literature.md) · [新队列](Task4/PI_sLSSIM/run_c11.py)。复用 42，新增 123、2026 各六组。先检查进程、临时目录 ImageRevival_C11_1445.out 和 .err 及数据库，避免重复启动。下文固定种子 42 的说明只适用于旧队列。

## 当前交接 · 2026-12-20 · 研究版本 v1.0

先读 [AGENTS.md](AGENTS.md) 和 [v1.0 大版本日志](log/2026-12-20_Task4_v1.md)。以下 12 月 19 日旧快照仅供追溯，旧待办、分支状态和最优值不代表当前进度。

- C10-1 至 C10-4 已验收，队列已退出。当前目标为保留导师网络、改进训练物理约束。对照 17，首选 84，块均值 92，打乱 93。常规重建小幅改善，尚未证明分辨率提升。
- [C10 报告](log/2026-12-20_Task4_C10.md) 含权重路径和逐档梯度。先复核 4 个 Run 的初始化及批次摘要和每组 16 个样本。后续优先跨种子配对复验，未启动。当前队列固定 seed 42，换种子需修改队列与报告的筛选条件，不能直接当作新种子运行。
- 从仓库根目录执行 `.\.venv\Scripts\python.exe Task4\PI_sLSSIM\run_c10.py` 可跳过已有常规结果并执行压力评测及诊断。缺训练记录时会启动训练。仅分析请按版本日志的复核步骤操作。自动生成的 C10 报告会覆盖，请另建日期日志保存后续结论。
- 转交时保留未提交代码、log、db/sim_experiments.db、model/Task4/PI_sLSSIM 对应权重及 datasets/Task4 数据访问权限。仅复制 Git 跟踪文件不足以复验。新机器按 requirements.txt 重建本地虚拟环境。输出图可重建。

## 历史快照

> **Snapshot date:** 2026-12-19 | **Branch:** `master` @ `626c3a8` (dirty working tree — see Section 3)
> **Scope:** Complete technical handoff for an autonomous AI coding agent. All facts below were directly verified against git state, source files, SQLite databases, checkpoints, and `Venv_Check.py` unless explicitly marked **[Untested / Assumption]**.

---

## 1. Project Overview & Current Objective

**ImageRevival** is a PyTorch deep-learning image restoration and computational microscopy (Structured Illumination Microscopy, **SIM**) super-resolution repository structured as four progressive stages:

1. **Task1 (Completed):** Classical image processing baselines (Gaussian/Median/Bilateral denoising, YCbCr 2× Bicubic + Laplacian sharpening).
2. **Task2 (Completed):** General deep-learning restoration (`SimpleSRCNN`, `DnCNN`, `RCAN`, `SRGAN`) tracked in `db/experiments.db`.
3. **Task3 (Completed Baseline):** SIM super-resolution on the **BioSR** dataset (`CCPs` & `Microtubules`, 279 train / 16 val pairs):
   - Track A: `Wiener-SIM` (classical 2×) & `DFCAN-SIM` (2×, `29.77 dB`).
   - Track B: `DL-sLSSIM` (1× same-size `RCAN`, 9 raw SIM frames + 1 confocal PSF channel → `30.51 dB / 0.8423` at 60 epochs).
4. **Task4 (Active Focus):** Physics-Informed & Physics-Guided Bayesian SIM (`PI-sLSSIM` & `PG-Bayes-sLSSIM`), combining *Hessian-SIM*, *Sparse-SIM*, *Pg-SIM*, *RL-SIM*, *DL-sLSSIM*, and *BayesDL-SIM*:
   - **Phase 1 & 2 (Implemented):** Differentiable optical priors (`PhysicsInformedSIMLoss`), zero-shift Halo patch sampling, Noll Zernike wavefront aberration augmentation/stress sets, and multi-degradation optical benchmarking (`FWHM`, `Dip Ratio`, `Radial FFT`, `SQUIRREL-RSE`, `R²`, `Leak_GB`, `V_perp / V_par`).
   - **Phase 2.5 (Implemented & Benchmarked):** `PG-Bayes-sLSSIM` — decoupled heteroscedastic uncertainty head (`PhysicsGuidedUncertaintyHead` driven by 5 optical observables) + 5-cycle preconditioned `cSGLD` posterior sampling ($K=5$ snapshots packed into a single `.pth`), already exceeding Task3 on `val` (`31.71 dB / 0.8882` in `run_id=11`; `31.22 dB / 0.8712`, `Calib-MAE=0.0557` in `run_id=10`).

**Exact Current Objective:**
1. Reconcile the uncommitted working-tree edits and untracked Task4 planning/checkpoint files (see Section 3 & Section 6 P0).
2. Implement the next `PG-Bayes-sLSSIM` upgrade specified in `Task4/PRD.md`:
   - Optional explicit out-of-focus background branch $\hat{B}$ (`enable_bg_branch: bool = False`) for energy-conserving reprojection.
   - Uncertainty-weighted sparsity gating ($\text{CV}_{\text{alea}} = \sigma_{\text{alea}} / (\operatorname{ReLU}(\mu) + \epsilon)$, `--lambda-cv-sparse`) in Step 3 `cSGLD` to remove faint residual "purple haze" background fog without degrading PSNR/FWHM.
3. Optionally run the black-box Bayesian ablation (`--no-phys-uncer-guide --no-adaptive-hess`) and/or deterministic 60-epoch `1_PI_sLSSIM_Training.py` benchmark, then advance to Phase 3B (GT-free lab adaptation).

---

## 2. Architecture & Key File Map

### Tech Stack (Verified via `Venv_Check.py`)
- **OS / Shell:** Windows + PowerShell 5.1 (no Bash `&&` / `||` / `rm -rf`).
- **Python / Runtime:** Python `3.13.5` in `.venv\Scripts\python.exe`.
- **Core Libraries:** `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `numpy==2.5.5`, `opencv-python==5.1.0.95`, `scikit-image==0.26.0`, `scipy==1.18.1`, `tifffile==2026.11.16`, `matplotlib==3.11.2`.
- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM). Uses `CUDA` + `bfloat16` AMP (fallback `float16`) and `torch.backends.cudnn.benchmark = True`.

### Key Design Decisions & Rationale
- **`state_dict` Isomorphism (`PIDLsLSSIM_RCAN` ↔ `DLsLSSIM_RCAN`):** When `proximal_steps=0` and `enable_uncertainty_head=False`, `Task4`'s `PIDLsLSSIM_RCAN` has identical parameter keys to `Task3`'s `DLsLSSIM_RCAN`, allowing zero-overhead warm-starting and strict parameter-matched ablations.
- **5-Channel Physical Observables + `17×17` Local High-Pass in `PhysicsGuidedUncertaintyHead`:** Concatenates `backbone_feat - local_dc` (`17×17` avg pool) with 5 shift-invariant optical observables (`[mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise]`) to eliminate `CALayer` global-avg-pool tile-boundary block artifacts while grounding `AleaU` in SIM physics.
- **3-Step `PG-Bayes-sLSSIM` Pipeline (`4_PG_Bayes_Training.py`):**
  - *Step 1:* Warm-start deterministic backbone refinement with `PhysicsInformedSIMLoss` + Zernike/stress augmentations.
  - *Step 2 (DeT):* Freeze backbone; train `uncer_tail` via `PhysicsGuidedHeteroscedasticLoss` (spatial log-var NLL + 9-frame SIM forward variance propagation).
  - *Step 3 (`cSGLD`):* Unfreeze last 2 residual groups + tail; run cyclical preconditioned SGLD with `AleaU`-modulated adaptive Hessian (`build_aleau_adaptive_hessian_weight`) and save $K=5$ snapshots inside one `.pth` under key `posterior_snapshots`.
- **Raised-Cosine Tiled Inference (`256×256`, `overlap=32`):** Required to infer `1004×1004` BioSR validation images within 8 GB VRAM without seam artifacts.
- **Strict Task Partitioning:** `TaskN/` reads only `datasets/TaskN/`, writes checkpoints only to `model/TaskN/<ModelName>/` with timestamped filenames, and writes only comparison plots / loss curves to `output/TaskN/...`.

### Important Files Only
| Path | Role |
| :--- | :--- |
| `AGENTS.md` | Mandatory repository rules (layout, naming, DB logging, VRAM/output policies). |
| `Venv_Check.py` | Environment, package, and CUDA sanity verification script. |
| `db/sim_experiment_db.py` / `db/sim_experiments.db` | SQLite tracker for all Task3 & Task4 runs (`sim_runs`, `sim_metrics`). |
| `db/experiment_db.py` / `db/experiments.db` | SQLite tracker for Task2 runs. |
| `Task3/sim_physics.py` | Shared SIM forward physics (OTF/fringes/noise), Wiener-SIM, and TIFF I/O. |
| `Task3/DL_sLSSIM/slssim_model.py` | `DLsLSSIM_RCAN` 10-ch `scale=1` RCAN baseline architecture. |
| `Task3/DL_sLSSIM/1_DL_sLSSIM_Training.py`, `2_DL_sLSSIM_Testing.py` | Task3 baseline training/testing scripts (modified in working tree for `vmax` display). |
| `Task4/prepare_task4_dataset.py` | NTFS hardlink sync from `datasets/Task3/` → `datasets/Task4/` + generates 4 `val_stress/` splits (`snr_low`, `snr_very_low`, `mie_scattering`, `zernike_aberration`). |
| `Task4/physics_priors.py` | `PhysicsInformedSIMLoss`, Noll Zernike PSF/OTF operator (`apply_zernike_aberration_to_sim_stack`), `compute_optical_uncertainty_observables`, `build_aleau_adaptive_hessian_weight`, `PhysicsGuidedHeteroscedasticLoss`. |
| `Task4/optical_metrics.py` | Optical & Bayesian evaluators (`FWHM`, `Dip Ratio`, `Radial FFT`, `SQUIRREL-RSE`, `Leak_GB`, `V_perp/V_par`, `Cred.(δ)`, `Calib-MAE`, `FG-AleaU/EpisU`, `AUSE`) and `2×4` comparison plotting. |
| `Task4/PI_sLSSIM/pi_slssim_model.py` | `PIDLsLSSIM_RCAN`, `PhysicsGuidedUncertaintyHead`, `UnrolledProximalRefinement` (Phase 3A hook, default `proximal_steps=0`), `infer_tiled_raised_cosine`, `infer_mc_tiled_raised_cosine` (uncommitted edit: `bg_gate_tau=0.016`). |
| `Task4/PI_sLSSIM/1_PI_sLSSIM_Training.py`, `2_PI_sLSSIM_Testing.py`, `3_Ablation_And_Stress_Eval.py` | Phase 1/2 deterministic training (contains `PIsLSSIMPatchDataset` with zero-shift Halo crop, reused by script 4), testing, and multi-model stress ablation. |
| `Task4/PI_sLSSIM/4_PG_Bayes_Training.py`, `5_PG_Bayes_Stress_Eval.py` | Phase 2.5 Bayesian training (`DeT` + `cSGLD`) and 5-split + `val_confocal_kic` stress evaluation. |
| `Task4/DIAGNOSIS_DARKENING_AND_ARTIFACTS.md` | Empirical audit of darkening/artifact root causes and verified fixes. |
| `Task4/PRD.md` | Design spec for next upgrade ($\hat{B}$ background decoupling + $\text{CV}_{\text{alea}}$ sparsity gating). |
| `Task4/AGENT_HANDOFF.md` | Earlier Task4-only handoff note (untracked; partially superseded by this root `HANDOVER.md`). |
| `Articles/` (gitignored, local only) | Reference PDFs (`BayesianDL_SIM.pdf`, `DL-sLSSIM.pdf`, `Hessian-SIM.pdf`, `Pg-SIM.pdf`, `PG_self-supervised_SIM.pdf`, `Sparse-SIM.pdf`, etc.) and analysis notes. |

---

## 3. Exact Current State

### Completed & Verified
- **Environment:** `Venv_Check.py` passed (`CUDA` available on RTX 4060 Laptop GPU, PyTorch `2.14.1+cu126`, PSNR/SSIM & conv smoke tests pass).
- **Syntax Check:** `py_compile` passed with exit code `0` across all 16 Python files in `Task3/`, `Task4/`, and `db/`.
- **Datasets Present on Disk (gitignored, verified counts):**
  - `datasets/Task1/`: 2 files; `datasets/Task2/`: 105 train / 14 val.
  - `datasets/Task3/`: 279 train pairs / 16 val pairs.
  - `datasets/Task4/`: 279 train pairs / 16 val pairs + 4 stress splits under `val_stress/{snr_low, snr_very_low, mie_scattering, zernike_aberration}` (16 pairs each).
- **Recorded SIM Experiments in `db/sim_experiments.db` (all evaluated on `val`, `n=16`):**

| `run_id` | Task | Model / Variant | Epochs | `val` PSNR / SSIM | `FWHM` / `RSE` | `Calib-MAE` | Checkpoint (`model/...`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Task3 | `DFCAN_SIM` (2×) | 60 | `29.77 dB / 0.8242` | — | — | `Task3/DFCAN_SIM/sim_dfcan_best_20261207_201949.pth` |
| 3 | Task3 | `DL-sLSSIM-RCAN` (baseline) | 60 | `30.51 dB / 0.8423` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261210_144905.pth` |
| 7 | Task4 | `PI-sLSSIM (pi_calibrated)` | 5 | `30.13 dB / 0.8393` | `5.59 / 0.0342` | — | `Task4/PI_sLSSIM/pi_slssim_pi_calibrated_20261214_220203.pth` |
| 8 | Task4 | `PG-Bayes (pg_bayes_r1)` | 47 | `30.97 dB / 0.8531` | `6.16 / 0.0297` | `0.2332` | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_r1_20261215_135655.pth` |
| 9 | Task4 | `PG-Bayes (pg_bayes_full)` | 46 | `31.22 dB / 0.8712` | `6.11 / 0.0288` | `0.0778` | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_full_20261215_162144.pth` |
| 10 | Task4 | `PG-Bayes (pg_bayes_final)` | 12 | `31.22 dB / 0.8712` | `6.11 / 0.0288` | **`0.0557`** | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_final_20261215_183709.pth` |
| **11** | **Task4** | **`PG-Bayes (pg_bayes_full)`** | **50** | **`31.71 dB / 0.8882`** | **`6.11 / 0.0278`** | `0.0785` | **`Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_full_20261215_192916.pth`** |
| 12 | Task3 | `DL-sLSSIM-RCAN` (untracked) | 40 | `30.01 dB / 0.8303` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth` |
| 13 | Task3 | `DL-sLSSIM-RCAN` (untracked) | 40 | `30.06 dB / 0.8325` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261216_124152.pth` |

### In-Progress / Partial / Not Yet Run
- **`Task4/PRD.md` features (`enable_bg_branch` & `--lambda-cv-sparse`):** Designed in `Task4/PRD.md`, **not yet implemented** in `pi_slssim_model.py`, `physics_priors.py`, or `4_PG_Bayes_Training.py`.
- **Deterministic 60-epoch `PI-sLSSIM` (`1_PI_sLSSIM_Training.py`):** All P0 bug fixes from `DIAGNOSIS_DARKENING_AND_ARTIFACTS.md` are in the codebase, but only a 5-epoch run (`run_id=7`, `30.13 dB`) exists in `sim_experiments.db`; a full 60-epoch deterministic run has not been executed yet.
- **Black-box Bayesian ablation (`--no-phys-uncer-guide --no-adaptive-hess`):** Supported in `4_PG_Bayes_Training.py`, not yet run/logged.
- **Phase 3A (`UnrolledProximalRefinement`, `proximal_steps > 0`) & Phase 3B (GT-free lab adaptation):** Hook exists (`proximal_steps=0` default); not yet trained or evaluated.

### Uncommitted Changes & Untracked Files (`git status -sb`)
- **Modified (4 files):**
  - `Task3/DL_sLSSIM/1_DL_sLSSIM_Training.py` & `2_DL_sLSSIM_Testing.py`: Changed plot `vmax` from `1.0` to `max(0.30, min(1.0, p99.9(gt) * 1.15))` for panels 1–3 (raw frame stays `1.0`) to match Task4 visualization scale.
  - `Task4/PI_sLSSIM/pi_slssim_model.py` (line 544): Raised default `bg_gate_tau` in `infer_mc_tiled_raised_cosine` from `0.008` to `0.016` (lightweight post-hoc soft background gate to damp faint cSGLD zero-point floor).
  - `db/sim_experiments.db`: Updated with `run_id` 12 & 13 (two 40-epoch Task3 runs).
- **Untracked (4 files):**
  - `Task4/PRD.md`, `Task4/AGENT_HANDOFF.md`.
  - `model/Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth` and `slssim_rcan_20261216_124152.pth` (~10 MB each).

---

## 4. Known Issues, Gotchas & Dead Ends

### Active Gotchas & Edge Cases
1. **Auto-Load Checkpoint Mismatch (`mtime` vs Best Metric):**
   - In `Task4/PI_sLSSIM/`, `find_latest_bayes_checkpoint` sorts by `mtime` descending → auto-loads `pg_bayes_full_20261215_192916.pth` (`run_id=11`, `31.71 dB`, `Calib-MAE=0.0785`), NOT `pg_bayes_final_20261215_183709.pth` (`run_id=10`, `31.22 dB`, `Calib-MAE=0.0557`) cited in `Task4/AGENT_HANDOFF.md` and `README.md`. Always pass `--ckpt` or `--variant-tag` explicitly when comparing variants.
   - In `Task3/DL_sLSSIM/`, the two untracked 40-epoch checkpoints (`30.01 / 30.06 dB`) are newer than the 60-epoch `30.51 dB` baseline (`slssim_rcan_20261210_144905.pth`). `2_DL_sLSSIM_Testing.py` auto-loads by `mtime` (picking the weaker 40-epoch weight), while `5_PG_Bayes_Stress_Eval.py`'s `find_best_task3_baseline` selects by highest `epochs` (`60`).
2. **Doc / Comment Drift:**
   - `README.md` still reports `31.22 dB` (`run_id=10`) rather than `31.71 dB` (`run_id=11`), and `Task4/PI_sLSSIM/pi_slssim_model.py` docstring on `PhysicsGuidedUncertaintyHead` says "3-channel observables" while the actual code (`nn.Conv2d(features + 5, ...)` and `compute_optical_uncertainty_observables`) uses **5 channels** (`[mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise]`).
3. **Residual Background "Purple Haze" Under `inferno` Scaling:**
   - Because BioSR `CCPs` images are ~96.9% dark background (`gt < 0.005`) and `vmax` is scaled to `p99.9 * 1.15 ≈ 0.40`, tiny residual background values (`0.02–0.03`) cross the black-to-purple threshold of `inferno`. The current `bg_gate_tau=0.016` soft gate in `infer_mc_tiled_raised_cosine` is a post-hoc mitigation; `Task4/PRD.md` targets the root cause via $\hat{B}$ decoupling + $\text{CV}_{\text{alea}}$ sparsity.
4. **Windows `DataLoader` Multiprocessing & Line Endings:**
   - Keep `--num-workers 0` on Windows (default) to avoid spawn overhead/pickling issues with `@lru_cache`.
   - Git warns `LF will be replaced by CRLF` on several Python files; avoid mass reformatting diffs.
5. **No Automated Unit Test Suite:**
   - There is no `pytest` suite; verification relies on `py_compile`, `Venv_Check.py`, and targeted smoke/eval runs.

### Dead Ends & Falsified Hypotheses (DO NOT REPEAT — verified in `Task4/DIAGNOSIS_DARKENING_AND_ARTIFACTS.md`)
- **Do NOT add local patch `min-max` re-normalization in augmentations:** Previously inflated `max(raw)/max(gt)` from `0.78` to `1.44` and darkened foreground predictions by ~11%. Already removed.
- **Do NOT crop HR patches at arbitrary odd `(top, left)` then `round(top * 0.5)` for LR:** Caused `~1.08 px` misalignment on 75% of training patches (blurring hollow CCPs rings). Always keep the LR-integer + `2-LR-px Halo` crop in `PIsLSSIMPatchDataset`.
- **Do NOT use 90°/270° random rotations in SIM augmentation:** Breaks the 3-orientation SIM carrier channel ordering. Only H/V flips (incl. 180°) and intra-orientation 3-phase cyclic `np.roll` are physically valid.
- **Do NOT blame `bfloat16` for dark-region quantization:** Empirically falsified (`bf16` vs `fp32` MAE is `0.000206`). Keep `bfloat16` AMP.
- **Do NOT blame the 10th PSF channel for tile artifacts:** Zeroing channel 10 changes output by only `2.6e-5`. Tile-boundary shifts came from `CALayer`'s `AdaptiveAvgPool2d(1)` and are already mitigated by raised-cosine blending and `17×17` local high-pass in `PhysicsGuidedUncertaintyHead`.
- **Do NOT replace `cv2.INTER_CUBIC` worrying about negative-lobe clipping:** Zero negative pixels occur on BioSR (camera offset keeps min at `+0.0158`).

---

## 5. Environment, Run & Verification Commands

All commands run from repo root (`e:\YangYilang\study\SZU\Projects\ImageRevival`) in **PowerShell 5.1**. No environment variables or API keys are required.

```powershell
# 1. Install dependencies (only if recreating .venv)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Environment & CUDA sanity check
.\.venv\Scripts\python.exe Venv_Check.py

# 3. Syntax verification (mandatory before committing)
.\.venv\Scripts\python.exe -m py_compile Task4\physics_priors.py Task4\optical_metrics.py Task4\PI_sLSSIM\pi_slssim_model.py Task4\PI_sLSSIM\1_PI_sLSSIM_Training.py Task4\PI_sLSSIM\4_PG_Bayes_Training.py Task4\PI_sLSSIM\5_PG_Bayes_Stress_Eval.py

# 4. Prepare/refresh Task4 datasets & 4 stress splits (zero-copy NTFS hardlinks from Task3)
.\.venv\Scripts\python.exe Task4\prepare_task4_dataset.py

# 5. Train PG-Bayes-sLSSIM (Phase 2.5: Step1 20ep + Step2 DeT 15ep + Step3 cSGLD 15ep, K=5)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\4_PG_Bayes_Training.py --variant-tag pg_bayes_full

# 6. Evaluate PG-Bayes across all 5 splits + confocal KIC hallucination test (vs Task3 60-ep baseline)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\5_PG_Bayes_Stress_Eval.py --ckpt model\Task4\PI_sLSSIM\pg_bayes_slssim_pg_bayes_full_20261215_192916.pth

# 7. Deterministic Task4 60-epoch training & ablation eval (optional)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\1_PI_sLSSIM_Training.py --epochs 60 --variant-tag pi_full
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\3_Ablation_And_Stress_Eval.py

# 8. Inspect SQLite experiment logs
.\.venv\Scripts\python.exe db\sim_experiment_db.py
.\.venv\Scripts\python.exe db\experiment_db.py
```

---

## 6. Immediate Next Steps (P0 / P1 / P2)

### P0 — Clean Up Working Tree & Benchmark Latest Checkpoint (`run_id=11`)
1. **Verify `run_id=11` vs `run_id=10` on all 5 stress splits + `val_confocal_kic`:**
   - Run `5_PG_Bayes_Stress_Eval.py` on `pg_bayes_slssim_pg_bayes_full_20261215_192916.pth` (with current `bg_gate_tau=0.016`) and confirm whether it dominates `pg_bayes_final_20261215_183709.pth` on stress splits (`mie_scattering`, `zernike_aberration`, `snr_very_low`) and KIC ratio, not just clean `val`.
2. **Decide fate of uncommitted changes & untracked files:**
   - Review and commit (or revert) the `vmax` display edits in `Task3/DL_sLSSIM/{1_DL_sLSSIM_Training.py, 2_DL_sLSSIM_Testing.py}`, the `bg_gate_tau=0.016` change in `Task4/PI_sLSSIM/pi_slssim_model.py`, and `db/sim_experiments.db`.
   - Decide whether to keep or delete the two untracked 40-epoch Task3 weights (`model/Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth`, `slssim_rcan_20261216_124152.pth`) so they don't shadow the 60-epoch `30.51 dB` baseline on `mtime` auto-load.
   - **Acceptance criteria:** Clean `git status`, `README.md` metrics synced with the chosen best checkpoint, and `py_compile` exits `0`.

### P1 — Implement `Task4/PRD.md` ($\hat{B}$ Background Decoupling + $\text{CV}_{\text{alea}}$ Sparsity Gating)
- **Files to edit:**
  1. `Task4/PI_sLSSIM/pi_slssim_model.py`:
     - Add `enable_bg_branch: bool = False` to `PIDLsLSSIM_RCAN.__init__` and attach a lightweight smooth background branch (`AvgPool2d(16)` → `2 × Conv2d(3×3) + ReLU` → bilinear upsample → `B_hat >= 0`).
     - Thread optional `bg_hat` into `PhysicsGuidedUncertaintyHead` so forward residual becomes $R_{\text{fwd}} = |(\hat{S} * h_{\text{PSF}}) + \hat{B} - \bar{I}_{\text{raw}}|$.
  2. `Task4/physics_priors.py`:
     - Update `compute_optical_uncertainty_observables` and `ForwardConfocalConsistencyLoss` to accept optional `bg_hat: torch.Tensor | None = None`.
     - Add `compute_cv_sparsity_loss(mu_pred, log_var, eps=1e-2, max_w=10.0)` implementing $\mathcal{L}_{\text{CV-Sparse}}$.
  3. `Task4/PI_sLSSIM/4_PG_Bayes_Training.py` & `5_PG_Bayes_Stress_Eval.py`:
     - Add `--enable-bg-branch` and `--lambda-cv-sparse` CLI flags (defaults `False` / `0.0` for 100% backward compatibility) and serialize `enable_bg_branch` into checkpoint metadata.
- **Acceptance criteria:**
  - Existing checkpoints load with zero key errors when `enable_bg_branch=False`.
  - CPU smoke check verifies $\hat{B}$ smoothness and valid gradients; GPU eval via `5_PG_Bayes_Stress_Eval.py` reduces background `V_perp` / visible fog without degrading `val` PSNR (`>= 31.2 dB`), `FWHM`, or `Calib-MAE`.

### P2 — Ablations & Phase 3B (GT-Free Lab Adaptation)
- Run black-box Bayesian ablation (`4_PG_Bayes_Training.py --no-phys-uncer-guide --no-adaptive-hess --variant-tag bayes_blackbox`) and deterministic 60-epoch `1_PI_sLSSIM_Training.py --epochs 60 --variant-tag pi_full` if needed for paper/report tables.
- **[Untested / Design-only]** Phase 3B: Implement GT-free self-supervised adaptation using heteroscedastic Poisson–Gaussian NLL + conjugate sideband symmetry from `Articles/Methods/PG_self-supervised_SIM.pdf`.

---

## 7. Guardrails & Conventions (Strict — from `AGENTS.md`)

- **Shell & Python:** Always use PowerShell 5.1 syntax (`;` + `$LASTEXITCODE`, never `&&` or `rm -rf`). Always run `.venv\Scripts\python.exe`; never install packages globally.
- **Dynamic Paths Only:** Resolve `PROJECT_ROOT` via `Path(__file__).resolve()`; never hardcode absolute paths.
- **No Root Clutter:** Never create root `input/`, `data/`, `weights/`, `checkpoints/`, `results/`, or scratch scripts. Never save `.pth` files, dataset images, or plots inside `Task1/`, `Task2/`, `Task3/`, or `Task4/`.
- **Strict Data/Model/Output Isolation:**
  - `TaskN/` scripts must read **only** from `datasets/TaskN/`.
  - Save checkpoints **only** to `model/Task<N>/<ModelName>/<algorithm_tag>_YYYYMMDD_HHMMSS.pth` as self-describing dicts (never overwrite existing weights).
  - Save **only** comparison plots (`*_comparison.png`) and `training_loss_curve.png` to `output/Task<N>/...` (never batch-save individual predictions or raw stacks). Always call `matplotlib.use("Agg")` before `pyplot` and `plt.close(fig)` after `savefig`.
- **Backward Compatibility:** Do **not** break `PIDLsLSSIM_RCAN` `state_dict` compatibility with existing Task3/Task4 `.pth` checkpoints—any new module (e.g., $\hat{B}$ branch, `proximal_blocks`) must default to disabled (`False` / `0`).
- **Doc & DB Sync:** Log all Task3/Task4 training runs via `db/sim_experiment_db.py`, and keep `README.md`, `.gitignore`, and `AGENTS.md` updated whenever directory structure or datasets change.
