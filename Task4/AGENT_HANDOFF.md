# Task4 Agent Handoff Document (`ImageRevival / Task4`)

This document provides a concise technical handoff for AI agents continuing work on **Task4 (`PI-sLSSIM` & `PG-Bayes-sLSSIM`)**.

---

## 1. Environment & Engineering Rules (Mandatory)

- **Spec**: Always read and follow [AGENTS.md](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/AGENTS.md) at the repository root.
- **OS & Shell**: Windows + PowerShell 5.1 (use `;` instead of `&&`; never use `rm -rf`).
- **Python**: Always use `.venv\Scripts\python.exe` (never install packages globally).
- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM). Use `CUDA` + `bfloat16` AMP and tiled inference (`256×256`, `overlap=32`) for `1004×1004` images.
- **Data & Output Isolation**:
  - Read datasets **only** from `datasets/Task4/` (`train/`, `val/`, `val_stress/`).
  - Save checkpoints **only** to `model/Task4/PI_sLSSIM/` with timestamped names.
  - Save **only** comparison plots (`*_comparison.png`) and `training_loss_curve.png` to `output/Task4/PI_sLSSIM/<script_stem>/`.

---

## 2. Current Codebase Map (`Task4/`)

- [prepare_task4_dataset.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/prepare_task4_dataset.py): Zero-copy NTFS hardlink builder for `train` (279 pairs) and `val` (16 pairs), plus 4 stress-test splits under `datasets/Task4/val_stress/`:
  - `snr_low`, `snr_very_low`, `mie_scattering`, `zernike_aberration`.
- [physics_priors.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/physics_priors.py):
  - `PhysicsInformedSIMLoss`: Foreground-weighted Charbonnier (`5×5` envelope) + `EdgeGradientLoss` + passband-aware `FourierMagnitudeLoss` + `CleanSIMForwardConsistencyLoss` + `HessianContinuityLoss` (supports `spatial_weight`) + `BackgroundSparsePositivityLoss`.
  - Noll Zernike pupil/PSF/OTF operator (`apply_zernike_aberration_to_sim_stack`, DC-conserving).
  - `compute_optical_uncertainty_observables`: 5-channel shift-invariant physical observables (`[mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise]`) + `PhysicsGuidedHeteroscedasticLoss` (spatial log-variance NLL + 9-frame SIM forward variance propagation).
- [optical_metrics.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/optical_metrics.py):
  - Optical & Bayesian metrics: `FWHM`, `Dip Ratio`, `Radial Log-FFT`, `SQUIRREL-RSE`, `Leak_GB`, `V_perp / V_par` (*Hessian-SIM*), `Cred.(δ)`, `Calib-MAE`, `FG-AleaU / FG-EpisU`, `AUSE` sparsification curves, and `2×4` plotting.
- `Task4/PI_sLSSIM/`:
  - [pi_slssim_model.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/pi_slssim_model.py): `PIDLsLSSIM_RCAN` (supports `enable_uncertainty_head`, `17×17` local high-pass `PhysicsGuidedUncertaintyHead`, and `infer_mc_tiled_raised_cosine` with `bg_gate_tau=0.016`).
  - [1_PI_sLSSIM_Training.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/1_PI_sLSSIM_Training.py), [2_PI_sLSSIM_Testing.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/2_PI_sLSSIM_Testing.py), [3_Ablation_And_Stress_Eval.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/3_Ablation_And_Stress_Eval.py): Deterministic Phase 1/2 scripts.
  - [4_PG_Bayes_Training.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/4_PG_Bayes_Training.py), [5_PG_Bayes_Stress_Eval.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PI_sLSSIM/5_PG_Bayes_Stress_Eval.py): Phase 2.5 Physics-Guided Bayesian (`DeT` + 5-cycle `cSGLD`, $K=5$ snapshots in single `.pth`).

---

## 3. Current Baseline & Latest Verified Results

- **Best Checkpoint**: `model/Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_final_20261215_183709.pth` ($K=5$ snapshots).
- **Experiment Tracker**: Logged in [db/sim_experiments.db](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/db/sim_experiments.db) via [db/sim_experiment_db.py](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/db/sim_experiment_db.py).
- **Performance vs `Task3` (`DL-sLSSIM-RCAN` 60-epoch baseline: `30.52 dB / 0.8426`)**:
  - `val`: **`31.20 dB / 0.8654`** (`Calib-MAE = 0.064`, `AUSE = 0.141` vs `SQUIRREL 0.379`).
  - `mie_scattering`: **`30.20 dB / 0.7260`** (`+0.72 dB` over `Task3`'s `29.48 dB`).
  - `val_confocal_KIC` (no-fringe hallucination test): `FG-EpisU` rises **`1.27×`** for ex-ante KIC warning.

---

## 4. Next Steps for the Incoming Agent

1. **Implement [Task4/PRD.md](file:///e:/YangYilang/study/SZU/Projects/ImageRevival/Task4/PRD.md)** (optional next upgrade):
   - Add the lightweight out-of-focus background branch $\hat{B}$ (`enable_bg_branch: bool = False`) for energy-conserving reprojection;
   - Add $\text{CV}_{\text{alea}}$-weighted sparsity gating (`--lambda-cv-sparse`) in Step 3 `cSGLD` training.
2. **Run Black-Box Ablation (if needed for paper/report)**:
   ```powershell
   .\.venv\Scripts\python.exe Task4\PI_sLSSIM\4_PG_Bayes_Training.py --no-phys-uncer-guide --no-adaptive-hess --variant-tag bayes_blackbox
   ```
3. **Phase 3B (GT-Free Lab Adaptation)**: Replace `ForwardConfocalConsistencyLoss` with heteroscedastic Poisson–Gaussian NLL + GT-free $\Omega^c$ / conjugate sideband symmetry from `Articles/Methods/PG_self-supervised_SIM.pdf`.
