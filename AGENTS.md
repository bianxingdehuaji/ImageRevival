# ImageRevival Agent Guidelines (`AGENTS.md`)

交接入口见 [HANDOVER.md](HANDOVER.md) 和 [研究版本 v1.0](log/2026-12-20_Task4_v1.md)。新实验先核实数据库、权重与当前工作树，保留历史报告。

Highest-priority file management and engineering spec for AI agents and developers working on `ImageRevival`. All new tasks, algorithms, refactors, checkpoints, and outputs must comply.

---

## 1. Environment & Basics

- **OS & Shell**: Windows + PowerShell 5.1 (chain commands with `;` and `$LASTEXITCODE`; never use Bash `&&` or `rm -rf`).
- **Python**: Always use `.venv\Scripts\python.exe`; never install packages globally.
- **Hardware & Precision**: `NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)`. Default to `CUDA` + `bfloat16` AMP (fallback `float16`) and `torch.backends.cudnn.benchmark = True`.
- **Path Resolution**: Always resolve `PROJECT_ROOT` dynamically via `Path(__file__).resolve()`; never hardcode absolute paths.

---

## 2. Repository Layout (Single Source of Truth)

```text
ImageRevival/
├── AGENTS.md                 # This spec (mandatory read for agents)
├── README.md                 # Project overview, experiments, usage
├── .gitignore                # Ignores .venv/, output/, and dataset images
├── requirements.txt          # Python dependencies
├── Venv_Check.py             # Environment & CUDA check
├── Task1/                    # Classical IP (denoising filters, Bicubic + sharpen)
├── Task2/                    # Classical DL restoration (CNN/, GAN/)
├── Task3/                    # Computational microscopy (SIM super-resolution)
│   ├── sim_physics.py        # Shared SIM physics simulation & TIFF I/O
│   ├── DFCAN_SIM/            # Track A: Wiener-SIM & DFCAN-SIM (2x)
│   └── DL_sLSSIM/            # Track B: DL-sLSSIM (RCAN, scale=1)
├── Task4/                    # Physics-informed & PG-Bayesian SIM (DL-sLSSIM + Optical Priors + BNN)
│   ├── prepare_task4_dataset.py # NTFS hardlink builder & SNR/Mie-scattering/Zernike stress sets
│   ├── physics_priors.py     # Differentiable optical priors, Zernike OTF, heteroscedastic & adaptive Hessian
│   ├── optical_metrics.py    # Optical & Bayesian metrics (FWHM, Dip, RSE, V_perp/V_par, Calib-MAE, AUSE)
│   └── PI_sLSSIM/            # Deterministic (1-3) & Phase 2.5 PG-Bayes (4-5) training/eval scripts
├── exam/                     # Cross-exam workflow archive (prompt/{builder,examiner}/, report/{builder,examiner}/)
├── log/                      # Tracked Markdown research reports and README.md index
├── datasets/                 # Task-partitioned datasets (never recreate root input/)
│   ├── Task1/                # Task1 test images (migrated from old root input/)
│   ├── Task2/                # Task2 natural images (train/, val/)
│   ├── Task3/                # Shared Task3 SIM dataset (train/{raw,gt}, val/{raw,gt})
│   └── Task4/                # Task4 SIM dataset (train/, val/, val_stress/{snr_low,snr_very_low,mie_scattering,zernike_aberration})
├── model/                    # Checkpoints organized by Task/ModelName
│   ├── Task2/                # SRCNN/, DnCNN/, RCAN/, SRGAN/
│   ├── Task3/                # DFCAN_SIM/, DL_sLSSIM/
│   └── Task4/                # PI_sLSSIM/ timestamped physics-informed checkpoints
├── output/                   # Outputs (comparison plots & loss curves only; gitignored)
│   └── README.md             # Output size-control policy
└── db/                       # SQLite3 experiment trackers
    ├── experiment_db.py      # Task2 DB API
    ├── experiments.db        # Task2 SQLite DB
    ├── sim_experiment_db.py  # Task3 SIM DB API
    └── sim_experiments.db    # Task3 SIM SQLite DB
```

> **Prohibited**:
> - Never create root `input/`, `data/`, `weights/`, `checkpoints/`, `results/`, or scratch scripts.
> - Never save `.pth` weights, dataset images, or outputs inside `Task1/`, `Task2/`, or `Task3/`.

---

## 3. Datasets (`datasets/`)

1. **Strict Task Partitioning**: `TaskN/` scripts must only read `datasets/TaskN/`. Any new `Task4/` requires `datasets/Task4/` and matching `.gitignore` rules.
2. **Per-Task Structure**:
   - `datasets/Task1/`: Classical test images + `.gitkeep`.
   - `datasets/Task2/`: `train/` and `val/` split (no data leakage).
   - `datasets/Task3/`: Shared across all `Task3/` SIM algorithms (`{train,val}/{raw,gt}` + `README.md`).
3. **Git Tracking**: Ignore all actual images and `.mrc`/`.tif` data; track only `.gitkeep` skeletons and `README.md`.

---

## 4. Checkpoints (`model/`)

1. **Categorized Storage**: Save all weights under `model/Task<N>/<ModelName>/` (e.g., `model/Task2/SRCNN/`, `model/Task3/DFCAN_SIM/`, `model/Task3/DL_sLSSIM/`). Never flatten into `model/`, `output/`, or `Task*/`.
2. **Timestamped Naming**: Name new checkpoints `<algorithm_tag>_YYYYMMDD_HHMMSS.pth` (e.g., `sim_dfcan_best_20261207_201949.pth`, `slssim_rcan_20261208_094224.pth`) to prevent overwrites.
3. **Self-Describing Dicts**: Prefer saving a `dict` containing `model_state_dict` and key hyperparameters (`features`, `num_groups`, `scale`, `psf_sigma`, `best_loss`).
4. **Auto-Load Latest**: Inference scripts must auto-load the latest matching weight in `model/Task<N>/<ModelName>/` by `mtime` descending, and provide `--ckpt` for manual override.

---

## 5. Outputs & Disk Control (`output/`)

1. **Mirrored Paths**: Mirror the code hierarchy:
   - `output/Task1/`
   - `output/Task2/<script_stem>/`
   - `output/Task3/<SubAlg>/<script_stem>/`
2. **Comparison & Curves Only**:
   - Scripts may only save stitched comparison figures (`*_comparison.png`) and `training_loss_curve.png`.
   - Never batch-save single intermediate/predicted images or raw stacks in `Task2/`, `Task3/`, or newer tasks.
3. **Headless Plotting**: Call `matplotlib.use("Agg")` before importing `pyplot`, and `plt.close(fig)` after every `savefig`.

---

## 6. Experiment Databases (`db/`)

- **Task2**: Log via `db/experiment_db.py` -> `db/experiments.db`.
- **Task3 & Task4**: Log via `db/sim_experiment_db.py` (`init_sim_db`, `log_sim_run`, `log_sim_metric`) -> `db/sim_experiments.db` (tracks `task_tag`, `loss_config`, `eval_split`, `PSNR / SSIM / NRMSE / FWHM / SQUIRREL-RSE / FG-AleaU / FG-EpisU / Calib-MAE`).
- Record `model_name`, key hyperparameters, `best_loss`, relative `ckpt_path`, and per-sample validation metrics (PSNR / SSIM / NRMSE).

---

## 7. Code & Performance

1. **Multi-Algorithm Subfolders**: Group multiple algorithms under `TaskN/<SubAlg>/` and place shared utilities at `TaskN/` root (e.g., `Task3/sim_physics.py`).
2. **Memory & VRAM**:
   - Use bounded `@lru_cache` in DataLoaders; crop patches before normalization/interpolation.
   - Use tiled inference for large images (e.g., `1004x1004`) to avoid 8 GB VRAM OOM.
3. **Doc Sync**: Any directory move, new task, or dataset change must update `README.md`, `.gitignore`, and `AGENTS.md`.

---

## 8. Research logs

- Save stage reports in `log/YYYY-MM-DD_TaskN_topic.md` and link them from `log/README.md`. Use a new dated entry for later experiments so earlier conclusions remain traceable.
- Include the question, baseline and run IDs, data split, controlled settings, metrics, limitations and reproduction commands. Separate optical calibration metrics from reconstruction metrics.
- Cite primary papers next to the relevant method. Distinguish original equations, project adaptations and untested ideas. State which constraints were actually enabled for the reported model.
- Track Markdown only. Link to figures under `output/`, weights under `model/` and experiment records under `db/` using relative paths. Do not copy generated artifacts, local papers or raw console logs into `log/`.

## 9. Pre-Completion Checklist

- [ ] `PROJECT_ROOT` resolved via `Path(__file__).resolve()` (no hardcoded paths)?
- [ ] Data read strictly from `datasets/TaskN/`?
- [ ] Checkpoints saved with timestamps under `model/Task<N>/<ModelName>/` and auto-loaded by testing scripts?
- [ ] `output/` contains only comparison plots and loss curves?
- [ ] Syntax verified with `.venv\Scripts\python.exe -m py_compile` and smoke-tested?
- [ ] `.gitignore`, `README.md`, and `AGENTS.md` updated if structure changed?

## 10. External evaluation data

C19 stores BioTISR under datasets/Task4/external_biotisr/ separately from training. See datasets/Task4/README.md for provenance and log/2026-12-21_Task4_C19.md for the evaluated fields.

C20 uses 44 additional BioTISR fields. Cell 054 duplicates C19 Cell 049. See Task4/prepare_biotisr.py and datasets/Task4/README.md for the split used in evaluation.

## 11. Cross-exam workflow (`exam/`)

- Store new Builder handover/execution prompts under `exam/prompt/builder/` and Examiner review prompts under `exam/prompt/examiner/`. Do not leave `*_PROMPT.md` files in the repository root.
- Keep canonical research logs and cross-exam reports in `log/YYYY-MM-DD_TaskN_topic.md` to preserve history, and maintain role-based index entries in `exam/report/builder/README.md` and `exam/report/examiner/README.md`.
- Examiners default to read-only verification of `db/sim_experiments.db`, checkpoints, and metrics; record corrections via traceable entries rather than overwriting historical reports or weights.
