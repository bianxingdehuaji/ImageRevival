# ImageRevival Agent 文件管理与工程规范 (`AGENTS.md`)

本文件是 `ImageRevival` 仓库的**最高优先级文件管理与工程规范**，供接管本项目的 AI Agent 及开发者严格遵守。凡新增任务、新增算法、重构路径、保存权重或输出图像，均必须符合以下约定。

---

## 1. 运行环境与基础约定

- **操作系统与终端**：Windows + PowerShell 5.1（命令串联使用 `;` 与 `$LASTEXITCODE`，禁止使用 Bash 专属的 `&&` / `rm -rf`）。
- **Python 解释器**：统一使用项目虚拟环境 `.venv\Scripts\python.exe`，严禁向全局 Python 安装依赖。
- **硬件与精度**：本地 GPU 为 `NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)`，深度学习训练默认启用 `CUDA` + `bfloat16` AMP（不可用时回退 `float16`）与 `torch.backends.cudnn.benchmark = True`。
- **路径解析原则**：所有脚本必须通过 `Path(__file__).resolve()` 相对定位 `PROJECT_ROOT`，**严禁硬编码绝对路径**。

---

## 2. 仓库顶层目录拓扑（唯一事实来源）

```text
ImageRevival/
├── AGENTS.md                 # 本规范（Agent 接管必读）
├── README.md                 # 项目总览、实验汇总与运行指南
├── .gitignore                # Git 忽略规则（忽略 .venv/、output/ 及数据集图片）
├── requirements.txt          # Python 依赖清单
├── Venv_Check.py             # 环境与 CUDA 自检脚本
├── Task1/                    # 阶段一：传统图像处理（滤波去噪、Bicubic+锐化）
├── Task2/                    # 阶段二：经典深度学习复原（CNN/、GAN/）
├── Task3/                    # 阶段三：光学显微计算成像（SIM 超分辨率）
│   ├── sim_physics.py        # Task3 共享物理仿真与 TIFF 读取模块
│   ├── DFCAN_SIM/            # 路线 A：Wiener-SIM 与 DFCAN-SIM (2x)
│   └── DL_sLSSIM/            # 路线 B：DL-sLSSIM (RCAN, scale=1)
├── datasets/                 # 按 Task 分区管理的数据集根目录（禁止再建根目录 input/）
│   ├── Task1/                # Task1 输入图像（原根目录 input/ 已迁入此处）
│   ├── Task2/                # Task2 自然图像数据集（train/ 与 val/）
│   └── Task3/                # Task3 显微 SIM 共用数据集（train/{raw,gt} 与 val/{raw,gt}）
├── model/                    # 按 Task-模型分类集中存放所有训练权重
│   ├── Task2/                # SRCNN/、DnCNN/、RCAN/、SRGAN/
│   └── Task3/                # DFCAN_SIM/、DL_sLSSIM/
├── output/                   # 运行输出目录（仅存对比图与训练曲线，Git 全量忽略）
│   └── README.md             # 输出体积控制声明
└── db/                       # SQLite3 实验记录模块与数据库
    ├── experiment_db.py      # Task2 自然图像实验接口
    ├── experiments.db        # Task2 实验数据库
    ├── sim_experiment_db.py  # Task3 显微 SIM 实验接口
    └── sim_experiments.db    # Task3 显微 SIM 实验数据库
```

> **禁止事项**：
> - 禁止在仓库根目录创建新的 `input/`、`data/`、`weights/`、`checkpoints/`、`results/` 或临时脚本。
> - 禁止在代码目录（`Task1/`、`Task2/`、`Task3/`）内直接保存 `.pth` 权重、图片数据或训练输出。

---

## 3. 数据集管理规范 (`datasets/`)

1. **按任务一一对应分区**：
   - `TaskN/` 的代码**只读取** `datasets/TaskN/` 下的数据，禁止跨任务混用或退回根目录 `input/`。
   - 若未来新增 `Task4/`，必须同步建立 `datasets/Task4/` 并更新 `.gitignore`。
2. **各任务内部约定**：
   - `datasets/Task1/`：直接存放传统算法测试图像（`.png/.jpg/.tif` 等）及 `.gitkeep`。
   - `datasets/Task2/`：严格划分为 `train/` 与 `val/`，防止数据泄漏。
   - `datasets/Task3/`：供 `Task3/` 内所有 SIM 算法（`DFCAN_SIM`、`DL_sLSSIM` 等）共用，结构为 `{train,val}/{raw,gt}`，并在 `datasets/Task3/README.md` 保留公开数据集来源与划分声明。
3. **Git 忽略规范**：
   - 所有实际图片与 `.mrc/.tif` 数据文件必须被 `.gitignore` 忽略，**仅追踪目录骨架（`.gitkeep`）与说明文档（`README.md`）**。

---

## 4. 模型权重管理规范 (`model/`)

1. **按 Task-模型分类集中存放**：所有模型权重统一保存至 `model/Task<N>/<ModelName>/`（如 `model/Task2/SRCNN/`、`model/Task3/DFCAN_SIM/`、`model/Task3/DL_sLSSIM/`），禁止平铺在 `model/` 根目录或分散到 `output/`、`Task*/` 中。
2. **防覆盖时间戳命名**：新训练权重必须采用 `<algorithm_tag>_YYYYMMDD_HHMMSS.pth` 命名（如 `sim_dfcan_best_20261207_201949.pth`、`slssim_rcan_20261208_094224.pth`），确保多次实验权重不互相覆盖。
3. **自描述 Checkpoint 格式**：新模型保存权重时优先使用 `dict` 封装 `model_state_dict` 及关键超参数（如 `features`、`num_groups`、`scale`、`psf_sigma`、`best_loss`），避免推理脚本硬编码网络结构参数。
4. **自动加载最新权重**：所有推理/测试脚本默认按文件修改时间（`mtime` 降序）自动加载 `model/Task<N>/<ModelName>/` 下对应前缀的最新权重，同时提供 `--ckpt` 参数允许手动指定历史版本。

---

## 5. 输出与磁盘体积控制规范 (`output/`)

1. **镜像目录结构**：输出目录必须与代码层级保持镜像对应，例如：
   - `output/Task1/`
   - `output/Task2/<script_stem>/`
   - `output/Task3/<SubAlg>/<script_stem>/`
2. **仅保留对比图与训练曲线（防体积爆炸）**：
   - 训练与推理脚本**只允许保存**拼图对比图（`*_comparison.png`）和训练损失曲线（`training_loss_curve.png`）。
   - **禁止**在 `Task2/`、`Task3/` 及后续新任务中批量保存单张中间图、单张预测图或原始图像栈。
3. **非交互式绘图**：训练与推理脚本在导入 `matplotlib.pyplot` 前应使用无头后端 `matplotlib.use("Agg")`，并在每次 `savefig` 后显式 `plt.close(fig)` 防止内存泄漏。

---

## 6. 实验数据库规范 (`db/`)

- **Task2（自然图像复原）**：统一调用 `db/experiment_db.py` 写入 `db/experiments.db`。
- **Task3（显微 SIM 超分）**：统一调用 `db/sim_experiment_db.py` 写入 `db/sim_experiments.db`（`init_sim_db` / `log_sim_run` / `log_sim_metric`）。
- 每次训练结束后必须记录 `model_name`、关键超参数、`best_loss`、相对项目根路径的 `ckpt_path` 以及验证集逐样本指标（PSNR / SSIM / NRMSE）。

---

## 7. 代码与性能工程规范

1. **多算法子目录组织**：同一 `TaskN/` 包含多个算法时，按算法建子目录（如 `Task3/DFCAN_SIM/`、`Task3/DL_sLSSIM/`），跨算法复用的基础模块放在 `TaskN/` 顶层（如 `Task3/sim_physics.py`）。
2. **内存与显存控制**：
   - DataLoader 读取大尺寸原图时使用有界 `@lru_cache`，先裁剪小 Patch 再做归一化/插值。
   - 大图推理（如 `1004×1004`）必须使用滑窗分块推理（tiled inference）防止 8 GB 显存 OOM。
3. **文档同步**：任何目录移动、新增任务或数据集结构调整，必须同步更新 `README.md`、`.gitignore` 与本文件 `AGENTS.md`。

---

## 8. Agent 接管与提交前自检清单

在完成任意代码修改或新增实验前，Agent 必须逐项确认：
- [ ] 新脚本是否通过 `Path(__file__).resolve()` 动态定位 `PROJECT_ROOT`？
- [ ] 数据读取路径是否严格指向 `datasets/TaskN/`？
- [ ] 权重是否带时间戳保存在 `model/Task<N>/<ModelName>/`，且推理脚本能自动加载最新权重？
- [ ] `output/` 是否仅产出对比图与 loss 曲线，未产生散装大图？
- [ ] 是否已通过 `.venv\Scripts\python.exe -m py_compile` 检查语法，并运行最小闭环冒烟测试？
- [ ] 若改动了目录结构，是否已同步更新 `.gitignore`、`README.md` 与 `AGENTS.md`？
