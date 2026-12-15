# ImageRevival — 图像复原与结构光显微（SIM）重建学习工程

本项目为个人深度学习图像复原与计算光学成像学习仓库，路线为：**传统图像处理基线（Task1）→ 通用深度学习复原（Task2）→ 结构光显微超分辨率重建（Task3）→ 物理约束与多退化鲁棒 SIM 超分辨率（Task4）**。

---

## 一、 阶段进度与实验结果汇总

### 1. 前期基础（已完成）
* **Task1（传统图像处理）**：高斯 / 中值 / 双边滤波去噪（$\sigma=25$），YCbCr 2× Bicubic 插值与拉普拉斯锐化。
* **Task2（通用深度学习复原）**：打通 PyTorch 训练、Patch 数据增强、混合精度与权重推理闭环（记录于 `db/experiments.db`）：
  * `SimpleSRCNN`（2× 超分）：`31.24 dB` (Bicubic) → `32.97 dB / 0.9781`
  * `DnCNN`（17 层去噪，$\sigma=25$）：`21.99 dB` (Noisy) → `29.43 ~ 30.49 dB`
  * `RCAN`（通道注意力 2× 超分）与 `SRGAN`（4× 感知对抗超分）：`25.57 dB` (Bicubic) → `25.26 dB`（验证 PSNR 与视觉锐度的权衡）

### 2. 当前重点：Task3 扫描结构光显微重建（SIM）
基于公开 **BioSR** 数据集（`datasets/Task3/`，共 **279 组训练 / 16 组独立验证**，含 `CCPs` 与 `Microtubules`），所有实验超参数与逐样本指标自动记录于 `db/sim_experiments.db`：

| 模型 / 路线 | 任务设定 | 核心输入与结构 | 训练轮数 | 基准 PSNR（宽场/共聚焦） | 模型输出（PSNR / SSIM） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Wiener-SIM` | 2× 传统基线 | 9 帧条纹 → Gustafsson 频域相位解调 + 维纳滤波 | — | — | 传统物理基线对照 |
| `DFCAN-SIM` | 2× 超分 | 9 帧条纹 → `FCALayer` 频域通道注意力 + 空频 L1 损失 | 60 | `21.29 dB` | **`29.77 dB`** |
| `DL-sLSSIM-RCAN` (Task3) | 1× 同尺寸重建 | **9 帧条纹 + 1 通道共聚焦 PSF** → `RCAN` + `L1 Loss` | 60 | `21.28 dB` | **`30.51 dB` / `0.8423`** |
| `PG-Bayes-sLSSIM` (Task4) | 1× 物理引导贝叶斯 | **光学先验 + Zernike 增强 + 物理引导双头 `AleaU` + `cSGLD` ($K=5$)** | 31+ | `21.28 dB` | **`31.22 dB` / `0.8712`** (`Calib-MAE=0.056`) |

> 说明：`DL-sLSSIM-RCAN` 对应论文 *Optics Express* (2026) 的算法结构复现，验证大图（`1004×1004`）采用 `256×256`（`overlap=32`）滑窗推理以适配 8 GB 显存。

---

## 二、 Task4 进展：物理约束结构光显微超分辨率（Physics-Informed DL-sLSSIM）

在 `Task3/DL_sLSSIM` 基础上融合 *Hessian-SIM* (*Nat. Biotechnol.* 2018)、*Sparse-SIM* (*Nat. Biotechnol.* 2022)、*mP-SIM* (*Engineering* 2022) 与 *DL-sLSSIM* (*Optics Express* 2026) 的核心物理构想：

* **Phase 1（零推理开销物理先验损失闭环，已实现）**：集成帧间去背景总能量均衡与 `PhysicsInformedSIMLoss`（空域 `L1` + 径向高频加权 `FFT` + 二阶 `Hessian` 连续性 + 离焦雾霾分离重加权 `Sparse` + 非负约束 + 共聚焦 `PSF` 前向回卷一致性）。
* **Phase 2（多物理退化压力集、Zernike 像差增强与六维光学评测，已实现）**：构建 `snr_low`、`snr_very_low`、`mie_scattering`（米氏散射非均匀条纹畸变）与 `zernike_aberration`（Noll $\mathcal{P}=\{4,5,6\}$ 离焦 + 正交像散波前畸变，$\text{RMS}\in[0.15\lambda, 0.22\lambda]$）四大独立验证压力集（`datasets/Task4/val_stress/`），在训练期支持三阶段课程 Zernike 波前像差增强（`--zernike-aug-prob` / `--zernike-max-rms`），并支持 `DL-Confocal` / 少帧消融与 **亚像素单丝 FWHM、双峰谷深比、2D 径向功率谱、无真值 SQUIRREL-RSE、辐射度线性度 $R^2$** 评测。
* **Phase 2.5（物理引导贝叶斯不确定度量化 `PG-Bayes-sLSSIM`，已实现）**：融合 *BayesDL-SIM*（*Nat. Commun.* 2025）与 SIM 光学机理，构建零参数光学物理场引导的不确定度头（`[Φ_shot, V_mod, R_fwd]` + 9 帧 SIM 前向方差传播高斯 NLL）与 `AleaU` 自适应空间 Hessian 预条件 SGLD 后验采样（$K=5$ 快照打包于单文件 `.pth`），同步输出预测均值、偶然/认知不确定度（`AleaU` / `EpisU`）、$\pm 3\sigma$ 置信区间、可信度图 $\text{Cred.}(\delta)$ 及 *Hessian-SIM* 无真值微丝方差 $V_\perp / V_\parallel$。

---

## 三、 仓库结构

```text
ImageRevival/
├── Task1/                     # 传统滤波去噪与 Bicubic 锐化基线
├── Task2/                     # 通用深度学习复原 (CNN/: SRCNN, DnCNN, RCAN; GAN/: SRGAN)
├── Task3/                     # 光学显微 SIM 重建 (当前重点)
│   ├── sim_physics.py         # 共享物理正演 (OTF/条纹/噪声)、Wiener-SIM 基线与 TIFF 读取
│   ├── DFCAN_SIM/             # 2x DFCAN-SIM 训练/推理与 BioSR 数据准备脚本
│   └── DL_sLSSIM/             # Optics Express 2026 复现 (10通道 scale=1 RCAN 训练/推理)
├── Task4/                     # 物理约束 SIM 超分辨率 (已完成框架与 P0 修复，待 60 轮正式训练)
│   ├── DIAGNOSIS_DARKENING_AND_ARTIFACTS.md # 画面发暗与伪影实测核验与 Bug 修复报告
│   ├── prepare_task4_dataset.py # NTFS 硬链接同步与低信噪比/米氏散射/Zernike像差压力集生成
│   ├── physics_priors.py      # 耦合光学先验损失、Zernike波前像差算子与帧间能量均衡
│   ├── optical_metrics.py     # 六维光学指标 (FWHM/谷深比/径向FFT/RSE/R²) 与复合拼图
│   └── PI_sLSSIM/             # pi_slssim_model.py 与训练(1)/测试(2)/消融压力评测(3)脚本
├── datasets/Task{1,2,3,4}/    # 按任务分区的数据集 (Task4 含 train/val/val_stress，已 .gitignore)
├── model/Task{2,3,4}/         # 按任务-模型保存的时间戳权重 (.pth)
├── output/Task{1,2,3,4}/      # 训练曲线与对比图输出 (已 .gitignore)
├── db/                        # SQLite 实验记录 (experiments.db / sim_experiments.db)
├── AGENTS.md                  # 工程与文件管理规范
├── Venv_Check.py              # CUDA 与环境自检脚本
└── requirements.txt           # 依赖清单
```

---

## 四、 快速运行

```powershell
# 环境自检
.venv\Scripts\python.exe Venv_Check.py

# Task3: DFCAN-SIM (2x)
.venv\Scripts\python.exe Task3\DFCAN_SIM\2_DFCAN_SIM_Training.py
.venv\Scripts\python.exe Task3\DFCAN_SIM\3_DFCAN_SIM_Testing.py

# Task3: DL-sLSSIM (RCAN, scale=1)
.venv\Scripts\python.exe Task3\DL_sLSSIM\1_DL_sLSSIM_Training.py --epochs 60
.venv\Scripts\python.exe Task3\DL_sLSSIM\2_DL_sLSSIM_Testing.py

# Task4: Physics-Informed & PG-Bayesian DL-sLSSIM
.venv\Scripts\python.exe Task4\prepare_task4_dataset.py
.venv\Scripts\python.exe Task4\PI_sLSSIM\1_PI_sLSSIM_Training.py --epochs 60 --variant-tag pi_full
.venv\Scripts\python.exe Task4\PI_sLSSIM\2_PI_sLSSIM_Testing.py --split zernike_aberration
.venv\Scripts\python.exe Task4\PI_sLSSIM\3_Ablation_And_Stress_Eval.py
.venv\Scripts\python.exe Task4\PI_sLSSIM\4_PG_Bayes_Training.py --variant-tag pg_bayes_full
.venv\Scripts\python.exe Task4\PI_sLSSIM\5_PG_Bayes_Stress_Eval.py

# 查看 SIM 实验数据库记录 (涵盖 Task3 & Task4)
.venv\Scripts\python.exe db\sim_experiment_db.py
```
