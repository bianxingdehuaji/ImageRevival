# ImageRevival — 图像复原与结构光显微（SIM）重建学习工程

本项目为个人深度学习图像复原与计算光学成像学习仓库，路线为：**传统图像处理基线（Task1）→ 通用深度学习复原（Task2）→ 结构光显微超分辨率重建（Task3）**。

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
| `DL-sLSSIM-RCAN` | 1× 同尺寸重建 | **9 帧条纹 + 1 通道共聚焦 PSF** → `RCAN` + `L1 Loss` | 60 | `21.28 dB` | **`30.51 dB` / `0.8423`** |

> 说明：`DL-sLSSIM-RCAN` 对应论文 *Optics Express* (2026) 的算法结构复现，验证大图（`1004×1004`）采用 `256×256`（`overlap=32`）滑窗推理以适配 8 GB 显存。

---

## 二、 当前局限与下一步计划

* **当前局限**：`Task3` 目前使用公开荧光数据集（BioSR）完成算法闭环，尚未引入工业反射-散射畸变数据；尚未补齐单图对照消融与截线分辨率测算。
* **下一步计划**：
  1. 在 `Task3/DL_sLSSIM/` 中补充 **`DL-Confocal` 消融实验**（输入 9 帧均值 + PSF，对比 9 帧结构光输入）及 **截线强度剖面（FWHM）** 定量对比。
  2. 对接实验室 MATLAB 传统 SIM 流程与实测/仿真数据，进行同源对比与迁移测试。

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
├── datasets/Task{1,2,3}/      # 按任务分区的数据集 (图片已 .gitignore)
├── model/Task{2,3}/           # 按任务-模型保存的时间戳权重 (.pth)
├── output/Task{1,2,3}/        # 训练曲线与对比图输出 (已 .gitignore)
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

# 查看 SIM 实验数据库记录
.venv\Scripts\python.exe db\sim_experiment_db.py
```
