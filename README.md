# ImageRevival

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-CUDA%20bfloat16-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**ImageRevival** 是一个面向图像复原与**计算光学结构光照明显微镜（SIM）超分辨率重建**的研究代码库。项目按四个递进模块组织，从传统空域滤波与自然图像超分辨率出发，逐步深入到荧光 SIM 的**物理先验建模、端到端相位调制因果诊断、无参显式盲移频解调前端，以及跨显微镜泛化失效边界分析**。

---

## 一、 核心研究进展与实证结论（Task4 · 荧光 SIM）

在保持同构 10 通道 `RCAN` 主干（`2.50M` 参数，64ch / 5 RG / 6 RCAB）与统一 60 轮 L1 训练协议不变的前提下，结合 **BioSR 全四结构基准**（CCPs / ER / F-actin / Microtubules，**582 训练 / 34 验证**，严格按细胞零泄漏切分）与独立跨显微镜基准 **BioTISR**（54 去重视野，**44 留出 / 10 开发**），完成了以下闭环验证（全部逐样本记录可查 `db/sim_experiments.db`）：

1. **端到端 `1×` 架构的相位调制利用盲区**：
   - 将每个方向相隔 $120^\circ$ 的 3 帧条纹求平均以抵消正弦调制（`DC3`）后同条件重训，与完整 9 帧基线（`Full9`）的 PSNR 仅相差 **`0.02 dB`**（`30.824` vs `30.844 dB`）；
   - 在 **24 对零宽场泄漏通带外因果光栅**（$f_0 \in [0.235, 0.280] > f_{\text{OTF}} = 0.210$）上，`Full9` 与同协议 `DFCAN-1x` 判别率均为 **`11/24`（45.8%，等同随机猜测）**，且 `Full9` 在超分辨频带（`0.22–0.34` cyc/px）的 FRC 相关性仅为 **`0.0206`**。
2. **无参盲移频与方向能量均衡前端（`EqFullStem`）**：
   - 不增加任何可学习参数、无需真值或结构标签，通过每方向暗场去基座、保持调制深度 $|AC|/DC$ 不变的方向能量均衡、盲载频/初相估计与解析移频 + OTF 重叠相干门控，将 BioSR-4（34 视野、3 随机种子）从 `Full9` 的 `28.690 dB / 0.7321` 提升至 **`31.526 ± 0.036 dB / 0.8614 ± 0.0032`**（**`+2.84 dB / +0.129 SSIM`**），全部 4 种生物结构均显著提升；
   - 24 对零宽场泄漏因果光栅判别率在 3 个随机种子上全部达到 **`24/24`（100%）**，超分辨频带 FRC 提升至 **`0.2346`**（CCPs 达 **`0.5992`**，FWHM 从 `6.184 px` 收窄至 **`3.744 px`**，贴近 GT `3.237 px`）。
3. **显式前端 vs 经典两阶段的结构分化边界**：
   - 相对同容量两阶段强基线 `SIM_Demod → RCAN`（3-seed：`31.028 ± 0.134 dB / 0.7705 ± 0.0181`），`EqFullStem` 在 3/3 种子上领先总 PSNR 且全体 SSIM 显著高出 **`+0.091`**，在 **CCPs（`+1.27 dB`，8/8）** 与密集网状 **ER（`+2.56 ~ +2.96 dB`，9/10，经 5 组经典基线超参扫描验证稳健）** 上优势明显；而在稀疏长丝 **Microtubules（`-2.00 dB`）** 与极低信噪比压力集上，带维纳切趾的经典两阶段方案占优。
   - 14 个单物理变量与 91 组双变量组合均未通过留一结构外推（LOSO），表明该分化由生物形态与信噪比分布共同决定。
4. **跨显微镜（BioTISR 44 留出）失效机理拆解**：
   - 2×2 冻结推理探针表明，方向均衡与相干门控两类 BioSR 域内校准先验在跨显微镜域上共同造成退化（单独关闭均衡提升 **`+5.21 dB`**，单独关闭门控提升 **`+4.89 dB`**，同时关闭提升 **`+8.44 dB`** 至 `27.75 dB / 0.6256`）；实测 BioTISR 同样存在显著方向亮度跳变（`dir_spread = 0.278` vs BioSR 微管 `0.271`），证实退化源于跨域 SNR、载频失配与强度重标定。

---

## 二、 核心基准结果速览

### 1. BioSR 全四结构（34 验证视野，PSNR dB / SSIM）

| 模型 | 种子配置 | **总平均 (34)** | CCPs (8) | ER (10) | F-actin (8) | Microtubules (8) | 因果光栅 (24对) | SR-FRC (`0.22–0.34`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DL-sLSSIM (Full9)` | s42 | `28.690 / 0.7321` | `30.986 / 0.8169` | `26.553 / 0.5956` | `29.005 / 0.7524` | `28.751 / 0.7976` | `11 / 24` | `0.0206` |
| `DFCAN-1x` | s42 | `26.832 / 0.6904` | `28.156 / 0.7628` | `25.058 / 0.5558` | `27.170 / 0.7062` | `27.389 / 0.7702` | `11 / 24` | — |
| `FullStem` | s42 | `29.976 / 0.8068` | `33.666 / 0.8662` | `28.921 / 0.8348` | `28.987 / 0.7567` | `28.596 / 0.7628` | `24 / 24` | — |
| `SIM_Demod → RCAN` | **3-seed** | `31.028 ± 0.134` / `0.7705` | `34.520` / `0.8309` | `26.953` / `0.6240` | **`31.710`** / **`0.8123`** | **`31.947`** / **`0.8515`** | — | **`0.2727`** |
| **`EqFullStem`** | **3-seed** | **`31.526 ± 0.036`** / **`0.8614`** | **`35.794`** / **`0.9705`** | **`29.516`** / **`0.8578`** | `31.348` / `0.8103` | `29.949` / `0.8079` | **`24 / 24`** | `0.2346` |

### 2. 前序模块基线汇总（Task1 – Task3）

| 模块 | 代表方法 | 任务设定 | 核心验证指标 | 详情入口 |
|---|---|---|---|---|
| **Task1** | 高斯 / 中值 / 双边滤波、Bicubic + 拉普拉斯锐化 | 传统空域去噪（$\sigma=25$）与 2× 锐化 | 经典图像处理视觉与 PSNR 基线 | [Task1/README.md](Task1/README.md) |
| **Task2** | `SimpleSRCNN` / `DnCNN` / `RCAN` / `SRGAN` | 自然图像 2×–4× 超分与去噪 | `SRCNN` `32.97 dB / 0.9781`；`DnCNN` `30.49 dB` | [Task2/README.md](Task2/README.md) |
| **Task3** | `Wiener-SIM` / `DFCAN-SIM` (2×) / `DL-sLSSIM` (1×) | BioSR 双结构 SIM 超分辨率 | `DFCAN-SIM` `29.77 dB`；`DL-sLSSIM` `30.68 dB / 0.8447` | [Task3/DL_sLSSIM/README.md](Task3/DL_sLSSIM/README.md) |
| **Task4** | `PI-sLSSIM` / `PG-Bayes-sLSSIM` / `FullStem` / `EqFullStem` | 物理引导、贝叶斯不确定度与相位因果诊断 | BioSR-4 **`31.53 dB / 0.8614`**；BioTISR 2×2 诊断 | [Task4/README.md](Task4/README.md) |

---

## 三、 仓库目录架构

```text
ImageRevival/
├── README.md                 # 项目总览、核心结论与快速复现指南
├── LICENSE                   # MIT 开源许可证
├── requirements.txt          # Python 依赖包版本清单
├── Venv_Check.py             # Python / PyTorch / CUDA 环境自检脚本
├── Task1/                    # 模块 1：传统图像滤波去噪与插值锐化 (含 README.md)
├── Task2/                    # 模块 2：自然图像 CNN/GAN 复原基线 (含 README.md)
├── Task3/                    # 模块 3：荧光 SIM 重建基线
│   ├── sim_physics.py        #   共享 SIM 物理正演、圆形 OTF、傅里叶上采样与 TIFF I/O
│   ├── DFCAN_SIM/            #   2x Wiener-SIM 与 DFCAN-SIM 训练/测试与数据脚本
│   └── DL_sLSSIM/            #   1x 10 通道 RCAN 参照基线与输入/PSF 消融 (含 README.md)
├── Task4/                    # 模块 4：物理引导 SIM、相位因果审计与失效边界 (含 README.md)
│   ├── prepare_task4_dataset.py / prepare_c27_biosr4.py / prepare_biotisr.py
│   ├── physics_priors.py / optical_metrics.py
│   ├── calibrate_biosr.py / phase_audit.py / pupil_fit.py
│   └── PI_sLSSIM/            #   盲解调前端 (c25_demod_stem.py)、统一训练器与因果/跨域审计脚本
├── db/                       # SQLite3 实验数据库与 Python 记录接口
│   ├── experiment_db.py / experiments.db         # Task2 实验记录
│   └── sim_experiment_db.py / sim_experiments.db # Task3 & Task4 实验记录 (Run 1–151)
├── datasets/                 # 按模块严格隔离的数据集目录骨架 (实际图像由 .gitignore 排除)
│   ├── Task1/  Task2/
│   ├── Task3/README.md
│   └── Task4/README.md       #   BioSR、四档物理压力集与外部 BioTISR 数据来源说明
├── model/                    # 模型检查点存放目录骨架 (详见 model/README.md，.pth 已忽略)
└── output/                   # 评估对比图与频谱图输出目录 (详见 output/README.md，已忽略)
```

---

## 四、 环境配置与快速复现

### 1. 环境准备（Windows PowerShell / Linux）

推荐使用独立虚拟环境（项目在 `NVIDIA GeForce RTX 4060 Laptop GPU 8GB` + `CUDA 12.6` + `bfloat16` 下完成验证）：

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe Venv_Check.py
```

### 2. 数据集准备

- **BioSR 数据集**：按 [datasets/Task3/README.md](datasets/Task3/README.md) 与 [datasets/Task4/README.md](datasets/Task4/README.md) 放置原始数据后运行：
  ```powershell
  # 构建双结构基础集与四档退化压力集
  .\.venv\Scripts\python.exe Task4/prepare_task4_dataset.py

  # 构建 BioSR 全四结构（582 训练 / 34 验证，细胞零泄漏）并执行物理扫描
  .\.venv\Scripts\python.exe Task4/prepare_c27_biosr4.py
  ```
- **外部跨显微镜 BioTISR 数据集**：
  ```powershell
  .\.venv\Scripts\python.exe Task4/prepare_biotisr.py --holdout
  ```

### 3. 核心实验训练与诊断复现

```powershell
# Task3 1x 参照基线推理与输入消融
.\.venv\Scripts\python.exe Task3/DL_sLSSIM/2_DL_sLSSIM_Testing.py
.\.venv\Scripts\python.exe Task3/DL_sLSSIM/3_DL_sLSSIM_Ablation.py

# Task4 BioSR 全四结构受控训练与评测（以方向均衡前端 EqFullStem 与两阶段强基线为例）
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm eq_fullstem --seed 42 --clean-cache
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm sim_demod_rcan --seed 42 --clean-cache

# Task4 零宽场泄漏因果光栅、光学物理指标（RSE/RSP/FWHM/FRC）与跨显微镜 2x2 诊断
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_c28_mechanism.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_c28_biotisr_dirspread.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_weekly_report_suppl.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/plot_c28_figures.py

# 查看 SQLite 实验数据库汇总
.\.venv\Scripts\python.exe db/sim_experiment_db.py
```

更多单模块命令与参数说明请参见 [Task3/DL_sLSSIM/README.md](Task3/DL_sLSSIM/README.md) 与 [Task4/README.md](Task4/README.md)。

---

## 五、 开源许可

本项目代码采用 [MIT License](LICENSE) 开源许可。数据集请遵循其各自原始发布的许可协议。
