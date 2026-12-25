# Task4 · 物理引导 SIM 超分辨率、相位因果审计与跨域失效边界

本模块围绕荧光结构光照明显微镜（SIM）开展系统研究：从早期**后端物理正则与贝叶斯不确定度量化**出发，深入至**端到端网络的相位调制利用盲区因果诊断、无参显式盲移频与方向均衡前端（`FullStem` / `EqFullStem`）、全四结构两阶段强基线对抗，以及跨显微镜（BioTISR）失效机理拆解**。

所有实验只读取 `datasets/Task4/`（详见 [数据说明](../datasets/Task4/README.md)），运行超参数与逐视野指标全部可追溯记录于 `db/sim_experiments.db`。

---

## 一、 模块代码索引

### 1. 数据集构建与物理场扫描（`Task4/` 根目录）
| 脚本 | 功能说明 |
|---|---|
| `prepare_task4_dataset.py` | BioSR 双结构（CCPs + Microtubules，279 训练 / 16 验证）硬链接同步及四档物理退化压力集（`snr_low`、`snr_very_low`、`mie_scattering`、`zernike_aberration`）构建 |
| `prepare_c27_biosr4.py` | BioSR 全四结构线性 SIM 数据集（CCPs / ER / F-actin / Microtubules，**582 训练 / 34 验证**，严格按细胞零泄漏切分）构建与方向亮度跳变/相干度扫描 |
| `prepare_biotisr.py` | 独立外部跨显微镜数据集 **BioTISR**（54 去重视野：10 开发 + 44 留出）按需拉取与校验 |
| `prepare_biosr_all.py` | 本地完整 BioSR 归档辅助检查工具 |

### 2. 光学先验、系统标定与六维物理评测（`Task4/` 根目录）
| 脚本 | 功能说明 |
|---|---|
| `physics_priors.py` | 可微光学先验损失、Zernike 波前像差算子、自适应方向 Hessian 与帧间能量均衡 |
| `optical_metrics.py` | 亚像素单丝 FWHM、双峰谷深比、2D 汉宁加窗径向功率谱、SQUIRREL（RSE / RSP）与复合对比拼图 |
| `calibrate_biosr.py` | BioSR GT → 9 帧 Raw 正演有效标定与空间两折留出检验 |
| `phase_audit.py` / `pupil_fit.py` | 多曝光档位噪声-相位 $R^2$ 诊断、Zernike 光瞳与离焦路径拟合 |

### 3. 核心网络、显式物理前端与受控训练（`Task4/PI_sLSSIM/`）
| 脚本 | 功能说明 |
|---|---|
| `pi_slssim_model.py` | 同构 10 通道 `PIDLsLSSIM_RCAN` 主干（`2.50M` 参数，64ch / 5 RG / 6 RCAB） |
| `c25_demod_stem.py` | 无参严格盲移频解调 + OTF 重叠相干门控前端（`FullStem`）及方向能量均衡升级前端（`EqFullStem`） |
| `run_c27_biosr4.py` | **BioSR 全四结构主力统一训练/评测器**：支持 `full9`、`dfcan_1x`、`sim_demod_rcan`（含 `z_mod / wiener_w / cutoff_hr` 超参灵敏度扫描）、`fullstem`、`eq_fullstem` |
| `run_c26_two_stage.py` / `run_c26_dfcan_1x.py` | BioSR 双结构两阶段经典重建（`WF_Wiener→RCAN` / `SIM_Demod→RCAN`）与同预算 1× `DFCAN` 基线 |
| `run_c23.py` / `phase_controls.py` | 消除组内相位差（`DC3` vs `Full9`）配对训练与相位扰动控制 |
| `train_eval_c25.py` / `run_c25_2.py` | 双结构盲解调前端原型、三种子复现与同管线重训组件消融（`No-HF / No-Env / No-Gate`） |
| `1_PI_sLSSIM_Training.py` – `5_PG_Bayes_Stress_Eval.py` | 早期后端物理先验正则消融与物理引导贝叶斯不确定度量化（`PG-Bayes-sLSSIM`）训练评测 |

### 4. 因果审计、跨域诊断与结果可视化（`Task4/PI_sLSSIM/`）
| 脚本 | 功能说明 |
|---|---|
| `audit_c24_4_causal_pairs.py` | **零宽场泄漏因果基准**：构造通带外光栅对（Family A，$f_0 \in [0.235, 0.280] > 0.210$）与矩匹配亚衍射双丝（Family B1） |
| `audit_c24_1_raw_physics.py` – `audit_c24_5_network_trace.py` | Raw 条纹物理统计、方向亮度阶跃、经典解调上限（`classical_sim_suite`）与网络内部特征追踪 |
| `audit_c28_mechanism.py` | 34 视野 14 单物理变量与 91 双变量组合的符号预测与留一结构外推（LOSO）检验 |
| `audit_c28_ext_2x2.py` / `audit_c28_biotisr_dirspread.py` | 外部 BioTISR 8 格 2×2（`eq × gate`）冻结因子诊断与 54 视野方向亮度失衡（`dir_spread`）直接测量 |
| `audit_c28_p1_causal_stress.py` / `audit_weekly_report_suppl.py` | 三种子 C24-4 因果复测、四档 `val_stress` 评测、微管/低 SNR 根因拆解及光学物理指标（SQUIRREL RSE/RSP、FWHM、超分辨频带 FRC）汇总 |
| `plot_c28_figures.py` / `plot_c26_visual.py` | 生成四结构视觉 + 残差 + `0.22–0.34` 径向功率谱对比图 |

---

## 二、 关键复现命令

在仓库根目录使用 `.venv\Scripts\python.exe` 执行：

```powershell
# 1. 构建 BioSR 全四结构数据集（582 训练 / 34 验证）与物理扫描
.\.venv\Scripts\python.exe Task4/prepare_c27_biosr4.py

# 2. 同协议训练与评估（以 seed=42 为例，--clean-cache 自动清理临时特征缓存）
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm full9 --seed 42
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm dfcan_1x --seed 42
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm sim_demod_rcan --seed 42 --clean-cache
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm fullstem --seed 42 --clean-cache
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/run_c27_biosr4.py --arm eq_fullstem --seed 42 --clean-cache

# 3. 运行零宽场泄漏因果光栅、光学物理指标、跨显微镜 2x2 诊断与配图生成
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_c28_mechanism.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_c28_biotisr_dirspread.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_weekly_report_suppl.py
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/plot_c28_figures.py
```
