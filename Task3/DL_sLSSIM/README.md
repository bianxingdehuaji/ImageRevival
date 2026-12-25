# Task3 · DL-sLSSIM 高层结构参照基线

> **定位纠正**：这里不是 Du 等 *Optics Express* 2026 的忠实复现。论文没有公开 RCAN 深度、通道数、训练配方，也没有提供本项目使用的 BioSR/工业数据。本目录是在 BioSR 上实现的“9 帧 + 1 个 PSF 先验 → RCAN → L1”高层结构参照；结果和负结论只能限定到本实现。审查依据见 [2026-12-24 复现审查](../../log/2026-12-24_Task3_DL-sLSSIM_reproduction_audit.md)。

## 已补齐的对照

2026-12-24 在同一 Task3 数据、同一 RCAN、同一训练预算下增加：

| 模式 | `--input-mode` | 实际输入 |
|---|---|---|
| 全九帧 | `full9` | 3 方向 × 3 相位原始帧 |
| DC3 | `dc3` | 每个方向三帧均值复制三次；删除组内相位差 |
| DL-Confocal 对照 | `confocal_avg` | 九帧总平均复制九次；删除条纹信息；用于对照论文 Fig. 8 的 DL-Confocal 消融 |

PSF 第 10 通道现在显式记录来源：

- `--psf-source gaussian`：代码合成的 `sigma=2` 高斯先验，**不是系统实测 PSF**；
- `--psf-source zeros`：全零第 10 通道，用于 PSF 消融；
- `--psf-source file --psf-file datasets/Task3/...`：从受控数据目录读一张 PSF 先验图。它按网络输入形状缩放，只是先验模式，**不是经过标定的空间位置对齐 PSF**。

新训练检查点保存 `input_mode`、`psf_source`、`psf_file`、完整 `training_args`、train/val 样本清单及内容指纹、`best_epoch`。数据库的 `loss_config` 同步保存配置和数据指纹。训练输出移到 `output/Task3/DL_sLSSIM/1_DL_sLSSIM_Training/<variant>/`，避免不同对照互相覆盖图。

`2_DL_sLSSIM_Testing.py` 不带路径时只在 `full9/gaussian` 权重中按 mtime 取最新，不再误选到 `dc3`、`confocal_avg` 或 PSF 消融权重；显式 `--ckpt` 始终以该检查点的元数据为准。旧检查点缺少新字段时按 `full9/gaussian` 兼容。

## 2026-12-24 同协议实测

同一数据、seed=42、60 轮、Adam `1e-4` 余弦退火、batch 8、128 patch、512 采样/轮和相同 RCAN，只改输入模式：

| Run | 输入 | 检查点 | PSNR / SSIM |
|---|---|---|---:|
| 151 | Full9 | [slssim_rcan_task3_full9_ref_60ep_20261224_232216.pth](../../model/Task3/DL_sLSSIM/slssim_rcan_task3_full9_ref_60ep_20261224_232216.pth) | **30.6771 dB / 0.8447** |
| 150 | DL-Confocal `confocal_avg` | [slssim_rcan_task3_dlconfocal_60ep_20261224_230141.pth](../../model/Task3/DL_sLSSIM/slssim_rcan_task3_dlconfocal_60ep_20261224_230141.pth) | **30.1580 dB / 0.7907** |

配对差（Full9 − DL-Confocal）：PSNR `+0.5191 dB`，SSIM `+0.0540`；16 视野中 Full9 的 PSNR 更好 12/16、SSIM 更好 14/16。这是单 seed、16 视野结果，不是多 seed 推断，也不构成论文分辨率结论。当前不带 `--ckpt` 自动选到的是新的 Full9 Run 151；历史 Run 3（30.51 dB）和更早的 40 轮检查点仍需显式指定。

2026-12-24 再验证将 **Run 151 固定为后续 Task3 baseline**；原始 Run 3 → Run 151 的配对差仅 `+0.1636 dB / +0.0023 SSIM`，属于同结构不同运行的差异，不是忠实复现收益。复算脚本和口径见 [4_DL_sLSSIM_Compare.py](4_DL_sLSSIM_Compare.py) 与 [baseline 再验证报告](../../log/2026-12-24_Task3_DL-sLSSIM_baseline_check.md)。

## 仍不能补齐的部分

以下不是通过新增代码能补出来的，必须如实保留限制：

- 作者 RCAN 的通道数、组数、RCAB 数、tail 结构和初始化：论文只写 “RCAN”，官方补充材料也没有；
- 作者的优化器、学习率、epoch、batch、patch、增强、归一化和模型选择规则；
- 原论文的工业散射共聚焦数据（176 对，156/20）和实测系统 PSF；当前是 BioSR 荧光 SIM；
- 原论文 840→480 nm / 1.8× 分辨率结论、HiFi-SIM 对照和真实工业域的 DL-Confocal 对照；当前 Task3 只做像素 PSNR/SSIM/NRMSE。

因此可以声称“在 Task3 中搭好了同协议 Full9、DC3、DL-Confocal 和 PSF 对照，用于定位本基线到底用了什么信息”，**不能声称把论文数值或论文原方法复现出来了**。

## 文件

- [slssim_model.py](slssim_model.py)：RCAN 网络和按检查点元数据筛选。
- [slssim_physics.py](slssim_physics.py)：输入模式、PSF 先验与输入构造函数。
- [slssim_infer.py](slssim_infer.py)：训练验证、独立测试和消融共用的分块推理。
- [1_DL_sLSSIM_Training.py](1_DL_sLSSIM_Training.py)：Full9 / DC3 / DL-Confocal / PSF 对照训练。
- [2_DL_sLSSIM_Testing.py](2_DL_sLSSIM_Testing.py)：按检查点配置独立推理。
- [3_DL_sLSSIM_Ablation.py](3_DL_sLSSIM_Ablation.py)：冻结检查点的输入/PSF 推理消融，只打印，不写数据库或图像。
- [4_DL_sLSSIM_Compare.py](4_DL_sLSSIM_Compare.py)：两个检查点的逐视野配对验证；同一 GT/raw 重算 PSNR/SSIM/NRMSE、配对差与视野 bootstrap 区间，只打印，不写数据库或图像。

## 命令

从项目根目录运行：

```powershell
# 复现 2026-12-24 的配对参照（当前代码默认 full9 也指向 Run 151；推荐显式指定）
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\2_DL_sLSSIM_Testing.py --ckpt model\Task3\DL_sLSSIM\slssim_rcan_task3_full9_ref_60ep_20261224_232216.pth

# 复现历史 Run 3 的 30.51 dB（不是“最新”，必须显式指定）
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\2_DL_sLSSIM_Testing.py --ckpt model\Task3\DL_sLSSIM\slssim_rcan_20261210_144905.pth

# 检查当前默认主权重（full9/gaussian）的输入消融
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\3_DL_sLSSIM_Ablation.py

# 比较原始 Run 3 与重训 Run 151（两者同为 60 轮 Full9）
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\4_DL_sLSSIM_Compare.py --baseline-ckpt model\Task3\DL_sLSSIM\slssim_rcan_20261210_144905.pth --candidate-ckpt model\Task3\DL_sLSSIM\slssim_rcan_task3_full9_ref_60ep_20261224_232216.pth

# 同协议重新训练消融（会新建检查点、数据库行和 output 子目录）
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\1_DL_sLSSIM_Training.py --input-mode confocal_avg --epochs 60
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\1_DL_sLSSIM_Training.py --input-mode dc3 --epochs 60
.\.venv\Scripts\python.exe Task3\DL_sLSSIM\1_DL_sLSSIM_Training.py --psf-source zeros --epochs 60
```

训练默认 40 轮是历史代码默认值；历史 README 表是 60 轮 Run 3，新配对是 60 轮 Run 150/151。不要混用训练预算。

`3_DL_sLSSIM_Ablation.py` 是**冻结已训练 Full9 检查点的推理消融**，不是重新训练后的 DL-Confocal。现在的同协议 DL-Confocal 结果是 Run 150（由上述 `--input-mode confocal_avg` 入口训练）；历史对照的 `psf_zero` 等仍只做冻结推理。
