# ImageRevival

本地论文工作区位于 `Manuscript/`，从其中的 `README.md` 开始。论文材料默认不随仓库分发。

**Image restoration and structured illumination microscopy (SIM) reconstruction in PyTorch.**

[快速开始](#快速开始) · [复查实验](#复查实验) · [数据与模型](#数据与模型) · [项目结构](#项目结构) · [MIT License](LICENSE)

ImageRevival 从自然图像去噪、超分辨率扩展到荧光结构光显微重建。当前研究关注一个可检验的问题：固定训练好的模型，仅改变照明载频的估计方式，重建方法的相对表现会怎样变化？

仓库提供实验代码、数据准备脚本和两个 SQLite 实验库。克隆后可以直接核对已记录的逐视野指标。原始显微数据、训练权重、第三方源码和逐场推理缓存需另备。

## 快速开始

以下示例在 Windows PowerShell 中运行。参考环境为 Python 3.13.5、PyTorch 2.14.1+cu126 和 RTX 4060 Laptop GPU（8 GB）。完整版本见 [requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/bianxingdehuaji/ImageRevival.git
Set-Location ImageRevival
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -X utf8 Venv_Check.py
```

环境检查用随机图块计算 PSNR、SSIM 并执行一次卷积，无需下载数据。锁定版本对应本地 CUDA 环境。若目标平台缺少对应 wheel，请按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择兼容组合，并同步调整本地依赖文件的两项版本。完整推理使用 CUDA 和 BF16。

## 复查实验

### 从 SQLite 核对 BioSR 结果

[SIM 实验库](db/sim_experiments.db) 当前快照包含 215 条运行记录，最大 Run ID 为 218。审计只读打开数据库，区分训练、纯评估与已登记的历史记录。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 db/sim_experiment_db.py --audit
```

下面的示例只依赖 Python 标准库。它按训练种子分别汇总 BioSR 四类结构的 34 个验证视野。每个 Run 应返回 34 个 PSNR 值。这里读的是入库结果，和后续统一分块推理的重放值可能有细微差别。

```powershell
@'
import sqlite3
db = sqlite3.connect("file:db/sim_experiments.db?mode=ro", uri=True)
for row in db.execute("""
    SELECT run_id, COUNT(model_psnr), ROUND(AVG(model_psnr), 3)
    FROM sim_metrics
    WHERE eval_split = 'biosr4_val'
      AND run_id IN (136,152,153,138,141,142,173,195,197)
    GROUP BY run_id ORDER BY run_id
"""):
    print(*row)
db.close()
'@ | .\.venv\Scripts\python.exe -B -
```

| 输入方案 | Run ID（种子 42 / 123 / 2026） | 验证 PSNR（dB，按种子列出） |
|---|---|---|
| Full9 · 九帧与均值 | 136 / 152 / 153 | 28.690 / 28.717 / 28.739 |
| Two · SIM 解调后接 RCAN | 138 / 141 / 142 | 30.919 / 31.178 / 30.986 |
| Aniso · 方向差分 Wiener 前端 | 173 / 195 / 197 | 31.780 / 31.726 / 31.743 |

### 研究问题与适用范围

- **载频估计。** 在 44 个 BioTISR 微管视野上，Aniso 相对 Two 的频带相关差从各自估计载频时的 +0.0880 变为共用 HiFi 派生载频时的 −0.0462。频带为 0.15–0.30 cycles/HR pixel。两种模型各自冻结，共用载频仍允许分别估计初相位。见[载频交换](Task4/PI_sLSSIM/audit_c36_carrier.py)和[共享载频评估](Task4/PI_sLSSIM/audit_c36_hifi.py)。
- **噪声与细节。** 在 16 个合成 45 光子压力视野上，固定处理管线后，三档 Wiener 输入比重复 0.50 单档高 0.984 dB。更高频带的相关性没有同步提升。见[单档对照](Task4/PI_sLSSIM/run_c39_single.py)和[新噪声复测](Task4/PI_sLSSIM/audit_c43_noise.py)。
- **证据范围。** BioSR 与 BioTISR 微管数据已多次用于开发和检查。合成压力测试不能替代实拍弱光验证，频带相关也不能单独证明光学分辨率提升。Full9 借鉴 [Du 等的输入形式](https://doi.org/10.1364/OE.600149)，本项目使用荧光 SIM 数据。

[统一评估脚本](Task4/PI_sLSSIM/audit_c44_bridge.py)还包含完整多档输入（199/200/211）与去除额外移频通道的输入（167/192/196）。五组模型沿用相同 RCAN 主干设计，分别训练。运行这些脚本前需备齐权重、数据和上游载频缓存。SQLite 包含模型路径和部分指标，无法单独重建全部干预结果。

## 数据与模型

| 资源 | 准备方式 |
|---|---|
| BioSR | 阅读 [Task3 数据说明](datasets/Task3/README.md) 和 [Task4 划分](datasets/Task4/README.md)。[四结构脚本](Task4/prepare_c27_biosr4.py)使用已有原始数据构建 582 对训练样本、34 个验证视野。NTFS 硬链接要求源和目标位于同一卷。 |
| BioTISR | [原始数据集](https://doi.org/10.5281/zenodo.13843670) · [微管准备](Task4/prepare_biotisr.py) · [CCPs 和溶酶体准备](Task4/prepare_c38_external.py)。外部数据只用于评估。 |
| B-SIM | [HeLa 线粒体存档](https://doi.org/10.5281/zenodo.10037823) · [获取与校验](Task4/prepare_bsim.py) · [九帧核对](Task4/PI_sLSSIM/bsim_c53_data.py)。仅用于仪器迁移诊断，同源重建仅作代理参考。 |
| 模型与输出 | 权重按 [model 说明](model/README.md) 放置。对比图和本地统计写入 `output/`。请保留数据库中相对路径及对应权重版本。 |
| 外部方法 | [Task5](Task5/README.md) 列出固定提交、可选 MATLAB 依赖和适配限制。第三方方法结果依赖具体移植版本。 |

## 项目结构

| 目录 | 内容 |
|---|---|
| [Task1](Task1/) | 经典图像滤波与插值 |
| [Task2](Task2/) | 自然图像恢复网络，记录于 [experiments.db](db/experiments.db) |
| [Task3](Task3/) | [SIM 光学仿真与 TIFF 读取](Task3/sim_physics.py)、DFCAN 和 RCAN 基线 |
| [Task4](Task4/PI_sLSSIM/) | 物理前端、噪声压力测试、相位对照和重建归因 |
| [Task5](Task5/) | HiFi-SIM、DART-SIM、PCA-SIM 本地适配器 |
| [db](db/) | SQLite 读写、运行记录、勘误与审计工具 |

## 贡献与许可

欢迎通过 Issue 或 Pull Request 提交复现问题和改进。请附环境、运行命令、数据划分、随机种子及相关 Run ID。涉及实验库时请保留历史行，以追加记录说明勘误，提交前运行只读审计。请勿提交原始数据、权重、临时缓存或第三方检出目录。

项目代码采用 [MIT License](LICENSE)。数据、论文、外部软件及权重按各自来源的许可使用。
