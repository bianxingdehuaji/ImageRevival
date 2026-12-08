# ImageRevival — 图像复原与超分辨率算法学习工程

本项目是我个人的**底层视觉（Low-Level Vision）算法学习与代码复现仓库**，按照「**传统图像处理直觉 → PyTorch 深度学习训练闭环 → 经典复原两大范式（CNN 保真 vs GAN 感知生成）→ 现代前沿框架**」的递进路线，从零实现核心算法的实验记录。

---

## 一、 学习进度总览（Roadmap & Progress）

- [x] **阶段一：工具链与传统图像处理基础**
  - [x] 开发环境配置与全链路硬件加速自检（`Venv_Check.py`，CUDA 已打通）
  - [x] 图像退化建模（加性高斯白噪声 $\sigma=25$）与三大传统滤波去噪对比（高斯 / 中值 / 双边滤波）
  - [x] YCbCr 色彩空间分离、2× Bicubic 插值退化与拉普拉斯锐化核高频增强
- [x] **阶段二：深度学习与 PyTorch 工程闭环**
  - [x] 四维张量 `[B, C, H, W]` 维度变换（`permute` / `unsqueeze` / `cat`）与数值归一化
  - [x] 手写极简 5 步训练闭环（前向传播 → Loss → `zero_grad` → `backward` → `step`）
  - [x] 自定义 `Dataset`（动态随机裁剪 Patch + 随机翻转 / 90° 旋转增强）与高效 `DataLoader` 管线
  - [x] 训练脚本与独立推理脚本（`.pth` 权重加载复用）解耦
- [x] **阶段三：图像复原两大经典范式实战（核心代表模型已完成）**
  - [x] **路线 A（确定性高保真 CNN）**：复现 `SimpleSRCNN`（2× 超分）、**17 层残差去噪网络 `DnCNN`** 与 **通道注意力超分网络 `RCAN`**（RIR 残差中残差 + `CALayer`）
  - [x] **路线 B（视觉感知对抗生成 GAN）**：复现 **`SRResNet → SRGAN`**（残差主干 + 两次 `PixelShuffle` 4× 亚像素上采样 + 冻结 `VGG19` 感知损失 + 判别器对抗博弈）
  - [x] **工程化升级**：数据集按任务分区（`datasets/Task1`、`datasets/Task2/{train,val}`、`datasets/Task3/{train,val}`）、有界 `LRU` 缓存防内存溢出、引入 **SQLite3 实验数据库**（`db/experiments.db`）自动追踪每次训练超参数与评测指标
  - [ ] 进阶 CNN 结构补充：`U-Net`（多尺度编解码跳连）
  - [ ] 进阶盲超分补充：`ESRGAN` / `Real-ESRGAN`（移除 BN + RRDB 密集残差块）
- [x] **阶段三扩展（Task3）：光学显微计算成像 —— 扫描结构光超分辨率（SIM）**
  - [x] 建立圆孔衍射极限 OTF 与 3 方向 × 3 相位（9 帧）正弦条纹照明 + 泊松-高斯噪声物理正演模型（`Task3/sim_physics.py`）
  - [x] 实现经典 **Gustafsson 频域相位解调 + 亚像素频移 + 广义维纳滤波（Wiener-SIM）** 2× 突破衍射极限重建基线
  - [x] 实现深度学习 **傅里叶通道注意力网络 `DFCAN-SIM`**（9 帧多通道融合 + 2D FFT 频谱通道注意力 `FCALayer` + 空频联合损失）
  - [x] 复现 **`DL-sLSSIM`（Optics Express 2026）** RCAN 算法 MVP（9 帧结构光 + 1 通道共聚焦 PSF 输入、`scale=1` 同尺寸重建 + `L1 Loss`）
  - [x] 建立独立 SIM 数据集目录（`datasets/Task3/{train,val}/{raw,gt}`，Task3 内多算法共用）与独立 SIM 实验数据库（`db/sim_experiments.db`）
- [ ] **阶段四：现代前沿架构与工业级开源框架（规划中）**
  - [ ] Transformer 局部窗口自注意力复原架构（`SwinIR` / `Restormer`）
  - [ ] 熟悉 `BasicSR` 框架配置与标准基准集（DIV2K + Set5 / Set14 / Urban100）全量评测

---

## 二、 仓库目录结构

```text
ImageRevival/
├── Task1/                              # 阶段一：传统图像处理与客观指标基准
│   ├── 2-3-1.py                        # 高斯噪声 (σ=25) 合成 + 高斯/中值/双边滤波去噪与 PSNR/SSIM 对比
│   └── 2-3-2.py                        # YCbCr 空间 Y 通道 2x Bicubic 下采样放大 + 拉普拉斯锐化核
├── Task2/                              # 阶段二 & 阶段三：PyTorch 闭环与经典深度学习复原模型
│   ├── 3-2-1.py                        # PyTorch 最小 5 步训练与推理闭环原型
│   ├── CNN/                            # 路线 A：高保真确定性 CNN 复原
│   │   ├── 3-2-2(SrCNN_Training).py    # SimpleSRCNN (2x 超分) 训练、验证与自动入库
│   │   ├── 3-2-3(SrCNN_Testing).py     # 加载 model/ 中 SRCNN 权重对验证集图像直接推理
│   │   ├── 3-2-4(DnCNN_Training).py    # 17 层残差 DnCNN (σ=25 去噪) 训练、验证与自动入库
│   │   ├── 3-2-5(DnCNN_Testing).py     # 加载 model/ 中 DnCNN 权重对验证集图像直接去噪
│   │   ├── 4-1-1(RCAN_Training).py     # RCAN (通道注意力 RIR 2x 超分) 训练、验证与自动入库
│   │   └── 4-1-2(RCAN_Testing).py      # 加载 model/ 中 RCAN 权重对验证集图像执行 2x 超分
│   └── GAN/                            # 路线 B：视觉逼真度对抗生成 GAN
│       ├── 4-2-1(SRGAN_Training).py    # 4x SRGAN 两阶段训练 (SRResNet 预热 + VGG19 感知/对抗微调)
│       └── 4-2-2(SRGAN_Testing).py     # 加载 model/ 中 SRGAN 生成器权重执行 4x 超分放大
├── Task3/                              # 光学显微方向：扫描结构光超分辨率 (SIM, 共用 datasets/Task3/)
│   ├── sim_physics.py                  # 共享模块：圆孔衍射 OTF、9 帧条纹物理正演、Wiener 重建与 TIFF 栈加载
│   ├── DFCAN_SIM/                      # 路线 A：Wiener-SIM 基线与傅里叶通道注意力网络 DFCAN-SIM (2x)
│   │   ├── 1_Wiener_SIM_Baseline.py    # 传统频域解调 Wiener-SIM 重建基线（支持 --demo 仿真自检）
│   │   ├── 2_DFCAN_SIM_Training.py     # DFCAN-SIM 训练、三方对比与自动入库
│   │   ├── 3_DFCAN_SIM_Testing.py      # 自动加载 model/ 中最新 SIM 权重对 9 帧条纹栈独立推理
│   │   └── prepare_biosr.py            # BioSR (.mrc) 归类、16-bit 无损 TIFF 转换与 train/val 划分
│   └── DL_sLSSIM/                      # 路线 B：DL-sLSSIM (Optics Express 2026) RCAN 复现 MVP (scale=1)
│       ├── slssim_model.py             # 10 通道 (9 帧 + PSF) scale=1 RCAN 网络与最新权重发现
│       ├── slssim_physics.py           # 高斯共聚焦 PSF 生成、视场尺寸对齐与散射结构光前向仿真
│       ├── 1_DL_sLSSIM_Training.py     # DL-sLSSIM RCAN 训练 (L1 Loss, BF16 AMP) 与验证入库
│       └── 2_DL_sLSSIM_Testing.py      # 自动加载 model/ 最新 slssim_rcan_*.pth 独立推理与对比图输出
├── db/                                 # SQLite3 实验记录与指标追踪模块
│   ├── experiment_db.py                # 自然图像实验表 (runs / metrics) 接口与查询
│   ├── experiments.db                  # Task2 自然图像实验数据库
│   ├── sim_experiment_db.py            # SIM 显微实验表 (sim_runs / sim_metrics) 独立接口
│   └── sim_experiments.db              # Task3 SIM 独立实验数据库
├── datasets/                           # 按 Task 分区管理的标准数据集目录（图片已通过 .gitignore 忽略）
│   ├── Task1/                          # Task1 传统图像处理示例输入图（原根目录 input/ 已迁入）
│   ├── Task2/                          # Task2 自然图像超分/去噪数据集
│   │   ├── train/                      # 训练集（如 DIV2K / T91）
│   │   └── val/                        # 独立验证集（如 Set5 / Set14）
│   └── Task3/                          # Task3 结构光显微数据集（BioSR，Task3 内多算法共用）
│       ├── README.md                   # BioSR 来源与划分声明
│       ├── train/                      # SIM 训练集 (raw/ 放 9 帧原始 TIFF 栈，gt/ 放真值图)
│       └── val/                        # SIM 独立测试集 (raw/ 与 gt/)
├── model/                              # 统一存放各次训练的最佳模型权重 (按时间戳版本化保存，推理自动加载最新版)
│   ├── simple_srcnn_best.pth
│   ├── dncnn_best.pth
│   ├── srgan_generator_best.pth
│   ├── sim_dfcan_best_20261207_201949.pth
│   └── slssim_rcan_20261208_094224.pth
├── output/                             # 运行生成的对比图与 Loss 曲线（已忽略）
├── AGENTS.md                           # Agent 接管文件管理与工程规范
├── Venv_Check.py                       # Python / OpenCV / PyTorch / CUDA 一键环境自检脚本
└── requirements.txt                    # Python 依赖包列表
```

---

## 三、 已实现模型与阶段性实验小结

前期在单图/小样本闭环验证阶段记录的典型主客观结果如下（详见 `db/experiments.db`）：

| 阶段 / 路线 | 模型 / 算法 | 任务设定 | 核心机制 | 阶段性验证指标参考（PSNR / SSIM） | 实验理解与收获 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 阶段一（传统） | 高斯 / 中值 / 双边滤波 | 去噪 ($\sigma=25$) | 空间域邻域平滑 / 保边加权 | 双边滤波在保边与抑制噪点间折中最好 | 线性低通滤波去噪必然伴随高频边缘模糊 |
| 阶段二（CNN） | `SimpleSRCNN` | 2× 超分辨率 | 3 层等尺寸卷积 + `ReLU` 非线性映射 | `31.24 dB` (Bicubic) → **`32.97 dB / 0.9781`** | 多层可学习卷积核配合 `ReLU` 条件激活明显优于固定拉普拉斯锐化核 |
| 阶段三（路线 A） | `DnCNN`（17 层） | 去噪 ($\sigma=25$) | 无池化等尺寸卷积 + BN + **残差噪声预测** $y - R(y)$ | `21.99 dB` (Noisy) → **`29.43 ~ 30.49 dB`**（提升 `+7.4 ~ +8.5 dB`） | 学习零均值噪声残差比直接拟合整幅图像收敛快得多 |
| 阶段三（路线 B） | `SRGAN` | 4× 超分辨率 | 残差块 + `PixelShuffle` + **VGG19 感知损失 + 对抗损失** | `25.57 dB` (Bicubic 4×) → `25.26 dB` (SRGAN 4×) | 验证了“保真度-感知度权衡”：GAN 倾向合成锐利高频纹理，像素级 PSNR 未必最高但能缓解纯 MSE 的平滑模糊感 |
| 阶段三扩展（Task3） | `DFCAN-SIM` | 2× 结构光显微超分（9 帧） | **傅里叶通道注意力 (`FCALayer`)** + `PixelShuffle` + 空频联合 L1 损失 | BioSR 16 组未见细胞：宽场 `21.29 dB` → **`29.77 dB`**（净提升 **`+8.48 dB`**） | 利用 3 方向×3 相位莫尔条纹真实编码超衍射高频，结合 BF16 AMP 混合精度大幅加速并在低信噪比下有效抑制伪影 |

### 工程细节改进记录
1. **内存与 DataLoader 管线优化**：针对多张高清图训练时频繁整图 `cv2.imread` 与全图转 `float32` 引起的系统内存暴涨问题，改为 **有界 `@lru_cache` 缓存 `uint8` 原图 + 先裁剪 `128×128` 小块再转 `float32`**，并启用 `pin_memory=True`、异步 `non_blocking=True`、`cudnn.benchmark=True` 与双进程预取，稳定控制内存并提升 RTX 4060 利用率。
2. **实验数据化管理（SQLite）**：所有训练脚本在验证结束后自动将超参数、最优 Loss、权重路径与每张验证图的 PSNR/SSIM 写入 `db/experiments.db`，支持通过 `JOIN` 与 `GROUP BY` 直接对比不同模型与轮次的提升幅度。

---

## 四、 快速运行指南

### 1. 环境安装与自检
建议使用 Python 3.10+ 独立虚拟环境，安装对应 CUDA 版本的 PyTorch 后导入依赖并自检：

```powershell
pip install -r requirements.txt
python Venv_Check.py
```

### 2. 数据准备
- **阶段一脚本（`Task1/`）**：读取 `datasets/Task1/` 下的示例图像。
- **阶段二/三脚本（`Task2/`）**：
  - 将训练集高清原图（如 DIV2K / T91）放入 `datasets/Task2/train/`；
  - 将独立测试集高清原图（如 Set5 / Set14）放入 `datasets/Task2/val/`。
- **阶段三扩展脚本（`Task3/`）**：
  - 共用 `datasets/Task3/{train,val}/{raw,gt}`（详见 [datasets/Task3/README.md](datasets/Task3/README.md)）。

### 3. 训练、推理与实验查询

```powershell
# 1) 运行阶段一传统滤波与超分基线
python Task1/2-3-1.py
python Task1/2-3-2.py

# 2) 训练模型（自动在 datasets/val 上评估并写入 db/experiments.db）
python "Task2/CNN/3-2-2(SrCNN_Training).py"
python "Task2/CNN/3-2-4(DnCNN_Training).py"
python "Task2/GAN/4-2-1(SRGAN_Training).py"

# 3) 直接加载 model/ 下已训练权重进行推理测试
python "Task2/CNN/3-2-3(SrCNN_Testing).py"
python "Task2/CNN/3-2-5(DnCNN_Testing).py"
python "Task2/GAN/4-2-2(SRGAN_Testing).py"

# 4) Task3 结构光显微超分辨率 (SIM, 共用 datasets/Task3/)
python Task3/DFCAN_SIM/prepare_biosr.py                 # 将 BioSR .mrc 转换为 16-bit TIFF 并划分 train/val
python Task3/DFCAN_SIM/1_Wiener_SIM_Baseline.py --demo  # 传统频域 Wiener-SIM 仿真自检
python Task3/DFCAN_SIM/2_DFCAN_SIM_Training.py          # DFCAN-SIM 训练 (BF16 AMP) 与独立验证
python Task3/DFCAN_SIM/3_DFCAN_SIM_Testing.py           # 自动加载 model/ 最新 SIM 权重独立推理
python Task3/DL_sLSSIM/1_DL_sLSSIM_Training.py          # DL-sLSSIM (RCAN, scale=1, L1 Loss) 训练与验证
python Task3/DL_sLSSIM/2_DL_sLSSIM_Testing.py           # 自动加载 model/ 最新 slssim_rcan 权重独立推理

# 5) 查看 SQLite 实验记录排行榜与统计结果
python db/experiment_db.py
python db/sim_experiment_db.py
```
