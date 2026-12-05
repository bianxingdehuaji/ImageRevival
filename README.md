# ImageRevival — 图像复原与超分辨率算法学习工程

本项目是我个人的**底层视觉（Low-Level Vision）算法学习与代码复现仓库**，按照「**传统图像处理直觉 → PyTorch 深度学习训练闭环 → 经典复原两大范式（CNN 保真 vs GAN 感知生成）→ 现代前沿框架**」的递进路线，从零纯手写实现核心算法并沉淀实验记录。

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
  - [x] **路线 A（确定性高保真 CNN）**：复现 `SimpleSRCNN`（2× 超分）与 **17 层残差去噪网络 `DnCNN`**（残差学习 $R(y) \approx v$）
  - [x] **路线 B（视觉感知对抗生成 GAN）**：复现 **`SRResNet → SRGAN`**（残差主干 + 两次 `PixelShuffle` 4× 亚像素上采样 + 冻结 `VGG19` 感知损失 + 判别器对抗博弈）
  - [x] **工程化升级**：标准数据集 `datasets/train` 与 `datasets/val` 分离、有界 `LRU` 缓存防内存溢出、引入 **SQLite3 实验数据库**（`db/experiments.db`）自动追踪每次训练超参数与评测指标
  - [ ] 进阶 CNN 结构补充：`U-Net`（多尺度编解码跳连）、`RCAN`（通道注意力机制）
  - [ ] 进阶盲超分补充：`ESRGAN` / `Real-ESRGAN`（移除 BN + RRDB 密集残差块）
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
│   │   └── 3-2-5(DnCNN_Testing).py     # 加载 model/ 中 DnCNN 权重对验证集图像直接去噪
│   └── GAN/                            # 路线 B：视觉逼真度对抗生成 GAN
│       ├── 4-2-1(SRGAN_Training).py    # 4x SRGAN 两阶段训练 (SRResNet 预热 + VGG19 感知/对抗微调)
│       └── 4-2-2(SRGAN_Testing).py     # 加载 model/ 中 SRGAN 生成器权重执行 4x 超分放大
├── db/                                 # SQLite3 实验记录与指标追踪模块
│   ├── experiment_db.py                # 建表 (runs / metrics)、自动入库接口与 SQL 联表统计示例
│   └── experiments.db                  # 本地实验记录数据库文件
├── datasets/                           # 标准数据集目录（图片已通过 .gitignore 忽略）
│   ├── train/                          # 训练集高清图（如 DIV2K / T91）
│   └── val/                            # 独立验证/测试集高清图（如 Set5 / Set14）
├── input/                              # Task1 传统图像处理示例输入图
├── model/                              # 已训练保存的最佳模型权重 (.pth)
│   ├── simple_srcnn_best.pth
│   ├── dncnn_best.pth
│   └── srgan_generator_best.pth
├── output/                             # 运行生成的复原图、对比图与 Loss 曲线（已忽略）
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
- **阶段一脚本（`Task1/`）**：读取 `input/` 下的示例图像。
- **阶段二/三脚本（`Task2/`）**：
  - 将训练集高清原图（如 DIV2K / T91）放入 `datasets/train/`；
  - 将独立测试集高清原图（如 Set5 / Set14）放入 `datasets/val/`。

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

# 4) 查看 SQLite 实验记录排行榜与统计结果
python db/experiment_db.py
```
