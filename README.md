# ImageRevival

图像复原与超分辨率学习工程（传统图像处理 → PyTorch 深度学习闭环 → 经典 CNN/GAN 复原实战）。

### 目录结构

- `Task1/`：阶段一传统图像处理（高斯/中值/双边滤波去噪、YCbCr Bicubic + 锐化核超分）
- `Task2/`：阶段二与阶段三深度学习实战
  - `3-2-1.py`：PyTorch 极简 5 步训练闭环（`SimpleSRCNN`）
  - `CNN/3-2-2(SrCNN_Training).py`：`SimpleSRCNN` 多图裁剪增强训练与评估
  - `CNN/3-2-3(SrCNN_Testing).py`：加载 `model/` 权重直接推理修复 `input/` 图像
  - `CNN/3-2-4(DnCNN_Training).py`：17 层残差降噪网络 `DnCNN`（$\sigma = 25$）训练与评估
  - `CNN/3-2-5(DnCNN_Testing).py`：加载 `model/` 中的 `DnCNN` 权重直接对 `input/` 图像去噪
  - `GAN/4-2-1(SRGAN_Training).py`：4 倍超分对抗生成网络 `SRGAN`（PixelShuffle + VGG 感知损失 + 对抗损失）训练与评估
  - `GAN/4-2-2(SRGAN_Testing).py`：加载 `model/` 中的 `SRGAN` 生成器权重将 `input/` 图像放大 4 倍
- `datasets/`：标准数据集目录（已配置在 `.gitignore` 中，不上传图片）
  - `datasets/train/`：训练集图片（如 DIV2K）
  - `datasets/val/`：独立验证 / 测试集图片（如 Set5 / Set14）
- `input/`：Stage 1 (`Task1/`) 传统算法输入图像
- `model/`：保存并用于推理的模型权重（`.pth`）
- `output/`：各脚本运行产物（已配置在 `.gitignore` 中）
- `Venv_Check.py`：Python / OpenCV / PyTorch / CUDA 环境一键自检脚本

---

使用/学习本项目前，请充分检查环境配置正确

### 一、 Python 与虚拟环境检查

* [ ] **Python 版本确认**：终端输入 `python --version`，确保版本在 **3.10 ～ 3.11** 之间（兼容性最佳，既能流畅运行新版 PyTorch，也能避免后续安装 `BasicSR` 等经典开源复原框架时出现底层依赖编译报错）。


* [ ] **独立虚拟环境隔离**：已通过 Miniconda/Anaconda 或 `venv` 创建项目专属环境，避免与系统全局包冲突：
```bash
conda create -n ir_lab python=3.10 -y
conda activate ir_lab

```


* [ ] **工程目录初始化**：已在 VS Code 中打开项目根目录，并建好基础子文件夹（`notebooks/`、`models/`、`datasets/`、`utils/`、`results/`）。



---

### 二、 核心算法库与硬件加速检查

* [ ] **传统图像处理与指标库（阶段一必备）**：


```bash
pip install numpy opencv-python pillow matplotlib scikit-image

```


* `numpy` / `opencv-python` / `pillow`：负责图像读写、色彩空间转换（RGB / YCbCr）与插值退化。


* `scikit-image`：提供标准 PSNR 与 SSIM 指标计算验证。


* `matplotlib`：用于并排可视化原图、退化图、频谱图与训练 Loss 曲线。




* [ ] **深度学习框架（阶段二至四必备）**：


* **Windows / Linux（配备 NVIDIA 独立显卡）**：前往 PyTorch 官网复制对应 CUDA 版本的安装命令（例如 CUDA 12.1）：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

```


* **macOS（Apple Silicon 芯片）**：直接安装官方默认版本，内置 Metal（MPS）GPU 加速支持：
```bash
pip install torch torchvision

```




* [ ] **交互式内核支持**：安装 `ipykernel`，确保 VS Code 可以直接运行代码单元：
```bash
pip install ipykernel

```



---

### 三、 VS Code 插件与工作区配置检查

* [ ] **必装扩展插件（Extensions）**：
* **`Python`** + **`Pylance`**：提供代码补全、语法检查及 PyTorch 张量类型推断。
* **`Jupyter`**：支持 `.ipynb` 笔记本以及在普通 `.py` 文件中通过 `# %%` 分块运行并内联预览图像。
* **`Image Preview`**：在代码里把鼠标悬停在图片路径上，或查看左侧文件树时直接预览图像分辨率与缩略图。


* [ ] **绑定虚拟环境解释器**：
1. 在 VS Code 中按下 `Ctrl + Shift + P`（macOS 为 `Cmd + Shift + P`）。
2. 输入并选择 **`Python: Select Interpreter`**。
3. 选中刚才创建的 `ir_lab` 环境，确认 VS Code 右下角状态栏已显示该环境名称。


* [ ] **交互式看图测试**：新建 `notebooks/test_view.py`，输入 `# %%` 后上方出现 **`Run Cell`** 按钮，点击可正常唤起 Interactive Window。

---

### 四、 一键全链路自检脚本（`check_env.py`）

在项目根目录运行 [Venv_Check.py](Venv_Check.py) 进行环境自检：

```bash
python Venv_Check.py
```

如果终端全部输出 `[OK]` 且没有报错，说明你的图像算法开发环境已经完全就绪。
