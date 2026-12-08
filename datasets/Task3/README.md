# Task3 SIM 训练与测试数据来源声明（BioSR）

本目录（`datasets/Task3/`）下用于结构光显微超分辨率（SIM）算法训练与验证的实拍显微图像素材均来源于公开学术数据集 **BioSR**，供 `Task3/` 内所有算法（`DFCAN-SIM`、`DL-sLSSIM` 等）共用。

---

## 1. 数据集来源与论文引用

- **数据集名称**：BioSR (Biological Super-Resolution Dataset)
- **原始出处**：清华大学戴琼海、李栋课题组开源多模结构光显微数据集
- **对应论文**：
  > Chang Qiao, Di Li, Yuting Guo, Chong Liu, Tao Jiang, Qionghai Dai, and Dong Li,  
  > *"Evaluation and development of deep neural networks for image super-resolution in optical microscopy"*,  
  > **Nature Methods**, vol. 18, pp. 194–202, 2021. DOI: `10.1038/s41592-020-01048-5`
- **官方获取渠道**：
  - 官方代码与数据说明仓库：https://github.com/qc17-THU/DL-SR
  - Figshare 官方数据归档：https://figshare.com（检索 `BioSR`）

---

## 2. 本项目选用的子集与划分说明

结合实验室显微方向（关注微观线条与微孔类亚衍射高频特征），本项目当前选用了 BioSR 中的 2 个代表性子集，并通过 [Task3/DFCAN_SIM/prepare_biosr.py](../../Task3/DFCAN_SIM/prepare_biosr.py) 将原始 `.mrc` 无损转换为 16-bit TIFF：

| 子集类别 | 几何结构特征 | 独立细胞总数 | 训练集 (`train/`) | 独立验证集 (`val/`) |
| :--- | :--- | :---: | :--- | :--- |
| **CCPs** | 亚衍射微环 / 孔洞结构 | 54 | `Cell_001 ~ Cell_046`（46 组 × 3 档 SNR = 138 对） | `Cell_047 ~ Cell_054`（8 组 × `level_04` = 8 对） |
| **Microtubules** | 密集交叉亚衍射细线 | 55 | `Cell_001 ~ Cell_047`（47 组 × 3 档 SNR = 141 对） | `Cell_048 ~ Cell_055`（8 组 × `level_04` = 8 对） |
| **合计** | — | **109** | **93 个独立细胞 / 279 对 TIFF** | **16 个独立细胞 / 16 对 TIFF** |

- **数据维度**：`raw/` 为 9 帧（3 方向 × 3 相位）原始结构光条纹栈 `(9, 502, 502) uint16`；`gt/` 为同名 2× 超分辨率真值图 `(1004, 1004) uint16`。
- **防泄漏规范**：严格按独立细胞编号（`Cell_XXX`）切分 `train` 与 `val`，同一细胞的不同信噪比档位绝不跨集出现。

---

## 3. 版权与分发声明

1. 本数据集仅用于**个人学习、算法复现与非商业学术研究**，严格遵守原作者及 Figshare 平台的开源数据许可协议。
2. 原始 `.mrc` 与转换后的 `.tif` 图像文件均已通过根目录 `.gitignore` 忽略，**不随本 GitHub 仓库分发**；如需复现，请通过上述官方渠道自行下载并运行 `python Task3/DFCAN_SIM/prepare_biosr.py`。
