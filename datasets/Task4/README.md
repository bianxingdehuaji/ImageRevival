# Task4 物理约束 SIM 数据集与多物理退化压力基准说明

本目录（`datasets/Task4/`）严格遵循 `AGENTS.md` 第 3.1 条**按任务严格分区**规范，专供 `Task4/`（Physics-Informed DL-sLSSIM）全部训练、推理与消融压力测试脚本读取。

---

## 1. 基础训练集与独立验证集（零拷贝硬链接）

由 [Task4/prepare_task4_dataset.py](../../Task4/prepare_task4_dataset.py) 通过 **NTFS 硬链接（`os.link`）** 从 `datasets/Task3/`（公开 **BioSR** 数据集，Qiao et al., *Nature Methods* 2021）映射生成，额外磁盘占用为 `0 MB`，并保持严格的**独立细胞级防泄漏切分**：

- `train/{raw,gt}`：**93 个独立细胞 / 279 对 16-bit TIFF**（`CCPs` 46 细胞 + `Microtubules` 47 细胞，各含 `level_02 / level_05 / level_08` 三档真实信噪比）。
- `val/{raw,gt}`：**16 个完全未见过的独立验证细胞 / 16 对 16-bit TIFF**（`CCPs_Cell_047..054` + `Microtubules_Cell_048..055`，`level_04`）。
- 维度规格：`raw/` 为 `[9, 502, 502] uint16`（3 方向 × 3 相位），`gt/` 为 `[1004, 1004] uint16`。

---

## 2. 文献对标物理退化压力验证集（`val_stress/`）

为系统检验物理先验约束在**低光子剂量、离焦背景雾霾、工业米氏散射条纹畸变、慢速扫描漂移与瞳面波前像差**下的抗伪影与抗幻觉能力，`prepare_task4_dataset.py` 基于 `val/` 的 16 个独立细胞（固定随机种子 `seed=2026`，`gt/` 继续硬链接零空间复用）生成四组受控压力子集：

| 子集路径 | 对标参考论文 | 物理退化建模 | 重点考察能力 |
| :--- | :--- | :--- | :--- |
| `val_stress/snr_low/` | *Sparse-SIM* (*Nat. Biotechnol.* 2022) | 泊松光子预算 `120` + 高斯读出噪声 `σ=0.025` + 大核平滑离焦背景雾霾 `haze=0.04` | 离焦雾霾剥离与弱连接微丝保护 |
| `val_stress/snr_very_low/` | *Hessian-SIM* (*Nat. Biotechnol.* 2018) | 极端低光子预算 `45` + 高斯读出噪声 `σ=0.050` + 离焦背景雾霾 `haze=0.08` | 极低信噪比下抑制反卷积“雪花噪点”并维持丝状连续性 |
| `val_stress/mie_scattering/` | *DL-sLSSIM* (*Opt. Express* 2026) & *mP-SIM* (*Engineering* 2022) | 空间非均匀米氏散射调制畸变场 $S(x,y) \in [0.52, 1.48]$ + 偏振残余泄漏底座 + 逐帧 `±6%` 激光扫描能量漂移与光漂白趋势 | 空间非均匀条纹失真与帧间能量波动下的非线性解调鲁棒性 |
| `val_stress/zernike_aberration/` | *PG-SIM* (*Opt. Lasers Eng.* 204, 109850, 2026) | Noll $\mathcal{P}=\{4,5,6\}$（离焦 + $45^\circ/0^\circ$ 正交像散）复合波前误差 $\text{RMS} \in [0.15\lambda, 0.22\lambda]$ + $\sigma_\phi=8^\circ$ 载波相位抖动 + 泊松预算 `600` / 读出噪声 `0.010` | 晶圆倾斜离焦与厚组织波前像差（超训练分布 OOD）下的边带保真与各向异性去模糊泛化能力 |

---

## 3. 一键生成与校验

```powershell
.\.venv\Scripts\python.exe Task4\prepare_task4_dataset.py
```

> 所有 `.tif` 图像及 `val_stress/` 目录均已由根目录 `.gitignore` 自动屏蔽，不随 Git 仓库提交。
