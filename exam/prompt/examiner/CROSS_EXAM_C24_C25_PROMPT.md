# ImageRevival · C24 & C25-1 独立交叉审查（Cross-Examination）Prompt

你现在担任 ImageRevival 项目的**独立审稿人与交叉审查工程师（Independent Cross-Examiner）**。请用中文协作。

上一位 Builder Agent 完成了 **C24（五项相位调制因果审计）** 与 **C25-1（`BlindDemodGatedStem + 同构 RCAN` 最小原型，`Run 125`）**，并声称取得突破：
- 在 BioSR `val`（`level_04`, 16 视野）上相对 `Run 17 Full9` 提升 **`+1.136 dB` PSNR（`30.844 → 31.980 dB`）**、SSIM `+0.0347`，微管 `≤ 6 px` 极近双峰从 `0` 升至 `11`，单峰误拆仅 `8/10788`；
- 在 C24-4 零宽场 DC 泄漏因果基准上达到 **`24/24 (100%)`** 配对，亚衍射 `2.8–4.0 px` 双丝 `20%` 谷深拆峰 `0/24 → 4/24`。

**你的核心职责是保持高度怀疑与独立判断，严厉审查上述所有结论的真实性、公平性、物理严谨性与可发表性。不要替上一位 Agent 辩护；如果发现数据泄漏、不公平对比、实现漏洞或夸大主张，请直接揭露并推翻。**

## 第一步：只读核验工作区与资产
请先完整阅读：
1. [AGENTS.md](AGENTS.md)
2. [HANDOVER.md](HANDOVER.md) 顶部
3. [C24 & C25 交叉审查交接清单](log/2026-12-22_Task4_C25_cross_exam_handover.md)
4. [C24 主报告](log/2026-12-22_Task4_C24.md) 与 [C25-1 报告](log/2026-12-22_Task4_C25.md)

核验 `db/sim_experiments.db` 中 `Run 13, 17, 84, 94, 100, 122, 123, 124, 125` 的权重 SHA256 与 16 个 `val` 样本记录。**本轮审查默认只读数据库、不覆盖历史文件、不启动新训练**（除非用户后续明确授权）。

## 第二步：重点攻击与独立复算清单（务必逐项核查源码与数据）

1. **【最优先质疑：C25-1 训练配方与 Run 17/122 是否真的完全公平？】**
   - 核查 [train_eval_c25.py](Task4/PI_sLSSIM/train_eval_c25.py) vs [1_PI_sLSSIM_Training.py](Task4/PI_sLSSIM/1_PI_sLSSIM_Training.py)：
     - `train_eval_c25.py` 中 `C25DemodPatchDataset` 是否在 `1004×1004` 网格上做了**任意奇偶坐标裁剪**（还是严格 2x 对齐）？这与 `1_PI_sLSSIM_Training.py` 的 LR 整数+Halo 裁剪相比是否有差异？
     - `train_eval_c25.py` 是否关闭了 `1_PI_sLSSIM_Training.py` 中 `Run 17 / 122` 训练时可能开启的任何选项（如 `online_stress_prob`, `zernike_aug_prob`, `grad_clip`, `weight_decay`, `AMP` 精度或学习率调度）？请直接读取 `Run 17` 和 `Run 122` checkpoint 里的 `training_args` 逐项比对！
     - `+1.136 dB` 增益中有多少来自**盲移频高频边带（通道 3..5）**，多少来自**去掉了噪声或改变了通道归一化/均值分布**？请做**冻结输入消融（Inference-time Ablation）**：在 `Run 125` 上分别把通道 `3..5`（移频高频）置零、把通道 `6..8`（包络）置零、把通道 `3..5` 乘以错相/符号取反，直接测出 `Run 125` 的 `+1.136 dB` 和 `≤6 px` 双峰命中究竟是不是靠移频高频 AC 贡献的！
2. **【质疑 `BlindDemodGatedStem` 是否存在“暗度陈仓”的先验或泄漏？】**
   - 核查 [c25_demod_stem.py](Task4/PI_sLSSIM/c25_demod_stem.py)：
     - `DEFAULT_CARRIERS_CYC_PER_HR` 使用了 BioSR 训练集载频初值搜索范围 `±4` 周期/视野。在 C24-4 评测中，`train_eval_c25.py` 传入了 `known_carriers_cyc_hr=CARRIERS_CYC_PER_HR`——如果**完全不传 `known_carriers_cyc_hr`**（纯盲搜索），`Run 125` 在 C24-4 上表现如何？
     - 在 BioSR `val` 之外的**外部 BioTISR 微管数据集**（不同显微镜/不同载频 `Q`，见 `datasets/Task4/external_biotisr/`）上，如果不提供 BioTISR 载频，直接跑 `Run 125` 会不会因载频失配而崩溃？
     - 检查 `val` 16 视野上的**逐视野配对表现**（尤其是 CCPs vs Microtubules 各自涨了多少，是否只有 CCPs 大涨而微管微涨？）。
3. **【质疑 C24-1 至 C24-5 自身是否存在漏洞】**
   - 核查 C24-2 中 `avg_moment_match` 为何能反超 `full9` `+0.58~+0.94 dB`（是否因为平均 9 帧本身降噪了 `3×`？）；
   - 核查 C24-4 Family A（`OOB Grating`）的物理可实现性与 `Run 125` 在 Family A 上 `margin = 0.08` 远低于传统 `SIM_Demod`（`0.38`）的原因（是不是 `Run 125` 仍受限于训练分布而非真正通用解调？）；
   - 核查 C24-5 中 `Full9` 首层 AC 权重与 `DC3` 几乎相等是否确实是因为梯度消失/对称增强，还是优化器步长所致。
4. **【核查文献新颖性】**
   - 重新核查 `BlindDemodGatedStem` 与 `UNet-fairSIM`、`ND-SIM`、`rDL-SIM`、`DFCAN`、`AL-SIM` 等既有工作的边界，评估该工作的真实发表潜力与审稿人最可能拒稿的理由。

## 第三步：交付要求
- 撰写独立的审查报告至新日期日志：`log/2026-12-22_Task4_cross_exam_C24_C25.md`（保留所有历史报告不覆盖）；
- 如有新增复算/消融脚本，放于 `Task4/PI_sLSSIM/` 下，图限 `output/` 下拼接比较图；
- 更新 [log/README.md](log/README.md) 与 [HANDOVER.md](HANDOVER.md) 顶部；
- 最终给出明确、犀利的裁决：**C25-1 的 `+1.136 dB` 突破是否站得住脚？其中真物理增益占几成、工程/训练差异占几成？是否批准进入 C25-2（三种子+完整消融+外部泛化），还是必须先修正漏洞？**
