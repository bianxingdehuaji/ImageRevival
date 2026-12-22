# ImageRevival — Engineering Handover (`HANDOVER.md`)

## 当前交接 · 2026-12-22 · C24 & C25-1 独立交叉审查完成：真实信号，但非通用突破

独立审查报告见 [2026-12-22_Task4_cross_exam_C24_C25.md](log/2026-12-22_Task4_cross_exam_C24_C25.md)，新增只读脚本为 [audit_c25_cross_exam.py](Task4/PI_sLSSIM/audit_c25_cross_exam.py) 与 [report_c25_cross_exam.py](Task4/PI_sLSSIM/report_c25_cross_exam.py)。本轮未训练、未写数据库、未覆盖历史报告或权重。9 个 Run 的 SHA256 均与清单一致，每个 Run 有 16/16 个唯一 val 样本；Run125 独立重跑与 DB 的 PSNR/SSIM 一致。

- **裁决：** `Run 125` 的 `31.980 dB / 0.8842` 是实测真实值，但 **“通用 1.136 dB 突破”不成立**。CCPs `33.222→35.330`（`+2.108`，8/8 视野上升），微管仅 `28.467→28.630`（`+0.164`，CI 跨 0，5/8 上升）；总均值增量的 `92.8%` 来自 CCPs。`≤6 px` 的 `11` 个新命中只在 `Cell_048`（6，同时掉 `−1.91 dB`、贡献 `7/8` 个误拆）与 `Cell_054`（5）。微管总体“突破”不成立。
- **冻结输入消融：** 把 `Run 125` 通道 `3..5`（移频实部边带）置零，PSNR 掉 `0.742 dB`（相对 `Run17` 的 `+1.136` 的 **65.3%**），`≤6 px` 命中 `11→0`；错相/符号反/空间打乱也崩。因此确有移频物理 AC 因果贡献；但 `hf_zero` 仍有 `31.238 dB`（`+0.394`，34.7% 残留，来自 DC+包络+重训），不能全部归“纯物理”。包络 `6..8` 置零跌到 `29.081`，通道强耦合，不能可加拆成“几成物理/工程”。
- **训练公平性：** Run17/122 的 checkpoint `training_args` 与 Run125 源码的主训练项一致（Adam 1e-4、L1、60 轮、无 weight decay、无 stress/Zernike/clip，bfloat16），fresh seed42 初值 hash `f790…` 与 baseline 一致。但 Run125 的 HR 任意奇偶裁剪、去除循环相位增强、不同随机流使“只换前端”的严格同管线对照尚未成立；没发现恶意超参不公平。
- **盲载频与外部：** C24-4 完全不传 `known_carriers_cyc_hr` 时，默认 BioSR bank + ±4 cycles/FOV 搜索仍复现 24/24 且 gate≈1；该具体作弊指控不成立，但仍是 BioSR 邻域先验，不是通用盲解调。BioTISR 10 视野诊断：默认 bank 30/30 方向 gate=0（失败关闭，不崩溃），PSNR 17.969 vs Run17 17.933；给外部中位载频也只开 14/30 方向、PSNR 18.056，外测优势可忽略。C25-2 必须做全 54 去重视野并按 AC-SNR 对齐。真实 `val` 上 CCP gate 均值 0.94（21/24 恰好 1）；微管 gate 均值 0.209、11/24 为 0，门控主要关掉微管 AC。
- **必须修：** Run125 DB 记成 `scale=2, lr=0.0`，checkpoint 缺 `training_args/initial_sha256/batches_sha256`；C25 报告把 `Run17` 单种子总体与三 seed 平均的 CCP/MT 混在同一行（Run17 实际 CCP `33.222`、微管 `28.467`）；C24-4/C25 的 `abs(hash(cond_name))` 使精确噪声结果跨进程不复现；C24 B2 的当前脚本不能重建。以上不改历史，在下一次实验/授权后以更正记录修复。
- **决策：** **可有条件进入 C25-2 的验证阶段，不得把 C25-1 当已确立突破投稿。** 先修记录与预注册，再做三 seed 配对、真正重训练的 HF/envelope/gate 消融、全量外测/盲载频；C25-2 若仍只由 CCP/两张微管驱动或外测失败，应收缩为窄范围工程/机制贡献。

## 当前交接 · 2026-12-22 · C25-2 阶段 A 勘误修复与阶段 B 预注册已完成（等待训练授权）

已完成独立交叉审查（[2026-12-22_Task4_cross_exam_C24_C25.md](log/2026-12-22_Task4_cross_exam_C24_C25.md)）要求的**阶段 A（可审计性修复）**与**阶段 B（C25-2 预注册协议锁定）**，**未启动任何新训练**。

- **阶段 A 修订完成**：
  - 勘误报告：[2026-12-22_Task4_C25_1_errata.md](log/2026-12-22_Task4_C25_1_errata.md)（更正 `Run 125` 元数据、`Run 17` 单种子 CCP/微管基线口径、撤回不可重建的 `Family B2`、记录进程盐值种子修复）；
  - 数据库可追溯更正：在 `db/sim_experiments.db` 新增 `sim_run_corrections` 表，追加 `Run 125` 的 `scale=1, lr=0.0001, num_frames=9` 更正记录（`sim_runs` 原行与权重字节未动）；
  - 源码修复：[audit_c24_4_causal_pairs.py](Task4/PI_sLSSIM/audit_c24_4_causal_pairs.py) 与 [train_eval_c25.py](Task4/PI_sLSSIM/train_eval_c25.py) 已改用 `zlib.crc32` 跨进程确定性种子（已验证 `PYTHONHASHSEED=111/99999` 输出 100% 相同）；`train_eval_c25.py` 已补全 `scale=1, lr, num_frames=9` 入库及 checkpoint `training_args / initial_sha256 / batches_sha256 / loss_weights`。
- **阶段 B 预注册已锁定**：
  - 协议文件：[2026-12-22_Task4_C25_2_protocol.md](log/2026-12-22_Task4_C25_2_protocol.md)
  - 文件 SHA256：`52d14d761e14a4d5898e56d805883721650e9c9d67e757741b98eeda5292c9ea`
- **当前门禁**：等待用户明确授权后方可进入阶段 C（Stage 0 全量 54 外部视野补评 + Stage 1 `seed=123, 2026` 主模型训练 + Stage 2 同管线真正重训练消融）。

## 历史交接 · 2026-12-22 · C24 & C25-1 已归档，移交独立交叉审查（Cross-Exam）

用户准备将 C24（五项相位因果审计）与 C25-1（`Run 125` 物理移频解调门控前端原型）移交给另一位 Agent 做独立交叉审查。请先读 [AGENTS.md](AGENTS.md)、[独立审查 Prompt](exam/prompt/examiner/CROSS_EXAM_C24_C25_PROMPT.md) 与 [审查交接清单与权重哈希](log/2026-12-22_Task4_C25_cross_exam_handover.md)。无运行中后台任务，默认只读数据库、不启动新训练、不覆盖历史报告。

## 历史交接 · 2026-12-22 · C25-1 最小原型验证取得突破（Run 125 已入库）

已完成 C25-0 文献查新（[2026-12-22_Task4_C25_protocol.md](log/2026-12-22_Task4_C25_protocol.md)）与 C25-1 最小原型配对训练评测（[2026-12-22_Task4_C25.md](log/2026-12-22_Task4_C25.md)）。新增物理前端 [c25_demod_stem.py](Task4/PI_sLSSIM/c25_demod_stem.py) 与训练评测脚本 [train_eval_c25.py](Task4/PI_sLSSIM/train_eval_c25.py)，权重已保存为 `model/Task4/PI_sLSSIM/pi_slssim_c25_demod_gated_s42_20261222_142451.pth`，入库 `run_id = 125`。

- **核心结果（同构 RCAN、零新增参数、`seed=42`、60 轮 L1）**：
  - **BioSR `val` 16 视野**：PSNR **`31.980 dB`（相对 Run 17 `Full9` +1.136 dB）**，SSIM **`0.8842`（+0.0347）**；CCPs 超分辨带 `0.22–0.34` 复相关 `0.2303 → 0.6440`，微管 `0.22–0.34` 复相关 `0.0508 → 0.1762`；微管双峰命中 `209 → 254`（`≤ 6 px` 极近双峰 `0 → 11`），单峰误拆仅 `8/10788`（`0.074%`，远低于传统维纳 `122` 处）。
  - **C24-4 零宽场泄漏因果基准**：Family A 通带外光栅跨无噪/高/中/低 SNR 全达到 **`24/24 (100%)`**（裕度 `+0.073~+0.084`，原 `Full9` 为 `~0.000`）；Family B1 亚衍射 `2.8–4.0 px` 双丝裕度提升 `4×`（`0.079 → 0.319`），`20%` 谷深拆峰 `0/24 → 4/24`。
- **下一步（待用户指令）**：C25-2 论文级补齐（`seed=123, 2026` 三种子复现 + 无移频/无门控消融 + `val_stress` 压力测试与 BioTISR 外部验证）。

## 历史交接 · 2026-12-22 · C24-1 至 C24-5 全部完成

已完成 C24 五项冻结诊断与物理因果实验，未训练新模型，未修改历史数据库与检查点。主报告见 [2026-12-22_Task4_C24.md](log/2026-12-22_Task4_C24.md)，执行前协议见 [2026-12-22_Task4_C24_protocol.md](log/2026-12-22_Task4_C24_protocol.md)，逐视野与逐场景完整表见 [2026-12-22_Task4_C24_fields.md](log/2026-12-22_Task4_C24_fields.md)。

- **核心结论**：
  1. **C24-1 & C24-2（真实数据混淆澄清）**：BioSR `val`（`level_04`）微管扣暗底座后的方向间净亮度极差中位数高达 `87.51%`，而组内相位方差中净调制信号仅占 `12.13%`（`87.87%` 为噪声）；向九帧全局均值图仅恢复三个方向的标量 `(mean, std)`（零方向空间信息）即可挽回 C23 中 `avg` 暴跌缺口的 `117.49%–123.58%`，彻底排除了“方向均值暴跌证明方向超分辨贡献”的混淆。同时核实 `train` 全部 93 细胞的三档曝光 `93/93` 逐像素共享同一幅 SIM 参考 GT。
  2. **C24-3（真实数据盲解调对照）**：零验证 GT 拟合的传统盲解调 `SIM_Demod` 相对同链路 `WF_Wiener`（仅 DC）在 `val level_04` 上将 `0.15–0.22` 与 `0.22–0.34` 频带复相关从 `0.0173 / 0.0072` 提升至 `0.3088 / 0.1177`（错相对照为 `−0.1790 / −0.1213`），并在微管 `≤ 6 px` 极近双峰命中 `15` 处（`WF_Wiener`、`RCAN_Full9`、`RCAN_DC3` 全部为 `0` 处），但线性解调放大低剂量噪声导致 `122` 处单峰误拆；在高剂量 `level_08` 微管上传统解调增益跃升至 `+0.400 dB`、双峰命中翻倍（`162` vs `81`）。
  3. **C24-4 & C24-5（核心因果检验与网络追踪）**：在严格非负物理正演、零宽场 DC 泄漏的通带外超分辨微丝束（$f_0 > f_{c,\text{WF}}$）与亚衍射 `2.8–4.0 px` 二阶矩匹配双细丝 vs 单宽丝对上，传统 `SIM_Demod` 跨全信噪比实现 `24/24 (100%)` 辨识与 `10/24`（`900 ph`）严格 `20%` 谷深拆峰，而 `Task3`、`Full9` 三种子、`DC3` 三种子乃至训练期加相位损失的 `Run 84` 的亚衍射 `20%` 谷深分辨均为 `0/24`（预测差与通带外真实条纹差空间相关仅 `~0.00`）。首层正交投影证实 `Full9` 首层 AC/DC 维度校正权重比（`1.047–1.095`）与从未见过相位差的 `DC3`（`1.050–1.098`）相差 `< 0.2%`，深层残差块将 AC 视同散粒噪声逐层压制至 `3.1%`。
- **新增脚本与图表**：`Task4/PI_sLSSIM/audit_c24_1_raw_physics.py`、`audit_c24_2_brightness.py`、`audit_c24_3_demod.py`、`audit_c24_4_causal_pairs.py`、`audit_c24_5_network_trace.py`、`report_c24_summary.py`；拼接对比图位于 `output/Task4/PI_sLSSIM/audit_c24_*/`。
- **当前门禁**：**未经用户明确新授权，严禁启动 C25 新模型训练**。建议下一步仅在获得授权后验证“无初相物理移频解调 + 重叠区调制 SNR 门控前端（Blind-Demodulated & Overlap-SNR-Gated Stem）+ 同构 RCAN”。

## 历史交接 · 2026-12-22 · 接手后直接执行 C24-1 至 C24-5

用户要求把项目移交给新 agent，按最近的相位信息利用计划继续实验。先读 [AGENTS.md](AGENTS.md)、[执行 Prompt](exam/prompt/builder/C24_BUILDER_PROMPT.md) 与 [详细方案、权重哈希和复现入口](log/2026-12-22_Task4_C24_handover.md)。**C23-5 已完成，C24 未开始。** 无待恢复训练。旧移交 Prompt 和历史审查仅供回溯。

核心问题是能否找到 AC 能区分、DC 难以区分、而 RCAN 未能有效恢复的真实结构。先排查方向亮度混淆，再做传统解调、模拟线对与网络特征诊断。按计划先做冻结实验，未授权新的训练。不要重复启动 run_c23.py。优先在原工作区接手，单独 clone 不完整。

## 历史交接 · C23-5 已完成 · 2026-12-22

[结果与复算](log/2026-12-22_Task4_C23_5.md)。三个 DC3 run 122、123、124 全部完成并通过配对核查。无待恢复队列，不要重复启动。九帧 PSNR 平均 +0.020 dB，未证明明确高频优势。

## 历史交接 · C23 · 2026-12-22 09:49

用户已授权 C23-1 至 4，满足条件时直接启动 C23-5。新方向是九帧相位利用，C22 保持停止。见 [报告](log/2026-12-22_Task4_C23.md)、[逐视野指标](log/2026-12-22_Task4_C23_fields.md)、[文献](log/2026-12-22_Task4_C23_literature.md)。上一轮交接仅作历史参考。

- 已完成 Task3 run 13 和 L1 run 17、94、100 的 448 次冻结推理，临时表 C23_13.txt、C23_17.txt、C23_94.txt、C23_100.txt。不同组的亮度差异是解释全帧平均结果的混淆因素。未证实缺少相位利用的原因或首创。
- [串行训练队列](Task4/PI_sLSSIM/run_c23.py) 已于 09:48 启动，初始父 PID 28000。先核实命令行与最新日志，不要重复启动。系统临时目录 C23_train_20261222_094825.txt 和同名 .err。种子 42、123、2026，每次 60 轮，前两轮已核验。每 5 轮保存恢复状态至 model/Task4/PI_sLSSIM/。按 c23_dc3_s 查询 DB。完整训练和评估结束后核验 PAIRED 三条及 C23-5 complete，EVALUATION 行给出配对重评文件。若哈希或指标异常须先排查，不要强行跳过；完成后补充新日期日志。正式模型名带时间戳。
- 命令行检查可用 Get-CimInstance Win32_Process -Filter "Name='python.exe'" 后筛选 CommandLine 中的 run_c23 或 c23-dc3。重启时仅在确认旧训练已退出后使用项目虚拟环境执行 Task4/PI_sLSSIM/run_c23.py。训练比较用新的 --c23-dc3 搭配 --matched-loss l1，原参数不变。

## 历史移交 · 2026-12-22 · C22 数据阻断

**接手入口**　[给下一位 agent 的提示词](exam/prompt/builder/2026-12-22_PROJECT_TRANSFER_PROMPT.md) · [项目规则](AGENTS.md) · [日志索引](log/README.md) · [C21 独立审查](log/2026-12-22_Task4_cross_exam_C21.md) · [C22 数据准入记录](log/2026-12-22_Task4_C22_feasibility.md)

用户目标是首篇可发表的计算成像论文。导师希望在 Task3 基础上研究物理约束与小创新。Task1/2 是学习工程，Task3/DL_sLSSIM 是导师基线，Task4/PI_sLSSIM 是当前研究目录。早期约束与种子实验见 [v1](log/2026-12-20_Task4_v1.md) 和 [周报](log/2026-12-20_Task4_weekly.md)。C12–16 诊断微管合峰，C17–21 比较局部修复与 DPR。不要把早期单种子优势、后验阈值或旧论文框架当作最终结论。

**状态**　C21 已完成并独立复审。正式停止 DPR 主线。C22 只完成数据准入检查，无合格新数据，未预注册、未运行、未训练。跨区域可信度暂止。不能把当前状态解释为已证明方法无效。无需恢复旧任务。下方历史段落中的下一步均被此处取代。

### 工作区迁移清单

- 当前 master 基准 aa364e0，移交前 git status 有 58 项，含未提交源码、日志、数据库和未跟踪文件。优先直接打开本工作区。单独 clone 或只发提示词不能还原。未提交、推送或对外发送。
- 异机接手时保留现有工作树及未跟踪代码、log、根目录 Markdown、db、model、datasets、output 中的比较图。遵守各数据许可；数据库需一致性备份。Task4 与 Task3 有硬链接，复制后可能占更多空间。依赖参考 requirements.txt，异机重建 .venv。只使用 .venv 下的解释器。
- 本次只读核验 db/sim_experiments.db 中 run 17、94、100 及其权重，SHA256 分别为
  - 17 / seed 42　1d5a5733a7950490d8b5d94767891f2e307fdb8090409a56ab64e19340a01b03
  - 94 / seed 123　3e21500e8e2c7169447e845b71a72c53e0a19f98c2a383739fe6a728ecfb626d
  - 100 / seed 2026　392f10152a597434683921b2b2f58ff75ab67fdcaaa38b658a980b5084b81411
- 权重路径见下方 C20 工作区段。Task4 训练 279 对、验证 16 对、外部 55 对（去重 54）。系统临时目录中的 C21 三张主表、raw、tri、smoke 当前存在，异机不自动随项目迁移。逐视野摘要已存入日志。保留原始表时另行备份，勿塞入 log。
- 研究和工程下一步以用户重新指定的任务为准。若没有新数据或明确重启，先只读核实接手状态，不继续调参。

## 历史交接 · C21 · 2026-12-22

请从 [C21 独立复核 prompt](exam/prompt/examiner/CROSS_EXAM_C21_PROMPT.md) 和 [AGENTS.md](AGENTS.md) 开始。C21-1 至 C21-5 完成，三种子共 162 次主推理，未训练，无待接管进程。下方 C20 的数据库、权重、数据划分与工作区注意事项仍适用。请在原工作区交接，保留未提交内容。

### 复核入口

- [C21 主报告及命令](log/2026-12-22_Task4_C21.md) · [132 行复核表](log/2026-12-22_Task4_C21_fields.md) · [文献](log/2026-12-22_Task4_C21_literature.md) · [图](output/Task4/PI_sLSSIM/audit_carrier/carrier_comparison.png) · [上轮审查](log/2026-12-22_Task4_cross_exam_C17_C20.md)。
- 系统临时目录 C21_42.txt、C21_123.txt、C21_2026.txt 各 54 行 DATA，先 10 开发再 44 重复评价。C21_raw.txt 有 44 行 RAW，C21_tri.txt 有 44 行 TRI。C20dev.txt 为载频来源。文件可能随系统清理消失。复算勿覆盖，report_carrier.py 默认重画比较图。C21_smoke.txt 仅为 002 号 42 的单独复跑，勿拼入主表。
- 脚本位于 Task4/PI_sLSSIM 下。audit_carrier.py 负责网络与 DPR，report_carrier.py 配对统计，audit_raw_carrier.py 只用原始帧，audit_carrier_transfer.py 是见结果后追加的三区检验。已保存版复用两分支共同校准计算。重复推理存在临界剖面漂移，详见主报告末节。

### 独立计算后核对

固定载频使网络条件下 AC 预测得分提高 0.291 个百分点，43/44 视野改善。原始帧版优于搜索，但对零预测区间跨零。开发选档后所有方法超出 0.140% 预算。新 SIM 159/76/183 为严格新增、原损失、误拆。插值下严格新增胜固定 6，但未稳定超过全局或错相。暂停 DPR 调参。三区检验同保留率下负分比例 56.1% 降至 33.7%，只涉及观测预测。下一步独立核查能否预测真实重建损害。没有新盲测数据或已确立的创新主张。

## 历史交接 · 2026-12-21 · C20

用户希望另一位 agent 独立 cross-exam。请从 [审查 prompt](exam/prompt/examiner/CROSS_EXAM_PROMPT.md) 开始，遵守 [AGENTS.md](AGENTS.md)。当前任务到 C20 结束，没有授权训练新模型，也没有需要恢复的训练队列。建议先独立复算，再阅读 [C20 报告](log/2026-12-21_Task4_C20.md)、[文献边界](log/2026-12-21_Task4_C20_literature.md) 和 [132 行外测复核表](log/2026-12-21_Task4_C20_fields.md)。C11 及更早内容仅为历史。

### 工作区

- 当前分支 master，起始提交 aa364e0，有大量未提交和未跟踪的工程、数据库与检查点。保留现有工作树。单纯 clone 或只复制 Git 跟踪文件无法复现。请勿回滚或清理旧实验。
- [数据说明](datasets/Task4/README.md) · [评估脚本](Task4/PI_sLSSIM/audit_adaptive_dpr.py) · [统计脚本](Task4/PI_sLSSIM/report_adaptive_dpr.py) · [结果图](output/Task4/PI_sLSSIM/audit_adaptive_dpr/test_comparison.png)。前向模型来自 audit_blind_pairs.py，DPR 核心在 audit_replication.py，适配在 audit_external.py，GT 评价在 audit_raw_pairs.py 和 audit_pair_detail.py。
- 只读 db/sim_experiments.db 选 run 17、94、100。对应 model/Task4/PI_sLSSIM/ 下 pi_slssim_matched_l1_s42_20261219_144431.pth、pi_slssim_matched_l1_s123_20261220_144531.pth、pi_slssim_matched_l1_s2026_20261220_165005.pth。SHA256 前 16 位依次 1d5a5733a7950490、3e21500e8e2c7169、392f10152a597434。以数据库和实际哈希为准。
- [C17](log/2026-12-21_Task4_C17.md) 用成对曲率、单双线判别和局部强度转移。[C18](log/2026-12-21_Task4_C18.md) 做跨种子和 DPR 复现。[C19](log/2026-12-21_Task4_C19.md) 发现等误拆下弱 DPR 胜过 C17。[C19 论文框架](log/2026-12-21_Task4_C19_paper.md) 是旧草案，不能视为新结果。C20 没有改网络或 DPR 位移公式，用近似 SIM 投影估计 DPR 残差的局部混合系数。

### 独立复算入口

数据位于 datasets/Task4/external_biotisr/{raw,gt}。C19 的 001、007、013、019、025、031、037、043、049、055 在 C20 属开发集，主开发跑 42。054 与 049 完全重复，外测只保留其余 44 个编号，三个种子。首次运行期间完成全量去重，原始临时表可能有 45 个编号，独立汇总务必排除 054。重跑直接跳过它。至此 BioTISR 此 2D 微管编号范围已用完，其他时间点不构成独立视野。

同一机器临时目录可能仍有原始统计。先核对文件存在及各行 seed、cell、曲线和完整性，复跑另起文件名。以下命令可重建汇总并以两个视野抽查。

~~~powershell
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/report_adaptive_dpr.py "$env:TEMP/C20test_42.txt" "$env:TEMP/C20test_123.txt" "$env:TEMP/C20test_2026.txt"
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe Task4/PI_sLSSIM/audit_adaptive_dpr.py --holdout --seed 42 --cells 2 36 | Out-File "$env:TEMP/C20cross_42.txt" -Encoding utf8
~~~

开发表 C20dev.txt、空间对照 C20control.txt、数据源 C20sources.txt 也在系统临时目录。摘要表和报告在 log/ 下，不依赖临时文件。跨机器全量命令见 C20 报告，校验与统计都在项目虚拟环境执行。独立审查应另建日志，保留 C20 的冻结主表。


### 复算后核对的结果

九帧新增 532、损失 69、净增 463、误拆新增 101。固定 6 px 留一格点净增 440、误拆新增 87，按 101 插值净增 466。插值比较每种子差 −1.00，视野聚类 95% 区间 [−22.17,18.92]。重点质疑系数预测与双峰目标是否一致、相位对照的收缩效应、插值是否可信、全图质量损失以及 5–6 px 仅恢复 34/8532。未证明胜过固定 DPR。统计脚本会重画同名图，保留原图时请独立汇总。

## 历史状态 · 2026-12-20 18:57

[C11 已完成](log/2026-12-20_Task4_C11.md)，Run 94–105。小时汇报已停。保留 L1 与块级权重作对照，尚未启动 C12。下文为历史信息。

## C11 更新 · 2026-12-20 14:45 启动

[查新与实验矩阵](log/2026-12-20_Task4_literature.md) · [新队列](Task4/PI_sLSSIM/run_c11.py)。复用 42，新增 123、2026 各六组。先检查进程、临时目录 ImageRevival_C11_1445.out 和 .err 及数据库，避免重复启动。下文固定种子 42 的说明只适用于旧队列。

## 当前交接 · 2026-12-20 · 研究版本 v1.0

先读 [AGENTS.md](AGENTS.md) 和 [v1.0 大版本日志](log/2026-12-20_Task4_v1.md)。以下 12 月 19 日旧快照仅供追溯，旧待办、分支状态和最优值不代表当前进度。

- C10-1 至 C10-4 已验收，队列已退出。当前目标为保留导师网络、改进训练物理约束。对照 17，首选 84，块均值 92，打乱 93。常规重建小幅改善，尚未证明分辨率提升。
- [C10 报告](log/2026-12-20_Task4_C10.md) 含权重路径和逐档梯度。先复核 4 个 Run 的初始化及批次摘要和每组 16 个样本。后续优先跨种子配对复验，未启动。当前队列固定 seed 42，换种子需修改队列与报告的筛选条件，不能直接当作新种子运行。
- 从仓库根目录执行 `.\.venv\Scripts\python.exe Task4\PI_sLSSIM\run_c10.py` 可跳过已有常规结果并执行压力评测及诊断。缺训练记录时会启动训练。仅分析请按版本日志的复核步骤操作。自动生成的 C10 报告会覆盖，请另建日期日志保存后续结论。
- 转交时保留未提交代码、log、db/sim_experiments.db、model/Task4/PI_sLSSIM 对应权重及 datasets/Task4 数据访问权限。仅复制 Git 跟踪文件不足以复验。新机器按 requirements.txt 重建本地虚拟环境。输出图可重建。

## 历史快照

> **Snapshot date:** 2026-12-19 | **Branch:** `master` @ `626c3a8` (dirty working tree — see Section 3)
> **Scope:** Complete technical handoff for an autonomous AI coding agent. All facts below were directly verified against git state, source files, SQLite databases, checkpoints, and `Venv_Check.py` unless explicitly marked **[Untested / Assumption]**.

---

## 1. Project Overview & Current Objective

**ImageRevival** is a PyTorch deep-learning image restoration and computational microscopy (Structured Illumination Microscopy, **SIM**) super-resolution repository structured as four progressive stages:

1. **Task1 (Completed):** Classical image processing baselines (Gaussian/Median/Bilateral denoising, YCbCr 2× Bicubic + Laplacian sharpening).
2. **Task2 (Completed):** General deep-learning restoration (`SimpleSRCNN`, `DnCNN`, `RCAN`, `SRGAN`) tracked in `db/experiments.db`.
3. **Task3 (Completed Baseline):** SIM super-resolution on the **BioSR** dataset (`CCPs` & `Microtubules`, 279 train / 16 val pairs):
   - Track A: `Wiener-SIM` (classical 2×) & `DFCAN-SIM` (2×, `29.77 dB`).
   - Track B: `DL-sLSSIM` (1× same-size `RCAN`, 9 raw SIM frames + 1 confocal PSF channel → `30.51 dB / 0.8423` at 60 epochs).
4. **Task4 (Active Focus):** Physics-Informed & Physics-Guided Bayesian SIM (`PI-sLSSIM` & `PG-Bayes-sLSSIM`), combining *Hessian-SIM*, *Sparse-SIM*, *Pg-SIM*, *RL-SIM*, *DL-sLSSIM*, and *BayesDL-SIM*:
   - **Phase 1 & 2 (Implemented):** Differentiable optical priors (`PhysicsInformedSIMLoss`), zero-shift Halo patch sampling, Noll Zernike wavefront aberration augmentation/stress sets, and multi-degradation optical benchmarking (`FWHM`, `Dip Ratio`, `Radial FFT`, `SQUIRREL-RSE`, `R²`, `Leak_GB`, `V_perp / V_par`).
   - **Phase 2.5 (Implemented & Benchmarked):** `PG-Bayes-sLSSIM` — decoupled heteroscedastic uncertainty head (`PhysicsGuidedUncertaintyHead` driven by 5 optical observables) + 5-cycle preconditioned `cSGLD` posterior sampling ($K=5$ snapshots packed into a single `.pth`), already exceeding Task3 on `val` (`31.71 dB / 0.8882` in `run_id=11`; `31.22 dB / 0.8712`, `Calib-MAE=0.0557` in `run_id=10`).

**Exact Current Objective:**
1. Reconcile the uncommitted working-tree edits and untracked Task4 planning/checkpoint files (see Section 3 & Section 6 P0).
2. Implement the next `PG-Bayes-sLSSIM` upgrade specified in `Task4/PRD.md`:
   - Optional explicit out-of-focus background branch $\hat{B}$ (`enable_bg_branch: bool = False`) for energy-conserving reprojection.
   - Uncertainty-weighted sparsity gating ($\text{CV}_{\text{alea}} = \sigma_{\text{alea}} / (\operatorname{ReLU}(\mu) + \epsilon)$, `--lambda-cv-sparse`) in Step 3 `cSGLD` to remove faint residual "purple haze" background fog without degrading PSNR/FWHM.
3. Optionally run the black-box Bayesian ablation (`--no-phys-uncer-guide --no-adaptive-hess`) and/or deterministic 60-epoch `1_PI_sLSSIM_Training.py` benchmark, then advance to Phase 3B (GT-free lab adaptation).

---

## 2. Architecture & Key File Map

### Tech Stack (Verified via `Venv_Check.py`)
- **OS / Shell:** Windows + PowerShell 5.1 (no Bash `&&` / `||` / `rm -rf`).
- **Python / Runtime:** Python `3.13.5` in `.venv\Scripts\python.exe`.
- **Core Libraries:** `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `numpy==2.5.5`, `opencv-python==5.1.0.95`, `scikit-image==0.26.0`, `scipy==1.18.1`, `tifffile==2026.11.16`, `matplotlib==3.11.2`.
- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM). Uses `CUDA` + `bfloat16` AMP (fallback `float16`) and `torch.backends.cudnn.benchmark = True`.

### Key Design Decisions & Rationale
- **`state_dict` Isomorphism (`PIDLsLSSIM_RCAN` ↔ `DLsLSSIM_RCAN`):** When `proximal_steps=0` and `enable_uncertainty_head=False`, `Task4`'s `PIDLsLSSIM_RCAN` has identical parameter keys to `Task3`'s `DLsLSSIM_RCAN`, allowing zero-overhead warm-starting and strict parameter-matched ablations.
- **5-Channel Physical Observables + `17×17` Local High-Pass in `PhysicsGuidedUncertaintyHead`:** Concatenates `backbone_feat - local_dc` (`17×17` avg pool) with 5 shift-invariant optical observables (`[mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise]`) to eliminate `CALayer` global-avg-pool tile-boundary block artifacts while grounding `AleaU` in SIM physics.
- **3-Step `PG-Bayes-sLSSIM` Pipeline (`4_PG_Bayes_Training.py`):**
  - *Step 1:* Warm-start deterministic backbone refinement with `PhysicsInformedSIMLoss` + Zernike/stress augmentations.
  - *Step 2 (DeT):* Freeze backbone; train `uncer_tail` via `PhysicsGuidedHeteroscedasticLoss` (spatial log-var NLL + 9-frame SIM forward variance propagation).
  - *Step 3 (`cSGLD`):* Unfreeze last 2 residual groups + tail; run cyclical preconditioned SGLD with `AleaU`-modulated adaptive Hessian (`build_aleau_adaptive_hessian_weight`) and save $K=5$ snapshots inside one `.pth` under key `posterior_snapshots`.
- **Raised-Cosine Tiled Inference (`256×256`, `overlap=32`):** Required to infer `1004×1004` BioSR validation images within 8 GB VRAM without seam artifacts.
- **Strict Task Partitioning:** `TaskN/` reads only `datasets/TaskN/`, writes checkpoints only to `model/TaskN/<ModelName>/` with timestamped filenames, and writes only comparison plots / loss curves to `output/TaskN/...`.

### Important Files Only
| Path | Role |
| :--- | :--- |
| `AGENTS.md` | Mandatory repository rules (layout, naming, DB logging, VRAM/output policies). |
| `Venv_Check.py` | Environment, package, and CUDA sanity verification script. |
| `db/sim_experiment_db.py` / `db/sim_experiments.db` | SQLite tracker for all Task3 & Task4 runs (`sim_runs`, `sim_metrics`). |
| `db/experiment_db.py` / `db/experiments.db` | SQLite tracker for Task2 runs. |
| `Task3/sim_physics.py` | Shared SIM forward physics (OTF/fringes/noise), Wiener-SIM, and TIFF I/O. |
| `Task3/DL_sLSSIM/slssim_model.py` | `DLsLSSIM_RCAN` 10-ch `scale=1` RCAN baseline architecture. |
| `Task3/DL_sLSSIM/1_DL_sLSSIM_Training.py`, `2_DL_sLSSIM_Testing.py` | Task3 baseline training/testing scripts (modified in working tree for `vmax` display). |
| `Task4/prepare_task4_dataset.py` | NTFS hardlink sync from `datasets/Task3/` → `datasets/Task4/` + generates 4 `val_stress/` splits (`snr_low`, `snr_very_low`, `mie_scattering`, `zernike_aberration`). |
| `Task4/physics_priors.py` | `PhysicsInformedSIMLoss`, Noll Zernike PSF/OTF operator (`apply_zernike_aberration_to_sim_stack`), `compute_optical_uncertainty_observables`, `build_aleau_adaptive_hessian_weight`, `PhysicsGuidedHeteroscedasticLoss`. |
| `Task4/optical_metrics.py` | Optical & Bayesian evaluators (`FWHM`, `Dip Ratio`, `Radial FFT`, `SQUIRREL-RSE`, `Leak_GB`, `V_perp/V_par`, `Cred.(δ)`, `Calib-MAE`, `FG-AleaU/EpisU`, `AUSE`) and `2×4` comparison plotting. |
| `Task4/PI_sLSSIM/pi_slssim_model.py` | `PIDLsLSSIM_RCAN`, `PhysicsGuidedUncertaintyHead`, `UnrolledProximalRefinement` (Phase 3A hook, default `proximal_steps=0`), `infer_tiled_raised_cosine`, `infer_mc_tiled_raised_cosine` (uncommitted edit: `bg_gate_tau=0.016`). |
| `Task4/PI_sLSSIM/1_PI_sLSSIM_Training.py`, `2_PI_sLSSIM_Testing.py`, `3_Ablation_And_Stress_Eval.py` | Phase 1/2 deterministic training (contains `PIsLSSIMPatchDataset` with zero-shift Halo crop, reused by script 4), testing, and multi-model stress ablation. |
| `Task4/PI_sLSSIM/4_PG_Bayes_Training.py`, `5_PG_Bayes_Stress_Eval.py` | Phase 2.5 Bayesian training (`DeT` + `cSGLD`) and 5-split + `val_confocal_kic` stress evaluation. |
| `Task4/DIAGNOSIS_DARKENING_AND_ARTIFACTS.md` | Empirical audit of darkening/artifact root causes and verified fixes. |
| `Task4/PRD.md` | Design spec for next upgrade ($\hat{B}$ background decoupling + $\text{CV}_{\text{alea}}$ sparsity gating). |
| `Task4/AGENT_HANDOFF.md` | Earlier Task4-only handoff note (untracked; partially superseded by this root `HANDOVER.md`). |
| `Articles/` (gitignored, local only) | Reference PDFs (`BayesianDL_SIM.pdf`, `DL-sLSSIM.pdf`, `Hessian-SIM.pdf`, `Pg-SIM.pdf`, `PG_self-supervised_SIM.pdf`, `Sparse-SIM.pdf`, etc.) and analysis notes. |

---

## 3. Exact Current State

### Completed & Verified
- **Environment:** `Venv_Check.py` passed (`CUDA` available on RTX 4060 Laptop GPU, PyTorch `2.14.1+cu126`, PSNR/SSIM & conv smoke tests pass).
- **Syntax Check:** `py_compile` passed with exit code `0` across all 16 Python files in `Task3/`, `Task4/`, and `db/`.
- **Datasets Present on Disk (gitignored, verified counts):**
  - `datasets/Task1/`: 2 files; `datasets/Task2/`: 105 train / 14 val.
  - `datasets/Task3/`: 279 train pairs / 16 val pairs.
  - `datasets/Task4/`: 279 train pairs / 16 val pairs + 4 stress splits under `val_stress/{snr_low, snr_very_low, mie_scattering, zernike_aberration}` (16 pairs each).
- **Recorded SIM Experiments in `db/sim_experiments.db` (all evaluated on `val`, `n=16`):**

| `run_id` | Task | Model / Variant | Epochs | `val` PSNR / SSIM | `FWHM` / `RSE` | `Calib-MAE` | Checkpoint (`model/...`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Task3 | `DFCAN_SIM` (2×) | 60 | `29.77 dB / 0.8242` | — | — | `Task3/DFCAN_SIM/sim_dfcan_best_20261207_201949.pth` |
| 3 | Task3 | `DL-sLSSIM-RCAN` (baseline) | 60 | `30.51 dB / 0.8423` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261210_144905.pth` |
| 7 | Task4 | `PI-sLSSIM (pi_calibrated)` | 5 | `30.13 dB / 0.8393` | `5.59 / 0.0342` | — | `Task4/PI_sLSSIM/pi_slssim_pi_calibrated_20261214_220203.pth` |
| 8 | Task4 | `PG-Bayes (pg_bayes_r1)` | 47 | `30.97 dB / 0.8531` | `6.16 / 0.0297` | `0.2332` | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_r1_20261215_135655.pth` |
| 9 | Task4 | `PG-Bayes (pg_bayes_full)` | 46 | `31.22 dB / 0.8712` | `6.11 / 0.0288` | `0.0778` | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_full_20261215_162144.pth` |
| 10 | Task4 | `PG-Bayes (pg_bayes_final)` | 12 | `31.22 dB / 0.8712` | `6.11 / 0.0288` | **`0.0557`** | `Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_final_20261215_183709.pth` |
| **11** | **Task4** | **`PG-Bayes (pg_bayes_full)`** | **50** | **`31.71 dB / 0.8882`** | **`6.11 / 0.0278`** | `0.0785` | **`Task4/PI_sLSSIM/pg_bayes_slssim_pg_bayes_full_20261215_192916.pth`** |
| 12 | Task3 | `DL-sLSSIM-RCAN` (untracked) | 40 | `30.01 dB / 0.8303` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth` |
| 13 | Task3 | `DL-sLSSIM-RCAN` (untracked) | 40 | `30.06 dB / 0.8325` | — | — | `Task3/DL_sLSSIM/slssim_rcan_20261216_124152.pth` |

### In-Progress / Partial / Not Yet Run
- **`Task4/PRD.md` features (`enable_bg_branch` & `--lambda-cv-sparse`):** Designed in `Task4/PRD.md`, **not yet implemented** in `pi_slssim_model.py`, `physics_priors.py`, or `4_PG_Bayes_Training.py`.
- **Deterministic 60-epoch `PI-sLSSIM` (`1_PI_sLSSIM_Training.py`):** All P0 bug fixes from `DIAGNOSIS_DARKENING_AND_ARTIFACTS.md` are in the codebase, but only a 5-epoch run (`run_id=7`, `30.13 dB`) exists in `sim_experiments.db`; a full 60-epoch deterministic run has not been executed yet.
- **Black-box Bayesian ablation (`--no-phys-uncer-guide --no-adaptive-hess`):** Supported in `4_PG_Bayes_Training.py`, not yet run/logged.
- **Phase 3A (`UnrolledProximalRefinement`, `proximal_steps > 0`) & Phase 3B (GT-free lab adaptation):** Hook exists (`proximal_steps=0` default); not yet trained or evaluated.

### Uncommitted Changes & Untracked Files (`git status -sb`)
- **Modified (4 files):**
  - `Task3/DL_sLSSIM/1_DL_sLSSIM_Training.py` & `2_DL_sLSSIM_Testing.py`: Changed plot `vmax` from `1.0` to `max(0.30, min(1.0, p99.9(gt) * 1.15))` for panels 1–3 (raw frame stays `1.0`) to match Task4 visualization scale.
  - `Task4/PI_sLSSIM/pi_slssim_model.py` (line 544): Raised default `bg_gate_tau` in `infer_mc_tiled_raised_cosine` from `0.008` to `0.016` (lightweight post-hoc soft background gate to damp faint cSGLD zero-point floor).
  - `db/sim_experiments.db`: Updated with `run_id` 12 & 13 (two 40-epoch Task3 runs).
- **Untracked (4 files):**
  - `Task4/PRD.md`, `Task4/AGENT_HANDOFF.md`.
  - `model/Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth` and `slssim_rcan_20261216_124152.pth` (~10 MB each).

---

## 4. Known Issues, Gotchas & Dead Ends

### Active Gotchas & Edge Cases
1. **Auto-Load Checkpoint Mismatch (`mtime` vs Best Metric):**
   - In `Task4/PI_sLSSIM/`, `find_latest_bayes_checkpoint` sorts by `mtime` descending → auto-loads `pg_bayes_full_20261215_192916.pth` (`run_id=11`, `31.71 dB`, `Calib-MAE=0.0785`), NOT `pg_bayes_final_20261215_183709.pth` (`run_id=10`, `31.22 dB`, `Calib-MAE=0.0557`) cited in `Task4/AGENT_HANDOFF.md` and `README.md`. Always pass `--ckpt` or `--variant-tag` explicitly when comparing variants.
   - In `Task3/DL_sLSSIM/`, the two untracked 40-epoch checkpoints (`30.01 / 30.06 dB`) are newer than the 60-epoch `30.51 dB` baseline (`slssim_rcan_20261210_144905.pth`). `2_DL_sLSSIM_Testing.py` auto-loads by `mtime` (picking the weaker 40-epoch weight), while `5_PG_Bayes_Stress_Eval.py`'s `find_best_task3_baseline` selects by highest `epochs` (`60`).
2. **Doc / Comment Drift:**
   - `README.md` still reports `31.22 dB` (`run_id=10`) rather than `31.71 dB` (`run_id=11`), and `Task4/PI_sLSSIM/pi_slssim_model.py` docstring on `PhysicsGuidedUncertaintyHead` says "3-channel observables" while the actual code (`nn.Conv2d(features + 5, ...)` and `compute_optical_uncertainty_observables`) uses **5 channels** (`[mu_pos, shot_proxy, fringe_vis, fwd_res, oob_hf_noise]`).
3. **Residual Background "Purple Haze" Under `inferno` Scaling:**
   - Because BioSR `CCPs` images are ~96.9% dark background (`gt < 0.005`) and `vmax` is scaled to `p99.9 * 1.15 ≈ 0.40`, tiny residual background values (`0.02–0.03`) cross the black-to-purple threshold of `inferno`. The current `bg_gate_tau=0.016` soft gate in `infer_mc_tiled_raised_cosine` is a post-hoc mitigation; `Task4/PRD.md` targets the root cause via $\hat{B}$ decoupling + $\text{CV}_{\text{alea}}$ sparsity.
4. **Windows `DataLoader` Multiprocessing & Line Endings:**
   - Keep `--num-workers 0` on Windows (default) to avoid spawn overhead/pickling issues with `@lru_cache`.
   - Git warns `LF will be replaced by CRLF` on several Python files; avoid mass reformatting diffs.
5. **No Automated Unit Test Suite:**
   - There is no `pytest` suite; verification relies on `py_compile`, `Venv_Check.py`, and targeted smoke/eval runs.

### Dead Ends & Falsified Hypotheses (DO NOT REPEAT — verified in `Task4/DIAGNOSIS_DARKENING_AND_ARTIFACTS.md`)
- **Do NOT add local patch `min-max` re-normalization in augmentations:** Previously inflated `max(raw)/max(gt)` from `0.78` to `1.44` and darkened foreground predictions by ~11%. Already removed.
- **Do NOT crop HR patches at arbitrary odd `(top, left)` then `round(top * 0.5)` for LR:** Caused `~1.08 px` misalignment on 75% of training patches (blurring hollow CCPs rings). Always keep the LR-integer + `2-LR-px Halo` crop in `PIsLSSIMPatchDataset`.
- **Do NOT use 90°/270° random rotations in SIM augmentation:** Breaks the 3-orientation SIM carrier channel ordering. Only H/V flips (incl. 180°) and intra-orientation 3-phase cyclic `np.roll` are physically valid.
- **Do NOT blame `bfloat16` for dark-region quantization:** Empirically falsified (`bf16` vs `fp32` MAE is `0.000206`). Keep `bfloat16` AMP.
- **Do NOT blame the 10th PSF channel for tile artifacts:** Zeroing channel 10 changes output by only `2.6e-5`. Tile-boundary shifts came from `CALayer`'s `AdaptiveAvgPool2d(1)` and are already mitigated by raised-cosine blending and `17×17` local high-pass in `PhysicsGuidedUncertaintyHead`.
- **Do NOT replace `cv2.INTER_CUBIC` worrying about negative-lobe clipping:** Zero negative pixels occur on BioSR (camera offset keeps min at `+0.0158`).

---

## 5. Environment, Run & Verification Commands

All commands run from repo root (`e:\YangYilang\study\SZU\Projects\ImageRevival`) in **PowerShell 5.1**. No environment variables or API keys are required.

```powershell
# 1. Install dependencies (only if recreating .venv)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Environment & CUDA sanity check
.\.venv\Scripts\python.exe Venv_Check.py

# 3. Syntax verification (mandatory before committing)
.\.venv\Scripts\python.exe -m py_compile Task4\physics_priors.py Task4\optical_metrics.py Task4\PI_sLSSIM\pi_slssim_model.py Task4\PI_sLSSIM\1_PI_sLSSIM_Training.py Task4\PI_sLSSIM\4_PG_Bayes_Training.py Task4\PI_sLSSIM\5_PG_Bayes_Stress_Eval.py

# 4. Prepare/refresh Task4 datasets & 4 stress splits (zero-copy NTFS hardlinks from Task3)
.\.venv\Scripts\python.exe Task4\prepare_task4_dataset.py

# 5. Train PG-Bayes-sLSSIM (Phase 2.5: Step1 20ep + Step2 DeT 15ep + Step3 cSGLD 15ep, K=5)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\4_PG_Bayes_Training.py --variant-tag pg_bayes_full

# 6. Evaluate PG-Bayes across all 5 splits + confocal KIC hallucination test (vs Task3 60-ep baseline)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\5_PG_Bayes_Stress_Eval.py --ckpt model\Task4\PI_sLSSIM\pg_bayes_slssim_pg_bayes_full_20261215_192916.pth

# 7. Deterministic Task4 60-epoch training & ablation eval (optional)
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\1_PI_sLSSIM_Training.py --epochs 60 --variant-tag pi_full
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\3_Ablation_And_Stress_Eval.py

# 8. Inspect SQLite experiment logs
.\.venv\Scripts\python.exe db\sim_experiment_db.py
.\.venv\Scripts\python.exe db\experiment_db.py
```

---

## 6. Immediate Next Steps (P0 / P1 / P2)

### P0 — Clean Up Working Tree & Benchmark Latest Checkpoint (`run_id=11`)
1. **Verify `run_id=11` vs `run_id=10` on all 5 stress splits + `val_confocal_kic`:**
   - Run `5_PG_Bayes_Stress_Eval.py` on `pg_bayes_slssim_pg_bayes_full_20261215_192916.pth` (with current `bg_gate_tau=0.016`) and confirm whether it dominates `pg_bayes_final_20261215_183709.pth` on stress splits (`mie_scattering`, `zernike_aberration`, `snr_very_low`) and KIC ratio, not just clean `val`.
2. **Decide fate of uncommitted changes & untracked files:**
   - Review and commit (or revert) the `vmax` display edits in `Task3/DL_sLSSIM/{1_DL_sLSSIM_Training.py, 2_DL_sLSSIM_Testing.py}`, the `bg_gate_tau=0.016` change in `Task4/PI_sLSSIM/pi_slssim_model.py`, and `db/sim_experiments.db`.
   - Decide whether to keep or delete the two untracked 40-epoch Task3 weights (`model/Task3/DL_sLSSIM/slssim_rcan_20261215_215433.pth`, `slssim_rcan_20261216_124152.pth`) so they don't shadow the 60-epoch `30.51 dB` baseline on `mtime` auto-load.
   - **Acceptance criteria:** Clean `git status`, `README.md` metrics synced with the chosen best checkpoint, and `py_compile` exits `0`.

### P1 — Implement `Task4/PRD.md` ($\hat{B}$ Background Decoupling + $\text{CV}_{\text{alea}}$ Sparsity Gating)
- **Files to edit:**
  1. `Task4/PI_sLSSIM/pi_slssim_model.py`:
     - Add `enable_bg_branch: bool = False` to `PIDLsLSSIM_RCAN.__init__` and attach a lightweight smooth background branch (`AvgPool2d(16)` → `2 × Conv2d(3×3) + ReLU` → bilinear upsample → `B_hat >= 0`).
     - Thread optional `bg_hat` into `PhysicsGuidedUncertaintyHead` so forward residual becomes $R_{\text{fwd}} = |(\hat{S} * h_{\text{PSF}}) + \hat{B} - \bar{I}_{\text{raw}}|$.
  2. `Task4/physics_priors.py`:
     - Update `compute_optical_uncertainty_observables` and `ForwardConfocalConsistencyLoss` to accept optional `bg_hat: torch.Tensor | None = None`.
     - Add `compute_cv_sparsity_loss(mu_pred, log_var, eps=1e-2, max_w=10.0)` implementing $\mathcal{L}_{\text{CV-Sparse}}$.
  3. `Task4/PI_sLSSIM/4_PG_Bayes_Training.py` & `5_PG_Bayes_Stress_Eval.py`:
     - Add `--enable-bg-branch` and `--lambda-cv-sparse` CLI flags (defaults `False` / `0.0` for 100% backward compatibility) and serialize `enable_bg_branch` into checkpoint metadata.
- **Acceptance criteria:**
  - Existing checkpoints load with zero key errors when `enable_bg_branch=False`.
  - CPU smoke check verifies $\hat{B}$ smoothness and valid gradients; GPU eval via `5_PG_Bayes_Stress_Eval.py` reduces background `V_perp` / visible fog without degrading `val` PSNR (`>= 31.2 dB`), `FWHM`, or `Calib-MAE`.

### P2 — Ablations & Phase 3B (GT-Free Lab Adaptation)
- Run black-box Bayesian ablation (`4_PG_Bayes_Training.py --no-phys-uncer-guide --no-adaptive-hess --variant-tag bayes_blackbox`) and deterministic 60-epoch `1_PI_sLSSIM_Training.py --epochs 60 --variant-tag pi_full` if needed for paper/report tables.
- **[Untested / Design-only]** Phase 3B: Implement GT-free self-supervised adaptation using heteroscedastic Poisson–Gaussian NLL + conjugate sideband symmetry from `Articles/Methods/PG_self-supervised_SIM.pdf`.

---

## 7. Guardrails & Conventions (Strict — from `AGENTS.md`)

- **Shell & Python:** Always use PowerShell 5.1 syntax (`;` + `$LASTEXITCODE`, never `&&` or `rm -rf`). Always run `.venv\Scripts\python.exe`; never install packages globally.
- **Dynamic Paths Only:** Resolve `PROJECT_ROOT` via `Path(__file__).resolve()`; never hardcode absolute paths.
- **No Root Clutter:** Never create root `input/`, `data/`, `weights/`, `checkpoints/`, `results/`, or scratch scripts. Never save `.pth` files, dataset images, or plots inside `Task1/`, `Task2/`, `Task3/`, or `Task4/`.
- **Strict Data/Model/Output Isolation:**
  - `TaskN/` scripts must read **only** from `datasets/TaskN/`.
  - Save checkpoints **only** to `model/Task<N>/<ModelName>/<algorithm_tag>_YYYYMMDD_HHMMSS.pth` as self-describing dicts (never overwrite existing weights).
  - Save **only** comparison plots (`*_comparison.png`) and `training_loss_curve.png` to `output/Task<N>/...` (never batch-save individual predictions or raw stacks). Always call `matplotlib.use("Agg")` before `pyplot` and `plt.close(fig)` after `savefig`.
- **Backward Compatibility:** Do **not** break `PIDLsLSSIM_RCAN` `state_dict` compatibility with existing Task3/Task4 `.pth` checkpoints—any new module (e.g., $\hat{B}$ branch, `proximal_blocks`) must default to disabled (`False` / `0`).
- **Doc & DB Sync:** Log all Task3/Task4 training runs via `db/sim_experiment_db.py`, and keep `README.md`, `.gitignore`, and `AGENTS.md` updated whenever directory structure or datasets change.
