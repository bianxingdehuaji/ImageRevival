# ImageRevival · C25-2 执行交接（独立交叉审查修订后）

你现在是 ImageRevival 的 Builder / 研究实验工程师。请用中文协作，目标是把 C25-1 从“单 seed 正信号”推进为可审计、可复现、能经受审稿的结论，而不是替已有突破叙事辩护。

> **授权说明：** 本交接默认允许先做审查修订、只读复算和 C25-2 预注册。**只有用户交付本 Prompt 时明确表示“授权 C25-2 训练/启动新 seed”后，才可进入第 3 阶段启动新训练。** 若用户未明确授权，请完成第 1、2 阶段后停下汇报，不得自行开训。

## 0. 必须先读、必须接受的前置结论

先读：

- [AGENTS.md](AGENTS.md)、[HANDOVER.md](HANDOVER.md) 顶部；
- [C24 & C25-1 独立交叉审查报告](log/2026-12-22_Task4_cross_exam_C24_C25.md)；
- [C25-1 原型报告](log/2026-12-22_Task4_C25.md)、[C25 协议](log/2026-12-22_Task4_C25_protocol.md)、[C24 报告](log/2026-12-22_Task4_C24.md) 与 [C24 完整字段表](log/2026-12-22_Task4_C24_fields.md)；
- [c25_demod_stem.py](Task4/PI_sLSSIM/c25_demod_stem.py)、[train_eval_c25.py](Task4/PI_sLSSIM/train_eval_c25.py)、[audit_c25_cross_exam.py](Task4/PI_sLSSIM/audit_c25_cross_exam.py)、[report_c25_cross_exam.py](Task4/PI_sLSSIM/report_c25_cross_exam.py)；
- [C24-4 审计脚本](Task4/PI_sLSSIM/audit_c24_4_causal_pairs.py)、[C24-5 审计脚本](Task4/PI_sLSSIM/audit_c24_5_network_trace.py)、[C24 汇总脚本](Task4/PI_sLSSIM/report_c24_summary.py)。

以独立审查为当前基线，**不得继续沿用“1.136 dB 通用突破”“微管突破”“99% 以上物理增益”等表述**：

- `Run 125` 的 `31.980 dB / 0.8842` 独立重跑属实，且 9 个 Run 的 SHA256 与 16/16 逐视野样本已核对；但增益的 `92.8%` 来自 CCPs，微管只有 `+0.164 dB`（CI 跨 0，5/8 视野上升）。
- `≤6 px` 的 `11` 个新命中只在 `Cell_048`（6）和 `Cell_054`（5）；`Cell_048` 同时 PSNR 掉 `1.91 dB` 并贡献 `7/8` 个单峰误拆。“微管总体突破”不成立。
- 冻结输入消融显示：通道 `3..5`（移频实部边带）置零导致 PSNR 掉 `0.742 dB`（相对 `Run 17` 的 `+1.136` 的 **65.3%**），`≤6 px` 命中 `11→0`；符号取反、120° 错相、空间打乱也会崩塌。**移频高频 AC 有真实因果贡献。**
- 但 `hf_zero` 仍有 `31.238 dB`（较 `Run 17 +0.394 dB`，约 34.7% 残留，来自 DC + 相位无关包络 + 重训）；包络置零更崩到 `29.081 dB`。通道强耦合，**不能把剩余 35% 简单称为“纯工程”，也不能做可加分账**。
- `Run 125` 的 DB 元数据写错（`scale=2, lr=0.0`），checkpoint 缺 `training_args/initial_sha256/batches_sha256`；C25 报告表混用了 `Run 17` 单 seed 与三 seed 平均子集指标；C24-4/C25 的 `abs(hash(cond_name))` 让精确噪声结果跨进程不复现；C24 Family B2 当前脚本不可重建。
- 外测 BioTISR 10 视野诊断：默认 BioSR 载频使 `30/30` 个方向 gate=`0`（“失败关闭”，不崩溃），PSNR 仅 `17.969` vs `Run 17 17.933`；即便给外部中位载频也只有 `14/30` 门打开、`18.056 dB`。当前没有外部泛化证据；C25-2 必须做全 54 去重视野。

**核心原则：先修正可审计性，再预注册，再训练；不因新的 seed 不漂亮而改终点、换过滤、只挑好视野。**

## 1. 阶段 A：先修记录，禁止静默改历史（不需要训练）

1. 运行现有只读核验，确认 9 个 Run 哈希、16/16 样本、`Run 125` 元数据异常仍存在：

   ```powershell
   $py = '.\.venv\Scripts\python.exe'
   & $py Task4/PI_sLSSIM/audit_c25_cross_exam.py meta
   & $py Task4/PI_sLSSIM/audit_c25_cross_exam.py head-drift
   ```

2. **不得覆盖旧报告、旧权重或历史评价定义。** 新建 `log/2026-12-22_Task4_C25_1_errata.md`（若跨日则用新日期文件名），至少记录：
   - `Run 125` 的真正 `scale=1, lr=1e-4, num_frames=9`，以及 DB 写成 `scale=2, lr=0.0` 的原因；
   - C25 报告 Full9 行的口径混用与更正后的 Run17 实际 CCP/微管数值；
   - C24-4/C25 的字符串 hash seed 缺陷，改用什么稳定条件索引；
   - C24 Family B2 当前脚本无法重建的事实。
3. 对 `db/sim_experiments.db` 采用**可追溯追加**而不是静默 `UPDATE/DELETE` 历史行：优先新增一个 `sim_run_corrections` 表（保存 `run_id/field/original_value/corrected_value/reason/evidence_script`），或在无法扩表时保留原行并新增一份明确标注“correction”的日志；同时把只读查询改成能读到更正。**不要改 Run 125 的权重或已保存指标。**
4. 修正源码，保证未来不再复现同一记录 bug：
   - `train_eval_c25.py` 调用 `log_sim_run` 时显式传 `scale=1, lr=1e-4, num_frames=9, epochs=60`；checkpoint 保存完整 `training_args`、`initial_sha256`、每批/每 epoch 摘要、`loss_weights`；
   - `audit_c24_4_causal_pairs.py` 与 `train_eval_c25.py` 的噪声 seed 改成稳定索引/CRC，不再用进程加盐的 `hash(str)`；记录等价确定性 hash；
   - 若保留 C24-4 Family B2 结论，补回其构造器并重新生成可复现 JSON；否则在新 errata 中明确标注 B2 撤回，不应继续引用其数值。
5. 复跑独立审查脚本至少确认：`normal` 与 DB PSNR/SSIM 一致；修正种子后的噪声 realization 可跨进程确定性复现；不启动训练。新改动加语法检查。

## 2. 阶段 B：C25-2 预注册（必须在看任何新 seed 结果前完成）

新建 `log/YYYY-MM-DD_Task4_C25_2_protocol.md`，写清问题、假设、对照、指标、停止/失败条件，并记录文件 SHA256。至少包含：

1. **主确认问题与终点：**
   - 主模型 `BlindDemodGatedStem + 同构 RCAN` 在 `seed=42,123,2026` 的配对复现；
   - 预先指定**主终点**（建议全图 PSNR 或全图 PSNR+微管 `≤6 px` 联合，必须现在固定）；
   - 同时必须分别报告 CCPs / 微管，不允许只报合并均值；
   - 报告每个 seed、每个视野的配对 ΔPSNR/ΔSSIM、频带相关、双峰命中、`≤6 px` 命中、单峰误拆；并给视野聚类/层次 bootstrap CI 与留一视野结果，明确 `Cell_048/054` 的贡献。
2. **公平训练对照（关键）：**
   - `Run 17/94/100`（Full9）与 `Run 122/123/124`（DC3）已有，必须首先同 seed 配对复用；
   - 不能只把 `Run 125` 与旧 LR+Halo baseline 比，还要新增 **同 HR 裁剪/同采样流/同初值**的对照；C25 已经去掉循环相位增强、在已上采 HR 特征上任意奇偶裁剪，这些差异必须纳入对照或明确承认不可归因；
   - 重训练对照至少覆盖：`full stem`、`no-HF`（通道 `3..5` 训练时始终置零，不是只在推理时置零）、`no-envelope`（`6..8` 始终置零）、`no-gate`（`g=1` 始终不强门控），并在同一数据流/同初值下比较；条件允许时加 `Full9_HR`/`DC3_HR` 同管线重训。
   - 所有消融必须先 seed 42 预注册，若主模型三 seed 成立再扩展；禁止“在推理时把通道置零”冒充重训练组件消融。
3. **数据与评测纪律：**
   - 继续只用 `datasets/Task4/{train,val}` 与已公开 `external_biotisr`；不得把 val/external 用作训练、载频拟合或 gate 阈值调参；
   - 外部 BioTISR 报告全部 54 个去重视野（`Cell_054` 与 `049` 重复，需说明），分别报告默认 BioSR carrier 与外部开发集或 raw-only 估计的 `Q`；**不能把外部 GT 用来挑载频或改 gate**；
   - 预注册前明确 `val_stress` 是否只做描述性压力测试、不作为外部主证据；BioTISR `level_02` 与 BioSR `level_04` 的 SNR 不等价，需按原始物理量/AC SNR 解释，不能只按档位名比较；
   - 若 gate 在外部全关，必须如实写“未触发/失败”，不得写“泛化成功”。
4. **停止/否证条件（先写死）：**
   - 若新 seeds 的主增益多数为负、或三 seed 平均相对同 seed Full9 的 95% 聚类 CI 含 0，则撤销“稳健 +1 dB 突破”，只保留单 seed 观察；
   - 若重训练 `no-HF` 后主要增益仍在，则“移频高频是核心”不成立；若 `no-gate` 不下滑，则“门控必要性”不成立；
   - 若外部 54 视野仍 gate 全关/无实质收益，不投入调参追分，只写适用范围与负结果；
   - 任何看到结果后才新增的对照/换指标，必须标为 post-hoc，不得混入 confirmatory primary。
5. 在协议中写清计算预算与训练矩阵（哪些 seed 先跑、失败则停），避免无边界地全量重训。

## 3. 阶段 C：执行 C25-2（只有用户明确授权训练后）

1. 先做**不训练**的基线复评：`Run 125` on `val`（16）、`val_stress`、C24-4（known/完全盲默认两种入口）、BioTISR 全 54（默认 carrier 与 raw-only/外部 Q）。保留所有逐视野/逐场景表。
2. 训练 `seed=123, 2026` 主模型；每轮日志、恢复状态、checkpoint 保存完整元数据；生成新 Run ID，不覆盖 `Run 125`。
3. 按预注册完成真正的重训练组件消融；先 seed 42，达到预算/门禁后再扩展，不得半途换种子集。
4. 每个新模型都运行：BioSR val 全量逐视野、val_stress、C24-4 全场景、全量外部 54 去重视野；至少保存 JSON 中间结果和拼接比较图（`output/` 下），不保存批量单图。
5. 用统一统计脚本报告：
   - 三种子均值/逐 seed/逐视野；种子方差 vs 方法效应；
   - CCPs、微管分别报告；微管 `≤6 px` 命中与 FP 同表；`Cell_048/054` 的留一影响；
   - 外部 PSNR/SSIM 及 gate 均值/开率、`known carrier` 与默认盲 carrier 的差；
   - 所有负结果、未运行项、资源限制。

## 4. 成功与停止的门槛（不得事后改写）

**只有同时通过主确认与关键消融，才可把 C25-2 写成“方法成立”：**

- 主增益在三个 seed 上方向一致或在预注册的层次 CI 下显著，且不是仅由 CCP/单张微管驱动；
- **重训练 `no-HF` 必须失去主要收益**，证明移频 AC 贡献不是仅由 DC/envelope/训练工程带来；
- 重训练 `no-gate`/`no-envelope` 的结果必须能支持或否证对应组件声称；若组件不必要，就删掉“门控/包络必要”的叙事；
- 外测若仍失败，可以保留方法论文但必须收缩“通用/跨显微镜”主张；不得把“不崩溃”写成“外测成功”。

若上述不成立：写**明确负结果报告**并停止 C25 主线；不要继续换损失、换后处理、挑视野或增加未预注册的 seed 直到出正号。

## 5. 交付物

- 新增或更新的：C25-1 errata、C25-2 预注册、C25-2 结果报告、必要逐视野 CSV/JSON 摘要、新脚本、拼接比较图；
- 新训练的完整 checkpoint（自描述、带完整 `training_args`/哈希）、新 `run_id` 的完整逐样本指标、更新后的 `log/README.md` 与 `HANDOVER.md` 顶部；
- **不覆盖历史报告、历史权重、历史 DB 行或 `Run 125` 原结论**；新增条目须链接旧结论并明确哪些被修正、哪些被推翻；
- 最终中文总结必须回答：三 seed 是否复现？真实物理增益占多少、训练/工程差异占多少？外部是否泛化？C25-2 是否达到进入论文写作的门槛？还有哪些未做？

请直接开始阶段 A；阶段 B 完成后，若未收到明确训练授权就停在那里并交付预注册与修订清单。不要启动未经授权的训练，不要为既有结论辩护。
