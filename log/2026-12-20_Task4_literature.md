# Task4 文献查新｜测量可靠性怎样进入 SIM 重建训练？

2026-12-20 · C11 多种子复验启动时的研究备忘 · [v1.0 实验依据](2026-12-20_Task4_v1.md)

## 给课题组的结论

**建议把论文问题收窄到“在固定块级权重和网络推理结构的前提下，局部调制信息能否提供超出亮度逆方差的有效监督？”** 首先比较 PG-SIM、SIMcheck 与噪声建模文献。可微正演、泊松–高斯保真、调制对噪声的比值和梯度调节都有先例。当前证据不足以声称首创，也没有证明新指标可以提升分辨率。

最容易混淆的是三种量。传感器噪声描述读数波动，调制质量描述条纹相对噪声的强弱，输出不确定度描述重建预测的不确定程度。高调制区域仍可能存在光学模型失配。需要实验证明每个量与重建收益的关系。

## 查新范围

按题名和关键词检索公开论文、出版社页面、PubMed、arXiv 与 NeurIPS 论文集。核心检索式包括下列组合，按与本项目的相关性筛选原始工作。

- structured illumination microscopy + physics guided + self supervised + forward model + data fidelity
- structured illumination microscopy + accurate noise modeling + Bayesian + uncertainty
- SIM + local modulation contrast to noise ratio + MCNR + adaptive weighting + reconstruction
- physics informed + gradient pathologies + adaptive weights，以及 gradient surgery + multitask

这是定向查新。部分条目只能核对摘要、出版方亮点或可见方法段落，未对所有全文和补充材料逐式核查，未完成引文网络穷举。下表中没有列出的设计不能推断为原论文未采用。原文标题或短名均链接原始来源。

## 一、最接近的四项工作

|优先级与文献|原工作能确认的内容|对本课题的约束与建议|
|---|---|---|
|1 · Wu 等，[Physics-guided self-supervised reconstruction for structured illumination microscopy](https://doi.org/10.1016/j.optlaseng.2026.109850)，Optics and Lasers in Engineering，2026｜[出版页](https://www.sciencedirect.com/science/article/pii/S014381662600254X)|PG-SIM 将可微 SIM 正演用于自监督重建，结合测量域泊松–高斯保真和频域一致性，区分 3、6、9 帧协议。|与 Run 84 重叠最大。本项目用监督 L1 加相位交流分量残差。精读时首先核对其方差由实测值还是预测值估计、是否去直流、是否分方向归一化、有无局部调制门控。九帧比较要对齐采集协议与监督信息。|
|2 · Ball 等，[SIMcheck](https://doi.org/10.1038/srep15915)，Scientific Reports，2015｜[原始数据检查说明](https://www.micron.ox.ac.uk/software/SIMcheck/raw_data_checks.html)|MCNR 已把照明调制强度与噪声联系起来，可用于质量图及辅助选择 Wiener 参数。|不能把调制信噪比本身作为新指标。先实现可核对的参考估计，与本项目三相估计分开命名。不能直接搬用 OMX 的经验阈值。|
|3 · [Approaching maximum resolution in structured illumination microscopy via accurate noise modeling](https://www.nature.com/articles/s44303-024-00066-8)|针对视场内不均匀信噪比，贝叶斯 SIM 显式考虑光子发射与相机电子噪声。|逆方差加权有明确统计学先例。项目的经验方差曲线只是一种近似，不能称作完整的泊松–高斯似然或后验推断。|
|4 · [Structured illumination microscopy with noise-controlled image reconstructions](https://doi.org/10.1038/s41592-021-01167-7)，Nature Methods，2021|研究噪声传播与结构化伪影，提出 true-Wiener 和 flat-noise SIM。|建议补充背景噪声功率谱和条纹伪影评估。空间域的像素误差均值不能反映所有频域伪影。|

## 二、方法路线与适用边界

|文献|方法与对照价值|
|---|---|
|Du 等，[Deep-learning-assisted scattering structured-illumination confocal microscopy for industrial super-resolution imaging](https://pubmed.ncbi.nlm.nih.gov/42271834/)，Optics Express，2026|导师工作面向工业散射成像。Run 17 是迁移到 BioSR 的同条件实现。报告结果时应明确数据域、输入与标签差别。|
|Qiao 等，[Evaluation and development of deep neural networks for image super-resolution in optical microscopy](https://pubmed.ncbi.nlm.nih.gov/33479522/)，Nature Methods，2021|BioSR 与频域学习的来源。优先选择可用相同裁剪、测试细胞与参考图像重训的深度学习基线，历史 Task3 分数不可直接并表。|
|[Untrained, physics-informed neural networks for structured illumination microscopy](https://pubmed.ncbi.nlm.nih.gov/36859981/)，2023|已有无需配对训练数据的前向模型与神经网络组合。与项目比较时区分单样本优化开销和预训练网络推理成本。|
|[Physics-guided reinforcement learning for structured illumination microscopy](https://www.nature.com/articles/s42005-026-02692-7)，Communications Physics，2026|RL-SIM 通过可微正演与策略学习调整训练阶段的照明参数。需要区分照明参数优化与对固定实测帧重分配损失权重。|
|[Bayesian deep-learning structured illumination microscopy enables reliable super-resolution imaging with uncertainty quantification](https://pubmed.ncbi.nlm.nih.gov/40447610/)，Nature Communications，2025|BayesDL-SIM 量化超分辨重建不确定度。本项目的测量质量图没有经过输出概率校准，避免把它直接称为预测置信度。|
|[High-fidelity structured illumination microscopy by point-spread-function engineering](https://www.nature.com/articles/s41377-021-00513-w)，Light: Science & Applications，2021|HiFi-SIM 提供经典高保真重建对照。比较时检查像素尺度、参数估计与伪影，保留对应线剖面。|
|Wang 等，[Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks](https://doi.org/10.1137/20M1318043)，SIAM Journal on Scientific Computing|不同损失项梯度失衡与基于梯度统计的调权已有研究。其 PDE 场景与实测 SIM 不同，迁移效果需要验证。|
|Yu 等，[Gradient Surgery for Multi-Task Learning](https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)，NeurIPS，2020|PCGrad 处理方向冲突。C10-4 只计算了余弦，未实施梯度投影。负余弦可作局部诊断，单独使用不足以判定某块物理约束有害。|

## 三、依据现有结果收窄研究假设

[原始结果](2026-12-20_Task4_C10.md) 来自 seed 42。Run 84 只在训练阶段使用标定光学正演、三相去直流和逐方向逐像素逆方差加权，物理项系数 0.001。高信号微管留出组的条纹解释率 31.73% 是校准指标。常规 PSNR 相对 Run 17 提高 0.0776 dB，FWHM 增宽约 0.031 px，尚无整体分辨率提升证据。

- Run 93 保留块均值并打乱局部位置，极低信噪比相对 84 下降 0.3713 dB。Run 85 与 88 在另一种归一化下没有表现出相同的常规优势。优先验证位置和尺度之间的交互。
- Run 89 到 90 加强物理损失，常规与低信噪比的变化方向相反。这是不同训练配置在压力集上的表现，不能直接推出测试时应调节 λ。
- 08 档微管出现负余弦的比例为 19/47，CCPs 为 3/46。冻结模型的梯度诊断不能证明训练过程中的因果关系。

## 四、C11 复验方案与进入 C12 的条件

复用 42，新增 123 和 2026，每个种子按下表从头训练。每组 RCAN 训练 60 轮，每轮 512 块，128 px、batch 8。BioSR 训练为 93 个细胞各三档，验证为另外 16 个细胞的 04 档。四种压力集复用同一批验证细胞。

|配对问题|seed 42 对照|关注指标|
|---|---|---|
|监督基线能否稳定改善|17 L1 vs 84 c7noise|常规 PSNR、SSIM 和 FWHM|
|空间位置有无额外价值|84 vs 92 c10block、93 c10shuffle|常规及极低信噪比，分 CCPs、微管|
|约束强度是否产生权衡|89 c8half vs 90 c8double|常规、低和极低信噪比的方向一致性|

每个种子先核对初始化、采样摘要和评测样本，再计算逐细胞差值。展示每个种子和三种子的均值、标准差，不把重复细胞当成独立样本。若收益只出现在 seed 42，优先调查训练不稳定性。跨种子重复仍需单独保留未参与选型的数据。

运行入口为 [run_c11.py](../Task4/PI_sLSSIM/run_c11.py)。从仓库根目录执行以下命令，已有完整常规评测及权重的变体会跳过训练。不要与正在运行的队列重复启动。新 Run ID 以[实验库](../db/sim_experiments.db)为准。

```powershell
.\.venv\Scripts\python.exe Task4\PI_sLSSIM\run_c11.py
```

## 五、C12 候选设计（未实现、未验证）

保留 84 的逆方差权重 w，在方向内引入局部调制质量 q。令 g(q) 为带正下限的门控，在与原始权重相同的有效裁剪区内逐块计算下式。

$$
w'_i=w_i g(q_i)\frac{\sum_j w_j}{\sum_j w_jg(q_j)}.
$$

这是项目候选设计。正下限保证分母非零，权重和保持不变。它仍会改变残差与参数梯度的分布，需记录梯度范数。先在训练集上验证调制估计能否在控制亮度后区分可靠测量，避免以同一噪声实现同时定义权重与验证目标。

最低限度的消融包括原始逆方差、仅亮度门控、调制门控、相同门控空间打乱。保留光学模型和推理结构，记录弱结构、背景、微管连续性、伪影和额外训练开销。若打乱后结果不变，应撤回局部调制带来收益的解释。正式投稿前还需逐式复核 PG-SIM 和 SIMcheck，补充独立测试及同协议外部对照。

## 六、补查与创新性判定（2026-12-20）

补查 local modulation contrast、MCNR weighting map、spatially varying regularization、measurement consistency 和 adaptive loss。新增 Soubies 等的 [FlexSIM 原文](https://bigwww.epfl.ch/publications/soubies2401.pdf)，其研究已涉及照明非均匀性与图案参数估计。应区分在正演中校正照明与在训练目标中重分配残差权重。另可从[重建算法综述](https://www.nature.com/articles/s41377-023-01204-4)反查早期工作。

写论文前逐项记录最接近论文的公式号、权重输入、作用域、归一化和监督方式。未核实的细节标为未知。若存在等价的物理损失，不把更换网络、变量名或数据集当作方法创新。若只剩加权机制的条件性发现，则先验证跨种子、跨结构和独立数据的可重复性，再决定是否以机制研究投稿。C11 只能验证稳定性，不能证明新颖性。
