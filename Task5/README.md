# Task5 · 外部对照隔离区

本地仓库放在 external/，不纳入主仓版本管理。所有路径相对于 ImageRevival 根，使用项目 .venv。源权重只读，不能替换为同名随机网络。

| 仓库 | 检出提交 | 用途 |
|---|---|---|
| [DART-SIM](https://github.com/sakuralove1/DART-SIM) | 592689f7952607a54e0359e6565f1e78f69d3859 | Python 网络和 modles/ 下三份权重 |
| [einops](https://github.com/arogozhnikov/einops) | ad2c8d67d08cbebb45e1aff2be21dc88635fc695 | v0.8.1，局部导入 |
| [HIFI-SIM](https://github.com/BenSmithLight/HIFI-SIM) | 687c2b528a893e85bfd561e623d7359ef199d62c | MATLAB 批处理移植版，非作者原仓 |

在 external/ 下按表中大小写 clone 并 checkout 对应提交。DART-SIM 只需 Python、JSON、modles/*.pth、许可证和文档，HiFi 只需 .m 和文档。第三方软件、数据和权重分别遵循上游许可。

- dart_adapter.py 使用原网络和三路权重，torch.load(weights_only=True) 严格加载。使用本项目从全视野估计的参数，以 LR 像素为单位，使用相位中心变换和对称 PR-PPF，256 LR 逐块推理。网络输出仅用于相关性分析。原 SIR 绑定为 CPython 3.8/3.10，当前 Python 3.13，未调用二进制。训练视野未知，禁止作无泄漏复现声明。
- c35_hifi.m 是 C35 MATLAB 桥接。仅在上述固定版本运行。读取源函数的参数设置和重建段，跳过保存图像的部分，直接计算相关。hifi_compat/phase.m 只支持复数标量。保留脚本默认 NA=1.49、波长 525 nm、像素 65 nm，未按数据集拟合。该设定不是仪器实测。
- pca_adapter.py 为参照 [Qian et al.](https://doi.org/10.1186/s43593-022-00035-x) 的 9×9 掩膜、一阶复频谱 SVD 和相位斜率适配，不能称为官方 PCA-SIM 复现。
- Task4/PI_sLSSIM/audit_c35_dart.py 和 audit_c35_estimation.py 提供数据与仿真接口。MATLAB 入口在根目录执行 `matlab -batch "addpath('Task5'); c35_hifi"`。
