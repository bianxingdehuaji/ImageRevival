# 模型权重目录说明 (`model/`)

为避免大体积二进制文件导致 Git 仓库膨胀，所有 `.pth` 检查点文件均已由根目录 `.gitignore` 忽略，不在远端代码库中直接存放二进制权重。

## 目录结构约定

```text
model/
├── Task2/                # SRCNN / DnCNN / RCAN / SRGAN 检查点
├── Task3/                # DFCAN_SIM / DL_sLSSIM 检查点
└── Task4/                # PI_sLSSIM 带时间戳与完整超参元数据的自描述检查点
```

- **命名约定**：`model/Task<N>/<ModelName>/<variant>_YYYYMMDD_HHMMSS.pth`。
- **自描述元数据**：`Task3/DL_sLSSIM` 与 `Task4/PI_sLSSIM` 生成的检查点均为自描述字典，包含 `model_state_dict`、训练超参数（`scale`、`lr`、`epochs`、`num_frames`）与确定性哈希指纹，并与 `db/sim_experiments.db` 中的 `ckpt_path` 一一对应。
- **自动加载与手动覆盖**：各测试/评估脚本默认按修改时间自动加载对应子目录下最新的同配置权重，同时支持通过 `--ckpt <path>` 显式指定任意历史检查点。
