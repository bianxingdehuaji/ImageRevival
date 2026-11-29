# 3.2 PyTorch 最小训练闭环（文档原版极简闭环复现）
# 演示基于 3 层卷积的超分辨率网络模型 (SimpleSRCNN 风格)，
# 按 PyTorch 深度学习训练核心 5 步流程完成最小训练与推理闭环。

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# =========================================================================
# Step 2: 搭建模型骨架 (Model Architecture with nn.Module)
# 搭建极简 3 层超分网络，保持特征图高宽尺寸不变 (Padding=1, Stride=1)
# =========================================================================
class SimpleSRCNN(nn.Module):
    def __init__(self):
        super(SimpleSRCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)   # 特征提取层
        self.relu = nn.ReLU()                                    # 非线性激活层
        self.conv2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)  # 非线性映射层
        self.conv3 = nn.Conv2d(32, 3, kernel_size=3, padding=1)   # 高清重建输出层

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        out = self.conv3(x)
        return out


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备: {device}")

    # =====================================================================
    # Step 1: 数据张量准备 (Data & Tensor Preparation)
    # 模拟构建 16 张 3 Channel、64x64 分辨率的训练数据张量 [Batch, C, H, W]，
    # 像素值归一化至 [0, 1]
    # =====================================================================
    lr_images = torch.rand(16, 3, 64, 64)  # 输入低质量图像 (Low-Resolution)
    hr_images = torch.rand(16, 3, 64, 64)  # 目标高质量真值 (High-Resolution / Ground Truth)
    dataset = TensorDataset(lr_images, hr_images)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = SimpleSRCNN().to(device)

    # =====================================================================
    # Step 3: 损失函数与优化器准备 (Loss & Optimizer Setup)
    # 选择评估重建误差的 MSE Loss 和负责调整权重的 Adam 优化器
    # =====================================================================
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # =====================================================================
    # Step 4: 核心训练循环 (Core Training Loop Execution)
    # 逐 Batch 执行：前向传播 -> 计算 Loss -> 清空梯度 -> 反向传播 -> 更新参数
    # =====================================================================
    model.train()
    num_epochs = 5
    pbar = tqdm(range(num_epochs), desc="Training", unit="epoch")
    for epoch in pbar:
        running_loss = 0.0
        for lr_batch, hr_batch in dataloader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)

            # 1. 前向传播：网络推理生成预测图
            preds = model(lr_batch)
            # 2. 计算损失：比对预测图与真实高清图差异
            loss = criterion(preds, hr_batch)
            # 3. 清空梯度：防止历史累加
            optimizer.zero_grad()
            # 4. 反向传播：链式求导计算梯度
            loss.backward()
            # 5. 更新参数：优化器依据梯度调整权重
            optimizer.step()

            running_loss += loss.item()
        avg_loss = running_loss / len(dataloader)
        pbar.set_postfix(loss=f"{avg_loss:.6f}")

    # =====================================================================
    # Step 5: 验证与评估 (Validation & Evaluation)
    # 禁用梯度计算 (torch.no_grad)，对测试图像进行推理重建
    # =====================================================================
    model.eval()
    with torch.no_grad():
        test_lr = torch.rand(1, 3, 64, 64, device=device)
        sr_output = model(test_lr)
        print(f"推理成功，输出重建张量尺寸为: {tuple(sr_output.shape)}")


if __name__ == "__main__":
    main()
