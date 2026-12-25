# Task1 · 传统图像去噪与插值锐化基线

本模块实现经典空域滤波去噪与插值锐化基线，读取 `datasets/Task1/`，对比图输出至 `output/Task1/`。

## 脚本说明

| 脚本 | 功能 | 运行命令 |
|---|---|---|
| `2-3-1.py` | 高斯噪声（$\sigma=25$）下的均值 / 高斯 / 中值 / 双边滤波去噪对比 | `.\.venv\Scripts\python.exe Task1/2-3-1.py` |
| `2-3-2.py` | YCbCr 空间 2× Bicubic 插值放大与拉普拉斯锐化增强对比 | `.\.venv\Scripts\python.exe Task1/2-3-2.py` |
