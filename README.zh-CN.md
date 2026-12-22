[English](README.md) | 简体中文

# 仓库概述

本仓库包含研究论文 **《小样本条件下文本嵌入辅助的机器学习缓蚀效率预测》** 的数据和源代码。

## 文件与目录结构

- **根目录**
  - `requirements.txt`：Python 依赖包。
  - `result.txt`：实验结果及性能评价指标。
- **Data/**（数据目录）
  - `data.csv`：原始数据集，包含分子结构、数值描述符和缓蚀效率数值。
  - `BC-embedding.csv`：为 B 组和 C 组预先生成的嵌入特征。
  - `D-embedding.csv`：为 D 组预先生成的嵌入特征。
  - `E-embedding.csv`：为 E 组预先生成的嵌入特征。
- **code/**（代码目录）
  - `Group-ABC.py`：A、B 和 C 组的模型训练与评估。
  - `Group-D.py`：D 组的模型训练与评估。
  - `Group-E.py`：E 组的模型训练与评估。
  - `Group-E-pca.py`：E 组的 PCA 解释方差分析。
  - `SI-E-xr.py`：E 组的消融实验分析。
  - `SI-E-rs.py`：E 组的随机训练集与测试集划分敏感性分析。
  - `SI-E-pca.py`：E 组的 PCA 方差保留率敏感性分析。

## 快速开始

实验使用 Python 3.9.25。在仓库根目录中安装所需的依赖包。

```bash
pip install -r requirements.txt
```

进入 `Data/` 目录并运行主要实验。

```bash
cd Data
python ../code/Group-ABC.py
python ../code/Group-D.py
python ../code/Group-E.py
```

在同一目录中运行补充分析。

```bash
python ../code/Group-E-pca.py
python ../code/SI-E-xr.py
python ../code/SI-E-rs.py
python ../code/SI-E-pca.py
```

## 软件与硬件配置

| 项目 | 版本或规格 |
| --- | --- |
| 操作系统 | Linux 5.14.0-570.55.1.el9_6.x86_64 (x86_64) |
| Python | 3.9.25 |
| CPU 核心数 | 32 |
| CUDA 是否可用 | 是 |
| CUDA 版本 | 12.1 |
| GPU 型号 | NVIDIA GeForce RTX 4060 Ti |
| GPU 显存 | 15.57 GB |

### Python 依赖包版本

| 依赖包 | 版本 |
| --- | --- |
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| scipy | 1.13.1 |
| scikit-learn | 1.6.1 |
| xgboost | 2.1.4 |
| torch | 2.5.1+cu121 |
| rdkit | 2025.09.2 |
| transformers | 4.57.5 |
| openai | 1.100.2 |
