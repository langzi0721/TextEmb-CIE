English | [简体中文](README.zh-CN.md)

# Repository Overview

This repository contains the data and source code for the study **"Text Embedding-Assisted Prediction of Corrosion Inhibition Efficiency Using Machine Learning under Small-Sample Conditions"**.

## File & Directory Structure

- **Root folder**
  - `requirements.txt`: Python package dependencies.
  - `result.txt`: Experimental results and performance metrics.
- **Data/**
  - `data.csv`: Original dataset containing molecular structures, numerical descriptors, and corrosion inhibition efficiency values.
  - `BC-embedding.csv`: Precomputed embedding features for Groups B and C.
  - `D-embedding.csv`: Precomputed embedding features for Group D.
  - `E-embedding.csv`: Precomputed embedding features for Group E.
- **code/**
  - `Group-ABC.py`: Model training and evaluation for Groups A, B, and C.
  - `Group-D.py`: Model training and evaluation for Group D.
  - `Group-E.py`: Model training and evaluation for Group E.
  - `Group-E-pca.py`: PCA explained-variance analysis for Group E.
  - `SI-E-xr.py`: Ablation analysis for Group E.
  - `SI-E-rs.py`: Random train-test split sensitivity analysis for Group E.
  - `SI-E-pca.py`: PCA variance-retention sensitivity analysis for Group E.

## Quick Start

The experiments were performed using Python 3.9.25. Install the required packages from the repository root.

```bash
pip install -r requirements.txt
```

Run the main experiments from the `Data/` directory.

```bash
cd Data
python ../code/Group-ABC.py
python ../code/Group-D.py
python ../code/Group-E.py
```

Run the supporting analyses from the same directory.

```bash
python ../code/Group-E-pca.py
python ../code/SI-E-xr.py
python ../code/SI-E-rs.py
python ../code/SI-E-pca.py
```

## Environment & Hardware Specs

| Item | Version / Specification |
| --- | --- |
| Operating system | Linux 5.14.0-570.55.1.el9_6.x86_64 (x86_64) |
| Python | 3.9.25 |
| CPU cores | 32 |
| CUDA available | Yes |
| CUDA version | 12.1 |
| GPU | NVIDIA GeForce RTX 4060 Ti |
| GPU memory | 15.57 GB |

### Python Packages

| Package | Version |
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

Contact: 3031638240@qq.com
