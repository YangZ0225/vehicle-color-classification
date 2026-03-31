<!-- Language Switch -->
<div align="right">
  <a href="#chinese-version">中文</a> | <a href="#english-version">English</a>
</div>

---

<div id="chinese-version">

<h1 align="center">🚗 车辆颜色分类：黄色 vs 白色</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange?logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.0+-green?logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-4.x-red?logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-lightgrey"/>
</p>

<p align="center">
  本项目对车辆图片进行二分类（<b>黄色 vs 白色</b>），使用 HSV 颜色直方图作为特征，比较三种机器学习分类器的性能。<br/>
  课程项目：SEP 6DM3 — Data Mining · McMaster University · Winter 2026
</p>

---

## 📑 目录

- [项目简介](#-项目简介)
- [原理与技术说明](#-原理与技术说明)
- [仓库结构](#-仓库结构)
- [数据集部署](#-数据集部署)
- [如何在 Google Colab 运行](#-如何在-google-colab-运行)
- [输出结果说明](#-输出结果说明)
- [依赖库](#-依赖库)
- [许可证](#-许可证)

---

## 🎯 项目简介

本项目将以下三种分类算法应用于车辆颜色识别任务：

| # | 算法 | 说明 |
|---|---|---|
| 1 | **Logistic Regression** | 线性基准模型，通过 Sigmoid 函数输出概率 |
| 2 | **K-Nearest Neighbors (KNN)** | 基于距离的非参数模型，K 值通过 **5折交叉验证** 自动选取 |
| 3 | **Support Vector Machine (SVM)** | RBF 核函数，处理颜色特征空间中的非线性边界 |

**主要评估指标：黄色类别的 Recall（召回率）**

> 现实道路中白色车辆远多于黄色车辆，存在天然类别不平衡。一个"永远预测白色"的朴素模型也能获得很高准确率，因此单纯看 Accuracy 具有误导性。**黄色 Recall** 才是衡量模型真实检测能力的核心指标。

---

## 🔬 原理与技术说明

### 整体流程

```
图片输入
   │
   ▼
① 图片预处理（OpenCV）
   • 缩放至 64×64 像素
   • BGR → HSV 颜色空间转换
   │
   ▼
② 特征提取：HSV 颜色直方图
   • H 通道：32 个 bin，范围 [0, 180]
   • S 通道：32 个 bin，范围 [0, 256]
   • V 通道：32 个 bin，范围 [0, 256]
   • L1 归一化 → 96 维特征向量
   │
   ▼
③ 特征标准化（StandardScaler）
   • 仅在训练集上 fit，再 transform 测试集
   • 防止数据泄露
   │
   ▼
④ 三种分类器训练与评估
   ┌──────────────────────────────────────┐
   │ Logistic Regression                  │
   │ KNN（5折CV自动选最优K，范围1~20）     │
   │ SVM（RBF kernel, C=1.0）             │
   └──────────────────────────────────────┘
   │
   ▼
⑤ 输出：Accuracy · Recall · Precision
        混淆矩阵 · 对比柱状图
```

### 为什么用 HSV 而不是 RGB？

| 特性 | RGB | HSV |
|---|---|---|
| 颜色身份编码 | 三通道耦合，不直观 | **H（色调）直接编码颜色**（黄色 ≈ 25–35°） |
| 光照鲁棒性 | 对亮度变化敏感 | **V（明度）独立**，颜色特征更稳定 |
| 反光处理 | 反光区域 RGB 值失真 | **S（饱和度）** 有效区分白色与低饱和区域 |

### 为什么用 OpenCV？

- OpenCV 的 `cvtColor` 和 `calcHist` 基于 C++ 矩阵运算，比 Python 逐像素循环快 **10–20 倍**
- 对大批量图片（800+）读取更稳定，自动跳过损坏文件

### KNN 的交叉验证逻辑

```
训练集（全部数据）
│
├── 随机拆分为 5 份（fold）
│
对 K = 1, 2, ..., 20：
│   重复 5 次：用其中 4 份训练，1 份验证
│   计算平均 CV Accuracy ± 标准差
│
选出平均 CV Accuracy 最高的 K 值
│
用该 K 在完整训练集上训练 → 在测试集上最终评估
（测试集全程不参与 CV，无数据泄露）
```

### 为什么 StandardScaler 只能 fit 训练集？

```python
# ✅ 正确：只用训练集的统计信息
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)   # 使用训练集的均值/方差

# ❌ 错误：泄露了测试集分布信息
scaler.fit(X_train + X_test)  # 模型"偷看"了测试集
```

---

## 📁 仓库结构

```
vehicle-color-classification/
│
├── Vehicle_Color_Classification.ipynb   # 主 Colab Notebook（含全部代码）
├── README.md                            # 本文件
├── data/                                # 这里不上传，需要单独部署
└── (运行后自动生成，保存在 Colab 工作目录)
    ├── knn_cv_accuracy.png              # KNN 交叉验证准确率曲线
    ├── confusion_matrices.png           # 三分类器混淆矩阵
    └── classifier_comparison.png        # 最终对比柱状图
```

> `data/` 图片文件夹**不包含在仓库中**，需按下方说明单独部署。

---

## 🗂️ 数据集部署

### 所需文件结构

图片必须按以下结构组织，**文件夹名称大小写必须完全一致**：

```
data/
├── train/
│   ├── yellow/          ← 训练集：黄色车辆图片
│   │   ├── img001.jpg
│   │   └── ...
│   └── white/           ← 训练集：白色车辆图片
│       ├── img001.jpg
│       └── ...
└── test/
    ├── yellow/          ← 测试集：黄色车辆图片
    │   └── ...
    └── white/           ← 测试集：白色车辆图片
        └── ...
```

**数量要求（课程规定）：**

| 项目 | 最低要求 |
|---|---|
| 总样本数 | ≥ 500 张 |
| 训练集 | ≥ 400 张 |
| 测试集 | ≥ 100 张（占总量 ≥ 20%） |

**支持的图片格式：** `.jpg` `.jpeg` `.png` `.bmp` `.tiff` `.webp`

---

### 部署到 Google Drive（推荐方式）

此方式让任何人运行 Notebook 时都能自动下载数据集，无需手动上传。

**第一步：压缩数据集**

将整个 `data/` 文件夹压缩为 `data.zip`：
- Windows：右键 `data` → 发送到 → 压缩文件夹
- Mac：右键 `data` → 压缩"data"

压缩前请检查内部结构是否正确。

**第二步：上传到 Google Drive**

1. 打开 [drive.google.com](https://drive.google.com)
2. 将 `data.zip` 拖拽上传到任意位置

**第三步：获取公开共享链接**

1. 右键 `data.zip` → **共享**
2. 将权限改为 **"知道链接的任何人"** → 查看者
3. 复制链接，格式如下：

```
https://drive.google.com/file/d/【FILE_ID】/view?usp=sharing
```

4. 提取 `FILE_ID`（`/d/` 与 `/view` 之间的字符串）

**第四步：更新 Notebook**

打开 `Vehicle_Color_Classification.ipynb`，找到 **Cell 2**，替换 `FILE_ID`：

```python
FILE_ID = "粘贴你的FILE_ID到这里"
```

之后任何人运行 Cell 2，都会自动下载并解压数据集到 `/content/data/`。

---

## ▶️ 如何在 Google Colab 运行

### 方式一：从 GitHub 直接打开（推荐）

点击下方按钮，一键在 Colab 中打开：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rUd8CUFZzMQfmP3_3Redu0v_eQUuUml_#scrollTo=pjqC1a5yx-a1)

> 请将链接中的 `YangZ0225/vehicle-color-recognition` 替换为你的实际 GitHub 用户名/仓库名。

### 方式二：手动上传

1. 打开 [colab.research.google.com](https://colab.research.google.com)
2. 点击 **文件 → 上传笔记本**，选择 `Vehicle_Color_Classification.ipynb`

---

### 运行步骤（按顺序执行）

| Cell | 操作 | 说明 |
|---|---|---|
| **Cell 1** | ▶ 运行 | 自动安装所有依赖库（首次约需 30 秒） |
| **Cell 2** | ▶ 运行 | 从 Google Drive 下载并解压数据集 |
| **Cell 3** | ▶ 运行 | 导入库，配置路径（通常无需修改） |
| **Cell 4** | ▶ 运行 | 定义 HSV 特征提取函数 |
| **Cell 5** | ▶ 运行 | 加载数据，打印类别分布报告 |
| **Cell 6** | ▶ 运行 | StandardScaler 特征标准化 |
| **Cell 7** | ▶ 运行 | 定义评估辅助函数 |
| **Cell 8** | ▶ 运行 | 训练 Logistic Regression，输出指标 |
| **Cell 9** | ▶ 运行 | KNN 交叉验证选 K，训练并输出指标 |
| **Cell 10** | ▶ 运行 | 训练 SVM，输出指标 |
| **Cell 11** | ▶ 运行 | 绘制三分类器混淆矩阵 |
| **Cell 12** | ▶ 运行 | 打印汇总表，绘制最终对比柱状图 |

**或一键全部运行：** 菜单 → **运行时 → 全部运行**（`Ctrl + F9`）

> ⚠️ Colab 断连后直接上传的文件会丢失，强烈建议通过 Google Drive 存放数据集。

---

## 📊 输出结果说明

| 文件名 | 内容 |
|---|---|
| `knn_cv_accuracy.png` | K 值 vs CV 准确率曲线（含误差棒），红色虚线标注最优 K |
| `confusion_matrices.png` | 三分类器并排混淆矩阵热力图，标注 Accuracy 和 Yellow Recall |
| `classifier_comparison.png` | 三分类器的 Accuracy · Yellow Recall · Yellow Precision 对比柱状图 |

每个分类器还会在控制台输出完整的 Classification Report（含各类别 Precision、Recall、F1-score）。

---

## 📦 依赖库

所有依赖在 **Cell 1** 中自动安装：

| 库 | 用途 |
|---|---|
| `opencv-python-headless` | 图片读取与 HSV 特征提取 |
| `numpy` | 数值计算 |
| `matplotlib` | 绘图 |
| `seaborn` | 混淆矩阵热力图 |
| `scikit-learn` | 分类器与评估指标 |
| `gdown` | 从 Google Drive 下载数据集 |

---

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源。

---

<p align="center">
  <a href="#english-version">Switch to English ↓</a>
</p>

</div>

---
---

<div id="english-version">

<h1 align="center">🚗 Vehicle Color Classification: Yellow vs. White</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange?logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.0+-green?logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-4.x-red?logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-lightgrey"/>
</p>

<p align="center">
  Binary image classification of vehicles (<b>Yellow vs. White</b>) using HSV color histograms,<br/>
  comparing three classical machine learning classifiers.<br/>
  Course Project: SEP 6DM3 — Data Mining · McMaster University · Winter 2026
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Repository Structure](#-repository-structure)
- [Dataset Setup](#-dataset-setup)
- [Running on Google Colab](#-running-on-google-colab)
- [Output Files](#-output-files)
- [Dependencies](#-dependencies)
- [License](#-license)

---

## 🎯 Overview

This project applies three classifiers to a vehicle color recognition task:

| # | Classifier | Notes |
|---|---|---|
| 1 | **Logistic Regression** | Linear baseline; outputs calibrated probabilities via Sigmoid |
| 2 | **K-Nearest Neighbors (KNN)** | Distance-based; optimal K selected by **5-fold cross-validation** |
| 3 | **Support Vector Machine (SVM)** | RBF kernel; handles non-linear boundaries in color feature space |

**Primary evaluation metric: Recall for the Yellow class**

> White vehicles significantly outnumber yellow vehicles in real-world traffic. A naive "always predict White" classifier achieves artificially high accuracy. **Yellow Recall** directly measures how well the model detects the minority class without missing it.

---

## 🔬 How It Works

### Pipeline Overview

```
Input Images
   │
   ▼
① Preprocessing (OpenCV)
   • Resize to 64×64 pixels
   • Convert BGR → HSV color space
   │
   ▼
② Feature Extraction: HSV Color Histogram
   • H channel: 32 bins, range [0, 180]
   • S channel: 32 bins, range [0, 256]
   • V channel: 32 bins, range [0, 256]
   • L1 normalization → 96-dimensional feature vector per image
   │
   ▼
③ Feature Scaling (StandardScaler)
   • Fit on training set only → transform both sets
   • Prevents data leakage
   │
   ▼
④ Train & Evaluate Three Classifiers
   ┌──────────────────────────────────────┐
   │ Logistic Regression                  │
   │ KNN (auto K via 5-fold CV, K=1~20)   │
   │ SVM (RBF kernel, C=1.0)              │
   └──────────────────────────────────────┘
   │
   ▼
⑤ Output: Accuracy · Recall · Precision
           Confusion Matrices · Comparison Chart
```

### Why HSV Over RGB?

| Property | RGB | HSV |
|---|---|---|
| Color identity | Coupled across 3 channels, unintuitive | **H (Hue) directly encodes color** (yellow ≈ 25–35°) |
| Lighting robustness | Sensitive to brightness changes | **V (Value) is independent** — color features stay stable |
| Reflection handling | Specular regions distort channel values | **S (Saturation)** separates white from washed-out areas |

### Why OpenCV?

- `cvtColor` and `calcHist` run on entire image matrices in C++, making them **10–20× faster** than Python-loop alternatives
- Robust batch processing for 800+ images; gracefully skips corrupt files

### KNN Cross-Validation Logic

```
Full Training Set
│
├── Randomly split into 5 equal folds
│
For K = 1, 2, ..., 20:
│   Repeat 5 times: train on 4 folds, validate on remaining 1
│   Record mean CV Accuracy ± std deviation
│
Select K with highest mean CV Accuracy
│
Train final KNN on full training set → evaluate on test set
(Test set never seen during CV — zero data leakage)
```

### Why StandardScaler Must Only Fit on Training Data

```python
# ✅ Correct: statistics derived from training set only
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)   # reuse train mean/std

# ❌ Wrong: leaks test distribution into the model
scaler.fit(X_train + X_test)
```

---

## 📁 Repository Structure

```
vehicle-color-classification/
│
├── Vehicle_Color_Classification.ipynb   # Main Colab Notebook
├── README.md                            # This file
├── data/                                # This needs to be deployed separately.
└── (auto-generated after running, saved in Colab working dir)
    ├── knn_cv_accuracy.png              # KNN CV accuracy vs K curve
    ├── confusion_matrices.png           # Confusion matrices for all 3 classifiers
    └── classifier_comparison.png        # Final comparison bar chart
```

> The `data/` image folder is **not included in this repository** and must be set up separately.

---

## 🗂️ Dataset Setup

### Required Folder Structure

Images must be organized exactly as shown below. **Folder names are case-sensitive:**

```
data/
├── train/
│   ├── yellow/          ← Training images: yellow vehicles
│   │   ├── img001.jpg
│   │   └── ...
│   └── white/           ← Training images: white vehicles
│       ├── img001.jpg
│       └── ...
└── test/
    ├── yellow/          ← Test images: yellow vehicles
    │   └── ...
    └── white/           ← Test images: white vehicles
        └── ...
```

**Minimum data requirements:**

| Split | Minimum |
|---|---|
| Total samples | ≥ 500 images |
| Training set | ≥ 400 images |
| Test set | ≥ 100 images (≥ 20% of total) |

**Supported formats:** `.jpg` `.jpeg` `.png` `.bmp` `.tiff` `.webp`

---

### Deploying the Dataset to Google Drive (Recommended)

This approach allows anyone to run the notebook and automatically download the dataset — no manual upload required.

**Step 1 — Compress the dataset**

Compress your entire `data/` folder into `data.zip`:
- Windows: Right-click `data` → Send to → Compressed folder
- Mac: Right-click `data` → Compress "data"

Verify the zip extracts with the correct structure before proceeding.

**Step 2 — Upload to Google Drive**

1. Open [drive.google.com](https://drive.google.com)
2. Drag and drop `data.zip` into your Drive (any location)

**Step 3 — Get a public sharing link**

1. Right-click `data.zip` → **Share**
2. Set access to **"Anyone with the link"** → Viewer
3. Copy the link. It will look like:

```
https://drive.google.com/file/d/【FILE_ID】/view?usp=sharing
```

4. Extract the `FILE_ID` — the string between `/d/` and `/view`

**Step 4 — Update the Notebook**

Open `Vehicle_Color_Classification.ipynb`, find **Cell 2**, and replace the `FILE_ID`:

```python
FILE_ID = "paste_your_FILE_ID_here"
```

Anyone who runs Cell 2 will now automatically download and extract the dataset to `/content/data/`.

---

## ▶️ Running on Google Colab

### Option A: Open Directly from GitHub (Recommended)

Click the badge below to open the notebook in Colab instantly:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rUd8CUFZzMQfmP3_3Redu0v_eQUuUml_#scrollTo=pjqC1a5yx-a1)

> Replace `YangZ0225/vehicle-color-recognition` in the URL with your actual GitHub username/repo name.

### Option B: Manual Upload

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload notebook** and select `Vehicle_Color_Classification.ipynb`

---

### Execution Order

| Cell | Action | Description |
|---|---|---|
| **Cell 1** | ▶ Run | Install all packages automatically (~30 sec first time) |
| **Cell 2** | ▶ Run | Download and extract dataset from Google Drive |
| **Cell 3** | ▶ Run | Import libraries and configure paths |
| **Cell 4** | ▶ Run | Define HSV feature extraction functions |
| **Cell 5** | ▶ Run | Load dataset; print class balance report |
| **Cell 6** | ▶ Run | Apply StandardScaler normalization |
| **Cell 7** | ▶ Run | Define evaluation helper function |
| **Cell 8** | ▶ Run | Train Logistic Regression; print metrics |
| **Cell 9** | ▶ Run | KNN cross-validation; train best model; print metrics |
| **Cell 10** | ▶ Run | Train SVM; print metrics |
| **Cell 11** | ▶ Run | Plot confusion matrices for all three classifiers |
| **Cell 12** | ▶ Run | Print comparison table; plot comparison bar chart |

**Or run everything at once:** Menu → **Runtime → Run all** (`Ctrl + F9`)

> ⚠️ Files uploaded directly to Colab are lost on session disconnect. Always use the Google Drive approach (Cell 2) for storing the dataset.

---

## 📊 Output Files

| File | Content |
|---|---|
| `knn_cv_accuracy.png` | CV accuracy vs K with error bars; red dashed line marks best K |
| `confusion_matrices.png` | Side-by-side heatmaps for all three classifiers, annotated with Accuracy and Yellow Recall |
| `classifier_comparison.png` | Grouped bar chart: Accuracy · Yellow Recall · Yellow Precision per classifier |

Each classifier also prints a full `classification_report` to the console with per-class Precision, Recall, and F1-score.

---

## 📦 Dependencies

All dependencies are installed automatically in **Cell 1**:

| Package | Purpose |
|---|---|
| `opencv-python-headless` | Image loading and HSV feature extraction |
| `numpy` | Numerical computation |
| `matplotlib` | Plotting |
| `seaborn` | Confusion matrix heatmaps |
| `scikit-learn` | Classifiers and evaluation metrics |
| `gdown` | Downloading dataset from Google Drive |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <a href="#chinese-version">切换到中文 ↑</a>
</p>

</div>
