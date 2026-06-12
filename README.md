# Breast Cancer Classification

本项目基于 `scikit-learn` 完成乳腺癌良恶性分类实验，使用 Breast Cancer Wisconsin Diagnostic（WDBC）数据集，对乳腺肿瘤样本进行二分类建模与可视化分析。项目包含数据读取、特征分析、数据预处理、七种分类模型训练、模型评估、交叉验证以及结果可视化等内容。

## 项目简介

乳腺癌良恶性分类是典型的医学机器学习二分类任务。本项目以乳腺癌诊断数据为基础，将样本划分为良性与恶性两类，并通过多个经典机器学习模型进行对比实验。

项目重点包括：

* 读取并理解乳腺癌诊断数据集
* 对样本特征进行统计分析和可视化展示
* 使用统一的数据预处理流程进行缺失值处理和标准化
* 构建七种机器学习分类模型
* 对比不同模型在准确率、精确率、召回率、F1 值、ROC-AUC 等指标上的表现
* 绘制混淆矩阵、ROC 曲线和模型性能对比图
* 导出完整 Jupyter Notebook 和 HTML 报告

## 项目结构

```text
breast-cancer-classification/
├── dataset/                         # 数据集文件
├── generated_assets/                # 运行过程中生成的图表和结果文件
├── 乳腺癌分类七模型对比.ipynb        # Jupyter Notebook 主文件
├── 乳腺癌分类七模型对比.html         # 导出的 HTML 报告
├── .gitignore
└── README.md
```

## 使用的模型

本项目对比了以下七种常见分类模型：

1. Logistic Regression
2. K-Nearest Neighbors
3. Support Vector Machine
4. Decision Tree
5. Random Forest
6. Gradient Boosting
7. Gaussian Naive Bayes

所有模型尽量使用统一的数据划分和评价流程，便于横向比较不同算法的分类效果。

## 评价指标

为了更全面地评估模型性能，本项目使用以下指标：

* Accuracy：准确率
* Precision：精确率
* Recall：召回率
* F1-score：综合考虑精确率与召回率
* ROC-AUC：分类器区分正负样本的能力
* Confusion Matrix：混淆矩阵
* Cross Validation：交叉验证结果

由于乳腺癌分类任务中漏诊风险较高，因此除了总体准确率外，召回率、F1 值和 ROC-AUC 也是重点关注指标。

## 环境依赖

建议使用 Anaconda 创建或管理 Python 环境。主要依赖如下：

```text
python
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
nbconvert
```

可以使用以下命令安装常用依赖：

```bash
conda install numpy pandas matplotlib seaborn scikit-learn jupyter nbconvert -y
```

或使用 pip：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter nbconvert
```

## 运行方法

### 1. 克隆项目

```bash
git clone https://github.com/llyisheng/breast-cancer-classification.git
cd breast-cancer-classification
```

### 2. 启动 Jupyter Notebook

```bash
jupyter notebook
```

然后打开：

```text
乳腺癌分类七模型对比.ipynb
```

按顺序运行所有单元格即可复现实验过程。

### 3. 查看 HTML 报告

如果不想重新运行 Notebook，可以直接打开：

```text
乳腺癌分类七模型对比.html
```

该文件包含已经导出的实验说明、代码运行结果和可视化图表。

## 数据说明

项目使用 Breast Cancer Wisconsin Diagnostic（WDBC）乳腺癌诊断数据集。数据集中每个样本包含多个由细胞核图像计算得到的数值特征，例如半径、纹理、周长、面积、平滑度、紧凑度、凹度、对称性和分形维数等。

分类标签通常包括：

* Benign：良性
* Malignant：恶性

## 项目结果

通过对七种分类模型进行训练和测试，可以直观比较不同算法在乳腺癌良恶性分类任务上的表现。实验结果表明，集成学习模型和线性分类模型在该任务中通常能够取得较好的分类效果。具体结果以 Notebook 和 HTML 报告中的输出表格与图表为准。

## 文件说明

* `乳腺癌分类七模型对比.ipynb`：完整实验代码与说明
* `乳腺癌分类七模型对比.html`：Notebook 导出的可浏览报告
* `dataset/`：项目使用的数据文件
* `generated_assets/`：模型训练和可视化过程中生成的图像结果

## 作者

Machine Learning Student

## 说明

本项目主要用于机器学习课程实践与模型对比分析，适合作为二分类任务、医学数据分析和 scikit-learn 建模流程的学习示例。
