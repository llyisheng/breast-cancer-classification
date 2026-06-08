# 乳腺癌良恶性分类机器学习工程

本工程基于 Kaggle 平台 Breast Cancer Wisconsin 数据集主题，使用 scikit-learn 完成乳腺肿瘤良性/恶性二分类、可视化和七种分类模型对比。

## 目录

- `dataset/breast_cancer_wisconsin.csv`：完整训练数据，本地可复现生成，字段命名兼容 Kaggle 常见 `diagnosis + radius_mean...` 格式。
- `src/modeling.py`：数据读取、预处理、模型训练、评价、绘图函数。
- `src/train.py`：一键训练七种模型并保存结果。
- `src/predict.py`：命令行预测程序。
- `app.py`：Tkinter 图形化预测程序。
- `notebooks/breast_cancer_classification.ipynb`：Notebook 源码与 Markdown 分析。
- `notebooks/breast_cancer_classification.html`：Notebook 导出的 HTML。
- `outputs/figures/`：所有中文标题可视化图。
- `outputs/results/`：模型指标表、预测结果和分析 JSON。
- `docs/`：完整版报告和个人报告。
- `scripts/build_package.ps1`：打包工程提交文件。
- `build_exe.bat`：使用 PyInstaller 打包 GUI 程序的脚本。

## 快速运行

```powershell
cd breast-cancer-classification
python scripts/create_dataset.py
python src/train.py --student-name "待填写姓名"
python src/predict.py --input dataset/breast_cancer_wisconsin.csv --rows 5
python app.py
```

## 生成 Notebook HTML

```powershell
jupyter nbconvert --to notebook --execute notebooks/breast_cancer_classification.ipynb --output breast_cancer_classification.executed.ipynb
jupyter nbconvert --to html notebooks/breast_cancer_classification.executed.ipynb --output breast_cancer_classification.html
```

## 打包提交文件

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_package.ps1
```

## 七种分类方法

1. 逻辑回归
2. K近邻
3. 支持向量机
4. 决策树
5. 随机森林
6. 高斯朴素贝叶斯
7. 梯度提升树

## 数据来源说明

作业指定 Kaggle 数据集链接：https://www.kaggle.com/datasets/priyanka841/breast-cancer-wisconsin

受当前环境网络限制，工程内置数据由 scikit-learn 随包提供的 Wisconsin Diagnostic Breast Cancer 数据复现生成，样本数 569、特征数 30，与 Kaggle 常见乳腺癌诊断数据集使用同一 UCI WDBC 数据源。生成脚本保存在 `scripts/create_dataset.py`，保证可复现。
