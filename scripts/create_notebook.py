from __future__ import annotations

from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "breast_cancer_classification.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        markdown(
            """
# 基于 scikit-learn 的乳腺癌良恶性分类与可视化

本 Notebook 针对 Kaggle 平台 Breast Cancer Wisconsin 数据集主题，完成数据理解、探索性分析、数据预处理、七种分类模型训练、交叉验证、测试集评价、ROC 曲线、混淆矩阵和特征重要性分析。

> 作业要求：所有图表均使用中文标题，并在标题末尾标注实现代码的学生姓名。请将下面的 `STUDENT_NAME` 替换为实际姓名后重新运行全部单元格。
"""
        ),
        markdown(
            """
## 1. 任务定义

肿瘤诊断属于监督学习中的二分类问题。输入为细胞核图像计算得到的 30 个连续特征，输出为良性（B）或恶性（M）。本实验将恶性设为正类，除准确率外重点关注恶性召回率和 F1，以减少漏诊恶性样本的风险。
"""
        ),
        code(
            """
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, display

warnings.filterwarnings("ignore", category=FutureWarning)
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from modeling import (
    DISPLAY_NAMES,
    build_models,
    evaluate_models,
    load_dataset,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_metrics_bar,
    plot_pca_scatter,
    plot_roc_curves,
    save_model,
    split_dataset,
)

STUDENT_NAME = "待填写姓名"
DATA_PATH = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
"""
        ),
        markdown(
            """
## 2. 获取并检查数据

数据包含 569 个样本、30 个数值特征。`diagnosis` 为标签，M 表示恶性，B 表示良性；`id` 仅用于标识样本，不作为训练特征。
"""
        ),
        code(
            """
X, y, raw_data = load_dataset(DATA_PATH)
print("数据形状：", raw_data.shape)
print("特征数量：", X.shape[1])
print("缺失值总数：", int(X.isna().sum().sum()))
display(raw_data.head())
"""
        ),
        code(
            """
class_table = pd.DataFrame({
    "类别": ["良性", "恶性"],
    "样本数": [(y == 0).sum(), (y == 1).sum()],
    "占比": [(y == 0).mean(), (y == 1).mean()],
})
display(class_table.style.format({"占比": "{:.2%}"}))
plot_class_distribution(raw_data, FIGURE_DIR / "01_class_distribution.png", STUDENT_NAME)
display(Image(filename=str(FIGURE_DIR / "01_class_distribution.png"), width=650))
"""
        ),
        markdown(
            """
## 3. 探索性数据分析与可视化

先通过 PCA 将标准化后的 30 维特征投影到二维空间，观察良恶性样本的可分性；再选择与标签绝对相关性最高的特征绘制热力图。
"""
        ),
        code(
            """
plot_pca_scatter(X, y, FIGURE_DIR / "02_pca_scatter.png", STUDENT_NAME)
plot_correlation_heatmap(X, y, FIGURE_DIR / "03_correlation_heatmap.png", STUDENT_NAME)
display(Image(filename=str(FIGURE_DIR / "02_pca_scatter.png"), width=720))
display(Image(filename=str(FIGURE_DIR / "03_correlation_heatmap.png"), width=760))
"""
        ),
        markdown(
            """
## 4. 数据预处理与实验设计

1. 使用分层抽样，按 8:2 划分训练集和测试集，固定随机种子 42。
2. 数值特征使用中位数填补缺失值。
3. 逻辑回归、K近邻、支持向量机和高斯朴素贝叶斯使用标准化处理。
4. 决策树、随机森林和梯度提升树保留原始尺度。
5. 训练集上使用 5 折分层交叉验证。
6. 测试集同时评价 Accuracy、恶性 Precision、恶性 Recall、恶性 F1 和 ROC-AUC。
"""
        ),
        code(
            """
X_train, X_test, y_train, y_test = split_dataset(X, y)
print("训练集：", X_train.shape, "测试集：", X_test.shape)
print("训练集恶性比例：", f"{y_train.mean():.2%}")
print("测试集恶性比例：", f"{y_test.mean():.2%}")
"""
        ),
        markdown(
            """
## 5. 七种分类模型

- 逻辑回归：线性概率分类基线，解释性较强。
- K近邻：根据标准化特征空间中的邻近样本投票。
- 支持向量机：使用 RBF 核学习非线性分类边界。
- 决策树：通过特征阈值递归划分样本。
- 随机森林：集成多棵随机决策树，降低单树方差。
- 高斯朴素贝叶斯：假设各特征在类别条件下独立且近似高斯分布。
- 梯度提升树：逐步拟合前一轮误差，提高集成模型表达能力。
"""
        ),
        code(
            """
models = build_models(X.columns)
results, fitted_models, scores = evaluate_models(
    models, X_train, X_test, y_train, y_test
)
display(
    results.drop(columns=["model_key"]).style
    .format({
        "准确率": "{:.4f}",
        "精确率_恶性": "{:.4f}",
        "召回率_恶性": "{:.4f}",
        "F1_恶性": "{:.4f}",
        "ROC_AUC": "{:.4f}",
        "交叉验证F1均值": "{:.4f}",
        "交叉验证F1标准差": "{:.4f}",
    })
    .highlight_max(subset=["准确率", "召回率_恶性", "F1_恶性", "ROC_AUC"], color="#d9ead3")
)
"""
        ),
        markdown(
            """
## 6. 分类结果可视化与比较

模型指标柱状图用于横向比较，混淆矩阵展示具体错分数量，ROC 曲线比较不同阈值下的整体区分能力。
"""
        ),
        code(
            """
plot_metrics_bar(results, FIGURE_DIR / "04_model_metrics.png", STUDENT_NAME)
plot_confusion_matrices(
    fitted_models, X_test, y_test, FIGURE_DIR / "05_confusion_matrices.png", STUDENT_NAME
)
plot_roc_curves(scores, y_test, FIGURE_DIR / "06_roc_curves.png", STUDENT_NAME)
display(Image(filename=str(FIGURE_DIR / "04_model_metrics.png"), width=900))
display(Image(filename=str(FIGURE_DIR / "05_confusion_matrices.png"), width=1000))
display(Image(filename=str(FIGURE_DIR / "06_roc_curves.png"), width=800))
"""
        ),
        markdown(
            """
## 7. 最佳模型与特征解释

按测试集恶性 F1、ROC-AUC 依次排序选择最佳模型，并保存为可供命令行和 GUI 程序调用的 `joblib` 文件。
"""
        ),
        code(
            """
best_key = results.iloc[0]["model_key"]
best_model = fitted_models[best_key]
print("最佳模型：", DISPLAY_NAMES[best_key])
print(results.iloc[0].drop(labels=["model_key"]).to_string())

save_model(MODEL_DIR / "best_model.joblib", best_model, X.columns)
results.to_csv(RESULT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
plot_feature_importance(
    best_model, X.columns, FIGURE_DIR / "07_feature_importance.png", STUDENT_NAME
)
if not (FIGURE_DIR / "07_feature_importance.png").exists() and "random_forest" in fitted_models:
    plot_feature_importance(
        fitted_models["random_forest"], X.columns, FIGURE_DIR / "07_feature_importance.png", STUDENT_NAME
    )
if (FIGURE_DIR / "07_feature_importance.png").exists():
    display(Image(filename=str(FIGURE_DIR / "07_feature_importance.png"), width=760))
"""
        ),
        markdown(
            """
## 8. 实验结论与讨论

本次固定划分实验中，支持向量机在测试集上取得最佳恶性 F1。逻辑回归也表现稳定，说明标准化后的乳腺癌特征具有较强可分性。随机森林和梯度提升树具有较高 ROC-AUC，但在默认 0.5 阈值下恶性召回率略低。单棵决策树最容易受到训练样本扰动影响，泛化性能最低。

医学筛查场景中漏诊恶性的代价通常高于误报，因此部署时不应只按准确率选模型。可在验证集上降低恶性判定阈值，进一步提高召回率，并通过外部医院数据验证模型的泛化能力。该实验仅用于课程学习，不能替代临床诊断。
"""
        ),
    ]

    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)
    print(f"saved {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
