from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


LABEL_MAP = {"B": 0, "M": 1, "benign": 0, "malignant": 1, 0: 0, 1: 1}
DISPLAY_NAMES = {
    "logistic_regression": "逻辑回归",
    "knn": "K近邻",
    "svc_rbf": "支持向量机",
    "decision_tree": "决策树",
    "random_forest": "随机森林",
    "gaussian_nb": "高斯朴素贝叶斯",
    "gradient_boosting": "梯度提升树",
}


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font="Microsoft YaHei")


def load_dataset(csv_path: str | Path) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    data = pd.read_csv(csv_path)
    data = data.loc[:, ~data.columns.str.contains("^Unnamed")]
    if "diagnosis" not in data.columns:
        raise ValueError("数据集中必须包含 diagnosis 标签列。")

    y = data["diagnosis"].map(LABEL_MAP).astype(int)
    drop_cols = [col for col in ["diagnosis", "id"] if col in data.columns]
    X = data.drop(columns=drop_cols)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y, data


def split_dataset(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_models(feature_names: Iterable[str]) -> Dict[str, Pipeline]:
    feature_names = list(feature_names)
    numeric_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_names,
            )
        ]
    )
    tree_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                feature_names,
            )
        ]
    )

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", numeric_preprocessor),
                (
                    "model",
                    LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "knn": Pipeline(
            steps=[
                ("preprocess", numeric_preprocessor),
                ("model", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
        "svc_rbf": Pipeline(
            steps=[
                ("preprocess", numeric_preprocessor),
                ("model", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocess", tree_preprocessor),
                (
                    "model",
                    DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", tree_preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gaussian_nb": Pipeline(
            steps=[("preprocess", numeric_preprocessor), ("model", GaussianNB())]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocess", tree_preprocessor),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def score_samples(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        values = model.decision_function(X)
        return (values - values.min()) / (values.max() - values.min())
    return model.predict(X)


def evaluate_models(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Dict[str, np.ndarray]]:
    rows = []
    fitted_models: Dict[str, Pipeline] = {}
    scores: Dict[str, np.ndarray] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    for key, model in models.items():
        cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = score_samples(model, X_test)
        scores[key] = y_score
        fitted_models[key] = model
        rows.append(
            {
                "model_key": key,
                "模型": DISPLAY_NAMES[key],
                "准确率": accuracy_score(y_test, y_pred),
                "精确率_恶性": precision_score(y_test, y_pred),
                "召回率_恶性": recall_score(y_test, y_pred),
                "F1_恶性": f1_score(y_test, y_pred),
                "ROC_AUC": roc_auc_score(y_test, y_score),
                "交叉验证F1均值": cv_scores["test_f1"].mean(),
                "交叉验证F1标准差": cv_scores["test_f1"].std(),
            }
        )

    results = pd.DataFrame(rows).sort_values(["F1_恶性", "ROC_AUC"], ascending=False)
    return results, fitted_models, scores


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_model(path: str | Path, model: Pipeline, feature_names: Iterable[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": list(feature_names)}, path)


def plot_class_distribution(data: pd.DataFrame, output_path: str | Path, student_name: str) -> None:
    configure_matplotlib()
    order = ["B", "M"]
    counts = data["diagnosis"].value_counts().reindex(order)
    labels = ["良性", "恶性"]
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(x=labels, y=counts.values, palette=["#4C78A8", "#F58518"])
    for container in ax.containers:
        ax.bar_label(container, fmt="%d")
    ax.set_xlabel("肿瘤类别")
    ax.set_ylabel("样本数量")
    ax.set_title(f"乳腺癌良恶性样本分布图-{student_name}")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_pca_scatter(
    X: pd.DataFrame, y: pd.Series, output_path: str | Path, student_name: str
) -> None:
    configure_matplotlib()
    scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    points = PCA(n_components=2, random_state=42).fit_transform(scaled)
    pca_df = pd.DataFrame({"PC1": points[:, 0], "PC2": points[:, 1], "类别": y.map({0: "良性", 1: "恶性"})})
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="类别", palette=["#4C78A8", "#F58518"], alpha=0.85)
    plt.title(f"PCA二维降维可视化图-{student_name}")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_correlation_heatmap(
    X: pd.DataFrame, y: pd.Series, output_path: str | Path, student_name: str, top_n: int = 10
) -> None:
    configure_matplotlib()
    temp = X.copy()
    temp["target"] = y
    selected = temp.corr(numeric_only=True)["target"].abs().sort_values(ascending=False).head(top_n + 1).index
    corr = temp[selected].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=0.4)
    plt.title(f"关键特征相关性热力图-{student_name}")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_metrics_bar(results: pd.DataFrame, output_path: str | Path, student_name: str) -> None:
    configure_matplotlib()
    metric_df = results.melt(
        id_vars=["模型"],
        value_vars=["准确率", "召回率_恶性", "F1_恶性", "ROC_AUC"],
        var_name="指标",
        value_name="得分",
    )
    plt.figure(figsize=(12, 7))
    sns.barplot(data=metric_df, x="模型", y="得分", hue="指标", palette="Set2")
    plt.ylim(0.82, 1.01)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("得分")
    plt.xlabel("分类模型")
    plt.title(f"七种分类模型评价指标对比图-{student_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion_matrices(
    models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: str | Path,
    student_name: str,
) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for ax, (key, model) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["良性", "恶性"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(DISPLAY_NAMES[key])
    axes[-1].axis("off")
    fig.suptitle(f"七种分类模型混淆矩阵对比图-{student_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_roc_curves(
    scores: Dict[str, np.ndarray],
    y_test: pd.Series,
    output_path: str | Path,
    student_name: str,
) -> None:
    configure_matplotlib()
    plt.figure(figsize=(9, 7))
    for key, y_score in scores.items():
        fpr, tpr, _ = roc_curve(y_test, y_score)
        plt.plot(fpr, tpr, linewidth=2, label=f"{DISPLAY_NAMES[key]} AUC={auc(fpr, tpr):.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="随机猜测")
    plt.xlabel("假阳性率")
    plt.ylabel("真阳性率")
    plt.title(f"多种算法ROC曲线对比图-{student_name}")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_feature_importance(
    model: Pipeline, feature_names: Iterable[str], output_path: str | Path, student_name: str
) -> None:
    configure_matplotlib()
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_[0])
    else:
        return
    importance_df = (
        pd.DataFrame({"特征": list(feature_names), "重要性": importances})
        .sort_values("重要性", ascending=False)
        .head(12)
    )
    plt.figure(figsize=(9, 7))
    sns.barplot(data=importance_df, x="重要性", y="特征", color="#4C78A8")
    plt.xlabel("重要性")
    plt.ylabel("特征")
    plt.title(f"最佳模型特征重要性排序图-{student_name}")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()
