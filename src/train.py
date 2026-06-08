from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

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
    save_json,
    save_model,
    split_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练七种乳腺癌良恶性分类模型。")
    parser.add_argument("--data", default=str(DATA_PATH), help="CSV 数据路径")
    parser.add_argument("--student-name", default="待填写姓名", help="可视化标题中的学生姓名")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y, raw_data = load_dataset(args.data)
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    models = build_models(X.columns)
    results, fitted_models, scores = evaluate_models(models, X_train, X_test, y_train, y_test)

    result_dir = OUTPUT_DIR / "results"
    figure_dir = OUTPUT_DIR / "figures"
    model_dir = OUTPUT_DIR / "models"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(result_dir / "model_metrics.csv", index=False, encoding="utf-8-sig")
    best_key = results.iloc[0]["model_key"]
    best_model = fitted_models[best_key]
    save_model(model_dir / "best_model.joblib", best_model, X.columns)

    prediction_rows = X_test.copy()
    prediction_rows["真实标签"] = y_test.map({0: "良性", 1: "恶性"}).values
    prediction_rows["预测标签"] = best_model.predict(X_test)
    prediction_rows["预测标签"] = prediction_rows["预测标签"].map({0: "良性", 1: "恶性"})
    prediction_rows["恶性概率"] = scores[best_key]
    prediction_rows.to_csv(result_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "样本数": int(len(raw_data)),
        "特征数": int(X.shape[1]),
        "训练集样本数": int(len(X_train)),
        "测试集样本数": int(len(X_test)),
        "良性样本数": int((y == 0).sum()),
        "恶性样本数": int((y == 1).sum()),
        "最佳模型": DISPLAY_NAMES[best_key],
        "最佳模型key": best_key,
        "最佳模型F1_恶性": float(results.iloc[0]["F1_恶性"]),
        "最佳模型ROC_AUC": float(results.iloc[0]["ROC_AUC"]),
    }
    save_json(result_dir / "summary.json", summary)

    plot_class_distribution(raw_data, figure_dir / "01_class_distribution.png", args.student_name)
    plot_pca_scatter(X, y, figure_dir / "02_pca_scatter.png", args.student_name)
    plot_correlation_heatmap(X, y, figure_dir / "03_correlation_heatmap.png", args.student_name)
    plot_metrics_bar(results, figure_dir / "04_model_metrics.png", args.student_name)
    plot_confusion_matrices(fitted_models, X_test, y_test, figure_dir / "05_confusion_matrices.png", args.student_name)
    plot_roc_curves(scores, y_test, figure_dir / "06_roc_curves.png", args.student_name)
    feature_path = figure_dir / "07_feature_importance.png"
    plot_feature_importance(best_model, X.columns, feature_path, args.student_name)
    if not feature_path.exists() and "random_forest" in fitted_models:
        plot_feature_importance(fitted_models["random_forest"], X.columns, feature_path, args.student_name)

    print("模型评价结果：")
    print(results.drop(columns=["model_key"]).to_string(index=False))
    print(f"\n最佳模型：{summary['最佳模型']}")
    print(f"模型已保存：{model_dir / 'best_model.joblib'}")
    print(f"图像已保存：{figure_dir}")


if __name__ == "__main__":
    main()
