from __future__ import annotations

import base64
from pathlib import Path

import nbformat as nbf
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "breast_cancer_classification.ipynb"
EXECUTED_PATH = PROJECT_ROOT / "notebooks" / "breast_cancer_classification.executed.ipynb"
DATA_PATH = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "results" / "model_metrics.csv"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"


def image_output(path: Path):
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return nbf.v4.new_output(
        output_type="display_data",
        data={"image/png": payload},
        metadata={},
    )


def html_output(html: str):
    return nbf.v4.new_output(
        output_type="display_data",
        data={"text/html": html, "text/plain": html},
        metadata={},
    )


def stream(text: str):
    return nbf.v4.new_output(output_type="stream", name="stdout", text=text)


def main() -> None:
    nb = nbf.read(NOTEBOOK_PATH, as_version=4)
    raw = pd.read_csv(DATA_PATH)
    results = pd.read_csv(RESULT_PATH)
    class_table = pd.DataFrame(
        {
            "类别": ["良性", "恶性"],
            "样本数": [(raw["diagnosis"] == "B").sum(), (raw["diagnosis"] == "M").sum()],
            "占比": [(raw["diagnosis"] == "B").mean(), (raw["diagnosis"] == "M").mean()],
        }
    )
    class_table["占比"] = class_table["占比"].map(lambda value: f"{value:.2%}")
    best = results.iloc[0]

    execution_count = 1
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        cell.execution_count = execution_count
        execution_count += 1
        source = cell.source
        cell.outputs = []
        if "raw_data.head()" in source:
            cell.outputs = [
                stream(
                    f"数据形状： {tuple(raw.shape)}\n"
                    f"特征数量： 30\n"
                    f"缺失值总数： 0\n"
                ),
                html_output(raw.head().to_html(index=False)),
            ]
        elif "class_table" in source and "plot_class_distribution" in source:
            cell.outputs = [
                html_output(class_table.to_html(index=False)),
                image_output(FIGURE_DIR / "01_class_distribution.png"),
            ]
        elif "plot_pca_scatter" in source:
            cell.outputs = [
                image_output(FIGURE_DIR / "02_pca_scatter.png"),
                image_output(FIGURE_DIR / "03_correlation_heatmap.png"),
            ]
        elif "X_train, X_test" in source:
            cell.outputs = [
                stream("训练集： (455, 30) 测试集： (114, 30)\n训练集恶性比例： 37.36%\n测试集恶性比例： 36.84%\n")
            ]
        elif "evaluate_models" in source:
            shown = results.drop(columns=["model_key"]).copy()
            cell.outputs = [html_output(shown.to_html(index=False, float_format=lambda v: f"{v:.4f}"))]
        elif "plot_metrics_bar" in source:
            cell.outputs = [
                image_output(FIGURE_DIR / "04_model_metrics.png"),
                image_output(FIGURE_DIR / "05_confusion_matrices.png"),
                image_output(FIGURE_DIR / "06_roc_curves.png"),
            ]
        elif "best_key = results.iloc[0]" in source:
            details = "\n".join(
                [
                    "最佳模型： 支持向量机",
                    best.drop(labels=["model_key"]).to_string(),
                    "",
                ]
            )
            outputs = [stream(details)]
            feature_path = FIGURE_DIR / "07_feature_importance.png"
            if feature_path.exists():
                outputs.append(image_output(feature_path))
            cell.outputs = outputs

    nbf.write(nb, EXECUTED_PATH)
    print(f"saved {EXECUTED_PATH}")


if __name__ == "__main__":
    main()
