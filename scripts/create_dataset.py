from __future__ import annotations

import csv
from pathlib import Path

from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"


def kaggle_style_name(name: str) -> str:
    parts = name.split()
    if parts[0] == "mean":
        return f"{parts[1]}_mean"
    if parts[0] == "worst":
        return f"{parts[1]}_worst"
    if parts[-1] == "error":
        return f"{parts[0]}_se"
    return name.replace(" ", "_")


def main() -> None:
    dataset = load_breast_cancer()
    feature_names = [kaggle_style_name(name) for name in dataset.feature_names]
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    with DATA_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "diagnosis", *feature_names])
        for index, (row, target) in enumerate(zip(dataset.data, dataset.target), start=1):
            diagnosis = "M" if int(target) == 0 else "B"
            writer.writerow([index, diagnosis, *row])

    print(f"saved {DATA_PATH}")
    print(f"samples={dataset.data.shape[0]}, features={dataset.data.shape[1]}")


if __name__ == "__main__":
    main()
