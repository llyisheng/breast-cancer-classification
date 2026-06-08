from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用训练好的模型预测乳腺肿瘤良恶性。")
    parser.add_argument("--model", default=str(MODEL_PATH), help="best_model.joblib 路径")
    parser.add_argument("--input", required=True, help="待预测 CSV，可包含 diagnosis 和 id")
    parser.add_argument("--rows", type=int, default=10, help="输出前 N 行预测")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    data = pd.read_csv(args.input)
    X = data.reindex(columns=feature_names)
    probabilities = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)
    result = pd.DataFrame(
        {
            "预测类别": pd.Series(predictions).map({0: "良性", 1: "恶性"}),
            "恶性概率": probabilities,
        }
    )
    print(result.head(args.rows).to_string(index=False))


if __name__ == "__main__":
    main()
