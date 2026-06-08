from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from modeling import build_models, evaluate_models, load_dataset, split_dataset


def test_training_pipeline_runs():
    data_path = PROJECT_ROOT / "dataset" / "breast_cancer_wisconsin.csv"
    X, y, _ = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    models = build_models(X.columns)
    results, fitted_models, scores = evaluate_models(models, X_train, X_test, y_train, y_test)
    assert len(results) == 7
    assert results["F1_恶性"].max() > 0.9
    assert len(fitted_models) == 7
    assert set(scores) == set(models)
