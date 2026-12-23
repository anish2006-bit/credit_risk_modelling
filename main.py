import argparse

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.calibration import validate
from src.evaluate import bootstrap_plot, coverage, robustness, final_test
from src.explainability import explain
from src.history_analysis import folder, get_features, get_models, tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Reproduce the locked test report")
    args = parser.parse_args()
    train = pd.read_csv(folder / "train.csv")
    old = pd.read_csv(folder / "history_predictions.csv")
    np.testing.assert_array_equal(old.row_number, train.index)
    np.testing.assert_array_equal(old.default, train.default)
    saved = old.xgboost_6m.to_numpy()
    bootstrap_plot()
    method, p, folds = validate(train, saved)
    coverage(train.default, p)
    X = get_features(train, 6)
    model = get_models()["XGBoost"].fit(X, train.default)
    explain(model, X)
    robustness(train, folds, method, p)
    if args.final or not (tables / "final_test.csv").exists():
        final_test(model, method, saved, train.default)


if __name__ == "__main__":
    main()
