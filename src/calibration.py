import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .history_analysis import evaluate, figures, get_features, get_models, tables


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrators(p, y):
    return {
        "raw": None,
        "sigmoid": LogisticRegression(alpha=1e-6).fit(logit(p), y),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(p, y)
    }


def apply(method, fitted, p):
    if method == "sigmoid":
        return fitted.predict_proba(logit(p))[:, 1]
    if method == "isotonic":
        return fitted.predict(p)
    return p


def select(y, predictions):
    rows = []
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    for method, p in predictions.items():
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax.plot(predicted, observed, "o-", label=method)
        rows.append(dict(method=method, **evaluate(y, p)))
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default rate",
           title="Six-month XGBoost | Training validation folds")
    ax.legend()
    fig.savefig(figures / "calibration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    scores = pd.DataFrame(rows).sort_values("brier_score", kind="stable")
    scores.to_csv(tables / "calibration.csv", index=False)
    print(scores.to_string(index=False))
    return scores.iloc[0]["method"]


def validate(train, saved):
    y = train["default"]
    predictions = pd.DataFrame(index=train.index,
                               columns=["raw", "sigmoid", "isotonic"], dtype=float)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    models = []
    for a, b in folds.split(train, y):
        X = get_features(train.iloc[a], 6)
        valid = get_features(train.iloc[b], 6).reindex(columns=X.columns, fill_value=0)
        model = get_models()["XGBoost"]
        # Fit calibration maps without using any outer validation labels.
        inner = StratifiedKFold(3, shuffle=True, random_state=42)
        p = cross_val_predict(model, X, y.iloc[a], cv=inner, method="predict_proba")
        maps = fit_calibrators(p[:, 1], y.iloc[a])
        model.fit(X, y.iloc[a])
        raw = model.predict_proba(valid)[:, 1].astype(float)
        for name, fitted in maps.items():
            predictions.loc[b, name] = apply(name, fitted, raw)
        models.append((a, b, model, maps))
    np.testing.assert_allclose(predictions.raw, saved, atol=1e-6)
    method = select(y, predictions)
    return method, predictions[method].to_numpy(), models
