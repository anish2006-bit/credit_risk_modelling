import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from .calibration import apply, fit_calibrators
from .history_analysis import evaluate, figures, folder, get_features, tables


def bootstrap_plot():
    data = pd.read_csv(tables / "bootstrap_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, key, title in zip(axes, ["auc", "brier"], ["AUC increase", "Brier reduction"]):
        ax.hlines(data.model, data[key + "_lower"], data[key + "_upper"])
        ax.scatter(data[key + "_gain"], data.model)
        ax.axvline(0, color="grey", linestyle="--")
        ax.set_xlabel(title)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    fig.suptitle("Six versus four months | Paired 95% intervals")
    fig.tight_layout()
    fig.savefig(figures / "bootstrap_intervals.png", dpi=180)
    plt.close(fig)


def coverage(y, p):
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    errors = (p >= 0.5) != np.asarray(y)
    rows = []
    for percent in range(10, 101, 5):
        n = len(p) * percent // 100
        rows.append(dict(coverage=n / len(p), retained=n, error=errors[order[:n]].mean()))
    data = pd.DataFrame(rows)
    data.to_csv(tables / "coverage.csv", index=False)
    ax = data.plot(x="coverage", y="error", marker="o", legend=False,
                   ylabel="Classification error", title="Training validation folds")
    ax.axhline(errors.mean(), linestyle="--", color="grey")
    plt.savefig(figures / "coverage.png", dpi=180, bbox_inches="tight")
    plt.close()


def robustness(train, folds, method, baseline):
    columns = [f"{name}_{i}" for name in ("bill", "payment", "delay") for i in range(1, 7)]
    rates = [0, .05, .10, .20, .30, .50]
    runs = {}
    for a, b, model, maps in folds:
        medians = train.iloc[a][columns].median()
        valid = train.iloc[b]
        for seed in range(10):
            # Nested masks make comparisons across missing rates paired.
            rng = np.random.default_rng([seed, int(b[0])])
            draws = rng.random((len(b), len(columns)))
            for rate in rates:
                damaged = valid.copy()
                damaged[columns] = valid[columns].mask(draws < rate).fillna(medians)
                X = get_features(damaged, 6).reindex(columns=model.feature_names_in_, fill_value=0)
                raw = model.predict_proba(X)[:, 1].astype(float)
                p = runs.setdefault((rate, seed), np.empty(len(train)))
                p[b] = apply(method, maps[method], raw)
    rows = []
    for (rate, seed), p in runs.items():
        if rate == 0:
            np.testing.assert_allclose(p, baseline, atol=1e-6)
        rows.append(dict(rate=rate, seed=seed, **evaluate(train.default, p)))
    data = pd.DataFrame(rows)
    data.to_csv(tables / "missing_runs.csv", index=False)
    summary = data.drop(columns="seed").groupby("rate").agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(tables / "missing_summary.csv")
    print(summary.round(6).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key in zip(axes, ["roc_auc", "brier_score"]):
        ax.errorbar(summary.index * 100, summary[key + "_mean"],
                    yerr=summary[key + "_std"], fmt="o-", capsize=4)
        ax.set(xlabel="Monthly cells masked (%)", ylabel=key.replace("_", " "))
    fig.tight_layout()
    fig.savefig(figures / "missing.png", dpi=180)
    plt.close(fig)


def final_test(model, method, saved, y):
    fitted = fit_calibrators(saved, y)[method]
    test = pd.read_csv(folder / "test.csv")
    X = get_features(test, 6).reindex(columns=model.feature_names_in_, fill_value=0)
    raw = model.predict_proba(X)[:, 1].astype(float)
    p = apply(method, fitted, raw)
    tn, fp, fn, tp = confusion_matrix(test.default, p >= .5).ravel()
    row = dict(method=method, **evaluate(test.default, p), tn=tn, fp=fp, fn=fn, tp=tp)
    pd.DataFrame([row]).to_csv(tables / "final_test.csv", index=False)
    print(row)
