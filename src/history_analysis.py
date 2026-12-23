from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    brier_score_loss, log_loss
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


root = Path(__file__).resolve().parents[1]
folder = root / "data" / "processed"
figures = root / "results" / "figures"
tables = root / "results" / "tables"

figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

seed = 42


# Select only the months available for each experiment
def get_features(df, n):

    basic = ["credit_limit", "age", "sex", "education", "marriage"]

    bills = [f"bill_{i}" for i in range(1, n + 1)]
    payments = [f"payment_{i}" for i in range(1, n + 1)]
    delays = [f"delay_{i}" for i in range(1, n + 1)]

    X = df[basic + bills + payments + delays].copy()

    # Recalculate averages to avoid using older months
    X["average_bill"] = df[bills].mean(axis=1)
    X["average_payment"] = df[payments].mean(axis=1)
    X["credit_utilisation"] = X["average_bill"] / df["credit_limit"]
    X["recent_utilisation"] = df["bill_1"] / df["credit_limit"]

    X["maximum_delay"] = df[delays].max(axis=1)
    X["late_months"] = (df[delays] > 0).sum(axis=1)
    X["average_delay"] = df[delays].clip(lower=0).mean(axis=1)
    X["zero_payment_months"] = (df[payments] == 0).sum(axis=1)

    # Changes and variations need at least two months
    if n > 1:
        X["bill_variation"] = df[bills].std(axis=1)
        X["payment_variation"] = df[payments].std(axis=1)
        X["bill_change"] = df["bill_1"] - df[f"bill_{n}"]
        X["payment_change"] = df["payment_1"] - df[f"payment_{n}"]

    return pd.get_dummies(
        X, columns=["sex", "education", "marriage"], dtype=float
    )


def get_models():

    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed)
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12,
            min_samples_leaf=10, random_state=seed, n_jobs=4
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=4,
            learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, eval_metric="logloss",
            random_state=seed, n_jobs=4
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=150, learning_rate=0.05,
            num_leaves=20, min_child_samples=30,
            random_state=seed, verbosity=-1, n_jobs=4
        )
    }


def evaluate(y, p):
    p = np.asarray(p)
    if p.shape != (len(y),) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected one valid probability per row")

    return {
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, p)
    }


def train(df):

    y = df["default"]
    results = []

    predictions = pd.DataFrame({
        "row_number": np.arange(len(df)),
        "default": y
    })

    # Keep the same validation samples for every model
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(df, y))

    for n in range(1, 7):

        X = get_features(df, n)

        print(f"\nHistory: {n} month(s) | Features: {X.shape[1]}")
        print("-" * 65)

        for name, model in get_models().items():

            start = perf_counter()
            p = np.zeros(len(df))

            for k, (a, b) in enumerate(folds, 1):

                model.fit(X.iloc[a], y.iloc[a])
                p[b] = model.predict_proba(X.iloc[b])[:, 1]

                results.append({
                    "months": n,
                    "model": name,
                    "fold": k,
                    "features": X.shape[1],
                    **evaluate(y.iloc[b], p[b])
                })

            # Save predictions for the bootstrap analysis
            col = name.lower().replace(" ", "_")
            predictions[f"{col}_{n}m"] = p

            auc = roc_auc_score(y, p)
            brier = brier_score_loss(y, p)
            time = perf_counter() - start

            print(f"{name:<22} AUC: {auc:.4f}  "
                  f"Brier: {brier:.4f}  Time: {time:.1f}s")

    predictions.to_csv(folder / "history_predictions.csv", index=False)

    return pd.DataFrame(results)


def summarise(results):

    metrics = ["roc_auc", "average_precision", "brier_score", "log_loss"]

    summary = results.groupby(["months", "model"])[metrics].agg(
        ["mean", "std"]
    )

    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()

    # Improvement from adding one more month
    group = summary.groupby("model")

    summary["auc_gain"] = group["roc_auc_mean"].diff()
    summary["brier_improvement"] = -group["brier_score_mean"].diff()

    return summary


def plot_results(df):

    sns.set_theme(style="whitegrid")

    metrics = {
        "roc_auc": "ROC-AUC",
        "average_precision": "Average precision",
        "brier_score": "Brier score",
        "log_loss": "Logarithmic loss"
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    for ax, (metric, title) in zip(axes.flat, metrics.items()):

        for name, group in df.groupby("model"):

            x = group["months"].to_numpy()
            y = group[f"{metric}_mean"].to_numpy()
            std = group[f"{metric}_std"].to_numpy()

            line, = ax.plot(x, y, "o-", label=name)

            ax.fill_between(
                x, y - std, y + std,
                color=line.get_color(), alpha=0.12
            )

        ax.set(title=title, xlabel="Months of financial history",
               ylabel=title, xticks=range(1, 7))
        ax.legend(fontsize=9)

    fig.suptitle("Effect of financial history on default prediction",
                 fontsize=17)

    fig.text(0.5, 0.01, "Shaded regions show ±1 standard deviation across folds.",
             ha="center")

    plt.tight_layout(rect=[0, 0.035, 1, 0.96])
    plt.savefig(figures / "history_performance.png", dpi=250,
                bbox_inches="tight")
    plt.close()

    # Check whether additional history still improves predictions
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    gains = {
        "auc_gain": "Change in ROC-AUC",
        "brier_improvement": "Reduction in Brier score"
    }

    for ax, (metric, title) in zip(axes, gains.items()):

        for name, group in df.groupby("model"):
            ax.plot(group["months"], group[metric], "o-", label=name)

        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Months of financial history",
               ylabel=title, xticks=range(2, 7))
        ax.legend(fontsize=9)

    fig.suptitle("Marginal contribution of additional repayment history",
                 fontsize=16)

    plt.tight_layout()
    plt.savefig(figures / "history_marginal_gain.png", dpi=250,
                bbox_inches="tight")
    plt.close()


def main():

    start = perf_counter()

    df = pd.read_csv(folder / "train.csv")

    print("Financial History Ablation Study")
    print("Training observations:", len(df))
    print("4 models | 6 windows | 5 folds | 120 fits")

    results = train(df)
    summary = summarise(results)

    results.to_csv(tables / "history_fold_results.csv", index=False)
    summary.to_csv(tables / "history_summary.csv", index=False)

    plot_results(summary)

    for metric in ["roc_auc_mean", "brier_score_mean"]:
        print(f"\n{metric}\n")
        print(summary.pivot(index="months", columns="model",
                            values=metric).round(5).to_string())

    print(f"\nExecution time: {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
