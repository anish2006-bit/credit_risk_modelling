from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score


root = Path(__file__).resolve().parents[1]
tables = root / "results" / "tables"
figures = root / "results" / "figures"

df = pd.read_csv(root / "data" / "processed" / "history_predictions.csv")

y = df["default"].to_numpy()
rng = np.random.default_rng(42)

models = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm"
]

runs = 2000
results = []


def bootstrap(y, p4, p6):

    scores = np.empty((runs, 2))
    n = len(y)

    # Positive values indicate improvement with six months
    gain = (y - p4)**2 - (y - p6)**2

    for i in range(runs):

        # Compare both models on the same sampled customers
        idx = rng.integers(0, n, n)

        scores[i, 0] = (
            roc_auc_score(y[idx], p6[idx])
            - roc_auc_score(y[idx], p4[idx])
        )

        scores[i, 1] = gain[idx].mean()

    return scores


fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, model in zip(axes.flat, models):

    name = model.replace("_", " ").title()

    print(f"Running {name}...")

    p4 = df[f"{model}_4m"].to_numpy()
    p6 = df[f"{model}_6m"].to_numpy()

    scores = bootstrap(y, p4, p6)

    auc = roc_auc_score(y, p6) - roc_auc_score(y, p4)
    brier = np.mean((y - p4)**2 - (y - p6)**2)

    low, high = np.percentile(scores, [2.5, 97.5], axis=0)

    results.append({
        "model": name,
        "auc_gain": auc,
        "auc_lower": low[0],
        "auc_upper": high[0],
        "brier_gain": brier,
        "brier_lower": low[1],
        "brier_upper": high[1]
    })

    ax.hist(scores[:, 0], bins=45, color="#3278A8",
            edgecolor="white", alpha=0.85)

    ax.axvline(0, color="black", linestyle="--", label="No improvement")
    ax.axvline(auc, color="red", label="Observed gain")

    ax.axvspan(low[0], high[0], color="orange",
               alpha=0.2, label="95% interval")

    ax.set_title(name)
    ax.set_xlabel("Change in ROC-AUC (6 months - 4 months)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)

plt.suptitle("Does additional financial history improve prediction?",
             fontsize=16)

plt.tight_layout()
plt.savefig(figures / "bootstrap_comparison.png", dpi=250)
plt.close()

results = pd.DataFrame(results)

results.to_csv(tables / "bootstrap_results.csv", index=False)

print("\nPaired bootstrap results\n")
print(results.round(6).to_string(index=False))