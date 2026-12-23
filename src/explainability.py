import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import DMatrix

from .history_analysis import figures, tables


def explain(model, X):
    sample = X.sample(1500, random_state=42)
    # Native TreeSHAP returns the constant base margin in the last column.
    values = model.get_booster().predict(DMatrix(sample), pred_contribs=True)
    np.testing.assert_allclose(values.sum(axis=1), model.predict(sample, output_margin=True),
                               atol=1e-5)
    importance = pd.Series(abs(values[:, :-1]).mean(axis=0), index=X.columns)
    importance = importance.sort_values(ascending=False)
    importance.to_csv(tables / "importance.csv", index_label="feature", header=["mean_abs_shap"])
    importance.head(15).sort_values().plot.barh(figsize=(8, 6), xlabel="Mean absolute SHAP (log odds)")
    plt.savefig(figures / "importance.png", bbox_inches="tight", dpi=180)
    plt.close()
    np.random.seed(42)
    shap.summary_plot(values[:, :-1], sample, max_display=15, show=False)
    plt.savefig(figures / "shap.png", bbox_inches="tight", dpi=180)
    plt.close()
