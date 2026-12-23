from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


root = Path(__file__).resolve().parents[1]

raw_data = root / "data" / "raw"
processed_data = root / "data" / "processed"
figures = root / "results" / "figures"
tables = root / "results" / "tables"

for folder in [processed_data, figures, tables]:
    folder.mkdir(parents=True, exist_ok=True)


def load_data():

    data = pd.read_csv(raw_data / "credit_data.csv")

    columns = [
        "credit_limit", "sex", "education", "marriage", "age",
        "delay_1", "delay_2", "delay_3",
        "delay_4", "delay_5", "delay_6",
        "bill_1", "bill_2", "bill_3",
        "bill_4", "bill_5", "bill_6",
        "payment_1", "payment_2", "payment_3",
        "payment_4", "payment_5", "payment_6"
    ]

    original = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        *[f"BILL_AMT{i}" for i in range(1, 7)],
        *[f"PAY_AMT{i}" for i in range(1, 7)]
    ]

    names = dict(zip(original, columns))

    names.update({
        f"X{i}": name
        for i, name in enumerate(columns, start=1)
    })

    data = data.rename(columns=names)

    missing = set(columns + ["default"]) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = data[columns + ["default"]].copy()

    if not data["default"].isin([0, 1]).all():
        raise ValueError("Unexpected target values")

    return data


def clean_data(data):

    data = data.copy()

    data["education"] = data["education"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    data["marriage"] = data["marriage"].replace({0: 3})

    if (data["credit_limit"] <= 0).any():
        raise ValueError("Invalid credit limit")

    return data


def create_features(data):

    data = data.copy()

    bills = [f"bill_{i}" for i in range(1, 7)]
    payments = [f"payment_{i}" for i in range(1, 7)]
    delays = [f"delay_{i}" for i in range(1, 7)]

    data["average_bill"] = data[bills].mean(axis=1)

    data["average_payment"] = data[payments].mean(axis=1)

    data["total_payment"] = data[payments].sum(axis=1)

    data["bill_variation"] = data[bills].std(axis=1)

    data["payment_variation"] = data[payments].std(axis=1)

    data["credit_utilisation"] = (
        data["average_bill"] / data["credit_limit"]
    )

    data["recent_utilisation"] = (
        data["bill_1"] / data["credit_limit"]
    )

    data["maximum_delay"] = data[delays].max(axis=1)

    data["late_months"] = (data[delays] > 0).sum(axis=1)

    data["average_delay"] = (
        data[delays].clip(lower=0).mean(axis=1)
    )

    data["zero_payment_months"] = (
        data[payments] == 0
    ).sum(axis=1)

    data["bill_change"] = data["bill_1"] - data["bill_6"]

    data["payment_change"] = (
        data["payment_1"] - data["payment_6"]
    )

    data["utilisation_change"] = (
        data["bill_change"] / data["credit_limit"]
    )

    return data


def analyse_data(data):

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    colours = ["#2463A6", "#D65A48"]

    sns.countplot(
        data=data,
        x="default",
        hue="default",
        palette=colours,
        legend=False,
        ax=axes[0, 0]
    )

    axes[0, 0].set_title("Repayment outcomes")
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(["Repaid", "Default"])
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Customers")

    sns.histplot(
        data=data,
        x="credit_limit",
        hue="default",
        bins=40,
        palette=colours,
        ax=axes[0, 1]
    )

    axes[0, 1].set_title("Distribution of credit limits")
    axes[0, 1].set_xlabel("Credit limit (NT$)")

    sns.histplot(
        data=data,
        x="age",
        hue="default",
        bins=30,
        palette=colours,
        ax=axes[0, 2]
    )

    axes[0, 2].set_title("Age distribution")
    axes[0, 2].set_xlabel("Age")

    delay_rates = (
        data.groupby("late_months")["default"].mean() * 100
    )

    axes[1, 0].plot(
        delay_rates.index,
        delay_rates.values,
        marker="o",
        linewidth=2,
        color="#2463A6"
    )

    axes[1, 0].set_title("Late payments and default rate")
    axes[1, 0].set_xlabel("Months with late payments")
    axes[1, 0].set_ylabel("Default rate (%)")

    utilisation_groups = pd.cut(
        data["credit_utilisation"],
        bins=[-np.inf, 0, 0.2, 0.4, 0.6, 0.8, 1, np.inf],
        labels=[
            "<=0%", "0-20%", "20-40%", "40-60%",
            "60-80%", "80-100%", ">100%"
        ]
    )

    utilisation_rates = (
        data.groupby(
            utilisation_groups,
            observed=True
        )["default"].mean() * 100
    )

    utilisation_rates.plot(
        kind="bar",
        color="#27857A",
        ax=axes[1, 1]
    )

    axes[1, 1].set_title("Credit utilisation and default")
    axes[1, 1].set_xlabel("Average utilisation")
    axes[1, 1].set_ylabel("Default rate (%)")
    axes[1, 1].tick_params(axis="x", rotation=35)

    payment_rates = (
        data.groupby("zero_payment_months")["default"].mean()
        * 100
    )

    axes[1, 2].bar(
        payment_rates.index,
        payment_rates.values,
        color="#D65A48"
    )

    axes[1, 2].set_title("Zero payments and default")
    axes[1, 2].set_xlabel("Months without payment")
    axes[1, 2].set_ylabel("Default rate (%)")

    fig.suptitle(
        "Credit behaviour and repayment outcomes",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        figures / "customer_analysis.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()


def correlation_analysis(data):

    correlations = (
        data.corr(numeric_only=True)["default"]
        .drop("default")
    )

    correlations = correlations.sort_values(
        key=abs,
        ascending=False
    )

    correlations.to_csv(
        tables / "feature_correlations.csv"
    )

    selected = correlations.head(15).index.tolist()

    matrix = data[selected + ["default"]].corr()

    plt.figure(figsize=(15, 12))

    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        square=True,
        vmin=-1,
        vmax=1
    )

    plt.title("Correlation between selected features")

    plt.tight_layout()

    plt.savefig(
        figures / "correlation_matrix.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTop 10 correlations with default")
    print(correlations.head(10).round(4))


def main():

    data = load_data()

    print("Original dataset:", data.shape)

    data = clean_data(data)

    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["default"]
    )

    train = create_features(train)
    test = create_features(test)

    print("Training dataset:", train.shape)
    print("Testing dataset:", test.shape)

    print("\nTraining default rate:",
          round(train["default"].mean() * 100, 2), "%")

    print("Missing training values:",
          train.isnull().sum().sum())

    print("Number of input features:",
          train.shape[1] - 1)

    if not np.isfinite(train.to_numpy()).all():
        raise ValueError("Invalid numerical values in training data")

    if not np.isfinite(test.to_numpy()).all():
        raise ValueError("Invalid numerical values in test data")

    train.to_csv(
        processed_data / "train.csv",
        index=False
    )

    test.to_csv(
        processed_data / "test.csv",
        index=False
    )

    train.describe().T.to_csv(
        tables / "descriptive_statistics.csv"
    )

    analyse_data(train)
    correlation_analysis(train)

    print("\nPreprocessing completed successfully.")
    print("Figures saved in:", figures)
    print("Tables saved in:", tables)


if __name__ == "__main__":
    main()