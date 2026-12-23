from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def download_data():
    print("Downloading credit card dataset...")

    dataset = fetch_ucirepo(id=350)

    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()

    target.columns = ["default"]

    data = pd.concat([features, target], axis=1)

    folder = Path(__file__).resolve().parents[1] / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)

    file = folder / "credit_data.csv"
    data.to_csv(file, index=False)

    print("\nDataset downloaded successfully")
    print("Total customers:", len(data))
    print("Number of features:", features.shape[1])
    print("Missing values:", data.isnull().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())

    print("\nDefault distribution")
    print(data["default"].value_counts())

    default_rate = data["default"].mean() * 100
    print(f"\nDefault rate: {default_rate:.2f}%")

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nSaved to:", file)


if __name__ == "__main__":
    download_data()