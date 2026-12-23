import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.history_analysis import folder, get_features, tables
from src.preprocessing import load_data, clean_data, create_features


class CreditTests(unittest.TestCase):
    def test_data_and_split(self):
        data = clean_data(load_data())
        columns = ["credit_limit", "sex", "education", "marriage", "age"]
        columns += [f"{name}_{i}" for name in ("delay", "bill", "payment") for i in range(1, 7)]
        self.assertEqual(data.shape, (30000, 24))
        self.assertEqual(list(data), columns + ["default"])
        split = train_test_split(data, test_size=.2, random_state=42, stratify=data.default)
        for name, expected in zip(["train", "test"], split):
            actual = pd.read_csv(folder / f"{name}.csv")
            pd.testing.assert_frame_equal(actual, create_features(expected.reset_index(drop=True)))

    def test_features(self):
        data = load_data().head(1)
        data.loc[0, ["credit_limit", "bill_1", "bill_2", "delay_1", "delay_2",
                     "payment_1", "payment_2"]] = [100, 60, 20, -2, 2, 10, 0]
        row = get_features(data, 2).iloc[0]
        self.assertEqual(row.average_bill, 40)
        self.assertEqual(row.credit_utilisation, .4)
        self.assertEqual(row.average_delay, 1)
        self.assertEqual(row.late_months, 1)
        self.assertEqual(row.zero_payment_months, 1)
        self.assertEqual(row.payment_change, 10)
        self.assertAlmostEqual(row.bill_variation, np.sqrt(800))

    def test_windows(self):
        data = load_data().head(50)
        for n in range(1, 6):
            changed = data.copy()
            for i in range(n + 1, 7):
                for name in ["delay", "payment", "bill"]:
                    changed[f"{name}_{i}"] = 999999
            changed["default"] = 1 - data.default
            pd.testing.assert_frame_equal(get_features(create_features(data), n),
                                          get_features(create_features(changed), n))

    def test_predictions_and_bootstrap(self):
        df = pd.read_csv(folder / "history_predictions.csv")
        self.assertEqual(df.shape, (24000, 26))
        p = df.iloc[:, 2:].to_numpy()
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        for row in pd.read_csv(tables / "bootstrap_results.csv").itertuples():
            name = row.model.lower().replace(" ", "_")
            a, b = df[name + "_4m"], df[name + "_6m"]
            y = df.default
            self.assertAlmostEqual(row.auc_gain, roc_auc_score(y, b) - roc_auc_score(y, a))
            self.assertAlmostEqual(row.brier_gain, ((y - a)**2 - (y - b)**2).mean())

    def test_probability_bounds(self):
        from src.history_analysis import evaluate
        for invalid in [-0.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                evaluate([0, 1], [0.5, invalid])
