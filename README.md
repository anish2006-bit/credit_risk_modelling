# Credit Risk Modelling under Incomplete Financial History and Prediction Uncertainty

How much repayment history helps predict next-month default? What happens when individual records are incomplete? Can probability calibration or deferring low-confidence cases improve reliability?

## Data and design

Yeh, I. (2009). [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H). UCI Machine Learning Repository, ID 350, CC BY 4.0. The scripts rename fields and regroup uncommon education and marriage codes. The data cover 30,000 clients in Taiwan with six months of history (April to September 2005), 23 predictors and one binary outcome.

A stratified random split (seed 42) allocated 24,000 rows to development and 6,000 to final evaluation. Exploration used training rows. Preprocessing checked the holdout for finite values. No prior test scores or evaluation code were found in the original checkout. External use cannot be ruled out.

## Financial history

Logistic regression with standardisation, random forest, XGBoost and LightGBM used identical five-fold stratified splits across six windows (120 fits). Month 1 is the most recent. Each window combines credit limit, age and encoded demographic variables with available bills, payments and repayment status codes. Features include mean bills and payments, utilisation relative to the limit, maximum delay, mean positive-part delay, counts of late and zero-payment months, and, from two months onward, sample standard deviations and recent-minus-oldest changes.

Six-month XGBoost had the lowest mean validation Brier score and was retained for further analysis. Lower Brier scores indicate smaller squared probability errors.

| Months | Mean fold ROC-AUC | Mean fold Brier |
|---|---:|---:|
| 1 | 0.76969 | 0.13619 |
| 4 | 0.78755 | 0.13299 |
| 6 | 0.78911 | 0.13273 |

![Performance by window](results/figures/history_performance.png)

### Paired bootstrap

Within each model, 2,000 resamples drew training rows with replacement, keeping the label and both out-of-fold predictions together. On pooled XGBoost predictions, AUC(6) - AUC(4) was 0.001642 (95% percentile interval [-0.000490, 0.003779]). Brier(4) - Brier(6) was 0.000262 [-0.000162, 0.000684]. Both intervals include zero. These results leave the benefit of the extra two months uncertain.

![Paired intervals](results/figures/bootstrap_intervals.png)

The bootstrap fixes fitted predictions. Overlapping training folds induce dependence, and these intervals omit variability from refitting, changing splits and selecting models. Pooled AUC can differ from mean fold AUC.

## Calibration and missing information

For each outer training fold, three inner folds produced scores for fitting a sigmoid on log odds and an isotonic map on probabilities. The outer validation rows were excluded from both fits. Pooled Brier determined the choice. Raw and sigmoid scores were nearly tied.

| Method | Brier | Log loss |
|---|---:|---:|
| Raw (selected) | 0.132732 | 0.423361 |
| Sigmoid | 0.132733 | 0.423376 |
| Isotonic | 0.132884 | 0.426672 |

![Reliability in ten equal-width bins](results/figures/calibration.png)

To simulate incomplete records at prediction time, each validation row's 18 monthly fields were masked independently at six rates. Each column used its outer training median for imputation before features were rebuilt. Ten seeds (0 through 9) used nested masks across rates. The fitted models stayed fixed. Standard deviations measure mask variability only.

| Mask rate | ROC-AUC mean +/- SD | Brier mean +/- SD |
|---|---:|---:|
| 0% | 0.78901 +/- 0 | 0.13273 +/- 0 |
| 5% | 0.78430 +/- 0.00058 | 0.13420 +/- 0.00018 |
| 10% | 0.78021 +/- 0.00087 | 0.13565 +/- 0.00023 |
| 20% | 0.77077 +/- 0.00167 | 0.13916 +/- 0.00039 |
| 30% | 0.76080 +/- 0.00236 | 0.14325 +/- 0.00031 |
| 50% | 0.73779 +/- 0.00248 | 0.15281 +/- 0.00032 |

![Missing information sensitivity](results/figures/missing.png)

## Selective prediction and interpretation

At threshold 0.5, ranking validation cases by abs(p - 0.5) gave 17.78% error at full coverage, 13.00% at 80% coverage and 8.76% at 50%. Deferred cases are excluded from the denominator. This confidence score measures distance from a decision boundary. It cannot quantify uncertainty about model parameters or unfamiliar populations.

![Risk versus coverage](results/figures/coverage.png)

TreeSHAP on 1,500 sampled training rows ranked maximum repayment delay and the latest repayment status first by mean absolute contribution to XGBoost log odds. They describe the worst recorded status and the most recent one. Positive contributions raise the model score relative to its baseline. Correlated inputs can share credit, and these associations do not establish causation.

![SHAP summary](results/figures/shap.png)

## Final holdout

After selection, six-month XGBoost was refitted on all training rows. Test ROC-AUC was **0.78288**, average precision **0.56493**, Brier **0.13393** and log loss **0.42696**.

| Actual / predicted at 0.5 | No default | Default |
|---|---:|---:|
| No default | 4437 | 236 |
| Default | 842 | 485 |

The threshold missed 842 of 1,327 defaults. It was fixed for illustration without a lending cost model. Development results reuse folds for model selection and may be optimistic. Random masking cannot capture systematic missingness. A single historical sample and random split cannot establish future performance, subgroup fairness or suitability for lending decisions.

## How you run this code and check results

Run from the repository root with Python 3.12. For a fresh environment run `conda create -n creditrisk python=3.12` first.

```sh
conda run -n creditrisk python -m pip install -r requirements.txt
conda run -n creditrisk python src/download_data.py
conda run -n creditrisk python src/preprocessing.py
conda run -n creditrisk python src/history_analysis.py
conda run -n creditrisk python src/bootstrap_analysis.py
conda run -n creditrisk python -m unittest discover -s tests -v
conda run -n creditrisk python main.py
```

Reuse matching local data, history predictions and bootstrap results by skipping their generation steps. The main script checks the saved six-month predictions against the outer fits. It preserves an existing [test report](results/tables/final_test.csv), including the published copy. Use `conda run -n creditrisk python main.py --final` only for intentional reproduction of the locked evaluation. Repeated tuning against published test scores would compromise independence.

[Tables](results/tables) contain aggregate results including all four metrics per mask run. [Figures](results/figures) include marginal gains and global importance. Customer rows and individual predictions stay local.
