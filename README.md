# Credit risk: a probability-of-default scorecard

Can a transparent scorecard compete with gradient boosting when predicting next-month credit card default?

**Data:** [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, CC BY 4.0), 30,000 accounts in Taiwan, 2005.

## Approach

- Behavioural features: delay history, utilisation, payment amounts and share of bills paid.
- Weight-of-evidence binning and information value, learnt on the training set only.
- Weak (IV < 0.02) and highly correlated variables removed, then logistic regression.
- Points scaling: 600 points at 20:1 odds, 40 points to double the odds.
- Challenger: gradient boosting, tuned by 5-fold cross-validation.
- Sex, age and marital status are not predictors. Performance is checked by sex and age afterwards.

## Results (30% hold-out)

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| WoE scorecard (6 variables) | 0.755 | 0.510 | 0.375 | 0.141 |
| Gradient boosting | 0.780 | 0.560 | 0.420 | 0.135 |

Gradient boosting discriminates better. The scorecard gives up about 0.025 of AUC in exchange for six variables whose effect can be read directly.

Observed default rate falls from 53.3% in the riskiest fifth of accounts to 7.4% in the safest ([score bands](results/score_bands.csv)).

![Calibration](results/calibration.png)

AUC is similar across sex and age groups (0.750 to 0.758). Calibration differs more: for ages 40-49 the model predicts 21.5% and 23.9% default ([group check](results/group_check.csv)). This is a diagnostic, not a full fairness assessment.

## Limitations

- Random split: the data covers one period, so there is no out-of-time validation.
- Only accepted customers are observed (no reject inference).
- Probability of default only: no loss given default or exposure at default.

## Run it

```bash
pip install -r requirements.txt
python download_data.py
python analysis.py
```
