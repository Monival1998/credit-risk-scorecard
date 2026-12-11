"""Probability-of-default scorecard on the UCI credit card clients data.

A weight-of-evidence (WoE) logistic scorecard is compared with gradient boosting.
Sex, age and marital status are not used as predictors.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
# Score scaling: 600 points at odds of 20 good to 1 bad, 40 points to double the odds.
BASE_SCORE, BASE_ODDS, PDO = 600, 20, 40


def build_features(df):
    x = pd.DataFrame(index=df.index)
    x["credit_limit"] = df.LIMIT_BAL
    x["last_repayment_status"] = df.PAY_0
    x["months_delayed"] = (df[PAY] > 0).sum(axis=1)
    x["worst_delay"] = df[PAY].max(axis=1)
    x["utilisation_last"] = df.BILL_AMT1 / df.LIMIT_BAL
    x["utilisation_avg"] = df[BILL].mean(axis=1) / df.LIMIT_BAL
    x["last_payment"] = df.PAY_AMT1
    x["avg_payment"] = df[PAID].mean(axis=1)
    billed = df[BILL].clip(lower=0).sum(axis=1)
    x["share_of_bills_paid"] = (df[PAID].sum(axis=1) / billed.where(billed > 0)).clip(upper=2).fillna(1)
    return x


class WoE:
    """Quantile binning and WoE encoding, learnt on training data only."""

    def fit(self, x, y, bins=8):
        self.edges, self.table, self.iv = {}, {}, {}
        for col in x:
            inner = np.unique(x[col].quantile(np.linspace(0, 1, bins + 1)[1:-1]))
            edges = np.concatenate([[-np.inf], inner, [np.inf]])
            b = pd.cut(x[col], edges, labels=False)
            g = y.groupby(b).agg(["sum", "count"])
            bad = (g["sum"] + 0.5) / (y.sum() + 0.5)
            good = (g["count"] - g["sum"] + 0.5) / (len(y) - y.sum() + 0.5)
            woe = np.log(good / bad)
            self.edges[col], self.table[col] = edges, woe
            self.iv[col] = float(((good - bad) * woe).sum())
        return self

    def transform(self, x):
        return pd.DataFrame({
            col: pd.cut(x[col], edges, labels=False).map(self.table[col]).fillna(0)
            for col, edges in self.edges.items()
        }, index=x.index)


def metrics(name, y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"model": name, "auc": auc, "gini": 2 * auc - 1,
            "ks": float((tpr - fpr).max()), "brier": brier_score_loss(y, p)}


def main():
    OUT.mkdir(exist_ok=True)
    path = next((ROOT / "data").glob("*.xls"))
    df = pd.read_excel(path, header=1)
    y = df["default payment next month"]
    x = build_features(df)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, stratify=y, random_state=SEED)

    woe = WoE().fit(x_tr, y_tr)
    iv = pd.Series(woe.iv).sort_values(ascending=False)
    iv.to_csv(OUT / "information_value.csv", header=["iv"])
    # Drop weak variables, then one of each highly correlated pair (keep the higher IV).
    encoded = woe.transform(x_tr)
    selected = []
    for col in iv[iv >= 0.02].index:
        if all(abs(encoded[col].corr(encoded[kept])) < 0.7 for kept in selected):
            selected.append(col)
    scorecard = LogisticRegression(C=1.0, max_iter=1000).fit(encoded[selected], y_tr)
    coefs = pd.Series(scorecard.coef_[0], index=selected)
    coefs.to_csv(OUT / "scorecard_coefficients.csv", header=["coefficient"])

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = [
        HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=n, max_leaf_nodes=leaves, min_samples_leaf=100,
            early_stopping=False, random_state=SEED)
        for n in (100, 200, 300) for leaves in (7, 15)
    ]
    gbm = max(candidates, key=lambda m: cross_val_score(m, x_tr, y_tr, cv=cv, scoring="roc_auc").mean())
    gbm.fit(x_tr, y_tr)

    p_card = scorecard.predict_proba(woe.transform(x_te)[selected])[:, 1]
    p_gbm = gbm.predict_proba(x_te)[:, 1]
    table = pd.DataFrame([metrics("WoE scorecard", y_te, p_card),
                          metrics("Gradient boosting", y_te, p_gbm)])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(table.to_string(index=False))
    print("selected:", selected)
    print(coefs)

    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    score = offset + factor * np.log((1 - p_card) / p_card)
    band = pd.qcut(score, 5, labels=["E (riskiest)", "D", "C", "B", "A (safest)"])
    bands = pd.DataFrame({"band": band, "score": score, "pd": p_card, "default": y_te.to_numpy()}) \
        .groupby("band", observed=True) \
        .agg(accounts=("default", "size"), min_score=("score", "min"), max_score=("score", "max"),
             predicted_pd=("pd", "mean"), observed_default_rate=("default", "mean"))
    bands.to_csv(OUT / "score_bands.csv")
    print(bands)

    # Check the model on attributes that were deliberately left out.
    groups = df.loc[x_te.index]
    attributes = {
        "sex": groups.SEX.map({1: "male", 2: "female"}),
        "age": pd.cut(groups.AGE, [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]),
    }
    rows = []
    for attribute, values in attributes.items():
        for level in sorted(values.unique()):
            m = (values == level).to_numpy()
            rows.append({"attribute": attribute, "group": level, "accounts": int(m.sum()),
                         "predicted_pd": p_card[m].mean(), "observed_default_rate": y_te[m].mean(),
                         "auc": roc_auc_score(y_te[m], p_card[m])})
    check = pd.DataFrame(rows)
    check.to_csv(OUT / "group_check.csv", index=False)
    print(check.to_string(index=False))

    plt.figure(figsize=(6, 5))
    for name, p in [("WoE scorecard", p_card), ("Gradient boosting", p_gbm)]:
        d = pd.qcut(p, 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"d": d, "p": p, "y": y_te.to_numpy()}).groupby("d").mean()
        plt.plot(g.p, g.y, marker="o", label=name)
    plt.plot([0, 0.8], [0, 0.8], color="grey", ls="--")
    plt.xlabel("Predicted probability of default")
    plt.ylabel("Observed default rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()
