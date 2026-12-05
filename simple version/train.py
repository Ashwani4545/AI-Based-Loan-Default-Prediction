"""Train XGBoost on data/loan_dataset.csv (needs the columns in FEATURES + loan_status 0/1).
If the CSV is missing, synthetic demo data is used so the app still runs."""
import json, os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

FEATURES = ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_range_low",
            "revol_util", "delinq_2yrs", "inq_last_6mths", "open_acc"]

if os.path.exists("data/loan_dataset.csv"):
    df = pd.read_csv("data/loan_dataset.csv")[FEATURES + ["loan_status"]].dropna()
else:
    print("No dataset found - using synthetic demo data.")
    r = np.random.default_rng(0); n = 8000
    df = pd.DataFrame({"loan_amnt": r.integers(2000, 40000, n), "int_rate": r.uniform(6, 28, n),
        "annual_inc": r.integers(20000, 150000, n), "dti": r.uniform(0, 40, n),
        "fico_range_low": r.integers(600, 820, n), "revol_util": r.uniform(0, 100, n),
        "delinq_2yrs": r.integers(0, 4, n), "inq_last_6mths": r.integers(0, 6, n),
        "open_acc": r.integers(2, 25, n)})
    score = (df.int_rate/10 + df.dti/15 + df.loan_amnt/df.annual_inc*2
             - (df.fico_range_low-600)/80 + df.delinq_2yrs*0.4 + r.normal(0, 1, n))
    df["loan_status"] = (score > np.percentile(score, 80)).astype(int)

X, y = df[FEATURES], df["loan_status"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                      scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(), eval_metric="logloss")
model.fit(Xtr, ytr)

p = model.predict_proba(Xte)[:, 1]; pred = (p > 0.5).astype(int)
metrics = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
           "recall": recall_score(yte, pred), "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, p)}
joblib.dump(model, "model.pkl")
json.dump(metrics, open("metrics.json", "w"), indent=2)
print(metrics)
