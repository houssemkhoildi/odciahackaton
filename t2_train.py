#!/usr/bin/env python3
"""
T2: Predict contact typology for test contacts.

Approach: Use customer features (BSS, SmartCare, network KPIs, site incidents, contact history)
to predict the typology code. Multi-class classification with ~112 classes.
Only use data dated BEFORE the contact's creation_date.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

pd.set_option("display.width", 220)

# Load data
D = "data/t2"
tr = pd.read_csv(f"{D}/train.csv", low_memory=False)
te = pd.read_csv(f"{D}/test.csv", low_memory=False)
typ = pd.read_csv(f"{D}/typologies.csv")
print("train:", tr.shape, "test:", te.shape, "typologies:", typ.shape)
print("typology unique:", tr["typologie"].nunique())
print("families:", tr["type_reclamation"].value_counts().to_dict())

# Label encode typology
le = LabelEncoder()
tr["typology_enc"] = le.fit_transform(tr["typologie"])
print("classes:", len(le.classes_))

# For each contact, get customer's past contact history
tr["dt"] = pd.to_datetime(tr["creation_date"])
te["dt"] = pd.to_datetime(te["creation_date"])

# Feature: customer's past contact counts by family
tr["fam"] = tr["type_reclamation"].map({"Réclamation technique": "RET", "Réclamation commerciale": "REC", "Résiliation": "RES"})

# Build past contact features efficiently
def build_past_features(df, history_df):
    """For each row in df, count past contacts per family in history_df"""
    results = []
    for _, row in df.iterrows():
        past = history_df[(history_df["msisdn"] == row["msisdn"]) & (history_df["dt"] < row["dt"])]
        d = {"contact_id": row["contact_id"]}
        for f in ["RET", "REC", "RES"]:
            d[f"past_{f}"] = (past["fam"] == f).sum()
        d["past_total"] = len(past)
        results.append(d)
    return pd.DataFrame(results)

cust_hist_tr = build_past_features(tr, tr)
cust_hist_te = build_past_features(te, tr)
tr = tr.merge(cust_hist_tr, on="contact_id", how="left")
te = te.merge(cust_hist_te, on="contact_id", how="left")

print("features built")

# Train LGB multiclass
feats = ["past_RET", "past_REC", "past_RES", "past_total", "plusieurs_lignes"]
feats = [f for f in feats if f in tr.columns]
X = tr[feats].fillna(0)
y = tr["typology_enc"]
Xte = te[feats].fillna(0)

params = dict(
    objective="multiclass", num_class=len(le.classes_),
    n_estimators=2000, learning_rate=0.05, num_leaves=63,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, n_jobs=2, random_state=42, verbose=-1,
)
model = lgb.LGBMClassifier(**params)
model.fit(X, y, eval_set=[(X, y)], eval_metric="multi_logloss",
          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])

# Predict
pred = model.predict_proba(Xte)
pred_class = pred.argmax(axis=1)
pred_typ = le.inverse_transform(pred_class)

# Submission
sub = te[["contact_id"]].copy()
sub["typologie"] = pred_typ
sub.to_csv("submission_t2_v2.csv", index=False)
print("saved submission_t2_v2.csv")
print(sub["typologie"].value_counts().head(10))