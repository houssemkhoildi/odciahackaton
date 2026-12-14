#!/usr/bin/env python3
"""
Panel training: train on union of all monthly new-churn labels.

Strategy: binary label = 1 if churned in ANY month 202602-202610, 0 otherwise.
This gives ~40k positives vs ~70k negatives (much better than 2.6%).
Then predict October specifically by using month as a feature or by training
on each month separately and ensembling.
"""
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as AP

pd.set_option("display.width", 220)

tr = pd.read_parquet("t1_panel_train.parquet")
te = pd.read_parquet("t1_panel_test.parquet")
print("train:", tr.shape, "test:", te.shape)

# Binary any-churn label
churn_cols = [c for c in tr.columns if c.startswith("churn_")]
y_any = (tr[churn_cols].sum(axis=1) > 0).astype(int)
print(f"any-churn positives: {y_any.sum()} / {len(y_any)} = {y_any.mean():.4f}")

# Features
drop = {"msisdn", "ligne_pdt", "_split"} | set(churn_cols)
feats = [c for c in tr.columns if c not in drop and tr[c].notna().any() and tr[c].nunique(dropna=False) > 1]
print(f"features: {len(feats)}")

X = tr[feats]
Xte = te[feats]

# Target encoding for high-card categoricals
cats = [c for c in X.columns if str(X[c].dtype) == "category"]
print(f"categorical: {cats}")

def add_te(Xa, ya, Xb, Xt, cats, smoothing=20.0, seed=42):
    for c in cats:
        tmp = pd.DataFrame({"cat": Xa[c].astype(str), "y": ya})
        m = tmp.groupby("cat")["y"].agg(["mean", "count"])
        prior = ya.mean()
        m["smooth"] = (m["mean"] * m["count"] + prior * smoothing) / (m["count"] + smoothing)
        mapping = m["smooth"].to_dict()
        for df in (Xa, Xb, Xt):
            df[f"{c}_te"] = df[c].astype(str).map(mapping).fillna(prior).astype("float32")
    return Xa, Xb, Xt

# 5-fold CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
te_pred = np.zeros(len(Xte))
folds_ap = []

for fold, (a, b) in enumerate(skf.split(X, y_any)):
    Xa, Xb = X.iloc[a].copy(), X.iloc[b].copy()
    ya, yb = y_any.iloc[a], y_any.iloc[b]
    Xt = Xte.copy()
    if cats:
        Xa, Xb, Xt = add_te(Xa, ya, Xb, Xt, cats, smoothing=20.0, seed=fold)
    num_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
    Xa_num, Xb_num, Xt_num = Xa[num_cols], Xb[num_cols], Xt[num_cols]
    
    params = dict(
        n_estimators=5000, learning_rate=0.015, num_leaves=31,
        min_child_samples=80, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.45, reg_alpha=0.1, reg_lambda=5.0,
        cat_smooth=30, cat_l2=10, max_cat_threshold=32,
        n_jobs=2, random_state=42 + fold, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(Xa_num, ya, eval_set=[(Xb_num, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    pb = model.predict_proba(Xb_num)[:, 1]
    pt = model.predict_proba(Xt_num)[:, 1]
    oof[b] = pb
    te_pred += pt / 5
    folds_ap.append(AP(yb, pb))
    print(f"fold {fold+1}: AP={folds_ap[-1]:.5f} iter={model.best_iteration_}")

print(f"OOF AP (any-churn): {AP(y_any, oof):.5f}  folds={folds_ap}")

# Now train October-specific: use the any-churn model as base, then calibrate on Oct label
y_oct = tr["churn_oct"].astype(int)
print(f"\nOctober churn: {y_oct.sum()} / {len(y_oct)} = {y_oct.mean():.5f}")

# Isotonic calibration on OOF scores
from sklearn.isotonic import IsotonicRegression
ir = IsotonicRegression(out_of_bounds="clip").fit(oof, y_oct)
oof_oct = ir.predict(oof)
te_oct = ir.predict(te_pred)
print(f"Calibrated OOF AP (Oct): {AP(y_oct, oof_oct):.5f}")

# Save
pd.DataFrame({"msisdn": tr["msisdn"], "y_oct": y_oct, "oof_any": oof, "oof_oct": oof_oct}).to_csv("t1_panel_oof.csv", index=False)
pd.DataFrame({"msisdn": te["msisdn"], "score": te_oct}).to_csv("t1_panel_submission.csv", index=False)
print("saved t1_panel_oof.csv and t1_panel_submission.csv")

# Also try: train directly on October label with all data (standard approach)
# but with the panel positives as additional training rows
print("\n=== Direct October training with panel positives ===")
# Weight samples: panel positives get weight 1.0, October positives weight 1.0, negatives weight 0.5
# Actually let's just use the any-churn model's predictions as an additional feature
tr["any_churn_score"] = oof
te["any_churn_score"] = te_pred

X2 = tr[feats + ["any_churn_score"]]
Xte2 = te[feats + ["any_churn_score"]]
if cats:
    X2, _, Xte2 = add_te(X2, y_oct, X2, Xte2, cats, smoothing=20.0, seed=99)
num_cols2 = [c for c in X2.columns if str(X2[c].dtype) != "category"]

skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
oof2 = np.zeros(len(X2))
te_pred2 = np.zeros(len(Xte2))
for fold, (a, b) in enumerate(skf2.split(X2, y_oct)):
    Xa, Xb = X2.iloc[a][num_cols2], X2.iloc[b][num_cols2]
    ya, yb = y_oct.iloc[a], y_oct.iloc[b]
    Xt = Xte2[num_cols2]
    params = dict(
        n_estimators=5000, learning_rate=0.015, num_leaves=31,
        min_child_samples=80, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.45, reg_alpha=0.1, reg_lambda=5.0,
        cat_smooth=30, cat_l2=10, max_cat_threshold=32,
        n_jobs=2, random_state=100 + fold, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    pb = model.predict_proba(Xb)[:, 1]
    pt = model.predict_proba(Xt)[:, 1]
    oof2[b] = pb
    te_pred2 += pt / 5
    print(f"fold {fold+1}: AP={AP(yb, pb):.5f}")

print(f"Panel-augmented Oct OOF AP: {AP(y_oct, oof2):.5f}")

pd.DataFrame({"msisdn": tr["msisdn"], "y": y_oct, "oof": oof2}).to_csv("t1_panel_oct_oof.csv", index=False)
pd.DataFrame({"msisdn": te["msisdn"], "score": te_pred2}).to_csv("t1_panel_oct_submission.csv", index=False)
print("saved t1_panel_oct_oof.csv and t1_panel_oct_submission.csv")
