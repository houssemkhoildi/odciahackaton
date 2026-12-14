#!/usr/bin/env python3
"""
Memory-efficient panel training for T1.

Strategy: 
1. Build feature frame for each month 202602-202609 (new churn labels)
2. Train per-month models, then ensemble
3. Or: stack all months' (features, label) and train one model
"""
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as AP

pd.set_option("display.width", 220)

D1 = "data/t1"
KEYS = ["msisdn", "ligne_pdt"]

# Load T1 data
bss = pd.read_csv(f"{D1}/bss_history.csv", low_memory=False)
bss = bss[bss["month"] <= 202609].copy()
print("BSS:", bss.shape)

# Load base feature frame (September snapshot)
base = pd.read_parquet("t1_frame_oct4_full.parquet")
train_base = base[base["_split"] == "train"].copy()
test_base = base[base["_split"] == "test"].copy()
print("Base train:", train_base.shape, "test:", test_base.shape)

# Get October labels
oct_labels = pd.read_csv(f"{D1}/train.csv")[KEYS + ["churn_oct"]]
train_base = train_base.merge(oct_labels, on=KEYS, how="left")
y_oct = train_base["churn_oct"].astype(int)
print(f"October churn: {y_oct.sum()} / {len(y_oct)} = {y_oct.mean():.5f}")

# Get new churn labels for each month 202602-202609
print("\nComputing monthly new churn labels...")
for month in [202602, 202603, 202604, 202605, 202606, 202607, 202608, 202609]:
    curr = bss[bss["month"] == month]
    prev = bss[bss["month"] == month - 1]
    curr_churn = curr[(curr["churn_max"] == 1) | (curr["churn_mobile"] == 1)][KEYS].drop_duplicates()
    prev_active = prev[KEYS].drop_duplicates()
    new_churn = curr_churn.merge(prev_active, on=KEYS, how="inner")
    new_churn[f"churn_{month}"] = 1
    train_base = train_base.merge(new_churn[KEYS + [f"churn_{month}"]], on=KEYS, how="left")
    train_base[f"churn_{month}"] = train_base[f"churn_{month}"].fillna(0).astype("int8")
    print(f"  {month}: {train_base[f'churn_{month}'].sum()} new churners")

# Binary any-churn label (churned in ANY month)
churn_cols = [c for c in train_base.columns if c.startswith("churn_")]
y_any = (train_base[churn_cols].sum(axis=1) > 0).astype(int)
print(f"\nAny-churn positives: {y_any.sum()} / {len(y_any)} = {y_any.mean():.4f}")

# Features
drop = set(KEYS + ["_split"] + churn_cols)
feats = [c for c in train_base.columns if c not in drop and train_base[c].notna().any() and train_base[c].nunique(dropna=False) > 1]
print(f"Features: {len(feats)}")

X = train_base[feats].copy()
Xte = test_base[feats].copy()

# Target encoding for categorical
cats = [c for c in X.columns if str(X[c].dtype) == "category"]
print(f"Categorical: {cats}")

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

# Train on any-churn (more positives, better signal)
print("\n=== Training on ANY-CHURN (monthly panel) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_any = np.zeros(len(X))
te_any = np.zeros(len(Xte))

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
    oof_any[b] = pb
    te_any += pt / 5
    print(f"  fold {fold+1}: AP={AP(yb, pb):.5f}")

print(f"ANY-CHURN OOF AP: {AP(y_any, oof_any):.5f}")

# Now calibrate on October label
print("\n=== Calibrating on October label ===")
from sklearn.isotonic import IsotonicRegression
ir = IsotonicRegression(out_of_bounds="clip").fit(oof_any, y_oct)
oof_oct = ir.predict(oof_any)
te_oct = ir.predict(te_any)
print(f"Calibrated OOF AP (Oct): {AP(y_oct, oof_oct):.5f}")

# Save
pd.DataFrame({"msisdn": train_base["msisdn"], "y_oct": y_oct, "oof_any": oof_any, "oof_oct": oof_oct}).to_csv("t1_panel_oof.csv", index=False)
pd.DataFrame({"msisdn": test_base["msisdn"], "score": te_oct}).to_csv("t1_panel_submission.csv", index=False)
print("saved t1_panel_oof.csv and t1_panel_submission.csv")

# Also train directly on October with panel features as additional feature
print("\n=== Direct October training with panel score feature ===")
train_base["any_churn_score"] = oof_any
test_base["any_churn_score"] = te_any

X2 = train_base[feats + ["any_churn_score"]].copy()
Xte2 = test_base[feats + ["any_churn_score"]].copy()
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
    print(f"  fold {fold+1}: AP={AP(yb, pb):.5f}")

print(f"Panel-augmented Oct OOF AP: {AP(y_oct, oof2):.5f}")

pd.DataFrame({"msisdn": train_base["msisdn"], "y": y_oct, "oof": oof2}).to_csv("t1_panel_oct_oof.csv", index=False)
pd.DataFrame({"msisdn": test_base["msisdn"], "score": te_pred2}).to_csv("t1_panel_oct_submission.csv", index=False)
print("saved t1_panel_oct_oof.csv and t1_panel_oct_submission.csv")