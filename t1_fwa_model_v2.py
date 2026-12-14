#!/usr/bin/env python3
"""
FWA 5G dedicated model - moderate regularization, feature selection.
Target: improve FWA from 0.14 to 0.20+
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

# Load base frame
base = pd.read_parquet("t1_frame_oct4_full.parquet")
print("Base:", base.shape)

# Filter FWA only
train = base[(base["_split"] == "train") & (base["ligne_pdt"] == "FWA 5G")].copy()
test = base[(base["_split"] == "test") & (base["ligne_pdt"] == "FWA 5G")].copy()
print(f"FWA train: {train.shape}, test: {test.shape}")

y = train["churn_oct"].astype(int).values
print(f"Positives: {y.sum()} / {len(y)} = {y.mean():.5f}")

# Features
drop = {*KEYS, "_split", "churn_oct", "ligne_pdt"}
feats = [c for c in train.columns if c not in drop and train[c].notna().any() and train[c].nunique(dropna=False) > 1]
print(f"Raw features: {len(feats)}")

X = train[feats].copy()
Xte = test[feats].copy()

# Target encoding for categoricals
cats = [c for c in X.columns if str(X[c].dtype) == "category"]
print(f"Categorical: {cats}")

def add_te(Xa, ya, Xb, Xt, cats, smoothing=50.0, seed=42):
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

for fold, (a, b) in enumerate(skf.split(X, y)):
    Xa, Xb = X.iloc[a].copy(), X.iloc[b].copy()
    ya, yb = y[a], y[b]
    Xt = Xte.copy()
    if cats:
        Xa, Xb, Xt = add_te(Xa, ya, Xb, Xt, cats, smoothing=50.0, seed=fold)
    num_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
    Xa_num, Xb_num, Xt_num = Xa[num_cols], Xb[num_cols], Xt[num_cols]
    
    # Moderate FWA params - not too aggressive
    params = dict(
        n_estimators=5000, learning_rate=0.015, num_leaves=15,
        min_child_samples=100, min_child_weight=0.001,
        subsample=0.85, subsample_freq=1,
        colsample_bytree=0.30,
        reg_alpha=0.5, reg_lambda=15.0,
        cat_smooth=50, cat_l2=20, max_cat_threshold=24,
        max_bin=127,
        # No scale_pos_weight - let the data speak
        n_jobs=2, random_state=42 + fold, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(Xa_num, ya, eval_set=[(Xb_num, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(0)])
    pb = model.predict_proba(Xb_num)[:, 1]
    pt = model.predict_proba(Xt_num)[:, 1]
    oof[b] = pb
    te_pred += pt / 5
    folds_ap.append(AP(yb, pb))
    print(f"  fold {fold+1}: AP={folds_ap[-1]:.5f} iter={model.best_iteration_}")

print(f"FWA OOF AP: {AP(y, oof):.5f}  folds={folds_ap}")

# Feature importance
gi = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=model.feature_name_)
print("\nTop 30 FWA features:")
print(gi.sort_values(ascending=False).head(30))

# Save FWA predictions
pd.DataFrame({"msisdn": train["msisdn"], "y": y, "oof": oof}).to_csv("t1_fwa_oof.csv", index=False)
pd.DataFrame({"msisdn": test["msisdn"], "score": te_pred}).to_csv("t1_fwa_submission.csv", index=False)
print("\nsaved t1_fwa_oof.csv and t1_fwa_submission.csv")

# Combine with previous best (t1_v3_oof.csv which has 0.4936 overall)
print("\n=== Combining with previous best ===")
t1_oof = pd.read_csv("t1_v3_oof.csv")
t1_train = pd.read_csv(f"{D1}/train.csv")[["msisdn", "ligne_pdt"]]
t1_oof = t1_oof.merge(t1_train, on="msisdn")

fwa_oof_df = pd.read_csv("t1_fwa_oof.csv")
# t1_v3_oof has oof_selected column - use that for Mobile, new FWA for FWA
combined = t1_oof[["msisdn", "oof_selected", "ligne_pdt"]].copy()
combined = combined.merge(fwa_oof_df[["msisdn", "oof"]].rename(columns={"oof": "oof_fwa"}), on="msisdn", how="left")
combined["oof_combined"] = combined["oof_selected"]
fwa_mask = combined["ligne_pdt"] == "FWA 5G"
combined.loc[fwa_mask, "oof_combined"] = combined.loc[fwa_mask, "oof_fwa"]

y_all = pd.read_csv(f"{D1}/train.csv").set_index("msisdn").loc[combined["msisdn"]]["churn_oct"]
print(f"Combined OOF AP: {AP(y_all, combined['oof_combined']):.5f}")

# Combined submission
test_sub = pd.read_csv("data/t1/sample_submission.csv")
fwa_sub = pd.DataFrame({"msisdn": test["msisdn"], "score": te_pred})
test_sub = test_sub.merge(fwa_sub, on="msisdn", how="left", suffixes=("", "_fwa"))
prev_sub = pd.read_csv("submission_t1_v3.csv")
test_sub = test_sub.merge(prev_sub[["msisdn", "score"]], on="msisdn", how="left", suffixes=("", "_prev"))
test_sub["score_final"] = test_sub["score"]
test_sub.loc[test_sub["score"].isna(), "score_final"] = test_sub.loc[test_sub["score"].isna(), "score_prev"]
test_sub["score_final"] = test_sub["score_final"].fillna(0.026).clip(0, 1)
test_sub[["msisdn", "score_final"]].rename(columns={"score_final": "score"}).to_csv("submission_t1_fwa_v2.csv", index=False)
print("saved submission_t1_fwa_v2.csv")

# Also save just the FWA submission for reference
pd.DataFrame({"msisdn": test["msisdn"], "score": te_pred}).to_csv("submission_t1_fwa_only.csv", index=False)
print("saved submission_t1_fwa_only.csv")