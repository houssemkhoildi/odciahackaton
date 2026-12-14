#!/usr/bin/env python3
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as AP

# Load enhanced frame
f = pd.read_parquet("t1_frame_lot_small.parquet")
train = f[(f["_split"] == "train") & (f["ligne_pdt"] == "FWA 5G")].copy()
test = f[(f["_split"] == "test") & (f["ligne_pdt"] == "FWA 5G")].copy()
y = train["churn_oct"].astype(int).values
print("FWA Train: {}, Test: {}, pos={}".format(train.shape, test.shape, y.sum()))

# Features
drop = {"msisdn", "ligne_pdt", "_split", "churn_oct", "churn_max", "churn_mobile"}
feats = [c for c in train.columns if c not in drop and train[c].notna().any() and train[c].nunique(dropna=False) > 1]
print("Features: {}".format(len(feats)))

X = train[feats].copy()
Xte = test[feats].copy()
cats = [c for c in X.columns if str(X[c].dtype) == "category"]
print("Cats: {}".format(cats))

# Target encoding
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
te_pred = np.zeros(len(test))
folds_ap = []

for fold, (a, b) in enumerate(skf.split(X, train["churn_oct"])):
    Xa, Xb = X.iloc[a].copy(), X.iloc[b].copy()
    ya, yb = train.iloc[a]["churn_oct"], train.iloc[b]["churn_oct"]
    Xt = Xte.copy()
    if cats:
        Xa, Xb, Xt = add_te(Xa, ya, Xb, Xt, cats, smoothing=50.0, seed=fold)
    num_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
    Xa_num, Xb_num, Xt_num = Xa[num_cols], Xb[num_cols], Xt[num_cols]
    
    target_col = "churn_oct"
    params = dict(
        n_estimators=5000, learning_rate=0.015, num_leaves=15,
        min_child_samples=150, min_child_weight=0.001,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.25,
        reg_alpha=1.0, reg_lambda=30.0,
        cat_smooth=50, cat_l2=20, max_cat_threshold=24,
        max_bin=127, scale_pos_weight=len(ya)/max(1, ya.sum()),
        n_jobs=2, random_state=42+fold, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(Xa_num, ya, eval_set=[(Xb_num, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(0)])
    pb = model.predict_proba(Xb_num)[:, 1]
    pt = model.predict_proba(Xt_num)[:, 1]
    oof[b] = pb
    te_pred += pt / 5
    folds_ap.append(AP(train.iloc[b][target_col], pb))
    print("  fold {}: AP={:.5f} iter={}".format(fold+1, folds_ap[-1], model.best_iteration_))

target_col = "churn_oct"
print("FWA OOF AP: {:.5f}  folds={}".format(AP(train[target_col], oof), folds_ap))

# Feature importance
gi = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=model.feature_name_)
print("\nTop 20 FWA features:")
print(gi.sort_values(ascending=False).head(20))

# Save
pd.DataFrame({"msisdn": test["msisdn"], "score": te_pred}).to_csv("submission_t1_fwa_final.csv", index=False)
print("\nSaved submission_t1_fwa_final.csv")