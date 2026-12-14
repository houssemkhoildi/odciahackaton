import glob
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

DATA_DIR = "data/t1"
files = glob.glob(os.path.join(DATA_DIR, "**", "*.csv*"), recursive=True)
print("Found files:", files)

def find_file(keyword):
    matches = sorted(f for f in files if keyword in os.path.basename(f).lower())
    if not matches:
        raise FileNotFoundError(f"No file matching '{keyword}' in {DATA_DIR}")
    return matches[0]

train = pd.read_csv(find_file("train"))
test = pd.read_csv(find_file("test"))
sub = pd.read_csv(find_file("sample"))

keys = list(sub.columns[:-1])
pred_col = sub.columns[-1]

extra_cols = [c for c in train.columns if c not in test.columns]
target_col = next((c for c in extra_cols if "churn" in c.lower()), extra_cols[-1])
print(f"Keys: {keys} | Target: {target_col} | Pred col: {pred_col}")

y = train[target_col].astype(int)

# Exclude target, leak-prone/future columns, and IDs from raw features
leak_or_id = set(keys + [target_col, "msisdn", "month", "date"])
base_feats = [c for c in test.columns if c in train.columns and c not in leak_or_id]

X_train = train[base_feats].copy()
X_test = test[base_feats].copy()

# Optional: aggregate bss_history safely if present (only numeric/categorical summaries)
hist_matches = [f for f in files if "history" in os.path.basename(f).lower()]
if hist_matches:
    hist_path = hist_matches[0]
    print("Aggregating history from:", hist_path)
    join_keys = [k for k in keys if k in pd.read_csv(hist_path, nrows=0).columns]
    if join_keys:
        num_sums = {}
        chunk_aggs = []
        for chunk in pd.read_csv(hist_path, chunksize=200_000, low_memory=False):
            # Drop obvious target/label columns if present in history
            safe_num_cols = [
                c for c in chunk.select_dtypes(include=[np.number]).columns
                if c not in join_keys and "churn" not in c.lower() and "target" not in c.lower()
            ]
            if not safe_num_cols:
                continue
            grp = chunk.groupby(join_keys, dropna=False)[safe_num_cols].agg(["mean", "sum", "last"])
            grp.columns = [f"hist_{col}_{stat}" for col, stat in grp.columns]
            chunk_aggs.append(grp.reset_index())

        if chunk_aggs:
            hist_df = pd.concat(chunk_aggs, ignore_index=True)
            agg_map = {c: "mean" for c in hist_df.columns if c not in join_keys}
            hist_final = hist_df.groupby(join_keys, dropna=False, as_index=False).agg(agg_map)

            X_train = pd.concat([train[keys], X_train], axis=1).merge(hist_final, on=join_keys, how="left").drop(columns=keys, errors="ignore")
            X_test = pd.concat([test[keys], X_test], axis=1).merge(hist_final, on=join_keys, how="left").drop(columns=keys, errors="ignore")

# Encode categoricals consistently across train & test
for col in X_train.columns:
    if not pd.api.types.is_numeric_dtype(X_train[col]):
        if X_train[col].nunique(dropna=True) > 1000:
            X_train.drop(columns=[col], inplace=True)
            X_test.drop(columns=[col], inplace=True)
        else:
            cats = pd.concat([X_train[col], X_test[col]], axis=0).dropna().astype(str).unique()
            cat_dtype = pd.CategoricalDtype(categories=cats)
            X_train[col] = X_train[col].astype(str).where(X_train[col].notna(), np.nan).astype(cat_dtype)
            X_test[col] = X_test[col].astype(str).where(X_test[col].notna(), np.nan).astype(cat_dtype)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))
pr_scores = []

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y), 1):
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train.iloc[tr_idx], y.iloc[tr_idx])
    va_prob = model.predict_proba(X_train.iloc[va_idx])[:, 1]
    oof_preds[va_idx] = va_prob
    score = average_precision_score(y.iloc[va_idx], va_prob)
    pr_scores.append(score)
    test_preds += model.predict_proba(X_test)[:, 1] / skf.n_splits

print(f"5-Fold CV PR-AUC: {np.mean(pr_scores):.5f} (+/- {np.std(pr_scores):.5f})")

test_with_pred = test[keys].copy()
test_with_pred[pred_col] = test_preds

agg_pred = test_with_pred.groupby(keys, dropna=False, as_index=False)[pred_col].mean()
submission = sub[keys].merge(agg_pred, on=keys, how="left")

if submission[pred_col].isna().any():
    submission[pred_col] = submission[pred_col].fillna(float(np.mean(test_preds)))

assert len(submission) == len(sub), f"Row mismatch: {len(submission)} vs {len(sub)}"
submission.to_csv("submission_t1.csv", index=False)
print("Saved submission_t1.csv successfully. Shape:", submission.shape)
print(submission.head())
