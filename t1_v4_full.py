import gc
import os
import subprocess
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

S3 = "s3://odc-hackathon-tn-2026-assets/Data/competition/t1_churn/"
D = "data/t1/"
os.makedirs(D, exist_ok=True)

if not os.path.exists(D + "bss_history.csv"):
    subprocess.run(["aws", "s3", "cp", S3, D, "--recursive", "--region", "eu-north-1"], check=True)

key = ["msisdn", "ligne_pdt"]
cats = [
    "offer_name", "type_offre", "prgname", "contract_status",
    "localisation", "site", "entity_type_name",
]

raw_cols = pd.read_csv(D + "bss_history.csv", nrows=0).columns.tolist()
drop_init = [c for c in ["entity_name"] if c in raw_cols]
base_nums = [c for c in raw_cols if c not in ["month"] + key + cats + drop_init]

def to_ym_idx(s):
    ym = pd.to_numeric(s, errors="coerce")
    y = (ym // 100).astype("float64")
    m = (ym % 100).astype("float64")
    return y * 12.0 + (m - 1.0)

print("1/4 Reading bss_history (<= 202609)...", flush=True)
parts = []
for ch in pd.read_csv(D + "bss_history.csv", chunksize=200_000, low_memory=False):
    ym = pd.to_numeric(ch["month"], errors="coerce")
    ch = ch[ym <= 202609].copy()
    ch["_ym"] = ym[ym <= 202609]
    if drop_init:
        ch = ch.drop(columns=[c for c in drop_init if c in ch.columns])
    for c in base_nums:
        if c in ch.columns:
            ch[c] = pd.to_numeric(ch[c], errors="coerce").astype("float32")
    ch["_m_idx"] = to_ym_idx(ch["_ym"]).astype("float32")
    parts.append(ch)

h = pd.concat(parts, ignore_index=True).sort_values(key + ["_m_idx"])
del parts
gc.collect()

nums = [c for c in base_nums if c in h.columns]
if "churn_max" in h.columns and "churn_mobile" in h.columns:
    h["churn_any"] = h[["churn_max", "churn_mobile"]].max(axis=1).astype("float32")
    nums.append("churn_any")

print("2/4 Aggregating temporal & behavioral features...", flush=True)
g = h.groupby(key, sort=False)

ref_idx = 2026.0 * 12.0 + (9.0 - 1.0)  # Sep 2026
last_df = g.tail(1).copy()
last_df["gap_months"] = (ref_idx - last_df["_m_idx"]).astype("float32")

keep_last = [c for c in nums + cats + ["gap_months"] if c in last_df.columns]
F = last_df.set_index(key)[keep_last].copy()
F["n_months"] = g.size().astype("float32")

# t-1 (previous month) snapshot
prev_df = g.nth(-2).reset_index()
if len(prev_df) > 0:
    prev_keep = key + [c for c in nums if c in prev_df.columns]
    prev_sub = prev_df[prev_keep].drop_duplicates(subset=key).set_index(key)
    prev_sub = prev_sub.add_suffix("_prev").astype("float32")
    F = F.join(prev_sub)
    del prev_sub

# Full-history stats
agg = g[nums].agg(["mean", "max", "min", "std"]).astype("float32")
agg.columns = [f"{col}_{stat}" for col, stat in agg.columns]
F = F.join(agg)
del agg

# Last 3 months (Jul-Sep 2026 => >= 202607)
h3 = h[h["_ym"] >= 202607]
if len(h3) > 0:
    last3 = h3.groupby(key)[nums].agg(["mean", "max", "min"]).astype("float32")
    last3.columns = [f"{col}_{stat}_3m" for col, stat in last3.columns]
    F = F.join(last3)
    del last3

# Trend, diff & ratio features
eps = 1e-3
trend_candidates = [
    c for c in [
        "revenu_total", "total_recharge", "usage_voix", "total_usage_data",
        "arpu", "total_contacts", "incoming_contacts", "total_sos"
    ] if c in F.columns
]
for c in trend_candidates:
    if f"{c}_mean" in F.columns:
        F[f"{c}_diff_mean"] = (F[c] - F[f"{c}_mean"]).astype("float32")
        F[f"{c}_ratio_mean"] = ((F[c] + eps) / (F[f"{c}_mean"].abs() + eps)).astype("float32")
    if f"{c}_mean_3m" in F.columns:
        F[f"{c}_diff_3m"] = (F[c] - F[f"{c}_mean_3m"]).astype("float32")
        F[f"{c}_ratio_3m"] = ((F[c] + eps) / (F[f"{c}_mean_3m"].abs() + eps)).astype("float32")
    if f"{c}_prev" in F.columns:
        F[f"{c}_diff_prev"] = (F[c] - F[f"{c}_prev"]).astype("float32")
        F[f"{c}_ratio_prev"] = ((F[c] + eps) / (F[f"{c}_prev"].abs() + eps)).astype("float32")
    F[f"{c}_is_zero_last"] = (F[c].fillna(0) <= 0).astype("float32")

del h, h3, g, last_df, prev_df
gc.collect()

print("3/4 Joining train & test with out-of-fold target encoding...", flush=True)
train = pd.read_csv(D + "train.csv", low_memory=False)
test = pd.read_csv(D + "test.csv", low_memory=False)
sample_sub = pd.read_csv(D + "sample_submission.csv", low_memory=False)

target_col = next((c for c in train.columns if c not in test.columns), "churn_oct")
y = train[target_col].astype(int).values
prior = float(np.mean(y))

join_keys = [k for k in key if k in train.columns and k in F.index.names]
data = pd.concat([train, test], ignore_index=True).join(F, on=join_keys)
del F
gc.collect()

cat_cols = [c for c in cats + ["ligne_pdt"] if c in data.columns]
for c in cat_cols:
    s_str = data[c].astype(str)
    freq = s_str.value_counts()
    data[f"{c}_freq"] = s_str.map(freq).astype("float32")
    data[c] = data[c].astype("category")

drop_cols = [c for c in ["msisdn", target_col] if c in data.columns]
X_base = data.drop(columns=drop_cols)

n_train = len(train)
Xtr_base = X_base.iloc[:n_train].copy()
Xte_base = X_base.iloc[n_train:].copy()
del X_base, data
gc.collect()

# Smoothed out-of-fold target encoding for categorical columns
te_cols = [c for c in ["site", "offer_name", "type_offre", "contract_status", "localisation", "ligne_pdt"] if c in Xtr_base.columns]
smooth = 20.0

Xtr = Xtr_base.copy()
Xte = Xte_base.copy()
for c in te_cols:
    Xtr[f"{c}_te"] = np.nan
    tr_s = Xtr_base[c].astype(str)
    te_s = Xte_base[c].astype(str)
    stats_all = pd.DataFrame({"y": y, "grp": tr_s}).groupby("grp")["y"].agg(["count", "mean"])
    smooth_all = (stats_all["count"] * stats_all["mean"] + smooth * prior) / (stats_all["count"] + smooth)
    Xte[f"{c}_te"] = te_s.map(smooth_all).fillna(prior).astype("float32")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(Xtr_base, y))

for tr_idx, va_idx in splits:
    for c in te_cols:
        tr_s = Xtr_base[c].iloc[tr_idx].astype(str)
        va_s = Xtr_base[c].iloc[va_idx].astype(str)
        st = pd.DataFrame({"y": y[tr_idx], "grp": tr_s}).groupby("grp")["y"].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + smooth * prior) / (st["count"] + smooth)
        Xtr.iloc[va_idx, Xtr.columns.get_loc(f"{c}_te")] = va_s.map(sm).fillna(prior).astype("float32")

for c in te_cols:
    Xtr[f"{c}_te"] = Xtr[f"{c}_te"].fillna(prior).astype("float32")

# Numeric-encoded copy for XGBoost
Xtr_num = Xtr.copy()
Xte_num = Xte.copy()
for c in cat_cols:
    Xtr_num[c] = Xtr_num[c].astype("category").cat.codes.replace(-1, np.nan).astype("float32")
    Xte_num[c] = Xte_num[c].astype("category").cat.codes.replace(-1, np.nan).astype("float32")

print("4/4 Training LightGBM & XGBoost 5-fold CV...", flush=True)
lgb_oof = np.zeros(n_train, dtype=np.float64)
xgb_oof = np.zeros(n_train, dtype=np.float64)
lgb_pred = np.zeros(len(test), dtype=np.float64)
xgb_pred = np.zeros(len(test), dtype=np.float64)

for fold_i, (tr_idx, va_idx) in enumerate(splits):
    m_lgb = lgb.LGBMClassifier(
        n_estimators=2500,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42 + fold_i,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb.fit(
        Xtr.iloc[tr_idx],
        y[tr_idx],
        eval_set=[(Xtr.iloc[va_idx], y[va_idx])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    lgb_oof[va_idx] = m_lgb.predict_proba(Xtr.iloc[va_idx])[:, 1]
    lgb_pred += m_lgb.predict_proba(Xte)[:, 1] / len(splits)

    m_xgb = xgb.XGBClassifier(
        n_estimators=2500,
        learning_rate=0.02,
        max_depth=6,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=100,
        random_state=142 + fold_i,
        n_jobs=-1,
    )
    m_xgb.fit(
        Xtr_num.iloc[tr_idx],
        y[tr_idx],
        eval_set=[(Xtr_num.iloc[va_idx], y[va_idx])],
        verbose=False,
    )
    xgb_oof[va_idx] = m_xgb.predict_proba(Xtr_num.iloc[va_idx])[:, 1]
    xgb_pred += m_xgb.predict_proba(Xte_num)[:, 1] / len(splits)

    s_l = average_precision_score(y[va_idx], lgb_oof[va_idx])
    s_x = average_precision_score(y[va_idx], xgb_oof[va_idx])
    print(f"Fold {fold_i} | LGB PR-AUC: {s_l:.5f} | XGB PR-AUC: {s_x:.5f}", flush=True)

score_lgb = average_precision_score(y, lgb_oof)
score_xgb = average_precision_score(y, xgb_oof)
print(f"Full OOF LGB PR-AUC: {score_lgb:.5f}")
print(f"Full OOF XGB PR-AUC: {score_xgb:.5f}")

best_w = 1.0
best_oof = score_lgb
for w in np.linspace(0.0, 1.0, 21):
    sc = average_precision_score(y, w * lgb_oof + (1.0 - w) * xgb_oof)
    if sc > best_oof:
        best_oof = sc
        best_w = w

print(f"Best Blend ({best_w:.2f} LGB + {1.0 - best_w:.2f} XGB) OOF PR-AUC: {best_oof:.5f}")
final_test_pred = np.clip(best_w * lgb_pred + (1.0 - best_w) * xgb_pred, 0.0, 1.0)

sub_cols = list(sample_sub.columns)
id_col = sub_cols[0]
pred_col = sub_cols[-1]

pred_df = pd.DataFrame({id_col: test[id_col].values, pred_col: final_test_pred})
pred_agg = pred_df.groupby(id_col, as_index=False)[pred_col].mean()

sub = sample_sub[[id_col]].merge(pred_agg, on=id_col, how="left")
sub[pred_col] = sub[pred_col].fillna(float(np.mean(final_test_pred)))

assert len(sub) == len(sample_sub), f"Row mismatch: {len(sub)} != {len(sample_sub)}"
assert sub[pred_col].isna().sum() == 0, "NaNs found in final submission"

out_name = "submission_t1_v4.csv"
sub.to_csv(out_name, index=False)
print(f"Saved {out_name} with shape {sub.shape}")
print(sub[pred_col].describe())
print(sub.head(10))
