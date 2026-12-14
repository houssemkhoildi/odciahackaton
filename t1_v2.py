import glob
import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

DATA_DIR = "data/t1"
files = glob.glob(os.path.join(DATA_DIR, "**", "*.csv*"), recursive=True)

def find_file(keyword):
    matches = sorted(f for f in files if keyword in os.path.basename(f).lower())
    if not matches:
        raise FileNotFoundError(f"No file matching '{keyword}' in {DATA_DIR}")
    return matches[0]

train = pd.read_csv(find_file("train"), low_memory=False)
test = pd.read_csv(find_file("test"), low_memory=False)
sub = pd.read_csv(find_file("sample"), low_memory=False)

keys = list(sub.columns[:-1])
pred_col = sub.columns[-1]

extra_cols = [c for c in train.columns if c not in test.columns]
target_col = next((c for c in extra_cols if "churn" in c.lower()), extra_cols[-1])
y = train[target_col].astype(int).values
prior = float(np.mean(y))
print(f"Keys: {keys} | Target: {target_col} | Positive rate: {prior:.4f}")

# Base features (exclude keys, target, and obvious post-cutoff/ID columns)
exclude_base = set(keys + [target_col, "msisdn"])
base_cols = [c for c in test.columns if c in train.columns and c not in exclude_base]

X_train = train[base_cols].copy()
X_test = test[base_cols].copy()

# Aggregate bss_history with temporal & behavioral signals
hist_matches = [f for f in files if "history" in os.path.basename(f).lower()]
if hist_matches:
    hist_path = hist_matches[0]
    hist_cols = pd.read_csv(hist_path, nrows=0).columns.tolist()
    join_keys = [k for k in keys if k in hist_cols]
    if not join_keys and "msisdn" in hist_cols and "msisdn" in train.columns:
        join_keys = ["msisdn"]

    time_col = next((c for c in ["month", "date", "mois"] if c in hist_cols), None)

    chunks = []
    for ch in pd.read_csv(hist_path, chunksize=250_000, low_memory=False):
        # Drop any target/label leakage columns if present
        bad_cols = [c for c in ch.columns if "churn" in c.lower() or "target" in c.lower()]
        if bad_cols:
            ch = ch.drop(columns=bad_cols)
        if time_col and time_col in ch.columns:
            ch["_t"] = pd.to_datetime(ch[time_col].astype(str), errors="coerce")
            # Fallback if YYYYMM string
            mask_na = ch["_t"].isna()
            if mask_na.any():
                ch.loc[mask_na, "_t"] = pd.to_datetime(
                    ch.loc[mask_na, time_col].astype(str).str.slice(0, 6) + "01",
                    format="%Y%m%d",
                    errors="coerce",
                )
        chunks.append(ch)

    hist = pd.concat(chunks, ignore_index=True)

    if "_t" in hist.columns and hist["_t"].notna().any():
        # Filter out October+ if present to prevent leakage
        max_valid_dt = pd.Timestamp("2026-09-30")
        if hist["_t"].max() > max_valid_dt:
            hist = hist[hist["_t"] <= max_valid_dt].copy()
        hist = hist.sort_values(join_keys + ["_t"])
    else:
        hist["_t"] = np.arange(len(hist))

    num_cols = [
        c for c in hist.select_dtypes(include=[np.number]).columns
        if c not in join_keys
    ]

    # Last row and second-to-last row per entity
    last_rows = hist.groupby(join_keys, dropna=False, as_index=False).tail(1)
    prev_rows = (
        hist.groupby(join_keys, dropna=False)
        .apply(lambda g: g.iloc[-2:-1] if len(g) >= 2 else g.iloc[:0], include_groups=False)
        .reset_index()
    )

    # Aggregations across history
    agg_dict = {"_t": "count"}
    for c in num_cols:
        agg_dict[c] = ["mean", "std", "min", "max", "sum"]

    grp = hist.groupby(join_keys, dropna=False).agg(agg_dict)
    grp.columns = [
        "hist_n_months" if col == "_t" else f"h_{col}_{stat}"
        for col, stat in grp.columns
    ]
    grp = grp.reset_index()

    # Attach last values
    last_keep = join_keys + [c for c in num_cols if c in last_rows.columns]
    last_ren = {c: f"h_last_{c}" for c in num_cols if c in last_rows.columns}
    grp = grp.merge(last_rows[last_keep].rename(columns=last_ren), on=join_keys, how="left")

    # Attach previous month values & deltas/ratios
    if len(prev_rows) > 0:
        prev_keep = [k for k in join_keys if k in prev_rows.columns] + [c for c in num_cols if c in prev_rows.columns]
        prev_ren = {c: f"h_prev_{c}" for c in num_cols if c in prev_rows.columns}
        grp = grp.merge(
            prev_rows[prev_keep].drop_duplicates(subset=[k for k in join_keys if k in prev_rows.columns]).rename(columns=prev_ren),
            on=[k for k in join_keys if k in prev_rows.columns],
            how="left",
        )
        for c in num_cols:
            lc, pc, mc = f"h_last_{c}", f"h_prev_{c}", f"h_{c}_mean"
            if lc in grp.columns and pc in grp.columns:
                grp[f"h_diff_last_prev_{c}"] = grp[lc] - grp[pc]
                grp[f"h_ratio_last_prev_{c}"] = (grp[lc] + 1e-5) / (grp[pc].abs() + 1e-5)
            if lc in grp.columns and mc in grp.columns:
                grp[f"h_ratio_last_mean_{c}"] = (grp[lc] + 1e-5) / (grp[mc].abs() + 1e-5)

    # Zero-activity streaks on recharge / data / voice if present
    for key_metric in ["total_recharge", "revenu_total", "total_usage_data", "usage_voix"]:
        if key_metric in hist.columns:
            zero_df = (
                hist.assign(_is_zero=(pd.to_numeric(hist[key_metric], errors="coerce").fillna(0) <= 0).astype(float))
                .groupby(join_keys, dropna=False)["_is_zero"]
                .agg(zero_rate=lambda s: float(s.tail(3).mean()), zero_last=lambda s: float(s.iloc[-1]))
                .reset_index()
                .rename(columns={
                    "zero_rate": f"h_zero3m_{key_metric}",
                    "zero_last": f"h_zerolast_{key_metric}",
                })
            )
            grp = grp.merge(zero_df, on=join_keys, how="left")

    # Merge onto train and test
    tr_keys = train[join_keys].copy()
    te_keys = test[join_keys].copy()
    X_train = tr_keys.merge(grp, on=join_keys, how="left").drop(columns=join_keys).join(X_train)
    X_test = te_keys.merge(grp, on=join_keys, how="left").drop(columns=join_keys).join(X_test)

# Separate numeric vs categorical columns
cat_cols = []
num_feature_cols = []
for col in X_train.columns:
    if pd.api.types.is_numeric_dtype(X_train[col]) or pd.api.types.is_bool_dtype(X_train[col]):
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce").astype(np.float32)
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce").astype(np.float32)
        num_feature_cols.append(col)
    else:
        X_train[col] = X_train[col].astype(str).replace({"nan": np.nan, "None": np.nan})
        X_test[col] = X_test[col].astype(str).replace({"nan": np.nan, "None": np.nan})
        cat_cols.append(col)

# Out-of-fold smoothed target encoding for categoricals (handles high cardinality safely)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_te_train = pd.DataFrame(index=X_train.index)
oof_te_test = pd.DataFrame(index=X_test.index)

smoothing = 20.0
for col in cat_cols:
    te_tr = np.full(len(X_train), prior, dtype=np.float32)
    te_te_folds = np.zeros(len(X_test), dtype=np.float32)

    for tr_idx, va_idx in skf.split(X_train, y):
        s_tr = X_train[col].iloc[tr_idx]
        y_tr = y[tr_idx]
        stats = pd.DataFrame({"c": s_tr, "y": y_tr}).dropna().groupby("c")["y"].agg(["count", "mean"])
        smooth_map = ((stats["count"] * stats["mean"] + smoothing * prior) / (stats["count"] + smoothing)).to_dict()

        te_tr[va_idx] = X_train[col].iloc[va_idx].map(smooth_map).fillna(prior).astype(np.float32).values
        te_te_folds += X_test[col].map(smooth_map).fillna(prior).astype(np.float32).values / skf.n_splits

    oof_te_train[f"te_{col}"] = te_tr
    oof_te_test[f"te_{col}"] = te_te_folds

# Prepare LightGBM categoricals
for col in cat_cols:
    all_cats = pd.concat([X_train[col], X_test[col]], axis=0).dropna().unique()
    dtype = pd.CategoricalDtype(categories=all_cats)
    X_train[col] = X_train[col].astype(dtype)
    X_test[col] = X_test[col].astype(dtype)

X_tr_full = pd.concat([X_train, oof_te_train], axis=1)
X_te_full = pd.concat([X_test, oof_te_test], axis=1)

# Numeric-only matrix for HistGradientBoosting & XGBoost
num_and_te = num_feature_cols + list(oof_te_train.columns)
X_tr_num = X_tr_full[num_and_te].replace([np.inf, -np.inf], np.nan)
X_te_num = X_te_full[num_and_te].replace([np.inf, -np.inf], np.nan)

lgb_oof = np.zeros(len(train))
xgb_oof = np.zeros(len(train))
hgb_oof = np.zeros(len(train))

lgb_test = np.zeros(len(test))
xgb_test = np.zeros(len(test))
hgb_test = np.zeros(len(test))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_full, y), 1):
    # 1. LightGBM
    m_lgb = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42 + fold,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb.fit(
        X_tr_full.iloc[tr_idx],
        y[tr_idx],
        eval_set=[(X_tr_full.iloc[va_idx], y[va_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    lgb_oof[va_idx] = m_lgb.predict_proba(X_tr_full.iloc[va_idx])[:, 1]
    lgb_test += m_lgb.predict_proba(X_te_full)[:, 1] / skf.n_splits

    # 2. XGBoost
    m_xgb = xgb.XGBClassifier(
        n_estimators=1200,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=142 + fold,
        n_jobs=-1,
    )
    m_xgb.fit(
        X_tr_num.iloc[tr_idx],
        y[tr_idx],
        eval_set=[(X_tr_num.iloc[va_idx], y[va_idx])],
        verbose=False,
    )
    xgb_oof[va_idx] = m_xgb.predict_proba(X_tr_num.iloc[va_idx])[:, 1]
    xgb_test += m_xgb.predict_proba(X_te_num)[:, 1] / skf.n_splits

    # 3. HistGradientBoosting
    m_hgb = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=2.0,
        random_state=242 + fold,
    )
    m_hgb.fit(X_tr_num.iloc[tr_idx], y[tr_idx])
    hgb_oof[va_idx] = m_hgb.predict_proba(X_tr_num.iloc[va_idx])[:, 1]
    hgb_test += m_hgb.predict_proba(X_te_num)[:, 1] / skf.n_splits

print(f"LGBM OOF PR-AUC : {average_precision_score(y, lgb_oof):.5f}")
print(f"XGB  OOF PR-AUC : {average_precision_score(y, xgb_oof):.5f}")
print(f"HGB  OOF PR-AUC : {average_precision_score(y, hgb_oof):.5f}")

# Find best blend weights on OOF PR-AUC
best_score = -1.0
best_w = (0.5, 0.3, 0.2)
for w1 in np.linspace(0.2, 0.8, 7):
    for w2 in np.linspace(0.0, 0.6, 7):
        w3 = 1.0 - w1 - w2
        if w3 < -1e-6:
            continue
        w3 = max(0.0, w3)
        s = w1 + w2 + w3
        a, b, c = w1 / s, w2 / s, w3 / s
        blend_oof = a * lgb_oof + b * xgb_oof + c * hgb_oof
        score = average_precision_score(y, blend_oof)
        if score > best_score:
            best_score = score
            best_w = (a, b, c)

a, b, c = best_w
print(f"Blend ({a:.2f} LGB + {b:.2f} XGB + {c:.2f} HGB) OOF PR-AUC: {best_score:.5f}")

final_test_pred = a * lgb_test + b * xgb_test + c * hgb_test

test_with_pred = test[keys].copy()
test_with_pred[pred_col] = final_test_pred
agg_pred = test_with_pred.groupby(keys, dropna=False, as_index=False)[pred_col].mean()

submission = sub[keys].merge(agg_pred, on=keys, how="left")
if submission[pred_col].isna().any():
    submission[pred_col] = submission[pred_col].fillna(float(np.mean(final_test_pred)))

assert len(submission) == len(sub), f"Row mismatch: {len(submission)} vs {len(sub)}"
submission.to_csv("submission_t1_v2.csv", index=False)
print("Saved submission_t1_v2.csv successfully. Shape:", submission.shape)
print(submission.head())
