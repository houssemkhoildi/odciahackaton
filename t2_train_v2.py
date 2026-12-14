#!/usr/bin/env python3
"""
T2: Improved typology prediction using BSS features at contact time + contact history.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

pd.set_option("display.width", 220)

D1 = "data/t1"
D2 = "data/t2"

# Load T2 data
tr = pd.read_csv(f"{D2}/train.csv", low_memory=False)
te = pd.read_csv(f"{D2}/test.csv", low_memory=False)
typ = pd.read_csv(f"{D2}/typologies.csv")
print("train:", tr.shape, "test:", te.shape, "typologies:", typ.shape)

tr["dt"] = pd.to_datetime(tr["creation_date"])
te["dt"] = pd.to_datetime(te["creation_date"])
tr["fam"] = tr["type_reclamation"].map({
    "Réclamation technique": "RET", "Réclamation commerciale": "REC", "Résiliation": "RES"})

# Label encode
le = LabelEncoder()
tr["typology_enc"] = le.fit_transform(tr["typologie"])
print("classes:", len(le.classes_))

# Load BSS history (up to contact dates)
bss = pd.read_csv(f"{D1}/bss_history.csv", low_memory=False)
bss["month"] = bss["month"].astype(int)
print("BSS:", bss.shape)

# For each contact, get the latest BSS month BEFORE the contact
# BSS months are 202601-202610; contact dates are 2026-01 to 2026-11
# We'll map contact date to the latest BSS month <= contact month
tr["contact_month"] = tr["dt"].dt.year * 100 + tr["dt"].dt.month
te["contact_month"] = te["dt"].dt.year * 100 + te["dt"].dt.month

# Build BSS features at each month for each customer
# Use September (202609) as the latest available for all contacts in Oct/Nov
# For earlier contacts, use the month before
KEYS = ["msisdn", "ligne_pdt"]

# T2 product mapping
tr["ligne_pdt"] = tr["product"].map({"mobile": "Mobile", "maxbox": "FWA 5G"})
te["ligne_pdt"] = te["product"].map({"mobile": "Mobile", "maxbox": "FWA 5G"})

# Get BSS snapshot for each contact's reference month
# For simplicity, use September 2026 for all (latest available before Nov QoE period)
sep_bss = bss[bss["month"] == 202609].set_index(KEYS)
print("Sep BSS:", sep_bss.shape)

# Contact history features
def build_contact_features(df, history_df):
    """Build past contact features for each row in df"""
    results = []
    for _, row in df.iterrows():
        past = history_df[(history_df["msisdn"] == row["msisdn"]) & 
                          (history_df["dt"] < row["dt"])]
        d = {"contact_id": row["contact_id"]}
        for f in ["RET", "REC", "RES"]:
            d[f"past_{f}"] = (past["fam"] == f).sum()
        d["past_total"] = len(past)
        d["past_30d"] = len(past[past["dt"] >= row["dt"] - pd.Timedelta(days=30)])
        d["past_90d"] = len(past[past["dt"] >= row["dt"] - pd.Timedelta(days=90)])
        results.append(d)
    return pd.DataFrame(results)

contact_feats_tr = build_contact_features(tr, tr)
contact_feats_te = build_contact_features(te, tr)
tr = tr.merge(contact_feats_tr, on="contact_id", how="left")
te = te.merge(contact_feats_te, on="contact_id", how="left")

# BSS features: merge September snapshot
bss_cols = ["flag_30", "contract_status", "total_usage_data", "total_recharge",
            "revenu_total", "total_in", "total_contacts", "life_time",
            "offer_name", "type_offre", "prgname", "localisation", "site",
            "entity_type_name", "flag_facturation"]
bss_feat = sep_bss[bss_cols].reset_index()
tr = tr.merge(bss_feat, on=KEYS, how="left")
te = te.merge(bss_feat, on=KEYS, how="left")

print("After BSS merge:", tr.shape, te.shape)

# Site incidents features
inc = pd.read_csv(f"{D2}/incidents_sites_2026.csv", parse_dates=["date_debut", "date_fin"])
inc["dur_h"] = (inc["date_fin"] - inc["date_debut"]).dt.total_seconds() / 3600.0
inc_recent = inc[inc["date_debut"] >= "2026-07-01"]
site_inc = inc_recent.groupby("site_code").agg(
    n_inc=("date_debut", "count"),
    total_dur=("dur_h", "sum")
).reset_index()
site_inc["site_code"] = site_inc["site_code"].astype(str)

if "site" in tr.columns:
    tr["site"] = tr["site"].astype(str)
    te["site"] = te["site"].astype(str)
    tr = tr.merge(site_inc, left_on="site", right_on="site_code", how="left")
    te = te.merge(site_inc, left_on="site", right_on="site_code", how="left")

# Features for modeling
cat_cols = ["offer_name", "type_offre", "prgname", "contract_status", 
            "localisation", "site", "entity_type_name", "product", "ligne_pdt"]
num_cols = ["flag_30", "total_usage_data", "total_recharge", "revenu_total",
            "total_in", "total_contacts", "life_time", "flag_facturation",
            "past_RET", "past_REC", "past_RES", "past_total", "past_30d", "past_90d",
            "n_inc", "total_dur"]
num_cols = [c for c in num_cols if c in tr.columns]

# Fill and encode
for c in cat_cols:
    if c in tr.columns:
        tr[c] = tr[c].astype(str).fillna("missing")
        te[c] = te[c].astype(str).fillna("missing")
for c in num_cols:
    tr[c] = pd.to_numeric(tr[c], errors="coerce").fillna(0)
    te[c] = pd.to_numeric(te[c], errors="coerce").fillna(0)

# Target encoding for high-card cats
def add_te(Xa, ya, Xb, Xt, cats, smoothing=20.0, seed=42):
    for c in cats:
        tmp = pd.DataFrame({"cat": Xa[c], "y": ya})
        m = tmp.groupby("cat")["y"].agg(["mean", "count"])
        prior = ya.mean()
        m["smooth"] = (m["mean"] * m["count"] + prior * smoothing) / (m["count"] + smoothing)
        mapping = m["smooth"].to_dict()
        for df in (Xa, Xb, Xt):
            df[f"{c}_te"] = df[c].map(mapping).fillna(prior).astype("float32")
    return Xa, Xb, Xt

# Prepare data
X = tr[cat_cols + num_cols].copy()
y = tr["typology_enc"]
Xte = te[cat_cols + num_cols].copy()

# Remove rare classes (< 2 samples)
class_counts = y.value_counts()
rare = class_counts[class_counts < 2].index
keep = ~y.isin(rare)
X = X[keep]
y = y[keep]
Xte = Xte.loc[keep.index if hasattr(Xte, 'index') else slice(None)]  # Xte not filtered
print(f"Removed {len(rare)} rare classes, remaining: {len(y)} samples, {y.nunique()} classes")

# Simple train/valid split for early stopping
from sklearn.model_selection import train_test_split
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Target encoding
te_cats = [c for c in cat_cols if c in X_train.columns]
X_train, X_valid, Xte = add_te(X_train, y_train, X_valid, Xte, te_cats, smoothing=20.0)

# Final feature columns
feat_cols = [c for c in X_train.columns if c not in cat_cols]

params = dict(
    objective="multiclass", num_class=len(le.classes_),
    n_estimators=3000, learning_rate=0.03, num_leaves=63,
    min_child_samples=20, subsample=0.85, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, n_jobs=2, random_state=42, verbose=-1,
)
model = lgb.LGBMClassifier(**params)
model.fit(X_train[feat_cols], y_train, 
          eval_set=[(X_valid[feat_cols], y_valid)], eval_metric="multi_logloss",
          callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(100)])

# Predict
pred = model.predict_proba(Xte[feat_cols])
pred_class = pred.argmax(axis=1)
pred_typ = le.inverse_transform(pred_class)

# Submission
sub = te[["contact_id"]].copy()
sub["typologie"] = pred_typ
sub.to_csv("submission_t2_v3.csv", index=False)
print("saved submission_t2_v3.csv")
print(sub["typologie"].value_counts().head(15))

# Feature importance
imp = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
print("\nTop 20 features:")
print(imp.head(20))