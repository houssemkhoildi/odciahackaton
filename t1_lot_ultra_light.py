#!/usr/bin/env python3
"""
Ultra-light T1 with LOT data - only small files, aggressive memory management.
Target: add complaints + site inventory + incidents to existing best frame.
"""
import numpy as np
import pandas as pd
import gc

pd.set_option("display.width", 220)

LOT = "data/lot"
KEYS = ["msisdn", "ligne_pdt"]

# Load BEST existing frame (t1_frame_oct4_full.parquet = 0.4936 OOF)
base = pd.read_parquet("t1_frame_oct4_full.parquet")
train = base[(base["_split"] == "train")].copy()
test = base[(base["_split"] == "test")].copy()
print(f"Base: Train {train.shape}, Test {test.shape}")

# ============================================================
# 1. COMPLAINTS - small, high predictive value
# ============================================================
print("=== COMPLAINTS ===")
for f, prod in [("reclamations_mobile_2026.csv", "Mobile"), 
                ("reclamations_maxbox_2026.csv", "FWA 5G")]:
    df = pd.read_csv(f"{LOT}/{f}", usecols=["msisdn", "creation_date", "typologie", "type_reclamation"],
                     low_memory=False)
    df["dt"] = pd.to_datetime(df["creation_date"], errors="coerce")
    df = df[(df["dt"] <= "2026-09-30") & (df["dt"] >= "2026-01-01")]
    df["ligne_pdt"] = prod
    
    grp = df.groupby(["msisdn", "ligne_pdt"])
    agg = pd.DataFrame(index=grp.size().index)
    agg["recl_n"] = grp.size()
    agg["recl_n_90d"] = df[df["dt"] >= "2026-07-01"].groupby(["msisdn", "ligne_pdt"]).size()
    agg["recl_n_30d"] = df[df["dt"] >= "2026-09-01"].groupby(["msisdn", "ligne_pdt"]).size()
    agg["recl_days_since"] = (pd.Timestamp("2026-10-01") - grp["dt"].max()).dt.total_seconds() / 86400
    
    df["fam"] = df["type_reclamation"].map({"Réclamation technique": "RET", 
                                             "Réclamation commerciale": "REC",
                                             "Résiliation": "RES"})
    for fam in ["RET", "REC", "RES"]:
        agg[f"recl_n_{fam}"] = df[df["fam"] == fam].groupby(["msisdn", "ligne_pdt"]).size()
        agg[f"recl_n_{fam}_90d"] = df[(df["fam"] == fam) & (df["dt"] >= "2026-07-01")].groupby(["msisdn", "ligne_pdt"]).size()
    
    agg["recl_last_typ"] = grp["typologie"].last()
    agg = agg.fillna(0).reset_index()
    train = train.merge(agg, on=KEYS, how="left")
    test = test.merge(agg, on=KEYS, how="left")
    print(f"  {prod}: +{len(agg.columns)-2} features")

del df, agg, grp
gc.collect()

# ============================================================
# 2. SITE INVENTORY - static, highly predictive for FWA
# ============================================================
print("=== SITE INVENTORY ===")
site_inv = pd.read_csv("data/lot/inventaire_sites.csv")
site_inv["site_code"] = site_inv["site_code"].astype(str)
site_feat = site_inv.groupby("site_code").agg(
    site_n_2g=("cellules_2g", "sum"),
    site_n_3g=("cellules_3g", "sum"),
    site_n_4g=("cellules_4g", "sum"),
    site_n_5g=("cellules_5g", "sum"),
    site_has_5g=("cellules_5g", lambda x: (x > 0).any()),
    site_lat=("latitude", "mean"),
    site_lon=("longitude", "mean"),
    site_gov=("gouvernorat", "first"),
).reset_index()
site_feat["site_code"] = site_feat["site_code"].astype(str)

train["site"] = train["site"].astype(str)
test["site"] = test["site"].astype(str)
train = train.merge(site_feat, left_on="site", right_on="site_code", how="left")
test = test.merge(site_feat, left_on="site", right_on="site_code", how="left")
print(f"  +{len(site_feat.columns)-1} site features")

del site_inv, site_feat
gc.collect()

# ============================================================
# 3. INCIDENTS - site level
# ============================================================
print("=== INCIDENTS ===")
inc = pd.read_csv("data/lot/incidents_sites_2026.csv", parse_dates=["date_debut", "date_fin"])
inc["dur_h"] = (inc["date_fin"] - inc["date_debut"]).dt.total_seconds() / 3600
inc["site_code"] = inc["site_code"].astype(str)
inc_recent = inc[(inc["date_debut"] >= "2026-07-01") & (inc["date_debut"] <= "2026-09-30")]
site_inc = inc_recent.groupby("site_code").agg(
    inc_n=("date_debut", "count"),
    inc_dur=("dur_h", "sum"),
    inc_days_since=("date_debut", lambda x: (pd.Timestamp("2026-10-01") - x.max()).days)
).reset_index()
site_inc["site_code"] = site_inc["site_code"].astype(str)
train = train.merge(site_inc, left_on="site", right_on="site_code", how="left")
test = test.merge(site_inc, left_on="site", right_on="site_code", how="left")
print(f"  +{len(site_inc.columns)-1} incident features")

del inc, inc_recent, site_inc
gc.collect()

# ============================================================
# Save enhanced frame
# ============================================================
print(f"\nTrain: {train.shape}, Test: {test.shape}")
full = pd.concat([train, test], ignore_index=True)
full.to_parquet("t1_frame_lot_small.parquet", index=False)
print(f"Saved t1_frame_lot_small.parquet: {full.shape}")

# Quick correlation
tr = full[full["_split"] == "train"]
y = pd.to_numeric(tr["churn_oct"], errors="coerce").fillna(0)
new_cols = [c for c in tr.columns if c.startswith(("recl_", "site_", "inc_"))]
for c in new_cols:
    v = pd.to_numeric(tr[c], errors="coerce")
    if v.notna().sum() > 100 and v.nunique() > 1:
        corr = v.corr(y, method="spearman")
        if abs(corr) > 0.005:
            print(f"  {c:25s} spearman={corr:+.4f}")

print("\nDone!")