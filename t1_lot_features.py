#!/usr/bin/env python3
"""
Build T1 features with LOT data (complaints, SmartCare, Radio KPIs, site inventory).
Process in chunks to handle large files.
"""
import numpy as np
import pandas as pd
import gc

pd.set_option("display.width", 220)

LOT = "data/lot"
D1 = "data/t1"
KEYS = ["msisdn", "ligne_pdt"]

# Load base frame
base = pd.read_parquet("t1_frame_oct4_full.parquet")
train = base[(base["_split"] == "train")].copy()
test = base[(base["_split"] == "test")].copy()
print(f"Train: {train.shape}, Test: {test.shape}")

# ============================================================
# 1. COMPLAINTS (reclamations) - up to Sep 2026
# ============================================================
print("\n=== COMPLAINTS ===")
for f, prod in [("reclamations_mobile_2026.csv", "Mobile"), 
                ("reclamations_maxbox_2026.csv", "FWA 5G")]:
    df = pd.read_csv(f"{LOT}/{f}", usecols=["msisdn", "creation_date", "typologie", "type_reclamation"],
                     low_memory=False)
    df["dt"] = pd.to_datetime(df["creation_date"], errors="coerce")
    df = df[(df["dt"] <= "2026-09-30") & (df["dt"] >= "2026-01-01")]
    df["ligne_pdt"] = prod
    print(f"  {f}: {len(df)} complaints")
    
    # Aggregate per customer
    grp = df.groupby(["msisdn", "ligne_pdt"])
    agg = pd.DataFrame(index=grp.size().index)
    agg["recl_n"] = grp.size()
    agg["recl_n_90d"] = df[df["dt"] >= "2026-07-01"].groupby(["msisdn", "ligne_pdt"]).size()
    agg["recl_n_30d"] = df[df["dt"] >= "2026-09-01"].groupby(["msisdn", "ligne_pdt"]).size()
    agg["recl_days_since"] = (pd.Timestamp("2026-10-01") - grp["dt"].max()).dt.total_seconds() / 86400
    
    # Family counts
    df["fam"] = df["type_reclamation"].map({"Réclamation technique": "RET", 
                                             "Réclamation commerciale": "REC",
                                             "Résiliation": "RES"})
    for fam in ["RET", "REC", "RES"]:
        agg[f"recl_n_{fam}"] = df[df["fam"] == fam].groupby(["msisdn", "ligne_pdt"]).size()
        agg[f"recl_n_{fam}_90d"] = df[(df["fam"] == fam) & (df["dt"] >= "2026-07-01")].groupby(["msisdn", "ligne_pdt"]).size()
    
    # Last typology
    agg["recl_last_typ"] = grp["typologie"].last()
    
    agg = agg.fillna(0).reset_index()
    train = train.merge(agg, on=KEYS, how="left")
    test = test.merge(agg, on=KEYS, how="left")
    print(f"  Merged {len(agg.columns)-2} features")

# ============================================================
# 2. SITE INVENTORY - static features
# ============================================================
print("\n=== SITE INVENTORY ===")
site_inv = pd.read_csv(f"{LOT}/inventaire_sites.csv")
site_inv["site_code"] = site_inv["site_code"].astype(str)
# One row per site - aggregate cells
site_feat = site_inv.groupby("site_code").agg(
    site_n_cells_2g=("cellules_2g", "sum"),
    site_n_cells_3g=("cellules_3g", "sum"),
    site_n_cells_4g=("cellules_4g", "sum"),
    site_n_cells_5g=("cellules_5g", "sum"),
    site_has_5g=("cellules_5g", lambda x: (x > 0).any()),
    site_lat=("latitude", "mean"),
    site_lon=("longitude", "mean"),
    site_gov=("gouvernorat", "first"),
    site_ville=("ville", "first"),
).reset_index()
site_feat["site_code"] = site_feat["site_code"].astype(str)

train["site"] = train["site"].astype(str)
test["site"] = test["site"].astype(str)
train = train.merge(site_feat, left_on="site", right_on="site_code", how="left")
test = test.merge(site_feat, left_on="site", right_on="site_code", how="left")
print(f"  Merged {len(site_feat.columns)-1} site features")

# ============================================================
# 3. INCIDENTS - site level
# ============================================================
print("\n=== INCIDENTS ===")
inc = pd.read_csv(f"{LOT}/incidents_sites_2026.csv", parse_dates=["date_debut", "date_fin"])
inc["dur_h"] = (inc["date_fin"] - inc["date_debut"]).dt.total_seconds() / 3600
inc["site_code"] = inc["site_code"].astype(str)
inc_recent = inc[(inc["date_debut"] >= "2026-07-01") & (inc["date_debut"] <= "2026-09-30")]
site_inc = inc_recent.groupby("site_code").agg(
    inc_n_jul_sep=("date_debut", "count"),
    inc_dur_jul_sep=("dur_h", "sum"),
    inc_days_since=("date_debut", lambda x: (pd.Timestamp("2026-10-01") - x.max()).days)
).reset_index()
site_inc["site_code"] = site_inc["site_code"].astype(str)
train = train.merge(site_inc, left_on="site", right_on="site_code", how="left")
test = test.merge(site_inc, left_on="site", right_on="site_code", how="left")
print(f"  Merged {len(site_inc.columns)-1} incident features")

# ============================================================
# 4. RADIO KPIs - site level (sample 4G daily for speed)
# ============================================================
print("\n=== RADIO KPIs (4G daily - Sep sample) ===")
# Read only September 2026 data
kpi_chunks = []
for chunk in pd.read_csv(f"{LOT}/kpi_radio_4g_daily.csv", chunksize=100000, low_memory=False):
    chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
    sep = chunk[(chunk["date"] >= "2026-09-01") & (chunk["date"] <= "2026-09-30")]
    if len(sep) > 0:
        kpi_chunks.append(sep)
kpi_sep = pd.concat(kpi_chunks) if kpi_chunks else pd.DataFrame()
if len(kpi_sep) > 0:
    kpi_sep["enodeb"] = kpi_sep["enodeb"].astype(str)
    # Aggregate per site (enodeb)
    num_cols = [c for c in kpi_sep.columns if c not in ["date", "enodeb", "duplex", "cell"] and kpi_sep[c].dtype in ["float64", "int64"]]
    site_kpi = kpi_sep.groupby("enodeb")[num_cols].mean().reset_index()
    site_kpi["enodeb"] = site_kpi["enodeb"].astype(str)
    # Rename with kpi_ prefix
    site_kpi = site_kpi.rename(columns={c: f"kpi_{c}" for c in num_cols})
    train = train.merge(site_kpi, left_on="site", right_on="enodeb", how="left")
    test = test.merge(site_kpi, left_on="site", right_on="enodeb", how="left")
    print(f"  Merged {len(num_cols)} KPI features")
else:
    print("  No Sep data found")

# ============================================================
# 5. SMARTCARE CDR - voice QoE (sample Nov data for Sep proxies)
# ============================================================
print("\n=== SMARTCARE CDR (Nov - use as recent proxy) ===")
# This is 1.3G - sample 10% for speed
sc_chunks = []
for chunk in pd.read_csv(f"{LOT}/smartcare_voix_cdr.csv", chunksize=500000, low_memory=False):
    chunk = chunk.sample(frac=0.1, random_state=42)
    chunk["start_time"] = pd.to_datetime(chunk["start_time"], errors="coerce")
    # Filter Nov 2026 (most recent available)
    nov = chunk[chunk["start_time"] >= "2026-11-01"]
    if len(nov) > 0:
        sc_chunks.append(nov)
sc_nov = pd.concat(sc_chunks) if sc_chunks else pd.DataFrame()
if len(sc_nov) > 0:
    sc_nov["initial_cell"] = sc_nov["initial_cell"].astype(str)
    # Aggregate per customer
    grp = sc_nov.groupby("msisdn")
    sc_feat = pd.DataFrame(index=grp.size().index)
    sc_feat["sc_n_calls"] = grp.size()
    sc_feat["sc_n_voice"] = (sc_nov["service_type"] == "voice").groupby(sc_nov["msisdn"]).sum()
    sc_feat["sc_n_success"] = (sc_nov["cdr_status"] == "normal").groupby(sc_nov["msisdn"]).sum()
    sc_feat["sc_avg_alert_ms"] = pd.to_numeric(sc_nov["alerting_time_ms"], errors="coerce").groupby(sc_nov["msisdn"]).mean()
    sc_feat["sc_avg_answer_ms"] = pd.to_numeric(sc_nov["answer_time_ms"], errors="coerce").groupby(sc_nov["msisdn"]).mean()
    sc_feat["sc_drop_rate"] = (sc_nov["release_cause_id"].astype(str).str.len() > 0).groupby(sc_nov["msisdn"]).mean()
    sc_feat = sc_feat.reset_index()
    train = train.merge(sc_feat, on="msisdn", how="left")
    test = test.merge(sc_feat, on="msisdn", how="left")
    print(f"  Merged {len(sc_feat.columns)-1} SmartCare features")
else:
    print("  No Nov data found")

# ============================================================
# Save enhanced frame
# ============================================================
print(f"\nTrain: {train.shape}, Test: {test.shape}")
full = pd.concat([train, test], ignore_index=True)
full.to_parquet("t1_frame_lot.parquet", index=False)
print(f"Saved t1_frame_lot.parquet: {full.shape}")

# Quick feature correlation check
tr = full[full["_split"] == "train"]
y = pd.to_numeric(tr["churn_oct"], errors="coerce").fillna(0)
new_cols = [c for c in tr.columns if c.startswith(("recl_", "site_", "inc_", "kpi_", "sc_"))]
for c in new_cols:
    v = pd.to_numeric(tr[c], errors="coerce")
    if v.notna().sum() > 100 and v.nunique() > 1:
        corr = v.corr(y, method="spearman")
        if abs(corr) > 0.01:
            print(f"  {c:30s} spearman={corr:+.4f}")

print("\nDone!")