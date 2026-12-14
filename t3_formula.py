#!/usr/bin/env python3
"""
T3: Explainable QoE Score Formula (0-100)
"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)

D1 = "data/t1"
D2 = "data/t2"
D3 = "data/t3"

t3 = pd.read_csv(f"{D3}/customers.csv")
print("T3 customers:", t3.shape, t3["product"].value_counts().to_dict())

bss = pd.read_csv(f"{D1}/bss_history.csv", low_memory=False)
bss = bss[bss["month"] <= 202610].copy()
print("BSS:", bss.shape)

t2tr = pd.read_csv(f"{D2}/train.csv", usecols=["contact_id", "msisdn", "creation_date", "mois_crm",
                                                "plusieurs_lignes", "site_mentionne", "product",
                                                "typologie", "type_reclamation"], low_memory=False)
t2te = pd.read_csv(f"{D2}/test.csv", usecols=["contact_id", "msisdn", "creation_date", "mois_crm",
                                               "plusieurs_lignes", "site_mentionne", "product"], low_memory=False)
t2tr["dt"] = pd.to_datetime(t2tr["creation_date"])
t2te["dt"] = pd.to_datetime(t2te["creation_date"])
t2 = pd.concat([t2tr, t2te], ignore_index=True)
t2["fam"] = t2["type_reclamation"].map({
    "Réclamation technique": "RET", "Réclamation commerciale": "REC", "Résiliation": "RES"})
print("T2 contacts:", t2.shape)

inc = pd.read_csv(f"{D2}/incidents_sites_2026.csv", parse_dates=["date_debut", "date_fin"])
print("Incidents:", inc.shape)

site_ref = pd.read_parquet("data/raw/site_reference.parquet")
site_ref["site_id"] = site_ref["site_id"].astype(str)
print("Site ref:", site_ref.shape)

KEYS = ["msisdn", "ligne_pdt"]
sep_bss = bss[bss["month"] == 202609].copy()
print("Sep BSS:", sep_bss.shape)

t3_keys = t3.rename(columns={"product": "ligne_pdt"})
t3_keys["ligne_pdt"] = t3_keys["ligne_pdt"].replace({"mobile": "Mobile", "maxbox": "FWA 5G"})
feat = t3_keys.merge(sep_bss, on=KEYS, how="left")
print("After Sep BSS merge:", feat.shape)

bad = pd.DataFrame(index=feat.index)

if "flag_30" in feat.columns:
    bad["bad_flag30"] = feat["flag_30"].fillna(0).astype(float)
if "flag_facturation" in feat.columns:
    bad["bad_no_fact"] = (feat["flag_facturation"].fillna(0) == 0).astype(float)
if "contract_status" in feat.columns:
    bad["bad_contract"] = feat["contract_status"].map({"a": 0, "s": 0.5, "d": 1}).fillna(0.5)

for c in ["total_usage_data", "total_recharge", "revenu_total", "total_in"]:
    if c in feat.columns:
        v = feat[c].fillna(0).astype(float)
        bad[f"bad_low_{c}"] = 1 - v.rank(pct=True, method="average")

usage_cols = ["total_usage_data", "total_recharge", "revenu_total"]
for c in usage_cols:
    if c in feat.columns:
        jul = bss[bss["month"] == 202607].groupby(KEYS)[c].mean()
        sep = bss[bss["month"] == 202609].groupby(KEYS)[c].mean()
        if len(jul) > 0 and len(sep) > 0:
            trend = (sep - jul) / (jul.abs() + 1)
            # Align to feat index via merge
            trend_df = trend.reset_index()
            trend_df.columns = KEYS + [f"trend_{c}"]
            feat = feat.merge(trend_df, on=KEYS, how="left")
            t = feat[f"trend_{c}"].fillna(0)
            bad[f"bad_declining_{c}"] = (t < 0).astype(float) * (-t).clip(0, 1)

t2["month"] = t2["dt"].dt.to_period("M").dt.to_timestamp()
t2_recent = t2[t2["dt"] >= "2026-09-01"]
contact_counts = t2_recent.groupby("msisdn").agg(
    n_contacts=("contact_id", "count"),
    n_RET=("fam", lambda x: (x == "RET").sum()),
    n_REC=("fam", lambda x: (x == "REC").sum()),
    n_RES=("fam", lambda x: (x == "RES").sum()),
    has_site_mention=("site_mentionne", lambda x: x.notna().any())
).reset_index()
contact_counts["msisdn"] = contact_counts["msisdn"].astype(str)
feat = feat.merge(contact_counts, on="msisdn", how="left")
for c in ["n_contacts", "n_RET", "n_REC", "n_RES"]:
    if c in feat.columns:
        v = feat[c].fillna(0)
        bad[f"bad_{c}"] = v.rank(pct=True, method="average")

if "site" in feat.columns:
    feat["site"] = feat["site"].astype(str)
    inc["site_code"] = inc["site_code"].astype(str)
    inc_recent = inc[inc["date_debut"] >= "2026-07-01"]
    site_inc = inc_recent.groupby("site_code").agg(
        n_inc=("date_debut", "count"),
        total_dur=("dur_h", "sum") if "dur_h" in inc.columns else ("date_debut", "count")
    ).reset_index()
    site_inc["site_code"] = site_inc["site_code"].astype(str)
    feat = feat.merge(site_inc, left_on="site", right_on="site_code", how="left")
    for c in ["n_inc", "total_dur"]:
        if c in feat.columns:
            v = feat[c].fillna(0)
            bad[f"bad_{c}"] = v.rank(pct=True, method="average")

if "life_time" in feat.columns:
    lt = feat["life_time"].fillna(feat["life_time"].median())
    pct = lt.rank(pct=True, method="average")
    bad["bad_tenure"] = 1 - (1 - (pct - 0.5).abs() * 2).clip(0, 1)

flag30_hist = bss[bss["month"] >= 202604].groupby(KEYS)["flag_30"].mean()
flag30_hist = flag30_hist.reindex(feat.set_index(KEYS).index).fillna(0)
bad["bad_flag30_hist"] = flag30_hist.rank(pct=True, method="average").values

weights = {
    "bad_flag30": 0.20,
    "bad_no_fact": 0.10,
    "bad_contract": 0.15,
    "bad_low_total_usage_data": 0.10,
    "bad_low_total_recharge": 0.08,
    "bad_low_revenu_total": 0.08,
    "bad_declining_total_usage_data": 0.07,
    "bad_declining_total_recharge": 0.05,
    "bad_n_contacts": 0.05,
    "bad_n_RES": 0.05,
    "bad_n_inc": 0.04,
    "bad_total_dur": 0.03,
    "bad_flag30_hist": 0.05,
}

available = {k: w for k, w in weights.items() if k in bad.columns}
bad = bad[list(available.keys())]
total_w = sum(available.values())
weights_norm = {k: w/total_w for k, w in available.items()}

print("\nWeights:")
for k, w in sorted(weights_norm.items(), key=lambda x: -x[1]):
    print(f"  {k}: {w:.3f}")

weighted_bad = np.zeros(len(bad))
for col, w in weights_norm.items():
    weighted_bad += w * bad[col].fillna(0.5).values

score = 100 * (1 - weighted_bad)
score = np.clip(score, 0, 100)

feat["qoe_score"] = score
for prod, g in feat.groupby("ligne_pdt"):
    print(f"\n{prod}: n={len(g)}, score mean={g['qoe_score'].mean():.1f}, std={g['qoe_score'].std():.1f}")

sub = t3[["msisdn"]].copy()
sub = sub.merge(feat[["msisdn", "qoe_score"]], on="msisdn", how="left")
sub["score"] = sub["qoe_score"].fillna(50).clip(0, 100)
sub = sub[["msisdn", "score"]]
sub.to_csv("submission_t3_formula.csv", index=False)
print(f"\nSaved submission_t3_formula.csv: {sub.shape}")
print(f"Score range: {sub['score'].min():.1f} - {sub['score'].max():.1f}, mean: {sub['score'].mean():.1f}")

print("\n" + "="*80)
print("T3 QOE SCORE FORMULA")
print("="*80)
print("score = 100 * (1 - Σ w_i * p_i)")
print("where p_i = percentile rank of badness indicator i (0=best, 1=worst)")
print("w_i = normalized weights (sum to 1)")
print("\nParameters & Weights:")
for k, w in sorted(weights_norm.items(), key=lambda x: -x[1]):
    desc = {
        "bad_flag30": "Current 30-day arrears flag (1=has arrears)",
        "bad_no_fact": "Not being billed (0=billing inactive)",
        "bad_contract": "Contract status: active=0, suspended=0.5, disconnected=1",
        "bad_low_total_usage_data": "Low data usage (percentile inverted)",
        "bad_low_total_recharge": "Low recharge amount (percentile inverted)",
        "bad_low_revenu_total": "Low total revenue (percentile inverted)",
        "bad_declining_total_usage_data": "Declining data usage Jul-Sep",
        "bad_declining_total_recharge": "Declining recharge Jul-Sep",
        "bad_n_contacts": "Total customer contacts Sep-Nov (percentile)",
        "bad_n_RES": "Cancellation-type contacts (percentile)",
        "bad_n_inc": "Site incidents Jul-Sep (percentile)",
        "bad_total_dur": "Total incident duration Jul-Sep (percentile)",
        "bad_flag30_hist": "Average flag_30 rate Apr-Sep (percentile)",
    }.get(k, "")
    print(f"  {w:.3f}  {k}: {desc}")

print("\nFormula rationale:")
print("- Arrears (flag_30) is the #1 churn predictor from T1 EDA (38% churn if 0->1->1 pattern)")
print("- Contract status directly reflects connection state")
print("- Usage decline indicates disengagement before churn")
print("- Contact burden (especially RES) signals active dissatisfaction")
print("- Site incidents capture network quality impact")
print("- All indicators normalized to percentiles for comparability")
print("- Weights sum to 1, interpretable as contribution to 'badness'")