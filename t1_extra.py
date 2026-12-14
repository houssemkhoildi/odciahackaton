#!/usr/bin/env python3
"""
Build auxiliary T1 features from:
  * data/t2/incidents_sites_2026.csv  (site outages, keyed by site code)
  * data/t2/train.csv + test.csv      (contacts / complaints, keyed by msisdn)

Outputs (small parquet frames):
  t1_extra_site.parquet    keyed by site
  t1_extra_msisdn.parquet  keyed by msisdn

All dates are filtered to <= 2026-09-30 (no October leak).
"""
import numpy as np
import pandas as pd

D = "data/t2"
CUT = pd.Timestamp("2026-09-30 23:59:59")

# ------------------------------------------------------------------ incidents
inc = pd.read_csv(f"{D}/incidents_sites_2026.csv", parse_dates=["date_debut", "date_fin"])
inc["dur_h"] = (inc["date_fin"] - inc["date_debut"]).dt.total_seconds() / 3600.0
inc = inc[(inc["date_debut"] <= CUT)].copy()
print("incidents", inc.shape, "sites", inc["site_code"].nunique(),
      "range", inc["date_debut"].min(), inc["date_debut"].max())

ref = pd.Timestamp("2026-10-01")
g = inc.groupby("site_code")
out = pd.DataFrame(index=g.size().index)
for days, tag in [(30, "30d"), (90, "90d"), (180, "180d")]:
    m = inc["date_debut"] >= (ref - pd.Timedelta(days=days))
    gg = inc[m].groupby("site_code")
    out[f"inc_n_{tag}"] = gg.size()
    out[f"inc_dur_{tag}"] = gg["dur_h"].sum()
    out[f"inc_mean_dur_{tag}"] = gg["dur_h"].mean()
out["inc_n_total"] = g.size()
out["inc_dur_total"] = g["dur_h"].sum()
out["inc_days_since"] = (ref - g["date_debut"].max()).dt.total_seconds() / 86400.0
m9 = inc["date_debut"] >= pd.Timestamp("2026-09-01")
out["inc_n_sep"] = inc[m9].groupby("site_code").size()
out = out.fillna({"inc_n_30d": 0, "inc_dur_30d": 0, "inc_n_90d": 0, "inc_dur_90d": 0,
                  "inc_n_180d": 0, "inc_dur_180d": 0, "inc_n_sep": 0})
out = out.add_prefix("site_").reset_index().rename(columns={"site_site_code": "site"})
print("site incident features", out.shape)
out.to_parquet("t1_extra_site.parquet", index=False)

# ------------------------------------------------------------------ contacts
tr = pd.read_csv(f"{D}/train.csv", usecols=["contact_id", "msisdn", "creation_date", "mois_crm",
                                            "plusieurs_lignes", "site_mentionne", "product", "typologie"],
                 low_memory=False)
te = pd.read_csv(f"{D}/test.csv", usecols=["contact_id", "msisdn", "creation_date", "mois_crm",
                                           "plusieurs_lignes", "site_mentionne", "product"],
                 low_memory=False)
con = pd.concat([tr, te], ignore_index=True)
con["dt"] = pd.to_datetime(con["creation_date"], errors="coerce")
con = con[con["dt"] <= CUT].copy()
print("contacts", con.shape, "customers", con["msisdn"].nunique(),
      "range", con["dt"].min(), con["dt"].max())
print("typology coverage (train only):", con["typologie"].notna().sum())

con["fam"] = con["typologie"].astype(str).str[:3].replace({"nan": np.nan})
ref = pd.Timestamp("2026-10-01")
g = con.groupby("msisdn")
c = pd.DataFrame(index=g.size().index)
c["con_n"] = g.size()
c["con_n_30d"] = con[con["dt"] >= ref - pd.Timedelta(days=30)].groupby("msisdn").size()
c["con_n_90d"] = con[con["dt"] >= ref - pd.Timedelta(days=90)].groupby("msisdn").size()
c["con_n_180d"] = con[con["dt"] >= ref - pd.Timedelta(days=180)].groupby("msisdn").size()
c["con_days_since"] = (ref - g["dt"].max()).dt.total_seconds() / 86400.0
c["con_multi_lignes"] = pd.to_numeric(con["plusieurs_lignes"], errors="coerce").groupby(con["msisdn"]).max()
c["con_has_site_mentionne"] = con["site_mentionne"].notna().groupby(con["msisdn"]).max().astype(int)
c["con_n_site_mentionne"] = con["site_mentionne"].notna().groupby(con["msisdn"]).sum()
for fam in ["RET", "REC", "RES"]:
    c[f"con_{fam}"] = con[con["fam"] == fam].groupby("msisdn").size()
for prod in con["product"].dropna().unique():
    key = f"con_prod_{str(prod)[:12].replace(' ', '_')}"
    c[key] = con[con["product"] == prod].groupby("msisdn").size()
c = c.fillna(0)
c = c.add_prefix("ms_").reset_index().rename(columns={"ms_msisdn": "msisdn"})
print("msisdn contact features", c.shape)
c.to_parquet("t1_extra_msisdn.parquet", index=False)

print("\noverlap train ms:", pd.read_csv("data/t1/train.csv", usecols=["msisdn"])["msisdn"].isin(c["msisdn"]).mean())
print("overlap test ms:", pd.read_csv("data/t1/test.csv", usecols=["msisdn"])["msisdn"].isin(c["msisdn"]).mean())
