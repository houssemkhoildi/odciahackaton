#!/usr/bin/env python3
"""
Customer-level features from T2 contacts (complaints / cancellation requests).

T1 and T2 share the MSI_ msisdn hash space: every T2 customer is a T1 customer.
T2 train has contact typology labels, T2 test does not; both are used, but only
contacts dated <= 2026-09-30 (no post-cutoff information).

Output: t1_extra_t2.parquet keyed by msisdn.
"""
import numpy as np
import pandas as pd

CUT = pd.Timestamp("2026-09-30 23:59:59")
REF = pd.Timestamp("2026-10-01")

cols = ["msisdn", "creation_date", "mois_crm", "plusieurs_lignes", "site_mentionne",
        "product", "typologie", "type_reclamation"]
tr = pd.read_csv("data/t2/train.csv", usecols=cols, low_memory=False)
te = pd.read_csv("data/t2/test.csv",
                 usecols=[c for c in cols if c not in ("typologie", "type_reclamation")],
                 low_memory=False)
te["typologie"] = np.nan
te["type_reclamation"] = np.nan
c = pd.concat([tr, te], ignore_index=True)
c["dt"] = pd.to_datetime(c["creation_date"], errors="coerce")
c = c[c["dt"] <= CUT].copy()
c["fam"] = c["type_reclamation"].map({
    "Réclamation technique": "RET",
    "Réclamation commerciale": "REC",
    "Résiliation": "RES"})
c["typ_known"] = c["typologie"].notna()
c["prod"] = c["product"].astype(str).str.lower()
c["site_mentionne"] = c["site_mentionne"].astype(str).replace({"nan": np.nan})
print("contacts <= Sep:", len(c), "customers:", c["msisdn"].nunique())

g = c.groupby("msisdn", sort=True)
f = pd.DataFrame(index=g.size().index)
f["t2_n"] = g.size()

for d in (7, 14, 30, 90, 180):
    sub = c[c["dt"] >= REF - pd.Timedelta(days=d)]
    f[f"t2_n_{d}"] = sub.groupby("msisdn").size()

f["t2_days_since"] = (REF - g["dt"].max()).dt.total_seconds() / 86400.0
f["t2_days_since_first"] = (REF - g["dt"].min()).dt.total_seconds() / 86400.0
f["t2_n_months"] = g["mois_crm"].nunique()
f["t2_span_days"] = (g["dt"].max() - g["dt"].min()).dt.total_seconds() / 86400.0
f["t2_last_month"] = g["mois_crm"].max()
f["t2_rate"] = f["t2_n"] / f["t2_n_months"].clip(lower=1)
f["t2_recent_share"] = f["t2_n_30"] / f["t2_n"]

# family (typology family; only known for T2 train contacts)
for fam in ("RET", "REC", "RES"):
    f[f"t2_n_{fam}"] = c[c["fam"] == fam].groupby("msisdn").size()
    f[f"t2_n_{fam}_90"] = c[(c["fam"] == fam) & (c["dt"] >= REF - pd.Timedelta(days=90))
                            ].groupby("msisdn").size()
    f[f"t2_n_{fam}_30"] = c[(c["fam"] == fam) & (c["dt"] >= REF - pd.Timedelta(days=30))
                            ].groupby("msisdn").size()
    f[f"t2_last_{fam}_days"] = (REF - c[c["fam"] == fam].groupby("msisdn")["dt"].max()
                                ).dt.total_seconds() / 86400.0

# last known contact family / typology (skip T2-test rows without labels)
cl = c[c["typ_known"]]
gl = cl.groupby("msisdn")
f["t2_last_fam"] = gl["fam"].last()
f["t2_last_typ"] = gl["typologie"].last()
f["t2_days_since_lab"] = (REF - gl["dt"].max()).dt.total_seconds() / 86400.0
f["t2_n_lab"] = gl.size()

f["t2_n_typ"] = g["typologie"].nunique()
f["t2_max_typ_count"] = g["typologie"].apply(lambda s: s.value_counts().max() if s.notna().any() else np.nan)
f["t2_n_fam"] = g["fam"].nunique()

# product of the contact, multi-line, mentioned site
f["t2_n_maxbox"] = c[c["prod"] == "maxbox"].groupby("msisdn").size()
f["t2_n_mobile"] = c[c["prod"] == "mobile"].groupby("msisdn").size()
f["t2_share_maxbox"] = f["t2_n_maxbox"].fillna(0) / f["t2_n"]
f["t2_multi_max"] = pd.to_numeric(c["plusieurs_lignes"], errors="coerce").groupby(c["msisdn"]).max()
f["t2_n_site_mention"] = c[c["site_mentionne"].notna()].groupby("msisdn").size()
f["t2_days_since_site_mention"] = (REF - c[c["site_mentionne"].notna()]
                                   .groupby("msisdn")["dt"].max()).dt.total_seconds() / 86400.0
f["t2_last_site_mention"] = c[c["site_mentionne"].notna()].groupby("msisdn")["site_mentionne"].last()
f["t2_n_site_distinct"] = c[c["site_mentionne"].notna()].groupby("msisdn")["site_mentionne"].nunique()

# monthly contact counts (recent months)
for m in (202607, 202608, 202609):
    f[f"t2_n_m{m}"] = c[c["mois_crm"] == m].groupby("msisdn").size()

# recency-weighted intensity
days = (REF - c["dt"]).dt.total_seconds() / 86400.0
c["_w"] = np.exp(-days / 45.0)
f["t2_recency_weight"] = c.groupby("msisdn")["_w"].sum()

# contact acceleration: last 30d vs previous 60d pace
prev = c[(c["dt"] >= REF - pd.Timedelta(days=90)) & (c["dt"] < REF - pd.Timedelta(days=30))
         ].groupby("msisdn").size()
f["t2_accel"] = f["t2_n_30"] / (prev.reindex(f.index).fillna(0) / 2.0 + 0.5)

# fill counts with 0 (absence of a complaint is real information)
count_cols = [cname for cname in f.columns if cname.startswith("t2_n") or
              cname.startswith("t2_share") or cname in ("t2_rate", "t2_recent_share",
                                                        "t2_max_typ_count", "t2_recency_weight",
                                                        "t2_accel", "t2_span_days")]
f[count_cols] = f[count_cols].fillna(0.0)

cat_cols = ["t2_last_fam", "t2_last_typ", "t2_last_site_mention"]
for cname in cat_cols:
    f[cname] = f[cname].astype("category")

f = f.reset_index()
print("t2 features:", f.shape)
print(f.head(3).to_string())
for cname in ["t2_n", "t2_days_since", "t2_n_RES", "t2_n_RES_90", "t2_accel"]:
    print(f"{cname:22s} cov={f[cname].notna().mean():.3f} "
          f"med={f[cname].median():.3f} max={f[cname].max():.3f}")

f.to_parquet("t1_extra_t2.parquet", index=False)
print("wrote t1_extra_t2.parquet", f.shape)
