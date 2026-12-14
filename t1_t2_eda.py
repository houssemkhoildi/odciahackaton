#!/usr/bin/env python3
"""
T2 contacts as T1 churn predictors.

T1 and T2 share the MSI_ msisdn hash space; T2 customers are a subset of T1.
T2 train has typology/type_reclamation (contact-level labels), T2 test does not.
Only contacts dated <= 2026-09-30 are used (no post-cutoff information).
"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
CUT = pd.Timestamp("2026-09-30 23:59:59")
KEYS = ["msisdn", "ligne_pdt"]

tr = pd.read_csv("data/t1/train.csv")
te = pd.read_csv("data/t1/test.csv")
print("T1 train", tr.shape, "test", te.shape)

cols = ["msisdn", "creation_date", "mois_crm", "plusieurs_lignes", "site_mentionne",
        "product", "typologie", "type_reclamation"]
t2tr = pd.read_csv("data/t2/train.csv", usecols=cols, low_memory=False)
t2te = pd.read_csv("data/t2/test.csv", usecols=[c for c in cols if c != "typologie" and c != "type_reclamation"],
                   low_memory=False)
t2tr["split"] = "t2train"
t2te["split"] = "t2test"
t2te["typologie"] = np.nan
t2te["type_reclamation"] = np.nan
c = pd.concat([t2tr, t2te], ignore_index=True)
c["dt"] = pd.to_datetime(c["creation_date"], errors="coerce")
print("all contacts", len(c), "distinct customers", c["msisdn"].nunique(),
      "range", c["dt"].min(), c["dt"].max())
print("site_mentionne non-null:", c["site_mentionne"].notna().mean())
print("months:", c["mois_crm"].min(), c["mois_crm"].max())

c = c[c["dt"] <= CUT].copy()
print("contacts <= Sep", len(c), "customers", c["msisdn"].nunique())

# overlap with T1
t1_all = pd.concat([tr[["msisdn", "ligne_pdt"]].assign(split="train"),
                    te[["msisdn", "ligne_pdt"]].assign(split="test")], ignore_index=True)
t2ms = set(c["msisdn"])
t1_all["has_t2"] = t1_all["msisdn"].isin(t2ms)
print("\nT1 customers with >=1 T2 contact <= Sep:")
print(t1_all.groupby(["split", "ligne_pdt"])["has_t2"].agg(["size", "mean"]).to_string())
print("\noverlap of T2 train vs T2 test customer sets:",
      len(set(t2tr["msisdn"]) & set(t2te["msisdn"])))

# churn rates on T1 train
d = tr.merge(t1_all[t1_all["split"] == "train"][["msisdn", "ligne_pdt", "has_t2"]],
             on=KEYS, how="left")
print("\nBase churn train", d["churn_oct"].mean())
print(d.groupby("has_t2")["churn_oct"].agg(["size", "mean"]).to_string())

# per-customer contact aggregates
c["fam"] = c["type_reclamation"].map({
    "Réclamation technique": "RET", "Réclamation commerciale": "REC",
    "Résiliation": "RES"})
g = c.groupby("msisdn")
f = pd.DataFrame(index=g.size().index)
f["n_con"] = g.size()
f["n_con_30"] = c[c["dt"] >= pd.Timestamp("2026-09-01")].groupby("msisdn").size()
f["n_con_90"] = c[c["dt"] >= pd.Timestamp("2026-07-01")].groupby("msisdn").size()
f["days_since_con"] = (pd.Timestamp("2026-10-01") - g["dt"].max()).dt.total_seconds() / 86400
f["last_fam"] = g["fam"].last()
f["n_fam"] = g["fam"].nunique()
f["n_typ"] = g["typologie"].nunique()
f["multi"] = pd.to_numeric(c["plusieurs_lignes"], errors="coerce").groupby(c["msisdn"]).max()
for fam in ["RET", "REC", "RES"]:
    f[f"n_{fam}"] = c[c["fam"] == fam].groupby("msisdn").size()
    f[f"n_{fam}_90"] = c[(c["fam"] == fam) & (c["dt"] >= pd.Timestamp("2026-07-01"))].groupby("msisdn").size()
f["last_res_days"] = (pd.Timestamp("2026-10-01") - c[c["fam"] == "RES"].groupby("msisdn")["dt"].max()).dt.total_seconds() / 86400
f["last_typ"] = g["typologie"].last()
f = f.fillna({"n_con_30": 0, "n_con_90": 0, "n_RET": 0, "n_REC": 0, "n_RES": 0,
              "n_RET_90": 0, "n_REC_90": 0, "n_RES_90": 0})
f = f.reset_index()

m = tr.merge(f, on="msisdn", how="inner")
print("\nmatched T1-train customers:", len(m), "churn rate", m["churn_oct"].mean())

print("\n=== churn by n_con ===")
print(m.assign(b=pd.cut(m["n_con"], [0, 1, 2, 3, 5, 10, 100]))
      .groupby("b", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== churn by last family ===")
print(m.groupby("last_fam")["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== churn by RES ever / RES last 90d ===")
for c_ in ["n_RES", "n_RES_90", "n_REC", "n_REC_90"]:
    print(m.assign(b=m[c_] > 0).groupby("b")["churn_oct"].agg(["size", "mean"]).to_string(), "\n")

print("\n=== churn by days since last contact (has contact) ===")
m["dsb"] = pd.cut(m["days_since_con"], [-1, 30, 60, 90, 180, 400])
print(m.groupby("dsb", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== churn by last RES recency ===")
m["resb"] = pd.cut(m["last_res_days"], [-1, 30, 60, 90, 180, 400])
print(m.groupby("resb", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== churn by last typology (top 15) ===")
t = m.groupby("last_typ")["churn_oct"].agg(["size", "mean"]).sort_values("mean", ascending=False)
print(t.head(15).to_string())

print("\n=== churn by product-specific contact count ===")
for prod, sub in m.groupby("ligne_pdt"):
    print(f"\n{prod}: n={len(sub)} base={sub['churn_oct'].mean():.4f}")
    print(sub.assign(has_res=sub["n_RES"] > 0).groupby("has_res")["churn_oct"].agg(["size", "mean"]).to_string())
