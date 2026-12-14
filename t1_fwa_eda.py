#!/usr/bin/env python3
"""FWA 5G label structure: what separates October churners from the rest."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
D = "data/t1"
keys = ["msisdn", "ligne_pdt"]
train = pd.read_csv(f"{D}/train.csv")
train = train[train["ligne_pdt"] == "FWA 5G"].copy()
print("FWA train", train.shape, "churn rate", train["churn_oct"].mean())

cols = ["month"] + keys + ["flag_30", "contract_status", "type_offre", "prgname",
                           "offer_name", "site", "life_time", "flag_facturation",
                           "total_recharge", "revenu_total", "revenu_conso", "total_in",
                           "total_usage_data", "usage_voix", "total_option", "total_forfait",
                           "total_bonus", "total_sos", "total_others", "total_contacts",
                           "churn_max", "churn_mobile", "contrat_change"]
h = pd.read_csv(f"{D}/bss_history.csv", usecols=cols, low_memory=False)
h = h[h["month"] <= 202609]
h = h.merge(train[keys + ["churn_oct"]], on=keys, how="inner")
print("history rows", len(h))

last = h[h["month"] == 202609]
print("\n=== FWA label rate by September state ===")
for c in ["contract_status", "flag_30", "flag_facturation", "prgname", "offer_name", "type_offre"]:
    t = last.groupby(c, dropna=False)["churn_oct"].agg(["size", "mean"]).sort_values("mean", ascending=False)
    print(f"\n-- {c} --")
    print(t.head(12).to_string())

print("\n=== FWA label rate by September zero-activity ===")
for c in ["total_usage_data", "total_recharge", "revenu_total", "total_in", "total_forfait", "total_option"]:
    z = last[c].fillna(0) <= 0
    t = last.assign(z=z).groupby("z")["churn_oct"].agg(["size", "mean"])
    print(f"{c:20s} " + "  ".join(f"z={int(i)} n={int(r['size']):6d} r={r['mean']:.4f}" for i, r in t.iterrows()))

print("\n=== FWA churn history by month ===")
ch = h.assign(anyc=(h["churn_max"] > 0) | (h["churn_mobile"] > 0))
print(ch.groupby("month")[["churn_max", "churn_mobile", "churn_oct"]].mean().to_string())

print("\n=== FWA label vs churn flags in prior months ===")
for m in range(202601, 202610):
    sub = ch[ch["month"] == m]
    t = sub.groupby(sub["anyc"])["churn_oct"].agg(["size", "mean"])
    s = f"{m}: "
    for b in [False, True]:
        if b in t.index:
            s += f"churn={int(b)} n={int(t.loc[b,'size']):6d} r={t.loc[b,'mean']:.4f} | "
    print(s)

print("\n=== FWA n_churn_months ===")
cnt = ch.groupby(keys)["anyc"].sum().rename("n").reset_index().merge(train[keys + ["churn_oct"]], on=keys)
print(cnt.groupby("n")["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== FWA top sites (>=100) ===")
s = last.groupby("site", dropna=False)["churn_oct"].agg(["size", "mean"])
print(s[s["size"] >= 100].sort_values("mean", ascending=False).head(12).to_string())

print("\n=== FWA life_time deciles ===")
last2 = last.copy()
last2["lt"] = pd.qcut(last2["life_time"].fillna(-1), 10, duplicates="drop")
print(last2.groupby("lt", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== FWA revenue deciles (Sep) ===")
last2["rv"] = pd.qcut(last2["revenu_total"].fillna(-1), 10, duplicates="drop")
print(last2.groupby("rv", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== FWA data usage deciles (Sep) ===")
last2["du"] = pd.qcut(last2["total_usage_data"].fillna(-1), 10, duplicates="drop")
print(last2.groupby("du", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())
