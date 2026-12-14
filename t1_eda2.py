#!/usr/bin/env python3
"""Second-pass EDA: how the October label relates to September state and churn history."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 80)

D = "data/t1"
CUT = 202609
train = pd.read_csv(f"{D}/train.csv")
y = train["churn_oct"].astype(int).values
keys = ["msisdn", "ligne_pdt"]

usecols = ["month", "msisdn", "ligne_pdt", "life_time", "offer_name", "type_offre",
           "prgname", "contract_status", "flag_facturation", "flag_30",
           "churn_max", "churn_mobile", "localisation", "site", "entity_type_name",
           "usage_voix", "total_in", "total_usage_data", "total_recharge",
           "revenu_total", "revenu_conso", "total_bonus", "total_option",
           "total_sos", "total_forfait", "total_transfert", "total_others",
           "total_contacts", "total_rev_api", "contrat_change"]
h = pd.read_csv(f"{D}/bss_history.csv", usecols=usecols, low_memory=False)
h = h[h["month"] <= CUT].copy()
print("history", h.shape)

# attach label
h = h.merge(train, on=keys, how="inner", suffixes=("", "_lbl"))
print("history with label", h.shape, "target mean", h["churn_oct"].mean())

last = h[h["month"] == CUT]
print("\n=== label rate by September state ===")
for c in ["contract_status", "flag_30", "flag_facturation", "churn_max", "churn_mobile",
          "type_offre", "prgname"]:
    t = last.groupby(c, dropna=False)["churn_oct"].agg(["size", "mean"]).sort_values("mean", ascending=False)
    print(f"\n-- {c} --")
    print(t.head(10).to_string())

print("\n=== label rate by September zero-activity ===")
for c in ["usage_voix", "total_in", "total_usage_data", "total_recharge", "revenu_total", "revenu_conso"]:
    z = (last[c].fillna(0) <= 0)
    t = last.assign(z=z).groupby("z")["churn_oct"].agg(["size", "mean"])
    print(f"{c:20s} " + "  ".join(f"z={i}: n={int(r['size']):6d} r={r['mean']:.4f}" for i, r in t.iterrows()))

print("\n=== churn history by month ===")
cm = h.groupby("month")[["churn_max", "churn_mobile", "churn_oct"]].mean()
print(cm.to_string())

print("\n=== October label vs churn in each prior month (per key) ===")
for m in range(202601, 202610):
    sub = h[h["month"] == m][keys + ["churn_max", "churn_mobile"]].merge(train, on=keys, how="inner")
    anyc = (sub["churn_max"] > 0) | (sub["churn_mobile"] > 0)
    t = sub.assign(anyc=anyc).groupby("anyc")["churn_oct"].agg(["size", "mean"])
    if len(t) == 2:
        print(f"{m}: no-churn n={int(t.loc[False,'size']):6d} r={t.loc[False,'mean']:.4f} | "
              f"churn n={int(t.loc[True,'size']):6d} r={t.loc[True,'mean']:.4f}")

print("\n=== number of churn months (Sep window, any flag) vs target ===")
ch = h.assign(anyc=(h["churn_max"] > 0) | (h["churn_mobile"] > 0))
cnt = ch.groupby(keys)["anyc"].sum().rename("n_churn_months").reset_index()
cnt = cnt.merge(train, on=keys, how="inner")
print(cnt.groupby("n_churn_months")["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== last-3-months churn count vs target ===")
c3 = ch[ch["month"] >= CUT - 2].groupby(keys)["anyc"].sum().rename("n3").reset_index()
c3 = c3.merge(train, on=keys, how="inner")
print(c3.groupby("n3")["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== site-level September churn propensity (>=200 clients) ===")
s = last.groupby("site", dropna=False)["churn_oct"].agg(["size", "mean"])
s = s[s["size"] >= 200].sort_values("mean", ascending=False)
print(s.head(15).to_string())
print("bottom:")
print(s.tail(10).to_string())

print("\n=== label rate by life_time decile ===")
last2 = last.copy()
last2["lt_bin"] = pd.qcut(last2["life_time"].fillna(-1), 10, duplicates="drop")
print(last2.groupby("lt_bin", observed=True)["churn_oct"].agg(["size", "mean"]).to_string())

print("\n=== monthly sequence correlation with target (last 9 months) ===")
for c in ["usage_voix", "total_usage_data", "total_recharge", "revenu_total", "total_in"]:
    piv = h.pivot_table(index=keys, columns="month", values=c, aggfunc="mean")
    piv = piv.join(train.set_index(keys)["churn_oct"], how="inner")
    cor = {m: piv[m].corr(piv["churn_oct"], method="spearman") for m in piv.columns if m != "churn_oct"}
    print(f"{c:20s} " + "  ".join(f"{m % 100:02d}:{v:+.3f}" for m, v in cor.items()))

print("\n=== October flag rate for train (sanity) ===")
oct_rows = pd.read_csv(f"{D}/bss_history.csv", usecols=["month"] + keys + ["churn_max", "churn_mobile"],
                       low_memory=False)
oct_rows = oct_rows[oct_rows["month"] == 202610]
print("oct rows", len(oct_rows), "churn_max", oct_rows["churn_max"].mean(),
      "churn_mobile", oct_rows["churn_mobile"].mean())
j = oct_rows.merge(train, on=keys, how="inner")
j["anyc"] = (j["churn_max"] > 0) | (j["churn_mobile"] > 0)
print("oct-vs-label agreement:", (j["anyc"].astype(int) == j["churn_oct"]).mean())
print(pd.crosstab(j["anyc"], j["churn_oct"]))
