#!/usr/bin/env python3
"""Verify the exact churn_oct definition, so panel labels can be reconstructed."""
import numpy as np
import pandas as pd

D = "data/t1"
keys = ["msisdn", "ligne_pdt"]
train = pd.read_csv(f"{D}/train.csv")
y = train["churn_oct"].astype(int).values

h = pd.read_csv(f"{D}/bss_history.csv", usecols=["month"] + keys + ["churn_max", "churn_mobile"],
                low_memory=False)
oct_ = h[h["month"] == 202610].drop_duplicates(keys)
sep_ = h[h["month"] == 202609].drop_duplicates(keys)
aug_ = h[h["month"] == 202608].drop_duplicates(keys)

j = train.merge(oct_, on=keys, how="left", suffixes=("", "_oct")) \
         .merge(sep_.rename(columns={"churn_max": "cm_sep", "churn_mobile": "cmo_sep"}), on=keys, how="left") \
         .merge(aug_.rename(columns={"churn_max": "cm_aug", "churn_mobile": "cmo_aug"}), on=keys, how="left")
print("train", len(j), "y", j.churn_oct.mean())

def acc(name, pred):
    pred = pred.astype(int)
    agree = (pred == y).mean()
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    print(f"{name:55s} agree={agree:.6f} tp={tp} fp={fp} fn={fn}")
    return agree

oct_any = ((j["churn_max"] > 0) | (j["churn_mobile"] > 0)).astype(int)
sep_any = ((j["cm_sep"] > 0) | (j["cmo_sep"] > 0)).astype(int)

acc("oct_any", oct_any)
acc("per-flag new: oct_m & ~sep_m | oct_x & ~sep_x",
    ((j["churn_max"] > 0) & ~(j["cm_sep"] > 0)) | ((j["churn_mobile"] > 0) & ~(j["cmo_sep"] > 0)))
acc("new any: oct_any & ~sep_any", oct_any & ~sep_any)
acc("new any: oct_any & ~sep_any & ~aug_any",
    oct_any & ~sep_any & ~((j["cm_aug"] > 0) | (j["cmo_aug"] > 0)))

print("\ncrosstab oct_any x label")
print(pd.crosstab(oct_any, j["churn_oct"]))
print("\ncrosstab sep_any x label")
print(pd.crosstab(sep_any, j["churn_oct"]))
print("\nlabel rate by (oct_any, sep_any):")
print(j.assign(oa=oct_any, sa=sep_any).groupby(["oa", "sa"])["churn_oct"].agg(["size", "mean"]).to_string())

# ambiguity inside oct_any=1
m = oct_any == 1
print("\nwithin oct_any=1, label rate by sep flags:")
print(j[m].groupby(["cm_sep", "cmo_sep"])["churn_oct"].agg(["size", "mean"]).to_string())

# candidate definition rates per month from history (new event)
print("\n=== monthly new-churn rates under per-flag new definition ===")
h2 = h[h["month"] <= 202610].drop_duplicates(keys + ["month"])
piv_x = h2.pivot_table(index=keys, columns="month", values="churn_max", aggfunc="max")
piv_m = h2.pivot_table(index=keys, columns="month", values="churn_mobile", aggfunc="max")
months = sorted(m for m in piv_x.columns if 202602 <= m <= 202610)
for m in months:
    prev = m - 1
    if prev not in piv_x.columns:
        continue
    newx = ((piv_x[m] > 0) & ~(piv_x[prev] > 0)).astype(float)
    newm = ((piv_m[m] > 0) & ~(piv_m[prev] > 0)).astype(float)
    anyn = ((newx > 0) | (newm > 0))
    print(f"{m}: rows={int(piv_x[m].notna().sum()):6d} new_max={newx.mean():.4f} "
          f"new_mobile={newm.mean():.4f} new_any={anyn.mean():.4f}")
