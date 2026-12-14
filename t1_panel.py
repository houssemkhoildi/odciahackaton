#!/usr/bin/env python3
"""
Panel training: build feature frame for each month 202602-202609,
using that month's "new churn" as label.
"""
import gc
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)

D = "data/t1"
KEYS = ["msisdn", "ligne_pdt"]

h = pd.read_csv(f"{D}/bss_history.csv", low_memory=False)
h = h[h["month"] <= 202609].copy()
print("history:", h.shape)

# new churn = churn in this month AND active (in history) in previous month
# Use churn_oct definition: churn_max=1 or churn_mobile=1
for month in [202602, 202603, 202604, 202605, 202606, 202607, 202608, 202609]:
    curr = h[h["month"] == month]
    prev = h[h["month"] == month - 1]
    curr_churn = curr[(curr["churn_max"] == 1) | (curr["churn_mobile"] == 1)][KEYS].drop_duplicates()
    prev_active = prev[KEYS].drop_duplicates()
    new_churn = curr_churn.merge(prev_active, on=KEYS, how="inner")
    print(f"month {month}: curr={len(curr)} churn={len(curr_churn)} prev_active={len(prev_active)} new_churn={len(new_churn)}")

# Let's use the already-built feature frame (t1_frame_oct4_full) which is September snapshot.
# And join it with each month's new churn labels.
frame = pd.read_parquet("t1_frame_oct4_full.parquet")
print("frame:", frame.shape)
tr = frame[frame["_split"] == "train"].copy()
print("train:", tr.shape)

# Frame already has churn_oct from the feature builder
print("with oct labels:", tr.shape, "pos", tr["churn_oct"].sum())

# Now get new churn labels for each earlier month from history
for month in [202602, 202603, 202604, 202605, 202606, 202607, 202608, 202609]:
    curr = h[h["month"] == month]
    prev = h[h["month"] == month - 1]
    curr_churn = curr[(curr["churn_max"] == 1) | (curr["churn_mobile"] == 1)][KEYS].drop_duplicates()
    prev_active = prev[KEYS].drop_duplicates()
    new_churn = curr_churn.merge(prev_active, on=KEYS, how="inner")
    new_churn[f"churn_{month}"] = 1
    tr = tr.merge(new_churn[KEYS + [f"churn_{month}"]], on=KEYS, how="left")
    tr[f"churn_{month}"] = tr[f"churn_{month}"].fillna(0).astype("int8")
    print(f"  month {month}: {tr[f'churn_{month}'].sum()} new churners")

# Save panel frame
tr.to_parquet("t1_panel_train.parquet", index=False)
print("saved t1_panel_train.parquet", tr.shape)

# Also save test frame
te = frame[frame["_split"] == "test"].copy()
te.to_parquet("t1_panel_test.parquet", index=False)
print("saved t1_panel_test.parquet", te.shape)
