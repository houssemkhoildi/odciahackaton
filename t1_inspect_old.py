#!/usr/bin/env python3
"""Inspect old CX-Pulse processed outputs: are they joinable to current T1 customers?"""
import glob
import os
import pandas as pd

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 60)

tr = pd.read_csv("data/t1/train.csv", usecols=["msisdn"])
te = pd.read_csv("data/t1/test.csv", usecols=["msisdn"])
t1_ms = set(tr["msisdn"].astype(str)) | set(te["msisdn"].astype(str))
print("T1 customers", len(t1_ms))

files = sorted(glob.glob("data/output_old_2148/*.csv"))
for f in files:
    base = os.path.basename(f)
    if "bss" in base or "site_mapping" in base or "smartcare" in base or "reclamation" in base:
        try:
            d = pd.read_csv(f, nrows=5000, low_memory=False)
        except Exception as e:
            print(f"\n{base}: READ FAIL {e}")
            continue
        print(f"\n=== {base} ===")
        print("sample shape", d.shape)
        print("cols", d.columns.tolist()[:40])
        ms_col = next((c for c in d.columns if c.lower() in ("msisdn", "msisdn_crypte", "customer_id", "client_id")), None)
        if ms_col:
            print("id col", ms_col, "sample ids", d[ms_col].astype(str).head(3).tolist())
        for c in d.columns:
            if "date" in c.lower() or "month" in c.lower():
                print("date col", c, "sample", d[c].head(3).tolist())
        print(d.head(2).to_string())
