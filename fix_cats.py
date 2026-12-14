#!/usr/bin/env python3
import pandas as pd

f = pd.read_parquet("t1_frame_lot_small.parquet")
print("Before fix:")
for c in f.columns:
    if f[c].dtype == "object" or f[c].dtype == "bool":
        print(f"  {c}: {f[c].dtype}")

for c in f.columns:
    if f[c].dtype == "object" or f[c].dtype == "bool":
        f[c] = f[c].astype("category")

# Drop merge artifact columns
drop_cols = [c for c in f.columns if c.endswith(("_x", "_y")) or c in ["site_code_x", "site_code_y", "site_code"]]
if drop_cols:
    f = f.drop(columns=drop_cols)
    print(f"Dropped: {drop_cols}")

f.to_parquet("t1_frame_lot_small.parquet", index=False)
print("Fixed categoricals:", [c for c in f.columns if f[c].dtype.name == "category"])
print("Shape:", f.shape)