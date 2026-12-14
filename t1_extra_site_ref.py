#!/usr/bin/env python3
"""
Build site features from the *real* lot site_reference (Z-coded sites).

data/raw/site_reference.parquet has one row per cell/technology:
  site_id, cell_id, technology, site_name, governorate, delegation,
  latitude, longitude, azimuth, height

Output: t1_extra_site_ref.parquet keyed by `site` (== site_id).
"""
import numpy as np
import pandas as pd

ref = pd.read_parquet("data/raw/site_reference.parquet")
print("site_reference", ref.shape, "sites", ref["site_id"].nunique())
print(ref.head(3).to_string())

ref["site_id"] = ref["site_id"].astype(str)
g = ref.groupby("site_id", sort=False)

out = pd.DataFrame(index=g.size().index)
out["site_n_cells_ref"] = g["cell_id"].nunique()
out["site_n_tech_ref"] = g["technology"].nunique()
for tech in ["2G", "3G", "4G", "5G"]:
    out[f"site_has_{tech.lower()}"] = (g["technology"]
                                       .apply(lambda s, t=tech: int((s == t).any())))
out["site_lat"] = g["latitude"].mean()
out["site_lon"] = g["longitude"].mean()
out["site_height"] = g["height"].mean()
out["site_azimuth_n"] = g["azimuth"].nunique()

# one governorate/delegation per site (take first; should be unique)
out["site_gov"] = g["governorate"].first()
out["site_del"] = g["delegation"].first()
out["site_name_ref"] = g["site_name"].first()

out = out.reset_index().rename(columns={"site_id": "site"})
print("site features", out.shape)
print(out.head(3).to_string())

# overlap with T1 history sites
h = pd.read_csv("data/t1/bss_history.csv", usecols=["site"], low_memory=False)
sites = set(h["site"].dropna().astype(str))
cov = out["site"].isin(sites).mean()
print(f"T1 history sites={len(sites)}  reference coverage={cov:.3f}")
missing = sorted(sites - set(out["site"]))[:10]
print("example T1 sites missing from reference:", missing)
print("governorates:", out["site_gov"].nunique(), "delegations:", out["site_del"].nunique())

out.to_parquet("t1_extra_site_ref.parquet", index=False)
print("wrote t1_extra_site_ref.parquet", out.shape)
