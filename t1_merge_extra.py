#!/usr/bin/env python3
"""Merge auxiliary site / site-reference / msisdn features into the October frame."""
import os
import sys
import numpy as np
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "t1_frame_oct.parquet"
dst = sys.argv[2] if len(sys.argv) > 2 else "t1_frame_oct2.parquet"
frame = pd.read_parquet(src)
print("frame", frame.shape)
frame["_site_str"] = frame["site"].astype(str)

# site-level tables: (parquet, join column in that table)
for path, key in [("t1_extra_site.parquet", "site_code"),
                  ("t1_extra_site_ref.parquet", "site")]:
    if not os.path.exists(path):
        print("skip (missing)", path)
        continue
    extra = pd.read_parquet(path)
    print(f"{path}: {extra.shape} cols={extra.columns.tolist()}")
    extra["_join_site"] = extra[key].astype(str)
    extra = extra.drop(columns=[key, "site"], errors="ignore")
    n0 = frame.shape[1]
    frame = frame.merge(extra, left_on="_site_str", right_on="_join_site", how="left")
    frame = frame.drop(columns=["_join_site"], errors="ignore")
    print(f"  merged {frame.shape[1] - n0} new columns -> {frame.shape}")

if os.path.exists("t1_extra_msisdn.parquet"):
    ms = pd.read_parquet("t1_extra_msisdn.parquet")
    print("msisdn extras", ms.shape, ms.columns.tolist())
    ms["msisdn"] = ms["msisdn"].astype(str)
    frame = frame.merge(ms, on="msisdn", how="left")
    print("  contact coverage:", frame["ms_con_n"].notna().mean())

if os.path.exists("t1_extra_t2.parquet"):
    t2 = pd.read_parquet("t1_extra_t2.parquet")
    print("t2 extras", t2.shape, t2.columns.tolist()[:12], "...")
    t2["msisdn"] = t2["msisdn"].astype(str)
    frame = frame.merge(t2, on="msisdn", how="left")
    # did the customer complain about their own home site?
    if "t2_last_site_mention" in frame.columns:
        frame["t2_mention_is_home"] = (
            frame["t2_last_site_mention"].astype(str) == frame["site"].astype(str)
        ).astype("int8")
    print("  t2 coverage:", frame["t2_n"].notna().mean())
    for col in ("t2_last_fam", "t2_last_typ", "t2_last_site_mention"):
        if col in frame.columns:
            frame[col] = frame[col].astype("category")

# site reference strings must be categorical for the models
for col in ("site_gov", "site_del", "site_name_ref"):
    if col in frame.columns:
        frame[col] = frame[col].astype("category")

frame = frame.drop(columns=["_site_str"], errors="ignore")
print("after merge", frame.shape)

tr = frame[frame["_split"] == "train"]
y = pd.to_numeric(tr["churn_oct"], errors="coerce").fillna(0)
for c in frame.columns:
    if not c.startswith(("site_inc_", "ms_con_", "site_has_", "site_n_", "site_lat",
                         "site_lon", "site_height", "site_azimuth", "t2_n_", "t2_days",
                         "t2_share", "t2_rate", "t2_recent", "t2_accel", "t2_recency",
                         "t2_last_", "t2_mention", "t2_max_typ")):
        continue
    v = pd.to_numeric(tr[c], errors="coerce")
    if v.notna().sum() > 100 and v.nunique() > 1:
        print(f"{c:26s} cov={v.notna().mean():.3f} spearman={v.corr(y, method='spearman'):+.4f}")

frame.to_parquet(dst, index=False)
print("wrote", dst, frame.shape)
