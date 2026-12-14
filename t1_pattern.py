import pandas as pd, numpy as np
pd.set_option("display.width", 240)
D="data/t1"; keys=["msisdn","ligne_pdt"]
tr=pd.read_csv(f"{D}/train.csv")
h=pd.read_csv(f"{D}/bss_history.csv", usecols=["month"]+keys+["flag_30","contract_status","churn_max","churn_mobile","total_usage_data","flag_facturation"], low_memory=False)
h=h[h.month<=202609]
print("hist", h.shape)
# pivot last 4 months of flag_30 / status
for c in ["flag_30","contract_status","flag_facturation"]:
    p=h.pivot_table(index=keys, columns="month", values=c, aggfunc="last")
    p=p[[202606,202607,202608,202609]]
    p.columns=[f"{c}_{m}" for m in p.columns]
    if c=="flag_30":
        d=p.join(tr.set_index(keys)["churn_oct"]).dropna(subset=["flag_30_202609"])
        print("\n=== flag_30 pattern 07/08/09 -> Oct churn ===")
        key=d[["flag_30_202607","flag_30_202608","flag_30_202609"]].astype("Int64").astype(str).agg("".join,axis=1)
        print(d.assign(pat=key).groupby("pat")["churn_oct"].agg(["size","mean"]).sort_values("mean",ascending=False).to_string())
    elif c=="contract_status":
        d=p.join(tr.set_index(keys)["churn_oct"]).dropna(subset=["contract_status_202609"])
        print("\n=== contract_status Sep ===")
        print(d.groupby("contract_status_202609")["churn_oct"].agg(["size","mean"]).to_string())
        print("\n=== status transition Aug->Sep ===")
        d["tr"]=d["contract_status_202608"].astype(str)+"->"+d["contract_status_202609"].astype(str)
        print(d.groupby("tr")["churn_oct"].agg(["size","mean"]).sort_values("mean",ascending=False).to_string())
# usage drops
u=h.pivot_table(index=keys, columns="month", values="total_usage_data", aggfunc="last")
u=u[[202607,202608,202609]].rename(columns=lambda m:f"u{m}")
u["r_sep_aug"]=(u["u202609"]+1)/(u["u202608"]+1)
u["r_sep_jul"]=(u["u202609"]+1)/(u["u202607"]+1)
d=u.join(tr.set_index(keys)["churn_oct"]).dropna(subset=["churn_oct"])
for c in ["r_sep_aug","r_sep_jul"]:
    d[c+"_bin"]=pd.qcut(d[c],10,duplicates="drop")
    print(f"\n=== {c} deciles ===")
    print(d.groupby(c+"_bin",observed=True)["churn_oct"].agg(["size","mean"]).to_string())
