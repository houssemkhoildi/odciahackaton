#!/usr/bin/env python3
"""
T1 / Customer churn (October 2026) - data, leakage and baseline audit.

Run from ~/cx_pulse_2026:
    python3 t1_audit.py

It reads data/t1/{train,test,sample_submission,bss_history}.csv and writes:
    t1_audit_report.txt
    t1_audit.json
    t1_baseline_importance.csv

The script is deliberately memory-conscious (float32, chunked reads) because
the EC2 box is a 4 GB t3.medium.  If it still runs out of memory, run with
    python3 t1_audit.py --light
which skips the baseline model and full-history aggregates.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 120)
pd.set_option("display.max_rows", 200)

DEFAULT_DIR = os.environ.get("T1_DIR", "data/t1")
CUTOFF = int(os.environ.get("T1_CUTOFF", "202609"))
TARGET = os.environ.get("T1_TARGET", "churn_oct")

KEY_CANDIDATES = ["msisdn", "ligne_pdt"]
CAT_CANDIDATES = [
    "offer_name", "type_offre", "prgname", "contract_status",
    "localisation", "site", "entity_type_name", "entity_name",
]

REPORT = []
JSON_OUT = {}


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    REPORT.append(line)


def section(title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def mem_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


def read_sample(path: Path, nrows: int = 100_000) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _norm_key_part(s: pd.Series) -> pd.Series:
    """Canonical string form for a key part (int 1 / float 1.0 / str '1' -> '1')."""
    s = s.astype(str).str.strip()
    return s.str.replace(r"\.0+$", "", regex=True)


def key_strings(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    parts = [_norm_key_part(df[k]) for k in keys]
    if len(parts) == 1:
        return parts[0]
    out = parts[0]
    for p in parts[1:]:
        out = out.str.cat(p, sep="|")
    return out


def describe_frame(df: pd.DataFrame, name: str, target: str | None = None) -> None:
    section(f"{name}: shape={df.shape}")
    log("columns:", list(df.columns))
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(dropna=True),
    })
    log(info.to_string())
    log(f"duplicate rows: {int(df.duplicated().sum())}")
    if len(df):
        log(f"duplicate keys (first 5 cols): {int(df.duplicated(subset=list(df.columns[: min(5, len(df.columns))])).sum())}")
    if target and target in df.columns:
        y = to_num(df[target])
        log(f"target {target}: mean={y.mean():.6f} positives={int(y.sum())} / {int(y.notna().sum())}")
        JSON_OUT[f"{name}_target_mean"] = float(y.mean())
        JSON_OUT[f"{name}_n"] = int(len(df))
        JSON_OUT[f"{name}_positives"] = int(y.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--light", action="store_true", help="skip baseline model / heavy aggregates")
    args = ap.parse_args()

    d = Path(args.dir)
    out_dir = Path(os.environ.get("T1_OUT", "."))

    section("T1 AUDIT - START")
    log(f"data dir       : {d.resolve()}")
    log(f"cutoff month   : {CUTOFF}")
    log(f"target         : {TARGET}")
    log(f"python         : {sys.version.split()[0]}")
    log(f"pandas / numpy : {pd.__version__} / {np.__version__}")

    paths = {name: d / f"{name}.csv" for name in
             ["train", "test", "sample_submission", "bss_history"]}
    for name, p in paths.items():
        if p.exists():
            log(f"{name:18s}: OK       {p}  ({p.stat().st_size / 1e6:.2f} MB)")
        else:
            log(f"{name:18s}: MISSING  {p}")
    if not all(p.exists() for p in paths.values()):
        log("ERROR: missing input file(s)")
        return 1

    # ------------------------------------------------------------------
    # 1. train / test / sample_submission
    # ------------------------------------------------------------------
    train = pd.read_csv(paths["train"], low_memory=False)
    test = pd.read_csv(paths["test"], low_memory=False)
    sample = pd.read_csv(paths["sample_submission"], low_memory=False)

    describe_frame(train, "train", TARGET)
    describe_frame(test, "test")
    describe_frame(sample, "sample_submission")

    target = TARGET if TARGET in train.columns else None
    if target is None:
        cand = [c for c in train.columns if c not in test.columns and
                ("churn" in c.lower() or "target" in c.lower() or "label" in c.lower())]
        target = cand[0] if cand else None
    log(f"resolved target: {target}")
    if target is None:
        log("ERROR: cannot resolve target column")
        return 1

    keys = [c for c in KEY_CANDIDATES if c in train.columns and c in test.columns and c in read_sample(paths["bss_history"], 5).columns]
    if not keys:
        keys = [c for c in KEY_CANDIDATES if c in train.columns and c in test.columns]
    log(f"join keys: {keys}")
    JSON_OUT["keys"] = keys
    JSON_OUT["target"] = target

    # ID columns that must not be used as features
    id_like = [c for c in train.columns if c in ["msisdn", "ligne_pdt", "customer_id", "id", "contact_id"]]
    log(f"id-like columns: {id_like}")

    # ------------------------------------------------------------------
    # 2. history metadata
    # ------------------------------------------------------------------
    hist_path = paths["bss_history"]
    head = read_sample(hist_path, 5)
    hist_cols = list(head.columns)
    log(f"history columns ({len(hist_cols)}): {hist_cols}")

    keys_hist = [c for c in keys if c in hist_cols]
    if not keys_hist:
        log("ERROR: none of the join keys exists in bss_history")
        return 1
    log(f"history join keys: {keys_hist}")

    sample = read_sample(hist_path, 200_000)
    cats = [c for c in CAT_CANDIDATES if c in hist_cols and c not in keys_hist]
    # entity_name is a free-text label, not a useful cat
    cats = [c for c in cats if c != "entity_name"]

    nums = []
    numeric_ratio = {}
    for c in hist_cols:
        if c in keys_hist or c in cats or c in ["month", "entity_name"]:
            continue
        v = to_num(sample[c])
        ratio = float(v.notna().mean())
        numeric_ratio[c] = ratio
        if ratio >= 0.80:
            nums.append(c)
    # remove empty/constant columns
    nums = [c for c in nums if sample[c].notna().any() and sample[c].nunique(dropna=True) > 1]

    log(f"categorical columns ({len(cats)}): {cats}")
    log(f"numeric columns ({len(nums)}): {nums}")
    log("numeric parse ratios (lowest 15):")
    log(pd.Series(numeric_ratio).sort_values().head(15).to_string())
    JSON_OUT["numeric_cols"] = nums
    JSON_OUT["categorical_cols"] = cats

    section("HISTORY SAMPLE: missing rates / cardinalities")
    miss = (sample.isna().mean() * 100).sort_values(ascending=False)
    log("missing % (top 30):")
    log(miss.head(30).to_string())
    log("categorical cardinalities:")
    for c in cats:
        log(f"  {c:24s} nunique={sample[c].nunique(dropna=True):8d}  "
            f"missing={sample[c].isna().mean()*100:6.2f}%  "
            f"top={sample[c].value_counts(dropna=False).head(3).to_dict()}")
    log("numeric summary (sample):")
    log(sample[nums].describe(percentiles=[.01, .5, .99]).T.to_string())

    # ------------------------------------------------------------------
    # 3. month distribution + key coverage (chunked, low memory)
    # ------------------------------------------------------------------
    section("HISTORY: month distribution and key coverage")
    month_counts = {}
    any_keys, last_keys, recent_keys = set(), set(), set()
    last_month_by_key = {}
    n_months_by_key = {}
    first_month_by_key = {}

    usecols = keys_hist + ["month"]
    n_rows = 0
    n_bad_month = 0
    chunk_no = 0
    for ch in pd.read_csv(hist_path, usecols=usecols, chunksize=500_000, low_memory=False):
        chunk_no += 1
        n_rows += len(ch)
        m = pd.to_numeric(ch["month"], errors="coerce")
        n_bad_month += int(m.isna().sum())
        vc = m.value_counts(dropna=False)
        for k, v in vc.items():
            month_counts[k] = month_counts.get(k, 0) + int(v)
        keep = m <= CUTOFF
        ch = ch.loc[keep].copy()
        ch["month"] = m.loc[keep].astype("int64")
        if ch.empty:
            continue
        ks = key_strings(ch, keys_hist)
        any_keys.update(ks.unique())
        last_keys.update(ks[ch["month"] == CUTOFF].unique())
        recent_keys.update(ks[ch["month"] >= CUTOFF - 2].unique())

        ch["_key"] = ks.values
        g = ch.groupby("_key", sort=False)["month"]
        for k, v in g.max().items():
            last_month_by_key[k] = max(last_month_by_key.get(k, -1), int(v))
        for k, v in g.min().items():
            first_month_by_key[k] = min(first_month_by_key.get(k, 999999), int(v))
        for k, v in g.size().items():
            n_months_by_key[k] = n_months_by_key.get(k, 0) + int(v)
        if chunk_no % 4 == 0:
            log(f"  ... {n_rows:,} rows, {len(any_keys):,} keys, mem={mem_mb():.0f} MB")
        del ch, ks, g
        gc.collect()

    log(f"history rows: {n_rows:,}  (bad month values: {n_bad_month:,})")
    log("month counts:")
    log(pd.Series(month_counts).sort_index().to_string())
    log(f"months > cutoff: {sum(v for k, v in month_counts.items() if isinstance(k, (int, np.integer)) and k > CUTOFF):,}")
    log(f"unique keys any month : {len(any_keys):,}")
    log(f"unique keys @ cutoff  : {len(last_keys):,}")
    log(f"unique keys last 3m   : {len(recent_keys):,}")
    JSON_OUT["history_rows"] = int(n_rows)
    JSON_OUT["history_keys_any"] = int(len(any_keys))
    JSON_OUT["history_keys_cutoff"] = int(len(last_keys))

    # join coverage
    key_cols = keys
    train_keys = key_strings(train, key_cols)
    test_keys = key_strings(test, key_cols)
    for name, ks in [("train", train_keys), ("test", test_keys)]:
        n = len(ks)
        log(f"{name} join coverage: any={ks.isin(any_keys).mean()*100:.2f}% "
            f"({int(ks.isin(any_keys).sum()):,}/{n:,})  "
            f"cutoff={ks.isin(last_keys).mean()*100:.2f}%  "
            f"last3m={ks.isin(recent_keys).mean()*100:.2f}%")
        JSON_OUT[f"{name}_coverage_any"] = float(ks.isin(any_keys).mean())
        JSON_OUT[f"{name}_coverage_cutoff"] = float(ks.isin(last_keys).mean())
        JSON_OUT[f"{name}_coverage_last3m"] = float(ks.isin(recent_keys).mean())
    log(f"train/test key overlap: {train_keys.isin(set(test_keys)).mean()*100:.2f}% of train keys are in test")

    # ------------------------------------------------------------------
    # 4. target vs recency / activity
    # ------------------------------------------------------------------
    section("TARGET vs RECENCY / ACTIVITY")
    last_month_series = pd.Series(last_month_by_key, dtype="int64")
    n_months_series = pd.Series(n_months_by_key, dtype="int64")
    first_month_series = pd.Series(first_month_by_key, dtype="int64")

    tr = train.copy()
    tr["_key"] = train_keys.values
    tr["_last_month"] = tr["_key"].map(last_month_series)
    tr["_n_months"] = tr["_key"].map(n_months_series)
    tr["_gap"] = CUTOFF - tr["_last_month"]
    tr["_has_cutoff"] = tr["_key"].isin(last_keys)
    y = to_num(tr[target]).astype(int)

    log("target rate by last_month:")
    t = tr.groupby("_last_month")[target].agg(["count", "mean"]).tail(20)
    log(t.to_string())
    log("target rate by gap bucket:")
    bins = [-1, 0, 1, 2, 3, 5, 12, 999]
    tr["_gap_bin"] = pd.cut(tr["_gap"], bins=bins, include_lowest=True)
    log(tr.groupby("_gap_bin")[target].agg(["count", "mean"]).to_string())
    log("target rate by n_months bucket:")
    tr["_n_bin"] = pd.cut(tr["_n_months"], bins=[0, 1, 3, 6, 9, 12, 18, 999], include_lowest=True)
    log(tr.groupby("_n_bin")[target].agg(["count", "mean"]).to_string())

    # target rate by presence in each month
    log("target rate by presence in each month (is the key present that month?):")
    presence_rows = []
    month_keys = {}
    for ch in pd.read_csv(hist_path, usecols=keys_hist + ["month"], chunksize=500_000, low_memory=False):
        m = pd.to_numeric(ch["month"], errors="coerce")
        ch = ch.loc[m <= CUTOFF].copy()
        ch["month"] = m.loc[m <= CUTOFF].astype("int64")
        if ch.empty:
            continue
        ks = key_strings(ch, keys_hist)
        for month in ch["month"].unique():
            month_keys.setdefault(int(month), set()).update(ks[ch["month"] == month].unique())
        del ch, ks
        gc.collect()
    for month in sorted(month_keys):
        present = train_keys.isin(month_keys[month])
        presence_rows.append({
            "month": month,
            "coverage_pct": present.mean() * 100,
            "target_mean_present": float(y[present].mean()) if present.any() else np.nan,
            "target_mean_absent": float(y[~present].mean()) if (~present).any() else np.nan,
            "n_present": int(present.sum()),
        })
    pres = pd.DataFrame(presence_rows)
    log(pres.to_string(index=False))
    JSON_OUT["presence_by_month"] = presence_rows
    del month_keys
    gc.collect()

    # ------------------------------------------------------------------
    # 5. train numeric correlations with target (leakage screen)
    # ------------------------------------------------------------------
    section("TRAIN COLUMN / TARGET CORRELATIONS (Spearman)")
    corr_rows = []
    for c in train.columns:
        if c == target or c in id_like:
            continue
        v = to_num(train[c])
        if v.notna().sum() < 100 or v.nunique() < 2:
            continue
        corr = v.corr(y, method="spearman")
        corr_rows.append((c, corr, float(v.notna().mean())))
    corr_df = pd.DataFrame(corr_rows, columns=["col", "spearman", "non_null"]).sort_values("spearman", key=lambda s: s.abs(), ascending=False)
    log(corr_df.head(30).to_string(index=False))
    JSON_OUT["train_correlations"] = corr_df.head(30).to_dict(orient="records")

    # ------------------------------------------------------------------
    # 6. load filtered history for last snapshot / aggregates
    # ------------------------------------------------------------------
    section("HISTORY: last snapshot and aggregates")
    usecols2 = list(dict.fromkeys(keys_hist + ["month"] + nums + cats))
    log(f"loading history (<= {CUTOFF}) with {len(usecols2)} columns ...")
    parts = []
    for ch in pd.read_csv(hist_path, usecols=usecols2, chunksize=250_000, low_memory=False):
        m = pd.to_numeric(ch["month"], errors="coerce")
        ch = ch.loc[m <= CUTOFF].copy()
        ch["month"] = m.loc[m <= CUTOFF].astype("int64")
        if ch.empty:
            continue
        for c in nums:
            ch[c] = to_num(ch[c]).astype("float32")
        for c in cats:
            ch[c] = ch[c].astype("category")
        parts.append(ch)
        log(f"  chunk {len(parts):2d}: +{len(ch):,} rows, total={sum(len(p) for p in parts):,}, mem={mem_mb():.0f} MB")
        if mem_mb() > 2200:
            log("  WARNING: high memory; stop loading more chunks (results will be partial)")
            break
    h = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    log(f"history loaded: {h.shape}, mem={mem_mb():.0f} MB")

    h = h.sort_values(keys_hist + ["month"], kind="mergesort")
    last = h.groupby(keys_hist, sort=False).tail(1).set_index(keys_hist)
    n_months_h = h.groupby(keys_hist, sort=False).size().rename("n_months")
    first_h = h.groupby(keys_hist, sort=False)["month"].min().rename("first_month")
    F = last[nums + cats + ["month"]].copy()
    F["gap"] = CUTOFF - F.pop("month")
    F = F.join(n_months_h).join(first_h)

    if not args.light:
        log("computing full-history mean/max/min ...")
        agg = h.groupby(keys_hist, sort=False)[nums].agg(["mean", "max", "min"])
        agg.columns = ["_".join(c) for c in agg.columns]
        F = F.join(agg)
        del agg
        gc.collect()

        log("computing last-3m mean ...")
        recent = h[h["month"] >= CUTOFF - 2]
        m3 = recent.groupby(keys_hist, sort=False)[nums].mean().add_suffix("_mean3")
        F = F.join(m3)
        del recent, m3
        gc.collect()

        log("computing last-6m mean/std ...")
        recent6 = h[h["month"] >= CUTOFF - 5]
        g6 = recent6.groupby(keys_hist, sort=False)[nums]
        m6 = g6.mean().add_suffix("_mean6")
        s6 = g6.std().add_suffix("_std6")
        F = F.join(m6).join(s6)
        del recent6, g6, m6, s6
        gc.collect()

        for c in ["revenu_total", "total_recharge", "usage_voix", "total_usage_data", "arpu"]:
            if c in nums and f"{c}_mean3" in F.columns:
                F[f"{c}_trend3"] = F[c] - F[f"{c}_mean3"]
                F[f"{c}_ratio3"] = (F[c] + 1e-6) / (F[f"{c}_mean3"] + 1e-6)

    log(f"feature frame: {F.shape}, mem={mem_mb():.0f} MB")

    # merge into train and inspect last-value correlations
    F2 = F.copy()
    F2["_key"] = key_strings(F2.reset_index(), keys_hist).values
    F2 = F2.drop(columns=keys_hist, errors="ignore").set_index("_key")
    trainF = tr.merge(F2, left_on="_key", right_index=True, how="left")

    last_corr = []
    for c in F2.columns:
        if c in cats or c == "_key":
            continue
        v = to_num(trainF[c])
        if v.notna().sum() < 100 or v.nunique() < 2:
            continue
        last_corr.append((c, v.corr(y, method="spearman"), float(v.notna().mean())))
    last_corr_df = pd.DataFrame(last_corr, columns=["feature", "spearman", "coverage"]).sort_values(
        "spearman", key=lambda s: s.abs(), ascending=False)
    log("last-snapshot feature correlations with target (top 30):")
    log(last_corr_df.head(30).to_string(index=False))
    JSON_OUT["last_feature_correlations"] = last_corr_df.head(30).to_dict(orient="records")

    # churn flag cross-tabs
    for c in ["churn_any", "churn_max", "churn_mobile"]:
        if c in trainF.columns:
            log(f"target rate by last {c}:")
            log(trainF.groupby(trainF[c].fillna(-1))[target].agg(["count", "mean"]).to_string())

    # ------------------------------------------------------------------
    # 7. baseline model + importance
    # ------------------------------------------------------------------
    if not args.light:
        section("BASELINE LIGHTGBM (80/20 holdout) + FEATURE IMPORTANCE")
        try:
            import lightgbm as lgb
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import average_precision_score

            data = pd.concat([train, test], ignore_index=True)
            data["_key"] = pd.concat([train_keys, test_keys], ignore_index=True).values
            data = data.merge(F2, left_on="_key", right_index=True, how="left")
            for c in cats:
                if c in data.columns:
                    data[c] = data[c].astype("category")
            drop = set(id_like + ["_key", target])
            feats = [c for c in data.columns if c not in drop]
            X = data[feats]
            Xtr, Xte = X.iloc[:len(train)], X.iloc[len(train):]
            ytr = y.values

            Xa, Xb, ya, yb = train_test_split(
                Xtr, ytr, test_size=0.2, random_state=42, stratify=ytr)
            model = lgb.LGBMClassifier(
                n_estimators=3000, learning_rate=0.02, num_leaves=31,
                min_child_samples=100, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.6, reg_lambda=5, verbose=-1,
                n_jobs=2, random_state=42)
            model.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="average_precision",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            pred = model.predict_proba(Xb)[:, 1]
            ap = average_precision_score(yb, pred)
            log(f"holdout PR-AUC: {ap:.5f}  (best_iter={model.best_iteration_})")
            JSON_OUT["holdout_pr_auc"] = float(ap)

            imp = pd.DataFrame({
                "feature": model.feature_name_,
                "gain": model.booster_.feature_importance(importance_type="gain"),
                "split": model.booster_.feature_importance(importance_type="split"),
            }).sort_values("gain", ascending=False)
            imp["gain_pct"] = imp["gain"] / imp["gain"].sum() * 100
            log("top 35 features by gain:")
            log(imp.head(35).to_string(index=False))
            imp.to_csv(out_dir / "t1_baseline_importance.csv", index=False)
            JSON_OUT["baseline_top_features"] = imp.head(35).to_dict(orient="records")
        except Exception as e:
            log(f"baseline model failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    # 8. save
    # ------------------------------------------------------------------
    section("DONE")
    log(f"peak memory: {mem_mb():.0f} MB")
    report_path = out_dir / "t1_audit_report.txt"
    report_path.write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    with open(out_dir / "t1_audit.json", "w", encoding="utf-8") as f:
        json.dump(JSON_OUT, f, indent=2, default=str)
    log(f"wrote {report_path}")
    log(f"wrote {out_dir / 't1_audit.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
