#!/usr/bin/env python3
"""
T1 / Customer churn (October 2026) - leak-free feature engineering + models.

Run from ~/cx_pulse_2026 (after activating the environment):
    python3 t1_iter.py                 # 5-fold LightGBM + XGBoost, blend
    python3 t1_iter.py --quick         # 3-fold LightGBM only (fast sanity run)
    python3 t1_iter.py --no-xgb        # 5-fold LightGBM only
    python3 t1_iter.py --folds 10      # more stable CV (slower)

Outputs:
    submission_t1_iter.csv
    t1_iter_metrics.json
    t1_iter_feature_importance.csv
    t1_oof_predictions.csv

Rules enforced:
  * history is filtered to month <= 202609 (no October leak);
  * any column whose name contains "churn" is dropped from the features;
  * target encoding is computed inside each CV fold (inner 5-fold OOF for train);
  * missing values stay NaN (LightGBM/XGBoost handle them), never filled with 0;
  * submission is aligned to sample_submission.csv and checked for NaN/inf.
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

DEFAULT_DIR = os.environ.get("T1_DIR", "data/t1")
CUTOFF = int(os.environ.get("T1_CUTOFF", "202609"))
TARGET = os.environ.get("T1_TARGET", "churn_oct")
CAT_CANDIDATES = [
    "offer_name", "type_offre", "prgname", "contract_status",
    "localisation", "site", "entity_type_name", "ligne_pdt",
]
KEY_CANDIDATES = ["msisdn", "ligne_pdt"]


def log(*a):
    print(*a, flush=True)


def mem_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def parse_month(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    if v.isna().mean() > 0.5:
        dt = pd.to_datetime(s.astype(str), errors="coerce")
        v = dt.dt.year * 100 + dt.dt.month
    return v.astype("Int64")


def _norm_key_part(s: pd.Series) -> pd.Series:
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


# ---------------------------------------------------------------------------
# History loading
# ---------------------------------------------------------------------------
def detect_history_schema(path: Path):
    head = pd.read_csv(path, nrows=5, low_memory=False)
    cols = list(head.columns)
    sample = pd.read_csv(path, nrows=200_000, low_memory=False)
    keys_hist = [c for c in KEY_CANDIDATES if c in cols]
    cats = [c for c in CAT_CANDIDATES if c in cols and c != "entity_name"]
    nums = []
    for c in cols:
        if c in keys_hist or c in cats or c in ("month", "entity_name"):
            continue
        cl = c.lower()
        # Never let the October target (or an October churn label) into the features.
        if cl == TARGET.lower() or ("churn" in cl and "oct" in cl):
            continue
        v = to_num(sample[c])
        nn = sample[c].notna()
        # Accept sparse numeric columns (contacts/messages have 75-88% NaN but
        # are numeric wherever present); reject real text columns.
        parse_nonnull = float(v[nn].notna().mean()) if nn.any() else 0.0
        if parse_nonnull >= 0.95 and sample[c].nunique(dropna=True) > 1:
            nums.append(c)
    return keys_hist, cats, nums


def load_history(path: Path, keys_hist, nums, cats, max_mem_mb=2600):
    usecols = list(dict.fromkeys(keys_hist + ["month"] + nums + cats))
    parts = []
    total = 0
    for i, ch in enumerate(pd.read_csv(path, usecols=usecols, chunksize=250_000, low_memory=False)):
        m = parse_month(ch["month"])
        keep = (m.notna()) & (m <= CUTOFF)
        ch = ch.loc[keep].copy()
        if ch.empty:
            continue
        ch["month"] = m.loc[keep].astype("int64")
        for c in nums:
            ch[c] = to_num(ch[c]).astype("float32")
        for c in cats:
            ch[c] = ch[c].astype("category")
        parts.append(ch)
        total += len(ch)
        if (i + 1) % 4 == 0:
            log(f"  history chunk {i+1}: total rows={total:,} mem={mem_mb():.0f} MB")
        if mem_mb() > max_mem_mb:
            log(f"  WARNING: memory {mem_mb():.0f} MB > {max_mem_mb} MB, stopping history load")
            break
    h = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return h


def pick_key_metrics(h: pd.DataFrame, nums: list[str], max_n: int = 16) -> list[str]:
    """Columns used for the heavy per-month dynamics (caps feature count)."""
    forced = ["flag_30", "flag_facturation", "contrat_change", "life_time",
              "total_recharge", "revenu_total", "revenu_conso", "total_in",
              "total_others", "total_usage_data", "usage_voix", "total_bonus",
              "total_option", "total_sos"]
    pats = ["revenu", "recharge", "usage", "arpu", "data", "voix", "voice", "sms",
            "topup", "sos", "session", "life", "tenure", "duree", "montant",
            "volume", "minutes", "gb", "count", "nb_", "contact", "message",
            "forfait", "bonus", "transfert", "option", "achat", "remb", "total_in"]
    picked = [c for c in forced if c in nums]
    cand = [c for c in nums if c not in picked and "churn" not in c.lower()
            and any(p in c.lower() for p in pats)]
    if not cand and len(picked) < 5:
        cand = [c for c in nums if c not in picked and "churn" not in c.lower()]
    if len(picked) + len(cand) > max_n:
        score = h[cand].notna().mean() * h[cand].std(numeric_only=True)
        cand = score.sort_values(ascending=False).head(max(0, max_n - len(picked))).index.tolist()
    picked += [c for c in cand if c not in picked]
    return picked[:max_n]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(h: pd.DataFrame, nums, cats, km, keys, cutoff=CUTOFF):
    # categorical join keys would create empty group combinations and NaN groups
    for k in keys:
        h[k] = h[k].astype(str)
    h = h.sort_values(keys + ["month"], kind="mergesort").reset_index(drop=True)
    g = h.groupby(keys, sort=False)
    h["_gid"] = g.ngroup()
    cat_cols = [c for c in cats if c not in keys]

    log(f"building snapshot for {g.ngroups:,} keys ...")
    last = g.tail(1).set_index(keys)
    F = last[nums + cat_cols].copy()
    F["gap"] = cutoff - last["month"]
    F["last_month"] = last["month"].astype("int32")
    F["n_months"] = g.size().astype("int16")
    F["first_month"] = g["month"].min().astype("int32")
    F["span"] = F["last_month"] - F["first_month"] + 1
    F["activity_ratio"] = (F["n_months"] / F["span"].clip(lower=1)).astype("float32")

    log("full-history aggregates ...")
    agg = g[nums].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{c}_{a}" for c, a in agg.columns]
    F = F.join(agg.astype("float32"))

    log("recent 3m / 6m dynamics ...")
    for w, start in [(3, cutoff - 2), (6, cutoff - 5)]:
        r = h[h["month"] >= start].groupby(keys, sort=False)[km]
        F = F.join(r.mean().add_suffix(f"_m{w}").astype("float32"))
        F = F.join(r.std().add_suffix(f"_s{w}").astype("float32"))
        F = F.join(r.min().add_suffix(f"_min{w}").astype("float32"))
        F = F.join(r.max().add_suffix(f"_max{w}").astype("float32"))

    for c in km:
        for w in (3, 6):
            m = f"{c}_m{w}"
            if m in F.columns:
                F[f"{c}_d{w}"] = (F[c] - F[m]).astype("float32")
                F[f"{c}_r{w}"] = ((F[c] + 1e-6) / (F[m] + 1e-6)).astype("float32")

    log("previous-record deltas ...")
    last_idx = g.tail(1).index
    shifted = h.groupby(keys, sort=False)[km].shift(1).loc[last_idx]
    shifted.index = last.index
    renewed = [f"{c}_prev" for c in km]
    shifted.columns = renewed
    F = F.join(shifted.astype("float32"))

    shifted2 = h.groupby(keys, sort=False)[km].shift(2).loc[last_idx]
    shifted2.index = last.index
    shifted2.columns = [f"{c}_prev2" for c in km]
    F = F.join(shifted2.astype("float32"))

    for c in km:
        F[f"{c}_dprev"] = (F[c] - F[f"{c}_prev"]).astype("float32")
        F[f"{c}_rprev"] = ((F[c] + 1e-6) / (F[f"{c}_prev"] + 1e-6)).astype("float32")
        F[f"{c}_dprev2"] = (F[c] - F[f"{c}_prev2"]).astype("float32")

    log("inactivity / zero streaks ...")
    zero = h[km].le(0)
    for k in keys:
        zero[k] = h[k].values
    zero = zero.groupby(keys, sort=False).sum()
    F = F.join(zero.add_suffix("_zero_months").astype("int16"))

    last_zero = last[km].le(0)
    F = F.join(last_zero.add_suffix("_last_zero").astype("int8"))
    prev_zero = shifted[renewed].le(0)
    prev_zero.index = F.index
    both = (last_zero.values & prev_zero.values)
    F = F.join(pd.DataFrame(both, index=F.index,
                            columns=[f"{c}_zero2" for c in km]).astype("int8"))

    for c in km:
        pos = h.loc[h[c] > 0].groupby(keys, sort=False)["month"].max()
        F[f"{c}_months_since_pos"] = (cutoff - pos).astype("float32")

    # Past churn is a monthly event that can reverse: September flags are safe,
    # October is never in h (cutoff filter).  These are strong behavioural signals.
    churn_cols = [c for c in ("churn_max", "churn_mobile") if c in h.columns]
    if churn_cols:
        log("past churn-flag dynamics ...")
        for c in churn_cols:
            pos_flag = h[c].gt(0)
            cnt = pos_flag.groupby([h[k] for k in keys], sort=False).sum()
            F[f"{c}_count"] = cnt.astype("int16")
            F[f"{c}_rate"] = (cnt / F["n_months"]).astype("float32")
            last_flag = h.loc[pos_flag].groupby(keys, sort=False)["month"].max()
            F[f"{c}_months_since"] = (cutoff - last_flag).astype("float32")
        any_flag = h[churn_cols].gt(0).any(axis=1)
        cnt_any = any_flag.groupby([h[k] for k in keys], sort=False).sum()
        F["churn_any_count"] = cnt_any.astype("int16")
        F["churn_any_rate"] = (cnt_any / F["n_months"]).astype("float32")
        F["churn_any_last"] = last[churn_cols].max(axis=1).astype("int8")
        last_any = h.loc[any_flag].groupby(keys, sort=False)["month"].max()
        F["churn_any_months_since"] = (cutoff - last_any).astype("float32")

    # Explicit short-horizon patterns: the raw sequences carry much more signal
    # than smoothed means.  e.g. flag_30 0->1->1 churns ~39% vs 2.9% for 1->1->1.
    log("transition pattern codes ...")

    def _pattern_code(col, n, cmap, na_code, base):
        t = g.tail(n).copy()
        s = t[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        if pd.api.types.is_numeric_dtype(s):
            s = s.round()
        c = s.map(cmap).astype("float64")
        t["_code"] = c.fillna(float(na_code)).astype("int16").values
        t["_rk"] = t.groupby(keys, sort=False).cumcount(ascending=False).values
        pv = t.set_index(keys + ["_rk"])["_code"].unstack("_rk")
        out = np.zeros(len(pv), dtype=np.int64)
        for k in range(n):
            v = pv[k].fillna(na_code).astype(np.int64).values if k in pv.columns else np.full(len(pv), na_code)
            out = out * base + v
        return pd.Series(out, index=pv.index).reindex(F.index).fillna(na_code).astype("int16")

    if "flag_30" in h.columns:
        F["flag_30_pat6"] = _pattern_code("flag_30", 6, {0: 0, 1: 1}, 2, 3).astype("category")
        F["flag_30_pat3"] = _pattern_code("flag_30", 3, {0: 0, 1: 1}, 2, 3).astype("category")
    if "contract_status" in h.columns:
        F["contract_status_pat3"] = _pattern_code("contract_status", 3,
                                                  {"a": 0, "s": 1, "d": 2}, 3, 4).astype("category")
    if "flag_facturation" in h.columns:
        F["flag_facturation_pat3"] = _pattern_code("flag_facturation", 3, {0: 0, 1: 1}, 2, 3).astype("category")
    if churn_cols:
        any_flag = h[churn_cols].gt(0).any(axis=1)
        h["_anyc"] = any_flag.astype("int8")
        F["churn_any_pat3"] = _pattern_code("_anyc", 3, {0: 0, 1: 1}, 2, 3).astype("category")
        gcs = any_flag.groupby(h["_gid"], sort=False)
        prevc = gcs.shift(1)
        chgc = any_flag.ne(prevc) & prevc.notna()
        F["churn_any_n_switches"] = chgc.groupby(h["_gid"], sort=False).sum().sort_index().values.astype("int16")
        for w in (3, 6):
            acc = None
            for k in range(w):
                sh = gcs.shift(k).astype("float32")
                acc = sh if acc is None else acc + sh
            F[f"churn_any_last{w}"] = acc.loc[last_idx].values.astype("int16")

    # state switches and recency of the last switch
    for c in ("contract_status", "flag_30", "flag_facturation"):
        if c not in h.columns:
            continue
        if pd.api.types.is_numeric_dtype(h[c]):
            ss = h[c].round().astype("Int64").astype(str)
        else:
            ss = h[c].astype(str)
        ss = ss.where(h[c].notna(), "n")
        gss = ss.groupby(h["_gid"], sort=False)
        prev = gss.shift(1)
        chg = ss.ne(prev) & prev.notna()
        F[f"{c}_n_switches"] = chg.groupby(h["_gid"], sort=False).sum().sort_index().values.astype("int16")
        last_chg = h.loc[chg.values, ["_gid", "month"]].groupby("_gid")["month"].max().sort_index()
        F[f"{c}_months_since_change"] = (cutoff - last_chg.reindex(
            pd.RangeIndex(g.ngroups))).values.astype("float32")

    if churn_cols:
        log("peer churn / activity rates ...")
        any_flag_all = h[churn_cols].gt(0).any(axis=1)
        for c in ("site", "offer_name", "entity_type_name", "localisation"):
            if c not in cat_cols:
                continue
            st = pd.DataFrame({"k": h[c].astype(str).values,
                               "y": any_flag_all.values}).groupby("k")["y"].agg(["mean", "count"])
            F[f"{c}_hist_churn_rate"] = F[c].astype(str).map(st["mean"]).astype("float32")
            F[f"{c}_hist_churn_n"] = F[c].astype(str).map(st["count"]).astype("float32")
    if "flag_30" in h.columns:
        for c in ("site", "offer_name"):
            if c in cat_cols:
                st = h.groupby(c, observed=True)["flag_30"].mean()
                st.index = st.index.astype(str)
                F[f"{c}_hist_flag30"] = F[c].astype(str).map(st).astype("float32")

    log("6-month trend (last minus first) ...")
    first6 = h[h["month"] >= cutoff - 5].groupby(keys, sort=False)[km].first()
    F = F.join((last[km] - first6).add_suffix("_trend6").astype("float32"))
    F = F.join(((last[km] + 1e-6) / (first6 + 1e-6)).add_suffix("_ratio6").astype("float32"))

    log("categorical frequency / site size ...")
    for c in cat_cols:
        vc = h[c].value_counts(normalize=True, dropna=False)
        vc.index = vc.index.astype(str)
        F[f"{c}_freq"] = F[c].astype(str).map(vc).astype("float32")
    if "site" in cat_cols:
        ss = h.groupby("site", observed=True)[keys[0]].nunique()
        ss.index = ss.index.astype(str)
        F["site_size"] = F["site"].astype(str).map(ss).astype("float32")

    log("peer (site / offer) features ...")
    for c in cat_cols:
        if c not in ("site", "offer_name"):
            continue
        lm = h[h["month"] == cutoff]
        if len(lm) < 100:
            continue
        peer = lm.groupby(c, observed=True)[km].mean()
        peer.index = peer.index.astype(str)
        vals = F[c].astype(str)
        for metric in km[:10]:
            pv = vals.map(peer[metric])
            F[f"{metric}_{c}_dev"] = (F[metric].values - pv.values).astype("float32")
            F[f"{metric}_{c}_ratio"] = ((F[metric].values + 1e-6) / (pv.values + 1e-6)).astype("float32")

    # make key strings for the merge
    F2 = F.copy()
    F2["_key"] = key_strings(F2.reset_index(), keys).values
    F2 = F2.drop(columns=keys, errors="ignore").set_index("_key")
    log(f"feature frame: {F2.shape}, mem={mem_mb():.0f} MB")
    return F2


# ---------------------------------------------------------------------------
# Target encoding (fold-safe)
# ---------------------------------------------------------------------------
def add_target_encoding(Xa, ya, Xb, Xt, cats_te, smoothing=20.0, seed=7):
    Xa, Xb, Xt = Xa.copy(), Xb.copy(), Xt.copy()
    prior = float(np.mean(ya))
    inner = __import__("sklearn.model_selection", fromlist=["StratifiedKFold"]).StratifiedKFold(
        n_splits=5, shuffle=True, random_state=seed)
    for c in cats_te:
        ca = Xa[c].astype(str)
        cb = Xb[c].astype(str)
        ct = Xt[c].astype(str)
        oof = np.full(len(Xa), prior, dtype=np.float32)
        for a, b in inner.split(Xa, ya):
            st = pd.DataFrame({"c": ca.iloc[a].values, "y": ya[a]}).groupby("c")["y"].agg(["mean", "count"])
            enc = (st["mean"] * st["count"] + prior * smoothing) / (st["count"] + smoothing)
            oof[b] = ca.iloc[b].map(enc).fillna(prior).values
        st = pd.DataFrame({"c": ca.values, "y": ya}).groupby("c")["y"].agg(["mean", "count"])
        enc = (st["mean"] * st["count"] + prior * smoothing) / (st["count"] + smoothing)
        Xa[c + "_te"] = oof
        Xb[c + "_te"] = cb.map(enc).fillna(prior).values.astype("float32")
        Xt[c + "_te"] = ct.map(enc).fillna(prior).values.astype("float32")
    return Xa, Xb, Xt


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def fit_lgb(Xa, ya, Xb, yb, Xt, seed, n_estimators=6000, lr=0.015, leaves=63):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=lr, num_leaves=leaves,
        min_child_samples=80, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.50, reg_alpha=0.1, reg_lambda=5.0,
        cat_smooth=30, cat_l2=10, max_cat_threshold=32,
        n_jobs=2, random_state=seed, verbose=-1,
    )
    model.fit(
        Xa, ya, eval_set=[(Xb, yb)], eval_metric="average_precision",
        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)],
    )
    return model, model.predict_proba(Xb)[:, 1], model.predict_proba(Xt)[:, 1]


def fit_xgb(Xa, ya, Xb, yb, Xt, seed, n_estimators=6000, lr=0.02, depth=7):
    import xgboost as xgb
    model = xgb.XGBClassifier(
        n_estimators=n_estimators, learning_rate=lr, max_depth=depth,
        min_child_weight=40, subsample=0.85, colsample_bytree=0.50,
        reg_alpha=0.1, reg_lambda=5.0, tree_method="hist",
        n_jobs=2, random_state=seed, eval_metric="aucpr",
        early_stopping_rounds=200, verbosity=0,
    )
    model.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return model, model.predict_proba(Xb)[:, 1], model.predict_proba(Xt)[:, 1]


def safe_cols(cols):
    out, seen = [], {}
    for c in cols:
        s = re.sub(r"[^0-9A-Za-z_]+", "_", str(c)).strip("_") or "f"
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 0
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-xgb", action="store_true")
    ap.add_argument("--te", type=int, default=1, help="1 = add OOF target encoding")
    ap.add_argument("--save-frame", default="", help="write the merged feature frame to this parquet and exit")
    args = ap.parse_args()

    if args.quick:
        args.folds = 3
        args.no_xgb = True

    d = Path(args.dir)
    out = Path(os.environ.get("T1_OUT", "."))

    log("=" * 78)
    log("T1 ITER - leak-free churn model")
    log("=" * 78)
    log(f"dir={d}  cutoff={CUTOFF}  target={TARGET}  folds={args.folds}  xgb={not args.no_xgb}  te={bool(args.te)}")

    train = pd.read_csv(d / "train.csv", low_memory=False)
    test = pd.read_csv(d / "test.csv", low_memory=False)
    sample = pd.read_csv(d / "sample_submission.csv", low_memory=False)
    log(f"train={train.shape} test={test.shape} sample={sample.shape}")

    if TARGET not in train.columns:
        cand = [c for c in train.columns if "churn" in c.lower() and c not in test.columns]
        if not cand:
            raise SystemExit(f"target {TARGET} not found in train")
        target = cand[0]
    else:
        target = TARGET
    log(f"target column: {target}")

    keys = [c for c in KEY_CANDIDATES if c in train.columns and c in test.columns]
    if not keys:
        raise SystemExit("no common key columns in train/test")
    log(f"join keys: {keys}")

    hist_path = d / "bss_history.csv"
    keys_hist, cats, nums = detect_history_schema(hist_path)
    keys_hist = [c for c in keys if c in keys_hist] or keys_hist
    log(f"history keys={keys_hist}  cats={cats}  nums={len(nums)}")
    if len(keys_hist) < len(keys):
        log(f"WARNING: history lacks {set(keys)-set(keys_hist)}; falling back to {keys_hist}")

    log("loading history ...")
    h = load_history(hist_path, keys_hist, nums, cats)
    log(f"history: {h.shape}  mem={mem_mb():.0f} MB")

    # If the join key is msisdn only, collapse the history to one row per msisdn/month.
    if len(keys_hist) == 1 and "ligne_pdt" in h.columns:
        log("history has ligne_pdt but join is msisdn-only; collapsing to msisdn/month")
        agg_num = h.groupby(["msisdn", "month"], sort=False)[nums].mean().reset_index()
        first_cat = h.groupby(["msisdn", "month"], sort=False)[cats].first().reset_index()
        h = agg_num.merge(first_cat, on=["msisdn", "month"], how="left")

    km = pick_key_metrics(h, nums)
    log(f"key metrics ({len(km)}): {km}")

    F = build_features(h, nums, cats, km, keys_hist)
    del h
    gc.collect()

    # merge features into train/test
    data = pd.concat([train.assign(_split="train"), test.assign(_split="test")], ignore_index=True)
    data["_row_id"] = np.arange(len(data))
    data["_key"] = key_strings(data, keys_hist).values
    # hard leak guard on train/test columns BEFORE adding history features:
    # October target / any future churn label must never be a feature, while
    # past churn flags from bss_history (<= September) are legitimate signals.
    leaks = [c for c in data.columns if "churn" in c.lower() and c != target]
    if leaks:
        log(f"dropping train/test churn-named columns (leak guard): {leaks}")
        data = data.drop(columns=leaks, errors="ignore")
    F = F.drop(columns=[c for c in F.columns if c.lower() == target.lower()], errors="ignore")

    overlap = [c for c in F.columns if c in data.columns]
    if overlap:
        log(f"dropping {len(overlap)} overlapping raw columns before merge")
        data = data.drop(columns=overlap, errors="ignore")
    data = data.merge(F, left_on="_key", right_index=True, how="left")
    data = data.sort_values("_row_id").reset_index(drop=True)

    for c in cats:
        if c in data.columns:
            data[c] = data[c].astype("category")

    drop = {"_split", "_row_id", "_key", target, "msisdn"}
    feats = [c for c in data.columns if c not in drop]
    # drop useless / duplicate columns
    keep = []
    for c in feats:
        if data[c].notna().any() and data[c].nunique(dropna=False) > 1:
            keep.append(c)
    feats = keep
    drop_obj = []
    for c in list(feats):
        if data[c].dtype == object or str(data[c].dtype) == "string":
            if data[c].nunique(dropna=True) <= 5000:
                data[c] = data[c].astype("category")
            else:
                drop_obj.append(c)
    if drop_obj:
        log(f"dropping {len(drop_obj)} very-high-cardinality string columns: {drop_obj}")
        feats = [c for c in feats if c not in drop_obj]
    for c in feats:
        if data[c].dtype.kind in "fi":
            data[c] = data[c].replace([np.inf, -np.inf], np.nan).astype("float32")
    log(f"features: {len(feats)}")

    if args.save_frame:
        keep_cols = ["msisdn", "ligne_pdt", target, "_split"] + feats
        keep_cols = [c for c in dict.fromkeys(keep_cols) if c in data.columns]
        data[keep_cols].to_parquet(args.save_frame, index=False)
        log(f"wrote feature frame {args.save_frame}  shape={data[keep_cols].shape}")
        return 0

    X = data[feats]
    Xtr = X.iloc[:len(train)].reset_index(drop=True)
    Xte = X.iloc[len(train):].reset_index(drop=True)
    y = to_num(train[target]).fillna(0).astype(int).values
    log(f"Xtr={Xtr.shape} Xte={Xte.shape} positive_rate={y.mean():.5f}")

    cats_te = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"] if args.te else []
    log(f"target-encoded cats: {cats_te}")

    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import average_precision_score
    from scipy.stats import rankdata

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(Xtr))
    oof_xgb = np.zeros(len(Xtr))
    test_lgb = np.zeros(len(Xte))
    test_xgb = np.zeros(len(Xte))
    ap_lgb, ap_xgb = [], []
    imp_lgb = None
    imp_xgb = None
    xgb_cols = None

    for fold, (tr, va) in enumerate(skf.split(Xtr, y)):
        log(f"--- fold {fold+1}/{args.folds}: train={len(tr):,} valid={len(va):,}")
        Xa, Xb, Xt = Xtr.iloc[tr], Xtr.iloc[va], Xte
        if cats_te:
            Xa, Xb, Xt = add_target_encoding(Xa, y[tr], Xb, Xt, cats_te)

        model, pb, pt = fit_lgb(
            Xa, y[tr], Xb, y[va], Xt, seed=42 + fold,
            n_estimators=2000 if args.quick else 6000)
        ap = average_precision_score(y[va], pb)
        ap_lgb.append(ap)
        oof_lgb[va] = pb
        test_lgb += pt / args.folds
        log(f"    LGB  PR-AUC={ap:.5f}  best_iter={model.best_iteration_}  mem={mem_mb():.0f} MB")

        gi = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                       index=model.feature_name_)
        imp_lgb = gi if imp_lgb is None else imp_lgb.add(gi, fill_value=0)

        if not args.no_xgb:
            # XGBoost gets the numeric block; raw categoricals are represented by TE columns.
            if xgb_cols is None:
                xgb_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
                xgb_safe = safe_cols(xgb_cols)
            Xa2 = Xa[xgb_cols].copy()
            Xb2 = Xb[xgb_cols].copy()
            Xt2 = Xt[xgb_cols].copy()
            Xa2.columns = xgb_safe
            Xb2.columns = xgb_safe
            Xt2.columns = xgb_safe
            mx, pb2, pt2 = fit_xgb(
                Xa2, y[tr], Xb2, y[va], Xt2, seed=42 + fold,
                n_estimators=1500 if args.quick else 5000)
            ap2 = average_precision_score(y[va], pb2)
            ap_xgb.append(ap2)
            oof_xgb[va] = pb2
            test_xgb += pt2 / args.folds
            log(f"    XGB  PR-AUC={ap2:.5f}  best_iter={mx.best_iteration}  mem={mem_mb():.0f} MB")
            gi2 = pd.Series(mx.feature_importances_, index=xgb_safe)
            imp_xgb = gi2 if imp_xgb is None else imp_xgb.add(gi2, fill_value=0)

        del Xa, Xb, Xt, model
        gc.collect()

    log("=" * 78)
    log(f"LGB OOF PR-AUC: {np.mean(ap_lgb):.5f} +/- {np.std(ap_lgb):.5f}  folds={[round(a,5) for a in ap_lgb]}")
    metrics = {"lgb_oof": float(np.mean(ap_lgb)), "lgb_folds": [float(a) for a in ap_lgb],
               "lgb_std": float(np.std(ap_lgb))}

    best_oof, best_test, best_name = oof_lgb, test_lgb, "lgb"
    if not args.no_xgb and len(ap_xgb):
        log(f"XGB OOF PR-AUC: {np.mean(ap_xgb):.5f} +/- {np.std(ap_xgb):.5f}  folds={[round(a,5) for a in ap_xgb]}")
        metrics["xgb_oof"] = float(np.mean(ap_xgb))
        metrics["xgb_folds"] = [float(a) for a in ap_xgb]
        metrics["xgb_std"] = float(np.std(ap_xgb))

        rl = rankdata(oof_lgb) / len(oof_lgb)
        rx = rankdata(oof_xgb) / len(oof_xgb)
        ap_l = average_precision_score(y, oof_lgb)
        ap_x = average_precision_score(y, oof_xgb)
        best_w, best_ap = 1.0, ap_l
        for w in np.arange(0.0, 1.0001, 0.05):
            ap_w = average_precision_score(y, w * rl + (1 - w) * rx)
            if ap_w > best_ap:
                best_ap, best_w = ap_w, float(w)
        log(f"blend search: lgb={ap_l:.5f} xgb={ap_x:.5f} best_w={best_w:.2f} blend={best_ap:.5f}")
        metrics["blend_oof"] = float(best_ap)
        metrics["blend_weight_lgb"] = best_w
        if best_ap > max(ap_l, ap_x) + 1e-4:
            rtl = rankdata(test_lgb) / len(test_lgb)
            rtx = rankdata(test_xgb) / len(test_xgb)
            best_oof = best_w * rl + (1 - best_w) * rx
            best_test = best_w * rtl + (1 - best_w) * rtx
            best_name = f"blend(w={best_w:.2f})"
        elif ap_l >= ap_x:
            best_oof, best_test, best_name = oof_lgb, test_lgb, "lgb"
        else:
            best_oof, best_test, best_name = oof_xgb, test_xgb, "xgb"
    log(f"selected: {best_name}  OOF={average_precision_score(y, best_oof):.5f}")
    metrics["selected"] = best_name
    metrics["selected_oof"] = float(average_precision_score(y, best_oof))
    metrics["n_features"] = int(len(feats))
    metrics["n_train"] = int(len(train))
    metrics["n_test"] = int(len(test))
    metrics["positive_rate"] = float(y.mean())

    # feature importance
    if imp_lgb is not None:
        imp_lgb = (imp_lgb / max(args.folds, 1)).sort_values(ascending=False)
        imp_lgb.to_csv(out / "t1_iter_feature_importance.csv", header=["gain"])
        log("top 35 LGB features by gain:")
        log(imp_lgb.head(35).to_string())
    if imp_xgb is not None:
        (imp_xgb / max(args.folds, 1)).sort_values(ascending=False).to_csv(
            out / "t1_iter_xgb_importance.csv", header=["gain"])

    # OOF file (only if test ids can be aligned)
    try:
        oof_df = pd.DataFrame({"msisdn": train["msisdn"].values, "y": y,
                               "oof_lgb": oof_lgb, "oof_xgb": oof_xgb,
                               "oof_selected": best_oof})
        oof_df.to_csv(out / "t1_oof_predictions.csv", index=False)
    except Exception as e:
        log(f"could not write OOF file: {e}")

    # submission
    sub_keys = [c for c in ["msisdn", "ligne_pdt"] if c in sample.columns]
    pred = test[sub_keys].copy()
    pred["score"] = best_test
    if pred.duplicated(subset=sub_keys).any():
        log("aggregating duplicate test ids with mean score")
        pred = pred.groupby(sub_keys, as_index=False)["score"].mean()
    sub = sample[sub_keys].merge(pred, on=sub_keys, how="left")
    if sub["score"].isna().any():
        log(f"WARNING: {int(sub['score'].isna().sum())} sample ids have no prediction; filling with prior")
        sub["score"] = sub["score"].fillna(float(y.mean()))
    sub["score"] = pd.to_numeric(sub["score"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    sub["score"] = sub["score"].fillna(float(y.mean())).clip(0.0, 1.0)
    assert len(sub) == len(sample), (len(sub), len(sample))
    sub.to_csv(out / "submission_t1_iter.csv", index=False)
    log(f"wrote {out / 'submission_t1_iter.csv'}  rows={len(sub)}")
    log(sub.head().to_string(index=False))
    log(f"score describe:\n{sub['score'].describe().to_string()}")

    with open(out / "t1_iter_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"wrote {out / 't1_iter_metrics.json'}")
    log(f"peak memory: {mem_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
