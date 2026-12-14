#!/usr/bin/env python3
"""
T1 v3 - per-product churn models on the cached October feature frame.

Mobile and FWA 5G have very different churn dynamics (EDA: Mobile AP ~0.63 vs
FWA AP ~0.13 with a single global model), so each product gets its own models.

Usage (from ~/cx_pulse_2026):
    python3 t1_v3.py --frame t1_frame_oct.parquet
    python3 t1_v3.py --frame t1_frame_oct.parquet --quick
    python3 t1_v3.py --frame t1_frame_oct.parquet --global-model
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

from t1_iter import add_target_encoding, safe_cols, log, mem_mb, to_num

warnings.filterwarnings("ignore")

TARGET = "churn_oct"
DEFAULT_PRODUCTS = ["Mobile", "FWA 5G"]


def feature_list(df: pd.DataFrame) -> list[str]:
    drop = {"msisdn", "ligne_pdt", TARGET, "_split"}
    feats = [c for c in df.columns if c not in drop]
    keep = []
    for c in feats:
        if not df[c].notna().any():
            continue
        if df[c].nunique(dropna=False) <= 1:
            continue
        keep.append(c)
    return keep


def lgb_params(prod: str, seed: int, quick: bool = False) -> dict:
    if "FWA" in prod:
        return dict(
            n_estimators=1500 if quick else 5000,
            learning_rate=0.02,
            num_leaves=15,
            min_child_samples=120,
            min_child_weight=0.01,
            subsample=0.85, subsample_freq=1,
            colsample_bytree=0.30,
            reg_alpha=0.5, reg_lambda=15.0,
            cat_smooth=50, cat_l2=20, max_cat_threshold=24,
            max_bin=127,
            n_jobs=2, random_state=seed, verbose=-1,
        )
    return dict(
        n_estimators=2000 if quick else 6000,
        learning_rate=0.015,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.85, subsample_freq=1,
        colsample_bytree=0.45,
        reg_alpha=0.1, reg_lambda=5.0,
        cat_smooth=30, cat_l2=10, max_cat_threshold=32,
        n_jobs=2, random_state=seed, verbose=-1,
    )


def fit_lgb(Xa, ya, Xb, yb, Xt, params):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(**params)
    model.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    return model, model.predict_proba(Xb)[:, 1], model.predict_proba(Xt)[:, 1]


def fit_xgb(Xa, ya, Xb, yb, Xt, seed, quick=False):
    import xgboost as xgb
    model = xgb.XGBClassifier(
        n_estimators=1200 if quick else 4000,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=40,
        subsample=0.85,
        colsample_bytree=0.40,
        reg_alpha=0.5, reg_lambda=10.0,
        tree_method="hist",
        n_jobs=2, random_state=seed, eval_metric="aucpr",
        early_stopping_rounds=200, verbosity=0,
    )
    model.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return model, model.predict_proba(Xb)[:, 1], model.predict_proba(Xt)[:, 1]


def ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def main():
    ap_cli = argparse.ArgumentParser()
    ap_cli.add_argument("--frame", default="t1_frame_oct.parquet")
    ap_cli.add_argument("--folds", type=int, default=5)
    ap_cli.add_argument("--quick", action="store_true")
    ap_cli.add_argument("--no-xgb", action="store_true")
    ap_cli.add_argument("--global-model", action="store_true")
    ap_cli.add_argument("--fwa-topk", type=int, default=0)
    ap_cli.add_argument("--out", default=".")
    ap_cli.add_argument("--sample", default="data/t1/sample_submission.csv")
    ap_cli.add_argument("--importance", default="", help="csv of feature gains for pruning")
    ap_cli.add_argument("--top-features", type=int, default=0, help="keep top-N features by gain")
    ap_cli.add_argument("--only-products", default="", help="comma list, e.g. 'FWA 5G'")
    ap_cli.add_argument("--fwa-spw", type=float, default=0.0, help="scale_pos_weight for FWA")
    args = ap_cli.parse_args()
    if args.quick:
        args.folds = 3
        args.no_xgb = True

    out = Path(args.out)
    log("=" * 78)
    log("T1 V3 - per-product churn models")
    log("=" * 78)
    log(f"frame={args.frame} folds={args.folds} xgb={not args.no_xgb} global={args.global_model} fwa_topk={args.fwa_topk}")

    df = pd.read_parquet(args.frame)
    log(f"frame: {df.shape}  mem={mem_mb():.0f} MB")
    if "ligne_pdt" not in df.columns:
        raise SystemExit("ligne_pdt missing from frame")
    log(f"products: {df['ligne_pdt'].value_counts().to_dict()}")
    log(f"splits: {df['_split'].value_counts().to_dict()}")
    observed = [str(p) for p in pd.unique(df["ligne_pdt"].dropna())]
    products = [p for p in DEFAULT_PRODUCTS if p in observed] or observed
    if args.only_products:
        wanted = [s.strip() for s in args.only_products.split(",") if s.strip()]
        products = [p for p in products if p in wanted]
    log(f"modeling products: {products}")

    full_train = df[df["_split"] == "train"].reset_index(drop=True)
    full_test = df[df["_split"] == "test"].reset_index(drop=True)
    del df
    gc.collect()
    y_all = to_num(full_train[TARGET]).fillna(0).astype(int).values
    log(f"train={len(full_train):,} pos={int(y_all.sum())} rate={y_all.mean():.5f} test={len(full_test):,}")
    for p in products:
        m = full_train["ligne_pdt"].astype(str).values == p
        log(f"  {p}: n={m.sum():,} pos={int(y_all[m].sum())} rate={y_all[m].mean():.4f}")

    from sklearn.model_selection import StratifiedKFold

    feats_all = feature_list(full_train)
    cats_all = [c for c in feats_all if str(full_train[c].dtype) == "category"]
    if args.importance and args.top_features:
        imp = pd.read_csv(args.importance, index_col=0)
        ranked = [c for c in imp.index if c in feats_all]
        ranked = [re.sub(r"_te$", "", c) for c in ranked]
        keep = set(ranked[: args.top_features])
        keep |= set(cats_all)
        feats_all = [c for c in feats_all if c in keep]
        log(f"pruned to top {args.top_features} + cats -> {len(feats_all)} features")
    log(f"features={len(feats_all)} categorical={cats_all}")

    oof_lgb = np.zeros(len(full_train))
    oof_xgb = np.zeros(len(full_train))
    test_lgb = np.zeros(len(full_test))
    test_xgb = np.zeros(len(full_test))
    metrics = {"per_product": {}}
    imp_all = {}
    product_models_used = []

    for prod in products:
        mtr = full_train["ligne_pdt"].astype(str).values == prod
        mte = full_test["ligne_pdt"].astype(str).values == prod
        tr_idx = np.where(mtr)[0]
        te_idx = np.where(mte)[0]
        tr = full_train.iloc[tr_idx].reset_index(drop=True)
        te = full_test.iloc[te_idx].reset_index(drop=True)
        if len(tr) == 0 or len(te) == 0:
            continue
        y = y_all[tr_idx]
        log("=" * 78)
        log(f"PRODUCT {prod}: train={len(tr):,} pos={int(y.sum())} test={len(te):,}")

        # keep only features varying inside this product
        local_feats = [c for c in feats_all if c in tr.columns and tr[c].notna().any()
                       and tr[c].nunique(dropna=False) > 1]
        # never let a product id leak as a constant
        local_feats = [c for c in local_feats if c != "ligne_pdt"]
        cats_te = [c for c in cats_all if c in local_feats]
        log(f"  local features={len(local_feats)} te-cats={cats_te}")
        X = tr[local_feats]
        Xte = te[local_feats]

        # one-shot feature pruning for the small FWA sample, done BEFORE CV
        if "FWA" in prod and args.fwa_topk and args.fwa_topk < len(local_feats):
            from sklearn.model_selection import train_test_split
            ia, ib = train_test_split(np.arange(len(tr)), test_size=0.25,
                                      stratify=y, random_state=99)
            Xa0 = X.iloc[ia]
            if cats_te:
                Xa0, Xb0, _ = add_target_encoding(Xa0, y[ia], X.iloc[ib], Xte, cats_te,
                                                  smoothing=50.0, seed=3)
            m0, _, _ = fit_lgb(Xa0, y[ia], Xb0, y[ib], Xte[:1],
                               lgb_params(prod, seed=3, quick=True))
            gi0 = pd.Series(m0.booster_.feature_importance(importance_type="gain"),
                            index=m0.feature_name_)
            top = [re.sub(r"_te$", "", c) for c in gi0.sort_values(ascending=False).index]
            keep = set(top[: args.fwa_topk]) | {c for c in cats_te if c in top[: args.fwa_topk]}
            chosen = [c for c in local_feats if c in keep]
            for c in cats_te:
                if c in keep and c not in chosen:
                    chosen.append(c)
            X = tr[chosen]
            Xte = te[chosen]
            log(f"  FWA top-{args.fwa_topk} pre-selection -> {len(chosen)} features")
            del m0, Xa0, Xb0
            gc.collect()

        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
        oof_l = np.zeros(len(tr))
        oof_x = np.zeros(len(tr))
        pt_l = np.zeros(len(te))
        pt_x = np.zeros(len(te))
        apl, apx = [], []
        imp = None
        imp_x = None
        xgb_cols = None
        xgb_safe = None

        for fold, (a, b) in enumerate(skf.split(X, y)):
            Xa, Xb = X.iloc[a], X.iloc[b]
            Xt = Xte
            if cats_te:
                Xa, Xb, Xt = add_target_encoding(Xa, y[a], Xb, Xt, cats_te,
                                                 smoothing=50.0 if "FWA" in prod else 20.0,
                                                 seed=7 + fold)

            params = lgb_params(prod, seed=42 + fold, quick=args.quick)
            if "FWA" in prod and args.fwa_spw:
                params["scale_pos_weight"] = args.fwa_spw
            model, pb, pt = fit_lgb(Xa, y[a], Xb, y[b], Xt, params)
            a_l = ap(y[b], pb)
            apl.append(a_l)
            oof_l[b] = pb
            pt_l += pt / args.folds
            gi = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                           index=model.feature_name_)
            imp = gi if imp is None else imp.add(gi, fill_value=0)
            log(f"  fold {fold+1}/{args.folds} {prod}: LGB AP={a_l:.5f} iter={model.best_iteration_} mem={mem_mb():.0f}MB")

            if not args.no_xgb:
                if xgb_cols is None:
                    num_cols = [c for c in Xa.columns if str(Xa[c].dtype) != "category"]
                    xgb_cols = num_cols
                    xgb_safe = safe_cols(num_cols)
                Xa2 = Xa[xgb_cols].copy(); Xb2 = Xb[xgb_cols].copy(); Xt2 = Xt[xgb_cols].copy()
                Xa2.columns = xgb_safe; Xb2.columns = xgb_safe; Xt2.columns = xgb_safe
                mx, pb2, pt2 = fit_xgb(Xa2, y[a], Xb2, y[b], Xt2, seed=42 + fold, quick=args.quick)
                a_x = ap(y[b], pb2)
                apx.append(a_x)
                oof_x[b] = pb2
                pt_x += pt2 / args.folds
                gi2 = pd.Series(mx.feature_importances_, index=xgb_safe)
                imp_x = gi2 if imp_x is None else imp_x.add(gi2, fill_value=0)

            del Xa, Xb
            gc.collect()

        if "FWA" in prod and args.fwa_topk and not selected_once:
            # selection never triggered (folds < 2)
            chooser = imp.sort_values(ascending=False).head(args.fwa_topk).index.tolist()
            chooser = [re.sub(r"_te$", "", c) for c in chooser]
            chosen = [c for c in local_feats if c in chooser]
            log(f"  FWA top-k fallback -> {len(chosen)} features")

        oof_lgb[tr_idx] = oof_l
        test_lgb[te_idx] = pt_l
        ap_l = ap(y, oof_l)
        dd = {"n": int(len(tr)), "pos": int(y.sum()), "lgb_oof": ap_l,
              "lgb_folds": [float(v) for v in apl], "lgb_std": float(np.std(apl))}
        log(f"{prod}: LGB OOF AP={ap_l:.5f} folds={[round(v,5) for v in apl]}")
        if not args.no_xgb:
            oof_xgb[tr_idx] = oof_x
            test_xgb[te_idx] = pt_x
            ap_x = ap(y, oof_x)
            dd["xgb_oof"] = ap_x
            dd["xgb_folds"] = [float(v) for v in apx]
            log(f"{prod}: XGB OOF AP={ap_x:.5f} folds={[round(v,5) for v in apx]}")
            # within-product blend
            best_w, best_v = 1.0, ap_l
            for w in np.arange(0.0, 1.0001, 0.05):
                v = ap(y, w * oof_l + (1 - w) * oof_x)
                if v > best_v:
                    best_v, best_w = v, float(w)
            dd["blend_w_lgb"] = best_w
            dd["blend_oof"] = float(best_v)
            log(f"{prod}: within-product blend w_lgb={best_w:.2f} AP={best_v:.5f}")
            # apply chosen holdout weights only if better than both
            if best_v > max(ap_l, ap_x) + 1e-4:
                oof_lgb[tr_idx] = best_w * oof_l + (1 - best_w) * oof_x
                test_lgb[te_idx] = best_w * pt_l + (1 - best_w) * pt_x
        metrics["per_product"][prod] = dd
        product_models_used.append(prod)

        if imp is not None:
            imp_all[prod] = (imp / max(args.folds, 1)).sort_values(ascending=False)
        del tr, te, X, Xte
        gc.collect()

    # ---------------- overall OOF evaluation ----------------
    log("=" * 78)
    overall_lgb = ap(y_all, oof_lgb)
    metrics["overall_lgb"] = overall_lgb
    log(f"OVERALL product-model OOF AP (lgb) = {overall_lgb:.5f}")
    for p in products:
        m = full_train["ligne_pdt"].astype(str).values == p
        metrics[f"overall_{p}_ap"] = ap(y_all[m], oof_lgb[m])
        log(f"  {p}: AP={metrics[f'overall_{p}_ap']:.5f}")

    final_oof, final_test = oof_lgb.copy(), test_lgb.copy()
    if not args.no_xgb:
        overall_xgb = ap(y_all, oof_xgb)
        metrics["overall_xgb"] = overall_xgb
        log(f"OVERALL product-model OOF AP (xgb) = {overall_xgb:.5f}")
        best_w, best_v = 1.0, overall_lgb
        for w in np.arange(0.0, 1.0001, 0.05):
            v = ap(y_all, w * oof_lgb + (1 - w) * oof_xgb)
            if v > best_v:
                best_v, best_w = v, float(w)
        metrics["overall_blend_w_lgb"] = best_w
        metrics["overall_blend"] = float(best_v)
        log(f"OVERALL blend w_lgb={best_w:.2f} AP={best_v:.5f}")
        if best_v > max(overall_lgb, overall_xgb) + 1e-4:
            final_oof = best_w * oof_lgb + (1 - best_w) * oof_xgb
            final_test = best_w * test_lgb + (1 - best_w) * test_xgb

    metrics["selected_oof"] = ap(y_all, final_oof)

    # ---------------- optional global model ----------------
    if args.global_model:
        log("-" * 78)
        log("GLOBAL reference model (all products, one LGB)")
        local_feats = [c for c in feats_all]
        cats_te = [c for c in cats_all if c in local_feats]
        X = full_train[local_feats]
        Xte = full_test[local_feats]
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
        oof_g = np.zeros(len(full_train))
        pt_g = np.zeros(len(full_test))
        apg = []
        for fold, (a, b) in enumerate(skf.split(X, y_all)):
            Xa, Xb, Xt = X.iloc[a], X.iloc[b], Xte
            if cats_te:
                Xa, Xb, Xt = add_target_encoding(Xa, y_all[a], Xb, Xt, cats_te, smoothing=20.0, seed=7 + fold)
            model, pb, pt = fit_lgb(Xa, y_all[a], Xb, y_all[b], Xt,
                                    lgb_params("Mobile", seed=42 + fold, quick=args.quick))
            apg.append(ap(y_all[b], pb))
            oof_g[b] = pb
            pt_g += pt / args.folds
            log(f"  fold {fold+1}: global LGB AP={apg[-1]:.5f} iter={model.best_iteration_}")
            del Xa, Xb
            gc.collect()
        metrics["global_oof"] = ap(y_all, oof_g)
        log(f"GLOBAL OOF AP = {metrics['global_oof']:.5f}")
        best_w, best_v = 1.0, metrics["selected_oof"]
        for w in np.arange(0.0, 1.0001, 0.05):
            v = ap(y_all, w * final_oof + (1 - w) * oof_g)
            if v > best_v:
                best_v, best_w = v, float(w)
        metrics["global_mix_w_product"] = best_w
        metrics["global_mix_oof"] = float(best_v)
        log(f"PRODUCT+GLOBAL mix w_product={best_w:.2f} AP={best_v:.5f}")
        if best_v > metrics["selected_oof"] + 1e-4:
            final_oof = best_w * final_oof + (1 - best_w) * oof_g
            final_test = best_w * final_test + (1 - best_w) * pt_g
            metrics["selected_oof"] = ap(y_all, final_oof)

    # ---------------- submission ----------------
    sub = pd.read_csv(args.sample)
    pred = full_test[["msisdn"]].copy()
    pred["score"] = final_test
    pred = pred.groupby("msisdn", as_index=False)["score"].mean()
    sub = sub[["msisdn"]].merge(pred, on="msisdn", how="left")
    if sub["score"].isna().any():
        log(f"WARNING: {int(sub['score'].isna().sum())} missing predictions -> prior")
        sub["score"] = sub["score"].fillna(float(y_all.mean()))
    sub["score"] = pd.to_numeric(sub["score"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(float(y_all.mean())).clip(0, 1)
    sub.to_csv(out / "submission_t1_v3.csv", index=False)
    log(f"wrote {out/'submission_t1_v3.csv'} rows={len(sub)}")
    log(sub["score"].describe().to_string())

    pd.DataFrame({"msisdn": full_train["msisdn"], "y": y_all,
                  "oof_lgb": oof_lgb, "oof_xgb": oof_xgb,
                  "oof_selected": final_oof}).to_csv(out / "t1_v3_oof.csv", index=False)
    for prod, imp in imp_all.items():
        fn = f"t1_v3_imp_{prod.replace(' ', '_').replace('5G','5G')}.csv"
        imp.to_csv(out / fn, header=["gain"])
        log(f"top 25 {prod} features:")
        log(imp.head(25).to_string())
    with open(out / "t1_v3_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"wrote {out/'t1_v3_metrics.json'}")
    log(f"peak mem {mem_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
