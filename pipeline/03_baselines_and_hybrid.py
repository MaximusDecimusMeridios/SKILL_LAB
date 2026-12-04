"""
03_baselines_and_hybrid.py
--------------------------
Build sequence-window features and train/evaluate:

  1. Poisson baseline
  2. Reasenberg-Jones (1989) generic California model
  3. Omori-Utsu / RJ fitted by Poisson MLE
  4. Temporal ETAS fitted by maximum likelihood
  5. Random Forest (Poisson criterion)
  6. XGBoost (count:poisson)
  7. Hybrid Physics + ML: stacked Poisson XGBoost with Omori/RJ and ETAS
     forecasts as features (primary), plus a multiplicative residual hybrid
     lambda_physics * exp(f_XGB(features)) as an ablation.

Also produces:
  * data/model_predictions.csv   (all splits, all count models)
  * data/spatial_predictions.csv (KDE / power-law / uniform grids)
  * data/magnitude_predictions.csv (global and shrinkage-local GR)
  * data/model_params.json

Usage:
    python 03_baselines_and_hybrid.py
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:  # pragma: no cover - Colab installs xgboost
    XGBRegressor = None
    HAS_XGB = False

from model_utils import (
    build_magnitude_forecasts,
    build_sequence_windows,
    build_spatial_forecasts,
    etas_predict_windows,
    fit_etas_sequences,
    fit_gr,
    fit_rj_params,
    gr_p_ge,
)
from seismo_utils import rj_expected_count

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42


def sum_poisson_ll(y, lam) -> float:
    y = np.asarray(y, dtype=float)
    lam = np.maximum(np.asarray(lam, dtype=float), 1e-9)
    return float(np.sum(poisson.logpmf(y, lam)))


def build_count_model(seed: int = SEED):
    """Return a Poisson-loss count regressor and a short model label."""
    if HAS_XGB:
        model = XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="count:poisson",
            random_state=seed,
            early_stopping_rounds=30,
            n_jobs=4,
        )
        return model, "xgboost"
    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=6,
        min_samples_leaf=3,
        criterion="poisson",
        random_state=seed,
        n_jobs=-1,
    )
    return model, "random_forest_fallback"


def fit_count_model(model, X_train, y_train, X_val, y_val):
    if HAS_XGB:
        try:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        except TypeError:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
                early_stopping_rounds=30,
            )
    else:
        model.fit(X_train, y_train)
    return model


def build_residual_model(seed: int = SEED):
    if HAS_XGB:
        model = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            early_stopping_rounds=30,
            n_jobs=4,
        )
        return model, "xgboost"
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )
    return model, "random_forest_fallback"


def fit_residual_model(model, X_train, y_train, X_val, y_val):
    if HAS_XGB:
        try:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        except TypeError:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
                early_stopping_rounds=30,
            )
    else:
        model.fit(X_train, y_train)
    return model


def feature_importance(model, feature_cols):
    if hasattr(model, "get_booster"):
        try:
            score = model.get_booster().get_score(importance_type="gain")
            mapped = {}
            for key, value in score.items():
                if key in feature_cols:
                    mapped[key] = float(value)
                elif key.startswith("f") and key[1:].isdigit():
                    index = int(key[1:])
                    if 0 <= index < len(feature_cols):
                        mapped[feature_cols[index]] = float(value)
            return {f: float(mapped.get(f, 0.0)) for f in feature_cols}
        except Exception:
            return {}
    if hasattr(model, "feature_importances_"):
        return {
            f: float(v)
            for f, v in zip(feature_cols, model.feature_importances_)
        }
    return {}


def prepare_matrix(df, feature_cols):
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    return X.fillna(0.0).values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=str, default="data/sequences.csv")
    parser.add_argument("--catalog", type=str, default="data/california_catalog.csv")
    parser.add_argument("--metadata", type=str, default="data/catalog_metadata.json")
    parser.add_argument("--out", type=str, default="data/model_predictions.csv")
    parser.add_argument("--spatial-out", type=str, default="data/spatial_predictions.csv")
    parser.add_argument("--magnitude-out", type=str, default="data/magnitude_predictions.csv")
    parser.add_argument("--params-out", type=str, default="data/model_params.json")
    parser.add_argument("--horizons", type=str, default="2,3,7")
    parser.add_argument("--early-days", type=float, default=1.0)
    parser.add_argument("--oof-folds", type=int, default=5)
    parser.add_argument("--no-oof", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args, _ = parser.parse_known_args()

    horizons = tuple(float(h) for h in args.horizons.split(",") if h.strip())
    if not horizons:
        raise ValueError("At least one horizon is required.")

    seq_df = pd.read_csv(args.sequences)
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")
    catalog = pd.read_csv(args.catalog)
    catalog["time"] = pd.to_datetime(catalog["time"], utc=True, errors="coerce")

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    mc = float(metadata["mc"])
    b_meta = float(metadata.get("b_global", 1.0))

    print(f"Loaded {len(seq_df):,} sequence events; Mc={mc:.2f}; horizons={horizons}")

    windows = build_sequence_windows(
        seq_df,
        catalog,
        mc=mc,
        horizons=horizons,
        early_days=args.early_days,
        b_global=b_meta,
    )
    if windows.empty:
        raise RuntimeError("No sequence windows were created.")

    # Re-estimate the b-value on training events only.
    train_mags = seq_df[
        (seq_df["split"] == "train") & (seq_df["mag"] >= mc)
    ]["mag"].values
    gr = fit_gr(train_mags, mc=mc, dm=0.1, n_boot=1000, seed=args.seed)
    b_hat = gr["b"] if np.isfinite(gr["b"]) else b_meta
    if not np.isfinite(b_hat) or b_hat <= 0:
        b_hat = 1.0

    windows["b_global"] = b_hat
    n_early = windows["n_early_1d"].values.astype(float)
    b_early = windows["b_local_early"].values.astype(float)
    windows["b_shrunk"] = np.where(
        n_early >= 10,
        (n_early * b_early + 50.0 * b_hat) / (n_early + 50.0),
        b_hat,
    )
    windows["p_m4_global"] = 10.0 ** (-b_hat * (4.0 - mc))
    windows["p_m5_global"] = 10.0 ** (-b_hat * (5.0 - mc))
    windows["p_m4_local"] = 10.0 ** (-windows["b_shrunk"].values * (4.0 - mc))
    windows["p_m5_local"] = 10.0 ** (-windows["b_shrunk"].values * (5.0 - mc))

    print(f"Train b-value: {b_hat:.3f} (95% CI {gr['ci_low']:.3f}-{gr['ci_high']:.3f})")

    train = windows[windows["split"] == "train"].reset_index(drop=True)
    val = windows[windows["split"] == "val"].reset_index(drop=True)
    test = windows[windows["split"] == "test"].reset_index(drop=True)
    if train.empty:
        raise RuntimeError("Training split is empty. Check the chronological split.")
    print(f"Windows: train={len(train)}, val={len(val)}, test={len(test)}")

    # 1. Poisson baseline
    poisson_means = train.groupby("horizon_days")["y_count"].mean().to_dict()
    global_mean = float(train["y_count"].mean())
    for df in (train, val, test):
        df["pred_poisson"] = (
            df["horizon_days"].map(poisson_means).fillna(global_mean).astype(float)
        )

    # 2. RJ generic California parameters
    for df in (train, val, test):
        df["pred_rj_generic"] = rj_expected_count(
            df["main_mag"].values,
            args.early_days,
            df["horizon_days"].values,
            a=-1.67,
            b=0.91,
            c=0.05,
            p=1.08,
            mc=mc,
        )

    # 3. Omori / RJ fitted by Poisson MLE
    rj_fit = fit_rj_params(train, b_val=b_hat, mc=mc, t1=args.early_days)
    print(
        f"Fitted Omori/RJ: a={rj_fit['a']:.3f}, c={rj_fit['c']:.4f}, "
        f"p={rj_fit['p']:.3f} (success={rj_fit['success']})"
    )
    for df in (train, val, test):
        df["pred_omori"] = rj_expected_count(
            df["main_mag"].values,
            args.early_days,
            df["horizon_days"].values,
            a=rj_fit["a"],
            b=b_hat,
            c=rj_fit["c"],
            p=rj_fit["p"],
            mc=mc,
        )

    # 4. Temporal ETAS fitted on training sequences
    train_seq_ids = seq_df[seq_df["split"] == "train"]["seq_id"].unique()
    etas_params = fit_etas_sequences(
        seq_df,
        mc=mc,
        T=max(horizons),
        seq_ids=train_seq_ids,
        n_starts=3,
    )
    print(
        f"Temporal ETAS: mu={etas_params['mu']:.4f}, K={etas_params['K']:.4f}, "
        f"alpha={etas_params['alpha']:.3f}, c={etas_params['c']:.4f}, "
        f"p={etas_params['p']:.3f} (success={etas_params['success']})"
    )
    for df in (train, val, test):
        pred = etas_predict_windows(
            seq_df, df, etas_params, mc=mc, t1=args.early_days
        )
        df["pred_etas"] = np.where(
            np.isfinite(pred) & (pred > 0), pred, df["pred_omori"].values
        )

    feature_cols = [
        "horizon_days",
        "main_mag",
        "main_depth",
        "n_early_1d",
        "max_early_mag",
        "mean_early_mag",
        "n_early_m3",
        "n_early_m4",
        "b_local_early",
        "early_spatial_std_km",
        "early_radius_km",
        "regional_rate_50km",
        "days_since_prev_m4",
    ]

    X_train = prepare_matrix(train, feature_cols)
    X_val = prepare_matrix(val, feature_cols)
    X_test = prepare_matrix(test, feature_cols)
    y_train = train["y_count"].values.astype(float)
    y_val = val["y_count"].values.astype(float)

    # 5. Random Forest baseline
    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=6,
        min_samples_leaf=3,
        criterion="poisson",
        random_state=args.seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    for df, X in ((train, X_train), (val, X_val), (test, X_test)):
        df["pred_rf"] = np.maximum(rf.predict(X), 1e-6)

    # 6. XGBoost baseline
    xgb_model, count_model_name = build_count_model(args.seed)
    xgb_model = fit_count_model(xgb_model, X_train, y_train, X_val, y_val)
    for df, X in ((train, X_train), (val, X_val), (test, X_test)):
        df["pred_xgb"] = np.maximum(xgb_model.predict(X), 1e-6)
    print(f"Count ML model: {count_model_name}")

    # 7. Out-of-fold physics predictions for honest hybrid training.
    # We cross-fit both physics priors so the stacked hybrid never sees an
    # in-sample Omori/RJ or ETAS rate while it is being trained.
    oof_omori = train["pred_omori"].values.astype(float)
    oof_etas = train["pred_etas"].values.astype(float)
    oof_folds_used = 0
    if args.no_oof or len(train) < 10:
        print("Hybrid: using in-sample physics predictions (OOF disabled).")
    else:
        n_groups = train["seq_id"].nunique()
        n_splits = max(2, min(args.oof_folds, n_groups))
        oof_folds_used = n_splits
        gkf = GroupKFold(n_splits=n_splits)
        oof_omori = np.full(len(train), np.nan, dtype=float)
        oof_etas = np.full(len(train), np.nan, dtype=float)
        for fold, (tr_idx, ho_idx) in enumerate(
            gkf.split(train, groups=train["seq_id"]), start=1
        ):
            sub = train.iloc[tr_idx]
            hold = train.iloc[ho_idx]

            rj_params = fit_rj_params(sub, b_val=b_hat, mc=mc, t1=args.early_days)
            oof_omori[ho_idx] = rj_expected_count(
                hold["main_mag"].values,
                args.early_days,
                hold["horizon_days"].values,
                a=rj_params["a"],
                b=b_hat,
                c=rj_params["c"],
                p=rj_params["p"],
                mc=mc,
            )

            etas_params_fold = fit_etas_sequences(
                seq_df,
                mc=mc,
                T=max(horizons),
                seq_ids=sub["seq_id"].unique(),
                n_starts=2,
            )
            oof_etas[ho_idx] = etas_predict_windows(
                seq_df, hold, etas_params_fold, mc=mc, t1=args.early_days
            )
            print(f"  OOF fold {fold}/{n_splits} done (Omori + ETAS)")

        for values, col in ((oof_omori, "pred_omori"), (oof_etas, "pred_etas")):
            bad = ~np.isfinite(values) | (values <= 0)
            if np.any(bad):
                values[bad] = train.loc[bad, col].values
        print("Hybrid: using out-of-fold physics predictions.")

    # 8. Multiplicative residual hybrid (ablation). The validation split
    # chooses which single physics prior to correct.
    val_ll_omori = sum_poisson_ll(val["y_count"], val["pred_omori"])
    val_ll_etas = sum_poisson_ll(val["y_count"], val["pred_etas"])
    physics_col = "pred_etas" if val_ll_etas > val_ll_omori else "pred_omori"
    print(
        f"Multiplicative hybrid prior selected on validation: {physics_col} "
        f"(Omori LL={val_ll_omori:.2f}, ETAS LL={val_ll_etas:.2f})"
    )

    oof_prior = oof_omori if physics_col == "pred_omori" else oof_etas
    train_log_resid = np.log((y_train + 0.5) / (oof_prior + 0.5))
    val_resid = np.log((y_val + 0.5) / (val[physics_col].values + 0.5))

    hybrid_mult_model, hybrid_mult_model_name = build_residual_model(args.seed)
    hybrid_mult_model = fit_residual_model(
        hybrid_mult_model, X_train, train_log_resid, X_val, val_resid
    )
    for df, X in ((train, X_train), (val, X_val), (test, X_test)):
        correction = np.clip(hybrid_mult_model.predict(X), -1.5, 1.5)
        df["pred_hybrid_mult"] = np.maximum(
            df[physics_col].values * np.exp(correction), 1e-6
        )

    # Calibrate the ablation rate on validation with a scalar Poisson MLE.
    val_sum = float(val["pred_hybrid_mult"].sum())
    hybrid_mult_scale = float(val["y_count"].sum() / max(val_sum, 1e-9))
    hybrid_mult_scale = float(np.clip(hybrid_mult_scale, 0.1, 10.0))
    for df in (train, val, test):
        df["pred_hybrid_mult"] = np.maximum(
            df["pred_hybrid_mult"] * hybrid_mult_scale, 1e-6
        )
    print(f"Multiplicative hybrid validation calibration scale: {hybrid_mult_scale:.3f}")

    # 9. Primary stacked hybrid: a Poisson-loss XGBoost that receives the
    # Omori/RJ and ETAS forecasts as features alongside the causal features.
    stack_features = feature_cols + [
        "pred_poisson",
        "pred_rj_generic",
        "pred_omori",
        "pred_etas",
    ]
    train_stack = train.copy()
    train_stack["pred_omori"] = oof_omori
    train_stack["pred_etas"] = oof_etas
    val_stack = val.copy()
    test_stack = test.copy()

    X_stack_train = prepare_matrix(train_stack, stack_features)
    X_stack_val = prepare_matrix(val_stack, stack_features)
    X_stack_test = prepare_matrix(test_stack, stack_features)

    stack_model, stack_model_name = build_count_model(args.seed)
    stack_model = fit_count_model(
        stack_model, X_stack_train, y_train, X_stack_val, y_val
    )
    for df, X in (
        (train, X_stack_train),
        (val, X_stack_val),
        (test, X_stack_test),
    ):
        df["pred_hybrid"] = np.maximum(stack_model.predict(X), 1e-6)
    print(f"Stacked hybrid model: {stack_model_name}")

    # ------------------------------------------------------------------
    # Persist count predictions
    # ------------------------------------------------------------------
    pred_cols = [
        "pred_poisson",
        "pred_rj_generic",
        "pred_omori",
        "pred_etas",
        "pred_rf",
        "pred_xgb",
        "pred_hybrid",
        "pred_hybrid_mult",
    ]
    keep_cols = [
        "seq_id",
        "split",
        "mainshock_time",
        "horizon_days",
        "main_mag",
        "main_depth",
        "main_lat",
        "main_lon",
        "mc",
        "b_global",
        "b_shrunk",
        "n_early_1d",
        "max_early_mag",
        "mean_early_mag",
        "n_early_m3",
        "n_early_m4",
        "early_spatial_std_km",
        "early_radius_km",
        "regional_rate_50km",
        "days_since_prev_m4",
        "y_count",
        "y_occur",
        "y_m4_count",
        "y_m5_count",
        "max_target_mag",
        "p_m4_global",
        "p_m4_local",
        "p_m5_global",
        "p_m5_local",
    ] + pred_cols
    predictions = pd.concat([train, val, test], ignore_index=True)
    predictions = predictions[[c for c in keep_cols if c in predictions.columns]]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out_path, index=False)
    print(f"Saved count predictions: {out_path} ({len(predictions)} rows)")

    # ------------------------------------------------------------------
    # Spatial forecasts for every sequence/horizon
    # ------------------------------------------------------------------
    print("Building spatial forecasts ...", flush=True)
    spatial = build_spatial_forecasts(
        seq_df,
        predictions,
        mc=mc,
        horizons=horizons,
        step=0.1,
        half_width=1.0,
        count_col="pred_hybrid",
    )
    spatial_path = Path(args.spatial_out)
    spatial_path.parent.mkdir(parents=True, exist_ok=True)
    spatial.to_csv(spatial_path, index=False)
    print(f"Saved spatial forecasts: {spatial_path} ({len(spatial):,} rows)")

    # ------------------------------------------------------------------
    # Magnitude forecasts
    # ------------------------------------------------------------------
    print("Building magnitude forecasts ...", flush=True)
    magnitude = build_magnitude_forecasts(
        seq_df,
        predictions,
        mc=mc,
        b_global=b_hat,
        horizons=horizons,
        count_col="pred_hybrid",
    )
    magnitude_path = Path(args.magnitude_out)
    magnitude_path.parent.mkdir(parents=True, exist_ok=True)
    magnitude.to_csv(magnitude_path, index=False)
    print(f"Saved magnitude forecasts: {magnitude_path} ({len(magnitude):,} rows)")

    # ------------------------------------------------------------------
    # Model parameters and metadata
    # ------------------------------------------------------------------
    params = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "mc": float(mc),
        "b_global": float(b_hat),
        "b_global_ci": [float(gr["ci_low"]), float(gr["ci_high"])],
        "b_global_n": int(gr["n"]),
        "horizons_days": [float(h) for h in horizons],
        "early_window_days": float(args.early_days),
        "rj_generic": {
            "a": -1.67,
            "b": 0.91,
            "c": 0.05,
            "p": 1.08,
        },
        "rj_fitted": rj_fit,
        "etas": etas_params,
        "hybrid": {
            "model_col": "pred_hybrid",
            "architecture": "stacked Poisson ML with physics forecasts as features",
            "model": stack_model_name,
            "features": stack_features,
            "physics_features": [
                "pred_poisson",
                "pred_rj_generic",
                "pred_omori",
                "pred_etas",
            ],
            "calibration_scale": 1.0,
            "oof_folds": int(oof_folds_used),
        },
        "hybrid_multiplicative": {
            "model_col": "pred_hybrid_mult",
            "architecture": "physics prior * exp(ML residual)",
            "physics_col": physics_col,
            "model": hybrid_mult_model_name,
            "calibration_scale": float(hybrid_mult_scale),
            "oof_folds": int(oof_folds_used),
        },
        "count_ml_model": count_model_name,
        "stack_hybrid_model": stack_model_name,
        "feature_cols": feature_cols,
        "stack_features": stack_features,
        "feature_importance": {
            "count": feature_importance(xgb_model, feature_cols),
            "hybrid": feature_importance(stack_model, stack_features),
            "hybrid_multiplicative": feature_importance(
                hybrid_mult_model, feature_cols
            ),
        },
        "poisson_baseline_means": {str(k): float(v) for k, v in poisson_means.items()},
        "n_windows": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
        "n_sequences": {
            "train": int(train["seq_id"].nunique()),
            "val": int(val["seq_id"].nunique()),
            "test": int(test["seq_id"].nunique()),
        },
        "xgboost_available": bool(HAS_XGB),
    }
    params_path = Path(args.params_out)
    params_path.parent.mkdir(parents=True, exist_ok=True)
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, default=float)
    print(f"Saved model parameters: {params_path}")


if __name__ == "__main__":
    main()
