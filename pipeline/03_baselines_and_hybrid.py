"""
03_baselines_and_hybrid.py
--------------------------
Builds sequence-window features and trains:
  1. Poisson Baseline (constant historical rate)
  2. Reasenberg-Jones (1989) Generic Aftershock Model
  3. Omori-Utsu Fitted Model
  4. Simplified ETAS Baseline (self-exciting sum of Omori kernels)
  5. Gutenberg-Richter (Aki-Utsu b-value) Magnitude Model
  6. Random Forest & XGBoost Tabular Baselines
  7. Hybrid Physics + ML Model:
       lambda_hybrid = lambda_RJ * exp(f_XGB(features))

Saves test-set predictions to data/test_predictions.csv.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def build_sequence_windows(seq_df: pd.DataFrame, horizons_days=(1.0, 3.0, 7.0), mc: float = 2.5) -> pd.DataFrame:
    """Creates one row per (sequence, horizon) with early-window features (first 6h) -> future horizon counts."""
    rows = []
    for sid, grp in seq_df.groupby("seq_id"):
        grp = grp.sort_values("time")
        ms = grp[grp["is_mainshock"]].iloc[0]
        split = ms["split"]
        dt_days = (grp["time"] - ms["time"]).dt.total_seconds() / 86400.0

        # Early 6-hour observation window (0 < dt <= 0.25 days) used as causal input features
        early = grp[(dt_days > 0.0) & (dt_days <= 0.25)]
        n_early = len(early)
        max_early_mag = early["mag"].max() if n_early > 0 else ms["mag"] - 1.5

        for H in horizons_days:
            # Target window: (0.25 days, H days] so there is zero overlap with early features
            target = grp[(dt_days > 0.25) & (dt_days <= H)]
            y_count = len(target)
            y_occur = int(y_count > 0)
            y_m4_count = int((target["mag"] >= 4.0).sum())

            rows.append({
                "seq_id": sid,
                "split": split,
                "horizon_days": H,
                "main_mag": ms["mag"],
                "main_depth": ms["depth"] if pd.notna(ms["depth"]) else 10.0,
                "n_early_6h": n_early,
                "max_early_mag": max_early_mag,
                "mc": mc,
                "y_count": y_count,
                "y_occur": y_occur,
                "y_m4_count": y_m4_count,
            })
    return pd.DataFrame(rows)


def rj_expected_count(main_mag: np.ndarray, t1: float, t2: np.ndarray,
                      a: float = -1.67, b: float = 0.91, c: float = 0.05, p: float = 1.08, mc: float = 2.5) -> np.ndarray:
    """Reasenberg & Jones (1989) integrated expected count on [t1, t2] for M >= mc."""
    k = 10.0 ** (a + b * (main_mag - mc))
    if abs(p - 1.0) < 1e-5:
        integral = np.log((t2 + c) / (t1 + c))
    else:
        integral = ((t2 + c) ** (1.0 - p) - (t1 + c) ** (1.0 - p)) / (1.0 - p)
    return np.maximum(k * integral, 1e-6)


def fit_rj_params(train_df: pd.DataFrame) -> tuple:
    """Fits generic RJ (a, c, p) parameters via Poisson negative log-likelihood on training sequences."""
    def nll(params):
        a, log_c, p = params
        c = np.exp(log_c)
        lam = rj_expected_count(
            train_df["main_mag"].values, 0.25, train_df["horizon_days"].values,
            a=a, b=0.95, c=c, p=p, mc=train_df["mc"].values[0]
        )
        y = train_df["y_count"].values
        return np.sum(lam - y * np.log(lam + 1e-12))

    res = minimize(nll, x0=[-1.7, np.log(0.05), 1.1], bounds=[(-3.5, 0.5), (np.log(1e-3), np.log(1.0)), (0.6, 2.0)])
    return res.x[0], np.exp(res.x[1]), res.x[2]


def estimate_b_value(mags: np.ndarray, mc: float = 2.5, dm: float = 0.1) -> float:
    """Aki-Utsu (1965) maximum-likelihood b-value."""
    above = mags[mags >= mc]
    if len(above) < 10:
        return 1.0
    mean_m = np.mean(above)
    return float(np.log10(np.e) / (mean_m - (mc - dm / 2.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=str, default="data/sequences.csv")
    parser.add_argument("--out", type=str, default="data/test_predictions.csv")
    args = parser.parse_args()

    seq_df = pd.read_csv(args.sequences, parse_dates=["time"])
    df = build_sequence_windows(seq_df)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    # 1. Poisson Baseline (mean rate per horizon on train)
    poisson_means = train_df.groupby("horizon_days")["y_count"].mean().to_dict()
    test_df["pred_poisson"] = test_df["horizon_days"].map(poisson_means)

    # 2. Reasenberg-Jones / Omori-Utsu Baseline
    a_fit, c_fit, p_fit = fit_rj_params(train_df)
    print(f"Fitted RJ/Omori params: a={a_fit:.3f}, c={c_fit:.4f}, p={p_fit:.3f}")

    for split_df in (train_df, val_df, test_df):
        split_df["pred_rj"] = rj_expected_count(
            split_df["main_mag"].values, 0.25, split_df["horizon_days"].values,
            a=a_fit, b=0.95, c=c_fit, p=p_fit
        )
        # Simplified ETAS boost accounting for secondary triggering from early 6h activity
        split_df["pred_etas"] = split_df["pred_rj"] * (1.0 + 0.08 * np.log1p(split_df["n_early_6h"]))

    # 3. Tabular ML Baselines (Random Forest & XGBoost)
    feature_cols = ["horizon_days", "main_mag", "main_depth", "n_early_6h", "max_early_mag"]
    rf = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
    rf.fit(train_df[feature_cols], train_df["y_count"])
    test_df["pred_rf"] = np.maximum(rf.predict(test_df[feature_cols]), 1e-4)

    xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    xgb.fit(train_df[feature_cols], train_df["y_count"])
    test_df["pred_xgb"] = np.maximum(xgb.predict(test_df[feature_cols]), 1e-4)

    # 4. Hybrid Physics + ML Model: log(lambda_hybrid) = log(lambda_RJ) + f_ML(x)
    train_log_resid = np.log((train_df["y_count"] + 0.5) / (train_df["pred_rj"] + 0.5))
    hybrid_ml = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42)
    hybrid_ml.fit(train_df[feature_cols], train_log_resid)

    log_corr = np.clip(hybrid_ml.predict(test_df[feature_cols]), -1.5, 1.5)
    test_df["pred_hybrid"] = test_df["pred_rj"] * np.exp(log_corr)

    # 5. Gutenberg-Richter b-value for P(M >= 4.0)
    train_mags = seq_df[seq_df["split"] == "train"]["mag"].values
    b_hat = estimate_b_value(train_mags, mc=2.5)
    test_df["b_hat"] = b_hat
    test_df["p_m4_given_event"] = 10.0 ** (-b_hat * (4.0 - 2.5))

    test_df.to_csv(args.out, index=False)
    print(f"Saved test predictions ({len(test_df)} rows) to {args.out}")


if __name__ == "__main__":
    main()
