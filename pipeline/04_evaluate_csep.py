"""
04_evaluate_csep.py
-------------------
Out-of-sample evaluation of every count, spatial, and magnitude forecast on
the held-out test sequences.

Outputs
-------
data/evaluation_summary.csv     Count + occurrence skill per model/horizon
data/evaluation_csep.csv        CSEP N, L, CL tests per model/horizon
data/evaluation_igpe.csv        Cluster-bootstrap IGPE vs Poisson and ETAS
data/evaluation_spatial.csv     Spatial LL, PR-AUC, top-k hit rate, Molchan
data/evaluation_magnitude.csv   GR magnitude log-likelihood, Brier, M-test
data/evaluation_occurrence_calibration.csv
data/test_predictions.csv       Test windows with every model prediction

Usage:
    python 04_evaluate_csep.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from eval_utils import (
    calibration_table,
    csep_cl_test,
    csep_l_test,
    csep_m_test,
    csep_n_test,
    csep_pass_flags,
    csep_s_test,
    cluster_bootstrap_igpe,
    estimate_nb_dispersion,
    evaluate_counts,
    evaluate_magnitude,
    evaluate_occurrence,
    evaluate_spatial,
)

MODEL_LABELS = {
    "pred_poisson": "Poisson baseline",
    "pred_rj_generic": "RJ generic (1989)",
    "pred_omori": "Omori/RJ MLE",
    "pred_etas": "ETAS (MLE)",
    "pred_rf": "Random Forest",
    "pred_xgb": "XGBoost / RF fallback",
    "pred_hybrid": "Hybrid physics + ML",
    "pred_hybrid_mult": "Multiplicative hybrid (ablation)",
}

SPATIAL_LABELS = {
    "kde": "KDE early aftershocks",
    "powerlaw": "Power-law kernel",
    "uniform": "Uniform grid",
}

MAG_LABELS = {
    "gr_global": "GR global b",
    "gr_local": "GR shrinkage-local b",
}


def safe_logpmf(y, lam):
    y = np.asarray(y, dtype=float)
    lam = np.maximum(np.asarray(lam, dtype=float), 1e-12)
    return poisson.logpmf(y, lam)


def per_horizon(df: pd.DataFrame, horizon: float) -> pd.DataFrame:
    return df[np.isclose(df["horizon_days"].astype(float), float(horizon))].copy()


def evaluate_counts_tables(pred, val, test, horizons, models, n_boot, n_sim):
    summary_rows = []
    csep_rows = []
    igpe_rows = []
    calib_frames = []

    for horizon in horizons:
        val_h = per_horizon(val, horizon)
        test_h = per_horizon(test, horizon)
        if test_h.empty:
            continue

        y = test_h["y_count"].values.astype(float)
        y_occur = test_h["y_occur"].values.astype(int)
        seq_ids = test_h["seq_id"].values

        for model_col in models:
            label = MODEL_LABELS.get(model_col, model_col)
            if model_col not in test_h.columns:
                continue
            lam = test_h[model_col].values.astype(float)
            lam = np.maximum(np.nan_to_num(lam, nan=1e-6), 1e-6)

            # Dispersion is learned on validation, never on test.
            if model_col in val_h.columns and len(val_h):
                alpha = estimate_nb_dispersion(
                    val_h["y_count"].values, val_h[model_col].values
                )
            else:
                alpha = 1.0

            count_metrics, _ = evaluate_counts(y, lam, nb_alpha=alpha)
            occur_metrics = evaluate_occurrence(y_occur, lam)
            row = {
                "model": label,
                "model_col": model_col,
                "horizon_days": float(horizon),
                "n_sequences": int(test_h["seq_id"].nunique()),
                "n_windows": int(len(test_h)),
                "observed_events": int(y.sum()),
                "predicted_events": float(lam.sum()),
                "NB_dispersion_val": float(alpha),
                **count_metrics,
                **occur_metrics,
            }

            if "pred_poisson" in test_h.columns:
                base_pois = np.maximum(
                    np.nan_to_num(test_h["pred_poisson"].values, nan=1e-6), 1e-6
                )
                ig = cluster_bootstrap_igpe(
                    safe_logpmf(y, lam),
                    safe_logpmf(y, base_pois),
                    y,
                    seq_ids,
                    n_boot=n_boot,
                    seed=42,
                )
                row["IG_vs_Poisson"] = ig["IG"]
                row["IGPE_vs_Poisson"] = ig["IGPE"]
                row["IGPE_vs_Poisson_CI_low"] = ig["CI_95_low"]
                row["IGPE_vs_Poisson_CI_high"] = ig["CI_95_high"]
                row["IGPE_vs_Poisson_p"] = ig["p_value"]
                igpe_rows.append(
                    {
                        "model": label,
                        "horizon_days": float(horizon),
                        "baseline": "Poisson baseline",
                        **ig,
                    }
                )
            if "pred_etas" in test_h.columns:
                base_etas = np.maximum(
                    np.nan_to_num(test_h["pred_etas"].values, nan=1e-6), 1e-6
                )
                ig = cluster_bootstrap_igpe(
                    safe_logpmf(y, lam),
                    safe_logpmf(y, base_etas),
                    y,
                    seq_ids,
                    n_boot=n_boot,
                    seed=43,
                )
                row["IG_vs_ETAS"] = ig["IG"]
                row["IGPE_vs_ETAS"] = ig["IGPE"]
                row["IGPE_vs_ETAS_CI_low"] = ig["CI_95_low"]
                row["IGPE_vs_ETAS_CI_high"] = ig["CI_95_high"]
                row["IGPE_vs_ETAS_p"] = ig["p_value"]
                igpe_rows.append(
                    {
                        "model": label,
                        "horizon_days": float(horizon),
                        "baseline": "ETAS (MLE)",
                        **ig,
                    }
                )

            summary_rows.append(row)

            csep = {
                "model": label,
                "horizon_days": float(horizon),
                **csep_n_test(y, lam),
                **csep_l_test(y, lam, n_sim=n_sim, seed=int(horizon * 10) + 1),
                **csep_cl_test(y, lam, n_sim=n_sim, seed=int(horizon * 10) + 2),
            }
            csep.update(csep_pass_flags(csep))
            csep_rows.append(csep)

            if model_col in (
                "pred_etas",
                "pred_hybrid",
                "pred_hybrid_mult",
                "pred_xgb",
                "pred_rf",
            ):
                probs = np.clip(1.0 - np.exp(-lam), 1e-6, 1.0 - 1e-6)
                table = calibration_table(y_occur, probs, n_bins=8)
                table["model"] = label
                table["horizon_days"] = float(horizon)
                calib_frames.append(table)

    summary = pd.DataFrame(summary_rows)
    csep = pd.DataFrame(csep_rows)
    igpe = pd.DataFrame(igpe_rows)
    calib = (
        pd.concat(calib_frames, ignore_index=True)
        if calib_frames
        else pd.DataFrame(columns=["mean_pred", "observed", "n", "model", "horizon_days"])
    )
    return summary, csep, igpe, calib


def evaluate_spatial_table(spatial, horizons, test_ids, n_sim, seed=42):
    """Per-sequence spatial skill and a pooled CSEP S-test on a common grid."""
    if spatial.empty:
        return pd.DataFrame(), pd.DataFrame()

    spatial = spatial[spatial["seq_id"].isin(test_ids)].copy()
    if spatial.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    pooled_rows = []

    for horizon in horizons:
        h = spatial[np.isclose(spatial["horizon_days"].astype(float), horizon)]
        if h.empty:
            continue

        for spatial_model in sorted(h["spatial_model"].unique()):
            sub = h[h["spatial_model"] == spatial_model]
            per_seq_metrics = []
            for _, grp in sub.groupby("seq_id"):
                obs = grp["obs_count"].values.astype(float)
                pred = grp["pred_rate"].values.astype(float)
                if len(obs) == 0:
                    continue
                per_seq_metrics.append(evaluate_spatial(obs, pred))
            if not per_seq_metrics:
                continue
            mdf = pd.DataFrame(per_seq_metrics)
            rows.append(
                {
                    "spatial_model": SPATIAL_LABELS.get(spatial_model, spatial_model),
                    "spatial_model_col": spatial_model,
                    "horizon_days": float(horizon),
                    "n_sequences": int(len(mdf)),
                    "mean_Spatial_LL": float(mdf["Spatial_LL"].mean()),
                    "mean_Spatial_PR_AUC": float(mdf["Spatial_PR_AUC"].mean()),
                    "mean_HitRate_top5": float(mdf["HitRate_top5"].mean()),
                    "mean_HitRate_top10": float(mdf["HitRate_top10"].mean()),
                    "mean_Molchan_Area": float(mdf["Molchan_Area"].mean()),
                }
            )

            # Pool cells onto a common 0.1-degree grid for a CSEP S-test.
            pooled = (
                sub.assign(
                    lat_key=sub["lat_center"].round(2),
                    lon_key=sub["lon_center"].round(2),
                )
                .groupby(["lat_key", "lon_key"], as_index=False)
                .agg(obs_count=("obs_count", "sum"), pred_rate=("pred_rate", "sum"))
            )
            obs = pooled["obs_count"].values.astype(float)
            rates = pooled["pred_rate"].values.astype(float)
            if obs.sum() > 0 and rates.sum() > 0:
                st = csep_s_test(obs, rates, n_sim=n_sim, seed=seed)
                spatial_metrics = evaluate_spatial(obs, rates)
                pooled_rows.append(
                    {
                        "spatial_model": SPATIAL_LABELS.get(spatial_model, spatial_model),
                        "horizon_days": float(horizon),
                        "n_cells": int(len(pooled)),
                        "observed_events": int(obs.sum()),
                        "predicted_events": float(rates.sum()),
                        **st,
                        **spatial_metrics,
                        "S_pass": bool(st["S_zeta"] > 0.05)
                        if np.isfinite(st["S_zeta"])
                        else False,
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(pooled_rows)


def evaluate_magnitude_table(magnitude, predictions, horizons, n_sim, seed=42):
    """Aggregate magnitude-bin skill, forecast calibration, and CSEP M-test."""
    if magnitude.empty:
        return pd.DataFrame()

    test_ids = set(predictions.loc[predictions["split"] == "test", "seq_id"].unique())
    mag = magnitude[magnitude["seq_id"].isin(test_ids)].copy()
    pred_test = predictions[predictions["split"] == "test"].copy()

    rows = []
    for horizon in horizons:
        h = mag[np.isclose(mag["horizon_days"].astype(float), horizon)]
        pred_h = pred_test[np.isclose(pred_test["horizon_days"].astype(float), horizon)]
        if h.empty or pred_h.empty:
            continue

        meta = (
            pred_h.groupby("seq_id")
            .agg(
                y_m4_count=("y_m4_count", "first"),
                y_count=("y_count", "first"),
                pred_count=("pred_hybrid", "first"),
            )
            .reset_index()
        )

        for model in sorted(h["model"].unique()):
            sub = h[h["model"] == model].copy()
            obs_by_bin = (
                sub.groupby("m_bin", as_index=False)["obs_count"].sum().sort_values("m_bin")
            )
            # For global b every sequence shares probabilities; for the
            # local model, sum sequence-level expected counts per bin.
            exp_by_bin = (
                sub.groupby("m_bin", as_index=False)["pred_count"]
                .sum()
                .sort_values("m_bin")
            )
            obs_counts = obs_by_bin["obs_count"].values.astype(float)
            pred_counts = exp_by_bin["pred_count"].values.astype(float)
            probs = pred_counts / max(pred_counts.sum(), 1e-12)

            m_test = csep_m_test(obs_counts, probs, n_sim=n_sim, seed=seed)
            bin_ll = float(np.sum(obs_counts * np.log(np.maximum(probs, 1e-12))))

            per_seq = []
            for sid, grp in sub.groupby("seq_id"):
                seq_obs = (
                    grp.groupby("m_bin", as_index=False)["obs_count"]
                    .sum()
                    .sort_values("m_bin")
                )
                seq_pred = (
                    grp.groupby("m_bin", as_index=False)["pred_count"]
                    .sum()
                    .sort_values("m_bin")
                )
                seq_probs = seq_pred["pred_count"].values.astype(float)
                seq_probs = seq_probs / max(seq_probs.sum(), 1e-12)
                obs_mags = np.repeat(
                    seq_obs["m_bin"].values.astype(float),
                    seq_obs["obs_count"].values.astype(int),
                )
                p_m4 = float(grp["p_m4"].iloc[0]) if "p_m4" in grp.columns else np.nan
                p_m5 = float(grp["p_m5"].iloc[0]) if "p_m5" in grp.columns else np.nan
                pred_count = float(grp["pred_count"].sum())
                m4_meta = meta[meta["seq_id"] == sid]
                y_m4 = int(m4_meta["y_m4_count"].iloc[0]) if len(m4_meta) else 0
                ev = evaluate_magnitude(
                    seq_obs["obs_count"].values,
                    seq_probs,
                    obs_mags,
                    p_m4,
                    pred_count,
                    y_m4,
                )
                ev["p_m5"] = p_m5
                ev["observed_m4"] = int((obs_mags >= 4.0).sum())
                ev["observed_m5"] = int((obs_mags >= 5.0).sum())
                per_seq.append(ev)

            pdf = pd.DataFrame(per_seq)
            b_value = float(sub["b_value"].iloc[0])
            seq_counts = sub.groupby("seq_id").agg(
                pred_count=("pred_count", "sum"),
                p_m4=("p_m4", "first"),
                p_m5=("p_m5", "first"),
            )
            expected_m4 = float((seq_counts["pred_count"] * seq_counts["p_m4"]).sum())
            expected_m5 = float((seq_counts["pred_count"] * seq_counts["p_m5"]).sum())
            rows.append(
                {
                    "magnitude_model": MAG_LABELS.get(model, model),
                    "magnitude_model_col": model,
                    "horizon_days": float(horizon),
                    "b_value": b_value,
                    "n_sequences": int(sub["seq_id"].nunique()),
                    "observed_events": int(obs_counts.sum()),
                    "predicted_events": float(pred_counts.sum()),
                    "Magnitude_Bin_LL": bin_ll,
                    "mean_Brier_P_M4_Event": float(pdf["Brier_P_M4_Event"].mean()),
                    "mean_Brier_P_M4_Sequence": float(pdf["Brier_P_M4_Sequence"].mean()),
                    "observed_M4_events": int(pdf["observed_m4"].sum()),
                    "expected_M4_events": expected_m4,
                    "observed_M5_events": int(pdf["observed_m5"].sum()),
                    "expected_M5_events": expected_m5,
                    "mean_P_M4": float(sub["p_m4"].mean()),
                    "mean_P_M5": float(sub["p_m5"].mean()),
                    **m_test,
                    "M_pass": bool(m_test["M_kappa"] > 0.05)
                    if np.isfinite(m_test["M_kappa"])
                    else False,
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, default="data/model_predictions.csv")
    parser.add_argument("--spatial", type=str, default="data/spatial_predictions.csv")
    parser.add_argument("--magnitude", type=str, default="data/magnitude_predictions.csv")
    parser.add_argument("--params", type=str, default="data/model_params.json")
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--horizons", type=str, default="2,3,7")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-sim", type=int, default=2000)
    args = parser.parse_args()

    horizons = [float(h) for h in args.horizons.split(",") if h.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(args.predictions)
    val = pred[pred["split"] == "val"].copy()
    test = pred[pred["split"] == "test"].copy()
    if test.empty:
        raise RuntimeError("Test split is empty; check the chronological split.")

    print(
        f"Evaluation set: {len(test)} windows from "
        f"{test['seq_id'].nunique()} test sequences"
    )

    model_cols = [c for c in MODEL_LABELS if c in test.columns]
    summary, csep, igpe, calib = evaluate_counts_tables(
        pred, val, test, horizons, model_cols, args.n_boot, args.n_sim
    )
    summary.to_csv(out_dir / "evaluation_summary.csv", index=False)
    csep.to_csv(out_dir / "evaluation_csep.csv", index=False)
    igpe.to_csv(out_dir / "evaluation_igpe.csv", index=False)
    calib.to_csv(out_dir / "evaluation_occurrence_calibration.csv", index=False)
    test.to_csv(out_dir / "test_predictions.csv", index=False)
    print(f"Saved count evaluation: {out_dir / 'evaluation_summary.csv'}")
    print(f"Saved CSEP N/L/CL tests: {out_dir / 'evaluation_csep.csv'}")

    spatial = pd.read_csv(args.spatial) if Path(args.spatial).exists() else pd.DataFrame()
    spatial_summary, spatial_pooled = evaluate_spatial_table(
        spatial,
        horizons,
        test_ids=set(test["seq_id"].unique()),
        n_sim=args.n_sim,
    )
    if not spatial_summary.empty:
        spatial_summary.to_csv(out_dir / "evaluation_spatial.csv", index=False)
        spatial_pooled.to_csv(out_dir / "evaluation_spatial_pooled.csv", index=False)
        print(f"Saved spatial evaluation: {out_dir / 'evaluation_spatial.csv'}")
    else:
        print("No spatial predictions found; skipping spatial evaluation.")

    magnitude = (
        pd.read_csv(args.magnitude) if Path(args.magnitude).exists() else pd.DataFrame()
    )
    mag_summary = evaluate_magnitude_table(
        magnitude, pred, horizons, n_sim=args.n_sim
    )
    if not mag_summary.empty:
        mag_summary.to_csv(out_dir / "evaluation_magnitude.csv", index=False)
        print(f"Saved magnitude evaluation: {out_dir / 'evaluation_magnitude.csv'}")
    else:
        print("No magnitude predictions found; skipping magnitude evaluation.")

    # Console summary of the main forecasting target.
    focus = summary[
        (summary["model_col"] == "pred_hybrid")
        & np.isclose(summary["horizon_days"], max(horizons))
    ]
    if not focus.empty:
        r = focus.iloc[0]
        print(
            f"\nHybrid @ {r['horizon_days']:.0f} d: "
            f"MAE={r['MAE']:.2f}, RMSE={r['RMSE']:.2f}, "
            f"Poisson LL={r['Poisson_LL']:.2f}, "
            f"IGPE vs ETAS={r.get('IGPE_vs_ETAS', float('nan')):+.4f}"
        )

    if not csep.empty:
        n_pass = int(csep["N_pass"].sum())
        l_pass = int(csep["L_pass"].sum())
        cl_pass = int(csep["CL_pass"].sum())
        print(
            f"CSEP pass counts across {len(csep)} model-horizon pairs: "
            f"N={n_pass}, L={l_pass}, CL={cl_pass}"
        )


if __name__ == "__main__":
    main()
