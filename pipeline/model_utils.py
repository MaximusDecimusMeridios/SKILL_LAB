"""
model_utils.py
--------------
Feature engineering, classical model fitting, and spatial/magnitude forecast
helpers for the aftershock pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from seismo_utils import (
    assign_cells,
    estimate_b_value,
    estimate_b_value_ci,
    etas_expected_count,
    etas_fit,
    gk_distance_km,
    gk_time_days,
    haversine_km,
    kde_grid,
    local_grid,
    powerlaw_grid,
    rj_expected_count,
    uniform_grid,
)


# ---------------------------------------------------------------------------
# Sequence-window features and targets
# ---------------------------------------------------------------------------

def build_sequence_windows(
    seq_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    mc: float,
    horizons=(2.0, 3.0, 7.0),
    early_days: float = 1.0,
    b_global: float = 1.0,
    shrink_k: float = 50.0,
) -> pd.DataFrame:
    """Create one row per (sequence, horizon) with causal features and targets.

    The early window is (0, early_days]; the target window is
    (early_days, horizon_days]. The mainshock itself is not part of either.
    """
    seq_df = seq_df.copy()
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")

    catalog_df = catalog_df.copy()
    catalog_df["time"] = pd.to_datetime(catalog_df["time"], utc=True, errors="coerce")
    catalog_df = catalog_df.dropna(subset=["time", "latitude", "longitude", "mag"])
    catalog_df = catalog_df[catalog_df["mag"] >= mc].sort_values("time")

    cat_times = catalog_df["time"].values.astype("datetime64[ns]")
    cat_lats = catalog_df["latitude"].values.astype(float)
    cat_lons = catalog_df["longitude"].values.astype(float)
    cat_mags = catalog_df["mag"].values.astype(float)

    rows = []
    for sid, grp in seq_df.groupby("seq_id", sort=False):
        grp = grp.sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            continue
        ms = ms_rows.iloc[0]

        ms_time = pd.Timestamp(ms["time"])
        ms_lat = float(ms["latitude"])
        ms_lon = float(ms["longitude"])
        ms_depth = float(ms["depth"]) if pd.notna(ms["depth"]) else 10.0
        ms_mag = float(ms["mag"])
        split = ms.get("split", "train")

        dt_days = (grp["time"] - ms_time).dt.total_seconds() / 86400.0
        early = grp[(dt_days > 0.0) & (dt_days <= early_days)]
        n_early = int(len(early))
        early_mags = early["mag"].values.astype(float)

        if n_early > 0:
            max_early_mag = float(np.max(early_mags))
            mean_early_mag = float(np.mean(early_mags))
        else:
            max_early_mag = float(mc)
            mean_early_mag = float(mc)

        b_early = estimate_b_value(early_mags, mc=mc) if n_early >= 10 else float("nan")
        if np.isfinite(b_early):
            b_shrunk = (n_early * b_early + shrink_k * b_global) / (n_early + shrink_k)
        else:
            b_shrunk = float(b_global)

        if n_early >= 2:
            dist_early = haversine_km(
                ms_lat, ms_lon, early["latitude"].values, early["longitude"].values
            )
            early_spatial_std_km = float(np.std(dist_early))
            early_radius_km = float(np.max(dist_early))
        elif n_early == 1:
            early_spatial_std_km = 0.0
            early_radius_km = float(
                haversine_km(
                    ms_lat, ms_lon, early["latitude"].values[0], early["longitude"].values[0]
                )
            )
        else:
            early_spatial_std_km = 0.0
            early_radius_km = 0.0

        # Causal regional rate and time since the previous M>=4 event.
        t64 = np.datetime64(ms_time.tz_convert("UTC").tz_localize(None))
        window_start = t64 - np.timedelta64(365, "D")
        prior_mask = (cat_times < t64) & (cat_times >= window_start)
        if np.any(prior_mask):
            dist_prior = haversine_km(
                ms_lat, ms_lon, cat_lats[prior_mask], cat_lons[prior_mask]
            )
            regional_rate_50km = float(np.sum(dist_prior <= 50.0) / 365.0)
        else:
            regional_rate_50km = 0.0

        m4_mask = prior_mask & (cat_mags >= 4.0)
        if np.any(m4_mask):
            dist_m4 = haversine_km(ms_lat, ms_lon, cat_lats[m4_mask], cat_lons[m4_mask])
            prior_m4_times = cat_times[m4_mask][dist_m4 <= 50.0]
            if prior_m4_times.size > 0:
                days_since_prev_m4 = float(
                    (t64 - np.max(prior_m4_times)) / np.timedelta64(1, "D")
                )
            else:
                days_since_prev_m4 = 3650.0
        else:
            days_since_prev_m4 = 3650.0

        for horizon in horizons:
            horizon = float(horizon)
            target = grp[(dt_days > early_days) & (dt_days <= horizon)]
            y_count = int(len(target))
            y_occur = int(y_count > 0)
            target_mags = target["mag"].values.astype(float)

            rows.append(
                {
                    "seq_id": sid,
                    "split": split,
                    "mainshock_time": ms_time,
                    "horizon_days": horizon,
                    "main_mag": ms_mag,
                    "main_depth": ms_depth,
                    "main_lat": ms_lat,
                    "main_lon": ms_lon,
                    "mc": float(mc),
                    "b_global": float(b_global),
                    "b_shrunk": float(b_shrunk),
                    "b_local_early": float(b_early) if np.isfinite(b_early) else float(b_global),
                    "n_early_1d": n_early,
                    "max_early_mag": max_early_mag,
                    "mean_early_mag": mean_early_mag,
                    "n_early_m3": int(np.sum(early_mags >= 3.0)),
                    "n_early_m4": int(np.sum(early_mags >= 4.0)),
                    "early_spatial_std_km": early_spatial_std_km,
                    "early_radius_km": early_radius_km,
                    "regional_rate_50km": regional_rate_50km,
                    "days_since_prev_m4": days_since_prev_m4,
                    "y_count": y_count,
                    "y_occur": y_occur,
                    "y_m4_count": int(np.sum(target_mags >= 4.0)),
                    "y_m5_count": int(np.sum(target_mags >= 5.0)),
                    "max_target_mag": float(np.max(target_mags)) if target_mags.size else np.nan,
                    "p_m4_global": float(10.0 ** (-b_global * (4.0 - mc))),
                    "p_m4_local": float(10.0 ** (-b_shrunk * (4.0 - mc))),
                    "p_m5_global": float(10.0 ** (-b_global * (5.0 - mc))),
                    "p_m5_local": float(10.0 ** (-b_shrunk * (5.0 - mc))),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Classical count models
# ---------------------------------------------------------------------------

def fit_rj_params(train_df: pd.DataFrame, b_val: float, mc: float, t1: float = 1.0):
    """Fit Omori/RJ (a, c, p) by Poisson NLL on training sequence windows."""
    train_df = train_df.copy()
    y = train_df["y_count"].values.astype(float)
    main_mag = train_df["main_mag"].values.astype(float)
    horizons = train_df["horizon_days"].values.astype(float)

    def nll(params):
        a, log_c, p = params
        c = float(np.exp(log_c))
        lam = rj_expected_count(
            main_mag, t1, horizons, a=a, b=b_val, c=c, p=p, mc=mc
        )
        return float(np.sum(lam - y * np.log(lam + 1e-12)))

    res = minimize(
        nll,
        x0=[-1.7, np.log(0.05), 1.1],
        method="L-BFGS-B",
        bounds=[(-4.0, 1.0), (np.log(1e-3), np.log(2.0)), (0.5, 2.0)],
        options={"maxiter": 1000},
    )

    if not res.success or not np.isfinite(res.fun):
        return {
            "success": False,
            "a": -1.67,
            "b": float(b_val),
            "c": 0.05,
            "p": 1.08,
            "nll": float("nan"),
        }

    return {
        "success": bool(res.success),
        "a": float(res.x[0]),
        "b": float(b_val),
        "c": float(np.exp(res.x[1])),
        "p": float(res.x[2]),
        "nll": float(res.fun),
    }


# ---------------------------------------------------------------------------
# Temporal ETAS
# ---------------------------------------------------------------------------

def fit_etas_sequences(
    seq_df: pd.DataFrame,
    mc: float,
    T: float = 7.0,
    seq_ids=None,
    n_starts: int = 3,
):
    """Fit pooled temporal ETAS parameters on a set of sequences."""
    seq_df = seq_df.copy()
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")

    if seq_ids is not None:
        seq_df = seq_df[seq_df["seq_id"].isin(seq_ids)]

    sequences = []
    for sid, grp in seq_df.groupby("seq_id", sort=False):
        grp = grp.sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            continue
        ms_time = pd.Timestamp(ms_rows.iloc[0]["time"])
        dt = (grp["time"] - ms_time).dt.total_seconds() / 86400.0
        mask = (dt >= 0.0) & (dt <= T) & (grp["mag"] >= mc)
        if mask.sum() >= 2:
            sequences.append((dt[mask].values.astype(float), grp.loc[mask, "mag"].values.astype(float)))

    return etas_fit(sequences, mc=mc, T=T, n_starts=n_starts)


def etas_predict_windows(
    seq_df: pd.DataFrame,
    df: pd.DataFrame,
    params: dict,
    mc: float,
    t1: float = 1.0,
):
    """ETAS expected counts for rows of df using observed early triggers."""
    seq_df = seq_df.copy()
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")

    out = np.full(len(df), np.nan, dtype=float)
    for pos, (_, row) in enumerate(df.iterrows()):
        sid = row["seq_id"]
        horizon = float(row["horizon_days"])
        grp = seq_df[seq_df["seq_id"] == sid].sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            out[pos] = max(params["mu"] * (horizon - t1), 1e-9)
            continue
        ms_time = pd.Timestamp(ms_rows.iloc[0]["time"])
        dt = (grp["time"] - ms_time).dt.total_seconds() / 86400.0
        triggers = grp[(dt >= 0.0) & (dt <= t1) & (grp["mag"] >= mc)]

        out[pos] = etas_expected_count(
            t1,
            horizon,
            dt[triggers.index].values.astype(float),
            triggers["mag"].values.astype(float),
            params["mu"],
            params["K"],
            params["alpha"],
            params["c"],
            params["p"],
            mc,
        )
    return out


# ---------------------------------------------------------------------------
# Gutenberg-Richter magnitude model
# ---------------------------------------------------------------------------

def fit_gr(mags, mc: float, dm: float = 0.1, n_boot: int = 1000, seed: int = 42):
    """Fit an Aki-Utsu b-value with a bootstrap confidence interval."""
    b_hat, ci = estimate_b_value_ci(mags, mc=mc, dm=dm, n_boot=n_boot, seed=seed)
    above = np.asarray(mags, dtype=float)
    above = above[np.isfinite(above)]
    above = above[above >= mc]
    return {
        "b": float(b_hat) if np.isfinite(b_hat) else float("nan"),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "n": int(above.size),
        "mc": float(mc),
        "dm": float(dm),
    }


def gr_probabilities(b: float, mc: float, m_bins, dm: float = 0.1):
    """Discrete Gutenberg-Richter probabilities for magnitude bins."""
    m_bins = np.asarray(m_bins, dtype=float)
    if not np.isfinite(b) or b <= 0:
        return np.ones(m_bins.size, dtype=float) / max(m_bins.size, 1)
    upper = 10.0 ** (-b * (m_bins + dm - mc))
    lower = 10.0 ** (-b * (m_bins - mc))
    probs = np.maximum(lower - upper, 0.0)
    if probs.sum() <= 0:
        return np.ones(m_bins.size, dtype=float) / max(m_bins.size, 1)
    return probs / probs.sum()


def gr_p_ge(b: float, mc: float, m: float):
    """P(M >= m | M >= Mc) under Gutenberg-Richter."""
    if not np.isfinite(b) or b <= 0:
        return float("nan")
    return float(10.0 ** (-b * (m - mc)))


# ---------------------------------------------------------------------------
# Spatial and magnitude forecast tables
# ---------------------------------------------------------------------------

def build_spatial_forecasts(
    seq_df: pd.DataFrame,
    count_df: pd.DataFrame,
    mc: float,
    horizons=(2.0, 3.0, 7.0),
    step: float = 0.1,
    half_width: float = 1.0,
    count_col: str = "pred_hybrid",
    splits=("test",),
):
    """Build local-grid spatial forecasts for every sequence and horizon.

    Three spatial shapes are saved: magnitude-weighted KDE from early
    aftershocks, an isotropic power-law kernel, and a uniform baseline.
    """
    seq_df = seq_df.copy()
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")
    count_df = count_df.copy()
    count_df["horizon_days"] = count_df["horizon_days"].astype(float)

    frames = []
    for sid, grp in seq_df.groupby("seq_id", sort=False):
        grp = grp.sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            continue
        ms = ms_rows.iloc[0]
        ms_time = pd.Timestamp(ms["time"])
        ms_lat = float(ms["latitude"])
        ms_lon = float(ms["longitude"])
        split = ms.get("split", "train")
        if splits is not None and split not in splits:
            continue
        dt = (grp["time"] - ms_time).dt.total_seconds() / 86400.0

        early = grp[(dt > 0.0) & (dt <= 1.0) & (grp["mag"] >= mc)]
        early_lats = early["latitude"].values.astype(float)
        early_lons = early["longitude"].values.astype(float)
        early_mags = early["mag"].values.astype(float)

        for horizon in horizons:
            horizon = float(horizon)
            count_rows = count_df[
                (count_df["seq_id"] == sid)
                & np.isclose(count_df["horizon_days"], horizon)
            ]
            if count_rows.empty:
                continue
            total_count = float(count_rows[count_col].iloc[0])

            grid = local_grid(ms_lat, ms_lon, half_width=half_width, step=step)
            grid_lats = grid["lat_mesh"].ravel()
            grid_lons = grid["lon_mesh"].ravel()
            n_cells = grid["n_cells"]
            n_lon = grid["n_lon"]
            lat_min = float(grid["lat_edges"][0])
            lon_min = float(grid["lon_edges"][0])

            target = grp[(dt > 1.0) & (dt <= horizon)]
            flat = assign_cells(
                target["latitude"].values,
                target["longitude"].values,
                lat_min,
                lon_min,
                step,
                grid["n_lat"],
                n_lon,
            )
            obs_counts = np.bincount(flat[flat >= 0], minlength=n_cells).astype(int)

            spatial_weights = {
                "kde": kde_grid(
                    early_lats,
                    early_lons,
                    early_mags,
                    grid_lats,
                    grid_lons,
                    mc,
                    ms_lat,
                    ms_lon,
                    alpha=1.0,
                ),
                "powerlaw": powerlaw_grid(
                    ms_lat, ms_lon, grid_lats, grid_lons, q=1.5, d_km=1.0
                ),
                "uniform": uniform_grid(n_cells),
            }

            cell_id = np.arange(n_cells)
            i = cell_id // n_lon
            j = cell_id % n_lon
            lat_min_arr = grid["lat_edges"][i]
            lat_max_arr = grid["lat_edges"][i + 1]
            lon_min_arr = grid["lon_edges"][j]
            lon_max_arr = grid["lon_edges"][j + 1]

            for spatial_model, weights in spatial_weights.items():
                pred_rate = np.maximum(total_count * weights, 1e-12)
                frames.append(
                    pd.DataFrame(
                        {
                            "seq_id": sid,
                            "split": split,
                            "horizon_days": horizon,
                            "spatial_model": spatial_model,
                            "count_model": count_col.replace("pred_", ""),
                            "cell_id": cell_id,
                            "lat_min": lat_min_arr,
                            "lat_max": lat_max_arr,
                            "lon_min": lon_min_arr,
                            "lon_max": lon_max_arr,
                            "lat_center": grid_lats,
                            "lon_center": grid_lons,
                            "pred_rate": pred_rate,
                            "pred_prob_at_least_one": 1.0 - np.exp(-pred_rate),
                            "obs_count": obs_counts,
                        }
                    )
                )

    if not frames:
        return pd.DataFrame(
            columns=[
                "seq_id",
                "split",
                "horizon_days",
                "spatial_model",
                "count_model",
                "cell_id",
                "lat_min",
                "lat_max",
                "lon_min",
                "lon_max",
                "lat_center",
                "lon_center",
                "pred_rate",
                "pred_prob_at_least_one",
                "obs_count",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def build_magnitude_forecasts(
    seq_df: pd.DataFrame,
    count_df: pd.DataFrame,
    mc: float,
    b_global: float,
    horizons=(2.0, 3.0, 7.0),
    dm: float = 0.1,
    m_max: float = 7.5,
    shrink_k: float = 50.0,
    count_col: str = "pred_hybrid",
):
    """Build magnitude-bin forecasts for global and shrinkage-local b-values."""
    seq_df = seq_df.copy()
    seq_df["time"] = pd.to_datetime(seq_df["time"], utc=True, errors="coerce")
    count_df = count_df.copy()
    count_df["horizon_days"] = count_df["horizon_days"].astype(float)

    m_bins = np.arange(mc, m_max + dm, dm)
    bin_edges = np.append(m_bins, m_bins[-1] + dm)

    frames = []
    for sid, grp in seq_df.groupby("seq_id", sort=False):
        grp = grp.sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            continue
        ms_time = pd.Timestamp(ms_rows.iloc[0]["time"])
        split = ms_rows.iloc[0].get("split", "train")
        dt = (grp["time"] - ms_time).dt.total_seconds() / 86400.0

        early_mags = grp[(dt > 0.0) & (dt <= 1.0) & (grp["mag"] >= mc)]["mag"].values
        n_early = int(early_mags.size)
        b_early = estimate_b_value(early_mags, mc=mc) if n_early >= 10 else float("nan")
        if np.isfinite(b_early):
            b_shrunk = (n_early * b_early + shrink_k * b_global) / (n_early + shrink_k)
        else:
            b_shrunk = float(b_global)

        p_global = gr_probabilities(b_global, mc, m_bins, dm=dm)
        p_local = gr_probabilities(b_shrunk, mc, m_bins, dm=dm)

        for horizon in horizons:
            horizon = float(horizon)
            count_rows = count_df[
                (count_df["seq_id"] == sid)
                & np.isclose(count_df["horizon_days"], horizon)
            ]
            if count_rows.empty:
                continue
            total_count = float(count_rows[count_col].iloc[0])

            target_mags = grp[(dt > 1.0) & (dt <= horizon)]["mag"].values.astype(float)
            obs_counts, _ = np.histogram(target_mags, bins=bin_edges)
            if obs_counts.size != m_bins.size:
                obs_counts = np.resize(obs_counts, m_bins.size)

            for model_name, b_value, probs in [
                ("gr_global", float(b_global), p_global),
                ("gr_local", float(b_shrunk), p_local),
            ]:
                frames.append(
                    pd.DataFrame(
                        {
                            "seq_id": sid,
                            "split": split,
                            "horizon_days": horizon,
                            "model": model_name,
                            "b_value": b_value,
                            "m_bin": m_bins,
                            "pred_prob": probs,
                            "pred_count": total_count * probs,
                            "obs_count": obs_counts,
                            "p_m4": gr_p_ge(b_value, mc, 4.0),
                            "p_m5": gr_p_ge(b_value, mc, 5.0),
                        }
                    )
                )

    if not frames:
        return pd.DataFrame(
            columns=[
                "seq_id",
                "split",
                "horizon_days",
                "model",
                "b_value",
                "m_bin",
                "pred_prob",
                "pred_count",
                "obs_count",
                "p_m4",
                "p_m5",
            ]
        )
    return pd.concat(frames, ignore_index=True)
