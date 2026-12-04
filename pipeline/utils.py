"""
utils.py
--------
Merged shared utilities for the aftershock forecasting pipeline:
  1. Seismology, completeness (Mc), b-value, Omori/RJ, ETAS, and spatial grids
     (formerly seismo_utils.py)
  2. Feature engineering, classical model fitting, and spatial/magnitude
     forecast builders (formerly model_utils.py)
  3. Evaluation metrics, CSEP-style consistency tests, Molchan diagrams, and
     cluster-bootstrap information-gain tests (formerly eval_utils.py)

All functions are dependency-light (NumPy / pandas / SciPy / scikit-learn) so
the pipeline runs comfortably on Google Colab or a local CPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom, poisson
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

# ===========================================================================
# PART 1: Seismology, Completeness (Mc), Physics Models, and Spatial Grids
# ===========================================================================

# California bounding box used by the downloader and the spatial grids.
CA_BOUNDS = {
    "minlatitude": 32.0,
    "maxlatitude": 42.0,
    "minlongitude": -125.0,
    "maxlongitude": -114.0,
}

EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------------------
# Geometry and Gardner-Knopoff windows
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works with scalars or NumPy arrays."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def gk_distance_km(mag):
    """Gardner & Knopoff (1974) spatial window in km."""
    mag = np.asarray(mag, dtype=float)
    return 10.0 ** (0.1238 * mag + 0.983)


def gk_time_days(mag):
    """Gardner & Knopoff (1974) temporal window in days."""
    mag = np.asarray(mag, dtype=float)
    return np.where(
        mag >= 6.5,
        10.0 ** (0.032 * mag + 2.7389),
        10.0 ** (0.5409 * mag - 0.547),
    )


# ---------------------------------------------------------------------------
# Magnitude of completeness (Mc)
# ---------------------------------------------------------------------------

def estimate_mc_maxc(mags, bin_width: float = 0.1, correction: float = 0.2) -> float:
    """Maximum Curvature (MAXC) estimate of Mc, with the Woessner-Wiemer +0.2 correction.

    Parameters
    ----------
    mags : array-like
        Magnitudes. NaNs are ignored.
    bin_width : float
        Histogram bin width in magnitude units.
    correction : float
        Safety correction added to the mode (0.2 is the literature default).
    """
    mags = np.asarray(mags, dtype=float)
    mags = mags[np.isfinite(mags)]
    if mags.size == 0:
        return float("nan")

    lo = np.floor(mags.min() / bin_width) * bin_width
    hi = np.ceil(mags.max() / bin_width) * bin_width
    bins = np.arange(lo, hi + bin_width, bin_width)
    if bins.size < 2:
        return float("nan")

    counts, edges = np.histogram(mags, bins=bins)
    if counts.sum() == 0:
        return float("nan")

    max_idx = int(np.argmax(counts))
    return round(float(edges[max_idx] + correction), 2)


def estimate_mc_maxc_ci(
    mags,
    bin_width: float = 0.1,
    correction: float = 0.2,
    n_boot: int = 300,
    seed: int = 42,
):
    """Bootstrap 95% confidence interval for the MAXC+correction Mc."""
    mags = np.asarray(mags, dtype=float)
    mags = mags[np.isfinite(mags)]
    if mags.size < 10:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = rng.choice(mags, size=mags.size, replace=True)
        values.append(estimate_mc_maxc(sample, bin_width, correction))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (float("nan"), float("nan"))
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def estimate_mc_mle_gof(
    mags,
    bin_width: float = 0.1,
    min_events: int = 50,
    gof_threshold: float = 0.90,
):
    """Wiemer-Wyss style MLE/GOF cross-check for Mc.

    Returns
    -------
    mc : float
        Smallest Mc whose goodness-of-fit R = 1 - KS is at least
        ``gof_threshold``; if none passes, the Mc with the largest R.
    b : float
        Aki-Utsu b-value evaluated at the selected Mc.
    r_value : float
        Goodness-of-fit R at the selected Mc.
    table : pandas.DataFrame
        Candidate Mc values with n, b, KS and R.
    """
    mags = np.asarray(mags, dtype=float)
    mags = mags[np.isfinite(mags)]
    if mags.size < min_events:
        return float("nan"), float("nan"), float("nan"), pd.DataFrame()

    lo = np.floor(mags.min() / bin_width) * bin_width
    hi = np.ceil(mags.max() / bin_width) * bin_width
    candidates = np.arange(lo, hi, bin_width)

    rows = []
    for mc in candidates:
        above = mags[mags >= mc]
        n = above.size
        if n < min_events:
            continue

        b = estimate_b_value(above, mc=mc, dm=bin_width)
        if not np.isfinite(b) or b <= 0:
            continue

        bins = np.arange(mc, hi + bin_width, bin_width)
        if bins.size < 3:
            continue

        obs_counts, edges = np.histogram(above, bins=bins)
        obs_cdf = np.cumsum(obs_counts) / n
        pred_cdf = 1.0 - 10.0 ** (-b * (edges[1:] - mc))
        ks = float(np.max(np.abs(obs_cdf - pred_cdf)))
        rows.append(
            {
                "mc": round(float(mc), 2),
                "n": int(n),
                "b": float(b),
                "ks": ks,
                "R": 1.0 - ks,
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return float("nan"), float("nan"), float("nan"), table

    passing = table[table["R"] >= gof_threshold]
    if not passing.empty:
        best = passing.iloc[0]
    else:
        best = table.loc[table["R"].idxmax()]

    return (
        float(best["mc"]),
        float(best["b"]),
        float(best["R"]),
        table,
    )


# ---------------------------------------------------------------------------
# Gutenberg-Richter b-value
# ---------------------------------------------------------------------------

def estimate_b_value(mags, mc: float, dm: float = 0.1) -> float:
    """Aki-Utsu (1965) maximum-likelihood b-value with binning correction."""
    mags = np.asarray(mags, dtype=float)
    mags = mags[np.isfinite(mags)]
    above = mags[mags >= mc]
    if above.size < 10:
        return float("nan")

    mean_m = float(np.mean(above))
    denom = mean_m - (mc - dm / 2.0)
    if denom <= 0:
        return float("nan")
    return float(np.log10(np.e) / denom)


def estimate_b_value_ci(
    mags,
    mc: float,
    dm: float = 0.1,
    n_boot: int = 1000,
    seed: int = 42,
):
    """Bootstrap 95% confidence interval for the Aki-Utsu b-value."""
    mags = np.asarray(mags, dtype=float)
    mags = mags[np.isfinite(mags)]
    above = mags[mags >= mc]
    b_hat = estimate_b_value(above, mc=mc, dm=dm)
    if not np.isfinite(b_hat) or above.size < 10:
        return b_hat, (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = rng.choice(above, size=above.size, replace=True)
        values.append(estimate_b_value(sample, mc=mc, dm=dm))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return b_hat, (float("nan"), float("nan"))
    return b_hat, tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


# ---------------------------------------------------------------------------
# Omori-Utsu and Reasenberg-Jones
# ---------------------------------------------------------------------------

def omori_integral(t1, t2, c: float, p: float):
    """Integral of 1 / (t + c)^p from t1 to t2 (vectorized)."""
    t1 = np.maximum(np.asarray(t1, dtype=float), 0.0)
    t2 = np.maximum(np.asarray(t2, dtype=float), t1 + 1e-12)
    if abs(p - 1.0) < 1e-8:
        return np.log((t2 + c) / (t1 + c))
    return ((t2 + c) ** (1.0 - p) - (t1 + c) ** (1.0 - p)) / (1.0 - p)


def rj_expected_count(
    main_mag,
    t1: float,
    t2,
    a: float = -1.67,
    b: float = 0.91,
    c: float = 0.05,
    p: float = 1.08,
    mc: float = 2.5,
):
    """Reasenberg-Jones expected count of M >= mc events on [t1, t2]."""
    main_mag = np.asarray(main_mag, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    k = 10.0 ** (a + b * (main_mag - mc))
    integral = omori_integral(t1, t2, c=c, p=p)
    return np.maximum(k * integral, 1e-9)


# ---------------------------------------------------------------------------
# Temporal ETAS
# ---------------------------------------------------------------------------

def etas_intensity_at(t, times, mags, mu, K, alpha, c, p, mc):
    """ETAS conditional intensity at a single time t."""
    times = np.asarray(times, dtype=float)
    mags = np.asarray(mags, dtype=float)
    mask = times < t
    if not np.any(mask):
        return float(mu)
    dt = t - times[mask] + c
    contrib = K * 10.0 ** (alpha * (mags[mask] - mc)) / (dt ** p)
    return float(mu + np.sum(contrib))


def etas_log_likelihood(times, mags, T, mu, K, alpha, c, p, mc):
    """Temporal ETAS log-likelihood on [0, T] for one sequence."""
    times = np.asarray(times, dtype=float)
    mags = np.asarray(mags, dtype=float)
    mask = (times >= 0.0) & (times <= T)
    times = times[mask]
    mags = mags[mask]
    if times.size == 0:
        return 0.0

    order = np.argsort(times)
    times = times[order]
    mags = mags[order]

    ll = 0.0
    for i in range(times.size):
        lam = mu
        if i > 0:
            dt = times[i] - times[:i] + c
            lam += np.sum(K * 10.0 ** (alpha * (mags[:i] - mc)) / (dt ** p))
        if lam <= 0 or not np.isfinite(lam):
            return -np.inf
        ll += float(np.log(lam))

    integral = mu * T + np.sum(
        K * 10.0 ** (alpha * (mags - mc)) * omori_integral(0.0, T - times, c=c, p=p)
    )
    return float(ll - integral)


def etas_expected_count(
    t1,
    t2,
    trigger_times,
    trigger_mags,
    mu,
    K,
    alpha,
    c,
    p,
    mc,
):
    """Expected ETAS count on [t1, t2] given observed trigger events."""
    trigger_times = np.asarray(trigger_times, dtype=float)
    trigger_mags = np.asarray(trigger_mags, dtype=float)
    mask = trigger_times <= t1

    base = mu * max(t2 - t1, 0.0)
    if not np.any(mask):
        return max(float(base), 1e-9)

    dt1 = np.maximum(t1 - trigger_times[mask], 0.0)
    dt2 = np.maximum(t2 - trigger_times[mask], 0.0)
    integral = omori_integral(dt1, dt2, c=c, p=p)
    contrib = K * 10.0 ** (alpha * (trigger_mags[mask] - mc)) * integral
    return max(float(base + np.sum(contrib)), 1e-9)


def etas_fit(sequences, mc, T: float = 7.0, n_starts: int = 3, seed: int = 42):
    """Fit a pooled temporal ETAS model by maximum likelihood.

    Parameters
    ----------
    sequences : list of (times, mags)
        Each tuple contains event times in days since the mainshock and
        magnitudes. Events after T days are ignored.
    mc : float
        Completeness magnitude.
    T : float
        End of the fitting window in days.
    """
    prepared = []
    for times, mags in sequences:
        times = np.asarray(times, dtype=float)
        mags = np.asarray(mags, dtype=float)
        mask = (times >= 0.0) & (times <= T) & (mags >= mc)
        times = times[mask]
        mags = mags[mask]
        if times.size >= 2:
            order = np.argsort(times)
            prepared.append((times[order], mags[order]))

    fallback = {
        "success": False,
        "mu": 0.01,
        "K": 0.1,
        "alpha": 1.0,
        "c": 0.05,
        "p": 1.1,
        "nll": float("nan"),
        "n_sequences": len(prepared),
    }
    if not prepared:
        return fallback

    # Precompute every ordered event pair once. The likelihood then only
    # recomputes a closed-form contribution per pair, which is far faster
    # than looping over events inside every optimizer iteration.
    event_times = []
    event_mags = []
    pair_i = []
    pair_dt = []
    pair_magdiff = []
    offset = 0
    for times, mags in prepared:
        n = times.size
        row, col = np.triu_indices(n, k=1)
        # row is earlier than col because times are sorted; the triggered
        # event is col and its trigger is row.
        pair_i.append(offset + col)
        pair_dt.append(times[col] - times[row])
        pair_magdiff.append(mags[row] - mc)
        event_times.append(times)
        event_mags.append(mags)
        offset += n

    all_times = np.concatenate(event_times)
    all_mags = np.concatenate(event_mags)
    pair_i = (
        np.concatenate(pair_i).astype(np.int64)
        if pair_i
        else np.array([], dtype=np.int64)
    )
    pair_dt = (
        np.concatenate(pair_dt)
        if pair_dt
        else np.array([], dtype=float)
    )
    pair_magdiff = (
        np.concatenate(pair_magdiff)
        if pair_magdiff
        else np.array([], dtype=float)
    )
    n_events = all_times.size
    n_seq = len(prepared)

    def nll(theta):
        mu = np.exp(theta[0])
        K = np.exp(theta[1])
        alpha = theta[2]
        c = np.exp(theta[3])
        p = theta[4]
        if not (
            0.0 < mu < 100.0
            and 0.0 < K < 100.0
            and 0.0 < alpha < 5.0
            and 0.0 < c < 5.0
            and 0.1 < p < 3.0
        ):
            return 1e12

        if pair_i.size:
            contrib = K * 10.0 ** (alpha * pair_magdiff) / ((pair_dt + c) ** p)
            trigger_sum = np.bincount(pair_i, weights=contrib, minlength=n_events)
        else:
            trigger_sum = np.zeros(n_events, dtype=float)
        lam = mu + trigger_sum
        if not np.all(np.isfinite(lam)) or np.any(lam <= 0.0):
            return 1e12

        ll_events = float(np.sum(np.log(lam)))
        integral = mu * T * n_seq + float(
            np.sum(
                K
                * 10.0 ** (alpha * (all_mags - mc))
                * omori_integral(0.0, T - all_times, c=c, p=p)
            )
        )
        value = ll_events - integral
        if not np.isfinite(value):
            return 1e12
        return float(-value)

    bounds = [
        (-12.0, np.log(10.0)),
        (-12.0, np.log(50.0)),
        (0.1, 3.0),
        (np.log(1e-3), np.log(2.0)),
        (0.5, 2.0),
    ]
    starts = [
        [np.log(0.01), np.log(0.1), 1.0, np.log(0.05), 1.1],
        [np.log(0.001), np.log(1.0), 1.5, np.log(0.1), 1.0],
        [np.log(0.05), np.log(0.01), 0.8, np.log(0.02), 1.2],
    ][: max(1, n_starts)]

    best = None
    for x0 in starts:
        try:
            res = minimize(
                nll,
                x0=np.asarray(x0, dtype=float),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000},
            )
        except Exception:
            continue
        if best is None or res.fun < best.fun:
            best = res

    if best is None or not np.isfinite(best.fun):
        return fallback

    mu = float(np.exp(best.x[0]))
    K = float(np.exp(best.x[1]))
    alpha = float(best.x[2])
    c = float(np.exp(best.x[3]))
    p = float(best.x[4])
    return {
        "success": bool(best.success),
        "mu": mu,
        "K": K,
        "alpha": alpha,
        "c": c,
        "p": p,
        "nll": float(best.fun),
        "n_sequences": len(prepared),
    }


# ---------------------------------------------------------------------------
# Spatial grids and forecast kernels
# ---------------------------------------------------------------------------

def local_grid(
    main_lat: float,
    main_lon: float,
    half_width: float = 1.0,
    step: float = 0.1,
    bounds: dict | None = None,
):
    """Build a local 0.1-degree grid around a mainshock.

    Returns a dict with lat/lon edges, centers, meshgrid arrays, and shape.
    """
    bounds = CA_BOUNDS if bounds is None else bounds
    lat_min = max(bounds["minlatitude"], main_lat - half_width)
    lat_max = min(bounds["maxlatitude"], main_lat + half_width)
    lon_min = max(bounds["minlongitude"], main_lon - half_width)
    lon_max = min(bounds["maxlongitude"], main_lon + half_width)

    lat_edges = np.arange(lat_min, lat_max + step * 0.5, step)
    lon_edges = np.arange(lon_min, lon_max + step * 0.5, step)
    if lat_edges.size < 2:
        lat_edges = np.array([lat_min, lat_min + step])
    if lon_edges.size < 2:
        lon_edges = np.array([lon_min, lon_min + step])

    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2.0
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2.0
    lon_mesh, lat_mesh = np.meshgrid(lon_centers, lat_centers)

    return {
        "lat_edges": lat_edges,
        "lon_edges": lon_edges,
        "lat_centers": lat_centers,
        "lon_centers": lon_centers,
        "lat_mesh": lat_mesh,
        "lon_mesh": lon_mesh,
        "n_lat": int(lat_centers.size),
        "n_lon": int(lon_centers.size),
        "n_cells": int(lat_centers.size * lon_centers.size),
    }


def assign_cells(lats, lons, lat_min, lon_min, step, n_lat, n_lon):
    """Assign events to flat grid-cell indices; returns -1 for outside cells."""
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    i = np.floor((lats - lat_min) / step).astype(int)
    j = np.floor((lons - lon_min) / step).astype(int)
    valid = (i >= 0) & (i < n_lat) & (j >= 0) & (j < n_lon)
    flat = np.full(lats.size, -1, dtype=int)
    flat[valid] = i[valid] * n_lon + j[valid]
    return flat


def kde_grid(
    early_lats,
    early_lons,
    early_mags,
    grid_lats,
    grid_lons,
    mc,
    center_lat,
    center_lon,
    alpha: float = 1.0,
    bandwidth: float | None = None,
    floor: float = 0.05,
):
    """Magnitude-weighted Gaussian KDE on a flattened grid.

    Early aftershocks are weighted by 10^(alpha * (M - Mc)), which gives
    larger events more influence on the spatial forecast. If fewer than
    three early events are available, a mainshock-centred Gaussian is used.
    """
    grid_lats = np.asarray(grid_lats, dtype=float)
    grid_lons = np.asarray(grid_lons, dtype=float)
    n_cells = grid_lats.size

    early_lats = np.asarray(early_lats, dtype=float)
    early_lons = np.asarray(early_lons, dtype=float)
    early_mags = np.asarray(early_mags, dtype=float)

    if early_lats.size < 3:
        h = 0.1 if bandwidth is None else float(bandwidth)
        d2 = ((grid_lats - center_lat) / h) ** 2 + ((grid_lons - center_lon) / h) ** 2
        weights = np.exp(-0.5 * d2)
    else:
        mag_weights = 10.0 ** (alpha * (early_mags - mc))
        mag_weights = mag_weights / max(mag_weights.sum(), 1e-12)
        n = early_lats.size
        if bandwidth is None:
            h_lat = max(0.05, float(np.std(early_lats)) * n ** (-1.0 / 6.0))
            h_lon = max(0.05, float(np.std(early_lons)) * n ** (-1.0 / 6.0))
        else:
            h_lat = h_lon = float(bandwidth)

        weights = np.zeros(n_cells, dtype=float)
        for lat, lon, weight in zip(early_lats, early_lons, mag_weights):
            weights += weight * np.exp(
                -0.5
                * (
                    ((grid_lats - lat) / h_lat) ** 2
                    + ((grid_lons - lon) / h_lon) ** 2
                )
            )

    weights = np.maximum(weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones(n_cells, dtype=float)
    weights = weights / weights.sum()
    weights = (1.0 - floor) * weights + floor / n_cells
    return weights


def powerlaw_grid(
    center_lat,
    center_lon,
    grid_lats,
    grid_lons,
    q: float = 1.5,
    d_km: float = 1.0,
    floor: float = 0.05,
):
    """Isotropic power-law spatial kernel, normalized over the grid."""
    grid_lats = np.asarray(grid_lats, dtype=float)
    grid_lons = np.asarray(grid_lons, dtype=float)
    r = haversine_km(center_lat, center_lon, grid_lats, grid_lons)
    weights = 1.0 / ((r ** 2 + d_km ** 2) ** q)
    weights = weights / weights.sum()
    weights = (1.0 - floor) * weights + floor / weights.size
    return weights


def uniform_grid(n_cells: int):
    """Uniform spatial weights."""
    return np.ones(int(n_cells), dtype=float) / float(n_cells)


# ===========================================================================
# PART 2: Feature Engineering, Model Fitting, and Spatial/Magnitude Builders
# ===========================================================================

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


# ===========================================================================
# PART 3: Evaluation Metrics, CSEP Tests, Molchan, and Cluster Bootstrap
# ===========================================================================

# ---------------------------------------------------------------------------
# Count and occurrence metrics
# ---------------------------------------------------------------------------

def estimate_nb_dispersion(y_true, lam_pred) -> float:
    """Method-of-moments overdispersion alpha with Var(Y) = mu + alpha * mu^2."""
    y = np.asarray(y_true, dtype=float)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 1e-9)
    excess_var = np.mean((y - lam) ** 2 - lam)
    denom = np.mean(lam ** 2)
    alpha = excess_var / max(denom, 1e-12)
    return float(np.clip(alpha, 1e-3, 10.0))


def evaluate_counts(y_true, lam_pred, nb_alpha: float):
    """MAE, RMSE, Poisson/NB log-likelihood, and Poisson deviance."""
    y = np.asarray(y_true, dtype=float)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 1e-12)

    pois_ll_vec = poisson.logpmf(y, lam)
    r = 1.0 / max(nb_alpha, 1e-6)
    p = r / (r + lam)
    nb_ll_vec = nbinom.logpmf(y, r, p)

    with np.errstate(divide="ignore", invalid="ignore"):
        dev_terms = np.where(y > 0, y * np.log(y / lam), 0.0) - (y - lam)
    poisson_deviance = float(2.0 * np.sum(dev_terms))

    metrics = {
        "MAE": float(mean_absolute_error(y, lam)),
        "RMSE": float(np.sqrt(mean_squared_error(y, lam))),
        "Poisson_LL": float(np.sum(pois_ll_vec)),
        "NB_LL": float(np.sum(nb_ll_vec)),
        "Poisson_Deviance": poisson_deviance,
    }
    return metrics, pois_ll_vec


def evaluate_occurrence(y_occur, lam_pred, threshold: float = 0.5) -> dict:
    """Occurrence metrics using p = 1 - exp(-lambda)."""
    y = np.asarray(y_occur, dtype=int)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 0.0)
    probs = np.clip(1.0 - np.exp(-lam), 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(int)

    prevalence = float(np.mean(y)) if y.size else float("nan")
    brier = float(brier_score_loss(y, probs)) if y.size else float("nan")
    baseline_brier = prevalence * (1.0 - prevalence) if np.isfinite(prevalence) else float("nan")
    brier_skill = (
        1.0 - brier / baseline_brier
        if np.isfinite(baseline_brier) and baseline_brier > 0
        else float("nan")
    )

    if len(np.unique(y)) == 2:
        pr_auc = float(average_precision_score(y, probs))
    else:
        pr_auc = float("nan")

    return {
        "Precision": float(precision_score(y, preds, zero_division=0)),
        "Recall": float(recall_score(y, preds, zero_division=0)),
        "F1": float(f1_score(y, preds, zero_division=0)),
        "PR_AUC": pr_auc,
        "Brier": brier,
        "Brier_Skill": brier_skill,
        "Prevalence": prevalence,
    }


# ---------------------------------------------------------------------------
# Spatial metrics
# ---------------------------------------------------------------------------

def _trapz(y, x):
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


def molchan_curve(obs_counts, pred_rates):
    """Molchan miss-rate vs alarm-fraction curve and its area."""
    obs = np.asarray(obs_counts, dtype=float)
    pred = np.asarray(pred_rates, dtype=float)
    if obs.size == 0 or pred.size != obs.size:
        return {"tau": np.array([0.0, 1.0]), "nu": np.array([1.0, 0.0]), "area": 0.5}

    order = np.argsort(-pred)
    obs_sorted = obs[order]
    total = float(obs_sorted.sum())
    n = obs_sorted.size
    tau = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    if total <= 0:
        nu = np.concatenate([[1.0], np.linspace(1.0, 0.0, n)])
    else:
        nu = np.concatenate([[1.0], 1.0 - np.cumsum(obs_sorted) / total])
    return {"tau": tau, "nu": nu, "area": _trapz(nu, tau)}


def hit_rate_topk(obs_counts, pred_rates, k: float = 0.05) -> float:
    """Fraction of observed events inside the top-k fraction of cells."""
    obs = np.asarray(obs_counts, dtype=float)
    pred = np.asarray(pred_rates, dtype=float)
    if obs.size == 0 or obs.sum() <= 0:
        return float("nan")
    n_top = max(1, int(np.ceil(k * obs.size)))
    order = np.argsort(-pred)[:n_top]
    return float(obs[order].sum() / obs.sum())


def spatial_log_likelihood(obs_counts, pred_rates) -> float:
    """Poisson spatial log-likelihood over grid cells."""
    obs = np.asarray(obs_counts, dtype=float)
    lam = np.maximum(np.asarray(pred_rates, dtype=float), 1e-12)
    return float(np.sum(obs * np.log(lam) - lam - gammaln(obs + 1.0)))


def evaluate_spatial(obs_counts, pred_rates) -> dict:
    """Spatial log-likelihood, PR-AUC, top-k hit rates, and Molchan area."""
    obs = np.asarray(obs_counts, dtype=float)
    pred = np.asarray(pred_rates, dtype=float)
    labels = (obs > 0).astype(int)
    if labels.size and len(np.unique(labels)) == 2:
        pr_auc = float(average_precision_score(labels, pred))
    else:
        pr_auc = float("nan")

    mol = molchan_curve(obs, pred)
    return {
        "Spatial_LL": spatial_log_likelihood(obs, pred),
        "Spatial_PR_AUC": pr_auc,
        "HitRate_top5": hit_rate_topk(obs, pred, 0.05),
        "HitRate_top10": hit_rate_topk(obs, pred, 0.10),
        "Molchan_Area": float(mol["area"]),
    }


# ---------------------------------------------------------------------------
# Magnitude metrics
# ---------------------------------------------------------------------------

def evaluate_magnitude(
    obs_counts,
    pred_probs,
    obs_mags,
    p_m4: float,
    pred_count: float,
    y_m4_count: int,
) -> dict:
    """Magnitude-bin log-likelihood, Brier scores, and calibration inputs."""
    obs_counts = np.asarray(obs_counts, dtype=float)
    probs = np.maximum(np.asarray(pred_probs, dtype=float), 1e-12)
    probs = probs / probs.sum()

    bin_ll = float(np.sum(obs_counts * np.log(probs)))
    obs_mags = np.asarray(obs_mags, dtype=float)
    if obs_mags.size:
        brier_event = float(np.mean((p_m4 - (obs_mags >= 4.0).astype(float)) ** 2))
    else:
        brier_event = float("nan")

    p_at_least_one = 1.0 - np.exp(-max(pred_count, 0.0) * max(p_m4, 0.0))
    brier_seq = float((p_at_least_one - float(y_m4_count > 0)) ** 2)

    return {
        "Magnitude_Bin_LL": bin_ll,
        "Brier_P_M4_Event": brier_event,
        "Brier_P_M4_Sequence": brier_seq,
        "P_at_least_one_M4": float(p_at_least_one),
    }


# ---------------------------------------------------------------------------
# CSEP-style consistency tests
# ---------------------------------------------------------------------------

def csep_n_test(y_true, lam_pred) -> dict:
    """N-test quantiles delta1 and delta2 (Zechar et al. 2010)."""
    y = np.asarray(y_true, dtype=float)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 0.0)
    n_obs = float(np.sum(y))
    n_fore = float(np.sum(lam))
    if n_fore <= 0:
        return {"N_delta1": float("nan"), "N_delta2": float("nan")}

    delta1 = 1.0 - poisson.cdf(n_obs - 1.0, n_fore) if n_obs > 0 else 1.0
    delta2 = poisson.cdf(n_obs, n_fore)
    return {"N_delta1": float(delta1), "N_delta2": float(delta2)}


def csep_l_test(y_true, lam_pred, n_sim: int = 5000, seed: int = 42) -> dict:
    """L-test quantile gamma from Poisson simulations."""
    y = np.asarray(y_true, dtype=float)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 1e-12)
    rng = np.random.default_rng(seed)

    ll_obs = float(np.sum(poisson.logpmf(y, lam)))
    sims = rng.poisson(lam, size=(n_sim, lam.size))
    ll_sims = np.sum(poisson.logpmf(sims, lam), axis=1)
    gamma = float(np.mean(ll_sims <= ll_obs))
    return {"L_gamma": gamma, "L_obs": ll_obs}


def csep_cl_test(y_true, lam_pred, n_sim: int = 5000, seed: int = 42) -> dict:
    """CL-test quantile gamma, conditioned on the observed total count."""
    y = np.asarray(y_true, dtype=float)
    lam = np.maximum(np.asarray(lam_pred, dtype=float), 1e-12)
    n_obs = int(np.sum(y))
    probs = lam / lam.sum()
    rng = np.random.default_rng(seed)

    ll_obs = float(np.sum(y * np.log(probs)))
    if n_obs == 0:
        return {"CL_gamma": float("nan"), "CL_obs": ll_obs}
    sims = rng.multinomial(n_obs, probs, size=n_sim)
    ll_sims = np.sum(sims * np.log(probs), axis=1)
    gamma = float(np.mean(ll_sims <= ll_obs))
    return {"CL_gamma": gamma, "CL_obs": ll_obs}


def csep_s_test(obs_counts, pred_rates, n_sim: int = 2000, seed: int = 42, chunk: int = 500) -> dict:
    """S-test quantile zeta, conditioned on the observed total count."""
    obs = np.asarray(obs_counts, dtype=float)
    rates = np.maximum(np.asarray(pred_rates, dtype=float), 1e-12)
    n_obs = int(np.sum(obs))
    probs = rates / rates.sum()
    rng = np.random.default_rng(seed)

    ll_obs = float(np.sum(obs * np.log(probs)))
    if n_obs == 0:
        return {"S_zeta": float("nan"), "S_obs": ll_obs}

    ll_sims = []
    remaining = int(n_sim)
    while remaining > 0:
        m = min(chunk, remaining)
        sims = rng.multinomial(n_obs, probs, size=m)
        ll_sims.append(np.sum(sims * np.log(probs), axis=1))
        remaining -= m
    ll_sims = np.concatenate(ll_sims)
    zeta = float(np.mean(ll_sims <= ll_obs))
    return {"S_zeta": zeta, "S_obs": ll_obs}


def csep_m_test(obs_counts, pred_probs, n_sim: int = 5000, seed: int = 42) -> dict:
    """M-test quantile kappa for a binned magnitude distribution."""
    obs = np.asarray(obs_counts, dtype=float)
    probs = np.maximum(np.asarray(pred_probs, dtype=float), 1e-12)
    probs = probs / probs.sum()
    n_obs = int(np.sum(obs))
    rng = np.random.default_rng(seed)

    ll_obs = float(np.sum(obs * np.log(probs)))
    if n_obs == 0:
        return {"M_kappa": float("nan"), "M_obs": ll_obs}
    sims = rng.multinomial(n_obs, probs, size=n_sim)
    ll_sims = np.sum(sims * np.log(probs), axis=1)
    kappa = float(np.mean(ll_sims <= ll_obs))
    return {"M_kappa": kappa, "M_obs": ll_obs}


# ---------------------------------------------------------------------------
# Information gain and calibration helpers
# ---------------------------------------------------------------------------

def cluster_bootstrap_igpe(
    ll_model,
    ll_base,
    y_true,
    seq_ids,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster-paired bootstrap for IG and IGPE across independent sequences."""
    diff = np.asarray(ll_model, dtype=float) - np.asarray(ll_base, dtype=float)
    diff = np.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y_true, dtype=float)
    seq_ids = np.asarray(seq_ids)

    unique_seqs = np.unique(seq_ids)
    n_seqs = unique_seqs.size
    if n_seqs == 0:
        return {
            "IG": float("nan"),
            "IGPE": float("nan"),
            "CI_95_low": float("nan"),
            "CI_95_high": float("nan"),
            "p_value": float("nan"),
            "n_sequences": 0,
        }

    seq_diff = np.array([np.sum(diff[seq_ids == s]) for s in unique_seqs])
    seq_events = np.array([np.sum(y[seq_ids == s]) for s in unique_seqs])

    rng = np.random.default_rng(seed)
    boot_igpe = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_seqs, size=n_seqs)
        boot_igpe[b] = np.sum(seq_diff[idx]) / max(np.sum(seq_events[idx]), 1.0)

    ig = float(np.sum(diff))
    point = float(ig / max(np.sum(y), 1.0))
    ci_low, ci_high = np.percentile(boot_igpe, [2.5, 97.5])
    p_value = float(np.mean(boot_igpe <= 0.0))
    return {
        "IG": ig,
        "IGPE": point,
        "CI_95_low": float(ci_low),
        "CI_95_high": float(ci_high),
        "p_value": p_value,
        "n_sequences": int(n_seqs),
    }


def calibration_table(y_true, probs, n_bins: int = 8):
    """Quantile-binned reliability table: mean prediction vs observed frequency."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    if y.size == 0:
        return pd.DataFrame(columns=["mean_pred", "observed", "n"])

    order = np.argsort(p)
    chunks = np.array_split(order, min(n_bins, y.size))
    rows = []
    for idx in chunks:
        if idx.size == 0:
            continue
        rows.append(
            {
                "mean_pred": float(np.mean(p[idx])),
                "observed": float(np.mean(y[idx])),
                "n": int(idx.size),
            }
        )
    return pd.DataFrame(rows)


def csep_pass_flags(row) -> dict:
    """Pass/fail flags using standard CSEP thresholds."""
    return {
        "N_pass": bool(row.get("N_delta1", np.nan) > 0.025 and row.get("N_delta2", np.nan) > 0.025),
        "L_pass": bool(row.get("L_gamma", np.nan) > 0.05),
        "CL_pass": bool(row.get("CL_gamma", np.nan) > 0.05),
        "S_pass": bool(row.get("S_zeta", np.nan) > 0.05),
        "M_pass": bool(row.get("M_kappa", np.nan) > 0.05),
    }
