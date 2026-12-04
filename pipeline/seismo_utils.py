"""
seismo_utils.py
---------------
Shared seismology, statistics, and spatial-grid utilities used by the
aftershock forecasting pipeline.

All functions are dependency-light (NumPy / pandas / SciPy) so the pipeline
runs comfortably on Google Colab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
