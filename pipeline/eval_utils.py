"""
eval_utils.py
-------------
Evaluation metrics, CSEP-style consistency tests, Molchan diagrams, and
cluster-bootstrap information-gain tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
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
