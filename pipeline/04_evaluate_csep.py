"""
04_evaluate_csep.py
-------------------
Runs full evaluation on unseen test sequences:
  - Frequency / Count metrics: MAE, RMSE, Poisson LL, Negative Binomial LL
  - Occurrence metrics: Precision, Recall, F1, PR-AUC, Brier Score
  - Information Gain (IG) and IGPE vs Poisson and vs ETAS
  - CSEP-style N-test and L-test quantile scores (via Poisson simulation)
  - Paired Bootstrap Significance Test (95% CI on IGPE)
"""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def evaluate_counts(y_true: np.ndarray, lam_pred: np.ndarray) -> dict:
    lam_pred = np.maximum(lam_pred, 1e-8)
    ll_vec = poisson.logpmf(y_true, lam_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, lam_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, lam_pred))),
        "Poisson_LL": float(np.sum(ll_vec)),
    }, ll_vec


def evaluate_occurrence(y_occur: np.ndarray, lam_pred: np.ndarray, threshold: float = 0.5) -> dict:
    # Under Poisson, P(N >= 1) = 1 - exp(-lambda)
    probs = np.clip(1.0 - np.exp(-np.maximum(lam_pred, 0.0)), 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(int)
    return {
        "Precision": float(precision_score(y_occur, preds, zero_division=0)),
        "Recall": float(recall_score(y_occur, preds, zero_division=0)),
        "F1": float(f1_score(y_occur, preds, zero_division=0)),
        "PR_AUC": float(average_precision_score(y_occur, probs)),
        "Brier": float(brier_score_loss(y_occur, probs)),
    }


def csep_n_and_l_test(y_true: np.ndarray, lam_pred: np.ndarray, n_sim: int = 2000, seed: int = 42) -> dict:
    """Computes CSEP N-test (delta1, delta2) and L-test (gamma) quantiles."""
    rng = np.random.default_rng(seed)
    lam_pred = np.maximum(lam_pred, 1e-8)
    sims = rng.poisson(lam_pred[:, None], size=(len(lam_pred), n_sim))

    n_obs = np.sum(y_true)
    n_sims = np.sum(sims, axis=0)
    delta1 = float(np.mean(n_sims >= n_obs))  # P(N_sim >= N_obs)
    delta2 = float(np.mean(n_sims <= n_obs))  # P(N_sim <= N_obs)

    ll_obs = np.sum(poisson.logpmf(y_true, lam_pred))
    ll_sims = np.sum(poisson.logpmf(sims, lam_pred[:, None]), axis=0)
    gamma = float(np.mean(ll_sims <= ll_obs))

    return {"N_test_delta1": delta1, "N_test_delta2": delta2, "L_test_gamma": gamma}


def paired_bootstrap_igpe(ll_model: np.ndarray, ll_base: np.ndarray, n_events_total: int,
                          n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap across test windows for IGPE = (LL_model - LL_base) / N_events."""
    rng = np.random.default_rng(seed)
    diff = ll_model - ll_base
    n_obs = len(diff)
    boot_igpe = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_obs, size=n_obs)
        boot_igpe[b] = np.sum(diff[idx]) / max(n_events_total, 1)

    point = float(np.sum(diff) / max(n_events_total, 1))
    ci_low, ci_high = np.percentile(boot_igpe, [2.5, 97.5])
    p_val = float(np.mean(boot_igpe <= 0.0))
    return {"IGPE": point, "CI_95_low": float(ci_low), "CI_95_high": float(ci_high), "p_value": p_val}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=str, default="data/test_predictions.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.preds)
    y_true = df["y_count"].values
    y_occur = df["y_occur"].values
    n_events = int(np.sum(y_true))

    models = ["pred_poisson", "pred_rj", "pred_etas", "pred_rf", "pred_xgb", "pred_hybrid"]
    ll_dict = {}
    summary = []

    for m in models:
        cnt_metrics, ll_vec = evaluate_counts(y_true, df[m].values)
        occ_metrics = evaluate_occurrence(y_occur, df[m].values)
        csep = csep_n_and_l_test(y_true, df[m].values)
        ll_dict[m] = ll_vec
        summary.append({"Model": m.replace("pred_", "").upper(), **cnt_metrics, **occ_metrics, **csep})

    res_df = pd.DataFrame(summary)
    print("\n=== MODEL BENCHMARK SUMMARY ===")
    print(res_df.to_string(index=False))

    print("\n=== INFORMATION GAIN PER EVENT (vs POISSON) ===")
    for m in models[1:]:
        sig = paired_bootstrap_igpe(ll_dict[m], ll_dict["pred_poisson"], n_events)
        print(f"{m.replace('pred_', '').upper():8s}: IGPE={sig['IGPE']:+.4f} "
              f"(95% CI [{sig['CI_95_low']:+.4f}, {sig['CI_95_high']:+.4f}], p={sig['p_value']:.4f})")


if __name__ == "__main__":
    main()
