"""
05_plot_results.py
------------------
Generates evaluation plots from real pipeline test_predictions.csv:
  - Actual vs Predicted Counts
  - Calibration & Precision-Recall Curves
  - Cumulative Information Gain vs Poisson
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import poisson
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, average_precision_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=str, default="data/test_predictions.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/plots")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.preds)
    df7 = df[df["horizon_days"] == 7.0].reset_index(drop=True)

    # 1. Actual vs Predicted Counts (7-day horizon)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(df7.index, df7["y_count"], "ko-", label="Actual")
    ax.plot(df7.index, df7["pred_rj"], "s--", label="Reasenberg-Jones")
    ax.plot(df7.index, df7["pred_hybrid"], "^-", label="Hybrid Physics+ML")
    ax.set_xlabel("Test Sequence Index")
    ax.set_ylabel("7-Day Aftershock Count")
    ax.set_title("Actual vs. Predicted 7-Day Aftershock Counts")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "actual_vs_predicted.png"), dpi=180)
    plt.close()

    # 2. Calibration & PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for col, label in [("pred_rj", "Reasenberg-Jones"), ("pred_hybrid", "Hybrid Physics+ML")]:
        probs = np.clip(1.0 - np.exp(-np.maximum(df[col].values, 0.0)), 1e-6, 1.0 - 1e-6)
        frac_pos, mean_pred = calibration_curve(df["y_occur"].values, probs, n_bins=8)
        ax1.plot(mean_pred, frac_pos, "o-", label=label)
        prec, rec, _ = precision_recall_curve(df["y_occur"].values, probs)
        ap = average_precision_score(df["y_occur"].values, probs)
        ax2.plot(rec, prec, label=f"{label} (AP={ap:.2f})")

    ax1.plot([0, 1], [0, 1], "k--")
    ax1.set_title("Calibration Curve")
    ax1.set_xlabel("Predicted Probability")
    ax1.set_ylabel("Observed Frequency")
    ax1.legend(frameon=False)

    ax2.set_title("Precision-Recall Curve")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "calibration_and_pr.png"), dpi=180)
    plt.close()

    # 3. Cumulative Information Gain
    ll_pois = poisson.logpmf(df7["y_count"], np.maximum(df7["pred_poisson"], 1e-8))
    fig, ax = plt.subplots(figsize=(9, 4))
    for col, label in [("pred_rj", "RJ"), ("pred_etas", "ETAS"), ("pred_hybrid", "Hybrid Physics+ML")]:
        ll_m = poisson.logpmf(df7["y_count"], np.maximum(df7[col], 1e-8))
        ax.plot(df7.index, np.cumsum(ll_m - ll_pois), label=label)
    ax.axhline(0, color="gray", ls="--")
    ax.set_title("Cumulative Information Gain vs. Poisson (7-Day Horizon)")
    ax.set_xlabel("Test Sequence Index")
    ax.set_ylabel("Cumulative ΔLL")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "cumulative_ig.png"), dpi=180)
    plt.close()
    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
