"""
05_plot_results.py
------------------
Publication-style diagnostics for the aftershock pipeline.

Figures (written to outputs/plots/):
  01_model_comparison.png       MAE / RMSE / LL / IGPE by model and horizon
  02_observed_vs_predicted.png  Hybrid forecast scatter, log-log
  03_calibration_pr.png         Occurrence reliability and PR curves
  04_csep_tests.png             CSEP N / L / CL pass heatmaps
  05_information_gain.png       Cumulative IG in chronological order
  06_spatial_skill.png          Spatial LL, PR-AUC, Molchan area
  07_magnitude_gr.png           Observed vs GR magnitude distribution
  08_feature_importance.png     Stacked hybrid feature importance
  09_mc_diagnostics.png        Mc(t) and MLE/GOF Mc selection
  10_aftershock_decay.png       Stacked decay vs Omori and ETAS

Usage:
    python 05_plot_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import poisson
from sklearn.metrics import precision_recall_curve

from eval_utils import calibration_table
from seismo_utils import etas_expected_count, haversine_km, rj_expected_count

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "Poisson baseline": "#9e9e9e",
    "RJ generic (1989)": "#8c564b",
    "Omori/RJ MLE": "#ff7f0e",
    "ETAS (MLE)": "#1f77b4",
    "Random Forest": "#2ca02c",
    "XGBoost / RF fallback": "#17becf",
    "Hybrid physics + ML": "#d62728",
    "Multiplicative hybrid (ablation)": "#9467bd",
}

SHORT = {
    "Poisson baseline": "Poisson",
    "RJ generic (1989)": "RJ-89",
    "Omori/RJ MLE": "Omori",
    "ETAS (MLE)": "ETAS",
    "Random Forest": "RF",
    "XGBoost / RF fallback": "XGB",
    "Hybrid physics + ML": "Hybrid",
    "Multiplicative hybrid (ablation)": "Hybrid-M",
}


def savefig(fig, out_dir: Path, name: str):
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def fig_model_comparison(summary: pd.DataFrame, out_dir: Path):
    if summary.empty:
        return
    horizons = sorted(summary["horizon_days"].unique())
    models = [m for m in COLORS if m in set(summary["model"])]
    x = np.arange(len(horizons))
    width = 0.8 / max(len(models), 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    specs = [
        ("MAE", "MAE (events)", "log", None),
        ("RMSE", "RMSE (events)", "log", None),
        ("Poisson_LL", "Poisson log-likelihood", "linear", None),
        ("IGPE_vs_ETAS", "IGPE vs ETAS (per event)", "symlog", 0.1),
    ]
    for ax, (col, ylabel, scale, linthresh) in zip(axes.ravel(), specs):
        all_vals = []
        for i, model in enumerate(models):
            sub = summary[summary["model"] == model].sort_values("horizon_days")
            vals = sub[col].values.astype(float)
            all_vals.append(vals)
            ax.bar(
                x + (i - (len(models) - 1) / 2) * width,
                vals,
                width,
                label=SHORT.get(model, model),
                color=COLORS.get(model),
                alpha=0.9,
            )
        if scale == "symlog":
            ax.axhline(0, color="k", lw=0.8)
            ax.set_yscale("symlog", linthresh=linthresh)
        elif scale == "linear":
            values = np.concatenate([v[np.isfinite(v)] for v in all_vals])
            if values.size:
                low = min(0.0, float(values.min())) * 1.15
                high = max(0.0, float(values.max())) * 1.05
                ax.set_ylim(low, high)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:.0f} d" for h in horizons])
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(ncol=4, fontsize=6.5, loc="upper left")
    fig.suptitle("Count-model skill on held-out test sequences", y=1.01)
    fig.tight_layout()
    savefig(fig, out_dir, "01_model_comparison.png")


def fig_observed_vs_predicted(test: pd.DataFrame, out_dir: Path):
    if test.empty or "pred_hybrid" not in test.columns:
        return
    horizons = sorted(test["horizon_days"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.0 * len(horizons), 3.8))
    if len(horizons) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, horizons):
        sub = test[np.isclose(test["horizon_days"], horizon)]
        y = sub["y_count"].values.astype(float)
        lam = np.maximum(sub["pred_hybrid"].values.astype(float), 1e-3)
        ax.scatter(lam, y + 0.05, s=12, alpha=0.55, color="#d62728", edgecolor="none")
        lim = max(1.0, float(np.nanmax(np.concatenate([y, lam])))) * 1.15
        ax.plot([0.1, lim], [0.1, lim], "k--", lw=1, label="1:1")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, lim)
        ax.set_ylim(0.03, lim)
        if np.any(y <= 0):
            ax.text(
                0.02,
                0.03,
                "zeros plotted at 0.05",
                transform=ax.transAxes,
                fontsize=6,
                color="#666666",
            )
        ax.set_xlabel("Predicted count")
        ax.set_ylabel("Observed count")
        rho = sub[["y_count", "pred_hybrid"]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"{horizon:.0f}-day target (Spearman {rho:.2f})")
        ax.legend(fontsize=7)
    fig.suptitle("Stacked hybrid count forecasts: observed vs predicted", y=1.02)
    fig.tight_layout()
    savefig(fig, out_dir, "02_observed_vs_predicted.png")


def fig_calibration_pr(test: pd.DataFrame, out_dir: Path):
    if test.empty:
        return
    horizon = float(test["horizon_days"].max())
    sub = test[np.isclose(test["horizon_days"], horizon)].copy()
    models = [
        "pred_hybrid",
        "pred_hybrid_mult",
        "pred_etas",
        "pred_rf",
        "pred_omori",
    ]
    labels = {
        "pred_hybrid": "Hybrid",
        "pred_hybrid_mult": "Hybrid-M",
        "pred_etas": "ETAS",
        "pred_rf": "Random Forest",
        "pred_omori": "Omori/RJ",
    }
    label_to_color = {
        "pred_hybrid": "Hybrid physics + ML",
        "pred_hybrid_mult": "Multiplicative hybrid (ablation)",
        "pred_etas": "ETAS (MLE)",
        "pred_rf": "Random Forest",
        "pred_omori": "Omori/RJ MLE",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    for col in models:
        if col not in sub.columns:
            continue
        probs = np.clip(1.0 - np.exp(-np.maximum(sub[col].values, 0)), 1e-6, 1 - 1e-6)
        table = calibration_table(sub["y_occur"].values, probs, n_bins=8)
        if table.empty:
            continue
        ax.plot(
            table["mean_pred"],
            table["observed"],
            "o-",
            ms=4,
            lw=1.2,
            label=labels.get(col, col),
            color=COLORS.get(label_to_color[col]),
        )
    ax.set_xlabel("Forecast probability of >= 1 event")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Occurrence reliability ({horizon:.0f} d)")
    ax.legend(fontsize=7)

    ax = axes[1]
    for col in models:
        if col not in sub.columns:
            continue
        probs = np.clip(1.0 - np.exp(-np.maximum(sub[col].values, 0)), 1e-6, 1 - 1e-6)
        precision, recall, _ = precision_recall_curve(sub["y_occur"].values, probs)
        base = float(sub["y_occur"].mean())
        ax.plot(
            recall,
            precision,
            lw=1.4,
            label=f"{labels.get(col, col)}",
            color=COLORS.get(label_to_color[col]),
        )
        ax.axhline(base, color="k", ls=":", lw=0.8)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall ({horizon:.0f} d; dotted = prevalence)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, out_dir, "03_calibration_pr.png")


def fig_csep_tests(csep: pd.DataFrame, out_dir: Path):
    if csep.empty:
        return
    models = [m for m in COLORS if m in set(csep["model"])]
    horizons = sorted(csep["horizon_days"].unique())
    panels = [
        (
            "N-test: min(delta1, delta2) > 0.025",
            lambda r: min(r["N_delta1"], r["N_delta2"]),
            lambda r: min(r["N_delta1"], r["N_delta2"]) > 0.025,
        ),
        (
            "L-test: gamma > 0.05",
            lambda r: r["L_gamma"],
            lambda r: r["L_gamma"] > 0.05,
        ),
        (
            "CL-test: gamma > 0.05",
            lambda r: r["CL_gamma"],
            lambda r: r["CL_gamma"] > 0.05,
        ),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(12, max(4.2, 0.42 * len(models) + 1.6))
    )
    pass_cmap = ListedColormap(["#d62728", "#2ca02c"])
    for ax, (title, stat_func, pass_func) in zip(axes, panels):
        mat = np.full((len(models), len(horizons)), np.nan)
        passed = np.full((len(models), len(horizons)), np.nan)
        for i, model in enumerate(models):
            for j, horizon in enumerate(horizons):
                row = csep[
                    (csep["model"] == model)
                    & np.isclose(csep["horizon_days"], horizon)
                ]
                if len(row):
                    mat[i, j] = stat_func(row.iloc[0])
                    passed[i, j] = 1.0 if pass_func(row.iloc[0]) else 0.0
        ax.imshow(passed, cmap=pass_cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(models)):
            for j in range(len(horizons)):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white",
                        fontweight="bold",
                    )
        ax.set_xticks(range(len(horizons)))
        ax.set_xticklabels([f"{h:.0f} d" for h in horizons])
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([SHORT.get(m, m) for m in models])
        ax.set_title(title)
        ax.grid(False)
    handles = [
        Patch(facecolor="#2ca02c", label="pass"),
        Patch(facecolor="#d62728", label="reject"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("CSEP consistency tests (cell text = test statistic)", y=1.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    savefig(fig, out_dir, "04_csep_tests.png")


def fig_information_gain(test: pd.DataFrame, out_dir: Path):
    if test.empty or "pred_etas" not in test.columns:
        return
    horizons = sorted(test["horizon_days"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.3 * len(horizons), 3.8))
    if len(horizons) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, horizons):
        sub = test[np.isclose(test["horizon_days"], horizon)].copy()
        sub["mainshock_time"] = pd.to_datetime(sub["mainshock_time"], utc=True)
        sub = sub.sort_values(["mainshock_time", "seq_id"])
        y = sub["y_count"].values.astype(float)
        ll_pois = poisson.logpmf(y, np.maximum(sub["pred_poisson"].values, 1e-9))
        ll_etas = poisson.logpmf(y, np.maximum(sub["pred_etas"].values, 1e-9))
        ll_hyb = poisson.logpmf(y, np.maximum(sub["pred_hybrid"].values, 1e-9))
        n = np.arange(1, len(sub) + 1)
        ax.plot(n, np.cumsum(ll_hyb - ll_etas) / n, lw=1.5, color="#d62728", label="Hybrid vs ETAS")
        ax.plot(n, np.cumsum(ll_etas - ll_pois) / n, lw=1.5, color="#1f77b4", label="ETAS vs Poisson")
        ax.plot(n, np.cumsum(ll_hyb - ll_pois) / n, lw=1.5, color="#2ca02c", label="Hybrid vs Poisson")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Test sequences in chronological order")
        ax.set_ylabel("Cumulative IG per event (nats)")
        ax.set_title(f"{horizon:.0f}-day target")
        ax.legend(fontsize=7)
    fig.suptitle("Cumulative information gain, ordered by mainshock time", y=1.02)
    fig.tight_layout()
    savefig(fig, out_dir, "05_information_gain.png")


def fig_spatial_skill(spatial: pd.DataFrame, out_dir: Path):
    if spatial.empty:
        return
    horizons = sorted(spatial["horizon_days"].unique())
    models = [m for m in ["KDE early aftershocks", "Power-law kernel", "Uniform grid"] if m in set(spatial["spatial_model"])]
    colors = ["#d62728", "#1f77b4", "#9e9e9e"]
    x = np.arange(len(horizons))
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    specs = [
        ("mean_Spatial_LL", "Spatial log-likelihood (higher better)"),
        ("mean_Spatial_PR_AUC", "PR-AUC (higher better)"),
        ("mean_Molchan_Area", "Molchan area (lower better)"),
    ]
    for ax, (col, title) in zip(axes, specs):
        for i, (model, color) in enumerate(zip(models, colors)):
            sub = spatial[spatial["spatial_model"] == model].sort_values("horizon_days")
            ax.bar(
                x + (i - (len(models) - 1) / 2) * width,
                sub[col].values,
                width,
                color=color,
                label=model,
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:.0f} d" for h in horizons])
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.suptitle("Spatial forecast skill on test sequences", y=1.02)
    fig.tight_layout()
    savefig(fig, out_dir, "06_spatial_skill.png")


def fig_magnitude(magnitude: pd.DataFrame, params: dict, out_dir: Path):
    if magnitude.empty:
        return
    if "split" in magnitude.columns:
        magnitude = magnitude[magnitude["split"] == "test"].copy()
    horizon = float(magnitude["horizon_days"].max())
    sub = magnitude[np.isclose(magnitude["horizon_days"], horizon)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    ax = axes[0]
    for model, color in [("gr_global", "#1f77b4"), ("gr_local", "#d62728")]:
        s = sub[sub["model"] == model]
        if s.empty:
            continue
        obs = s.groupby("m_bin")["obs_count"].sum()
        pred = s.groupby("m_bin")["pred_count"].sum()
        ax.step(obs.index, obs.values, where="mid", color=color, lw=1.2, label=f"Observed ({model})")
        ax.plot(pred.index, pred.values, color=color, ls="--", lw=1.2, label=f"Predicted ({model})")
    ax.set_yscale("log")
    ax.set_xlabel("Magnitude bin")
    ax.set_ylabel("Count")
    ax.set_title(f"GR magnitude distribution ({horizon:.0f} d)")
    ax.legend(fontsize=7)

    ax = axes[1]
    b = params.get("b_global", np.nan)
    ci = params.get("b_global_ci", [np.nan, np.nan])
    if np.isfinite(b) and np.isfinite(ci[0]) and np.isfinite(ci[1]):
        ax.errorbar(
            [0],
            [b],
            yerr=[[b - ci[0]], [ci[1] - b]],
            fmt="o",
            color="#1f77b4",
            capsize=6,
            ms=7,
        )
    ax.axhline(0.9, color="k", ls=":", lw=1)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks([])
    ax.set_ylabel("Aki-Utsu b-value")
    if np.isfinite(b) and np.isfinite(ci[0]) and np.isfinite(ci[1]):
        ax.set_title(f"Training b = {b:.3f} (95% CI {ci[0]:.3f}-{ci[1]:.3f})")
    else:
        ax.set_title("Training b-value")
    fig.tight_layout()
    savefig(fig, out_dir, "07_magnitude_gr.png")


def fig_feature_importance(params: dict, out_dir: Path):
    imp = params.get("feature_importance", {}).get("hybrid", {})
    if not imp:
        imp = params.get("feature_importance", {}).get("count", {})
    if not imp:
        return
    items = sorted(imp.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ") for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7, max(3.0, 0.32 * len(items))))
    ax.barh(labels, values, color="#d62728", alpha=0.85)
    ax.set_xlabel("Gain importance in the stacked hybrid model")
    ax.set_title("Stacked hybrid feature importance")
    fig.tight_layout()
    savefig(fig, out_dir, "08_feature_importance.png")


def fig_mc_diagnostics(mc_t: pd.DataFrame, mc_table: pd.DataFrame, mc: float, out_dir: Path):
    if mc_t.empty and mc_table.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    ax = axes[0]
    if not mc_t.empty:
        top = mc_t.sort_values("main_mag", ascending=False)["seq_id"].drop_duplicates().head(6)
        for sid in top:
            s = mc_t[(mc_t["seq_id"] == sid) & mc_t["mc"].notna()]
            if s.empty:
                continue
            ax.plot(
                s["t_start_days"],
                s["mc"],
                "o-",
                ms=4,
                lw=1.2,
                label=f"seq {sid} (M{s['main_mag'].iloc[0]:.1f})",
            )
        if not mc_t.empty:
            ax.axhline(mc, color="k", ls="--", lw=1, label=f"global Mc={mc:.2f}")
        ax.set_xscale("log")
        ax.set_xlabel("Days after mainshock")
        ax.set_ylabel("Local MAXC+0.2 Mc")
        ax.set_title("Mc(t) after large mainshocks")
        ax.legend(fontsize=6)
    else:
        ax.axis("off")

    ax = axes[1]
    if not mc_table.empty and "R" in mc_table.columns:
        ax.plot(mc_table["mc"], mc_table["R"], "o-", ms=4, color="#1f77b4")
        ax.axhline(0.90, color="k", ls=":", lw=1, label="R = 0.90")
        ax.axvline(mc, color="#d62728", ls="--", lw=1, label=f"selected Mc={mc:.2f}")
        ax.set_xlabel("Candidate Mc")
        ax.set_ylabel("Goodness-of-fit R = 1 - KS")
        ax.set_title("MLE/GOF Mc cross-check")
        ax.legend(fontsize=7)
    else:
        ax.axis("off")
    fig.tight_layout()
    savefig(fig, out_dir, "09_mc_diagnostics.png")


def fig_aftershock_decay(sequences: pd.DataFrame, params: dict, mc: float, out_dir: Path):
    if sequences.empty:
        return
    test_ids = sequences.loc[sequences["split"] == "test", "seq_id"].unique()
    seq = sequences[sequences["seq_id"].isin(test_ids)].copy()
    seq["time"] = pd.to_datetime(seq["time"], utc=True)
    if seq.empty:
        return

    times_all = []
    main_mags = []
    triggers = []
    for sid, grp in seq.groupby("seq_id"):
        grp = grp.sort_values("time")
        ms = grp[grp["is_mainshock"]]
        if ms.empty:
            continue
        t0 = pd.Timestamp(ms.iloc[0]["time"])
        dt = (grp["time"] - t0).dt.total_seconds() / 86400.0
        times_all.append(dt[(dt > 1.0) & (dt <= 7.0)].values)
        main_mags.append(float(ms.iloc[0]["mag"]))
        triggers.append(
            (
                dt[(dt >= 0.0) & (dt <= 1.0)].values,
                grp.loc[(dt >= 0.0) & (dt <= 1.0), "mag"].values,
            )
        )
    if not times_all:
        return

    edges = np.linspace(1.0, 7.0, 25)
    centers = (edges[:-1] + edges[1:]) / 2.0
    width = np.diff(edges)
    n_seq = len(times_all)
    all_times = np.concatenate(times_all) if times_all else np.array([])
    emp = np.histogram(all_times, bins=edges)[0].astype(float)
    emp_rate = emp / n_seq / width

    rj = params.get("rj_fitted", {})
    a, b, c, p = rj.get("a", -1.67), rj.get("b", 1.0), rj.get("c", 0.05), rj.get("p", 1.08)
    eta = params.get("etas", {})
    omori = np.zeros_like(centers)
    etas = np.zeros_like(centers)
    for mm, (tr_t, tr_m) in zip(main_mags, triggers):
        k = 10.0 ** (a + b * (mm - mc))
        omori += k / (centers + c) ** p
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            f_hi = etas_expected_count(1.0, hi, tr_t, tr_m, eta.get("mu", 0.01), eta.get("K", 0.1), eta.get("alpha", 1.0), eta.get("c", 0.05), eta.get("p", 1.1), mc)
            f_lo = etas_expected_count(1.0, lo, tr_t, tr_m, eta.get("mu", 0.01), eta.get("K", 0.1), eta.get("alpha", 1.0), eta.get("c", 0.05), eta.get("p", 1.1), mc)
            etas[i] += max(f_hi - f_lo, 0.0)
    omori = omori / n_seq
    etas = etas / n_seq / width

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.step(edges[:-1], emp_rate, where="post", color="k", lw=1.2, label="Observed (test)")
    ax.plot(centers, omori, color="#ff7f0e", lw=1.6, label="Omori/RJ MLE")
    ax.plot(centers, etas, color="#1f77b4", lw=1.6, label="ETAS MLE")
    ax.set_yscale("log")
    ax.set_xlabel("Days after mainshock")
    ax.set_ylabel("Events per sequence per day (M >= Mc)")
    ax.set_title("Stacked aftershock decay, target window")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, out_dir, "10_aftershock_decay.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="outputs/plots")
    parser.add_argument("--horizons", type=str, default="2,3,7")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def read(name):
        path = data_dir / name
        if path.exists():
            return pd.read_csv(path)
        print(f"Missing {path}; skipping related panels.")
        return pd.DataFrame()

    summary = read("evaluation_summary.csv")
    csep = read("evaluation_csep.csv")
    spatial = read("evaluation_spatial.csv")
    magnitude = read("magnitude_predictions.csv")
    test = read("test_predictions.csv")
    sequences = read("sequences.csv")
    mc_t = read("mc_t.csv")
    mc_table = read("mc_candidates.csv")

    params = {}
    params_path = data_dir / "model_params.json"
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            params = json.load(f)
    mc = float(params.get("mc", 2.5))

    fig_model_comparison(summary, out_dir)
    fig_observed_vs_predicted(test, out_dir)
    fig_calibration_pr(test, out_dir)
    fig_csep_tests(csep, out_dir)
    fig_information_gain(test, out_dir)
    fig_spatial_skill(spatial, out_dir)
    fig_magnitude(magnitude, params, out_dir)
    fig_feature_importance(params, out_dir)
    fig_mc_diagnostics(mc_t, mc_table, mc, out_dir)
    fig_aftershock_decay(sequences, params, mc, out_dir)

    print(f"\nAll figures written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
