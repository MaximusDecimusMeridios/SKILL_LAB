"""
02_identify_sequences.py
------------------------
1. Estimate completeness magnitude Mc with MAXC+0.2 and an MLE/GOF
   cross-check.
2. Build an Mc(t) diagnostic after large mainshocks.
3. Identify independent mainshock-aftershock sequences with
   Gardner-Knopoff space-time windows, keeping ALL M >= 4.5 mainshocks
   (including those with zero or few aftershocks).
4. Apply a strict chronological 70/15/15 split by sequence with a
   7-day embargo between splits.

Usage:
    python 02_identify_sequences.py --catalog data/california_catalog.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from seismo_utils import (
    estimate_b_value,
    estimate_mc_maxc,
    estimate_mc_maxc_ci,
    estimate_mc_mle_gof,
    gk_distance_km,
    gk_time_days,
    haversine_km,
)


def estimate_catalog_mc(catalog: pd.DataFrame, mc_override=None, max_mc: float = 3.5):
    """Estimate Mc and return a metadata dictionary."""
    mags = catalog["mag"].dropna().values.astype(float)
    if mags.size < 50:
        raise ValueError("Catalog is too small to estimate Mc reliably.")

    mc_maxc = estimate_mc_maxc(mags, bin_width=0.1, correction=0.2)
    if not np.isfinite(mc_maxc):
        mc_maxc = 2.5
    mc_ci = estimate_mc_maxc_ci(mags, bin_width=0.1, correction=0.2, n_boot=300)
    mc_mle, b_mle, r_mle, mc_table = estimate_mc_mle_gof(
        mags, bin_width=0.1, min_events=50, gof_threshold=0.90
    )

    mc_final = max(mc_maxc, 2.5)
    if np.isfinite(mc_mle) and mc_mle > mc_final + 0.2:
        mc_final = mc_mle
    if not np.isfinite(mc_final):
        mc_final = 2.5
    mc_final = min(mc_final, max_mc)

    if mc_override is not None:
        mc_final = float(mc_override)

    return {
        "mc": float(mc_final),
        "mc_maxc": float(mc_maxc),
        "mc_ci_low": float(mc_ci[0]),
        "mc_ci_high": float(mc_ci[1]),
        "mc_mle": float(mc_mle),
        "mc_mle_b": float(b_mle),
        "mc_mle_R": float(r_mle),
        "mc_table": mc_table,
    }


def extract_sequences(
    df: pd.DataFrame,
    min_mainshock_mag: float = 4.5,
    min_events: int = 1,
) -> pd.DataFrame:
    """Gardner-Knopoff declustering; keeps every qualifying mainshock."""
    df = df.sort_values("time").reset_index(drop=True).copy()
    df["seq_id"] = -1
    df["is_mainshock"] = False
    df["rel_days"] = np.nan
    df["dist_km"] = np.nan

    candidates = df[df["mag"] >= min_mainshock_mag].sort_values(
        ["mag", "time"], ascending=[False, True]
    )
    seq_counter = 0

    for idx, row in candidates.iterrows():
        if df.at[idx, "seq_id"] != -1:
            continue

        t0 = row["time"]
        max_days = float(gk_time_days(row["mag"]))
        max_km = float(gk_distance_km(row["mag"]))

        time_diff_days = (df["time"] - t0).dt.total_seconds() / 86400.0
        in_time = (time_diff_days >= 0.0) & (time_diff_days <= max_days)
        sub_idx = df.index[in_time & (df["seq_id"] == -1)]

        if len(sub_idx) == 0:
            continue

        dists = haversine_km(
            row["latitude"],
            row["longitude"],
            df.loc[sub_idx, "latitude"],
            df.loc[sub_idx, "longitude"],
        )
        matched = sub_idx[dists <= max_km]

        if len(matched) >= min_events:
            df.loc[matched, "seq_id"] = seq_counter
            df.loc[matched, "rel_days"] = time_diff_days.loc[matched]
            df.loc[matched, "dist_km"] = dists[dists <= max_km]
            df.at[idx, "is_mainshock"] = True
            seq_counter += 1

    return df[df["seq_id"] != -1].copy()


def build_sequence_summary(seq_df: pd.DataFrame, mc: float, b_global: float) -> pd.DataFrame:
    """One row per sequence with mainshock metadata and target-window counts."""
    rows = []
    for sid, grp in seq_df.groupby("seq_id", sort=False):
        grp = grp.sort_values("time")
        ms_rows = grp[grp["is_mainshock"]]
        if ms_rows.empty:
            continue
        ms = ms_rows.iloc[0]
        ms_time = pd.Timestamp(ms["time"])
        dt = (grp["time"] - ms_time).dt.total_seconds() / 86400.0
        target7 = grp[(dt > 1.0) & (dt <= 7.0)]

        rows.append(
            {
                "seq_id": int(sid),
                "split": ms.get("split", "train"),
                "main_time": ms_time,
                "main_mag": float(ms["mag"]),
                "main_lat": float(ms["latitude"]),
                "main_lon": float(ms["longitude"]),
                "main_depth": float(ms["depth"]) if pd.notna(ms["depth"]) else 10.0,
                "n_events_total": int(len(grp)),
                "n_early_1d": int(((dt > 0.0) & (dt <= 1.0)).sum()),
                "n_target_2d": int(((dt > 1.0) & (dt <= 2.0)).sum()),
                "n_target_3d": int(((dt > 1.0) & (dt <= 3.0)).sum()),
                "n_target_7d": int(((dt > 1.0) & (dt <= 7.0)).sum()),
                "n_m4_target_7d": int((target7["mag"] >= 4.0).sum()),
                "n_m5_target_7d": int((target7["mag"] >= 5.0).sum()),
                "max_target_mag_7d": float(target7["mag"].max()) if len(target7) else np.nan,
                "mc": float(mc),
                "b_global": float(b_global),
            }
        )
    return pd.DataFrame(rows)


def choose_split_indices(times: pd.Series, embargo_days: float = 7.0):
    """Choose chronological split cut points with an embargo between splits."""
    times = pd.to_datetime(pd.Series(times), utc=True).sort_values().reset_index(drop=True)
    n = len(times)
    if n < 6:
        n_train = max(1, int(0.60 * n))
        n_val = max(1, int(0.20 * n))
        return n_train, min(n - 1, n_train + n_val)

    target_train = int(0.70 * n)
    target_val = int(0.85 * n)
    search = max(5, int(0.10 * n))

    def best_cut(target: int, lo: int, hi: int) -> int:
        lo = max(lo, 1)
        hi = min(hi, n - 1)
        if lo > hi:
            return min(max(target, 1), n - 1)

        best_i = min(max(target, lo), hi)
        best_score = None
        for i in range(max(lo, target - search), min(hi, target + search) + 1):
            gap = (times.iloc[i] - times.iloc[i - 1]).total_seconds() / 86400.0
            score = (1 if gap >= embargo_days else 0, -abs(i - target), gap)
            if best_score is None or score > best_score:
                best_score = score
                best_i = i
        return best_i

    train_end = best_cut(target_train, 1, n - 2)
    val_end = best_cut(target_val, train_end + 1, n - 1)
    return train_end, val_end


def assign_splits(summary: pd.DataFrame, embargo_days: float = 7.0):
    """Assign train/val/test labels by mainshock time."""
    summary = summary.sort_values("main_time").reset_index(drop=True).copy()
    train_end, val_end = choose_split_indices(summary["main_time"], embargo_days)

    splits = []
    for i in range(len(summary)):
        if i < train_end:
            splits.append("train")
        elif i < val_end:
            splits.append("val")
        else:
            splits.append("test")
    summary["split"] = splits
    return summary, train_end, val_end


def build_mc_t_diagnostic(
    catalog: pd.DataFrame,
    summary: pd.DataFrame,
    mc_final: float,
    radius_km: float = 50.0,
):
    """Estimate MAXC+0.2 in time bins after each large mainshock."""
    bins = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 7.0), (7.0, 14.0), (14.0, 30.0)]
    cat = catalog.sort_values("time")
    cat_times = cat["time"].values.astype("datetime64[ns]")
    cat_lats = cat["latitude"].values.astype(float)
    cat_lons = cat["longitude"].values.astype(float)
    cat_mags = cat["mag"].values.astype(float)

    rows = []
    for _, ms in summary.iterrows():
        if ms["main_mag"] < 4.5:
            continue
        t0 = pd.Timestamp(ms["main_time"])
        if t0.tzinfo is not None:
            t0 = t0.tz_convert("UTC").tz_localize(None)
        t0_64 = np.datetime64(t0)
        d0 = haversine_km(ms["main_lat"], ms["main_lon"], cat_lats, cat_lons)
        near = d0 <= radius_km
        for lo, hi in bins:
            t_lo = t0_64 + np.timedelta64(int(lo * 86400), "s")
            t_hi = t0_64 + np.timedelta64(int(hi * 86400), "s")
            mask = near & (cat_times >= t_lo) & (cat_times < t_hi)
            mags = cat_mags[mask]
            if mags.size >= 30:
                mc_bin = estimate_mc_maxc(mags, bin_width=0.1, correction=0.2)
            else:
                mc_bin = np.nan
            rows.append(
                {
                    "seq_id": int(ms["seq_id"]),
                    "main_mag": float(ms["main_mag"]),
                    "t_start_days": lo,
                    "t_end_days": hi,
                    "n_events": int(mags.size),
                    "mc": mc_bin,
                    "mc_global": float(mc_final),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=str, default="data/california_catalog.csv")
    parser.add_argument("--min-mainshock", type=float, default=4.5)
    parser.add_argument("--min-events", type=int, default=1)
    parser.add_argument("--embargo-days", type=float, default=7.0)
    parser.add_argument("--max-mc", type=float, default=3.5)
    parser.add_argument("--mc-override", type=float, default=None)
    parser.add_argument("--out", type=str, default="data/sequences.csv")
    parser.add_argument("--summary-out", type=str, default="data/sequence_summary.csv")
    parser.add_argument("--metadata-out", type=str, default="data/catalog_metadata.json")
    args, _ = parser.parse_known_args()

    catalog = pd.read_csv(args.catalog)
    catalog["time"] = pd.to_datetime(catalog["time"], utc=True, errors="coerce")
    catalog = catalog.dropna(subset=["time", "latitude", "longitude", "mag"]).copy()

    print(f"Loaded {len(catalog):,} events from {args.catalog}")
    mc_info = estimate_catalog_mc(
        catalog, mc_override=args.mc_override, max_mc=args.max_mc
    )
    mc = mc_info["mc"]
    print(
        f"Mc: MAXC+0.2={mc_info['mc_maxc']:.2f} "
        f"(95% CI {mc_info['mc_ci_low']:.2f}-{mc_info['mc_ci_high']:.2f}), "
        f"MLE/GOF={mc_info['mc_mle']:.2f} (R={mc_info['mc_mle_R']:.3f}) "
        f"-> using Mc={mc:.2f}"
    )

    modeling = catalog[catalog["mag"] >= mc].copy()
    print(f"Modeling catalog (M >= {mc:.2f}): {len(modeling):,} events")

    seq_df = extract_sequences(
        modeling,
        min_mainshock_mag=args.min_mainshock,
        min_events=args.min_events,
    )
    if seq_df.empty:
        raise RuntimeError("No sequences matched the criteria. Lower --min-mainshock.")

    b_global = estimate_b_value(modeling["mag"].values, mc=mc)
    if not np.isfinite(b_global):
        b_global = 1.0
    print(f"Global Aki-Utsu b-value: {b_global:.3f}")

    summary = build_sequence_summary(seq_df, mc=mc, b_global=b_global)
    summary, train_end, val_end = assign_splits(summary, embargo_days=args.embargo_days)

    split_map = summary.set_index("seq_id")["split"].to_dict()
    seq_df["split"] = seq_df["seq_id"].map(split_map)
    seq_df["mainshock_time"] = seq_df["seq_id"].map(
        summary.set_index("seq_id")["main_time"]
    )

    # Mc(t) diagnostic
    mc_t = build_mc_t_diagnostic(catalog, summary, mc)
    mc_t_path = Path(args.metadata_out).parent / "mc_t.csv"
    mc_t.to_csv(mc_t_path, index=False)
    print(f"Mc(t) diagnostic: {mc_t_path}")

    # Persist
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seq_df.to_csv(out_path, index=False)

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog": str(args.catalog),
        "n_catalog": int(len(catalog)),
        "n_modeling": int(len(modeling)),
        "mc": float(mc),
        "mc_maxc": float(mc_info["mc_maxc"]),
        "mc_ci_low": float(mc_info["mc_ci_low"]),
        "mc_ci_high": float(mc_info["mc_ci_high"]),
        "mc_mle": float(mc_info["mc_mle"]),
        "mc_mle_b": float(mc_info["mc_mle_b"]),
        "mc_mle_R": float(mc_info["mc_mle_R"]),
        "b_global": float(b_global),
        "min_mainshock_mag": float(args.min_mainshock),
        "min_events": int(args.min_events),
        "embargo_days": float(args.embargo_days),
        "horizons_days": [2.0, 3.0, 7.0],
        "early_window_days": 1.0,
        "n_sequences": int(summary["seq_id"].nunique()),
        "splits": {
            "train": int((summary["split"] == "train").sum()),
            "val": int((summary["split"] == "val").sum()),
            "test": int((summary["split"] == "test").sum()),
        },
        "events_per_split": {
            s: int((seq_df["split"] == s).sum()) for s in ["train", "val", "test"]
        },
        "date_range": {
            "first": str(catalog["time"].min()),
            "last": str(catalog["time"].max()),
        },
        "split_cut_indices": {"train_end": int(train_end), "val_end": int(val_end)},
    }
    metadata_path = Path(args.metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    mc_info["mc_table"].to_csv(metadata_path.parent / "mc_candidates.csv", index=False)

    print(f"\nExtracted {summary['seq_id'].nunique()} sequences ({len(seq_df):,} events)")
    print(summary.groupby("split").agg(sequences=("seq_id", "nunique"), events=("n_events_total", "sum")))
    print(f"\nSequences: {out_path}")
    print(f"Summary:   {summary_path}")
    print(f"Metadata:  {metadata_path}")


if __name__ == "__main__":
    main()
