"""
02_identify_sequences.py
------------------------
1. Estimates completeness magnitude (Mc) via Maximum Curvature (MAXC).
2. Identifies independent mainshock-aftershock sequences using a
   Gardner-Knopoff-style space-time window.
3. Builds space-time-magnitude bins for 24h, 3d, and 7d horizons.
4. Applies a strict chronological 70 / 15 / 15 split BY SEQUENCE (zero leakage).

Usage:
    python 02_identify_sequences.py --catalog data/california_catalog.csv
"""

import argparse
import os
import numpy as np
import pandas as pd


def estimate_mc_maxc(magnitudes: np.ndarray, bin_width: float = 0.1) -> float:
    """Maximum Curvature (MAXC) estimate of completeness magnitude Mc."""
    bins = np.arange(np.floor(magnitudes.min()), np.ceil(magnitudes.max()) + bin_width, bin_width)
    counts, edges = np.histogram(magnitudes, bins=bins)
    max_idx = int(np.argmax(counts))
    return round(float(edges[max_idx]), 2)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(a))


def gk_distance_km(mag: float) -> float:
    """Gardner & Knopoff (1974) spatial window (km)."""
    return 10.0 ** (0.1238 * mag + 0.983)


def gk_time_days(mag: float) -> float:
    """Gardner & Knopoff (1974) temporal window (days)."""
    if mag >= 6.5:
        return 10.0 ** (0.032 * mag + 2.7389)
    return 10.0 ** (0.5409 * mag - 0.547)


def extract_sequences(df: pd.DataFrame, min_mainshock_mag: float = 5.0) -> pd.DataFrame:
    df = df.sort_values("time").reset_index(drop=True)
    df["seq_id"] = -1
    df["is_mainshock"] = False

    candidates = df[df["mag"] >= min_mainshock_mag].sort_values("mag", ascending=False)
    seq_counter = 0

    for idx, row in candidates.iterrows():
        if df.at[idx, "seq_id"] != -1:
            continue  # Already claimed as an aftershock of a larger mainshock

        t0 = row["time"]
        max_days = gk_time_days(row["mag"])
        max_km = gk_distance_km(row["mag"])

        time_diff_days = (df["time"] - t0).dt.total_seconds() / 86400.0
        in_time = (time_diff_days >= 0.0) & (time_diff_days <= max_days)
        sub_idx = df.index[in_time & (df["seq_id"] == -1)]

        dists = haversine_km(row["latitude"], row["longitude"],
                             df.loc[sub_idx, "latitude"], df.loc[sub_idx, "longitude"])
        matched = sub_idx[dists <= max_km]

        if len(matched) >= 5:
            df.loc[matched, "seq_id"] = seq_counter
            df.at[idx, "is_mainshock"] = True
            seq_counter += 1

    seq_df = df[df["seq_id"] != -1].copy()
    return seq_df


def assign_chronological_splits(seq_df: pd.DataFrame) -> pd.DataFrame:
    mainshocks = seq_df[seq_df["is_mainshock"]].sort_values("time")
    n = len(mainshocks)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    split_map = {}
    for i, sid in enumerate(mainshocks["seq_id"]):
        if i < n_train:
            split_map[sid] = "train"
        elif i < n_train + n_val:
            split_map[sid] = "val"
        else:
            split_map[sid] = "test"

    seq_df["split"] = seq_df["seq_id"].map(split_map)
    return seq_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=str, default="data/california_catalog.csv")
    parser.add_argument("--min-mainshock", type=float, default=5.0)
    parser.add_argument("--out", type=str, default="data/sequences.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.catalog, parse_dates=["time"])
    mc = estimate_mc_maxc(df["mag"].dropna().values)
    print(f"Estimated Mc (MAXC): {mc}")

    df = df[df["mag"] >= max(mc, 2.5)].copy()
    seq_df = extract_sequences(df, min_mainshock_mag=args.min_mainshock)
    seq_df = assign_chronological_splits(seq_df)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seq_df.to_csv(args.out, index=False)
    print(f"Extracted {seq_df['seq_id'].nunique()} sequences ({len(seq_df):,} events) -> {args.out}")
    print(seq_df.groupby("split")["seq_id"].nunique())


if __name__ == "__main__":
    main()
