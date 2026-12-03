"""
01_download_usgs.py
-------------------
Downloads a dense-network earthquake catalog (California) from the
USGS ComCat FDSN Event Web Service in yearly chunks so we never hit
the 20,000-event per-query limit.

Usage:
    python 01_download_usgs.py --start-year 2000 --end-year 2024 --min-mag 2.5
"""

import argparse
import os
import time
import pandas as pd
import requests

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# California bounding box (dense ANSS / SCSN / NCSN network)
CA_BOUNDS = {
    "minlatitude": 32.0,
    "maxlatitude": 42.0,
    "minlongitude": -125.0,
    "maxlongitude": -114.0,
}


def fetch_year(year: int, min_mag: float) -> pd.DataFrame:
    params = {
        "format": "csv",
        "starttime": f"{year}-01-01T00:00:00",
        "endtime": f"{year}-12-31T23:59:59",
        "minmagnitude": min_mag,
        "orderby": "time-asc",
        **CA_BOUNDS,
    }
    resp = requests.get(USGS_URL, params=params, timeout=60)
    resp.raise_for_status()
    from io import StringIO
    df = pd.read_csv(StringIO(resp.text))
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--min-mag", type=float, default=2.5)
    parser.add_argument("--out", type=str, default="data/california_catalog.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frames = []
    for yr in range(args.start_year, args.end_year + 1):
        print(f"Downloading {yr} (M >= {args.min_mag})...")
        df_yr = fetch_year(yr, args.min_mag)
        frames.append(df_yr)
        time.sleep(0.5)

    catalog = pd.concat(frames, ignore_index=True)
    catalog["time"] = pd.to_datetime(catalog["time"], utc=True)
    catalog = catalog.sort_values("time").drop_duplicates(subset=["id"]).reset_index(drop=True)
    keep_cols = ["id", "time", "latitude", "longitude", "depth", "mag", "magType", "place"]
    catalog = catalog[[c for c in keep_cols if c in catalog.columns]]
    catalog.to_csv(args.out, index=False)
    print(f"Saved {len(catalog):,} events to {args.out}")


if __name__ == "__main__":
    main()
