"""
01_download_usgs.py
-------------------
Download a dense California earthquake catalog from the USGS ComCat
FDSN Event Web Service.

Key improvements over the original script:
  * Downloads M >= 2.0 so that Mc can be estimated below the modeling
    threshold of 2.5.
  * Splits the request into monthly chunks and paginates with ``offset``
    so no query ever hits the 20,000-event API limit.
  * Retries transient failures with exponential backoff and caches each
    monthly chunk, so a failed Colab run can resume.
  * Restricts the catalog to earthquakes and applies NaN-safe quality
    filters.

Usage:
    python 01_download_usgs.py --start-year 2000 --end-year 2024 --min-mag 2.0
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

CA_BOUNDS = {
    "minlatitude": 32.0,
    "maxlatitude": 42.0,
    "minlongitude": -125.0,
    "maxlongitude": -114.0,
}

KEEP_COLUMNS = [
    "id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "mag",
    "magType",
    "place",
    "nst",
    "gap",
    "dmin",
    "rms",
    "horizontalError",
    "depthError",
    "magError",
    "magNst",
    "status",
    "type",
]


def month_ranges(start_year: int, end_year: int):
    """Yield (start, end, label) for every calendar month in the range."""
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            start = f"{year:04d}-{month:02d}-01T00:00:00"
            if month == 12:
                end = f"{year + 1:04d}-01-01T00:00:00"
            else:
                end = f"{year:04d}-{month + 1:02d}-01T00:00:00"
            yield start, end, f"{year:04d}_{month:02d}"


def fetch_chunk(session: requests.Session, params: dict, retries: int = 3) -> pd.DataFrame:
    """Fetch one page of CSV results with retries."""
    last_error = None
    for attempt in range(retries):
        try:
            resp = session.get(USGS_URL, params=params, timeout=120)
            if resp.status_code in (204, 404):
                return pd.DataFrame()
            if resp.status_code != 200:
                raise RuntimeError(
                    f"USGS returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            text = resp.text.strip()
            if not text:
                return pd.DataFrame()
            return pd.read_csv(StringIO(text))
        except Exception as exc:  # noqa: BLE001 - retry any transient failure
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"USGS request failed after {retries} attempts: {last_error}")


def download_month(
    session: requests.Session,
    start: str,
    end: str,
    min_mag: float,
    raw_dir: Path,
    label: str,
    force: bool = False,
    review_status: str = "reviewed",
) -> pd.DataFrame:
    """Download one month, paginating if necessary, with a local cache."""
    cache_path = raw_dir / f"catalog_{label}.csv"
    if cache_path.exists() and not force:
        try:
            return pd.read_csv(cache_path)
        except Exception:
            pass  # fall through and re-download

    base_params = {
        "format": "csv",
        "starttime": start,
        "endtime": end,
        "minmagnitude": min_mag,
        "eventtype": "earthquake",
        "orderby": "time-asc",
        "limit": 20000,
        "nodata": 404,
        **CA_BOUNDS,
    }
    if review_status and review_status.lower() != "all":
        base_params["reviewstatus"] = review_status

    frames = []
    offset = 1
    while True:
        params = dict(base_params, offset=offset)
        chunk = fetch_chunk(session, params)
        if chunk.empty:
            break
        frames.append(chunk)
        if len(chunk) < int(base_params["limit"]):
            break
        offset += int(base_params["limit"])
        time.sleep(0.2)

    if not frames:
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True)

    raw_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(cache_path, index=False)
    return result


def _keep_with_nan(series: pd.Series, condition) -> pd.Series:
    """Keep rows where the quality field is missing or the condition holds."""
    return series.isna() | condition(series)


def apply_quality_filters(df: pd.DataFrame, args) -> pd.DataFrame:
    """NaN-safe quality filtering for a local-network catalog."""
    before = len(df)

    if "mag" not in df.columns:
        raise ValueError("Downloaded catalog has no 'mag' column.")

    df = df.dropna(subset=["time", "latitude", "longitude", "mag"]).copy()

    if "depth" in df.columns:
        df = df[df["depth"].isna() | ((df["depth"] >= -5.0) & (df["depth"] <= args.max_depth))]

    if args.mag_types:
        allowed = {m.strip().upper() for m in args.mag_types.split(",") if m.strip()}
        if "magType" in df.columns:
            df["magType"] = df["magType"].astype("string").str.strip().str.upper()
            df = df[df["magType"].isna() | df["magType"].isin(allowed)]

    if "nst" in df.columns:
        df = df[_keep_with_nan(df["nst"], lambda s: s >= args.min_nst)]
    if "rms" in df.columns:
        df = df[_keep_with_nan(df["rms"], lambda s: s <= args.max_rms)]
    if "horizontalError" in df.columns:
        df = df[_keep_with_nan(df["horizontalError"], lambda s: s <= args.max_horizontal_error)]
    if "depthError" in df.columns:
        df = df[_keep_with_nan(df["depthError"], lambda s: s <= args.max_depth_error)]
    if "magError" in df.columns:
        df = df[_keep_with_nan(df["magError"], lambda s: s <= args.max_mag_error)]
    if "magNst" in df.columns:
        df = df[_keep_with_nan(df["magNst"], lambda s: s >= args.min_mag_nst)]

    print(f"Quality filter: {before:,} -> {len(df):,} events")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download a California earthquake catalog from USGS ComCat."
    )
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--min-mag", type=float, default=2.0)
    parser.add_argument("--out", type=str, default="data/california_catalog.csv")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--force", action="store_true", help="Ignore cached monthly chunks.")
    parser.add_argument("--review-status", type=str, default="reviewed",
                        choices=["reviewed", "automatic", "all"])
    parser.add_argument("--mag-types", type=str, default="Ml,Mw,Md,Mc,Mh,Mb,Ms,M")
    parser.add_argument("--max-depth", type=float, default=70.0)
    parser.add_argument("--min-nst", type=float, default=0.0)
    parser.add_argument("--max-rms", type=float, default=1.5)
    parser.add_argument("--max-horizontal-error", type=float, default=20.0)
    parser.add_argument("--max-depth-error", type=float, default=50.0)
    parser.add_argument("--max-mag-error", type=float, default=0.5)
    parser.add_argument("--min-mag-nst", type=float, default=0.0)
    args, _ = parser.parse_known_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "aftershock-forecasting-guide/2.0"})

    frames = []
    total_months = 12 * (args.end_year - args.start_year + 1)
    for i, (start, end, label) in enumerate(
        month_ranges(args.start_year, args.end_year), start=1
    ):
        print(f"[{i:3d}/{total_months}] {label} ...", end=" ", flush=True)
        month_df = download_month(
            session,
            start,
            end,
            args.min_mag,
            raw_dir,
            label,
            force=args.force,
            review_status=args.review_status,
        )
        print(f"{len(month_df):,} events")
        if not month_df.empty:
            frames.append(month_df)
        time.sleep(0.2)

    if not frames:
        raise RuntimeError("No events downloaded. Check the date range and API status.")

    catalog = pd.concat(frames, ignore_index=True)
    catalog["time"] = pd.to_datetime(catalog["time"], utc=True, errors="coerce")
    catalog = catalog.dropna(subset=["time"])
    catalog = catalog.sort_values("time")
    if "id" in catalog.columns:
        catalog = catalog.drop_duplicates(subset=["id"], keep="first")
    catalog = catalog.reset_index(drop=True)

    n_raw = len(catalog)
    catalog = apply_quality_filters(catalog, args)
    catalog = catalog.sort_values("time").reset_index(drop=True)

    keep_cols = [c for c in KEEP_COLUMNS if c in catalog.columns]
    catalog = catalog[keep_cols]
    catalog.to_csv(out_path, index=False)

    metadata = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_year": args.start_year,
        "end_year": args.end_year,
        "min_magnitude": args.min_mag,
        "bbox": CA_BOUNDS,
        "eventtype": "earthquake",
        "review_status": args.review_status,
        "mag_types": args.mag_types,
        "quality_filters": {
            "max_depth": args.max_depth,
            "min_nst": args.min_nst,
            "max_rms": args.max_rms,
            "max_horizontal_error": args.max_horizontal_error,
            "max_depth_error": args.max_depth_error,
            "max_mag_error": args.max_mag_error,
            "min_mag_nst": args.min_mag_nst,
        },
        "n_raw": int(n_raw),
        "n_filtered": int(len(catalog)),
        "first_event": str(catalog["time"].min()) if len(catalog) else None,
        "last_event": str(catalog["time"].max()) if len(catalog) else None,
        "output": str(out_path),
    }
    metadata_path = out_path.parent / "download_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved {len(catalog):,} events to {out_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Date range: {metadata['first_event']} -> {metadata['last_event']}")


if __name__ == "__main__":
    main()
