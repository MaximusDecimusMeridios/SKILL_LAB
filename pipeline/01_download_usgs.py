import argparse
from io import StringIO
from pathlib import Path
import time
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Construct the URL cleanly so nothing strips the subdomain
USGS_URL = "https://" + "earthquake.usgs.gov/fdsnws/event/1/query"

CA_BOUNDS = {
    "minlatitude": 32.0,
    "maxlatitude": 42.0,
    "minlongitude": -125.0,
    "maxlongitude": -114.0,
}


def create_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def fetch_year(session: requests.Session, year: int, min_mag: float) -> pd.DataFrame:
    params = {
        "format": "csv",
        "starttime": f"{year}-01-01T00:00:00",
        "endtime": f"{year + 1}-01-01T00:00:00",
        "minmagnitude": min_mag,
        "eventtype": "earthquake",
        "orderby": "time-asc",
        **CA_BOUNDS,
    }
    resp = session.get(USGS_URL, params=params, timeout=60)
    resp.raise_for_status()
    if not resp.text.strip():
        return pd.DataFrame()
    return pd.read_csv(StringIO(resp.text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--min-mag", type=float, default=2.5)
    parser.add_argument("--out", type=str, default="data/california_catalog.csv")
    args, _ = parser.parse_known_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    session = create_session()
    frames = []

    for yr in range(args.start_year, args.end_year + 1):
        print(f"Downloading {yr} (M >= {args.min_mag})...")
        df_yr = fetch_year(session, yr, args.min_mag)
        if not df_yr.empty:
            frames.append(df_yr)
        time.sleep(0.5)

    if not frames:
        print("No events found for the specified parameters.")
        return

    catalog = pd.concat(frames, ignore_index=True)
    catalog["time"] = pd.to_datetime(catalog["time"], format="ISO8601", utc=True)
    catalog = (
        catalog.sort_values("time")
        .drop_duplicates(subset=["id"])
        .reset_index(drop=True)
    )

    keep_cols = ["id", "time", "latitude", "longitude", "depth", "mag", "magType", "place"]
    catalog = catalog[[c for c in keep_cols if c in catalog.columns]]

    catalog.to_csv(out_path, index=False)
    print(f"Saved {len(catalog):,} events to {out_path}")


if __name__ == "__main__":
    main()
