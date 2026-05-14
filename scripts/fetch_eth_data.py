"""Fetch ETH (overnight) ES session data via Databento GLBX.MDP3.

We use the 1-minute OHLCV schema because:
  * It is free for the GLBX.MDP3 subscription.
  * For OVN High/Low + sweep tracking the engine only needs per-session
    aggregates — minute granularity is more than enough.
  * It keeps the fetch under ~150 MB total instead of ~2 GB of raw TBBO.

Output: ``data/eth/eth_1m_<year>.parquet`` files.
"""

from __future__ import annotations

import os
from pathlib import Path

import databento as db
import pandas as pd


YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
DATA_OUT = Path("data/eth")


def fetch_year(client: db.Historical, year: int) -> pd.DataFrame:
    start = f"{year}-01-01"
    end = f"{year + 1}-01-01" if year != 2025 else "2025-05-13"
    print(f"Fetching {year}: {start} -> {end}")
    data = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        schema="ohlcv-1m",
        symbols=["ES.c.0"],
        stype_in="continuous",
        start=start,
        end=end,
    )
    df = data.to_df()
    df = df.reset_index()  # ts_event as a column
    print(f"  -> {len(df):,} rows")
    return df


def main() -> int:
    key = os.environ.get("api") or os.environ.get("DATABENTO_API_KEY")
    if not key:
        print("ERROR: set $api or $DATABENTO_API_KEY")
        return 1
    client = db.Historical(key=key)

    DATA_OUT.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        out = DATA_OUT / f"eth_1m_{year}.parquet"
        if out.exists():
            print(f"  [skip] {out} already exists")
            continue
        df = fetch_year(client, year)
        df.to_parquet(out, compression="zstd")
        print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
