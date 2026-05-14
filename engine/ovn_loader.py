"""ETH / OVN session loader.

Reads the 1-minute OHLCV parquet files fetched via Databento GLBX.MDP3 and
produces ``OvnSession`` objects keyed by RTH session date.

ETH window per spec: ``18:00 ET (D-1) -> 09:30 ET (D)``.

CME ES (Globex) trades 23h/day with a brief 17:00-18:00 ET daily halt, so
the ETH window always has data.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Iterable

import pandas as pd

from engine.constants import (
    OVN_WINDOW_END,
    OVN_WINDOW_START,
    RTH_TIMEZONE,
)
from engine.key_levels import OvnSession


def load_eth_1m_data(eth_root: str | Path) -> pd.DataFrame:
    """Load all ETH 1-minute OHLCV parquet files into a single DataFrame.

    The expected layout is ``<eth_root>/eth_1m_<year>.parquet``.
    """
    root = Path(eth_root)
    files = sorted(root.glob("eth_1m_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No ETH parquet files in {root}")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("ts_event").reset_index(drop=True)
    # Compute ET timestamps for window slicing.
    df["ts_et"] = df["ts_event"].dt.tz_convert(RTH_TIMEZONE)
    return df


def build_ovn_sessions(
    eth_df: pd.DataFrame,
    rth_dates: Iterable[_dt.date],
) -> dict[_dt.date, OvnSession]:
    """For each RTH ``session_date`` D, slice ETH bars where::

        OVN_WINDOW_START_ET (D-1) <= ts_et < OVN_WINDOW_END_ET (D)

    and return ``OvnSession(session_date=D, high=max, low=min)``.

    Sessions with no ETH bars in window get no entry in the result dict
    (caller treats missing entries as ``ovn=None``).
    """
    out: dict[_dt.date, OvnSession] = {}
    rth_set = sorted(set(rth_dates))
    if not rth_set:
        return out

    # Index by ET date+time for fast slicing.
    et = eth_df.set_index("ts_et").sort_index()
    high_s = et["high"]
    low_s = et["low"]

    for d in rth_set:
        prev = d - _dt.timedelta(days=1)
        start = pd.Timestamp.combine(prev, OVN_WINDOW_START).tz_localize(RTH_TIMEZONE)
        end = pd.Timestamp.combine(d, OVN_WINDOW_END).tz_localize(RTH_TIMEZONE)
        # `start` is inclusive (>=), `end` is exclusive (<).  We use loc with a
        # closed-on-the-left slice via boolean mask.
        window_hi = high_s.loc[(high_s.index >= start) & (high_s.index < end)]
        window_lo = low_s.loc[(low_s.index >= start) & (low_s.index < end)]
        if window_hi.empty:
            continue
        out[d] = OvnSession(
            session_date=d,
            high=float(window_hi.max()),
            low=float(window_lo.min()),
        )
    return out


def build_ovn_sessions_from_root(
    eth_root: str | Path,
    rth_dates: Iterable[_dt.date],
) -> dict[_dt.date, OvnSession]:
    """Convenience: load + slice in one call."""
    df = load_eth_1m_data(eth_root)
    return build_ovn_sessions(df, rth_dates)
