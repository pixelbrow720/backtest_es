"""Tick-pure volume profile per RTH session: VAL / VAH / POC.

Per Section 1.3 of the spec we compute the profile from raw ticks (NOT from
minute/second resamples), use a 70% Value Area, and expose VAL / VAH / POC
plus the per-price histogram.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd
import pytz

from .constants import (
    RTH_END,
    RTH_START,
    TICKS_PER_POINT,
    VALUE_AREA_PCT,
)


_EASTERN = pytz.timezone("US/Eastern")


@dataclass(slots=True)
class VolumeProfile:
    """Volume profile statistics for a single trading session."""

    session_date: _dt.date
    poc: float
    vah: float
    val: float
    total_volume: int
    value_area_volume: int
    histogram: Mapping[float, int] = field(default_factory=dict)
    session_high: float = float("nan")
    session_low: float = float("nan")
    rth_open: float = float("nan")
    rth_close: float = float("nan")

    @property
    def value_area_pct(self) -> float:
        if self.total_volume == 0:
            return 0.0
        return self.value_area_volume / self.total_volume

    def contains(self, price: float) -> bool:
        return self.val <= price <= self.vah


def filter_rth(ticks: pd.DataFrame) -> pd.DataFrame:
    """Keep only ticks whose ts (ET) is inside the RTH window.

    The dataset shipped by the user only contains RTH hours, but we apply
    the filter defensively so that if extended-hours data is later mixed in
    the profile still respects 09:30 - 16:15 ET.
    """
    if ticks.empty:
        return ticks
    ts_et = ticks["ts"].dt.tz_convert(_EASTERN)
    mask = (ts_et.dt.time >= RTH_START) & (ts_et.dt.time < RTH_END)
    return ticks.loc[mask]


def compute_value_area(
    histogram: dict[int, int],
    value_area_pct: float = VALUE_AREA_PCT,
) -> tuple[int, int, int, int, int]:
    """Standard 70% Value Area calculation around the POC.

    The histogram is keyed by **quantized tick** (price * 4 as int).  Returns
    ``(poc_q, vah_q, val_q, value_area_volume, total_volume)``.

    Algorithm: start from the POC, then iteratively add neighboring levels.
    At each step compare the *combined* volume of the two next levels above
    against the two next levels below, and grab the heavier side.  When that
    side has fewer than two levels remaining, just take whatever is left.
    """
    if not histogram:
        return 0, 0, 0, 0, 0

    # Sort by quantized price asc.
    prices = sorted(histogram.keys())
    volumes = np.array([histogram[p] for p in prices], dtype=np.int64)
    total = int(volumes.sum())
    target = int(np.ceil(total * value_area_pct))

    poc_idx = int(np.argmax(volumes))
    poc_q = prices[poc_idx]

    upper = poc_idx
    lower = poc_idx
    in_area = int(volumes[poc_idx])

    n = len(prices)
    while in_area < target and (upper < n - 1 or lower > 0):
        # Try to grab up to 2 levels above and 2 below.
        upper_left = n - 1 - upper
        lower_left = lower
        up_vol = 0
        for k in range(1, min(3, upper_left + 1)):
            up_vol += int(volumes[upper + k])
        dn_vol = 0
        for k in range(1, min(3, lower_left + 1)):
            dn_vol += int(volumes[lower - k])

        if up_vol == 0 and dn_vol == 0:
            break

        if up_vol >= dn_vol and upper_left > 0:
            steps = min(2, upper_left)
            for k in range(1, steps + 1):
                in_area += int(volumes[upper + k])
                if in_area >= target:
                    upper = upper + k
                    break
            else:
                upper = upper + steps
        elif lower_left > 0:
            steps = min(2, lower_left)
            for k in range(1, steps + 1):
                in_area += int(volumes[lower - k])
                if in_area >= target:
                    lower = lower - k
                    break
            else:
                lower = lower - steps
        else:
            # only one direction left and the other side already exhausted
            if upper_left > 0:
                upper += 1
                in_area += int(volumes[upper])
            else:
                lower -= 1
                in_area += int(volumes[lower])

    val_q = prices[lower]
    vah_q = prices[upper]
    return poc_q, vah_q, val_q, in_area, total


def build_profile_from_ticks(
    ticks: pd.DataFrame,
    session_date: _dt.date,
    value_area_pct: float = VALUE_AREA_PCT,
) -> VolumeProfile | None:
    """Build a VolumeProfile from raw RTH ticks.

    Returns ``None`` if there is no RTH volume.
    """
    rth = filter_rth(ticks)
    if rth.empty:
        return None

    price_q = (rth["price"].values * TICKS_PER_POINT).round().astype(np.int64)
    size = rth["size"].astype(np.int64).values
    # Aggregate per-tick volumes.
    df = pd.DataFrame({"q": price_q, "v": size}).groupby("q", sort=True)["v"].sum()
    hist = df.to_dict()
    poc_q, vah_q, val_q, va_vol, total = compute_value_area(hist, value_area_pct)

    rth_open = float(rth["price"].iloc[0])
    rth_close = float(rth["price"].iloc[-1])

    return VolumeProfile(
        session_date=session_date,
        poc=poc_q / TICKS_PER_POINT,
        vah=vah_q / TICKS_PER_POINT,
        val=val_q / TICKS_PER_POINT,
        total_volume=total,
        value_area_volume=va_vol,
        histogram={p / TICKS_PER_POINT: int(v) for p, v in hist.items()},
        session_high=float(rth["price"].max()),
        session_low=float(rth["price"].min()),
        rth_open=rth_open,
        rth_close=rth_close,
    )
