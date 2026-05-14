"""TBBO tick parser + footprint range-bar reconstruction.

The user-supplied data is Databento TBBO parquet, one file per session-date,
with columns: ``ts, session_date, bid_px, bid_sz, ask_px, ask_sz, price,
size, side, action``.  Only trade events (``action='T'``) are present.
Aggressor side is encoded with Databento conventions:

* ``side == 'B'`` -> buyer aggressor (lifted the ask)            -> ``+size``
* ``side == 'A'`` -> seller aggressor (hit the bid)              -> ``-size``
* ``side == 'N'`` -> unknown                                     -> ``0``

The parser converts ticks into 5-pt (20-tick) range bars with full footprint
information (bid/ask volume per tick level) per Section 1 of the spec.
"""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pytz
from numba import njit

from .constants import (
    CLUSTER_TICKS,
    RANGE_BAR_TICKS,
    TICKS_PER_POINT,
)

_EASTERN = pytz.timezone("US/Eastern")
_UTC = pytz.UTC

# Max tick-levels a single bar can span.  Range bars close once price has
# moved ``RANGE_BAR_TICKS`` from the bar's open, but the *closing* tick may
# overshoot (a single trade can chew through several levels).  We reserve a
# generous buffer that handles realistic overshoots without truncation.
_MAX_BAR_LEVELS = RANGE_BAR_TICKS * 4 + 1   # 81 levels (~20pt swing capacity)
_OFFSET_BASE = RANGE_BAR_TICKS * 2          # zero-offset = open price


# =========================================================================
# Public dataclass that callers consume.
# =========================================================================
@dataclass(slots=True)
class RangeBar:
    """One footprint range bar produced from raw TBBO ticks."""

    bar_id: int                 # monotonically increasing within a session
    session_date: _dt.date
    ts_open: pd.Timestamp       # tz-aware (UTC); first tick of the bar
    ts_close: pd.Timestamp      # tz-aware (UTC); last tick that closed the bar
    open: float
    high: float
    low: float
    close: float
    total_volume: int
    total_buy_volume: int       # ask-side / buyer aggressor (+delta)
    total_sell_volume: int      # bid-side / seller aggressor (-delta)
    total_delta: int            # buy - sell
    # Per-level footprint (price -> (bid_vol, ask_vol, vol_at_level)).
    # Prices are quantized to the ES tick size (0.25).
    footprint: dict[float, tuple[int, int, int]] = field(default_factory=dict)
    # Pre-computed cluster deltas (spec Section 1.2).
    delta_bottom_5: int = 0     # sum of delta for the 5 lowest tick levels
    delta_top_5: int = 0        # sum of delta for the 5 highest tick levels
    # Convenience attributes filled by `enrich`.
    n_ticks: int = 0

    # ---- helpers --------------------------------------------------------
    @property
    def direction(self) -> int:
        if self.close > self.open:
            return 1
        if self.close < self.open:
            return -1
        return 0

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def ts_open_et(self) -> _dt.datetime:
        return self.ts_open.tz_convert(_EASTERN).to_pydatetime()

    @property
    def ts_close_et(self) -> _dt.datetime:
        return self.ts_close.tz_convert(_EASTERN).to_pydatetime()

    def volume_at_price(self, price: float) -> int:
        """Total volume traded at ``price`` (or 0 if untouched)."""
        key = round(price * TICKS_PER_POINT) / TICKS_PER_POINT
        entry = self.footprint.get(key)
        return 0 if entry is None else entry[2]


# =========================================================================
# Numba kernel: walk through ticks, emit range bars + footprint.
# =========================================================================
@njit(cache=True)
def _build_bars_kernel(
    price_q: np.ndarray,    # int64, price in tick units (price / 0.25)
    size: np.ndarray,       # int64
    side_code: np.ndarray,  # int8: +1 buy aggressor, -1 sell, 0 none
    ts_us: np.ndarray,      # int64, microseconds since epoch UTC
):
    """JIT-compiled core that returns flat arrays describing each bar.

    Returns a tuple of arrays:
        bar_ts_open_us, bar_ts_close_us,
        bar_open_q, bar_high_q, bar_low_q, bar_close_q,
        bar_total_vol, bar_buy_vol, bar_sell_vol, bar_n_ticks,
        bar_offset, bar_count,
        fp_buy[n_bars, _MAX_BAR_LEVELS], fp_sell[n_bars, _MAX_BAR_LEVELS]

    where the footprint matrices are indexed by:
        absolute_level_q = bar_open_q + (offset - _OFFSET_BASE)
    Untouched levels stay zero.
    """
    n = price_q.shape[0]

    # Worst-case bar count = number of ticks (each tick its own bar).  In
    # practice it's ~1/100 of that.  Allocate a generous capacity and trim.
    cap = max(1024, n // 4 + 16)
    bar_ts_open_us = np.empty(cap, dtype=np.int64)
    bar_ts_close_us = np.empty(cap, dtype=np.int64)
    bar_open_q = np.empty(cap, dtype=np.int64)
    bar_high_q = np.empty(cap, dtype=np.int64)
    bar_low_q = np.empty(cap, dtype=np.int64)
    bar_close_q = np.empty(cap, dtype=np.int64)
    bar_total_vol = np.zeros(cap, dtype=np.int64)
    bar_buy_vol = np.zeros(cap, dtype=np.int64)
    bar_sell_vol = np.zeros(cap, dtype=np.int64)
    bar_n_ticks = np.zeros(cap, dtype=np.int64)

    fp_buy = np.zeros((cap, _MAX_BAR_LEVELS), dtype=np.int64)
    fp_sell = np.zeros((cap, _MAX_BAR_LEVELS), dtype=np.int64)

    if n == 0:
        return (
            bar_ts_open_us[:0],
            bar_ts_close_us[:0],
            bar_open_q[:0],
            bar_high_q[:0],
            bar_low_q[:0],
            bar_close_q[:0],
            bar_total_vol[:0],
            bar_buy_vol[:0],
            bar_sell_vol[:0],
            bar_n_ticks[:0],
            fp_buy[:0],
            fp_sell[:0],
        )

    # Start the first bar.
    n_bars = 0
    open_q = price_q[0]
    high_q = price_q[0]
    low_q = price_q[0]
    close_q = price_q[0]
    open_ts = ts_us[0]
    close_ts = ts_us[0]
    tot_vol = 0
    buy_vol = 0
    sell_vol = 0
    n_ticks = 0

    threshold = RANGE_BAR_TICKS

    def _grow(_n_bars, _cap):  # pragma: no cover - numba inlined
        return _cap * 2

    for i in range(n):
        p = price_q[i]
        s = size[i]
        sd = side_code[i]
        t = ts_us[i]

        if i == 0:
            offset = p - open_q + _OFFSET_BASE
            if 0 <= offset < _MAX_BAR_LEVELS:
                if sd > 0:
                    fp_buy[n_bars, offset] += s
                elif sd < 0:
                    fp_sell[n_bars, offset] += s
            else:
                # impossible at first tick (offset==base); guard anyway
                pass
            if sd > 0:
                buy_vol += s
            elif sd < 0:
                sell_vol += s
            tot_vol += s
            n_ticks = 1
            if p > high_q:
                high_q = p
            if p < low_q:
                low_q = p
            close_q = p
            close_ts = t
            continue

        # Does THIS tick close the current bar?
        # Bar closes when |price - open| >= threshold.
        diff = p - open_q
        if diff < 0:
            diff = -diff
        will_close = diff >= threshold

        # First, add the tick to the bar's footprint & stats.
        offset = p - open_q + _OFFSET_BASE
        if 0 <= offset < _MAX_BAR_LEVELS:
            if sd > 0:
                fp_buy[n_bars, offset] += s
            elif sd < 0:
                fp_sell[n_bars, offset] += s
        # If a single tick prints WAY beyond the bar range, we still want
        # the volume counted somewhere.  In that (rare) case we squash to
        # the nearest in-range level so we don't silently drop volume.
        else:
            if offset < 0:
                offset_clamped = 0
            else:
                offset_clamped = _MAX_BAR_LEVELS - 1
            if sd > 0:
                fp_buy[n_bars, offset_clamped] += s
            elif sd < 0:
                fp_sell[n_bars, offset_clamped] += s

        if sd > 0:
            buy_vol += s
        elif sd < 0:
            sell_vol += s
        tot_vol += s
        n_ticks += 1
        if p > high_q:
            high_q = p
        if p < low_q:
            low_q = p
        close_q = p
        close_ts = t

        if will_close:
            # Flush bar.
            if n_bars >= cap:
                new_cap = cap * 2
                # grow all arrays
                bar_ts_open_us = _resize_int(bar_ts_open_us, new_cap)
                bar_ts_close_us = _resize_int(bar_ts_close_us, new_cap)
                bar_open_q = _resize_int(bar_open_q, new_cap)
                bar_high_q = _resize_int(bar_high_q, new_cap)
                bar_low_q = _resize_int(bar_low_q, new_cap)
                bar_close_q = _resize_int(bar_close_q, new_cap)
                bar_total_vol = _resize_int(bar_total_vol, new_cap)
                bar_buy_vol = _resize_int(bar_buy_vol, new_cap)
                bar_sell_vol = _resize_int(bar_sell_vol, new_cap)
                bar_n_ticks = _resize_int(bar_n_ticks, new_cap)
                fp_buy = _resize_int_2d(fp_buy, new_cap, _MAX_BAR_LEVELS)
                fp_sell = _resize_int_2d(fp_sell, new_cap, _MAX_BAR_LEVELS)
                cap = new_cap

            bar_ts_open_us[n_bars] = open_ts
            bar_ts_close_us[n_bars] = close_ts
            bar_open_q[n_bars] = open_q
            bar_high_q[n_bars] = high_q
            bar_low_q[n_bars] = low_q
            bar_close_q[n_bars] = close_q
            bar_total_vol[n_bars] = tot_vol
            bar_buy_vol[n_bars] = buy_vol
            bar_sell_vol[n_bars] = sell_vol
            bar_n_ticks[n_bars] = n_ticks
            n_bars += 1

            # Start a new bar.  The next tick (if any) defines its open.
            if i + 1 < n:
                open_q = price_q[i + 1]
                high_q = open_q
                low_q = open_q
                close_q = open_q
                open_ts = ts_us[i + 1]
                close_ts = open_ts
                tot_vol = 0
                buy_vol = 0
                sell_vol = 0
                n_ticks = 0
            else:
                # No more ticks -> done.
                open_q = -1
                tot_vol = 0
                n_ticks = 0
                break

    # Flush trailing in-progress bar if it has any ticks.
    if n_ticks > 0:
        if n_bars >= cap:
            new_cap = cap * 2
            bar_ts_open_us = _resize_int(bar_ts_open_us, new_cap)
            bar_ts_close_us = _resize_int(bar_ts_close_us, new_cap)
            bar_open_q = _resize_int(bar_open_q, new_cap)
            bar_high_q = _resize_int(bar_high_q, new_cap)
            bar_low_q = _resize_int(bar_low_q, new_cap)
            bar_close_q = _resize_int(bar_close_q, new_cap)
            bar_total_vol = _resize_int(bar_total_vol, new_cap)
            bar_buy_vol = _resize_int(bar_buy_vol, new_cap)
            bar_sell_vol = _resize_int(bar_sell_vol, new_cap)
            bar_n_ticks = _resize_int(bar_n_ticks, new_cap)
            fp_buy = _resize_int_2d(fp_buy, new_cap, _MAX_BAR_LEVELS)
            fp_sell = _resize_int_2d(fp_sell, new_cap, _MAX_BAR_LEVELS)
            cap = new_cap

        bar_ts_open_us[n_bars] = open_ts
        bar_ts_close_us[n_bars] = close_ts
        bar_open_q[n_bars] = open_q
        bar_high_q[n_bars] = high_q
        bar_low_q[n_bars] = low_q
        bar_close_q[n_bars] = close_q
        bar_total_vol[n_bars] = tot_vol
        bar_buy_vol[n_bars] = buy_vol
        bar_sell_vol[n_bars] = sell_vol
        bar_n_ticks[n_bars] = n_ticks
        n_bars += 1

    return (
        bar_ts_open_us[:n_bars],
        bar_ts_close_us[:n_bars],
        bar_open_q[:n_bars],
        bar_high_q[:n_bars],
        bar_low_q[:n_bars],
        bar_close_q[:n_bars],
        bar_total_vol[:n_bars],
        bar_buy_vol[:n_bars],
        bar_sell_vol[:n_bars],
        bar_n_ticks[:n_bars],
        fp_buy[:n_bars],
        fp_sell[:n_bars],
    )


@njit(cache=True)
def _resize_int(arr: np.ndarray, new_size: int) -> np.ndarray:
    out = np.empty(new_size, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


@njit(cache=True)
def _resize_int_2d(arr: np.ndarray, new_rows: int, cols: int) -> np.ndarray:
    out = np.zeros((new_rows, cols), dtype=arr.dtype)
    out[: arr.shape[0], :] = arr
    return out


# =========================================================================
# Public entry points
# =========================================================================
def _encode_side(side: pd.Series) -> np.ndarray:
    code = np.zeros(len(side), dtype=np.int8)
    code[side.values == "B"] = 1     # buy aggressor (lifted ask)
    code[side.values == "A"] = -1    # sell aggressor (hit bid)
    return code


def load_ticks(parquet_path: str | os.PathLike) -> pd.DataFrame:
    """Load one day of TBBO ticks as a tidy DataFrame.

    Returns columns: ``ts, session_date, price, size, side, signed_size``.
    Rows are sorted ascending by ``ts``.
    """
    df = pd.read_parquet(parquet_path)
    # Defensive: keep only trade rows.
    if "action" in df.columns:
        df = df[df["action"] == "T"]
    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    df["signed_size"] = np.where(
        df["side"].values == "B",
        df["size"].astype(np.int64),
        np.where(df["side"].values == "A", -df["size"].astype(np.int64), 0),
    )
    return df


def build_range_bars(
    ticks: pd.DataFrame,
    session_date: _dt.date | None = None,
) -> list[RangeBar]:
    """Reconstruct 20-tick range bars + footprint from a session's ticks."""
    if ticks.empty:
        return []

    if session_date is None:
        sd_raw = ticks["session_date"].iloc[0]
        if isinstance(sd_raw, _dt.date):
            session_date = sd_raw
        else:
            session_date = pd.Timestamp(sd_raw).date()

    price_q = (ticks["price"].values * TICKS_PER_POINT).round().astype(np.int64)
    size = ticks["size"].astype(np.int64).values
    side_code = _encode_side(ticks["side"])
    # ``ts`` is already datetime64[us, UTC] -> .astype('int64') yields
    # microseconds since epoch directly.  No further scaling needed.
    ts_us = ticks["ts"].astype("int64").values

    out = _build_bars_kernel(price_q, size, side_code, ts_us)
    (
        ts_open_us,
        ts_close_us,
        open_q,
        high_q,
        low_q,
        close_q,
        tot_vol,
        buy_vol,
        sell_vol,
        n_ticks,
        fp_buy,
        fp_sell,
    ) = out

    bars: list[RangeBar] = []
    for i in range(len(open_q)):
        bar_low_q = int(low_q[i])
        bar_high_q = int(high_q[i])
        bar_open_q = int(open_q[i])

        footprint: dict[float, tuple[int, int, int]] = {}
        # Walk levels from low..high inclusive and collect per-level volumes.
        for level_q in range(bar_low_q, bar_high_q + 1):
            offset = level_q - bar_open_q + _OFFSET_BASE
            if 0 <= offset < _MAX_BAR_LEVELS:
                bv = int(fp_buy[i, offset])
                sv = int(fp_sell[i, offset])
            else:
                bv = 0
                sv = 0
            if bv == 0 and sv == 0:
                # untouched mid-level (rare but possible if a tick spans a gap)
                continue
            footprint[level_q / TICKS_PER_POINT] = (sv, bv, sv + bv)

        # Cluster deltas: bottom 5 ticks (low..low+4) and top 5 (high-4..high).
        delta_bottom = 0
        for k in range(CLUSTER_TICKS):
            offset = (bar_low_q + k) - bar_open_q + _OFFSET_BASE
            if 0 <= offset < _MAX_BAR_LEVELS:
                delta_bottom += int(fp_buy[i, offset]) - int(fp_sell[i, offset])
        delta_top = 0
        for k in range(CLUSTER_TICKS):
            offset = (bar_high_q - k) - bar_open_q + _OFFSET_BASE
            if 0 <= offset < _MAX_BAR_LEVELS:
                delta_top += int(fp_buy[i, offset]) - int(fp_sell[i, offset])

        bars.append(
            RangeBar(
                bar_id=i,
                session_date=session_date,
                ts_open=pd.Timestamp(int(ts_open_us[i]), unit="us", tz="UTC"),
                ts_close=pd.Timestamp(int(ts_close_us[i]), unit="us", tz="UTC"),
                open=int(open_q[i]) / TICKS_PER_POINT,
                high=int(high_q[i]) / TICKS_PER_POINT,
                low=int(low_q[i]) / TICKS_PER_POINT,
                close=int(close_q[i]) / TICKS_PER_POINT,
                total_volume=int(tot_vol[i]),
                total_buy_volume=int(buy_vol[i]),
                total_sell_volume=int(sell_vol[i]),
                total_delta=int(buy_vol[i]) - int(sell_vol[i]),
                footprint=footprint,
                delta_bottom_5=delta_bottom,
                delta_top_5=delta_top,
                n_ticks=int(n_ticks[i]),
            )
        )
    return bars


def iter_session_files(root: str | os.PathLike) -> Iterator[Path]:
    """Yield ``tbbo_YYYY-MM-DD.parquet`` files under *root* in date order."""
    root_path = Path(root)
    files: list[Path] = sorted(root_path.rglob("tbbo_*.parquet"))
    return iter(files)


def session_date_from_filename(path: str | os.PathLike) -> _dt.date:
    stem = Path(path).stem  # tbbo_YYYY-MM-DD
    iso = stem.split("_", 1)[1]
    return _dt.date.fromisoformat(iso)


def load_session(parquet_path: str | os.PathLike) -> tuple[pd.DataFrame, list[RangeBar]]:
    """Convenience: load ticks + reconstruct bars for one parquet file."""
    ticks = load_ticks(parquet_path)
    bars = build_range_bars(ticks, session_date=session_date_from_filename(parquet_path))
    return ticks, bars
