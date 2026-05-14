"""Integration tests for the scenario engine + orchestrator.

These build synthetic range bars to exercise specific scenario paths and
ensure entries fire (or don't fire) when the spec says they should.
"""

from __future__ import annotations

import datetime as _dt

import pandas as pd

from engine.data_parser import RangeBar
from engine.key_levels import KeyLevel, KeyLevelSet
from engine.scenario_engine import ScenarioEngine, ScenarioEngineConfig
from engine.volume_profile import VolumeProfile


def _bar(
    bar_id: int,
    open_: float,
    high: float,
    low: float,
    close: float,
    delta_bottom_5: int = 0,
    delta_top_5: int = 0,
    footprint=None,
    minutes_offset: int = 0,
) -> RangeBar:
    ts = pd.Timestamp("2020-05-14 13:30:00", tz="UTC") + pd.Timedelta(minutes=minutes_offset)
    return RangeBar(
        bar_id=bar_id,
        session_date=_dt.date(2020, 5, 14),
        ts_open=ts,
        ts_close=ts + pd.Timedelta(minutes=1),
        open=open_,
        high=high,
        low=low,
        close=close,
        total_volume=100,
        total_buy_volume=50,
        total_sell_volume=50,
        total_delta=0,
        footprint=footprint or {},
        delta_bottom_5=delta_bottom_5,
        delta_top_5=delta_top_5,
    )


# =========================================================================
# Scenario 1: open below VAL, retest VAL from inside VA + buy absorption
# =========================================================================
def test_scenario1_long():
    profile = VolumeProfile(
        session_date=_dt.date(2020, 5, 13),
        poc=100.0, vah=110.0, val=90.0, total_volume=1000, value_area_volume=700,
    )
    klset = KeyLevelSet(
        session_date=_dt.date(2020, 5, 14),
        levels=[
            KeyLevel(110.0, "prev_vah", _dt.date(2020, 5, 13)),
            KeyLevel(100.0, "prev_poc", _dt.date(2020, 5, 13)),
            KeyLevel(90.0, "prev_val", _dt.date(2020, 5, 13)),
        ],
    )
    fp_accept = {90.0: (10, 10, 20)}    # vol_at_level = 20 < 100 -> ACCEPTANCE
    bars = [
        # Open BELOW VAL (= 89), so scenario 1 LONG state armed.
        _bar(0, 89.0, 89.5, 80.0, 85.0),
        # Move up to touch VAL with low<=VAL<=high.  Acceptance (vol=20).
        _bar(1, 86.0, 91.0, 86.0, 90.0, footprint=fp_accept),
        # Bar that CLOSES inside VA (close > VAL and close < VAH).
        _bar(2, 91.0, 96.0, 90.0, 95.0),
        # Retest VAL from inside VA, with buy absorption.  Bullish bar
        # (close>open) with delta in bottom-5 ticks <= -100.
        _bar(
            3, 91.0, 96.0, 89.0, 95.0,
            delta_bottom_5=-200, delta_top_5=0,
            footprint={90.0: (50, 30, 80)},
        ),
        # Exit bar: hits TP at POC (100.0).
        _bar(4, 95.0, 105.0, 92.0, 105.0),
    ]
    engine = ScenarioEngine(
        session_date=_dt.date(2020, 5, 14),
        bars=bars,
        key_levels=klset,
        prev_profile=profile,
        config=ScenarioEngineConfig(forced_slippage=0.0),
    )
    trades = engine.run()
    assert len(trades) == 1
    t = trades[0]
    assert t.scenario == 1
    assert t.direction == +1
    assert t.entry_price == 95.0
    assert t.exit_reason in ("TP", "EOD")


# =========================================================================
# Scenario 3: rejection at VAH + sell absorption -> SHORT
# =========================================================================
def test_scenario3_short_on_rejection():
    profile = VolumeProfile(
        session_date=_dt.date(2020, 5, 13),
        poc=100.0, vah=110.0, val=90.0, total_volume=1000, value_area_volume=700,
    )
    klset = KeyLevelSet(
        session_date=_dt.date(2020, 5, 14),
        levels=[
            KeyLevel(110.0, "prev_vah", _dt.date(2020, 5, 13)),
            KeyLevel(100.0, "prev_poc", _dt.date(2020, 5, 13)),
            KeyLevel(90.0, "prev_val", _dt.date(2020, 5, 13)),
        ],
    )
    fp_reject = {110.0: (60, 60, 120)}  # 120 >= 100 -> REJECTION
    bars = [
        # Open INSIDE VA so S5 long is also armed; that's fine.
        _bar(0, 100.0, 100.0, 100.0, 100.0),
        # Touch VAH with high vol_at_level (rejection).
        _bar(1, 100.0, 111.0, 100.0, 108.0, footprint=fp_reject),
        # Sell absorption on next bar.
        _bar(2, 108.0, 110.0, 102.0, 103.0, delta_top_5=200, delta_bottom_5=0),
        # Exit: hit SL at 108.25 (entry 103 + 5.25).
        _bar(3, 103.0, 109.0, 102.0, 108.5),
    ]
    engine = ScenarioEngine(
        session_date=_dt.date(2020, 5, 14),
        bars=bars,
        key_levels=klset,
        prev_profile=profile,
        config=ScenarioEngineConfig(forced_slippage=0.0),
    )
    trades = engine.run()
    assert len(trades) == 1
    t = trades[0]
    assert t.scenario == 3
    assert t.direction == -1
    assert t.entry_price == 103.0


# =========================================================================
# Scenario 4: open inside VA + sell absorption at VAH -> SHORT
# =========================================================================
def test_scenario4_short_at_vah():
    profile = VolumeProfile(
        session_date=_dt.date(2020, 5, 13),
        poc=100.0, vah=110.0, val=90.0, total_volume=1000, value_area_volume=700,
    )
    klset = KeyLevelSet(
        session_date=_dt.date(2020, 5, 14),
        levels=[
            KeyLevel(110.0, "prev_vah", _dt.date(2020, 5, 13)),
            KeyLevel(100.0, "prev_poc", _dt.date(2020, 5, 13)),
            KeyLevel(90.0, "prev_val", _dt.date(2020, 5, 13)),
        ],
    )
    bars = [
        _bar(0, 100.0, 100.0, 100.0, 100.0),  # open INSIDE VA
        _bar(1, 100.0, 110.0, 100.0, 109.0),  # rise toward VAH
        # Sell absorption AT VAH (top-5 delta positive on a bearish bar).
        _bar(2, 109.0, 110.5, 105.0, 105.0, delta_top_5=200, delta_bottom_5=0),
        # Exit: hit TP.  S4 TP for SHORT at VAH with distance=VAH-POC=10pt -> TP=POC=100.
        _bar(3, 105.0, 106.0, 99.0, 99.0),
    ]
    engine = ScenarioEngine(
        session_date=_dt.date(2020, 5, 14),
        bars=bars,
        key_levels=klset,
        prev_profile=profile,
        config=ScenarioEngineConfig(forced_slippage=0.0),
    )
    trades = engine.run()
    assert len(trades) == 1
    t = trades[0]
    assert t.scenario == 4
    assert t.direction == -1
    assert t.initial_tp_price == 100.0   # POC


# =========================================================================
# Final guard: NO_NEW_ENTRY_AFTER 16:10 ET blocks late entries
# =========================================================================
def test_no_entry_after_cutoff():
    profile = VolumeProfile(
        session_date=_dt.date(2020, 5, 13),
        poc=100.0, vah=110.0, val=90.0, total_volume=1000, value_area_volume=700,
    )
    klset = KeyLevelSet(
        session_date=_dt.date(2020, 5, 14),
        levels=[
            KeyLevel(110.0, "prev_vah", _dt.date(2020, 5, 13)),
            KeyLevel(100.0, "prev_poc", _dt.date(2020, 5, 13)),
            KeyLevel(90.0, "prev_val", _dt.date(2020, 5, 13)),
        ],
    )
    # Build bars whose timestamps land at 20:15 UTC = 16:15 ET (past cutoff).
    ts_late = pd.Timestamp("2020-05-14 20:11:00", tz="UTC")
    fp_reject = {110.0: (60, 60, 120)}
    late_bar = RangeBar(
        bar_id=0,
        session_date=_dt.date(2020, 5, 14),
        ts_open=ts_late,
        ts_close=ts_late + pd.Timedelta(minutes=1),
        open=109.0,
        high=111.0,
        low=108.0,
        close=108.0,
        total_volume=100,
        total_buy_volume=50,
        total_sell_volume=50,
        total_delta=0,
        footprint=fp_reject,
        delta_bottom_5=0,
        delta_top_5=200,  # sell absorption on bearish bar
    )
    engine = ScenarioEngine(
        session_date=_dt.date(2020, 5, 14),
        bars=[late_bar],
        key_levels=klset,
        prev_profile=profile,
        config=ScenarioEngineConfig(forced_slippage=0.0),
    )
    trades = engine.run()
    assert len(trades) == 0   # cutoff blocks the entry
