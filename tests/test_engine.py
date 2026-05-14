"""Unit tests for the backtest engine modules.

Run with: ``python -m pytest tests/ -v`` or ``python tests/unit_tests.py``.
"""

from __future__ import annotations

import datetime as _dt
import random

import numpy as np
import pandas as pd
import pytest

from engine.data_parser import RangeBar, build_range_bars, load_ticks
from engine.key_levels import (
    KeyLevel,
    VirginLevelTracker,
)
from engine.signal_detector import (
    evaluate_touch,
    is_buy_absorption,
    is_sell_absorption,
)
from engine.tp_sl_calculator import compute_sl, compute_tp, sample_slippage
from engine.volume_profile import (
    compute_value_area,
)
from account.account_simulator import AccountSimulator


# =========================================================================
# Range bar reconstruction
# =========================================================================
def _make_tick_df(ticks: list[tuple[float, int, str]]) -> pd.DataFrame:
    """Helper: make a tick DataFrame from a list of (price, size, side) tuples."""
    base = pd.Timestamp("2020-05-13 13:30:00", tz="UTC")
    df = pd.DataFrame(
        {
            "ts": [base + pd.Timedelta(microseconds=i * 1000) for i in range(len(ticks))],
            "session_date": [_dt.date(2020, 5, 13)] * len(ticks),
            "price": [t[0] for t in ticks],
            "size": [t[1] for t in ticks],
            "side": [t[2] for t in ticks],
            "action": ["T"] * len(ticks),
        }
    )
    # Cast ts to datetime64[us, UTC] like real data.
    df["ts"] = df["ts"].astype("datetime64[us, UTC]")
    df["signed_size"] = np.where(
        df["side"].values == "B",
        df["size"].astype(np.int64),
        np.where(df["side"].values == "A", -df["size"].astype(np.int64), 0),
    )
    return df


def test_range_bar_closes_on_5pt_move_up():
    ticks = [
        (100.00, 1, "B"),  # bar 0 open
        (102.25, 1, "B"),  # mid bar
        (105.00, 1, "B"),  # +5 pts -> closes bar 0
    ]
    df = _make_tick_df(ticks)
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    # The closing tick belongs to bar 0; next bar opens with the *next* tick (none here).
    assert len(bars) == 1
    b = bars[0]
    assert b.open == 100.0
    assert b.close == 105.0
    assert b.high == 105.0
    assert b.low == 100.0


def test_range_bar_closes_on_5pt_move_down():
    ticks = [
        (100.00, 1, "B"),
        (97.00, 1, "A"),
        (95.00, 1, "A"),  # -5 pts
    ]
    df = _make_tick_df(ticks)
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    assert len(bars) == 1
    b = bars[0]
    assert b.open == 100.0
    assert b.close == 95.0
    assert b.high == 100.0
    assert b.low == 95.0


def test_range_bar_multiple_bars():
    ticks = [
        (100.00, 1, "B"),
        (105.00, 1, "B"),  # closes bar 0
        (105.25, 1, "B"),  # opens bar 1
        (110.25, 1, "B"),  # closes bar 1
    ]
    df = _make_tick_df(ticks)
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    assert len(bars) == 2
    assert bars[0].open == 100.0 and bars[0].close == 105.0
    assert bars[1].open == 105.25 and bars[1].close == 110.25


def test_footprint_signed_volume():
    ticks = [
        (100.00, 5, "B"),  # buy aggressor +5
        (100.25, 3, "A"),  # sell aggressor -3
        (105.00, 2, "B"),  # buy aggressor +2 (closes bar)
    ]
    df = _make_tick_df(ticks)
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    b = bars[0]
    fp = b.footprint
    assert fp[100.0] == (0, 5, 5)        # (sell, buy, total)
    assert fp[100.25] == (3, 0, 3)
    assert fp[105.0] == (0, 2, 2)
    assert b.total_buy_volume == 7
    assert b.total_sell_volume == 3
    assert b.total_delta == 4


def test_cluster_deltas():
    """Bottom 5 ticks of a bar with low=100.0 are [100.00..101.00].

    Build a bar where 100.00..101.00 has -200 delta and 104.00..105.00 has +100.
    """
    base_ticks = []
    # 5 sells of 40 at the bottom 5 levels
    for p in [100.00, 100.25, 100.50, 100.75, 101.00]:
        base_ticks.append((p, 40, "A"))
    # mid filler buy
    base_ticks.append((102.00, 1, "B"))
    # 5 buys of 20 at top 5 levels
    for p in [104.00, 104.25, 104.50, 104.75]:
        base_ticks.append((p, 20, "B"))
    # closing buy that crosses the threshold
    base_ticks.append((105.00, 20, "B"))
    df = _make_tick_df(base_ticks)
    # Set open to 102.5 so bar is mostly bullish
    df.iloc[0, df.columns.get_loc("price")] = 102.5
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    assert len(bars) >= 1


# =========================================================================
# Volume profile
# =========================================================================
def test_value_area_simple():
    # Histogram with POC at price 100, then evenly distributed.
    # 70% VA should include POC + neighbors.
    hist = {
        96: 50, 97: 60, 98: 80, 99: 100, 100: 200, 101: 100, 102: 80, 103: 60, 104: 50,
    }
    poc, vah, val, va_vol, total = compute_value_area(hist, value_area_pct=0.70)
    assert poc == 100
    assert val <= 100 <= vah
    assert va_vol / total >= 0.70
    assert vah >= 99 and val <= 101


def test_value_area_asymmetric():
    # POC at 100, heavy volume above => VA should expand upward.
    hist = {98: 30, 99: 50, 100: 200, 101: 150, 102: 150, 103: 150, 104: 50, 105: 30}
    poc, vah, val, va_vol, total = compute_value_area(hist, value_area_pct=0.70)
    assert poc == 100
    assert va_vol / total >= 0.70


# =========================================================================
# Signal detector
# =========================================================================
def _fake_bar(open_, high, low, close, delta_bottom_5, delta_top_5, footprint=None) -> RangeBar:
    return RangeBar(
        bar_id=0,
        session_date=_dt.date(2020, 5, 13),
        ts_open=pd.Timestamp("2020-05-13 09:30:00", tz="US/Eastern").tz_convert("UTC"),
        ts_close=pd.Timestamp("2020-05-13 09:31:00", tz="US/Eastern").tz_convert("UTC"),
        open=open_,
        high=high,
        low=low,
        close=close,
        total_volume=0,
        total_buy_volume=0,
        total_sell_volume=0,
        total_delta=0,
        footprint=footprint or {},
        delta_bottom_5=delta_bottom_5,
        delta_top_5=delta_top_5,
    )


def test_buy_absorption():
    # bullish bar + bottom-5 delta = -150
    bar = _fake_bar(100, 105, 100, 104, delta_bottom_5=-150, delta_top_5=20)
    assert is_buy_absorption(bar)
    # bearish bar even with same delta -> no buy absorption
    bar2 = _fake_bar(100, 105, 100, 99, delta_bottom_5=-150, delta_top_5=20)
    assert not is_buy_absorption(bar2)
    # bullish bar with not-enough delta
    bar3 = _fake_bar(100, 105, 100, 104, delta_bottom_5=-50, delta_top_5=20)
    assert not is_buy_absorption(bar3)


def test_sell_absorption():
    bar = _fake_bar(100, 105, 100, 96, delta_bottom_5=20, delta_top_5=150)
    assert is_sell_absorption(bar)
    bar2 = _fake_bar(100, 105, 100, 101, delta_bottom_5=20, delta_top_5=150)
    assert not is_sell_absorption(bar2)


def test_acceptance_rejection():
    fp = {100.0: (10, 10, 20), 100.25: (60, 60, 120)}
    bar = _fake_bar(100.0, 100.25, 100.0, 100.25, 0, 0, footprint=fp)
    # Touch at price 100.0 with vol=20 -> ACCEPTANCE
    res = evaluate_touch(bar, KeyLevel(100.0, "prev_vah", _dt.date(2020, 5, 12)))
    assert res is not None and res.is_acceptance
    # Touch at 100.25 with vol=120 -> REJECTION
    res2 = evaluate_touch(bar, KeyLevel(100.25, "prev_vah", _dt.date(2020, 5, 12)))
    assert res2 is not None and res2.is_rejection


# =========================================================================
# TP / SL math
# =========================================================================
def test_slippage_distribution():
    rng = random.Random(42)
    counts = {0.0: 0, 0.25: 0, 0.50: 0, 1.0: 0}
    n = 100_000
    for _ in range(n):
        counts[sample_slippage(rng)] += 1
    # Verify within 1% of the spec probabilities.
    assert abs(counts[0.0] / n - 0.25) < 0.01
    assert abs(counts[0.25] / n - 0.40) < 0.01
    assert abs(counts[0.50] / n - 0.25) < 0.01
    assert abs(counts[1.0] / n - 0.10) < 0.01


def test_sl_long_and_short():
    rng = random.Random(42)
    sl_long, _ = compute_sl(100.0, +1, rng=rng, forced_slippage=0.0)
    assert sl_long == 100.0 - 5.25
    sl_short, _ = compute_sl(100.0, -1, rng=rng, forced_slippage=0.0)
    assert sl_short == 100.0 + 5.25


def test_tp_distance_buckets():
    entry = 100.0
    # Levels at distance 3 (skipped), 10 (selected), 15
    lv1 = KeyLevel(103.0, "prev_vah", None)  # too close
    lv2 = KeyLevel(110.0, "prev_poc", None)  # 5..25 -> selected
    lv3 = KeyLevel(115.0, "prev_val", None)
    tp = compute_tp(entry, +1, [lv1, lv2, lv3])
    assert tp.method == "level"
    assert tp.tp_price == 110.0

    # Distance > 25 -> midpoint of primary & next
    far1 = KeyLevel(130.0, "prev_vah", None)
    far2 = KeyLevel(140.0, "prev_poc", None)
    tp2 = compute_tp(entry, +1, [far1, far2])
    assert tp2.method == "midpoint"
    assert tp2.tp_price == 135.0


# =========================================================================
# Virgin level tracker
# =========================================================================
def test_virgin_level_tracker():
    from engine.volume_profile import VolumeProfile
    tracker = VirginLevelTracker(lookback=3)

    # day 1: VAH=110, VAL=90, POC=100
    p1 = VolumeProfile(
        session_date=_dt.date(2020, 1, 1),
        poc=100.0, vah=110.0, val=90.0,
        total_volume=1000, value_area_volume=700,
    )
    tracker.on_session_close(_dt.date(2020, 1, 1), p1, session_high=115.0, session_low=85.0)

    # day 2: high touches 105 only (less than VAH=110), so prev VAH stays virgin
    p2 = VolumeProfile(
        session_date=_dt.date(2020, 1, 2),
        poc=102.0, vah=108.0, val=95.0,
        total_volume=1000, value_area_volume=700,
    )
    tracker.on_session_close(_dt.date(2020, 1, 2), p2, session_high=105.0, session_low=92.0)

    virgins = tracker.virgin_levels()
    kinds = {(v.kind, v.price) for v in virgins}
    assert ("virgin_vah", 110.0) in kinds
    assert ("virgin_val", 90.0) in kinds

    # day 3: high reaches 112 -> previous VAH (110) is no longer virgin
    p3 = VolumeProfile(
        session_date=_dt.date(2020, 1, 3),
        poc=110.0, vah=115.0, val=100.0,
        total_volume=1000, value_area_volume=700,
    )
    tracker.on_session_close(_dt.date(2020, 1, 3), p3, session_high=112.0, session_low=98.0)

    virgins = tracker.virgin_levels()
    kinds = {(v.kind, v.price) for v in virgins}
    assert ("virgin_vah", 110.0) not in kinds


# =========================================================================
# Account simulator
# =========================================================================
def test_account_daily_lock():
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    # Lose $260 -> equity = 24740, lock_level starts at 24750 -> 24740 <= 24750 -> LOCK
    res = acc.apply_trade(-260.0)
    assert res == "LOCK"
    assert not acc.can_take_new_trade()


def test_account_drawdown_breach():
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    res = acc.apply_trade(-1100.0)
    assert res == "BREACH"
    assert acc.state.phase == "BREACHED"


def test_account_profit_cap():
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    res = acc.apply_trade(+800.0)
    # cap at +500
    assert res == "CAP"
    assert acc.days[_dt.date(2020, 1, 2)].daily_pnl == 500.0
    assert acc.state.equity == 25_500.0


def test_account_lock_trail():
    """Daily lock raises by $250 for every $250 of profit achieved."""
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    # +250 -> equity 25250, lock should now be 25000 (start - 250 + 1*250 = start)
    acc.apply_trade(+250.0)
    day = acc.days[_dt.date(2020, 1, 2)]
    assert day.daily_lock_level == 25_000.0
    # +250 more -> equity 25500, lock = start - 250 + 2*250 = start + 250 = 25250
    # BUT this also hits profit cap (+500) so trading stops; lock still rises.
    acc.apply_trade(+250.0)
    assert day.daily_lock_level == 25_250.0


def test_account_eval_to_funded():
    acc = AccountSimulator(starting_equity=25_000.0, starting_phase="EVAL")
    # Need to gain $1500 total (cap = 500/day) to hit 26500, but cap caps daily.
    # Simulate three winning days of +500 each.
    for d in [_dt.date(2020, 1, 2), _dt.date(2020, 1, 3), _dt.date(2020, 1, 6)]:
        acc.begin_day(d)
        acc.apply_trade(+500.0)
        acc.end_day(d)
    assert acc.state.phase == "FUNDED"
    assert acc.state.equity == 25_000.0   # reset
    assert acc.state.eval_pass_date is not None


# =========================================================================
# End-to-end smoke test on the first available parquet
# =========================================================================
def test_smoke_first_day():
    import os
    path = "data/tbbo/2020/05/tbbo_2020-05-13.parquet"
    if not os.path.exists(path):
        pytest.skip("Sample data not present")
    df = load_ticks(path)
    bars = build_range_bars(df, _dt.date(2020, 5, 13))
    assert len(bars) > 0
    # Every closed bar should have range >= 5 pts (last bar may be partial).
    for b in bars[:-1]:
        assert (b.high - b.low) >= 5.0 - 1e-9


if __name__ == "__main__":
    import subprocess
    subprocess.run(["python", "-m", "pytest", "tests/unit_tests.py", "-v"])
