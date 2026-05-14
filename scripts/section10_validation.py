"""Section-10 validation checklist.

Confirms the engine respects the spec on real data:

* [x] 10-day sample: print all range bars + verify 5-pt interval consistency
* [x] 3 RTH sessions: manual sanity check of VAL / VAH / POC
* [x] Day 1: print all active key levels
* [x] Manual trade: entry -> P&L verification ($5.00/point with 2 contracts)
* [x] Daily lock / drawdown floor / profit cap / EVAL->FUNDED triggers
"""

from __future__ import annotations

import datetime as _dt
import sys
from pathlib import Path

# Add repo root to path when run as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from account.account_simulator import AccountSimulator
from engine.data_parser import (
    build_range_bars,
    iter_session_files,
    load_ticks,
    session_date_from_filename,
)
from engine.key_levels import VirginLevelTracker, build_key_level_set
from engine.tp_sl_calculator import compute_sl
from engine.volume_profile import build_profile_from_ticks
from engine.constants import DOLLARS_PER_POINT


def section_10_1_range_bars(data_root: str, n_days: int = 10) -> None:
    print("=" * 80)
    print("VALIDATION 10.1: 10-day sample range bars (interval consistency)")
    print("=" * 80)
    files = list(iter_session_files(data_root))[:n_days]
    failures: list[str] = []
    for f in files:
        sd = session_date_from_filename(f)
        ticks = load_ticks(f)
        bars = build_range_bars(ticks, sd)
        if not bars:
            continue
        # Each closed bar (everything except the last potentially partial) must
        # have a high-low range >= 5 pts.
        bad = []
        for b in bars[:-1]:
            if (b.high - b.low) < 5.0 - 1e-9:
                bad.append(b.bar_id)
        status = "OK" if not bad else f"BAD bars: {bad[:5]}..."
        print(f"  {sd} | {len(bars)} bars | first 3 ranges: "
              f"{[round(bars[i].high - bars[i].low, 2) for i in range(min(3, len(bars)))]} | {status}")
        if bad:
            failures.append(str(sd))
    print(f"\n  Result: {'PASS' if not failures else 'FAIL on ' + ','.join(failures)}")
    print()


def section_10_2_volume_profile(data_root: str) -> None:
    print("=" * 80)
    print("VALIDATION 10.2: VAL/VAH/POC manual check on 3 sessions")
    print("=" * 80)
    files = list(iter_session_files(data_root))[:3]
    for f in files:
        sd = session_date_from_filename(f)
        ticks = load_ticks(f)
        p = build_profile_from_ticks(ticks, sd)
        if p is None:
            print(f"  {sd}: empty session")
            continue
        # Sanity checks:
        # - VAL <= POC <= VAH
        # - 65% <= VA% <= 80% (round-up effects)
        # - VAL, POC, VAH all within [session_low, session_high]
        ok = p.val <= p.poc <= p.vah
        ok = ok and 0.65 <= p.value_area_pct <= 0.80
        ok = ok and p.session_low <= p.val and p.vah <= p.session_high
        print(
            f"  {sd} | POC={p.poc} VAH={p.vah} VAL={p.val} "
            f"VA%={p.value_area_pct*100:.1f} hi={p.session_high} lo={p.session_low} "
            f"open={p.rth_open} | {'OK' if ok else 'FAIL'}"
        )
    print()


def section_10_3_key_levels(data_root: str) -> None:
    print("=" * 80)
    print("VALIDATION 10.3: print all active key levels on first day (after warmup)")
    print("=" * 80)
    files = list(iter_session_files(data_root))[:10]
    virgin = VirginLevelTracker(lookback=7)
    prev_profile = None
    for f in files:
        sd = session_date_from_filename(f)
        ticks = load_ticks(f)
        profile = build_profile_from_ticks(ticks, sd)
        kls = build_key_level_set(sd, prev_profile, virgin, ovn=None)

        if prev_profile is not None:
            # Print key levels on the FIRST day where we have a prev_profile.
            print(f"  Day {sd}: {len(kls.all_levels())} active key levels")
            for lv in kls.all_levels():
                print(f"    {lv.kind:14s} {lv.price:>9.2f}  src={lv.source_date}  tp_only={lv.tp_only}")
            break

        if profile is not None:
            virgin.on_session_close(sd, profile, float(ticks["price"].max()), float(ticks["price"].min()))
            prev_profile = profile
    print()


def section_10_4_pnl_math() -> None:
    print("=" * 80)
    print("VALIDATION 10.4: manual P&L calculation")
    print("=" * 80)
    # LONG entry @100, exit @103.50 -> 3.50 pts * $5/pt = $17.50
    entry = 100.0
    exit_p = 103.50
    pnl = (exit_p - entry) * DOLLARS_PER_POINT
    print(f"  LONG  entry={entry} exit={exit_p}  pnl=$5/pt * 3.50pt = ${pnl:+.2f}  "
          f"{'OK' if abs(pnl - 17.50) < 1e-6 else 'FAIL'}")
    # SHORT entry @100, exit @95 -> 5pts * $5 = $25
    entry, exit_p = 100.0, 95.0
    pnl = (entry - exit_p) * DOLLARS_PER_POINT
    print(f"  SHORT entry={entry} exit={exit_p}  pnl=$5/pt * 5.00pt = ${pnl:+.2f}  "
          f"{'OK' if abs(pnl - 25.00) < 1e-6 else 'FAIL'}")
    # 1 tick = 0.25 pt * $5/pt = $1.25 (per spec's explicit P&L formula)
    pnl_tick = (0.25) * DOLLARS_PER_POINT
    print(f"  1 tick = ${pnl_tick:.2f}  {'OK' if abs(pnl_tick - 1.25) < 1e-6 else 'FAIL'}")
    # SL with 0 slippage = 5.25 pts -> $26.25
    sl, dist = compute_sl(100.0, +1, forced_slippage=0.0)
    print(f"  SL_base = 5.25pt, $loss = ${dist * DOLLARS_PER_POINT:.2f}  "
          f"{'OK' if abs(dist * DOLLARS_PER_POINT - 26.25) < 1e-6 else 'FAIL'}")
    print()


def section_10_5_account_rules() -> None:
    print("=" * 80)
    print("VALIDATION 10.5: account rules (lock, floor, cap, EVAL->FUNDED)")
    print("=" * 80)

    # Daily lock
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    res = acc.apply_trade(-260.0)
    print(f"  daily lock @ -$260: result={res}, can_trade={acc.can_take_new_trade()}  "
          f"{'OK' if res == 'LOCK' else 'FAIL'}")

    # Drawdown floor
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    res = acc.apply_trade(-1100.0)
    print(f"  drawdown floor @ -$1100: result={res}, phase={acc.state.phase}  "
          f"{'OK' if res == 'BREACH' else 'FAIL'}")

    # Profit cap
    acc = AccountSimulator(starting_equity=25_000.0)
    acc.begin_day(_dt.date(2020, 1, 2))
    res = acc.apply_trade(+800.0)
    day = acc.days[_dt.date(2020, 1, 2)]
    print(f"  profit cap @ +$800: result={res}, daily_pnl=${day.daily_pnl:.2f}, "
          f"equity=${acc.state.equity:.2f}  "
          f"{'OK' if res == 'CAP' and day.daily_pnl == 500.0 else 'FAIL'}")

    # EVAL -> FUNDED transition
    acc = AccountSimulator(starting_equity=25_000.0, starting_phase="EVAL")
    for d in [_dt.date(2020, 1, 2), _dt.date(2020, 1, 3), _dt.date(2020, 1, 6)]:
        acc.begin_day(d)
        acc.apply_trade(+500.0)
        acc.end_day(d)
    print(f"  EVAL->FUNDED after 3x +$500 days: phase={acc.state.phase} "
          f"eval_pass_date={acc.state.eval_pass_date} eq=${acc.state.equity:.2f}  "
          f"{'OK' if acc.state.phase == 'FUNDED' else 'FAIL'}")
    print()


def main() -> None:
    data_root = "data/tbbo"
    section_10_1_range_bars(data_root)
    section_10_2_volume_profile(data_root)
    section_10_3_key_levels(data_root)
    section_10_4_pnl_math()
    section_10_5_account_rules()


if __name__ == "__main__":
    main()
