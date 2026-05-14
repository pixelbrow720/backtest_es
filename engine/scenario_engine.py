"""Scenario engine — implements all 5 trading scenarios (Section 6).

Design notes
------------
* Each scenario is a state-machine driven by the stream of completed range
  bars for the RTH session.  Multiple scenarios may run in parallel and
  every bar is fed to every state machine.
* Only ONE position may be open at a time (spec Section 7.1).  If a
  scenario fires while another scenario already opened a trade, the new
  fire is ignored.
* Entry is taken at the close of the trigger bar.  Exit checks (SL/TP)
  start with the *next* bar.  If both SL and TP are within a single bar's
  [low, high], we conservatively assume SL filled first ("pessimistic fill").
* Final exit: if RTH session ends with an open trade, close at the last
  bar's close (= close at market).
* `NO_NEW_ENTRY_AFTER` (16:10 ET) disables new entries in the last 5
  minutes of the session.

The engine is **stateless across sessions**.  Cross-session state (virgin
levels, OVN sweeps, account equity) is owned by the orchestrator in
``backtest/backtest_runner.py``.
"""

from __future__ import annotations

import datetime as _dt
import random
from dataclasses import dataclass
from typing import Sequence

from .constants import (
    ABSORPTION_DELTA_THRESHOLD,
    ACCEPTANCE_VOLUME_THRESHOLD,
    DOLLARS_PER_POINT,
    NO_NEW_ENTRY_AFTER,
    round_to_tick,
)
from .data_parser import RangeBar
from .key_levels import KeyLevel, KeyLevelSet, OvnSession
from .signal_detector import (
    evaluate_touch,
    is_buy_absorption,
    is_sell_absorption,
)
from .tp_sl_calculator import TPResult, compute_sl, compute_tp
from .volume_profile import VolumeProfile


# --------------------------------------------------------------------------
# Trade record
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Trade:
    """One round-trip trade record."""

    session_date: _dt.date
    scenario: int                         # 1..5
    direction: int                        # +1 LONG / -1 SHORT
    entry_bar_id: int
    entry_ts: _dt.datetime                # UTC
    entry_price: float
    sl_price: float
    sl_distance: float
    initial_tp_price: float
    tp_method: str                        # 'level' | 'midpoint' | 'fallback'
    tp_primary_level: str | None
    tp_secondary_level: str | None
    exit_bar_id: int | None = None
    exit_ts: _dt.datetime | None = None
    exit_price: float | None = None
    exit_reason: str | None = None        # 'TP' | 'SL' | 'EOD' | 'CAP' | 'LOCK'
    pnl_points: float = 0.0
    pnl_dollars: float = 0.0
    bars_held: int = 0

    @property
    def duration_seconds(self) -> float:
        if self.entry_ts is None or self.exit_ts is None:
            return 0.0
        return (self.exit_ts - self.entry_ts).total_seconds()


# --------------------------------------------------------------------------
# Per-scenario state machines
# --------------------------------------------------------------------------
@dataclass
class _Scenario1State:
    """Open outside VA + acceptance + retest (Section 6.1)."""

    direction: int             # +1 LONG (open below VAL) / -1 SHORT (open above VAH)
    pivot_level: KeyLevel      # VAL for LONG, VAH for SHORT
    other_va_level: float      # VAH for LONG, VAL for SHORT (= "inside VA" boundary)
    accepted: bool = False
    inside_va: bool = False
    awaiting_retest: bool = False


@dataclass
class _Scenario2State:
    """Acceptance + Absorption Sweep (Section 6.2)."""

    direction: int             # +1 LONG (entering near VAH, expecting upmove)
    pivot_level: KeyLevel      # VAH (LONG ver) / VAL (SHORT ver)
    accepted: bool = False
    absorption_ref: float | None = None  # ref low (LONG) or ref high (SHORT)
    absorption_bar_id: int | None = None
    bars_since_absorption: int = 0
    swept: bool = False
    bars_since_sweep: int = 0


@dataclass
class _Scenario3State:
    """Rejection + Absorption (Section 6.3)."""

    direction: int             # +1 LONG / -1 SHORT
    rejection_bar_id: int
    bars_since_rejection: int = 0


@dataclass
class _Scenario5State:
    """Open inside VA, breakout VAH/VAL, retest with absorption (Section 6.5)."""

    direction: int             # +1 LONG (breakout VAH) / -1 SHORT (breakout VAL)
    pivot_level: KeyLevel      # VAH (LONG) / VAL (SHORT)
    accepted: bool = False
    broke_out: bool = False
    breakout_extreme: float | None = None  # high since breakout (LONG) or low (SHORT)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
@dataclass
class ScenarioEngineConfig:
    """Tunable parameters used by all scenarios (sensitivity-friendly)."""

    absorption_threshold: int = ABSORPTION_DELTA_THRESHOLD
    acceptance_threshold: int = ACCEPTANCE_VOLUME_THRESHOLD
    s2_invalidation_pts: float = 15.0       # max move from VA before scenario 2 dies
    s2_absorption_window: int = 2           # bars after acceptance to find absorption
    s2_max_bars_after_sweep: int = 3
    s2_max_pts_below_ref: float = 10.0
    s3_absorption_window: int = 2
    s4_far_pts: float = 20.0
    s4_close_pts: float = 5.0
    s5_invalidation_pts: float = 15.0
    s5_vah_radius_pts: float = 2.0
    s4_fire_once_per_direction: bool = True
    forced_slippage: float | None = None    # used by robustness sensitivity


class ScenarioEngine:
    """Runs all 5 scenarios over one RTH session."""

    def __init__(
        self,
        session_date: _dt.date,
        bars: Sequence[RangeBar],
        key_levels: KeyLevelSet,
        prev_profile: VolumeProfile | None,
        config: ScenarioEngineConfig | None = None,
        rng: random.Random | None = None,
        ovn: "OvnSession | None" = None,
    ) -> None:
        self.session_date = session_date
        self.bars = list(bars)
        self.key_levels = key_levels
        self.prev_profile = prev_profile
        self.ovn = ovn
        self.config = config or ScenarioEngineConfig()
        self.rng = rng or random.Random()
        self.trades: list[Trade] = []

        # First-touch bookkeeping: per-level, did *any* bar of the session
        # touch this level yet?  Used by all detectors.
        self._level_first_touch_done: set[int] = set()
        self._first_touch_results: dict[int, str] = {}

        # State machines.
        self._s1_long: _Scenario1State | None = None
        self._s1_short: _Scenario1State | None = None
        self._s2_long: _Scenario2State | None = None
        self._s2_short: _Scenario2State | None = None
        self._s3_pending_long: list[_Scenario3State] = []
        self._s3_pending_short: list[_Scenario3State] = []
        self._s5_long: _Scenario5State | None = None
        self._s5_short: _Scenario5State | None = None

        self._init_state_machines()

        # Active trade tracking.
        self._open_trade: Trade | None = None

        # Scenario 4 per-direction "already fired" flags.
        self._s4_long_fired = False
        self._s4_short_fired = False

    # --------------------------------------------------------------------
    # Setup
    # --------------------------------------------------------------------
    def _init_state_machines(self) -> None:
        """Initialize scenario state machines based on prev-session profile."""
        if self.prev_profile is None or not self.bars:
            return

        prev_vah = self.prev_profile.vah
        prev_val = self.prev_profile.val
        rth_open_price = self.bars[0].open  # spec uses "open RTH"

        # Find KeyLevel objects for prev_vah / prev_val to use as anchors.
        vah_lv = self._find_level_by_kind("prev_vah")
        val_lv = self._find_level_by_kind("prev_val")

        # Scenario 1: open OUTSIDE VA -> wait for acceptance at the touched VA edge.
        if vah_lv is not None and rth_open_price > prev_vah:
            self._s1_short = _Scenario1State(
                direction=-1, pivot_level=vah_lv, other_va_level=prev_val
            )
        if val_lv is not None and rth_open_price < prev_val:
            self._s1_long = _Scenario1State(
                direction=+1, pivot_level=val_lv, other_va_level=prev_vah
            )

        # Scenario 2: open OUTSIDE VA, then come back to that edge.
        if vah_lv is not None and rth_open_price > prev_vah:
            self._s2_long = _Scenario2State(direction=+1, pivot_level=vah_lv)
        if val_lv is not None and rth_open_price < prev_val:
            self._s2_short = _Scenario2State(direction=-1, pivot_level=val_lv)

        # Scenario 5: open INSIDE VA -> breakout above VAH (long) / below VAL (short).
        if vah_lv is not None and val_lv is not None and prev_val < rth_open_price < prev_vah:
            self._s5_long = _Scenario5State(direction=+1, pivot_level=vah_lv)
            self._s5_short = _Scenario5State(direction=-1, pivot_level=val_lv)

    def _find_level_by_kind(self, kind: str) -> KeyLevel | None:
        for lv in self.key_levels.all_levels():
            if lv.kind == kind:
                return lv
        return None

    # --------------------------------------------------------------------
    # Main entry point
    # --------------------------------------------------------------------
    def run(self) -> list[Trade]:
        for i, bar in enumerate(self.bars):
            self._on_bar(i, bar)
            if self._open_trade is not None:
                # Check exit on the NEXT bar (not the entry bar).  The entry
                # bar is consumed by _try_enter, and stop/target evaluation
                # begins from i+1.
                pass

            # Try to exit any open position on this bar (only if this bar is
            # *after* the entry bar).
            if self._open_trade is not None and self._open_trade.exit_bar_id is None:
                if i > self._open_trade.entry_bar_id:
                    self._maybe_exit_on_bar(i, bar)

        # If trade still open at end of session, close at market.
        if self._open_trade is not None and self._open_trade.exit_bar_id is None:
            last = self.bars[-1]
            self._close_trade(
                exit_bar_id=last.bar_id,
                exit_ts=last.ts_close.to_pydatetime(),
                exit_price=last.close,
                reason="EOD",
            )

        return self.trades

    # --------------------------------------------------------------------
    # Per-bar dispatch
    # --------------------------------------------------------------------
    def _on_bar(self, i: int, bar: RangeBar) -> None:
        # 1) OVN-sweep handling: if THIS bar sweeps an OVN high/low, add the
        # sweep candle's high/low as a new key level (spec Section 1.5).
        self._maybe_handle_ovn_sweep(bar)

        # 2) Update first-touch bookkeeping (used by Scenarios 1, 2, 3, 5).
        first_touch_signal = self._update_first_touch(bar)

        # 3) Virgin-level tracking is handled by the orchestrator at session end.

        # 3) Pre-compute absorption flags for this bar.
        buy_abs = is_buy_absorption(bar, self.config.absorption_threshold)
        sell_abs = is_sell_absorption(bar, self.config.absorption_threshold)

        # 4) Tick the scenario state machines.  Note: each scenario can
        # *fire* an entry, but only the first to fire wins (Section 7.1).
        self._tick_scenario1(i, bar, buy_abs, sell_abs, first_touch_signal)
        self._tick_scenario2(i, bar, buy_abs, sell_abs, first_touch_signal)
        self._tick_scenario3(i, bar, buy_abs, sell_abs, first_touch_signal)
        self._tick_scenario4(i, bar, buy_abs, sell_abs)
        self._tick_scenario5(i, bar, buy_abs, sell_abs, first_touch_signal)

    # --------------------------------------------------------------------
    # First-touch bookkeeping
    # --------------------------------------------------------------------
    def _maybe_handle_ovn_sweep(self, bar: RangeBar) -> None:
        """Detect OVN sweeps + add sweep-candle high/low as a new key level.

        Per spec Section 1.5:
            * If RTH price moves above OVN High -> ovn.high_swept = True,
              and the sweeping bar's high becomes a new key level.
            * If RTH price moves below OVN Low  -> ovn.low_swept  = True,
              and the sweeping bar's low becomes a new key level.
        """
        if self.ovn is None:
            return
        if not self.ovn.high_swept and bar.high > self.ovn.high:
            self.ovn.high_swept = True
            self.ovn.sweep_high_value = bar.high
            self.key_levels.add_level(
                KeyLevel(bar.high, "sweep_high", self.session_date)
            )
        if not self.ovn.low_swept and bar.low < self.ovn.low:
            self.ovn.low_swept = True
            self.ovn.sweep_low_value = bar.low
            self.key_levels.add_level(
                KeyLevel(bar.low, "sweep_low", self.session_date)
            )

    def _update_first_touch(self, bar: RangeBar) -> dict[str, tuple[KeyLevel, str, int]]:
        """For every level not yet touched, check if this bar touches it.

        Returns a dict mapping ``level.kind`` -> ``(level, signal, vol_at_level)``
        for first-touch signals produced by THIS bar.  Multiple levels can
        be touched in the same bar.
        """
        results: dict[str, tuple[KeyLevel, str, int]] = {}
        levels = self.key_levels.all_levels()
        for idx, lv in enumerate(levels):
            if idx in self._level_first_touch_done:
                continue
            if bar.low <= lv.price <= bar.high:
                res = evaluate_touch(bar, lv, self.config.acceptance_threshold)
                if res is None:
                    continue
                self._level_first_touch_done.add(idx)
                self._first_touch_results[idx] = res.signal
                results[lv.kind] = (lv, res.signal, res.volume_at_level)
        return results

    # --------------------------------------------------------------------
    # Entry / exit plumbing
    # --------------------------------------------------------------------
    def _can_enter(self, bar: RangeBar) -> bool:
        if self._open_trade is not None and self._open_trade.exit_bar_id is None:
            return False
        et_close = bar.ts_close_et.time()
        if et_close >= NO_NEW_ENTRY_AFTER:
            return False
        return True

    def _enter(
        self,
        bar: RangeBar,
        scenario: int,
        direction: int,
        tp_override: TPResult | None = None,
    ) -> None:
        if not self._can_enter(bar):
            return
        entry_price = round_to_tick(bar.close)
        sl_price, sl_dist = compute_sl(
            entry_price,
            direction,
            rng=self.rng,
            forced_slippage=self.config.forced_slippage,
        )
        if tp_override is None:
            tp = compute_tp(entry_price, direction, self.key_levels.tp_levels())
        else:
            tp = tp_override

        trade = Trade(
            session_date=self.session_date,
            scenario=scenario,
            direction=direction,
            entry_bar_id=bar.bar_id,
            entry_ts=bar.ts_close.to_pydatetime(),
            entry_price=entry_price,
            sl_price=sl_price,
            sl_distance=sl_dist,
            initial_tp_price=tp.tp_price,
            tp_method=tp.method,
            tp_primary_level=tp.primary_level.kind if tp.primary_level else None,
            tp_secondary_level=tp.secondary_level.kind if tp.secondary_level else None,
        )
        self._open_trade = trade
        self.trades.append(trade)

    def _close_trade(
        self,
        exit_bar_id: int,
        exit_ts: _dt.datetime,
        exit_price: float,
        reason: str,
    ) -> None:
        t = self._open_trade
        if t is None or t.exit_bar_id is not None:
            return
        t.exit_bar_id = exit_bar_id
        t.exit_ts = exit_ts
        t.exit_price = exit_price
        t.exit_reason = reason
        if t.direction > 0:
            t.pnl_points = exit_price - t.entry_price
        else:
            t.pnl_points = t.entry_price - exit_price
        t.pnl_dollars = t.pnl_points * DOLLARS_PER_POINT
        t.bars_held = max(0, exit_bar_id - t.entry_bar_id)

    def _maybe_exit_on_bar(self, i: int, bar: RangeBar) -> None:
        t = self._open_trade
        if t is None:
            return
        tp_hit = bar.low <= t.initial_tp_price <= bar.high
        sl_hit = bar.low <= t.sl_price <= bar.high

        if not tp_hit and not sl_hit:
            return

        if tp_hit and sl_hit:
            # Pessimistic fill: SL first.
            self._close_trade(
                exit_bar_id=bar.bar_id,
                exit_ts=bar.ts_close.to_pydatetime(),
                exit_price=t.sl_price,
                reason="SL",
            )
            return

        if tp_hit:
            self._close_trade(
                exit_bar_id=bar.bar_id,
                exit_ts=bar.ts_close.to_pydatetime(),
                exit_price=t.initial_tp_price,
                reason="TP",
            )
        else:
            self._close_trade(
                exit_bar_id=bar.bar_id,
                exit_ts=bar.ts_close.to_pydatetime(),
                exit_price=t.sl_price,
                reason="SL",
            )

    # --------------------------------------------------------------------
    # Scenario 1
    # --------------------------------------------------------------------
    def _tick_scenario1(
        self,
        i: int,
        bar: RangeBar,
        buy_abs: bool,
        sell_abs: bool,
        first_touch: dict,
    ) -> None:
        for state in (self._s1_long, self._s1_short):
            if state is None:
                continue
            pivot_kind = state.pivot_level.kind

            # Step 2: detect first touch / acceptance at the VA edge.
            if not state.accepted:
                ft = first_touch.get(pivot_kind)
                if ft is not None:
                    if ft[1] == "ACCEPTANCE":
                        state.accepted = True
                    else:
                        # rejection -> scenario invalidated
                        if state.direction > 0:
                            self._s1_long = None
                        else:
                            self._s1_short = None
                continue

            # Step 3: wait for a bar that CLOSES inside the VA.
            if state.accepted and not state.inside_va:
                if state.direction > 0:
                    # LONG: needs close > VAL and close < VAH
                    if bar.close > state.pivot_level.price and bar.close < state.other_va_level:
                        state.inside_va = True
                else:
                    # SHORT: needs close < VAH and close > VAL
                    if bar.close < state.pivot_level.price and bar.close > state.other_va_level:
                        state.inside_va = True
                continue

            # Step 4: wait for retest of VAL/VAH with absorption.
            if state.inside_va:
                # Did this bar touch the pivot level from inside the VA?
                touched = bar.low <= state.pivot_level.price <= bar.high
                if not touched:
                    continue
                if state.direction > 0 and buy_abs:
                    self._enter(bar, scenario=1, direction=+1)
                    self._s1_long = None
                elif state.direction < 0 and sell_abs:
                    self._enter(bar, scenario=1, direction=-1)
                    self._s1_short = None

    # --------------------------------------------------------------------
    # Scenario 2
    # --------------------------------------------------------------------
    def _tick_scenario2(
        self,
        i: int,
        bar: RangeBar,
        buy_abs: bool,
        sell_abs: bool,
        first_touch: dict,
    ) -> None:
        for state in (self._s2_long, self._s2_short):
            if state is None:
                continue
            pivot_kind = state.pivot_level.kind

            if not state.accepted:
                ft = first_touch.get(pivot_kind)
                if ft is not None:
                    if ft[1] == "ACCEPTANCE":
                        state.accepted = True
                    else:
                        if state.direction > 0:
                            self._s2_long = None
                        else:
                            self._s2_short = None
                continue

            # Window 1-2 bars after acceptance: look for absorption matching direction.
            if state.absorption_bar_id is None:
                state.bars_since_absorption += 1
                if state.bars_since_absorption > self.config.s2_absorption_window:
                    # No absorption found within the window -> abort.
                    if state.direction > 0:
                        self._s2_long = None
                    else:
                        self._s2_short = None
                    continue
                if state.direction > 0 and buy_abs:
                    state.absorption_ref = bar.low
                    state.absorption_bar_id = i
                elif state.direction < 0 and sell_abs:
                    state.absorption_ref = bar.high
                    state.absorption_bar_id = i
                continue

            # Wait for price to sweep the absorption reference low/high.
            if not state.swept:
                # Invalidation: price moves too far away from the pivot.
                if state.direction > 0:
                    if bar.high - state.pivot_level.price > self.config.s2_invalidation_pts:
                        self._s2_long = None
                        continue
                    if bar.low < state.absorption_ref:
                        state.swept = True
                else:
                    if state.pivot_level.price - bar.low > self.config.s2_invalidation_pts:
                        self._s2_short = None
                        continue
                    if bar.high > state.absorption_ref:
                        state.swept = True
                if not state.swept:
                    continue

            # Post-sweep: count bars until absorption-in-direction fires.
            state.bars_since_sweep += 1
            if state.bars_since_sweep > self.config.s2_max_bars_after_sweep:
                if state.direction > 0:
                    self._s2_long = None
                else:
                    self._s2_short = None
                continue
            # Too deep below/above reference -> abort.
            if state.direction > 0:
                if state.absorption_ref - bar.low > self.config.s2_max_pts_below_ref:
                    self._s2_long = None
                    continue
                if buy_abs:
                    self._enter(bar, scenario=2, direction=+1)
                    self._s2_long = None
            else:
                if bar.high - state.absorption_ref > self.config.s2_max_pts_below_ref:
                    self._s2_short = None
                    continue
                if sell_abs:
                    self._enter(bar, scenario=2, direction=-1)
                    self._s2_short = None

    # --------------------------------------------------------------------
    # Scenario 3
    # --------------------------------------------------------------------
    def _tick_scenario3(
        self,
        i: int,
        bar: RangeBar,
        buy_abs: bool,
        sell_abs: bool,
        first_touch: dict,
    ) -> None:
        # First, age any pending rejection states; expire those past window.
        for state in list(self._s3_pending_long):
            state.bars_since_rejection += 1
            if state.bars_since_rejection > self.config.s3_absorption_window:
                self._s3_pending_long.remove(state)
                continue
            if buy_abs:
                self._enter(bar, scenario=3, direction=+1)
                self._s3_pending_long.clear()
                self._s3_pending_short.clear()
                return

        for state in list(self._s3_pending_short):
            state.bars_since_rejection += 1
            if state.bars_since_rejection > self.config.s3_absorption_window:
                self._s3_pending_short.remove(state)
                continue
            if sell_abs:
                self._enter(bar, scenario=3, direction=-1)
                self._s3_pending_long.clear()
                self._s3_pending_short.clear()
                return

        # Now register any new rejections from THIS bar.  Direction follows
        # the spec: rejection at a key level + absorption in opposing
        # exhaustion direction -> trade against the rejection move.
        # Implementation: track BOTH long-pending and short-pending; the
        # absorption type determines which fires.
        for kind, (lv, signal, vol) in first_touch.items():
            if signal != "REJECTION":
                continue
            # Skip TP-only levels (Virgin POC).
            if lv.tp_only:
                continue
            # Register pending states.  If absorption fires THIS bar (i.e.
            # rejection + immediate absorption on same bar), trigger now.
            new_long = _Scenario3State(direction=+1, rejection_bar_id=i)
            new_short = _Scenario3State(direction=-1, rejection_bar_id=i)
            self._s3_pending_long.append(new_long)
            self._s3_pending_short.append(new_short)
            if buy_abs:
                self._enter(bar, scenario=3, direction=+1)
                self._s3_pending_long.clear()
                self._s3_pending_short.clear()
                return
            if sell_abs:
                self._enter(bar, scenario=3, direction=-1)
                self._s3_pending_long.clear()
                self._s3_pending_short.clear()
                return

    # --------------------------------------------------------------------
    # Scenario 4
    # --------------------------------------------------------------------
    def _tick_scenario4(
        self,
        i: int,
        bar: RangeBar,
        buy_abs: bool,
        sell_abs: bool,
    ) -> None:
        if self.prev_profile is None or not self.bars:
            return
        rth_open = self.bars[0].open
        if not (self.prev_profile.val < rth_open < self.prev_profile.vah):
            return  # only fires when open is inside VA

        vah = self.prev_profile.vah
        val = self.prev_profile.val
        poc = self.prev_profile.poc

        # SHORT at VAH on sell absorption.
        if (
            sell_abs
            and bar.low <= vah <= bar.high
            and not (self.config.s4_fire_once_per_direction and self._s4_short_fired)
        ):
            entry_price = round_to_tick(bar.close)
            distance = vah - poc
            tp_price: float
            if distance < self.config.s4_close_pts:
                tp_price = val
            elif distance <= self.config.s4_far_pts:
                tp_price = poc
            else:
                tp_price = (vah + poc) / 2.0
            tp_price = round_to_tick(tp_price)
            tp_override: TPResult | None
            if tp_price < entry_price:
                tp_override = TPResult(
                    tp_price=tp_price,
                    primary_level=None,
                    secondary_level=None,
                    method="level",
                )
            else:
                # Backwards target -> fall back to general TP logic.
                tp_override = None
            self._enter(bar, scenario=4, direction=-1, tp_override=tp_override)
            if self.config.s4_fire_once_per_direction:
                self._s4_short_fired = True
            return

        # LONG at VAL on buy absorption.
        if (
            buy_abs
            and bar.low <= val <= bar.high
            and not (self.config.s4_fire_once_per_direction and self._s4_long_fired)
        ):
            entry_price = round_to_tick(bar.close)
            distance = poc - val
            tp_price: float
            if distance < self.config.s4_close_pts:
                tp_price = vah
            elif distance <= self.config.s4_far_pts:
                tp_price = poc
            else:
                tp_price = (val + poc) / 2.0
            tp_price = round_to_tick(tp_price)
            tp_override: TPResult | None
            if tp_price > entry_price:
                tp_override = TPResult(
                    tp_price=tp_price,
                    primary_level=None,
                    secondary_level=None,
                    method="level",
                )
            else:
                tp_override = None
            self._enter(bar, scenario=4, direction=+1, tp_override=tp_override)
            if self.config.s4_fire_once_per_direction:
                self._s4_long_fired = True

    # --------------------------------------------------------------------
    # Scenario 5
    # --------------------------------------------------------------------
    def _tick_scenario5(
        self,
        i: int,
        bar: RangeBar,
        buy_abs: bool,
        sell_abs: bool,
        first_touch: dict,
    ) -> None:
        for state in (self._s5_long, self._s5_short):
            if state is None:
                continue
            pivot_kind = state.pivot_level.kind
            pivot_price = state.pivot_level.price

            # Step 2: acceptance at the VA edge.
            if not state.accepted:
                ft = first_touch.get(pivot_kind)
                if ft is not None:
                    if ft[1] == "ACCEPTANCE":
                        state.accepted = True
                    else:
                        if state.direction > 0:
                            self._s5_long = None
                        else:
                            self._s5_short = None
                continue

            # Step 3-4: detect breakout & track invalidation.
            if not state.broke_out:
                if state.direction > 0 and bar.close > pivot_price:
                    state.broke_out = True
                    state.breakout_extreme = bar.high
                elif state.direction < 0 and bar.close < pivot_price:
                    state.broke_out = True
                    state.breakout_extreme = bar.low
                continue

            # Update breakout extreme + check invalidation.
            if state.direction > 0:
                if state.breakout_extreme is None or bar.high > state.breakout_extreme:
                    state.breakout_extreme = bar.high
                if state.breakout_extreme - pivot_price > self.config.s5_invalidation_pts:
                    self._s5_long = None
                    continue
            else:
                if state.breakout_extreme is None or bar.low < state.breakout_extreme:
                    state.breakout_extreme = bar.low
                if pivot_price - state.breakout_extreme > self.config.s5_invalidation_pts:
                    self._s5_short = None
                    continue

            # Step 5: retest within radius + absorption.
            within_radius = abs(bar.low - pivot_price) <= self.config.s5_vah_radius_pts or \
                abs(bar.high - pivot_price) <= self.config.s5_vah_radius_pts or \
                (bar.low - self.config.s5_vah_radius_pts <= pivot_price <= bar.high + self.config.s5_vah_radius_pts)
            if not within_radius:
                continue
            if state.direction > 0 and buy_abs:
                self._enter(bar, scenario=5, direction=+1)
                self._s5_long = None
            elif state.direction < 0 and sell_abs:
                self._enter(bar, scenario=5, direction=-1)
                self._s5_short = None
