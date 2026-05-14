"""Prop-firm account / risk-management simulator (Section 8).

State machine that tracks daily P&L, daily lock-in, drawdown floor, profit
cap, evaluation -> funded transition, winning days, and a withdrawal
estimator.  The simulator is fed *closed* trades (not live ticks) and is
invoked between trades to decide whether new entries are allowed.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field

from engine.constants import (
    DAILY_LOCK_INCREMENT,
    DAILY_LOCK_INITIAL_OFFSET,
    DAILY_PROFIT_CAP,
    DRAWDOWN_FLOOR_OFFSET,
    EVAL_TARGET_EQUITY,
    FUNDED_RESET_EQUITY,
    START_EQUITY,
    WINNING_DAY_THRESHOLD,
    WITHDRAWAL_EARLY_SPLIT,
    WITHDRAWAL_LATER_SPLIT,
    WITHDRAWAL_MIN_WINNING_DAYS,
)


# --------------------------------------------------------------------------
# Per-day record
# --------------------------------------------------------------------------
@dataclass(slots=True)
class DayRecord:
    date: _dt.date
    starting_equity: float
    drawdown_floor: float
    daily_profit_cap: float
    daily_lock_level: float
    daily_pnl: float = 0.0
    ending_equity: float = 0.0
    locked: bool = False
    cap_hit: bool = False
    breach: bool = False
    n_trades: int = 0
    n_wins: int = 0
    n_losses: int = 0
    phase: str = "EVAL"


# --------------------------------------------------------------------------
# Withdrawal record
# --------------------------------------------------------------------------
@dataclass(slots=True)
class WithdrawalRecord:
    date: _dt.date
    amount: float
    retained: float
    cumulative_winning_days: int


# --------------------------------------------------------------------------
# Account state
# --------------------------------------------------------------------------
@dataclass
class AccountState:
    starting_equity: float = START_EQUITY
    phase: str = "EVAL"      # 'EVAL' | 'FUNDED' | 'BREACHED'
    equity: float = field(init=False)
    eod_equity_yesterday: float = field(init=False)
    eval_pass_date: _dt.date | None = None
    breach_date: _dt.date | None = None
    winning_days: int = 0
    withdrawal_count: int = 0
    total_withdrawn: float = 0.0
    retained_profit: float = 0.0
    cumulative_profit: float = 0.0   # Σ daily_pnl across FUNDED days

    def __post_init__(self) -> None:
        self.equity = self.starting_equity
        self.eod_equity_yesterday = self.starting_equity


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
class AccountSimulator:
    """Stateful per-trade risk gatekeeper + daily bookkeeping."""

    def __init__(
        self,
        starting_equity: float = START_EQUITY,
        starting_phase: str = "EVAL",
    ) -> None:
        self.state = AccountState(starting_equity=starting_equity, phase=starting_phase)
        self.days: dict[_dt.date, DayRecord] = {}
        self.equity_curve: list[tuple[_dt.date, float]] = []
        self.withdrawals: list[WithdrawalRecord] = []
        self._current_day: DayRecord | None = None

    # ---- day lifecycle --------------------------------------------------
    def begin_day(self, date: _dt.date) -> DayRecord:
        if self.state.phase == "BREACHED":
            # Once breached, no further trading.
            day = DayRecord(
                date=date,
                starting_equity=self.state.equity,
                drawdown_floor=self.state.equity,
                daily_profit_cap=0.0,
                daily_lock_level=self.state.equity,
                locked=True,
                phase=self.state.phase,
            )
            self.days[date] = day
            self._current_day = day
            return day

        eod_yest = self.state.eod_equity_yesterday
        day = DayRecord(
            date=date,
            starting_equity=eod_yest,
            drawdown_floor=eod_yest - DRAWDOWN_FLOOR_OFFSET,
            daily_profit_cap=eod_yest + DAILY_PROFIT_CAP,
            daily_lock_level=eod_yest - DAILY_LOCK_INITIAL_OFFSET,
            phase=self.state.phase,
        )
        self.days[date] = day
        self._current_day = day
        return day

    def end_day(self, date: _dt.date) -> None:
        day = self.days.get(date)
        if day is None:
            return
        day.ending_equity = self.state.equity
        if not day.breach:
            self.state.eod_equity_yesterday = self.state.equity
        # Winning-day count: per spec, only FUNDED days count.
        if day.daily_pnl > WINNING_DAY_THRESHOLD and self.state.phase == "FUNDED":
            self.state.winning_days += 1
        self.equity_curve.append((date, self.state.equity))

        # Update cumulative funded profit.
        if self.state.phase == "FUNDED":
            self.state.cumulative_profit += day.daily_pnl

        # EVAL -> FUNDED transition (after the day ends).
        if (
            self.state.phase == "EVAL"
            and not day.breach
            and self.state.equity >= EVAL_TARGET_EQUITY
        ):
            self.state.phase = "FUNDED"
            self.state.eval_pass_date = date
            self.state.equity = FUNDED_RESET_EQUITY
            self.state.eod_equity_yesterday = FUNDED_RESET_EQUITY
            # Equity curve gets a kink: append the reset point too.
            self.equity_curve.append((date, FUNDED_RESET_EQUITY))

    # ---- trade gating ---------------------------------------------------
    def can_take_new_trade(self) -> bool:
        day = self._current_day
        if day is None:
            return False
        if self.state.phase == "BREACHED":
            return False
        if day.locked or day.cap_hit or day.breach:
            return False
        return True

    # ---- post-trade hook ------------------------------------------------
    def apply_trade(self, trade_pnl_dollars: float) -> str:
        """Apply a closed trade's P&L to the account; return an action tag.

        Returns:
            'OK'      -> trade applied normally.
            'CAP'     -> profit cap is now hit; no more new trades today.
            'LOCK'    -> daily lock triggered; no more new trades today.
            'BREACH'  -> drawdown floor breached; the entire account ends.
            'NO_TRADE'-> the trade should never have been taken (guard).
        """
        if self._current_day is None:
            return "NO_TRADE"
        day = self._current_day
        if not self.can_take_new_trade():
            return "NO_TRADE"

        # Tentative apply.
        day.daily_pnl += trade_pnl_dollars
        day.n_trades += 1
        if trade_pnl_dollars > 0:
            day.n_wins += 1
        elif trade_pnl_dollars < 0:
            day.n_losses += 1
        self.state.equity = day.starting_equity + day.daily_pnl

        # Profit cap.
        if day.daily_pnl >= DAILY_PROFIT_CAP:
            # Cap the booked P&L at exactly +500 per the spec.
            overshoot = day.daily_pnl - DAILY_PROFIT_CAP
            day.daily_pnl = DAILY_PROFIT_CAP
            self.state.equity -= overshoot
            day.cap_hit = True

        # Daily lock trail: every $250 above start raises the lock $250.
        achieved = self.state.equity - day.starting_equity
        new_lock = day.starting_equity - DAILY_LOCK_INITIAL_OFFSET + \
            math.floor(max(achieved, 0.0) / DAILY_LOCK_INCREMENT) * DAILY_LOCK_INCREMENT
        if new_lock > day.daily_lock_level:
            day.daily_lock_level = new_lock

        # Cross checks.
        if self.state.equity <= day.drawdown_floor:
            day.breach = True
            self.state.phase = "BREACHED"
            self.state.breach_date = day.date
            return "BREACH"

        if self.state.equity <= day.daily_lock_level:
            day.locked = True
            return "LOCK"

        if day.cap_hit:
            return "CAP"
        return "OK"

    # ---- withdrawal estimator ------------------------------------------
    def attempt_withdrawal(self, date: _dt.date) -> WithdrawalRecord | None:
        if self.state.phase != "FUNDED":
            return None
        if self.state.winning_days < WITHDRAWAL_MIN_WINNING_DAYS:
            return None
        funded_profit = max(0.0, self.state.cumulative_profit)
        if funded_profit <= 0:
            return None
        if self.state.withdrawal_count < 3:
            split = WITHDRAWAL_EARLY_SPLIT
            withdrawable = (funded_profit + self.state.retained_profit) * split
        else:
            split = WITHDRAWAL_LATER_SPLIT
            withdrawable = funded_profit * split
        withdrawable = round(withdrawable, 2)
        retained = funded_profit - withdrawable
        self.state.retained_profit = max(0.0, retained)
        self.state.withdrawal_count += 1
        self.state.total_withdrawn += withdrawable
        # Reset cumulative_profit + winning_days after withdrawal (typical
        # prop-firm convention; spec is silent so we use this as default).
        self.state.cumulative_profit = 0.0
        rec = WithdrawalRecord(
            date=date,
            amount=withdrawable,
            retained=self.state.retained_profit,
            cumulative_winning_days=self.state.winning_days,
        )
        self.withdrawals.append(rec)
        return rec
