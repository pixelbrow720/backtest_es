"""Project-wide constants for the ES Micro Futures backtest engine."""

from __future__ import annotations

import datetime as _dt

# --- Instrument ------------------------------------------------------------
# Underlying data is ES (E-mini S&P 500) but the strategy is sized in
# ES Micro (MES) per the spec.  Tick size & point math come from the spec.
TICK_SIZE: float = 0.25          # ES / MES tick = 0.25 pts
TICKS_PER_POINT: int = 4

# Per spec Section 7.2, the explicit P&L formula is:
#     P&L = (exit_price - entry_price) × $5.00
# So the engine uses $5.00 per point and $1.25 per tick.  The spec also
# mentions "Contract: 2 micro contracts" / "$1.25 per micro contract per
# tick" — those describe the sizing convention; the canonical P&L formula
# (× $5) is what determines actual dollars.
CONTRACTS: int = 2
TICK_VALUE_PER_CONTRACT: float = 1.25
POINT_VALUE_PER_CONTRACT: float = TICK_VALUE_PER_CONTRACT * TICKS_PER_POINT  # 5.00
DOLLARS_PER_POINT: float = 5.00
DOLLARS_PER_TICK: float = 1.25

# --- Range bar -------------------------------------------------------------
RANGE_BAR_TICKS: int = 20                                # 20 ticks
RANGE_BAR_POINTS: float = RANGE_BAR_TICKS * TICK_SIZE    # 5.00 pts
CLUSTER_TICKS: int = 5                                   # bottom/top "5 ticks"

# --- Sessions (US/Eastern, the spec is in ET) ------------------------------
# RTH 09:30 - 16:15 ET ; OVN 18:00 ET prev-day - 09:30 ET
# NOTE: the dataset shipped by the user only covers regular ES RTH hours
# (~09:30-15:59 ET).  The engine still encodes the spec-defined windows so
# that if OVN data is added later it Just Works.
RTH_TIMEZONE = "US/Eastern"
RTH_START = _dt.time(9, 30)
RTH_END = _dt.time(16, 15)        # spec end
RTH_HARD_END = _dt.time(16, 0)    # ES futures stops at 16:00 ET (cap)
NO_NEW_ENTRY_AFTER = _dt.time(16, 10)  # 5 minutes before spec end
OVN_START = _dt.time(18, 0)       # prev day  (alias for OVN_WINDOW_START)
OVN_END = RTH_START               # 09:30 ET   (alias for OVN_WINDOW_END)
OVN_WINDOW_START = OVN_START
OVN_WINDOW_END = OVN_END

# --- Signal detector thresholds -------------------------------------------
ABSORPTION_DELTA_THRESHOLD: int = 100   # |delta| at bottom/top 5 ticks
ACCEPTANCE_VOLUME_THRESHOLD: int = 100  # volume_at_level < 100 => acceptance

# --- TP logic --------------------------------------------------------------
TP_MIN_DISTANCE: float = 5.0      # < 5 pts -> use next level
TP_MAX_DISTANCE: float = 25.0     # > 25 pts -> midpoint of two nearest

# --- SL logic --------------------------------------------------------------
SL_BASE: float = 5.25
SLIPPAGE_PROBS = (
    (0.0, 0.25),
    (0.25, 0.40),
    (0.50, 0.25),
    (1.00, 0.10),
)

# --- Volume profile --------------------------------------------------------
VALUE_AREA_PCT: float = 0.70
VIRGIN_LOOKBACK_SESSIONS: int = 7

# --- Account simulator -----------------------------------------------------
START_EQUITY: float = 25_000.0
EVAL_TARGET_EQUITY: float = 26_500.0
FUNDED_RESET_EQUITY: float = 25_000.0
DRAWDOWN_FLOOR_OFFSET: float = 1_000.0
DAILY_PROFIT_CAP: float = 500.0
DAILY_LOCK_INITIAL_OFFSET: float = 250.0
DAILY_LOCK_INCREMENT: float = 250.0
WINNING_DAY_THRESHOLD: float = 100.0
WITHDRAWAL_MIN_WINNING_DAYS: int = 5
WITHDRAWAL_EARLY_SPLIT: float = 0.50     # first 3 withdrawals
WITHDRAWAL_LATER_SPLIT: float = 0.80     # 4th+ withdrawal


def round_to_tick(price: float) -> float:
    """Snap a price to the nearest ES tick (0.25)."""
    return round(price * TICKS_PER_POINT) / TICKS_PER_POINT
