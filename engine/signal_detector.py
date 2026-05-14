"""Absorption + Acceptance/Rejection detectors (Section 3).

* **Buy absorption** (bullish bar, big negative delta in the bottom 5 ticks)
  -> signals exhausted selling at the low; tradeable to the long side.
* **Sell absorption** (bearish bar, big positive delta in the top 5 ticks)
  -> exhausted buying at the high; tradeable to the short side.
* **Acceptance / Rejection** is evaluated on the *first* bar to touch a key
  level in the session.  If volume traded at the exact level price is
  below the acceptance threshold (default 100), the level was accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .constants import (
    ABSORPTION_DELTA_THRESHOLD,
    ACCEPTANCE_VOLUME_THRESHOLD,
)
from .data_parser import RangeBar
from .key_levels import KeyLevel


# --------------------------------------------------------------------------
# Absorption
# --------------------------------------------------------------------------
def is_buy_absorption(bar: RangeBar, threshold: int = ABSORPTION_DELTA_THRESHOLD) -> bool:
    """Section 3.1: bullish bar + bottom-5-ticks delta <= -threshold."""
    if not bar.is_bullish:
        return False
    return bar.delta_bottom_5 <= -threshold


def is_sell_absorption(bar: RangeBar, threshold: int = ABSORPTION_DELTA_THRESHOLD) -> bool:
    """Section 3.1: bearish bar + top-5-ticks delta >= +threshold."""
    if not bar.is_bearish:
        return False
    return bar.delta_top_5 >= threshold


# --------------------------------------------------------------------------
# Acceptance / Rejection
# --------------------------------------------------------------------------
@dataclass(slots=True)
class AcceptanceResult:
    """Outcome of the first-touch test at a key level."""

    bar_id: int
    level: KeyLevel
    volume_at_level: int
    signal: str          # 'ACCEPTANCE' | 'REJECTION'

    @property
    def is_acceptance(self) -> bool:
        return self.signal == "ACCEPTANCE"

    @property
    def is_rejection(self) -> bool:
        return self.signal == "REJECTION"


def evaluate_touch(
    bar: RangeBar,
    level: KeyLevel,
    threshold: int = ACCEPTANCE_VOLUME_THRESHOLD,
) -> AcceptanceResult | None:
    """Return acceptance/rejection signal if ``bar`` touches ``level``.

    Returns ``None`` if the bar's [low, high] range does not include the
    level price.  Caller is responsible for ensuring this is the *first*
    touch in the session (use ``KeyLevelSet.mark_touched``).
    """
    if not (bar.low <= level.price <= bar.high):
        return None
    vol_at_level = bar.volume_at_price(level.price)
    signal = "ACCEPTANCE" if vol_at_level < threshold else "REJECTION"
    return AcceptanceResult(
        bar_id=bar.bar_id, level=level, volume_at_level=vol_at_level, signal=signal
    )


# --------------------------------------------------------------------------
# Convenience: tag a list of bars with detector results
# --------------------------------------------------------------------------
@dataclass(slots=True)
class BarSignals:
    """Pre-computed signals attached to a bar (caller fills these)."""

    bar_id: int
    absorption_buy: bool
    absorption_sell: bool


def annotate(
    bars: Iterable[RangeBar],
    threshold: int = ABSORPTION_DELTA_THRESHOLD,
) -> list[BarSignals]:
    """Return a list of :class:`BarSignals` aligned with ``bars``."""
    return [
        BarSignals(
            bar_id=b.bar_id,
            absorption_buy=is_buy_absorption(b, threshold),
            absorption_sell=is_sell_absorption(b, threshold),
        )
        for b in bars
    ]
