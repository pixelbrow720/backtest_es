"""Take-profit + stop-loss math (Sections 4 & 5).

* **General TP** uses the nearest key level in the trade's direction, with
  these rules:
    - if distance < 5 pts -> skip to the next-nearest level
    - if 5 <= distance <= 25 pts -> TP at that level
    - if distance > 25 pts -> midpoint between the level and the next-next
* **SL** is ``SL_base + slippage`` where SL_base = 5.25 and slippage is
  drawn from the user-supplied probability distribution.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .constants import (
    SLIPPAGE_PROBS,
    SL_BASE,
    TP_MAX_DISTANCE,
    TP_MIN_DISTANCE,
    round_to_tick,
)
from .key_levels import KeyLevel


# --------------------------------------------------------------------------
# Slippage RNG
# --------------------------------------------------------------------------
def sample_slippage(rng: random.Random | None = None) -> float:
    """Sample one slippage value from the spec distribution."""
    r = (rng or random).random()
    cum = 0.0
    for pts, prob in SLIPPAGE_PROBS:
        cum += prob
        if r <= cum:
            return pts
    return SLIPPAGE_PROBS[-1][0]


def compute_sl(
    entry_price: float,
    direction: int,
    rng: random.Random | None = None,
    forced_slippage: float | None = None,
) -> tuple[float, float]:
    """Return ``(sl_price, sl_actual_distance)``."""
    if forced_slippage is None:
        slippage = sample_slippage(rng)
    else:
        slippage = forced_slippage
    sl_distance = SL_BASE + slippage
    sl_distance = round_to_tick(sl_distance)
    if direction > 0:
        sl_price = round_to_tick(entry_price - sl_distance)
    else:
        sl_price = round_to_tick(entry_price + sl_distance)
    return sl_price, sl_distance


# --------------------------------------------------------------------------
# Take-profit selection
# --------------------------------------------------------------------------
@dataclass(slots=True)
class TPResult:
    tp_price: float
    primary_level: KeyLevel | None
    secondary_level: KeyLevel | None
    method: str   # 'level' | 'midpoint' | 'fallback'


def _ordered_levels(levels: Sequence[KeyLevel], direction: int, entry_price: float) -> list[KeyLevel]:
    """Filter to levels in the trade direction, sorted by distance ASC."""
    if direction > 0:
        out = [lv for lv in levels if lv.price > entry_price]
        out.sort(key=lambda lv: lv.price)
    else:
        out = [lv for lv in levels if lv.price < entry_price]
        out.sort(key=lambda lv: -lv.price)
    return out


def compute_tp(
    entry_price: float,
    direction: int,
    levels: Sequence[KeyLevel],
    fallback_pts: float = 5.0,
) -> TPResult:
    """Apply the general TP logic from Section 4.

    ``levels`` should already include Virgin POC (as a TP-only level) so
    that the search picks them up.  ``direction`` is +1 for LONG / -1 SHORT.
    """
    ordered = _ordered_levels(levels, direction, entry_price)

    # Drop levels that are too close.
    idx = 0
    while idx < len(ordered) and abs(ordered[idx].price - entry_price) < TP_MIN_DISTANCE:
        idx += 1
    if idx >= len(ordered):
        # No qualifying level above/below -> use a small fixed TP so the
        # trade still has a target.
        if direction > 0:
            tp = round_to_tick(entry_price + fallback_pts)
        else:
            tp = round_to_tick(entry_price - fallback_pts)
        return TPResult(tp_price=tp, primary_level=None, secondary_level=None, method="fallback")

    primary = ordered[idx]
    dist = abs(primary.price - entry_price)
    if dist <= TP_MAX_DISTANCE:
        return TPResult(
            tp_price=round_to_tick(primary.price),
            primary_level=primary,
            secondary_level=None,
            method="level",
        )

    # distance > 25 pts -> midpoint of primary & next.
    secondary = ordered[idx + 1] if idx + 1 < len(ordered) else None
    if secondary is None:
        return TPResult(
            tp_price=round_to_tick(primary.price),
            primary_level=primary,
            secondary_level=None,
            method="level",
        )
    midpoint = (primary.price + secondary.price) / 2.0
    return TPResult(
        tp_price=round_to_tick(midpoint),
        primary_level=primary,
        secondary_level=secondary,
        method="midpoint",
    )
