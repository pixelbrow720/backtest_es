"""Key-level engine (Section 2).

Per the spec, at the start of each RTH session we collect:
    * Previous RTH VAH / VAL / POC
    * OVN High / Low (if not swept)
    * Sweep High / Low produced by RTH candles that swept OVN levels
    * Virgin VAH / VAL / POC from the last 7 RTH sessions

Levels are returned sorted by price.  The Virgin POC is flagged as
``tp_only`` because the spec says it must only be used as a TP target.
"""

from __future__ import annotations

import bisect
import datetime as _dt
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from .constants import TICKS_PER_POINT
from .volume_profile import VolumeProfile


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass(slots=True)
class KeyLevel:
    """A single key level active for the current RTH session."""

    price: float
    kind: str                       # see _VALID_KINDS below
    source_date: _dt.date | None    # session_date the level came from
    tp_only: bool = False           # Virgin POC -> TP target, not entry trigger
    consumed: bool = False          # touched-by-trade flag (set by scenario engine)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # quantize to ES tick to keep float comparisons reliable
        self.price = round(self.price * TICKS_PER_POINT) / TICKS_PER_POINT


_VALID_KINDS = frozenset(
    {
        "prev_vah",
        "prev_val",
        "prev_poc",
        "ovn_high",
        "ovn_low",
        "sweep_high",
        "sweep_low",
        "virgin_vah",
        "virgin_val",
        "virgin_poc",
    }
)


@dataclass(slots=True)
class OvnSession:
    """OVN session high/low + swept-flag tracking."""

    session_date: _dt.date   # the RTH date this OVN precedes
    high: float
    low: float
    high_swept: bool = False
    low_swept: bool = False
    # When a sweep happens, the RTH candle's high/low becomes a new key level.
    sweep_high_value: float | None = None
    sweep_low_value: float | None = None


# --------------------------------------------------------------------------
# Virgin level tracker
# --------------------------------------------------------------------------
class VirginLevelTracker:
    """Maintain rolling N-session history of VAH/VAL/POC and mark virgins.

    A "virgin" level (per spec Section 1.4) is a VAH/VAL/POC from a previous
    session that NO subsequent RTH session has touched (high >= level >= low
    of any subsequent RTH session means the level is no longer virgin).
    """

    def __init__(self, lookback: int = 7) -> None:
        self.lookback = lookback
        # Each entry: (session_date, vah, val, poc, vah_virgin, val_virgin, poc_virgin)
        self._history: Deque[dict] = deque(maxlen=lookback)

    def on_session_close(
        self,
        session_date: _dt.date,
        profile: VolumeProfile,
        session_high: float,
        session_low: float,
    ) -> None:
        """Call **after** an RTH session ends with its volume profile.

        First we update virgin flags on all stored sessions using the
        just-completed session's high/low, then we append the new session.
        """
        for entry in self._history:
            for k in ("vah", "val", "poc"):
                if entry[f"{k}_virgin"] and session_low <= entry[k] <= session_high:
                    entry[f"{k}_virgin"] = False

        self._history.append(
            {
                "session_date": session_date,
                "vah": profile.vah,
                "val": profile.val,
                "poc": profile.poc,
                "vah_virgin": True,
                "val_virgin": True,
                "poc_virgin": True,
            }
        )

    def virgin_levels(self) -> list[KeyLevel]:
        out: list[KeyLevel] = []
        for entry in self._history:
            if entry["vah_virgin"]:
                out.append(
                    KeyLevel(
                        price=entry["vah"],
                        kind="virgin_vah",
                        source_date=entry["session_date"],
                    )
                )
            if entry["val_virgin"]:
                out.append(
                    KeyLevel(
                        price=entry["val"],
                        kind="virgin_val",
                        source_date=entry["session_date"],
                    )
                )
            if entry["poc_virgin"]:
                out.append(
                    KeyLevel(
                        price=entry["poc"],
                        kind="virgin_poc",
                        source_date=entry["session_date"],
                        tp_only=True,
                    )
                )
        return out


# --------------------------------------------------------------------------
# Active key-level set for an RTH session
# --------------------------------------------------------------------------
@dataclass(slots=True)
class KeyLevelSet:
    """Sorted set of active key levels for one RTH session.

    Provides helpers used by the scenario engine: ``touched_first_time``
    bookkeeping, nearest-level lookup, etc.
    """

    session_date: _dt.date
    levels: list[KeyLevel] = field(default_factory=list)
    _touched: dict[int, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.levels.sort(key=lambda lv: lv.price)
        for i, lv in enumerate(self.levels):
            self._touched[i] = False

    # ---- queries --------------------------------------------------------
    def all_levels(self) -> list[KeyLevel]:
        return list(self.levels)

    def entry_levels(self) -> list[KeyLevel]:
        """Levels usable for ENTRY triggers (excludes Virgin POC)."""
        return [lv for lv in self.levels if not lv.tp_only]

    def tp_levels(self) -> list[KeyLevel]:
        """All levels usable as TP targets (includes Virgin POC)."""
        return list(self.levels)

    def levels_above(self, price: float) -> list[KeyLevel]:
        prices = [lv.price for lv in self.levels]
        idx = bisect.bisect_right(prices, price)
        return self.levels[idx:]

    def levels_below(self, price: float) -> list[KeyLevel]:
        prices = [lv.price for lv in self.levels]
        idx = bisect.bisect_left(prices, price)
        return list(reversed(self.levels[:idx]))

    def nearest_above(self, price: float) -> KeyLevel | None:
        for lv in self.levels_above(price):
            return lv
        return None

    def nearest_below(self, price: float) -> KeyLevel | None:
        for lv in self.levels_below(price):
            return lv
        return None

    # ---- mutation -------------------------------------------------------
    def add_level(self, level: KeyLevel) -> None:
        """Insert a new key level mid-session, keeping ``levels`` sorted.

        Used when an RTH bar sweeps an OVN level and the sweeping candle's
        high/low becomes a fresh key level (spec Section 1.5).
        """
        idx = bisect.bisect_right([lv.price for lv in self.levels], level.price)
        self.levels.insert(idx, level)
        # Reindex touched map.
        new_touched: dict[int, bool] = {}
        for i, _ in enumerate(self.levels):
            if i < idx:
                new_touched[i] = self._touched.get(i, False)
            elif i == idx:
                new_touched[i] = False
            else:
                new_touched[i] = self._touched.get(i - 1, False)
        self._touched = new_touched

    def mark_touched(self, price: float, low: float, high: float) -> KeyLevel | None:
        """Return the first level (in ``levels``) touched by ``[low, high]``
        that has not been marked touched before, then flag it.

        Used by signal_detector / scenario_engine to detect the *first* time
        price interacts with each level.
        """
        for i, lv in enumerate(self.levels):
            if not self._touched.get(i, False) and low <= lv.price <= high:
                self._touched[i] = True
                return lv
        return None

    def has_been_touched(self, level: KeyLevel) -> bool:
        for i, lv in enumerate(self.levels):
            if lv is level:
                return self._touched.get(i, False)
        return False

    def reset_touched(self) -> None:
        for k in list(self._touched.keys()):
            self._touched[k] = False


# --------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------
def build_key_level_set(
    session_date: _dt.date,
    prev_profile: VolumeProfile | None,
    virgin_tracker: VirginLevelTracker,
    ovn: OvnSession | None,
) -> KeyLevelSet:
    """Assemble the active key levels for the given RTH session."""
    levels: list[KeyLevel] = []

    if prev_profile is not None:
        levels.append(KeyLevel(prev_profile.vah, "prev_vah", prev_profile.session_date))
        levels.append(KeyLevel(prev_profile.val, "prev_val", prev_profile.session_date))
        levels.append(KeyLevel(prev_profile.poc, "prev_poc", prev_profile.session_date))

    if ovn is not None:
        if not ovn.high_swept:
            levels.append(KeyLevel(ovn.high, "ovn_high", ovn.session_date))
        elif ovn.sweep_high_value is not None:
            levels.append(
                KeyLevel(ovn.sweep_high_value, "sweep_high", ovn.session_date)
            )
        if not ovn.low_swept:
            levels.append(KeyLevel(ovn.low, "ovn_low", ovn.session_date))
        elif ovn.sweep_low_value is not None:
            levels.append(
                KeyLevel(ovn.sweep_low_value, "sweep_low", ovn.session_date)
            )

    levels.extend(virgin_tracker.virgin_levels())

    # De-duplicate exact-price collisions (keep the "more important" kind).
    _PRIORITY = {
        "prev_vah": 0,
        "prev_val": 0,
        "prev_poc": 1,
        "sweep_high": 2,
        "sweep_low": 2,
        "ovn_high": 3,
        "ovn_low": 3,
        "virgin_vah": 4,
        "virgin_val": 4,
        "virgin_poc": 5,
    }
    deduped: dict[float, KeyLevel] = {}
    for lv in levels:
        existing = deduped.get(lv.price)
        if existing is None:
            deduped[lv.price] = lv
        elif _PRIORITY.get(lv.kind, 99) < _PRIORITY.get(existing.kind, 99):
            deduped[lv.price] = lv
    return KeyLevelSet(session_date=session_date, levels=list(deduped.values()))
